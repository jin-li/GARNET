"""Steady S_N <-> conduction coupling through real preCICE: tight vs loose.

Two processes (examples/precice_sn/participant.py), both driven by
garnet.coupling_backends.PreciceAdapter on the pseudo-time steppers of
garnet.steady_steppers; only the preCICE configuration differs. Run in an
environment with pyprecice (skips elsewhere):

    python -m pytest tests/validation/test_precice_sn_steady.py

Measured 2026-12-03 (preCICE 3.5.0, conda-forge, CPU):

* one serial-implicit window without acceleration, exactly 22 iterations
  (both participants rolled back 21 times; pseudo time 1 at the end) ==
  22 serial-explicit windows, every temperature iterate and every k
  bit-identical;
* constant relaxation 0.5, relative convergence 1e-12 (38 iterations): the
  same fixed point as 40 explicit windows to 3.9e-9 K and 8e-13 in k, while
  its second iterate differs by 3.0 K (the lockstep comparison is sharp);
* the real coupling against the in-process stand-in of
  tests/verification/test_steady_coupling_rollback.py: 3e-12 K (a different
  NumPy / SciPy build in the preCICE environment, not the coupling).
"""

import os
import subprocess
import sys

import numpy as np
import pytest

precice = pytest.importorskip("precice")

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE = os.path.join(REPO, "examples", "precice_sn")


def _couple(tmp_path, config):
    out = tmp_path / config
    out.mkdir()
    # one thread per participant: the toy is far too small for threaded BLAS /
    # OpenMP, and two participants x the node's cores oversubscribe it (a CPU
    # run took 1211 s with OMP_NUM_THREADS=16, 435 s with 1)
    env = dict(os.environ, PYTHONPATH=REPO, OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    procs = [subprocess.Popen([sys.executable, os.path.join(EXAMPLE, "participant.py"), role,
                               os.path.join(EXAMPLE, f"precice-config-{config}.xml"),
                               str(out / f"{role}.npz")],
                              cwd=out, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
             for role in ("neutronics", "thermal")]
    for p in procs:
        log, _ = p.communicate(timeout=900)
        assert p.returncode == 0, log[-3000:]
    return {r: np.load(out / f"{r}.npz") for r in ("neutronics", "thermal")}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("precice_sn")
    return {c: _couple(tmp, c) for c in ("explicit", "implicit", "implicit-relaxed")}


def test_one_implicit_window_equals_the_explicit_windows_iterate_by_iterate(runs):
    tight, loose = runs["implicit"], runs["explicit"]
    n = len(tight["thermal"]["log"])
    assert n == 22 and list(tight["thermal"]["window_iterations"]) == [22]
    assert np.array_equal(tight["thermal"]["log"], loose["thermal"]["log"][:n])
    assert np.array_equal(tight["neutronics"]["log"], loose["neutronics"]["log"][:n])
    for role in ("neutronics", "thermal"):        # rolled back every iteration
        assert float(tight[role]["time"]) == 1.0 and int(tight[role]["steps"]) == 1
        assert float(loose[role]["time"]) == 40.0


def test_relaxed_implicit_coupling_reaches_the_same_fixed_point(runs):
    relaxed, loose = runs["implicit-relaxed"], runs["explicit"]
    assert 2 < int(relaxed["thermal"]["window_iterations"][0]) < 100
    assert np.max(np.abs(relaxed["thermal"]["final"] - loose["thermal"]["final"])) < 1e-7
    assert abs(float(relaxed["neutronics"]["k"]) - float(loose["neutronics"]["k"])) < 1e-8
    # a different iteration on the way there
    assert np.max(np.abs(relaxed["thermal"]["log"][1] - loose["thermal"]["log"][1])) > 1.0
