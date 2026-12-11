"""Coupled S_N <-> conduction transient through real preCICE: implicit vs
explicit windows (needs pyprecice; skips elsewhere).

Two processes (examples/precice_sn/participant.py ... transient WINDOW), the
configuration from examples/precice_sn/make_config.py. Checked against the
in-process couplings of tests/verification/test_transient_coupling_windows.py
(same steppers, same PreciceAdapter, the preCICE stand-in instead of preCICE):

* explicit windows have no convergence test, so real and in-process are the
  same sequence of solves: identical power traces (to round-off);
* implicit windows: preCICE's relative convergence measure decides when a
  window is done, so the two agree to the convergence tolerance;
* through real preCICE too, the explicit-implicit gap halves with the window.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

precice = pytest.importorskip("precice")

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE = os.path.join(REPO, "examples", "precice_sn")
sys.path.insert(0, os.path.join(REPO, "tests", "verification"))
import test_transient_coupling_windows as T   # noqa: E402

WINDOWS = (0.04, 0.02, 0.01)


def _couple(tmp_path, scheme, window):
    out = tmp_path / f"{scheme}-{window}"
    out.mkdir()
    cfg = out / "precice-config.xml"
    n = int(round(T.T_END / window))
    subprocess.run([sys.executable, os.path.join(EXAMPLE, "make_config.py"), str(cfg), scheme,
                    repr(window), str(n), repr(T.TOL)], check=True)
    # one thread per participant: the toy is far too small for threaded BLAS /
    # OpenMP, and two participants x the node's cores oversubscribe it (a CPU
    # run took 1211 s with OMP_NUM_THREADS=16, 435 s with 1)
    env = dict(os.environ, PYTHONPATH=REPO, OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    procs = [subprocess.Popen([sys.executable, os.path.join(EXAMPLE, "participant.py"), role,
                               str(cfg), str(out / f"{role}.npz"), "transient", repr(window)],
                              cwd=out, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
             for role in ("neutronics", "thermal")]
    for p in procs:
        log, _ = p.communicate(timeout=1800)
        assert p.returncode == 0, log[-3000:]
    return {r: np.load(out / f"{r}.npz") for r in ("neutronics", "thermal")}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("precice_sn_transient")
    return {(s, w): _couple(tmp, s, w) for w in WINDOWS for s in ("implicit", "explicit")}


@pytest.fixture(scope="module")
def in_process():
    t0 = T.PROBLEM.steady_temperature()
    w = WINDOWS[0]
    return {s: T.coupled_transient(t0, s, w) for s in ("implicit", "explicit")}


def test_explicit_windows_are_the_in_process_explicit_coupling(runs, in_process):
    real = runs[("explicit", WINDOWS[0])]["neutronics"]["power"]
    ref = in_process["explicit"][0].result().power
    assert np.max(np.abs(real - ref)) < 1e-12


def test_implicit_windows_match_the_in_process_implicit_coupling(runs, in_process):
    run = runs[("implicit", WINDOWS[0])]
    assert min(run["thermal"]["window_iterations"]) >= 2
    ref = in_process["implicit"][0].result().power
    # both converged to the implicit tolerance T.TOL (relative temperature
    # change), so they agree to about that: 1e-8 at the former 1e-11
    assert np.max(np.abs(run["neutronics"]["power"] - ref)) < 1e3 * T.TOL
    assert float(run["neutronics"]["time"]) == pytest.approx(T.T_END)


def test_the_explicit_gap_halves_with_the_window_through_precice(runs):
    gaps = [np.max(np.abs(runs[("explicit", w)]["neutronics"]["power"]
                          - runs[("implicit", w)]["neutronics"]["power"])) for w in WINDOWS]
    for a, b in zip(gaps, gaps[1:]):
        assert 1.6 < a / b < 2.5
