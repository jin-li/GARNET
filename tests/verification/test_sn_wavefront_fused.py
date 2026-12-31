"""The fused one-launch wavefront sweep of the Cartesian S_N engine (cs-1).

On CuPy, ``SNTransportSolver._sweep_wavefront`` runs as one CUDA kernel per
sweep (one block per ordinate walking the anti-diagonals) plus a fixed-order
ordinate sum, instead of the batched per-diagonal sweep (~74 launches per
anti-diagonal on the 2026-12-26 GH200 profile). The NumPy default stays the
batched sweep, unchanged.

CPU checks (no GPU needed):

* ``WAVEFRONT_ENGINE = "fused"`` on NumPy runs the kernel's Python
  transcription with the same host-side preparation (edge packing, q_ang
  stride, face arrays, edge unpacking). Against the batched sweep, on grids
  with nx != ny, a 1-D strip (6 x 1, as Model 1-D) and a column (1 x 5), with
  random sources, per-ordinate sources (full and one cell field) and random
  incoming edges on every face: psi and the outgoing edges are bit-identical
  (the same operations in the same order), phi and the face currents agree
  to 1e-14 (ordinate summation order only).
* End to end with the fused engine on NumPy: the steady k and a transient
  power trace equal the batched ones to 1e-12.
* The NumPy default is the batched sweep: ``"auto"`` never enters the fused
  path on NumPy.

GPU checks (``GARNET_TEST_DEVICE=gpu``): the CUDA kernel against the CPU
batched sweep on the same inputs (psi and edges to 1e-15 relative, phi and
currents to 1e-14), against the GPU batched sweep (``GARNET_FUSED`` off
path), and steady k / transient power GPU against CPU.

Breaks checked on 2026-12-27 by monkeypatching ``_wavefront_sweep_host`` /
``_ordinate_sum_host`` / the edge unpacking in a scratch process
(results/code-review-2026-12-15/cart-sn-gpu/break_fused.py), each failing the
sweep comparison by a wide margin (tolerance 0 for psi, 1e-14 for phi/J):

* the x-face index of a backward (mu < 0) ordinate shifted by one cell;
* the per-ordinate source dropped;
* the outgoing x edges stored on the opposite face;
* the ordinate weights reversed in the phi sum.
"""

import os

import numpy as np
import pytest

from garnet import Grid, Kinetics, Material, TransientSNSolver
from garnet.sn import SNTransportSolver

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
ON_GPU = pytest.mark.skipif(DEVICE != "gpu", reason="GPU run only (GARNET_TEST_DEVICE=gpu)")

FUEL = Material(name="fuel", diffusion=[1.4, 0.4], sigma_a=[0.012, 0.09],
                nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.001, 0.0]])
REFL = Material(name="refl", diffusion=[1.2, 0.3], sigma_a=[0.002, 0.03],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.04], [0.0005, 0.0]])
KIN = Kinetics(velocities=[2.0e7, 2.2e5], beta=[0.0065], decay=[0.08])
MIXED_BC = (("reflective", "vacuum"), ("reflective", "vacuum"))

#: (shape, bc): unequal sides, a 1-D strip (Model 1-D's layout), a column
SHAPES = [((9, 7), MIXED_BC), ((6, 1), (("reflective", "vacuum"), ("reflective", "reflective"))),
          ((1, 5), "vacuum"), ((4, 4), "reflective")]


def _engine(shape, bc, device="cpu", engine=None, n_polar=2, n_azi=8):
    nx, ny = shape
    grid = Grid(shape=(nx, ny, 1), size=(3.0 * nx, 2.5 * ny, 1.0))
    mmap = np.zeros(shape, dtype=int)
    mmap[nx // 2:, :] = 1
    e = SNTransportSolver(grid, [FUEL, REFL], mmap, bc=bc, n_polar=n_polar, n_azi=n_azi,
                          device=device, require_fissile=False)
    if engine is not None:
        e.WAVEFRONT_ENGINE = engine
    return e


def _inputs(e, seed, q_ang_kind):
    rng = np.random.default_rng(seed)
    q = rng.random((e.nx, e.ny))
    q_ang = {"none": None, "full": rng.random((e.M, e.nx, e.ny)),
             "cell": rng.random((1, e.nx, e.ny))}[q_ang_kind]
    inc = {f: rng.random(v.shape) for f, v in e._zero_inc().items()}
    return q, q_ang, inc


def _run(e, q, q_ang, inc, g=1):
    xp = e.xp
    phi, out, (jx, jy), psi = e._sweep_wavefront(
        xp.asarray(q), xp.asarray(e.st[g]), inc, currents=True,
        q_ang=None if q_ang is None else xp.asarray(q_ang), want_psi=True)
    from garnet.backend import asnumpy
    return dict(phi=asnumpy(phi), jx=asnumpy(jx), jy=asnumpy(jy), psi=asnumpy(psi),
                **{f"out_{f}": np.asarray(v) for f, v in out.items()})


def _compare(a, b, exact_tol=0.0, sum_tol=1e-14):
    """psi and edges to exact_tol (relative to the field's max), phi and the
    currents (ordinate sums) to sum_tol. Returns the worst relative misses."""
    worst = {}
    for key in a:
        scale = max(float(np.max(np.abs(a[key]))), 1e-300)
        worst[key] = float(np.max(np.abs(a[key] - b[key]))) / scale
    for key, d in worst.items():
        tol = sum_tol if key in ("phi", "jx", "jy") else exact_tol
        assert d <= tol, (key, d, tol)
    return worst


def _batched_reference(e, q, q_ang, inc):
    """The batched sweep's answer; a 'cell' q_ang (1, nx, ny) is broadcast to
    every ordinate first (the batched path indexes ordinates)."""
    qa = None if q_ang is None else np.broadcast_to(q_ang, (e.M, e.nx, e.ny)).copy()
    e.WAVEFRONT_ENGINE = "batched"
    try:
        return _run(e, q, qa, inc)
    finally:
        e.WAVEFRONT_ENGINE = "auto"


# ---- CPU --------------------------------------------------------------------

@pytest.mark.parametrize("q_ang_kind", ["none", "full", "cell"])
@pytest.mark.parametrize("shape,bc", SHAPES)
def test_fused_transcription_matches_batched_sweep(shape, bc, q_ang_kind):
    e = _engine(shape, bc)
    q, q_ang, inc = _inputs(e, 5, q_ang_kind)
    ref = _batched_reference(e, q, q_ang, inc)
    e.WAVEFRONT_ENGINE = "fused"
    got = _run(e, q, q_ang, inc)
    _compare(got, ref)
    # the comparison is not trivial: the currents and every face carry flux
    assert np.max(np.abs(ref["jx"])) > 0 and np.max(np.abs(ref["jy"])) > 0
    assert all(np.max(np.abs(ref[f"out_{f}"])) > 0 for f in ("x0", "x1", "y0", "y1"))


def test_fused_without_currents_or_psi_returns_the_same_phi_and_edges():
    e = _engine((9, 7), MIXED_BC)
    q, _, inc = _inputs(e, 7, "none")
    e.WAVEFRONT_ENGINE = "batched"
    p_ref, o_ref = e._sweep_wavefront(q, e.st[0], inc)
    e.WAVEFRONT_ENGINE = "fused"
    p, o = e._sweep_wavefront(q, e.st[0], inc)
    assert np.allclose(p, p_ref, rtol=1e-14, atol=0)
    for f in o:
        assert np.array_equal(o[f], o_ref[f]), f


def test_auto_engine_on_numpy_is_the_batched_sweep(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("fused path entered on NumPy")
    monkeypatch.setattr(SNTransportSolver, "_sweep_wavefront_fused", boom)
    e = _engine((5, 4), MIXED_BC)
    q, q_ang, inc = _inputs(e, 1, "full")
    e._sweep_wavefront(q, e.st[0], inc, currents=True, q_ang=q_ang, want_psi=True)
    with pytest.raises(ValueError):
        e.WAVEFRONT_ENGINE = "levels"
        e._sweep_wavefront(q, e.st[0], inc)


def _steady_and_transient(device, engine=None):
    nx, ny = 6, 5
    grid = Grid(shape=(nx, ny, 1), size=(18.0, 15.0, 1.0))
    mmap = np.zeros((nx, ny), dtype=int)
    mmap[4:, :] = 1
    mmap[:, 4:] = 1
    old = SNTransportSolver.WAVEFRONT_ENGINE
    if engine is not None:
        SNTransportSolver.WAVEFRONT_ENGINE = engine
    try:
        r = SNTransportSolver(grid, [FUEL, REFL], mmap, bc=MIXED_BC, n_polar=1, n_azi=4,
                              device=device).solve(tol_k=1e-10, tol_source=1e-9)
        hot = FUEL.replace(nu_sigma_f=np.asarray(FUEL.nu_sigma_f) * 1.001)
        tr = TransientSNSolver(grid, lambda t: ([hot if t > 0 else FUEL, REFL], mmap), KIN,
                               bc=MIXED_BC, n_polar=1, n_azi=4, device=device)
        res = tr.solve(0.02, 0.01, tol_step=1e-9,
                       steady_kwargs=dict(tol_k=1e-10, tol_source=1e-9))
    finally:
        SNTransportSolver.WAVEFRONT_ENGINE = old
    from garnet.backend import asnumpy
    return r.k_eff, np.asarray(asnumpy(r.flux)), np.asarray(res.power)


def test_fused_engine_end_to_end_on_numpy():
    k_b, flux_b, p_b = _steady_and_transient("cpu", "batched")
    k_f, flux_f, p_f = _steady_and_transient("cpu", "fused")
    assert k_f == pytest.approx(k_b, abs=1e-12)
    assert np.allclose(flux_f, flux_b, rtol=1e-10, atol=0)
    assert np.allclose(p_f, p_b, rtol=1e-12, atol=0)
    assert np.max(p_b) > 1.0 + 1e-4             # the step does move the power


# ---- GPU --------------------------------------------------------------------

@ON_GPU
@pytest.mark.parametrize("q_ang_kind", ["none", "full", "cell"])
@pytest.mark.parametrize("shape,bc", SHAPES + [((200, 200), "vacuum"), ((300, 70), MIXED_BC)])
def test_gpu_fused_sweep_matches_cpu_batched(shape, bc, q_ang_kind):
    n_polar, n_azi = (3, 12) if shape[0] >= 100 else (2, 8)
    cpu = _engine(shape, bc, n_polar=n_polar, n_azi=n_azi)
    gpu = _engine(shape, bc, device="gpu", n_polar=n_polar, n_azi=n_azi)
    assert gpu._fused_wavefront()
    q, q_ang, inc = _inputs(cpu, 9, q_ang_kind)
    ref = _batched_reference(cpu, q, q_ang, inc)
    got = _run(gpu, q, q_ang, inc)
    _compare(got, ref, exact_tol=1e-15, sum_tol=1e-14)


@ON_GPU
@pytest.mark.parametrize("shape,bc", SHAPES)
def test_gpu_fused_sweep_matches_gpu_batched(shape, bc):
    gpu = _engine(shape, bc, device="gpu")
    q, q_ang, inc = _inputs(gpu, 13, "full")
    ref = _batched_reference(gpu, q, q_ang, inc)
    got = _run(gpu, q, q_ang, inc)
    _compare(got, ref, exact_tol=1e-15, sum_tol=1e-14)


@ON_GPU
def test_gpu_steady_and_transient_match_cpu():
    k_c, flux_c, p_c = _steady_and_transient("cpu")
    k_g, flux_g, p_g = _steady_and_transient("gpu")
    # the GPU DSA is an inexact device CG (the CPU's an exact LU): the same
    # fixed point to the solve tolerances, not the same iterates
    assert k_g == pytest.approx(k_c, abs=1e-9)
    assert np.allclose(flux_g, flux_c, rtol=1e-7, atol=0)
    assert np.allclose(p_g, p_c, rtol=1e-8, atol=0)
