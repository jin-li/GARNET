"""The fused one-launch plane sweep of the Cartesian 2D/1D planes (cs-2).

On CuPy, ``CartesianPlanes`` sweeps all planes with garnet.sn's fused
wavefront kernel (cs-1's ``cart_wavefront_sweep`` with a plane dimension:
one block per ordinate and plane) plus the fixed-order ordinate sums, for
the steady sweeps and current sweeps and, new, for the transient's sweeps
with the per-ordinate time source and the angular flux, which ran the
batched per-diagonal wavefront on the GPU before. The NumPy default stays
the batched sweep, unchanged; ``WAVEFRONT_ENGINE = "fused"`` on NumPy runs
the kernel's Python transcription.

CPU checks (no GPU needed):

* The transcription against the batched sweep on stacks with nx != ny, a
  strip (6 x 1), a column (1 x 5), one plane, plane-dependent Sigma_t and
  random sources: steady phi and the four current families to 1e-14; the
  transient sweep with a per-ordinate source (full and one cell field per
  plane) and the angular flux, psi bit-identical once mapped from the
  batched sweep's swept layout to the physical one, phi to 1e-14.
* End to end with the fused engine on NumPy: a steady CartSN2D1DSolver
  (nodal SP3 axial, CMFD current sweeps) and a Crank-Nicolson transient
  with an event (theta re-seed, so the fused engine's cell-to-psi map is
  used) equal the batched ones (k 1e-12, flux 1e-10, power 1e-12), and the
  fused sweep is the only one run.
* "auto" on NumPy is the batched sweep; unknown engines and "atomic" on
  NumPy are refused.

GPU checks (``GARNET_TEST_DEVICE=gpu``): the CUDA kernel against the CPU
batched sweep (psi to 1e-15 relative, phi and currents to 1e-14) up to
100 x 100 x 4 at S3 x 12, against the GPU batched sweep and the old GPU
default (the atomic kernel), and steady k / transient power with the fused
engine against the old GPU path and the CPU. On an AMD device (ROCm) the
atomic kernel is refused, because it hangs the device: there the plane-sweep
test checks the refusal after the batched comparison, and the end-to-end
test takes the batched sweep as the old GPU path (``_old_gpu_engine``).

Breaks checked on 2026-12-27 (results/code-review-2026-12-15/cart-2d1d-gpu/
break_fused_2d1d.py: one line of the fused path recompiled broken in a
scratch process, then put back), each failing the tests named:

* a backward x-face shifted by one cell: the transcription test (J 3.7);
* every plane reads plane 0's source and Sigma_t: transcription (phi 0.85),
  and both end-to-end runs fail in the solver;
* the per-ordinate q_ang plane stride 0: transcription (0.035), the no-psi
  test, the transient run; a cell-field q_ang read from plane 0: transcription;
* the last ordinate dropped from the sums: transcription (0.078), no-psi, and
  both end-to-end runs; the x currents weighted by w eta: transcription
  (1.4), and the steady run fails in its CMFD;
* the transient keeps the batched sweep, or the fused cell-to-psi map
  reverses the planes: the transient run;
* "auto" takes the fused path on NumPy: the engine-selection test; psi
  returned when not asked for: the no-psi test.
"""

import os
import warnings

import numpy as np
import pytest

from garnet import Grid, Kinetics, Material, sn2d1d_stepper
from garnet.backend import asnumpy, get_backend, is_rocm
from garnet.cart_2d1d import CartesianPlanes, CartSN2D1DSolver
from garnet.sn2d1d_stepper import TransientSN2D1DSolver, _cartesian_sweep, _cartesian_sweep_fused

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
ON_GPU = pytest.mark.skipif(DEVICE != "gpu", reason="GPU run only (GARNET_TEST_DEVICE=gpu)")

#: (nx, ny, nz): unequal sides, a strip, a column, one plane, ny > nx
SHAPES = [(7, 5, 3), (6, 1, 2), (1, 5, 2), (4, 4, 1), (3, 8, 2)]


def _planes(shape, device="cpu", n_polar=2, n_azi=8, seed=3, fused=None):
    nx, ny, nz = shape
    rng = np.random.default_rng(seed)
    st = rng.uniform(0.05, 2.0, (2, nz, nx, ny))            # plane-dependent
    zero = 0 * st
    return CartesianPlanes((nx, ny, nz), 1.1, 0.7, st, zero, zero, zero,
                           [[None, None], [None, None]], n_polar=n_polar, n_azi=n_azi,
                           device=device, fused=fused)


def _swept_to_physical(p, psi_sw):
    """(4, M/4, nz, nx ny) swept layout -> (M, nz, nx ny) physical."""
    psi_sw = np.asarray(asnumpy(psi_sw))
    out = np.full((p.M, p.nz, p.nx * p.ny), np.nan)
    for _isw, _jsw, swf, fph in p._diags:
        swf, fph = np.asarray(asnumpy(swf)), np.asarray(asnumpy(fph))
        for qd in range(4):
            for d, m in enumerate(p._qsel[qd]):
                out[m][:, fph[qd]] = psi_sw[qd, d][:, swf]
    assert not np.isnan(out).any()
    return out


def _physical_to_swept(p, qa):
    """(M, nz, nx ny) physical -> (4, M/4, nz, nx ny) swept layout."""
    out = np.full((4, p.M // 4, p.nz, p.nx * p.ny), np.nan)
    for _isw, _jsw, swf, fph in p._diags:
        swf, fph = np.asarray(asnumpy(swf)), np.asarray(asnumpy(fph))
        for qd in range(4):
            for d, m in enumerate(p._qsel[qd]):
                out[qd, d][:, swf] = qa[m][:, fph[qd]]
    assert not np.isnan(out).any()
    return out


def _inputs(p, seed, q_ang_kind):
    """Isotropic source (N,), the fused path's q_ang (physical, or one cell
    field (nz, nx ny)) and the batched path's (the same per ordinate, swept)."""
    rng = np.random.default_rng(seed)
    n2 = p.nx * p.ny
    q = rng.uniform(0.0, 3.0, p.N)
    if q_ang_kind == "none":
        return q, None, None
    if q_ang_kind == "cell":
        qa = rng.uniform(0.0, 1.0, (p.nz, n2))
        return q, qa, _physical_to_swept(p, np.broadcast_to(qa, (p.M, p.nz, n2)))
    qa = rng.uniform(0.0, 1.0, (p.M, p.nz, n2))
    return q, qa, _physical_to_swept(p, qa)


def _sweeps(p, engine, q, qa, g=1):
    """Steady phi + current families, and the transient sweep (phi, psi in
    the physical layout) with the engine's own q_ang layout."""
    xp = p.xp
    p.WAVEFRONT_ENGINE = engine
    try:
        phi, J = p._sweep_currents(g, xp.asarray(q))
        if engine == "fused":
            tphi, psi = _cartesian_sweep_fused(p, g, xp.asarray(q),
                                               None if qa is None else xp.asarray(qa), True)
            psi = np.asarray(asnumpy(psi))
        else:
            tphi, psi = _cartesian_sweep(p, g, xp.asarray(q),
                                         None if qa is None else xp.asarray(qa), True)
            psi = _swept_to_physical(p, psi)
    finally:
        p.WAVEFRONT_ENGINE = "auto"
    out = dict(phi=np.asarray(phi), tphi=np.asarray(asnumpy(tphi)), psi=psi)
    out.update({f"J{i}": np.asarray(asnumpy(j)) for i, j in enumerate(J)})
    return out


def _compare(a, b, exact_tol=0.0, sum_tol=1e-14):
    """psi to exact_tol, phi and the currents (ordinate sums) to sum_tol,
    relative to each field's max."""
    worst = {}
    for key in a:
        scale = max(float(np.max(np.abs(a[key]))), 1e-300)
        worst[key] = float(np.max(np.abs(a[key] - b[key]))) / scale
    for key, d in worst.items():
        tol = exact_tol if key == "psi" else sum_tol
        assert d <= tol, (key, d, tol)
    return worst


# ---- CPU --------------------------------------------------------------------

@pytest.mark.parametrize("q_ang_kind", ["none", "full", "cell"])
@pytest.mark.parametrize("shape", SHAPES)
def test_fused_transcription_matches_batched_plane_sweep(shape, q_ang_kind):
    p = _planes(shape)
    q, qa, qa_sw = _inputs(p, 5, q_ang_kind)
    ref = _sweeps(p, "batched", q, qa_sw)
    got = _sweeps(p, "fused", q, qa)
    _compare(got, ref)
    # not trivial: every current family and the angular flux carry flux, and
    # the planes differ
    assert all(np.max(np.abs(ref[f"J{i}"])) > 0 for i in range(4))
    phi = ref["phi"].reshape(p.nz, -1)
    assert p.nz == 1 or np.max(np.abs(phi[0] - phi[-1])) > 1e-3 * np.max(phi)


def test_fused_sweep_without_psi_or_currents_returns_the_same_phi():
    p = _planes((7, 5, 3))
    q, qa, qa_sw = _inputs(p, 9, "full")
    p.WAVEFRONT_ENGINE = "batched"
    ref = np.asarray(p._sweep_dev(0, q)[0])
    tref, _ = _cartesian_sweep(p, 0, q, qa_sw, False)
    p.WAVEFRONT_ENGINE = "fused"
    got = np.asarray(p._sweep_dev(0, q)[0])
    tgot, psi = _cartesian_sweep_fused(p, 0, q, qa, False)
    assert psi is None
    assert np.allclose(got, ref, rtol=1e-14, atol=0)
    assert np.allclose(tgot, tref, rtol=1e-14, atol=0)


def test_engine_selection_on_numpy(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("fused path entered on NumPy")
    monkeypatch.setattr(CartesianPlanes, "_sweep_wavefront_fused", boom)
    p = _planes((5, 4, 2))
    assert p._wavefront_engine() == "batched"
    q = np.ones(p.N)
    p._sweep_currents(0, q)
    p._sweep_dev(0, q)
    for bad in ("levels", "atomic"):
        p.WAVEFRONT_ENGINE = bad
        with pytest.raises(ValueError):
            p._sweep_dev(0, q)


# ---- end to end on NumPy ------------------------------------------------------

def _materials():
    def mat(st, ss, nsf):
        st, ss = np.array(st), np.array(ss)
        return Material(diffusion=1 / (3 * st), sigma_a=st - ss.sum(axis=1),
                        nu_sigma_f=np.array(nsf), sigma_s=ss, total=st,
                        chi=np.array([1.0, 0.0]))
    return [mat([0.22, 1.0], [[0.19, 0.022], [0.0, 0.88]], [0.009, 0.29]),
            mat([0.25, 1.6], [[0.19, 0.056], [0.0, 1.57]], [0.0, 0.0]),
            mat([0.085, 0.22], [[0.068, 6e-5], [0.0, 0.035]], [0.0, 0.0])]


def _layers(nx=6, ny=5, nz=4):
    mm = np.ones((nx, ny), int)
    mm[1:4, 1:4] = 0
    mm[4, 2] = 2
    out = np.repeat(mm[..., None], nz, axis=2)
    out[..., -1] = 1
    return out


class _Spy:
    """Counts calls of a function while forwarding them."""

    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def __call__(self, *a, **k):
        self.calls += 1
        return self.fn(*a, **k)


def _steady(monkeypatch, engine, device="cpu", **kw):
    monkeypatch.setattr(CartesianPlanes, "WAVEFRONT_ENGINE", engine)
    spy = _Spy(CartesianPlanes._sweep_wavefront_fused)
    monkeypatch.setattr(CartesianPlanes, "_sweep_wavefront_fused",
                        lambda self, *a, **k: spy(self, *a, **k))
    grid = Grid((6, 5, 4), (24.0, 20.0, 20.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = CartSN2D1DSolver(grid, _materials(), _layers(), axial_bc="vacuum", n_polar=1,
                             n_azi=8, axial_solver="sp3", axial_discretization="nodal",
                             device=device, **kw).solve(tol_k=1e-11, tol_source=1e-9)
    assert r.converged
    return r, spy.calls


def _transient(monkeypatch, engine, device="cpu"):
    """Crank-Nicolson, 4 steps of 1 ms: fuel nu Sigma_f ramping up, and at
    2 ms the top layers' fuel Sigma_t up 1 % (an event: restart, theta
    re-seed through t_cell_to_psi)."""
    from garnet.options import TimeControl
    monkeypatch.setattr(CartesianPlanes, "WAVEFRONT_ENGINE", engine)
    spy = _Spy(sn2d1d_stepper._cartesian_sweep_fused)
    monkeypatch.setattr(sn2d1d_stepper, "_cartesian_sweep_fused", spy)
    cell = _Spy(sn2d1d_stepper._Engine2D1D.t_cell_to_psi)
    monkeypatch.setattr(sn2d1d_stepper._Engine2D1D, "t_cell_to_psi",
                        lambda self, f: cell(self, f))
    mats = _materials()
    t_end, t_event = 4e-3, 2e-3
    base = _layers()
    top = base.copy()
    top[..., 2:] = np.where(base[..., 2:] == 0, 3, base[..., 2:])
    cache = {}

    def problem(t):
        key = round(max(float(t), 0.0), 14)
        if key not in cache:
            fuel = mats[0].replace(nu_sigma_f=np.asarray(mats[0].nu_sigma_f)
                                   * (1 + 0.004 * key / t_end))
            dense = fuel.replace(total=np.asarray(mats[0].total) * 1.01,
                                 sigma_a=np.asarray(fuel.sigma_a)
                                 + 0.01 * np.asarray(mats[0].total))
            cache[key] = ([fuel, mats[1], mats[2], dense],
                          base if key <= t_event + 1e-12 else top)
        return cache[key]
    kin = Kinetics(velocities=[2e4, 1e3], beta=[0.0065], decay=[0.08])
    grid = Grid((6, 5, 4), (24.0, 20.0, 20.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = TransientSN2D1DSolver(grid, problem, kin, axial_bc="vacuum", n_polar=1,
                                    n_azi=8, axial_discretization="nodal",
                                    device=device).solve(
            t_end, 1e-3, tol_step=1e-10, steady_kwargs=dict(tol_k=1e-11, tol_source=1e-9),
            bdf_restart_times=[t_event], time=TimeControl(scheme="crank-nicolson"))
    return res, spy.calls, cell.calls


def test_fused_engine_steady_end_to_end_on_numpy(monkeypatch):
    rb, calls_b = _steady(monkeypatch, "batched")
    rf, calls_f = _steady(monkeypatch, "fused")
    assert calls_b == 0 and calls_f >= rf.n_sweeps > 0
    assert rf.k_eff == pytest.approx(rb.k_eff, abs=1e-12)
    assert np.allclose(np.asarray(rf.flux), np.asarray(rb.flux), rtol=1e-10, atol=0)


def test_fused_engine_transient_end_to_end_on_numpy(monkeypatch):
    rb, calls_b, cell_b = _transient(monkeypatch, "batched")
    rf, calls_f, cell_f = _transient(monkeypatch, "fused")
    assert calls_b == 0 and calls_f > 0
    assert cell_b > 0 and cell_f > 0              # the event's theta re-seed ran
    assert rf.k0 == pytest.approx(rb.k0, abs=1e-12)
    assert np.allclose(np.asarray(rf.power), np.asarray(rb.power), rtol=1e-12, atol=0)
    assert np.max(np.asarray(rb.power)) > 1.0 + 1e-4      # the ramp does move the power


# ---- GPU --------------------------------------------------------------------

GPU_SHAPES = SHAPES + [(17, 40, 2), (100, 100, 4)]


def _old_gpu_engine():
    """The GPU sweep from before the fused kernel that the device can run:
    "atomic", or "batched" on ROCm, where ``CartesianPlanes`` refuses the
    atomic kernel (its atomic adds of doubles hang an AMD device)."""
    return "batched" if is_rocm(get_backend("gpu")) else "atomic"


def _quad(shape):
    return (3, 12) if shape[0] >= 100 else (2, 8)


@ON_GPU
@pytest.mark.parametrize("q_ang_kind", ["none", "full", "cell"])
@pytest.mark.parametrize("shape", GPU_SHAPES)
def test_gpu_fused_plane_sweep_matches_cpu_batched(shape, q_ang_kind):
    n_polar, n_azi = _quad(shape)
    cpu = _planes(shape, n_polar=n_polar, n_azi=n_azi)
    gpu = _planes(shape, device="gpu", n_polar=n_polar, n_azi=n_azi)
    q, qa, qa_sw = _inputs(cpu, 9, q_ang_kind)
    ref = _sweeps(cpu, "batched", q, qa_sw)
    got = _sweeps(gpu, "fused", q, qa)
    _compare(got, ref, exact_tol=1e-15, sum_tol=1e-14)


@ON_GPU
@pytest.mark.parametrize("shape", SHAPES + [(17, 40, 2)])
def test_gpu_fused_plane_sweep_matches_the_old_gpu_paths(shape):
    """Against the GPU batched sweep (steady and transient: the transient's
    GPU path before cs-2) and the atomic kernel (the steady GPU default
    before cs-2; FMA contraction and atomic sums, so round-off only). On
    ROCm the atomic kernel must be refused instead of launched."""
    gpu = _planes(shape, device="gpu")
    q, qa, qa_sw = _inputs(gpu, 13, "full")
    ref = _sweeps(gpu, "batched", q, qa_sw)
    got = _sweeps(gpu, "fused", q, qa)
    _compare(got, ref, exact_tol=1e-15, sum_tol=1e-14)
    gpu.WAVEFRONT_ENGINE = "atomic"
    if is_rocm(gpu.xp):
        with pytest.raises(ValueError, match="hangs AMD devices"):
            gpu._sweep_currents(1, gpu.xp.asarray(q))
        return
    phi_a, J_a = gpu._sweep_currents(1, gpu.xp.asarray(q))
    gpu.WAVEFRONT_ENGINE = "auto"
    np.testing.assert_allclose(got["phi"], np.asarray(phi_a), rtol=1e-12, atol=0)
    for i, j in enumerate(J_a):
        scale = np.max(np.abs(got[f"J{i}"]))
        assert np.max(np.abs(got[f"J{i}"] - np.asarray(asnumpy(j)))) <= 1e-12 * scale


@ON_GPU
def test_gpu_steady_and_transient_fused_match_the_old_gpu_path_and_cpu(monkeypatch):
    old = _old_gpu_engine()
    rf, calls_f = _steady(monkeypatch, "fused", device="gpu", cmfd_solver="mg")
    ra, calls_a = _steady(monkeypatch, old, device="gpu", cmfd_solver="mg")
    rc, _ = _steady(monkeypatch, "auto")
    assert calls_f > 0 and calls_a == 0
    assert rf.k_eff == pytest.approx(ra.k_eff, abs=1e-9)
    assert rf.k_eff == pytest.approx(rc.k_eff, abs=2e-8)
    flux_f, flux_c = np.asarray(asnumpy(rf.flux)), np.asarray(asnumpy(rc.flux))
    np.testing.assert_allclose(flux_f / flux_f.max(), flux_c / flux_c.max(),
                               rtol=1e-6, atol=1e-10)
    tf, calls_f, _ = _transient(monkeypatch, "fused", device="gpu")
    ta, calls_a, _ = _transient(monkeypatch, old, device="gpu")
    tc, _, _ = _transient(monkeypatch, "auto")
    assert calls_f > 0 and calls_a == 0
    p_f, p_a, p_c = (np.asarray(asnumpy(t.power)) for t in (tf, ta, tc))
    assert np.allclose(p_f, p_a, rtol=1e-8, atol=0)
    assert np.allclose(p_f, p_c, rtol=1e-7, atol=0)
