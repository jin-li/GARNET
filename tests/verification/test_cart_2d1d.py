"""2D/1D on Cartesian planes (garnet.cart_2d1d).

References independent of the batched sweep: GARNET's single-plane
wavefront S_N (garnet.sn.SNTransportSolver) for the sweep and its currents,
and its 2D eigenvalue for the z-invariant limit.

Negative controls (scratch negcart.py, 2026-12-01): the y streaming term of
the diamond-difference update replaced by the x one -> sweep test misses by
0.65 (tolerance 1e-13 relative); the -x current family's sign flipped -> 2.7;
group transfer dropped -> z-invariant k off by 78,000 pcm (tolerance 2e-9);
nodal drift zeroed -> the FD answer, -194 pcm at 2.5 cm (tolerance 15).
"""

import warnings

import numpy as np
import pytest

from garnet import Grid, Material
from garnet.cart_2d1d import CartSN2D1DSolver, CartesianPlanes
from garnet.sn import SNTransportSolver


def _materials():
    def mat(st, ss, nsf):
        st, ss = np.array(st), np.array(ss)
        return Material(diffusion=1 / (3 * st), sigma_a=st - ss.sum(axis=1),
                        nu_sigma_f=np.array(nsf), sigma_s=ss, total=st,
                        chi=np.array([1.0, 0.0]))
    return [mat([0.22, 1.0], [[0.19, 0.022], [0.0, 0.88]], [0.009, 0.29]),
            mat([0.25, 1.6], [[0.19, 0.056], [0.0, 1.57]], [0.0, 0.0]),
            mat([0.085, 0.22], [[0.068, 6e-5], [0.0, 0.035]], [0.0, 0.0])]


def _lattice(nx=6, ny=5):
    mm = np.ones((nx, ny), int)
    mm[1:4, 1:4] = 0
    mm[4, 2] = 2
    return mm


def test_batched_sweep_matches_the_single_plane_sweep():
    """Every plane of the batched sweep equals garnet.sn's wavefront sweep of
    that plane alone (scalar flux and the four face-current families), for
    random sources and plane-dependent materials."""
    mats = _materials()
    nx, ny, nz, h = 6, 5, 3, 1.3
    rng = np.random.default_rng(4)
    maps = [_lattice(nx, ny), np.roll(_lattice(nx, ny), 1, axis=0), np.ones((nx, ny), int)]
    st = np.stack([np.stack([np.array([m.total[g] for m in mats])[mm] for mm in maps])
                   for g in range(2)])                                    # (G, nz, nx, ny)
    planes = CartesianPlanes((nx, ny, nz), h, h, st, 0 * st, 0 * st, 0 * st,
                             [[None, None], [None, None]], n_polar=2, n_azi=8)
    q = rng.uniform(0.5, 2.0, (nz, nx, ny))
    for g in range(2):
        phi, J = planes._sweep_currents(g, q.ravel())
        phi = phi.reshape(nz, nx, ny)
        for k in range(nz):
            ref = SNTransportSolver(Grid((nx, ny, 1), (nx * h, ny * h, 1.0)), mats,
                                    maps[k].reshape(nx, ny, 1), n_polar=2, n_azi=8,
                                    require_fissile=False)
            p_ref, _, (Jx, Jy) = ref._sweep(q[k], ref.st[g], ref._zero_inc(), currents=True)
            np.testing.assert_allclose(phi[k], np.asarray(p_ref), rtol=1e-13, atol=1e-14)
            for fam, ref_J in zip(J, (Jx[1:], -Jx[:-1], Jy[:, 1:], -Jy[:, :-1])):
                np.testing.assert_allclose(np.asarray(fam)[k], np.asarray(ref_J),
                                           rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("eigen", ["wielandt", "power"])
def test_z_invariant_reflective_layers_recover_the_2d_cartesian_solver(eigen):
    """Identical layers, reflective ends: no axial leakage, every plane is the
    2D problem of garnet.sn (diamond differencing, same quadrature)."""
    mats = _materials()
    mm = _lattice()
    nx, ny, nz, h = mm.shape + (3, 5.0)
    k2 = SNTransportSolver(Grid((nx, ny, 1), (nx * h, ny * h, 1.0)), mats,
                           mm.reshape(nx, ny, 1), n_polar=2, n_azi=8).solve(
        tol_k=1e-11, tol_source=1e-10).k_eff
    for disc in ("fd", "nodal"):
        s = CartSN2D1DSolver(Grid((nx, ny, nz), (nx * h, ny * h, 15.0)), mats,
                             np.repeat(mm[..., None], nz, axis=2), axial_bc="reflective",
                             n_polar=2, n_azi=8, cmfd_eigen=eigen, axial_discretization=disc)
        r = s.solve(tol_k=1e-11, tol_source=1e-9)
        assert r.converged
        assert r.k_eff == pytest.approx(k2, abs=2e-9)


def test_a_diverging_cmfd_group_solve_rejects_the_step_instead_of_ending_the_solve():
    """Every CMFD group solve raises, as the "mg" BiCGStab did on the C5G7
    full core at one cell per pin (negative diamond-difference fluxes in the
    vacuum corners, residual 1.7e4, 2026-12-02): each CMFD step and the
    diffusion start are rejected, the outer iteration goes on unaccelerated
    and still reaches the 2D garnet.sn eigenvalue of the z-invariant case.
    Negative control (results/c5g7-fix/negative_control_group_solve.py): the
    pre-fix garnet.sn_2d1d lets the RuntimeError end the solve."""
    mats = _materials()
    mm = _lattice()
    nx, ny, nz, h = mm.shape + (3, 5.0)
    k2 = SNTransportSolver(Grid((nx, ny, 1), (nx * h, ny * h, 1.0)), mats,
                           mm.reshape(nx, ny, 1), n_polar=2, n_azi=8).solve(
        tol_k=1e-11, tol_source=1e-10).k_eff

    def build():
        return CartSN2D1DSolver(Grid((nx, ny, nz), (nx * h, ny * h, 15.0)), mats,
                                np.repeat(mm[..., None], nz, axis=2), axial_bc="reflective",
                                n_polar=2, n_azi=8, cmfd_eigen="power")

    def diverging(A):
        def solve(b):
            raise RuntimeError("BiCGStab failed to converge (test)")
        return solve
    ok = build().solve(tol_k=1e-10, tol_source=1e-8)
    s = build()
    s._cmfd_solver = diverging
    r = s.solve(tol_k=1e-10, tol_source=1e-8, max_outer=2000)
    assert r.converged
    assert s.cmfd_group_solve_failures >= r.outer_iterations      # every step rejected
    assert r.outer_iterations > ok.outer_iterations + 5            # CMFD really bypassed (21 vs 10)
    assert r.k_eff == pytest.approx(k2, abs=1e-8)


def test_a_face_with_a_negative_flux_sum_rejects_the_cmfd_step_before_any_solve():
    """The drift J / (phi_s + phi_n) is undefined when phi_s + phi_n <= 0
    (diamond differencing in the C5G7 vacuum corners): StackedCMFD flags it
    and eigensolve returns the input untouched, ok = False, without a single
    shifted solve -- before the guard the matrix overflowed (1e30 / NaN) and
    FGMRES raised LinAlgError (job 468354, 2026-12-02). The flat flux with
    Marshak currents is defined, and the same face flipped back is defined.
    Negative controls (results/c5g7-fix/negative_control_undefined_drift.py):
    no flag in matrix() -> drift_defined() stays True; no check in
    eigensolve -> it runs shifted solves on the overflowed operator."""
    mats = _materials()
    mm = _lattice()
    nx, ny, nz, h = mm.shape + (3, 5.0)
    s = CartSN2D1DSolver(Grid((nx, ny, nz), (nx * h, ny * h, 15.0)), mats,
                         np.repeat(mm[..., None], nz, axis=2), axial_bc="reflective",
                         n_polar=2, n_azi=8)
    c = s._device_cmfd()
    G, N = s.G, c.N
    J = [c.marshak_currents(g) for g in range(G)]
    ones = np.ones(N)
    flat = [c.matrix(g, ones, J[g]) for g in range(G)]
    assert c.drift_defined()
    _, k_flat, ok, _ = c.eigensolve(flat, [ones] * G, 1.0, 1e-6)
    assert ok and np.isfinite(k_flat)
    jb, s_, n_ = c._both[0]
    p = ones.copy()
    p[s_[0]] = p[n_[0]] = -0.5                    # one interior face, phi_s + phi_n = -1
    broken = [c.matrix(g, p, J[g]) for g in range(G)]
    assert not c.drift_defined()
    before = dict(c.iterations)
    phi0 = [p.copy() for _ in range(G)]
    out, k, ok, its = c.eigensolve(broken, phi0, 1.0, 1e-6)
    assert not ok and its == 0 and k == 1.0
    assert all(x is y for x, y in zip(out, phi0))
    assert c.iterations == before                  # no shifted solve, no FGMRES
    p[s_[0]] = p[n_[0]] = 0.5
    [c.matrix(g, p, J[g]) for g in range(G)]
    assert c.drift_defined()


@pytest.mark.parametrize("axial", ["diffusion", "sp3"])
def test_nodal_thick_layers_match_fd_thin_layers(axial):
    """A small, radially very leaky core (24 x 20 cm, k ~ 0.54) with 10 cm
    axial reflectors and a partial rod, vacuum ends: the nodal solve at
    2.5 cm layers agrees with FD extrapolated in the layer thickness (64 /
    128 layers, Richardson; increments 73 / 22 pcm at 32 / 64 / 128) where
    FD at 2.5 cm is far off. Measured (pcm): nodal +7.1 / +9.1 (diffusion /
    SP3; flux-shape transverse leakage +72 / +73), FD -245 / -194; at 5 cm
    layers nodal +71 / +62 (FD +50 / +163, by error cancellation)."""
    mats = _materials()
    nx, ny, h, H = 6, 5, 4.0, 40.0

    def run(nz, disc):
        zc = (np.arange(nz) + 0.5) * H / nz
        mm = np.repeat(_lattice(nx, ny)[..., None], nz, axis=2)
        mm[..., (zc < 10) | (zc > 30)] = 1
        mm[2, 2, zc > 20] = 2
        s = CartSN2D1DSolver(Grid((nx, ny, nz), (nx * h, ny * h, H)), mats, mm,
                             axial_bc="vacuum", n_polar=1, n_azi=8, axial_solver=axial,
                             axial_discretization=disc)
        r = s.solve(tol_k=1e-10, tol_source=1e-8)
        assert r.converged
        return r.k_eff
    k1, k2 = run(64, "fd"), run(128, "fd")
    ref = k2 + (k2 - k1) / 3.0
    assert abs(run(16, "nodal") - ref) * 1e5 < 15.0
    assert abs(run(16, "fd") - ref) * 1e5 > 100.0


def test_gpu_matches_cpu():
    try:
        import cupy as cp
    except ImportError:
        pytest.skip("CuPy or its GPU runtime is unavailable")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    mats = _materials()
    nz = 4
    mm = np.repeat(_lattice()[..., None], nz, axis=2)
    mm[..., -1] = 1
    kw = dict(axial_bc="vacuum", n_polar=1, n_azi=8, axial_solver="sp3",
              axial_discretization="nodal")
    grid = Grid((6, 5, nz), (24.0, 20.0, 20.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cpu = CartSN2D1DSolver(grid, mats, mm, **kw).solve(tol_k=1e-11, tol_source=1e-9)
        gpu = CartSN2D1DSolver(grid, mats, mm, device="gpu", cmfd_solver="mg", **kw).solve(
            tol_k=1e-11, tol_source=1e-9)
    assert cpu.converged and gpu.converged
    assert gpu.k_eff == pytest.approx(cpu.k_eff, abs=2e-8)
    np.testing.assert_allclose(gpu.flux / gpu.flux.max(), cpu.flux / cpu.flux.max(),
                               rtol=1e-6, atol=1e-10)


def test_auto_drift_relaxation_converges_the_void_channel():
    """Takeda case 1 (void channel), 2.5 cm cells, 5 cm planes, nodal SP5:
    the lagged nodal drift oscillates with period 2 and grows in the void
    columns (near-singular thermal column problems). axial_drift_relaxation
    "auto" detects the non-contracting alternation and relaxes (0.65): 21
    outers, the same k as a fixed 0.65 relaxation; unrelaxed (the negative
    control) no convergence in 40 outers, k 27 pcm off. SP3: 13 outers with
    the switch against 19 without, same k."""
    from garnet.benchmarks.takeda import build_takeda1_cartesian
    p = build_takeda1_cartesian(case=1, cells_per_5cm=2, dz=5.0)

    def solve(axial, w):
        s = CartSN2D1DSolver(p.grid, p.materials, p.material_map, axial_bc="vacuum",
                             n_polar=2, n_azi=16, axial_solver=axial,
                             axial_discretization="nodal", axial_drift_relaxation=w)
        return s, s.solve(tol_k=1e-8, tol_source=1e-7, max_outer=40)
    s, auto = solve("sp5", "auto")
    assert auto.converged and s.drift_relaxation_switches == 1
    _, fixed = solve("sp5", 0.65)
    assert fixed.converged and auto.k_eff == pytest.approx(fixed.k_eff, abs=2e-7)
    _, plain = solve("sp5", 1.0)
    assert not plain.converged


@pytest.mark.parametrize("blocks", ["direction", "quadrant"])
@pytest.mark.parametrize("shape", [(6, 5, 3), (17, 40, 2)])
def test_gpu_fused_sweep_matches_the_wavefront_sweep(shape, blocks):
    """GPU: both fused sweep kernels -- a block per (direction, plane) with
    atomic accumulation, and a block per (quadrant, plane) writing partial
    arrays without atomic adds -- equal the vectorized wavefront sweep, scalar
    flux and the four current families, for random sources and plane-dependent
    materials, nx != ny, over repeated sweeps (the quadrant kernel keeps its
    scratch between sweeps). The default is "direction" on CUDA and "quadrant"
    on ROCm, where the atomic adds of doubles stalled an AMD device on larger
    grids, so "direction" is not run there.

    Negative controls on the quadrant kernel (2026-12-11; relative misses,
    the correct kernel agrees to 4e-16): last direction of each quadrant
    dropped, flux 1e-1; weights of another direction, flux 4e-1 (currents
    exact); edge scratch shared by the blocks of a plane, flux 3e+4; edge
    fluxes not reset between sweeps, flux 4e-1 from the second sweep on (the
    first is exact); x outflow face on the wrong side, currents 2 (flux
    exact)."""
    try:
        import cupy as cp
    except ImportError:
        pytest.skip("CuPy or its GPU runtime is unavailable")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    from garnet.backend import is_rocm
    nx, ny, nz = shape
    rng = np.random.default_rng(7)
    st = rng.uniform(0.05, 2.0, (2, nz, nx, ny))
    zero = 0 * st
    kw = dict(n_polar=2, n_azi=16, device="gpu")
    args = ((nx, ny, nz), 1.1, 0.7, st, zero, zero, zero, [[None, None], [None, None]])
    assert CartesianPlanes(*args, **kw).fused_blocks == ("quadrant" if is_rocm(cp) else "direction")
    if blocks == "direction" and is_rocm(cp):
        pytest.skip("the atomic-add kernel can stall an AMD device")
    fused = CartesianPlanes(*args, fused=True, fused_blocks=blocks, **kw)
    vect = CartesianPlanes(*args, fused=False, **kw)
    assert fused.fused_blocks == blocks and vect.fused_blocks is None
    for g in range(2):
        q = rng.uniform(0.0, 3.0, nx * ny * nz)
        pf, Jf = fused._sweep_currents(g, q)
        pv, Jv = vect._sweep_currents(g, q)
        np.testing.assert_allclose(pf, pv, rtol=1e-12, atol=1e-14)
        for a, b in zip(Jf, Jv):
            np.testing.assert_allclose(cp.asnumpy(a), cp.asnumpy(b), rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(cp.asnumpy(fused._sweep_dev(g, cp.asarray(q))[0]), pv,
                                   rtol=1e-12, atol=1e-14)
