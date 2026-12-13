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
from garnet.sn import SNTransportSolver, quadrature_2d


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


# ---- reflective radial sides ---------------------------------------------------
R, V = "reflective", "vacuum"


def _mirrored(a, x, y):
    """``a`` (..., nx, ny) and its mirror images about x = 0 and/or y = 0 (the
    given part sits at positive x and y)."""
    if x:
        a = np.concatenate([a[..., ::-1, :], a], axis=-2)
    if y:
        a = np.concatenate([a[..., ::-1], a], axis=-1)
    return a


def test_reflection_plan_orders_every_quadrant_after_its_mirror():
    """Every combination of sides: a quadrant is swept after the quadrants
    whose leaving flux it takes; an axis has cuts (two, one per quadrant
    entering at its upper side) exactly when both of its sides reflect."""
    from itertools import product

    from garnet.cart_2d1d import reflection_plan
    for x0, x1, y0, y1 in product((V, R), repeat=4):
        stages, inflow, cuts = reflection_plan(((x0, x1), (y0, y1)))
        assert sorted(q for stage in stages for q in stage) == [0, 1, 2, 3]
        level = {q: n for n, stage in enumerate(stages) for q in stage}
        for q, sources in enumerate(inflow):
            for src in sources:
                if src is not None and src[0] == "mirror":
                    assert level[src[1]] < level[q]
        assert sorted(axis for axis, _q, _m in cuts) == (
            [0, 0] * (x0 == x1 == R) + [1, 1] * (y0 == y1 == R))
        n_reflective = [x0, x1, y0, y1].count(R)
        assert sum(src is not None for s in inflow for src in s) == 2 * n_reflective


@pytest.mark.parametrize("sides", ["x0 y0", "x0", "y0", "x1 y1", "x1 y0"])
def test_reflective_sweep_equals_the_mirrored_whole_with_vacuum_sides(sides):
    """One reflective side per axis: the sweep of a part with reflective
    sides equals, cell by cell and face by face, the sweep of the whole made
    of the part and its mirror images, with vacuum sides and the mirrored
    source. The whole never enters the reflective code. Random cross
    sections and sources, plane-dependent.

    Broken on purpose (scratch negctl_refl.sh, 2026-12-11; tolerance 1e-12;
    the correct sweep agrees to 6e-16): the directions of a quadrant in index
    order instead of mirror order -> the constructor refuses the quadrature,
    and with that guard off the flux misses by 8e-3 to 1e-1; the entering
    flux taken from the quadrant mirrored in the other axis -> the plan is
    circular and is refused; all four quadrants swept in one stage (the
    mirror not yet swept) -> 2e-1 to 6e-1; no entering current on the inflow
    sides -> flux exact, net current through the reflective sides 0.3 to 0.4
    where it must vanish."""
    rng = np.random.default_rng(1)
    nx, ny, nz, hx, hy = 5, 4, 2, 1.3, 0.9
    st = rng.uniform(0.1, 2.0, (2, nz, nx, ny))
    q = rng.uniform(0.2, 2.0, (nz, nx, ny))
    none = [[None, None], [None, None]]
    ux, uy = "x" in sides, "y" in sides
    # an upper reflective side is the lower one of the problem turned around
    fx, fy = (-1 if "x1" in sides else 1), (-1 if "y1" in sides else 1)
    bc = ((R if "x0" in sides else V, R if "x1" in sides else V),
          (R if "y0" in sides else V, R if "y1" in sides else V))
    part = CartesianPlanes((nx, ny, nz), hx, hy, st, 0 * st, 0 * st, 0 * st, none,
                           n_polar=2, n_azi=8, bc=bc)
    assert part.n_boundary == 0
    st_w = _mirrored(st[..., ::fx, ::fy], ux, uy)
    q_w = _mirrored(q[..., ::fx, ::fy], ux, uy)
    whole = CartesianPlanes(st_w.shape[2:] + (nz,), hx, hy, st_w, 0 * st_w, 0 * st_w,
                            0 * st_w, none, n_polar=2, n_azi=8)
    sl = (slice(None), slice(nx if ux else 0, None), slice(ny if uy else 0, None))
    for g in range(2):
        phi, J = part._sweep_currents(g, q.ravel())
        phi_w, J_w = whole._sweep_currents(g, q_w.ravel())
        np.testing.assert_allclose(phi.reshape(q.shape)[..., ::fx, ::fy],
                                   phi_w.reshape(q_w.shape)[sl], rtol=1e-12)
        # families (+x, -x, +y, -y): a turned axis swaps its two families
        order = ([1, 0] if fx < 0 else [0, 1]) + ([3, 2] if fy < 0 else [2, 3])
        for k, kw_ in enumerate(order):
            ref = np.asarray(J_w[kw_])[sl]
            np.testing.assert_allclose(np.asarray(J[k])[..., ::fx, ::fy], ref,
                                       rtol=1e-12, atol=1e-13 * np.abs(ref).max())
    # no net current through a reflective side
    Jx, Jy = part._sweep_planes(0, q.ravel(), currents=True)[1]
    scale = np.abs(Jx).max()
    for side, face in (("x0", Jx[:, 0]), ("x1", Jx[:, -1]), ("y0", Jy[:, :, 0]),
                       ("y1", Jy[:, :, -1])):
        if side in sides:
            assert np.abs(face).max() < 1e-13 * scale


@pytest.mark.parametrize("bc", [R, ((R, R), (V, V)), ((V, R), (R, R)), ((R, R), (R, V))])
def test_doubly_reflective_sweep_fixed_point_matches_garnet_sn(bc):
    """Both sides of an axis reflective: the entering flux at the cut is an
    argument of the sweep (``_sweep_boundary``). Passing back what it returns
    until nothing changes gives the reflected solution of a fixed source;
    that fixed point (flux, currents) equals the one of garnet.sn's sweep
    with its own reflection of all four sides, plane by plane.

    Broken on purpose (2026-12-11; tolerance 1e-10): the returned boundary
    vector taken from the quadrant that enters at the cut instead of its
    mirror -> flux 3e-2 to 2e-1; its (edge cell, direction) axes transposed ->
    6e-2 to 1e-1. The cross sections are four times the materials' so that
    400 passes settle to 1e-12."""
    mats = _materials()
    nx, ny, nz, h = 6, 5, 2, 1.3
    rng = np.random.default_rng(6)
    maps = [_lattice(nx, ny), np.roll(_lattice(nx, ny), 1, axis=0)]
    thick = 4.0                 # absorbing enough for the passes to settle in a few hundred
    st = thick * np.stack([np.stack([np.array([m.total[g] for m in mats])[mm] for mm in maps])
                           for g in range(2)])
    planes = CartesianPlanes((nx, ny, nz), h, h, st, 0 * st, 0 * st, 0 * st,
                             [[None, None], [None, None]], n_polar=2, n_azi=8, bc=bc)
    assert planes.n_boundary > 0
    q = rng.uniform(0.5, 2.0, (nz, nx, ny))
    for g in range(2):
        b = np.zeros(planes.n_boundary)
        for _ in range(400):
            _, b = planes._sweep_boundary(g, q.ravel(), b)
        planes._b[g] = b
        phi, J = planes._sweep_currents(g, q.ravel())
        np.testing.assert_allclose(planes._b[g], b, rtol=1e-12, atol=1e-13)   # a fixed point
        phi = phi.reshape(nz, nx, ny)
        for k in range(nz):
            ref = SNTransportSolver(Grid((nx, ny, 1), (nx * h, ny * h, 1.0)), mats,
                                    maps[k].reshape(nx, ny, 1), n_polar=2, n_azi=8,
                                    require_fissile=False, bc=bc)
            inc = ref._zero_inc()
            for _ in range(400):
                inc = ref._reflect(ref._sweep(q[k], thick * ref.st[g], inc)[1])
            p_ref, _, (Jx, Jy) = ref._sweep(q[k], thick * ref.st[g], inc, currents=True)
            np.testing.assert_allclose(phi[k], np.asarray(p_ref), rtol=1e-10)
            scale = max(np.abs(np.asarray(Jx)).max(), np.abs(np.asarray(Jy)).max())
            for fam, ref_J in zip(J, (Jx[1:], -Jx[:-1], Jy[:, 1:], -Jy[:, :-1])):
                np.testing.assert_allclose(np.asarray(fam)[k], np.asarray(ref_J),
                                           rtol=1e-10, atol=1e-11 * scale)


@pytest.mark.parametrize("coarse", [1, 2])
def test_reflective_quarter_eigenvalue_equals_the_whole(coarse):
    """A quarter with reflective inner sides against the whole lattice with
    vacuum sides (which never enters the reflective code): same k and the
    same flux in the quarter, 3D with axial leakage and SP3, with the CMFD on
    the transport mesh and on 2 x 2 blocks.

    Broken on purpose (2026-12-11; tolerance on k 2e-9): all four quadrants
    swept in one stage -> k off by 0.245; the directions in index order ->
    k off by 207 pcm; no entering current on the inflow sides -> the CMFD
    balance is wrong and the solve does not converge. Marshak leakage kept
    on the reflective sides of the diffusion start, or vacuum sides in the
    DSA operator, change the path and not the answer; the first is checked
    by test_reflective_diffusion_start_has_no_leakage, the second by
    test_reflective_dsa_operator_has_no_leakage_through_reflective_sides."""
    mats = _materials()
    mm = np.ones((6, 6), int)
    mm[:4, :3] = 0
    mm[4, 1] = 2
    whole_map = _mirrored(mm, True, True)
    nz, h, dz = 3, 2.0, 4.0
    kw = dict(axial_bc="vacuum", n_polar=2, n_azi=8, axial_solver="sp3",
              cmfd_coarsening=coarse)
    tol = dict(tol_k=1e-10, tol_source=1e-9, max_outer=200)
    whole = CartSN2D1DSolver(Grid((12, 12, nz), (12 * h, 12 * h, nz * dz)), mats,
                             np.repeat(whole_map[:, :, None], nz, axis=2), **kw)
    rw = whole.solve(**tol)
    part = CartSN2D1DSolver(Grid((6, 6, nz), (6 * h, 6 * h, nz * dz)), mats,
                            np.repeat(mm[:, :, None], nz, axis=2),
                            radial_bc=((R, V), (R, V)), **kw)
    rp = part.solve(**tol)
    assert rw.converged and rp.converged and rp.cmfd_failures == 0
    assert abs(rp.k_eff - rw.k_eff) < 2e-9
    fw = rw.flux[:, 6:, 6:]
    np.testing.assert_allclose(rp.flux / rp.flux.sum(), fw / fw.sum(), rtol=2e-7)


@pytest.mark.parametrize("coarse", [1, 2])
def test_reflective_diffusion_start_has_no_leakage(coarse):
    """All sides reflective, one material: the diffusion start is the
    infinite medium, k = k_inf and a flat flux, on the transport mesh and on
    the coarse CMFD mesh; so is the converged transport solution.

    Broken on purpose (2026-12-11; tolerance 1e-7 k_inf, k_inf = 2.072): the
    Marshak current kept on the reflective sides -> start k 0.171 on the
    transport mesh; kept on the coarse mesh's own boundary families only ->
    0.192 with 2 x 2 blocks (the transport-mesh case passes). The boundary
    vector not kept after the within-group solve -> the transport solve does
    not converge."""
    m = _materials()[0]
    st, ss, nsf = np.asarray(m.total), np.asarray(m.sigma_s), np.asarray(m.nu_sigma_f)
    # two groups, fission neutrons born in group 1, no upscatter
    r1, r2 = st[0] - ss[0, 0], st[1] - ss[1, 1]
    k_inf = nsf[0] / r1 + nsf[1] * ss[0, 1] / (r1 * r2)
    s = CartSN2D1DSolver(Grid((6, 4, 2), (9.0, 6.0, 4.0)), [m], np.zeros((6, 4, 2), int),
                         axial_bc="reflective", radial_bc=R, n_polar=2, n_azi=8,
                         cmfd_coarsening=coarse)
    phi, k = s._diffusion_start()
    assert abs(k - k_inf) < 1e-7 * k_inf
    for x in phi:
        assert np.ptp(x) < 1e-6 * np.abs(x).max()
    r = s.solve(tol_k=1e-10, tol_source=1e-9)
    assert r.converged and abs(r.k_eff - k_inf) < 1e-8 * k_inf


def test_gpu_reflective_sweep_matches_the_wavefront_sweep():
    """The fused quadrant kernel, launched stage by stage, against the
    vectorized sweep on the host for all sixteen combinations of sides:
    scalar flux, the four current families and the boundary vector, from
    random sources and random entering fluxes.

    Broken on purpose (2026-12-11; tolerance 1e-11; the correct kernel
    agrees to 8e-16): the kernel's entering current dropped -> flux exact,
    net current through the reflective sides 0.3; the mirror's edge fluxes
    not copied -> flux 4e-1; the kernel ignoring the quadrant list of its
    stage -> 8e-1; the boundary vector read from the quadrant that enters at
    the cut -> that vector off by a factor 2e+2."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    from itertools import product
    rng = np.random.default_rng(2)
    for nx, ny, nz in ((6, 5, 3), (17, 40, 2)):
        st = rng.uniform(0.05, 2.0, (2, nz, nx, ny))
        zero = 0 * st
        args = ((nx, ny, nz), 1.1, 0.7, st, zero, zero, zero, [[None, None], [None, None]])
        for x0, x1, y0, y1 in product((V, R), repeat=4):
            bc = ((x0, x1), (y0, y1))
            host = CartesianPlanes(*args, n_polar=2, n_azi=16, bc=bc)
            dev = CartesianPlanes(*args, n_polar=2, n_azi=16, bc=bc, device="gpu",
                                  fused_blocks="quadrant")
            assert dev.fused and dev.n_boundary == host.n_boundary
            for g in range(2):
                q = rng.uniform(0.0, 3.0, nx * ny * nz)
                b = rng.uniform(0.0, 2.0, host.n_boundary)
                host._b[g], dev._b[g] = b.copy(), cp.asarray(b)
                ph, Jh = host._sweep_currents(g, q)
                pd, Jd = dev._sweep_currents(g, q)
                def same(a, c):
                    c = np.asarray(c)
                    np.testing.assert_allclose(cp.asnumpy(cp.asarray(a)), c, rtol=1e-11,
                                               atol=1e-12 * np.abs(c).max() if c.size else 0)
                same(pd, ph)
                for a, c in zip(Jd, Jh):
                    same(a, c)
                same(dev._b[g], host._b[g])
                p2, b2 = dev._sweep_boundary(g, cp.asarray(q), cp.asarray(b))
                p3, b3 = host._sweep_boundary(g, q, b)
                same(p2, p3)
                same(b2, b3)
    with pytest.raises(ValueError, match="quadrant"):
        CartesianPlanes(*args, n_polar=2, n_azi=16, bc=R, device="gpu", fused_blocks="direction")


def test_reflective_dsa_operator_has_no_leakage_through_reflective_sides():
    """The planar DSA operator of a group applied to a flat flux gives the
    removal alone on every cell that touches no vacuum side, and more on the
    cells of a vacuum side. The DSA only speeds the within-group solve up, so
    no eigenvalue test sees its boundary law.

    Broken on purpose (2026-12-11; tolerance 1e-12 of the removal): vacuum
    sides passed to the operator whatever the solver's sides are -> the cells
    of the reflective sides are off by up to 21 times the removal."""
    mats = _materials()
    nx, ny, nz, h = 6, 5, 2, 1.3
    st = np.stack([np.full((nz, nx, ny), m) for m in mats[0].total])
    ss = np.stack([np.full((nz, nx, ny), mats[0].sigma_s[g, g]) for g in range(2)])
    for bc in ("reflective", (("reflective", "vacuum"), ("vacuum", "reflective"))):
        planes = CartesianPlanes((nx, ny, nz), h, h, st, ss, 0 * st, 0 * st,
                                 [[None, None], [None, None]], n_polar=2, n_azi=8, bc=bc)
        (x0, x1), (y0, y1) = planes.bc
        open_cell = np.zeros((nz, nx, ny), bool)
        if x0 == "vacuum":
            open_cell[:, 0, :] = True
        if x1 == "vacuum":
            open_cell[:, -1, :] = True
        if y0 == "vacuum":
            open_cell[:, :, 0] = True
        if y1 == "vacuum":
            open_cell[:, :, -1] = True
        for g in range(2):
            rem = (st[g] - ss[g]) * h * h
            out = (planes._dsa_matrix(g) @ np.ones(planes.N)).reshape(nz, nx, ny)
            scale = out[0, 2, 2] / rem[0, 2, 2]          # the operator's own normalisation
            assert abs(scale - 1.0) < 1e-12 or abs(scale - 1.0 / (h * h)) < 1e-12
            np.testing.assert_allclose(out[~open_cell], scale * rem[~open_cell], rtol=1e-12)
            if open_cell.any():
                assert (out[open_cell] > (1.0 + 1e-3) * scale * rem[open_cell]).all()


def test_radial_bc_is_validated():
    grid = Grid((4, 4, 2), (4.0, 4.0, 2.0))
    for bad in ("periodic", ((R, V),), ((R, V), (R, "albedo"))):
        with pytest.raises(ValueError, match="radial_bc"):
            CartSN2D1DSolver(grid, _materials(), np.zeros((4, 4, 2), int), radial_bc=bad)


# ---- anisotropic (P1) scattering ------------------------------------------------

def _p1_materials(p1=True):
    """_materials with upscatter and P1 moments (mean cosine per from-group
    times the P0 row, so group-to-group P1 too); the true total."""
    def mat(st, ss, nsf, mubar):
        st, ss = np.array(st), np.array(ss)
        mom = np.stack([ss, np.array(mubar)[:, None] * ss]) if p1 else None
        return Material(diffusion=1 / (3 * st), sigma_a=st - ss.sum(axis=1),
                        nu_sigma_f=np.array(nsf), sigma_s=ss, total=st,
                        chi=np.array([1.0, 0.0]), sigma_s_moments=mom)
    return [mat([0.22, 1.0], [[0.19, 0.022], [0.002, 0.88]], [0.009, 0.29], [0.5, 0.2]),
            mat([0.25, 1.6], [[0.19, 0.056], [0.01, 1.57]], [0.0, 0.0], [0.6, 0.3]),
            mat([0.085, 0.22], [[0.068, 6e-5], [0.0, 0.035]], [0.0, 0.0], [0.3, 0.1])]


def _slab_p1_reference(mats, slab, h, sides, n_polar, n_azi, tol=1e-13):
    """k and scalar flux (G, n) of a slab by 1D diamond-difference S_N over
    the direction cosines mu of the 2D product set (weights as there), with
    the P1 source 3 mu sum_g' Sigma_s1(g' -> g) J_g' written out; power
    iteration, within-group source iteration, groups Gauss-Seidel."""
    mu, eta, w = (np.asarray(v) for v in quadrature_2d(n_polar, n_azi))
    G, n, M = 2, len(slab), len(mu)
    st = np.array([mats[i].total for i in slab]).T
    s0 = np.array([mats[i].sigma_s_moments[0] for i in slab])
    s1 = np.array([mats[i].sigma_s_moments[1] for i in slab])
    nsf = np.array([mats[i].nu_sigma_f for i in slab]).T
    mirror = np.array([np.argmin(np.abs(mu + mu[m]) + np.abs(eta - eta[m])) for m in range(M)])
    pos, neg = mu > 0, mu < 0
    a = 2 * np.abs(mu) / h

    def sweep(g, q):
        psi = np.zeros((M, n))

        def run(sel, cells, e):
            for c in cells:
                psi[sel, c] = (q[sel, c] + a[sel] * e) / (st[g, c] + a[sel])
                e = 2 * psi[sel, c] - e
            return e
        out = np.zeros(M)
        if sides[0] == R:        # leave through the reflective low side first
            out[neg] = run(neg, range(n - 1, -1, -1), np.zeros(neg.sum()))
            run(pos, range(n), out[mirror][pos])
        else:
            out[pos] = run(pos, range(n), np.zeros(pos.sum()))
            run(neg, range(n - 1, -1, -1),
                out[mirror][neg] if sides[1] == R else np.zeros(neg.sum()))
        return psi
    phi, J, k = np.ones((G, n)), np.zeros((G, n)), 1.0
    for _ in range(2000):
        F, phi_old, k_old = (nsf * phi).sum(axis=0), phi.copy(), k
        for g in range(G):
            for _ in range(5000):
                q0 = (g == 0) * F / k + sum(s0[:, gf, g] * phi[gf] for gf in range(G))
                q1 = sum(s1[:, gf, g] * J[gf] for gf in range(G))
                psi = sweep(g, q0[None, :] + 3 * mu[:, None] * q1[None, :])
                new, Jn = w @ psi, (w * mu) @ psi
                d = max(np.abs(new - phi[g]).max(), np.abs(Jn - J[g]).max())
                phi[g], J[g] = new, Jn
                if d < tol * np.abs(new).max():
                    break
        k = k * (nsf * phi).sum() / F.sum()
        if abs(k - k_old) < tol and np.abs(phi - phi_old).max() < 10 * tol * np.abs(phi).max():
            return k, phi
    raise RuntimeError("the slab reference did not converge")


@pytest.mark.parametrize("sides", [(R, V), (V, V)])
@pytest.mark.parametrize("axis", [0, 1])
def test_p1_slab_matches_a_one_dimensional_sn_reference(axis, sides):
    """P1 scattering (two groups, upscatter, group-to-group P1) on a slab
    that varies along ``axis``, both sides of the other axis reflective, one
    plane with reflective ends: the diamond-difference solution is then the
    1D one over the same direction cosines, the reference of
    _slab_p1_reference (independent of the sweep, the harmonic basis and the
    Krylov solve). Both sides of the uniform axis reflective puts the
    entering flux among the Krylov unknowns next to the flux moments.

    The P1 terms change k by 5,000 (vacuum sides) and 13,000 pcm here.
    Broken on purpose (2026-12-12; tolerance on k 1e-10, the correct code
    agrees to 1e-12): the angular source without the (2l+1) factor -> k off
    by 0.035 to 0.095; no angular source -> 0.05 to 0.13; flux moments not
    mapped back from the swept order -> 0.053; moments with |mu|, |eta| ->
    0.028 to 0.61; the angular source taken at the wrong cells in three
    quadrants, or the reflective-cut Krylov solve without the within-group
    P1 scattering -> no convergence. The DSA with D = 1/(3 Sigma_t) instead
    of 1/(3 (Sigma_t - Sigma_s1,gg)) changes the path, not the answer."""
    mats = _p1_materials()
    slab = [0, 0, 1, 2, 0, 1, 1, 0]
    n, h, width, npol, naz = len(slab), 1.5, 3, 2, 8
    mm = np.repeat(np.array(slab)[:, None], width, axis=1)
    shape, bc = (n, width), (sides, (R, R))
    if axis == 1:
        mm, shape, bc = mm.T, (width, n), ((R, R), sides)
    grid = Grid(shape + (1,), (shape[0] * h, shape[1] * h, 5.0))
    kw = dict(axial_bc="reflective", n_polar=npol, n_azi=naz, radial_bc=bc)
    tol = dict(tol_k=1e-12, tol_source=1e-11, max_outer=300)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = CartSN2D1DSolver(grid, mats, mm[:, :, None], scattering_order=1, **kw).solve(**tol)
        iso = CartSN2D1DSolver(grid, _p1_materials(False), mm[:, :, None], **kw).solve(**tol)
    k_ref, phi_ref = _slab_p1_reference(mats, slab, h, sides, npol, naz)
    assert res.converged and iso.converged
    assert abs(iso.k_eff - k_ref) > 0.04                     # the P1 terms matter
    assert abs(res.k_eff - k_ref) < 1e-10
    f = res.flux[..., 0]
    line = f[:, :, 0] if axis == 0 else f[:, 0, :]
    np.testing.assert_allclose(f, np.expand_dims(line, 2 - axis) * np.ones_like(f),
                               rtol=1e-8)                       # uniform across the slab
    np.testing.assert_allclose(line / line.sum(), phi_ref / phi_ref.sum(), rtol=1e-8)


def test_p1_reflective_quarter_equals_the_whole():
    """P1 scattering, 3D with axial leakage and SP3: a quarter with reflective
    inner sides against the whole lattice with vacuum sides (same k and flux),
    and with zero P1 moments the anisotropic solve is the isotropic one.

    Broken on purpose (2026-12-12; tolerances 2e-9 on k, 1e-10 for the
    identity): flux moments not mapped back from the swept order -> k off
    by 0.034; moments with |mu|, |eta| -> 0.28; the angular source at the
    wrong cells -> no convergence. A defect that is the same in every
    quadrant (no (2l+1) factor, no angular source) keeps the symmetry; the
    slab test catches those."""
    def solve(mats, mm, n, **extra):
        return CartSN2D1DSolver(Grid((n, n, nz), (n * h, n * h, nz * dz)), mats,
                                np.repeat(mm[:, :, None], nz, axis=2), **kw, **extra).solve(**tol)
    mm = np.ones((6, 6), int)
    mm[:4, :3] = 0
    mm[4, 1] = 2
    nz, h, dz = 3, 2.0, 4.0
    kw = dict(axial_bc="vacuum", n_polar=2, n_azi=8, axial_solver="sp3")
    tol = dict(tol_k=1e-10, tol_source=1e-9, max_outer=200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        part = solve(_p1_materials(), mm, 6, radial_bc=((R, V), (R, V)), scattering_order=1)
        whole = solve(_p1_materials(), _mirrored(mm, True, True), 12, scattering_order=1)
        zero = [solve([m.replace(sigma_s_moments=np.stack([m.sigma_s, 0 * m.sigma_s]))
                       for m in _p1_materials()], mm, 6, radial_bc=((R, V), (R, V)),
                      scattering_order=1),
                solve(_p1_materials(False), mm, 6, radial_bc=((R, V), (R, V)))]
    assert part.converged and whole.converged and part.cmfd_failures == 0
    assert abs(part.k_eff - whole.k_eff) < 2e-9
    fw = whole.flux[:, 6:, 6:]
    np.testing.assert_allclose(part.flux / part.flux.sum(), fw / fw.sum(), rtol=2e-7)
    assert abs(part.k_eff - zero[1].k_eff) > 0.05             # the P1 terms matter
    assert abs(zero[0].k_eff - zero[1].k_eff) < 1e-10


def test_gpu_p1_matches_cpu():
    """P1 scattering on the GPU (the vectorized sweep on CuPy) against the CPU,
    reflective quarter with SP3 nodal axial solver."""
    try:
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("CuPy or a GPU is unavailable")
    mm = np.ones((6, 6), int)
    mm[:4, :3] = 0
    mm[4, 1] = 2
    nz = 4
    grid = Grid((6, 6, nz), (12.0, 12.0, 20.0))
    kw = dict(axial_bc="vacuum", n_polar=2, n_azi=8, axial_solver="sp3",
              axial_discretization="nodal", radial_bc=((R, V), (R, V)), scattering_order=1)
    maps = np.repeat(mm[:, :, None], nz, axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cpu = CartSN2D1DSolver(grid, _p1_materials(), maps, **kw).solve(tol_k=1e-11, tol_source=1e-9)
        gpu = CartSN2D1DSolver(grid, _p1_materials(), maps, device="gpu", cmfd_solver="mg",
                               **kw).solve(tol_k=1e-11, tol_source=1e-9)
    assert cpu.converged and gpu.converged
    assert gpu.k_eff == pytest.approx(cpu.k_eff, abs=2e-8)
    np.testing.assert_allclose(gpu.flux / gpu.flux.max(), cpu.flux / cpu.flux.max(),
                               rtol=1e-6, atol=1e-10)
