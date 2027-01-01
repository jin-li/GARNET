"""Fork: facing mirrors and anisotropic scattering on the Cartesian 2D/1D planes.

Upstream's planes take at most one reflective side per axis and isotropic
scattering. The fork adds both sides of an axis (the entering flux at the
upper side joins the within-group Krylov solve: ``CartesianPlanes.n_boundary``)
and P_L scattering, on upstream's staged sweep (batched wavefront and fused
kernel). One reflective side per axis is upstream's own
(test_takeda_quarter_core.py, test_model_cart2d1d_radial_bc.py).

The numbers "broken on purpose" of 2026-12-11 and 2026-12-12 were measured on
an earlier implementation of the same features, whose tests these are; those
of 2026-12-29 on this one.
"""

import tracemalloc
import warnings
from itertools import product

import numpy as np
import pytest

from garnet import Grid, Material
from garnet.cart_2d1d import CartesianPlanes, CartSN2D1DSolver
from garnet.sn import SNTransportSolver, quadrature_2d

R, V = "reflective", "vacuum"
SIDES = [((x0, x1), (y0, y1)) for x0, x1, y0, y1 in product((V, R), repeat=4)]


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


def _mirrored(a, x, y):
    """``a`` (..., nx, ny) and its mirror images about x = 0 and/or y = 0 (the
    given part sits at positive x and y)."""
    if x:
        a = np.concatenate([a[..., ::-1, :], a], axis=-2)
    if y:
        a = np.concatenate([a[..., ::-1], a], axis=-1)
    return a


def _planes(shape, hx, hy, st, bc, engine="batched", device="cpu", **kw):
    """Bare planes (no scattering, no fission) on one sweep engine."""
    zero = 0 * st
    G = st.shape[0]
    planes = CartesianPlanes(shape, hx, hy, st, zero, zero, zero,
                             [[None] * G for _ in range(G)], radial_bc=bc, device=device, **kw)
    planes.WAVEFRONT_ENGINE = engine
    return planes


@pytest.mark.parametrize("bc", SIDES)
def test_every_ordinate_is_swept_after_its_mirror(bc):
    """Every combination of sides: an ordinate takes its entering flux from a
    mirror ordinate of an earlier stage, and an axis has a cut (half of the
    ordinates, those that enter at its upper side) exactly when both of its
    sides reflect."""
    p = _planes((3, 4, 2), 1.0, 1.0, np.ones((1, 2, 3, 4)), bc, n_polar=2, n_azi=8)
    if not p.reflective:
        assert p.n_boundary == 0 and not p._cuts
        return
    seen, entered = np.zeros(p.M, bool), np.zeros((2, p.M), bool)
    for s0, s1, tx, sx, ty, sy in p._f_stages:
        for axis, t, s in ((0, tx, sx), (1, ty, sy)):
            if t is not None:
                assert seen[s].all() and not seen[t].any()
                entered[axis, t] = True
        seen[s0:s1] = True
    assert seen.all()
    facing = [axis for axis in (0, 1) if bc[axis] == (R, R)]
    assert [c.axis for c in p._cuts] == facing
    for c in p._cuts:
        assert not entered[c.axis, c.target].any() and c.target.size == p.M // 2
        entered[c.axis, c.target] = True
        for v, turned in ((p.mu, c.axis == 0), (p.eta, c.axis == 1)):
            np.testing.assert_allclose(v[c.source], -v[c.target] if turned else v[c.target],
                                       rtol=1e-12)
    for axis, v in ((0, p.mu), (1, p.eta)):      # who enters through a reflective side
        lo, hi = (side == R for side in bc[axis])
        np.testing.assert_array_equal(entered[axis], np.where(v > 0, lo, hi))
    edge = {0: 4, 1: 3}
    assert p.n_boundary == sum(p.M // 2 * 2 * edge[a] for a in facing)


def _compare_engines(ref, other, rng, to_host):
    """Flux, currents, boundary vector and (P1) moments of two engines of the
    same planes, from random sources and random entering fluxes."""
    def same(a, c):
        a, c = to_host(a), np.asarray(c)
        np.testing.assert_allclose(a, c, rtol=1e-11,
                                   atol=1e-12 * np.abs(c).max() if c.size else 0)
    xp = other.xp
    assert ref.n_boundary == other.n_boundary
    for g in range(ref.G):
        q, b = rng.uniform(0.0, 3.0, ref.N), rng.uniform(0.0, 2.0, ref.n_boundary)
        ref._b[g], other._b[g] = b.copy(), xp.asarray(b)
        if ref._aniso:
            S = rng.uniform(-0.3, 0.3, (len(ref._mom_l), ref.N))
            p1, J1, m1 = ref._sweep_currents_aniso(g, q, ref._expand(S))
            p2, J2, m2 = other._sweep_currents_aniso(g, q, other._expand(xp.asarray(S)))
            same(m2, m1)
        else:
            (p1, J1), (p2, J2) = ref._sweep_currents(g, q), other._sweep_currents(g, q)
        same(p2, p1)
        for a, c in zip(J2, J1):
            same(a, c)
        same(other._b[g], ref._b[g])
        kept = b.copy()
        (f1, b1), (f2, b2) = (ref._sweep_boundary(g, q, b),
                              other._sweep_boundary(g, xp.asarray(q), xp.asarray(b)))
        same(f2, f1)
        same(b2, b1)
        np.testing.assert_array_equal(b, kept)              # the argument is left alone


def _p1_kw(shape):
    nx, ny, nz = shape
    rng = np.random.default_rng(3)
    return dict(scattering_order=1, materials=_p1_materials()[:2],
                material_map=rng.integers(0, 2, nx * ny * nz))


@pytest.mark.parametrize("p1", [False, True], ids=["P0", "P1"])
def test_fused_kernel_transcription_matches_the_batched_sweep(p1):
    """The fused kernel (its Python transcription on NumPy) against the
    batched wavefront for all sixteen combinations of sides."""
    rng = np.random.default_rng(2)
    shape = (5, 4, 2)
    st = rng.uniform(0.05, 2.0, (2, 2, 5, 4))
    kw = dict(n_polar=2, n_azi=8, **(_p1_kw(shape) if p1 else {}))
    for bc in SIDES:
        ref = _planes(shape, 1.1, 0.7, st, bc, **kw)
        _compare_engines(ref, _planes(shape, 1.1, 0.7, st, bc, engine="fused", **kw), rng,
                         np.asarray)


@pytest.mark.parametrize("p1", [False, True], ids=["P0", "P1"])
@pytest.mark.parametrize("bc", [V, ((R, V), (V, V)), ((R, R), (V, R)), R])
def test_plane_blocks_give_the_unblocked_sweep(bc, p1, monkeypatch):
    """The fused sweep in blocks of planes (``SWEEP_BYTES``): flux, currents,
    boundary vector and moments bit for bit those of one launch, for five
    different planes in blocks of 1, 2 and 3."""
    rng = np.random.default_rng(5)
    shape = (6, 5, 5)
    st = rng.uniform(0.05, 2.0, (2, shape[2]) + shape[:2])
    kw = dict(n_polar=2, n_azi=8, **(_p1_kw(shape) if p1 else {}))
    p = _planes(shape, 0.7, 1.1, st, bc, engine="fused", **kw)
    q, b = rng.uniform(0.0, 3.0, p.N), rng.uniform(0.0, 2.0, p.n_boundary)
    ang = p._expand(rng.uniform(-0.3, 0.3, (len(p._mom_l), p.N))) if p1 else None

    def sweep(currents, limit):
        monkeypatch.setattr(CartesianPlanes, "SWEEP_BYTES", limit)
        phi, J, out, mom = p._sweep_all(1, q, currents, b, ang)
        return p._plane_blocks(currents), [phi, *(J or ()), out, *([mom] if p1 else [])]

    for currents in (False, True):
        blocks, whole = sweep(currents, None)
        assert blocks == [(0, 5)]
        cells = 30 * (1 + p1) + currents * (7 * 5 + 6 * 6)
        for n, expected in ((1, 5), (2, 3), (3, 2)):
            blocks, parts = sweep(currents, 8 * p.M * cells * n)
            assert len(blocks) == expected
            assert [k for k0, k1 in blocks for k in range(k0, k1)] == list(range(5))
            assert len(parts) == len(whole)
            for a, c in zip(parts, whole):
                np.testing.assert_array_equal(a, c)
    assert len(sweep(True, 1)[0]) == 5                       # never less than a plane


@pytest.mark.parametrize("p1", [False, True], ids=["P0", "P1"])
def test_plane_blocks_bound_the_working_memory(p1, monkeypatch):
    """Peak allocation of one sweep with currents, in blocks of 2 of 12 planes:
    2.4 planes' arrays with the edges and the results (12.6 at once). With P1,
    the arrays of the previous block kept alive during the next one: 2.9."""
    shape = (24, 24, 12)
    kw = dict(n_polar=2, n_azi=32, **(_p1_kw(shape) if p1 else {}))
    p = _planes(shape, 0.7, 1.1, np.ones((2, 12, 24, 24)), R, engine="fused", **kw)
    q, b = np.ones(p.N), np.zeros(p.n_boundary)
    ang = p._expand(np.zeros((len(p._mom_l), p.N))) if p1 else None
    p._sweep_all(0, q, True, b, ang)                         # tables built once

    def peak(limit):
        monkeypatch.setattr(CartesianPlanes, "SWEEP_BYTES", limit)
        tracemalloc.start()
        try:
            p._sweep_all(0, q, True, b, ang)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    plane = 8 * p.M * (24 * 24 * (1 + p1) + 2 * 25 * 24)
    assert peak(None) > 12 * plane
    assert peak(2 * plane) < 2.6 * plane


def _gpu():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("CuPy or a GPU is unavailable")
    return cp


@pytest.mark.parametrize("p1", [False, True], ids=["P0", "P1"])
@pytest.mark.parametrize("engine", ["fused", "batched"])
def test_gpu_sweeps_match_the_host(engine, p1):
    """Both device sweeps against the batched one on the host."""
    cp = _gpu()
    rng = np.random.default_rng(2)
    for shape in ((6, 5, 3), (17, 40, 2)):
        nx, ny, nz = shape
        st = rng.uniform(0.05, 2.0, (2, nz, nx, ny))
        kw = dict(n_polar=2, n_azi=16, **(_p1_kw(shape) if p1 else {}))
        for bc in SIDES:
            ref = _planes(shape, 1.1, 0.7, st, bc, **kw)
            dev = _planes(shape, 1.1, 0.7, st, bc, engine=engine, device="gpu", **kw)
            _compare_engines(ref, dev, rng, lambda a: cp.asnumpy(cp.asarray(a)))


def test_the_atomic_kernel_is_never_taken_on_rocm(monkeypatch):
    """Its atomic adds of doubles hang an AMD device from idle: not chosen by
    "auto" with the fused kernels off (GARNET_FUSED=0), refused when asked."""
    from garnet import cart_2d1d, kernels
    p = _planes((3, 3, 1), 1.0, 1.0, np.ones((1, 1, 3, 3)), V, engine="auto", n_polar=2, n_azi=8)
    p.fused, p.xp = True, object()                    # a device stand-in, never swept with
    monkeypatch.setattr(kernels, "use_fused", lambda *a: False)
    monkeypatch.setattr(cart_2d1d, "is_rocm", lambda xp: False)
    assert p._wavefront_engine() == "atomic"
    monkeypatch.setattr(cart_2d1d, "is_rocm", lambda xp: True)
    assert p._wavefront_engine() == "batched"
    p.WAVEFRONT_ENGINE = "atomic"
    with pytest.raises(ValueError, match="AMD"):
        p._wavefront_engine()


@pytest.mark.parametrize("engine", ["batched", "fused"])
@pytest.mark.parametrize("bc", [R, ((R, R), (V, V)), ((V, R), (R, R)), ((R, R), (R, V))])
def test_doubly_reflective_sweep_fixed_point_matches_garnet_sn(bc, engine):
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
                             [[None, None], [None, None]], n_polar=2, n_azi=8, radial_bc=bc)
    planes.WAVEFRONT_ENGINE = engine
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


@pytest.mark.parametrize("bc, outers", [(((R, R), (V, V)), 20), (((V, R), (R, R)), 20), (R, 20)],
                         ids=["x", "y and x1", "all"])
def test_facing_mirrors_eigenvalue_matches_garnet_sn(bc, outers):
    """One plane with reflective ends is the 2D problem: k and flux of a fuel
    box in a reflector against garnet.sn, whose sweep reflects by itself (a
    lagged boundary iteration), and against one mirror less, which leaks more.

    The bound on the outer iterations is a check of its own: without the
    entering flux kept from one within-group solve to the next the answer is
    the same after ten times the iterations (2026-12-29: 173 outers against 9
    on a 6 x 6 x 3 block with six reflective sides)."""
    mats = _materials()
    mm = np.ones((8, 6), int)
    mm[2:7, 1:4] = 0
    grid = Grid((8, 6, 1), (12.0, 9.0, 5.0))
    kw = dict(n_polar=2, n_azi=8)
    tol = dict(tol_k=1e-10, tol_source=1e-9)
    res = CartSN2D1DSolver(grid, mats, mm[:, :, None], axial_bc="reflective", radial_bc=bc,
                           **kw).solve(**tol)
    ref = SNTransportSolver(Grid((8, 6, 1), (12.0, 9.0, 1.0)), mats, mm[:, :, None], bc=bc,
                            **kw).solve(tol_k=1e-11, tol_source=1e-10, max_outer=2000)
    assert res.converged and ref.converged
    assert abs(res.k_eff - ref.k_eff) < 1e-8
    f, g = res.flux[..., 0], np.asarray(ref.flux).reshape(2, 8, 6)
    np.testing.assert_allclose(f / f.sum(), g / g.sum(), rtol=1e-6)
    assert res.outer_iterations <= outers, res.outer_iterations
    x, y = (R, R) if bc == R else bc[0], (R, R) if bc == R else bc[1]
    less = ((x[0], V), y) if x == (R, R) else (x, (y[0], V))
    leaky = CartSN2D1DSolver(grid, mats, mm[:, :, None], axial_bc="reflective", radial_bc=less,
                             **kw).solve(**tol)
    assert res.k_eff > leaky.k_eff + 1e-3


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
    vector not kept after the within-group solve -> the transport solve did
    not converge (here it does, in many times the outers: bounded by
    test_facing_mirrors_eigenvalue_matches_garnet_sn)."""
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
                                 [[None, None], [None, None]], n_polar=2, n_azi=8, radial_bc=bc)
        (x0, x1), (y0, y1) = planes.radial_bc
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
        with pytest.raises(ValueError):
            CartSN2D1DSolver(grid, _materials(), np.zeros((4, 4, 2), int), radial_bc=bad)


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
    """P1 scattering on the GPU (the fused kernel with a per-ordinate source) against the CPU,
    reflective quarter with SP3 nodal axial solver."""
    _gpu()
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
