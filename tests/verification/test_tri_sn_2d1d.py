"""CMFD-accelerated 2D/1D (planar S_N, axial diffusion) on stacked planes.

The references are assembled independently of the production operators:
dense angular step equations with an explicit Legendre scattering kernel, the
prototype ``SN2D1DSolver`` (a different iteration over per-plane solvers), and
the original 2D triangular S_N solver in the z-invariant limit.

Negative controls (scratch script, 2026-11-27); the k tolerance is 1e-9,
i.e. 1e-4 pcm, and the correct solver meets the dense references to ~1e-7 pcm:

* planes stacked without the inactive separator row: 2D limit off 2391 pcm;
* the l >= 1 scattering moments dropped: P2 dense reference off 47 pcm;
* axial D = 1/(3 Sigma_t) instead of the out-scatter D: off 98 pcm;
* axial operator left out of the CMFD: off 1288 pcm (and no convergence);
* axial operator left out of the within-group Krylov solve (implicit
  coupling), or the axial leakage left out of the planes (lagged coupling):
  off 5.3 pcm, and the outer iteration does not converge.
"""

import warnings

import numpy as np
import pytest
from scipy.special import eval_legendre

from garnet import Material, TriGrid
from garnet.sn_2d1d import SN2D1DSolver, TriSN2D1DSolver, stacked_plane_layout
from garnet.tri_sn import TriSNTransportSolver

from test_sn_2d1d import dense_step_reference


def p2_materials():
    """Two groups with upscatter and P1/P2 moments; true totals."""
    def mat(s0, s1, s2, sa, nsf, chi):
        s0, sa = np.array(s0), np.array(sa)
        total = sa + s0.sum(axis=1)
        return Material(diffusion=1 / (3 * total), sigma_a=sa, nu_sigma_f=nsf,
                        sigma_s=s0, total=total, chi=chi,
                        sigma_s_moments=np.array([s0, s1, s2]))
    fuel = mat([[.18, .04], [.007, .27]], [[.07, .012], [.002, .10]],
               [[.025, .004], [.001, .035]], [.08, .11], [.02, .04], [.7, .3])
    absorber = mat([[.20, .05], [.015, .30]], [[.06, .015], [.004, .09]],
                   [[.02, .005], [.002, .03]], [.95, 1.285], [.012, .02], [.2, .8])
    return [fuel, absorber]


def isotropic_materials():
    return [m.replace(sigma_s_moments=None) for m in p2_materials()]


def dense_legendre_reference(grid, mats, material_map, active, mu, eta, weights,
                             axial_bc, order, axial_d):
    """k and unit-production scalar flux of the dense 2D/1D step equations
    with the direction-pair scattering kernel

        sum_l (2l+1) Sigma_s,l w' [P_l(O.O') + P_l(O.Obar')] / 2,

    Obar' the z-mirror of O' (the planar flux is even in the z cosine). This
    is what the real-harmonic moment source of the planar solver equals for
    any quadrature; here it is built from Legendre polynomials instead."""
    cells = list(zip(*np.where(active)))
    cell_id = {c: i for i, c in enumerate(cells)}
    G, M, R, Z = mats[0].n_groups, len(weights), len(cells), grid.nz
    xi = np.sqrt(np.maximum(0.0, 1 - mu**2 - eta**2))
    O = np.stack([mu, eta, xi], 1)
    Ob = O * np.array([1, 1, -1])
    cos, cos_b = O @ O.T, O @ Ob.T
    kernel = [(2 * l + 1) * 0.5 * (eval_legendre(l, cos) + eval_legendre(l, cos_b))
              * weights[None, :] for l in range(order + 1)]
    size = G * M * R * Z
    A = np.zeros((size, size))
    F = np.zeros((size, size))
    normals = (((0, 0, 1, np.sqrt(3) / 2, .5), (-1, 0, 1, 0., -1.), (0, -1, 1, -np.sqrt(3) / 2, .5)),
               ((0, 0, 0, -np.sqrt(3) / 2, -.5), (1, 0, 0, 0., 1.), (0, 1, 0, np.sqrt(3) / 2, -.5)))
    e2a = 4 / (np.sqrt(3) * grid.side)

    def ix(g, m, r, k):
        return ((g * M + m) * R + r) * Z + k

    for g in range(G):
        for r, (i, j, t) in enumerate(cells):
            for k in range(Z):
                mat = mats[material_map[i, j, t, k]]
                d = axial_d(mat)[g]
                moments = mat.sigma_s_moments if order else mat.sigma_s[None]
                for m in range(M):
                    e = ix(g, m, r, k)
                    A[e, e] += mat.total[g]
                    for di, dj, tn, nx, ny in normals[t]:
                        s = (mu[m] * nx + eta[m] * ny) * e2a
                        nb = cell_id.get((i + di, j + dj, tn))
                        if s > 0:
                            A[e, e] += s
                        elif nb is not None:
                            A[e, ix(g, m, nb, k)] += s
                    for gf in range(G):
                        for mp in range(M):
                            A[e, ix(gf, mp, r, k)] -= sum(
                                moments[l][gf, g] * kernel[l][m, mp] for l in range(order + 1))
                            F[e, ix(gf, mp, r, k)] = mat.chi[g] * mat.nu_sigma_f[gf] * weights[mp]
                    for kn in (k - 1, k + 1):
                        if 0 <= kn < Z:
                            dn = axial_d(mats[material_map[i, j, t, kn]])[g]
                            c = 2 / (grid.dz**2 * (1 / d + 1 / dn))
                            for mp in range(M):
                                A[e, ix(g, mp, r, k)] += c * weights[mp]
                                A[e, ix(g, mp, r, kn)] -= c * weights[mp]
                        elif axial_bc[0 if kn < 0 else 1] == "vacuum":
                            c = 1 / (grid.dz * (2 + grid.dz / (2 * d)))
                            for mp in range(M):
                                A[e, ix(g, mp, r, k)] += c * weights[mp]
    vals, vecs = np.linalg.eig(np.linalg.solve(A, F))
    f = np.argmax(vals.real)
    psi = vecs[:, f].real.reshape(G, M, R, Z)
    phi = np.einsum("m,gmrk->grk", weights, psi)
    flux = np.zeros((G,) + grid.shape)
    for r, (i, j, t) in enumerate(cells):
        flux[:, i, j, t, :] = phi[:, r, :]
    return vals[f].real, flux


def unit_production(flux, mats, material_map, active):
    nsf = np.stack([np.array([m.nu_sigma_f for m in mats])[material_map][..., g]
                    for g in range(flux.shape[0])])
    total = float(np.sum(nsf * flux * active[None, ..., None]))
    return flux / total


def small_problem(nz=3):
    grid = TriGrid((2, 2, 2, nz), 2.1, height=2.7 * nz / 2)
    material_map = np.zeros(grid.shape, int)
    material_map[1, 1, :, -1] = 1
    material_map[0, 1, 1, 0] = 1
    active = np.ones(grid.shape[:3], bool)
    active[0, 0, 0] = False
    return grid, material_map, active


@pytest.mark.parametrize("engine", ["lu", "levels"])
@pytest.mark.parametrize("coupling", ["implicit", "lagged"])
def test_isotropic_matches_dense_angular_eigenproblem(engine, coupling):
    mats = isotropic_materials()
    grid, material_map, active = small_problem()
    axial_bc = ("reflective", "vacuum")
    solver = TriSN2D1DSolver(grid, mats, material_map, active=active, n_polar=1, n_azi=4,
                             engine=engine, axial_bc=axial_bc, axial_coupling=coupling)
    result = solver.solve(tol_k=1e-11, tol_source=1e-9,
                          **({"relaxation": 0.7} if coupling == "lagged" else {}))
    assert result.converged
    p = solver.planar
    k_ref, flux_ref, _ = dense_step_reference(
        grid, mats, material_map, active, np.zeros((2,) + grid.shape),
        p.mu, p.eta, p.w, axial_bc, eigenvalue=True)
    assert result.k_eff == pytest.approx(k_ref, abs=1e-9)
    np.testing.assert_allclose(unit_production(result.flux, mats, material_map, active),
                               unit_production(flux_ref, mats, material_map, active),
                               rtol=1e-7, atol=1e-12)
    assert result.transport_residual < 1e-8


@pytest.mark.parametrize("engine", ["lu", "levels"])
def test_p2_scattering_matches_dense_legendre_eigenproblem(engine):
    mats = p2_materials()
    grid, material_map, active = small_problem()
    axial_bc = ("vacuum", "vacuum")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = TriSN2D1DSolver(grid, mats, material_map, active=active, n_polar=1,
                                 n_azi=4, engine=engine, axial_bc=axial_bc,
                                 scattering_order=2, quadrature_check="warn")
    assert solver.axial_diffusion == "outscatter"
    result = solver.solve(tol_k=1e-11, tol_source=1e-9)
    assert result.converged
    p = solver.planar
    k_ref, flux_ref = dense_legendre_reference(
        grid, mats, material_map, active, p.mu, p.eta, p.w, axial_bc, order=2,
        axial_d=lambda m: 1 / (3 * (m.total - m.sigma_s_moments[1].sum(axis=1))))
    assert result.k_eff == pytest.approx(k_ref, abs=1e-9)
    np.testing.assert_allclose(unit_production(result.flux, mats, material_map, active),
                               unit_production(flux_ref, mats, material_map, active),
                               rtol=1e-7, atol=1e-12)
    # the anisotropy matters here: an isotropic dense solve is far off
    k_iso, _ = dense_legendre_reference(
        grid, mats, material_map, active, p.mu, p.eta, p.w, axial_bc, order=0,
        axial_d=lambda m: 1 / (3 * m.total))
    assert abs(k_iso - k_ref) > 1e-3


@pytest.mark.parametrize("scheme", ["step", "scb"])
@pytest.mark.parametrize("order", [0, 2])
def test_z_invariant_reflective_layers_recover_the_2d_solver(scheme, order):
    """Reflective ends and identical layers: no axial leakage, every plane is
    the 2D problem. Also checks that the stacked planes are decoupled."""
    mats = p2_materials() if order else isotropic_materials()
    nr, nc, nz = 3, 4, 4
    radial = np.zeros((nr, nc, 2), int)
    radial[1, 2] = 1
    active = np.ones((nr, nc, 2), bool)
    active[2, 0] = False
    kw = dict(n_polar=2, n_azi=8, scheme=scheme, scattering_order=order)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k2 = TriSNTransportSolver(TriGrid((nr, nc, 2), 1.7), mats, radial, active=active,
                                  **kw).solve(tol_k=1e-10, tol_source=1e-9).k_eff
        solver = TriSN2D1DSolver(TriGrid((nr, nc, 2, nz), 1.7, height=6.0), mats,
                                 np.repeat(radial[..., None], nz, axis=3), active=active,
                                 axial_bc="reflective", **kw)
    result = solver.solve(tol_k=1e-11, tol_source=1e-9)
    assert result.converged
    assert result.k_eff == pytest.approx(k2, abs=2e-9)
    flux = result.flux[:, active]
    np.testing.assert_allclose(flux, np.broadcast_to(flux[..., :1], flux.shape), rtol=1e-8)


def test_stacked_layout_separates_planes_by_an_inactive_row():
    shape, index = stacked_plane_layout((3, 4, 2), 5)
    assert shape == (5 * 4 - 1, 4, 2)
    rows = np.unravel_index(index, shape)[0]
    assert len(np.unique(index)) == index.size
    for k in range(4):
        assert rows[..., k + 1].min() - rows[..., k].max() == 2


def test_axial_diffusion_coefficient_rules():
    mats = p2_materials()
    grid, material_map, active = small_problem()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        make = lambda rule: TriSN2D1DSolver(
            grid, mats, material_map, active=active, n_polar=1, n_azi=4,
            scattering_order=2, quadrature_check="warn", axial_diffusion=rule)
        from garnet.materials import transport_corrected
        expected = {"outscatter": [transport_corrected(m).diffusion for m in mats],
                    "total": [1 / (3 * m.total) for m in mats],
                    "material": [m.diffusion for m in mats]}
        for rule, per_material in expected.items():
            D = make(rule).axial.diffusion                   # (G, ncol, nz)
            want = np.stack([np.array(per_material)[material_map[..., k][active]].T
                             for k in range(grid.nz)], axis=-1)
            np.testing.assert_allclose(D, want, rtol=1e-14)


def test_implicit_coupling_outer_iterations_do_not_grow_with_thin_layers():
    """The classic lagged-leakage iteration diverges here below dz ~ 1 cm;
    the implicit coupling keeps the same CMFD outer count at every dz."""
    mats = isotropic_materials()
    outers, ks = [], []
    for nz in (2, 8, 32):
        grid = TriGrid((2, 3, 2, nz), 1.2, height=4.0)
        zc = (np.arange(nz) + .5) * 4.0 / nz
        material_map = np.zeros(grid.shape, int)
        material_map[1, 1, :, zc > 3.0] = 1
        solver = TriSN2D1DSolver(grid, mats, material_map, n_polar=1, n_azi=4,
                                 axial_bc=("reflective", "vacuum"))
        result = solver.solve(tol_k=1e-10, tol_source=1e-8, max_outer=60)
        assert result.converged
        outers.append(result.outer_iterations)
        ks.append(result.k_eff)
    assert max(outers) <= min(outers) + 3
    assert abs(ks[2] - ks[1]) < abs(ks[1] - ks[0])          # axial refinement converges


def test_matches_the_prototype_fixed_point_with_scb_and_upscatter():
    mats = isotropic_materials()
    grid, material_map, active = small_problem(nz=4)
    kw = dict(active=active, n_polar=1, n_azi=4, scheme="scb", axial_bc="vacuum")
    proto = SN2D1DSolver(grid, mats, material_map, **kw).solve_eigenvalue(
        tol_k=1e-10, tol_source=1e-9)
    result = TriSN2D1DSolver(grid, mats, material_map, **kw).solve(tol_k=1e-11,
                                                                    tol_source=1e-9)
    assert proto.converged and result.converged
    assert result.k_eff == pytest.approx(proto.k_eff, abs=1e-9)
    np.testing.assert_allclose(unit_production(result.flux, mats, material_map, active),
                               unit_production(proto.flux, mats, material_map, active),
                               rtol=1e-7, atol=1e-12)


def test_rejects_unsupported_configurations():
    mats = isotropic_materials()
    grid, material_map, active = small_problem()
    with pytest.raises(ValueError, match="inner='krylov'"):
        TriSN2D1DSolver(grid, mats, material_map, axial_coupling="implicit", inner="si")
    with pytest.raises(ValueError, match="extruded"):
        TriSN2D1DSolver(TriGrid((2, 2, 2), 1.0), mats)
    changing = np.ones(grid.shape, bool)
    changing[0, 0, 0, 1] = False
    with pytest.raises(ValueError, match="constant in z"):
        TriSN2D1DSolver(grid, mats, material_map, active=changing)


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("axial", ["diffusion", "sp3"])
def test_gpu_levels_engine_matches_cpu(order, axial):
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    mats = p2_materials() if order else isotropic_materials()
    grid, material_map, active = small_problem(nz=4)
    kw = dict(active=active, n_polar=1, n_azi=4, scattering_order=order,
              quadrature_check="warn", axial_bc="vacuum", axial_solver=axial)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cpu = TriSN2D1DSolver(grid, mats, material_map, engine="levels", **kw).solve(
            tol_k=1e-11, tol_source=1e-9)
        gpu = TriSN2D1DSolver(grid, mats, material_map, device="gpu", **kw).solve(
            tol_k=1e-11, tol_source=1e-9)
    assert cpu.converged and gpu.converged
    assert gpu.k_eff == pytest.approx(cpu.k_eff, abs=2e-8)
    np.testing.assert_allclose(unit_production(gpu.flux, mats, material_map, active),
                               unit_production(cpu.flux, mats, material_map, active),
                               rtol=1e-6, atol=1e-12)


def _c5g7_rodded(nz=6):
    from garnet.benchmarks.c5g7 import c5g7_materials
    t = c5g7_materials()
    mats = [t[n] for n in ("UO2", "MOX-8.7%", "Water", "Control Rod")]
    grid = TriGrid((4, 4, 2, nz), 1.26, height=2.0 * nz)
    mm = np.zeros(grid.shape, int)
    mm[:2, :2] = 1
    mm[:, 3] = 2
    mm[..., -1] = 2
    mm[2, 1, :, nz - 2:] = 3
    active = np.ones(grid.shape[:3], bool)
    active[3, 0] = False
    return grid, mats, mm, active


def _cmfd_inputs(solver):
    p, G = solver.planar, solver.G
    return ([p.nsf[g].reshape(-1) for g in range(G)], [p.chi[g].reshape(-1) for g in range(G)],
            [[None if p.scatter[gf][g] is None else p.scatter[gf][g].reshape(-1)
              for g in range(G)] for gf in range(G)])


def test_backend_cmfd_assembly_reproduces_the_host_matrix():
    """The fixed-pattern assembly equals _cmfd_matrix + the axial operator
    exactly. Leaving the axial values out misses by the axial coupling (~1)."""
    grid, mats, mm, active = _c5g7_rodded()
    solver = TriSN2D1DSolver(grid, mats, mm, active=active, n_polar=1, n_azi=4,
                             axial_bc=("reflective", "vacuum"))
    p, cmfd = solver.planar, solver._device_cmfd()
    rng = np.random.default_rng(3)
    flux = rng.uniform(0.5, 2.0, p.N) * p._act_flat
    J6 = rng.normal(size=(6, p.nr, p.nc))
    for g in range(solver.G):
        host = p._cmfd_matrix(g, flux, J6) + solver._axial_matrix(g)
        assert abs(cmfd.matrix(g, flux, J6) - host).max() == 0.0
    assert abs(cmfd.matrix(0, flux, J6) - p._cmfd_matrix(0, flux, J6)).max() > 0.1


@pytest.mark.parametrize("break_scatter", [False, True])
def test_wielandt_cmfd_eigenpair_equals_power_iteration(break_scatter):
    """Seven groups with upscatter, the no-drift CMFD operator: the shifted
    multigroup solve and the CMFD power iteration give the same eigenpair.
    Dropping the in-scatter from the shifted operator (break_scatter) moves k
    by ~2 % -- the comparison sees it."""
    grid, mats, mm, active = _c5g7_rodded()
    solver = TriSN2D1DSolver(grid, mats, mm, active=active, n_polar=1, n_azi=4,
                             axial_bc=("reflective", "vacuum"))
    p, cmfd, G = solver.planar, solver._device_cmfd(), solver.G
    ones = np.where(p._act_flat, 1.0, 0.0)
    A = [cmfd.matrix(g, ones, cmfd.marshak_currents(g)) for g in range(G)]
    nsf, chi, scat = _cmfd_inputs(solver)
    from scipy.sparse.linalg import factorized
    phi_p, k_p, ok_p, _ = solver._cmfd_eigen([factorized(a.tocsc()) for a in A], nsf, chi,
                                             scat, [ones] * G, 0.05, 1e-12)
    if break_scatter:
        cmfd._in_scatter = lambda g, X: None
    phi_w, k_w, ok_w, its = cmfd.eigensolve(A, [ones] * G, 0.05, 1e-12)
    assert ok_p and ok_w
    if break_scatter:
        assert abs(k_w - k_p) > 1e-2 * k_p
        return
    assert its < 30
    assert k_w == pytest.approx(k_p, rel=1e-10)
    np.testing.assert_allclose(np.stack(phi_w), np.stack(phi_p), rtol=1e-8, atol=1e-14)


def test_wielandt_and_power_cmfd_give_the_same_2d1d_solution():
    grid, mats, mm, active = _c5g7_rodded()
    kw = dict(active=active, n_polar=1, n_azi=4, axial_bc=("reflective", "vacuum"))
    a = TriSN2D1DSolver(grid, mats, mm, cmfd_eigen="wielandt", **kw).solve(
        tol_k=1e-11, tol_source=1e-9)
    b = TriSN2D1DSolver(grid, mats, mm, cmfd_eigen="power", **kw).solve(
        tol_k=1e-11, tol_source=1e-9)
    assert a.converged and b.converged
    assert a.k_eff == pytest.approx(b.k_eff, abs=1e-10)


def test_gpu_backend_cmfd_and_amg_match_host():
    """GPU: the device assembly equals the host one, and the AMG group solves
    (pyamg hierarchy on the device) give the LU eigenpair."""
    cp = pytest.importorskip("cupy")
    pytest.importorskip("pyamg")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    grid, mats, mm, active = _c5g7_rodded()
    kw = dict(active=active, n_polar=1, n_azi=4, axial_bc=("reflective", "vacuum"))
    host = TriSN2D1DSolver(grid, mats, mm, cmfd_precond="lu", **kw)
    dev = TriSN2D1DSolver(grid, mats, mm, device="gpu", cmfd_precond="amg", **kw)
    ch, cd = host._device_cmfd(), dev._device_cmfd()
    rng = np.random.default_rng(5)
    flux = rng.uniform(0.5, 2.0, host.planar.N) * host.planar._act_flat
    J6 = rng.normal(size=(6, host.planar.nr, host.planar.nc))
    for g in range(host.G):
        diff = cd.matrix(g, flux, J6).get() - ch.matrix(g, flux, J6)
        assert abs(diff).max() < 1e-12
    ones = np.where(host.planar._act_flat, 1.0, 0.0)
    out = []
    for c in (ch, cd):
        A = [c.matrix(g, ones, c.marshak_currents(g)) for g in range(host.G)]
        out.append(c.eigensolve(A, [ones] * host.G, 0.05, 1e-10))
    assert out[0][2] and out[1][2]
    assert out[1][1] == pytest.approx(out[0][1], rel=1e-8)


@pytest.mark.parametrize("k_factor", [0.6, 0.85])
def test_wielandt_cmfd_finds_the_fundamental_mode_from_a_low_k(k_factor):
    """A k guess far below the CMFD eigenvalue puts a small shift below it,
    where the shifted iteration may return a wrong positive eigenpair (seen on
    the drums-out refine-32 HP-MR: k = 0.55 for 1.11). The shift is anchored
    on the flux's own production/loss ratio, and the result checked against
    it. Without the anchoring and the check this case returns k off by
    several % (scratch control, 2026-11-28)."""
    grid, mats, mm, active = _c5g7_rodded()
    solver = TriSN2D1DSolver(grid, mats, mm, active=active, n_polar=1, n_azi=4,
                             axial_bc=("reflective", "vacuum"))
    p, cmfd, G = solver.planar, solver._device_cmfd(), solver.G
    ones = np.where(p._act_flat, 1.0, 0.0)
    A = [cmfd.matrix(g, ones, cmfd.marshak_currents(g)) for g in range(G)]
    nsf, chi, scat = _cmfd_inputs(solver)
    from scipy.sparse.linalg import factorized
    phi_p, k_p, ok_p, _ = solver._cmfd_eigen([factorized(a.tocsc()) for a in A], nsf, chi,
                                             scat, [ones] * G, 0.05, 1e-12)
    phi_w, k_w, ok_w, _ = cmfd.eigensolve(A, phi_p, k_factor * k_p, 1e-10)
    assert ok_p and ok_w
    assert k_w == pytest.approx(k_p, rel=1e-8)


@pytest.mark.parametrize("negative,accepted", [(1e-9, True), (1e-3, False)])
def test_wielandt_cmfd_zeroes_solver_error_negatives_only(negative, accepted, monkeypatch):
    """Inexact shifted solves leave negatives of solver-error size where the
    flux is near zero (the B4C arc at refine 32: -2e-10..-2e-7); rejecting
    them dropped the outer iteration to an unaccelerated update (drums-out
    refine-32 HP-MR: 23 outers instead of 7). They are zeroed; a negative
    above 1e-5 of the group maximum still fails. Without the zeroing the
    1e-9 case fails too."""
    import garnet.linalg as la
    grid, mats, mm, active = _c5g7_rodded()
    solver = TriSN2D1DSolver(grid, mats, mm, active=active, n_polar=1, n_azi=4,
                             axial_bc=("reflective", "vacuum"))
    p, cmfd, G = solver.planar, solver._device_cmfd(), solver.G
    ones = np.where(p._act_flat, 1.0, 0.0)
    A = [cmfd.matrix(g, ones, cmfd.marshak_currents(g)) for g in range(G)]
    cell = int(np.flatnonzero(p._act_flat)[0])
    real = la.fgmres

    def noisy(*args, **kw):
        x, n = real(*args, **kw)
        x = x.copy()
        x[-1, cell] = -negative * float(np.max(x[-1]))   # thermal group
        return x, n

    monkeypatch.setattr(la, "fgmres", noisy)
    _, k, ok, _ = cmfd.eigensolve(A, [ones] * G, 0.05, 1e-6)
    assert ok is accepted


# ---- SP3 axial closure -------------------------------------------------------

def dense_sp3_reference(grid, mats, material_map, active, mu, eta, weights, axial_bc,
                        order, d1, sigma2):
    """k and unit-production flux of the dense 2D/1D step equations with the
    1D SP3 axial closure, assembled with its own unknowns instead of the
    solver's elimination: the angular flux, phi2 per cell and, at every
    vacuum end, the two surface moments (Phi_s, phi2_s) with Brantley and
    Larsen's Marshak equations written out. In every angular equation the
    isotropic axial leakage is the moment-1 current divergence of
    Phi = phi0 + 2 phi2; the phi2 equation is
    div J2 + Sigma_2 phi2 + 2/5 div J1 = 0, D2 = 9/(35 Sigma_t)."""
    cells = list(zip(*np.where(active)))
    cell_id = {c: i for i, c in enumerate(cells)}
    G, M, R, Z = mats[0].n_groups, len(weights), len(cells), grid.nz
    xi = np.sqrt(np.maximum(0.0, 1 - mu**2 - eta**2))
    O = np.stack([mu, eta, xi], 1)
    Ob = O * np.array([1, 1, -1])
    cos, cos_b = O @ O.T, O @ Ob.T
    kernel = [(2 * l + 1) * 0.5 * (eval_legendre(l, cos) + eval_legendre(l, cos_b))
              * weights[None, :] for l in range(order + 1)]
    n_ang = G * M * R * Z
    n_p2 = G * R * Z
    ends = [e for e, spec in enumerate(axial_bc) if spec == "vacuum"]
    size = n_ang + n_p2 + 2 * len(ends) * G * R
    A = np.zeros((size, size))
    F = np.zeros((size, size))
    normals = (((0, 0, 1, np.sqrt(3) / 2, .5), (-1, 0, 1, 0., -1.), (0, -1, 1, -np.sqrt(3) / 2, .5)),
               ((0, 0, 0, -np.sqrt(3) / 2, -.5), (1, 0, 0, 0., 1.), (0, 1, 0, np.sqrt(3) / 2, -.5)))
    e2a = 4 / (np.sqrt(3) * grid.side)
    dz = grid.dz

    def ix(g, m, r, k):
        return ((g * M + m) * R + r) * Z + k

    def ip2(g, r, k):
        return n_ang + (g * R + r) * Z + k

    def isurf(e, g, r, moment):
        return n_ang + n_p2 + ((ends.index(e) * G + g) * R + r) * 2 + moment

    def mat(r, k):
        i, j, t = cells[r]
        return mats[material_map[i, j, t, k]]

    def leak_terms(g, r, k):
        """[(column, coefficient)] of the moment-1 current divergence in (r, k)
        and of the moment-2 one, as lists of terms."""
        L1, L2 = [], []
        D1, D2 = d1(mat(r, k))[g], 9 / (35 * mat(r, k).total[g])

        def Phi(kk, c):          # c * Phi(kk) = c * (sum_m w psi + 2 phi2)
            return [(ix(g, m, r, kk), c * weights[m]) for m in range(M)] + [(ip2(g, r, kk), 2 * c)]
        for kn in (k - 1, k + 1):
            if 0 <= kn < Z:
                D1n, D2n = d1(mat(r, kn))[g], 9 / (35 * mat(r, kn).total[g])
                c1 = 2 / (dz * (1 / D1 + 1 / D1n)) / dz
                c2 = 2 / (dz * (1 / D2 + 1 / D2n)) / dz
                L1 += Phi(k, c1) + Phi(kn, -c1)
                L2 += [(ip2(g, r, k), c2), (ip2(g, r, kn), -c2)]
            elif axial_bc[0 if kn < 0 else 1] == "vacuum":
                e = 0 if kn < 0 else 1
                h1, h2 = 2 * D1 / dz / dz, 2 * D2 / dz / dz    # outward J / dz
                L1 += Phi(k, h1) + [(isurf(e, g, r, 0), -h1)]
                L2 += [(ip2(g, r, k), h2), (isurf(e, g, r, 1), -h2)]
        return L1, L2

    for g in range(G):
        for r, (i, j, t) in enumerate(cells):
            for k in range(Z):
                m_ = mat(r, k)
                moments = m_.sigma_s_moments if order else m_.sigma_s[None]
                L1, L2 = leak_terms(g, r, k)
                for m in range(M):
                    e = ix(g, m, r, k)
                    A[e, e] += m_.total[g]
                    for di, dj, tn, nx, ny in normals[t]:
                        s = (mu[m] * nx + eta[m] * ny) * e2a
                        nb = cell_id.get((i + di, j + dj, tn))
                        if s > 0:
                            A[e, e] += s
                        elif nb is not None:
                            A[e, ix(g, m, nb, k)] += s
                    for gf in range(G):
                        for mp in range(M):
                            A[e, ix(gf, mp, r, k)] -= sum(
                                moments[l][gf, g] * kernel[l][m, mp] for l in range(order + 1))
                            F[e, ix(gf, mp, r, k)] = m_.chi[g] * m_.nu_sigma_f[gf] * weights[mp]
                    for col, c in L1:
                        A[e, col] += c
                e = ip2(g, r, k)
                A[e, e] += sigma2(m_)[g]
                for col, c in L2:
                    A[e, col] += c
                for col, c in L1:
                    A[e, col] += 0.4 * c
            for e_ in ends:
                k = 0 if e_ == 0 else Z - 1
                D1, D2 = d1(mat(r, k))[g], 9 / (35 * mat(r, k).total[g])
                a, b = isurf(e_, g, r, 0), isurf(e_, g, r, 1)
                # (2 D1/dz)(Phi_c - Phi_s) = 1/2 Phi_s - 3/8 phi2_s
                row = a
                for m in range(M):
                    A[row, ix(g, m, r, k)] += 2 * D1 / dz * weights[m]
                A[row, ip2(g, r, k)] += 2 * 2 * D1 / dz
                A[row, a] += -2 * D1 / dz - 0.5
                A[row, b] += 3 / 8
                # (2 D2/dz)(phi2_c - phi2_s) = -3/40 Phi_s + 21/40 phi2_s
                row = b
                A[row, ip2(g, r, k)] += 2 * D2 / dz
                A[row, b] += -2 * D2 / dz - 21 / 40
                A[row, a] += 3 / 40
    vals, vecs = np.linalg.eig(np.linalg.solve(A, F))
    f = np.argmax(vals.real)
    psi = vecs[:n_ang, f].real.reshape(G, M, R, Z)
    phi = np.einsum("m,gmrk->grk", weights, psi)
    flux = np.zeros((G,) + grid.shape)
    for r, (i, j, t) in enumerate(cells):
        flux[:, i, j, t, :] = phi[:, r, :]
    return vals[f].real, flux


@pytest.mark.parametrize("engine", ["lu", "levels"])
@pytest.mark.parametrize("order,axial_bc", [(0, ("reflective", "vacuum")),
                                            (2, ("vacuum", "vacuum"))])
def test_sp3_axial_matches_dense_eigenproblem(engine, order, axial_bc):
    """Planar S_N with the SP3 axial closure against the dense equations with
    phi2 and the Marshak surface moments as explicit unknowns (k ~ 0.05:
    a very leaky toy). Negative controls (scratch script, 2026-11-28), each
    off by far more than the 1e-9 k tolerance (isotropic / P2 case):
    phi2 decoupled (B21 = 0, i.e. diffusion): dk 6.3e-4 / 1.7e-3; Marshak
    cross terms dropped: 9.4e-6 / 3.0e-4; Sigma_2 = Sigma_t with P2 data:
    1.0e-4 (P2 case; the isotropic case has Sigma_2 = Sigma_t anyway);
    CMFD axial drift dropped: the outer iteration does not converge."""
    mats = p2_materials() if order else isotropic_materials()
    grid, material_map, active = small_problem(nz=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = TriSN2D1DSolver(grid, mats, material_map, active=active, n_polar=1,
                                 n_azi=4, engine=engine, axial_bc=axial_bc,
                                 scattering_order=order, quadrature_check="warn",
                                 axial_solver="sp3")
    result = solver.solve(tol_k=1e-11, tol_source=1e-9)
    assert result.converged
    p = solver.planar
    if order:
        d1 = lambda m: 1 / (3 * (m.total - m.sigma_s_moments[1].sum(axis=1)))
        sigma2 = lambda m: m.total - m.sigma_s_moments[2].sum(axis=1)
    else:
        d1 = lambda m: 1 / (3 * m.total)
        sigma2 = lambda m: m.total
    k_ref, flux_ref = dense_sp3_reference(grid, mats, material_map, active, p.mu, p.eta,
                                          p.w, axial_bc, order, d1, sigma2)
    assert result.k_eff == pytest.approx(k_ref, abs=1e-9)
    np.testing.assert_allclose(unit_production(result.flux, mats, material_map, active),
                               unit_production(flux_ref, mats, material_map, active),
                               rtol=1e-7, atol=1e-12)
    assert result.transport_residual < 1e-8
    # and the closure matters: the diffusion-axial solution is far away
    diffusion = TriSN2D1DSolver(grid, mats, material_map, active=active, n_polar=1,
                                n_azi=4, engine=engine, axial_bc=axial_bc,
                                scattering_order=order, quadrature_check="warn")
    k_diffusion = diffusion.solve(tol_k=1e-10, tol_source=1e-8).k_eff
    assert abs(k_diffusion - k_ref) > 2e-4, (k_diffusion, k_ref)


@pytest.mark.parametrize("axial_bc", [("vacuum", "vacuum"), ("reflective", "vacuum")])
def test_axial_sp3_column_matches_the_cartesian_sp3_solver(axial_bc):
    """One column, two groups with upscatter, reflector/fuel/reflector: the
    axial SP3 leakage with the in-column removal and transfer reproduces
    GARNET's Cartesian SP3 eigensolver (coupled Marshak vacuum) on a
    (1, 1, nz) grid with reflective sides, and setting phi2 to zero
    reproduces the diffusion eigensolver. Negative control: Marshak cross
    terms dropped -> k off by 1.3e-4 / 9.5e-5 (tolerance 2e-9)."""
    from garnet import DiffusionEigenSolver, Grid, SP3EigenSolver
    from garnet.axial_diffusion import AxialDiffusionOperator
    from garnet.axial_sp3 import AxialSP3Operator

    def mat(st, s0, nsf, chi):
        s0, st = np.array(s0), np.array(st)
        return Material(diffusion=1 / (3 * st), sigma_a=st - s0.sum(axis=1),
                        nu_sigma_f=np.array(nsf), sigma_s=s0, total=st, chi=np.array(chi))
    mats = [mat([0.25, 0.9], [[0.20, 0.03], [0.004, 0.80]], [0.006, 0.12], [1, 0]),
            mat([0.30, 1.2], [[0.25, 0.045], [0.002, 1.17]], [0, 0], [1, 0])]
    nz, H, G = 40, 60.0, 2
    mm = np.zeros(nz, int)
    mm[:8] = 1
    mm[-6:] = 1
    st = np.array([[mats[i].total[g] for i in mm] for g in range(G)])
    ops = {"sp3": AxialSP3Operator(1 / (3 * st), st, st, H / nz, axial_bc),
           "diffusion": AxialDiffusionOperator(1 / (3 * st), 0 * st, H / nz, axial_bc)}
    grid = Grid((1, 1, nz), (1.0, 1.0, H))
    for name, cls in (("sp3", SP3EigenSolver), ("diffusion", DiffusionEigenSolver)):
        ref = cls(grid, mats, mm.reshape(1, 1, nz), bc=("reflective", "reflective", axial_bc),
                  device="cpu").solve(tol_k=1e-12, tol_source=1e-11).k_eff
        L = np.zeros((G * nz, G * nz))
        F = np.zeros_like(L)
        for g in range(G):
            for j in range(nz):
                e = np.zeros((G, nz))
                e[g, j] = 1
                L[:, g * nz + j] = ops[name].leakage(e).ravel()
        for g in range(G):
            for j in range(nz):
                m = mats[mm[j]]
                L[g * nz + j, g * nz + j] += m.total[g] - m.sigma_s[g, g]
                for gf in range(G):
                    if gf != g:
                        L[g * nz + j, gf * nz + j] -= m.sigma_s[gf, g]
                    F[g * nz + j, gf * nz + j] = m.chi[g] * m.nu_sigma_f[gf]
        k = np.max(np.linalg.eigvals(np.linalg.solve(L, F)).real)
        assert k == pytest.approx(ref, abs=2e-9), name


@pytest.mark.parametrize("failing", ["vcycle", "always"])
def test_wielandt_cmfd_failures_recover_to_the_same_solution(failing, monkeypatch):
    """A Wielandt CMFD eigensolve that returns no consistent eigenpair (as the
    one-V-cycle solve did on Takeda model 1 at 5 cm layers) must not change
    the 2D/1D answer: the solver switches to BiCGStab group solves, and if
    those fail too, uses the power iteration on exact group solves for that
    outer. Forced failures here; both paths reach the power-CMFD k.
    Negative control (scratch, 2026-11-28): with neither recovery (a failed
    eigensolve keeps the transport iterate) the 'always' case does not
    converge in 60 outers."""
    from garnet._cmfd_2d1d import StackedCMFD
    mats = isotropic_materials()
    grid, material_map, active = small_problem(nz=4)
    kw = dict(active=active, n_polar=1, n_azi=4, axial_bc="vacuum", axial_solver="sp3")
    ref = TriSN2D1DSolver(grid, mats, material_map, cmfd_eigen="power", **kw).solve(
        tol_k=1e-11, tol_source=1e-9)
    original = StackedCMFD.eigensolve

    def eigensolve(self, mats_, phi0, k0, tol, shift=0.03, max_iterations=100):
        if failing == "always" or self.group_solve == "vcycle":
            return phi0, k0, False, 0
        return original(self, mats_, phi0, k0, tol, shift, max_iterations)
    monkeypatch.setattr(StackedCMFD, "eigensolve", eigensolve)
    solver = TriSN2D1DSolver(grid, mats, material_map, cmfd_eigen="wielandt", **kw)
    result = solver.solve(tol_k=1e-11, tol_source=1e-9, max_outer=60)
    assert result.converged
    assert result.k_eff == pytest.approx(ref.k_eff, abs=1e-9)
    assert solver.cmfd_group_solve_switches == 1
    assert (solver.cmfd_fallbacks > 0) == (failing == "always")
