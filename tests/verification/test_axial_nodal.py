"""Verification of the axial nodal (NEM) solver, garnet.axial_nodal.

References are independent of the nodal code: exact polynomial solutions, the
analytic bare-slab diffusion eigenvalue with Marshak ends, and the fine-mesh
finite-difference diffusion and SP3 column operators (the SP3 one verified
against the Cartesian SP3EigenSolver in test_tri_sn_2d1d.py), Richardson-
extrapolated. The 1D eigenproblem is solved the way the 2D/1D solver uses the
kernel: a CMFD (FD diffusion with axial drift) eigensolve alternating with
fixed-source nodal solves driven by its flux.

Negative controls (scratch negctl.py, 2026-12-01; each break against the
tolerance of the test it targets):
* the 10 a4 term dropped from the P0 balance row of the diffusion node:
  quartic test misses by 2.0e-2 in J (tolerance 1e-11);
* SP3 node without the 2 phi2_avg term in its Phi surface rows: quartic
  test misses by 2.3 in J1;
* Marshak cross terms of the SP3 ends zeroed: SP3 rodded column at 5 cm
  -108 pcm against +10 pcm correct (tolerance 15 pcm);
* the quadratic transverse-leakage fit replaced by zero weights: the
  transverse-leakage test misses by 0.075 (tolerance 1e-13);
* drift fitted to the CMFD flux instead of the nodal averages (bare slab):
  12 -> 111 iterations at 5 cm, no convergence in 300 at 2.5 cm; same k
  where it converges (a path change, not a fixed-point change).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from numpy.polynomial import legendre as leg
from numpy.polynomial import polynomial as P
from scipy.optimize import brentq

from garnet.axial_diffusion import AxialDiffusionOperator
from garnet.axial_nodal import (AxialNodalSolver, drift_bands, drift_faces, node_response,
                                transverse_leakage_weights)
from garnet.axial_sp3 import AxialSP3Operator

# Takeda model 1 two-group data: (Sigma_tr, nu Sigma_f, Sigma_s[from, to]),
# Sigma_t = Sigma_tr, chi = (1, 0)
TAKEDA = {
    "core": ([2.23775e-01, 1.03864e+00], [9.09319e-03, 2.90183e-01],
             [[1.92423e-01, 2.28253e-02], [0.0, 8.80439e-01]]),
    "refl": ([2.50367e-01, 1.64482e+00], [0.0, 0.0],
             [[1.93446e-01, 5.65042e-02], [0.0, 1.62452e+00]]),
    "rod": ([8.52325e-02, 2.17460e-01], [0.0, 0.0],
            [[6.77241e-02, 6.45461e-05], [0.0, 3.52358e-02]]),
}


def _legendre_moments(coef, a, b):
    """Legendre coefficients over [a, b] of the polynomial ``coef`` (z)."""
    xi = np.linspace(-1.0, 1.0, 9)
    return leg.legfit(xi, P.polyval(a + (b - a) * (xi + 1.0) / 2.0, coef), 4)


def test_nem_reproduces_quartic_solutions_exactly():
    """With Sigma0 = 0 a quartic Phi and a quadratic phi2 (SP3) solve the
    nodal equations exactly, on non-uniform nodes, so the fixed-source nodal
    solve must return the exact face currents and node averages. Diffusion:
    albedo ends matched to the solution; SP3: diagonal end laws matched to it
    (set through the solver's end matrices)."""
    w = np.array([3.0, 5.0, 4.0, 2.0, 6.0])
    z = np.concatenate([[0.0], np.cumsum(w)])
    H, nz, D1 = z[-1], w.size, 1.1

    def moments(c):
        return np.array([_legendre_moments(c, z[i], z[i + 1])[:3] for i in range(nz)]).T

    Phi = np.array([2.0, 0.3, -0.05, 0.004, -1e-4])
    q = -D1 * P.polyder(Phi, 2)
    J = -D1 * P.polyval(z, P.polyder(Phi))
    bc = (-J[0] / P.polyval(0.0, Phi), J[-1] / P.polyval(H, Phi))
    s = AxialNodalSolver(np.full((1, 1, nz), D1), 0.0, w, bc=bc)
    Jn = s.solve_group(0, moments(q)[:, None])
    np.testing.assert_allclose(Jn[0], J, atol=1e-11)
    np.testing.assert_allclose(s.average[0, 0], moments(Phi)[0], atol=1e-11)

    S2, S3 = 0.8, 0.9
    D2 = 9.0 / (35.0 * S3)
    p2 = np.array([0.4, -0.02, 0.003])
    # 2/5 D1 Phi'' = Sig2 phi2 - D2 phi2''
    rhs = (S2 * p2 - D2 * np.concatenate([P.polyder(p2, 2), [0.0, 0.0]])) / (0.4 * D1)
    Phi = np.concatenate([[1.5, -0.1], P.polyint(rhs, 2)[2:]])
    q = -D1 * P.polyder(Phi, 2)
    J1 = -D1 * P.polyval(z, P.polyder(Phi))
    J2 = -D2 * P.polyval(z, P.polyder(p2))
    # U-form: U_1 = Phi, U_2 = 3 phi2, J_2 = -U_2' / (7 Sigma_3) = (5/3) J2
    s = AxialNodalSolver(np.full((1, 1, nz), D1), 0.0, w, bc="reflective",
                         closure="sp3", sigma_l={2: S2, 3: S3})
    J2u = 5.0 / 3.0 * J2
    s._ends = [np.diag([-J1[0] / P.polyval(0.0, Phi), -J2u[0] / (3 * P.polyval(0.0, p2))]),
               np.diag([J1[-1] / P.polyval(H, Phi), J2u[-1] / (3 * P.polyval(H, p2))])]
    Jn = s.solve_group(0, moments(q)[:, None])
    np.testing.assert_allclose(Jn[0], J1, atol=1e-11)
    np.testing.assert_allclose(s.surface[0, :, 1], 3 * P.polyval(z, p2), atol=1e-11)
    phi0 = P.polysub(Phi, 2.0 * p2)
    np.testing.assert_allclose(s.average[0, 0], moments(phi0)[0], atol=1e-11)
    np.testing.assert_allclose(s.moment_average[0, 1, 0], 3 * moments(p2)[0], atol=1e-11)


def test_transverse_leakage_fit_reproduces_quadratic_moments():
    """Interior nodes: the P1, P2 moments of a quadratic are recovered exactly
    from the averages of three non-uniform nodes. End nodes (mirrored ghost):
    a constant gives zero moments."""
    w = np.array([2.0, 3.0, 5.0, 1.5, 4.0])
    z = np.concatenate([[0.0], np.cumsum(w)])
    c = np.array([0.7, -0.3, 0.05])
    avg = np.array([_legendre_moments(c, z[i], z[i + 1])[0] for i in range(w.size)])
    s = AxialNodalSolver(np.ones((1, 1, w.size)), 1.0, w)
    m = s.transverse_moments(avg[None, None])[:, 0, 0]
    for i in range(1, w.size - 1):
        np.testing.assert_allclose(m[:, i], _legendre_moments(c, z[i], z[i + 1])[1:3],
                                   atol=1e-13)
    W = transverse_leakage_weights(w)
    np.testing.assert_allclose(W.sum(axis=-1), 0.0, atol=1e-13)


def test_node_response_is_consistent_between_diffusion_and_sp3():
    """With Sigma_2 -> large the SP3 node drives U_2 -> 0 and its U_1 response
    tends to the diffusion (one-moment) node's."""
    d1, s0, h = 1.3, 0.05, 5.0
    rd = node_response(np.array([d1]), np.array([[s0]]), h, [1.0], [1.0])
    big = 1e9
    A = s0 * np.array([[1.0, -2.0 / 3.0], [-2.0 / 3.0, 4.0 / 9.0]]) \
        + big * np.array([[0.0, 0.0], [0.0, 5.0 / 9.0]])
    rs = node_response(np.array([d1, 1.0]), A, h, [1.0, -2.0 / 3.0], [1.0, -2.0 / 3.0])
    # SP3 inputs (U1_L, U1_R, U2_L, U2_R, q, q1, q2), outputs (J1_L, J1_R, J2_L,
    # J2_R, phi0, m1, m2, U1bar, U2bar); diffusion (U_L, U_R, q, q1, q2) /
    # (J_L, J_R, phi0, m1, m2, Ubar)
    rs_d = rs[[0, 1, 4, 5, 6, 7]][:, [0, 1, 4, 5, 6]]
    np.testing.assert_allclose(rs_d, rd, rtol=1e-6, atol=1e-8)


# ---- 1D eigenproblems ----------------------------------------------------------

def _column(regions, h):
    names = []
    for name, length in regions:
        n = int(round(length / h))
        assert abs(n * h - length) < 1e-9
        names += [name] * n
    st = np.array([[TAKEDA[n][0][g] for n in names] for g in range(2)])
    nsf = np.array([[TAKEDA[n][1][g] for n in names] for g in range(2)])
    ss = np.array([[[TAKEDA[n][2][gf][gt] for n in names] for gt in range(2)]
                   for gf in range(2)])
    chi = np.zeros_like(st)
    chi[0] = 1.0
    return dict(st=st, nsf=nsf, ss=ss, chi=chi, h=h)


def _power(L, F, tol=1e-13):
    lu = spl.splu(sp.csc_matrix(L))
    x, k = np.ones(L.shape[0]), 1.0
    for _ in range(100000):
        y = lu.solve(F @ x)
        k_new = (F @ y).sum() / (F @ x).sum()
        y /= np.abs(y).max()
        if np.abs(y - x).max() < tol and abs(k_new - k) < tol:
            return k_new, y
        x, k = y, k_new
    raise RuntimeError("power iteration did not converge")


def _loss_production(c, leak):
    """Multigroup loss and production matrices with per-group leakage blocks
    ``leak`` (lists of sparse matrices) in an extended unknown space whose
    first G nz entries are phi0."""
    G, nz = c["st"].shape
    n = leak[0].shape[0]
    blocks = [[sp.csr_matrix((n, n)) for _ in range(G)] for _ in range(G)]
    prod = [[sp.csr_matrix((n, n)) for _ in range(G)] for _ in range(G)]

    def pad(d):
        v = np.zeros(n)
        v[:nz] = d
        return sp.diags(v)
    for g in range(G):
        blocks[g][g] = leak[g] + pad(c["st"][g] - c["ss"][g, g])
        for gf in range(G):
            if gf != g:
                blocks[g][gf] = -pad(c["ss"][gf, g])
            prod[g][gf] = pad(c["chi"][g] * c["nsf"][gf])
    return sp.bmat(blocks, format="csr"), sp.bmat(prod, format="csr")


def _fd_k(c, kind, bc="vacuum"):
    G, nz = c["st"].shape
    D = 1.0 / (3.0 * c["st"])
    if kind == "diffusion":
        op = AxialDiffusionOperator(D, 0.0 * D, c["h"], bc)
        leak = [sp.diags([op.lower[g], op.diagonal[g], op.upper[g]], [-1, 0, 1])
                for g in range(G)]
    else:
        # phi0 and phi2 together: [[B11, B12], [B21, B22]]
        op = AxialSP3Operator(D, c["st"], c["st"], c["h"], bc)

        def tri(t, g):
            return sp.diags([t[1][g], t[0][g], t[2][g]], [-1, 0, 1])
        leak = [sp.bmat([[tri(op.B11, g), tri(op.B12, g)], [tri(op.B21, g), tri(op.B22, g)]])
                for g in range(G)]
    return _power(*_loss_production(c, leak))[0]


def _nodal_k(c, kind, bc="vacuum", fit="nodal", maxit=300, tol=1e-12):
    """1D CMFD-nodal eigen iteration; returns (k, iterations or -1)."""
    G, nz = c["st"].shape
    D = 1.0 / (3.0 * c["st"])
    rem = np.array([c["st"][g] - c["ss"][g, g] for g in range(G)])
    scat = [[None if gf == gt else c["ss"][gf, gt][None] for gt in range(G)]
            for gf in range(G)]
    nod = AxialNodalSolver(D[:, None], rem[:, None], c["h"], bc, nsf=c["nsf"][:, None],
                           chi=c["chi"][:, None], scatter=scat, closure=kind,
                           sigma_l={l: c["st"][:, None] for l in range(2, 6)})
    fd = AxialDiffusionOperator(D, 0.0 * D, c["h"], bc)
    phi, k = np.ones((G, nz)), 1.0
    for it in range(maxit):
        J = nod.currents(phi[:, None], k, None, sweeps=3)[:, 0]
        ref = nod.average[:, 0] if fit == "nodal" else phi
        Jd = fd.currents(ref)
        leak = []
        for g in range(G):
            d, lo, up = drift_bands(J[g][None], Jd[g][None], ref[g][None], fd.widths)
            leak.append(sp.diags([fd.lower[g] + lo[0], fd.diagonal[g] + d[0],
                                  fd.upper[g] + up[0]], [-1, 0, 1]))
        k_new, x = _power(*_loss_production(c, leak))
        x = x.reshape(G, nz)
        x *= (c["nsf"] * phi).sum() / (c["nsf"] * x).sum()
        done = abs(k_new - k) < tol and np.abs(x - phi).max() < 10 * tol * phi.max()
        phi, k = x, k_new
        if done:
            return k, it + 1
    return k, -1


def _cartesian_k(regions, h, kind):
    """k of GARNET's Cartesian solver for the column (reflective sides,
    vacuum ends with the coupled Marshak law): diffusion, SP3, or SDP_N of
    order 1, 2 (``SDPNEigenSolver``; ``SDP1EigenSolver`` uses per-moment
    Robin ends instead)."""
    from garnet import DiffusionEigenSolver, Grid, Material, SP3EigenSolver
    from garnet.solver import SDPNEigenSolver
    names = list(TAKEDA)
    mats = []
    for n in names:
        st, nsf, ss = (np.array(x) for x in TAKEDA[n])
        mats.append(Material(diffusion=1 / (3 * st), sigma_a=st - ss.sum(axis=1),
                             nu_sigma_f=nsf, sigma_s=ss, total=st, chi=np.array([1.0, 0.0])))
    mm = []
    for name, length in regions:
        mm += [names.index(name)] * int(round(length / h))
    nz = len(mm)
    cls = {"diffusion": DiffusionEigenSolver, "sp3": SP3EigenSolver,
           "sdp1": type("SDP1Marshak", (SDPNEigenSolver,), {"_order": 1}),
           "sdp2": type("SDP2Marshak", (SDPNEigenSolver,), {"_order": 2})}[kind]
    grid = Grid((1, 1, nz), (1.0, 1.0, nz * h))
    # Fork: the settled-source policy asks each moment block for about 1e-11.
    # Restarted Jacobi-GMRES (the SDP_N default) stalls near 4e-9 on the
    # 0.125 cm mesh and raises after 5000 iterations; BiCGStab reaches it.
    extra = {"linear_solver": "bicgstab"} if kind in ("sdp1", "sdp2") else {}
    result = cls(grid, mats, np.array(mm).reshape(1, 1, nz),
                 bc=("reflective", "reflective", "vacuum"), device="cpu",
                 **extra).solve(tol_k=1e-10, tol_source=1e-9)
    assert result.converged
    return result.k_eff


@pytest.mark.parametrize("kind", ["diffusion", "sp3", "sdp1", "sdp2"])
def test_nem_closures_match_the_cartesian_solvers(kind):
    """Every U-form closure against GARNET's Cartesian solver of the same
    closure (Takeda data; core 15 / rod 10 / core 15 / reflector 10 cm, so
    fuel faces the lower vacuum end and the Marshak law matters; coupled
    Marshak ends; fine mesh 0.25 / 0.125 cm, Richardson).

    NEM error (pcm) at 5 / 2.5 / 1.25 cm nodes: diffusion +2.4 / +0.1 /
    +0.01, SP3 +14.6 / +1.3 / +0.01, SDP1 +18.2 / +2.0 / +0.04, SDP2 +25.1 /
    +6.2 / +0.49 (0.625 cm: -0.06); the Cartesian solvers at 5 cm cells:
    +1142 / +1235 / +1266 / +1267. The closures differ by far more than the
    tolerances (references: SP3 - diffusion +2531, SDP1 - SP3 +218, SDP2 -
    SP3 +265 pcm).

    Negative controls at 1.25 cm (scratch negsdp2.py / negsdp3.py; tolerance
    2 pcm): per-moment Robin (1/2) ends instead of the coupled Marshak
    matrix -133 / -196 / -147 (SP3 / SDP1 / SDP2); the SP_N family's Marshak
    matrix with the SDP_N tables -69 (SDP1), -6.5 (SDP2); the SP_N tables
    with the SDP_N Marshak matrix -150 / -47."""
    regions = [("core", 15), ("rod", 10), ("core", 15), ("refl", 10)]
    k1 = _cartesian_k(regions, 0.25, kind)
    k2 = _cartesian_k(regions, 0.125, kind)
    k_ref = k2 + (k2 - k1) / 3.0
    err = {}
    for h in (5.0, 1.25):
        k, its = _nodal_k(_column(regions, h), kind)
        assert its > 0
        err[h] = (k - k_ref) * 1e5
    assert abs(err[5.0]) < 30.0
    assert abs(err[1.25]) < 2.0
    assert abs(_cartesian_k(regions, 5.0, kind) - k_ref) * 1e5 > 1000.0


@pytest.mark.parametrize("h", [10.0, 5.0])
def test_nem_bare_slab_matches_the_analytic_eigenvalue(h):
    """One group, homogeneous 40 cm slab, Marshak ends: k = nuSf / (Sa + D B^2)
    with D B tan(B H / 2) = 1/2. NEM: 0.017 pcm at 10 cm, 3e-4 pcm at 5 cm;
    FD at the same nodes: +898 and +227 pcm."""
    H, D, sa, nsf = 40.0, 1.2, 0.03, 0.04
    B = brentq(lambda b: D * b * np.tan(b * H / 2) - 0.5, 1e-9, np.pi / H - 1e-12)
    k_exact = nsf / (sa + D * B * B)
    nz = int(H / h)
    st = 1.0 / (3.0 * D)
    c = dict(st=np.full((1, nz), st), nsf=np.full((1, nz), nsf),
             ss=np.full((1, 1, nz), st - sa), chi=np.ones((1, nz)), h=h)
    k, its = _nodal_k(c, "diffusion")
    assert its > 0
    assert abs(k - k_exact) * 1e5 < (0.05 if h == 10.0 else 0.002)
    assert abs(_fd_k(c, "diffusion") - k_exact) * 1e5 > 200.0     # the feature matters


@pytest.mark.parametrize("kind", ["diffusion", "sp3"])
def test_nem_two_group_rodded_column_converges_at_fourth_order(kind):
    """Takeda model 1 data, reflector / core / rod / core / reflector (10 cm
    each), vacuum ends, against fine-mesh FD (h = 0.1, 0.05 cm, Richardson).
    NEM at 5 cm nodes: +2.6 (diffusion) / +10.2 (SP3) pcm; 10 -> 5 cm cuts the
    error by more than 2^3. FD at 5 cm: +367 / +600 pcm."""
    regions = [("refl", 10), ("core", 10), ("rod", 10), ("core", 10), ("refl", 10)]
    k1 = _fd_k(_column(regions, 0.1), kind)
    k2 = _fd_k(_column(regions, 0.05), kind)
    k_ref = k2 + (k2 - k1) / 3.0
    err = {}
    for h in (10.0, 5.0):
        k, its = _nodal_k(_column(regions, h), kind)
        assert its > 0
        err[h] = (k - k_ref) * 1e5
    assert abs(err[5.0]) < 15.0
    assert abs(err[10.0]) / abs(err[5.0]) > 8.0
    assert abs(_fd_k(_column(regions, 5.0), kind) - k_ref) * 1e5 > 300.0


# ---- drift bands where the flux is not usable ------------------------------------

@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("low", [0.0, 0.6])
def test_drift_bands_give_no_drift_on_the_faces_of_cells_without_a_usable_flux(positive, low):
    """The bands applied to the flux give the divergence of the current
    correction J_target - J_fd of the faces whose cells all have a flux above
    ``low``, and nothing from the other faces; they stay of the size of a
    current over a usable flux. Columns with a small negative cell (the sum
    with its neighbour positive), a zero end cell, two negative cells in a
    row and a negative end cell; with ``positive`` also faces in the
    one-sided form.

    Broken on purpose (2026-12-12; tolerance 1e-12, the correct bands close
    to 1e-16): no guard at all -> the balance is off by 2e+299 (low = 0) and
    4e+298 (low = 0.6); the ends unguarded -> 2e+298; the interior faces
    unguarded -> 2e+299 and 4e+298; the level ignored (cells at or below
    zero only) -> 8e-2 for low = 0.6; the cells in ``out`` not left out ->
    their faces stay in."""
    rng = np.random.default_rng(5)
    ncol, nz = 5, 6
    w = rng.uniform(1.0, 3.0, nz)
    phi = rng.uniform(0.7, 2.0, (ncol, nz))
    phi[0, 1] = 0.3                                   # usable only for low = 0
    phi[1, 2] = -1e-3
    phi[2, 0] = 0.0
    phi[3, 3:5] = -0.4, -0.1
    phi[4, -1] = -0.2
    cond = rng.uniform(0.02, 0.2, (ncol, nz - 1))
    Jfd = rng.normal(0.0, 0.1, (ncol, nz + 1))
    Jfd[:, 1:-1] = cond * (phi[:, :-1] - phi[:, 1:])
    Jt = Jfd + rng.normal(0.0, 0.3, Jfd.shape)
    live = drift_faces(phi, low)
    usable = phi > low
    assert live.shape == (ncol, nz + 1)
    assert np.array_equal(live[:, 1:-1], usable[:, :-1] & usable[:, 1:])
    assert np.array_equal(live[:, 0], usable[:, 0]) and np.array_equal(live[:, -1], usable[:, -1])
    assert (~live).sum() == (9 if low == 0.0 else 11)
    out = rng.random(phi.shape) < 0.2                 # cells left out whatever their flux
    left = drift_faces(phi, low, out)
    usable_left = usable & ~out
    assert np.array_equal(left[:, 1:-1], usable_left[:, :-1] & usable_left[:, 1:])
    assert np.array_equal(left[:, 0], usable_left[:, 0])
    assert np.array_equal(left[:, -1], usable_left[:, -1]) and (live & ~left).sum() >= 5
    d, lo, up = drift_bands(Jt, Jfd, phi, w, cond if positive else None, low=low)
    if positive:                                      # the one-sided form is in use
        dh = (Jt - Jfd)[:, 1:-1] / (phi[:, :-1] + phi[:, 1:])
        assert (live[:, 1:-1] & (np.abs(dh) > cond)).sum() >= 5
        # with the two-point bands -D~ / w: no positive off-diagonal
        assert ((lo - cond / w[1:])[live[:, 1:-1]] <= 1e-15).all()
        assert ((up - cond / w[:-1])[live[:, 1:-1]] <= 1e-15).all()
    applied = d * phi
    applied[:, 1:] += lo * phi[:, :-1]
    applied[:, :-1] += up * phi[:, 1:]
    dJ = np.where(live, Jt - Jfd, 0.0)
    np.testing.assert_allclose(applied, (dJ[:, 1:] - dJ[:, :-1]) / w, rtol=0, atol=1e-12)
    largest = max(np.abs(d).max(), np.abs(lo).max(), np.abs(up).max())
    assert largest < 4.0 * np.abs(Jt - Jfd).max() / phi[usable].min() / w.min()


# ---- column blocks -------------------------------------------------------------

def _random_columns(xp=np, ncol=30, nz=5, G=3, seed=11, **kw):
    """An SP3 problem of ``ncol`` random heterogeneous columns: G groups with
    down- and up-scatter, fission in group 0, non-uniform nodes; fluxes and a
    radial transverse leakage of both signs."""
    rng = np.random.default_rng(seed)
    sh = (G, ncol, nz)
    d1 = rng.uniform(0.5, 1.5, sh)
    sr = rng.uniform(0.02, 0.2, sh)
    chi = np.zeros(sh)
    chi[0] = 1.0
    scatter = [[None if gf == gt else rng.uniform(0.0, 0.05 if gt > gf else 0.005, (ncol, nz))
                for gt in range(G)] for gf in range(G)]
    nod = AxialNodalSolver(d1, sr, rng.uniform(4.0, 20.0, nz), ("vacuum", "reflective"),
                           nsf=rng.uniform(0.0, 0.1, sh), chi=chi, scatter=scatter,
                           closure="sp3", sigma_l={2: sr + 0.3, 3: sr + 0.5}, xp=xp, **kw)
    calls = [(rng.uniform(0.5, 2.0, sh), rng.uniform(-0.01, 0.02, sh)) for _ in range(3)]
    return nod, calls


def _run_calls(nod, calls, xp=np, leakage=True, **kw):
    """J, averages, moments, U averages and surface values after each call."""
    out = []
    for phi, tl in calls:
        J = nod.currents(xp.asarray(phi), 1.1, xp.asarray(tl) if leakage else None, sweeps=2,
                         **kw)
        out.append([np.array(xp.asnumpy(a) if xp is not np else a) for a in
                    (J, nod.average, nod.moments, nod.moment_average, nod.surface)])
    return out


@pytest.mark.parametrize("leakage, kw", [
    (True, dict()), (True, dict(tl_shape="flux")), (True, dict(split=False)), (False, dict())],
    ids=["split-quadratic", "split-flux", "unsplit", "no-leakage"])
def test_column_blocks_give_the_unblocked_solve(leakage, kw):
    """The nodal problem of every column is independent, so solving blocks of
    columns must give the solve of all columns at once, bit for bit on the
    host: three calls in a row (the lagged phi0 moments carry over), every
    path of the transverse leakage, 30 columns in blocks of 7 (the last one
    of 2).

    Broken on purpose (2026-12-13, scratch nodalmem/negctl.py): the block's
    lagged moments taken one column to the right -> J off by up to 1.8e-2 in
    all four paths; the block's currents written to a copy of J -> 96-100 %
    of J left as uninitialized memory; the surface values of the last block
    only -> shape (2, 6, 2) against (30, 6, 2); lam (the implicit leakage)
    not cut to the block -> broadcast error in split-quadratic, the path
    that uses it; the blocks sharing the solver's factor cache -> broadcast
    error in the unsplit and no-leakage paths, the ones that cache (blocks
    of equal size would get another block's factors silently; the short
    last block makes it loud)."""
    ref, calls = _random_columns(block_bytes=None)
    blocked, _ = _random_columns()
    blocked.block_bytes = 7.5 * blocked.column_bytes()
    assert [c1 - c0 for c0, c1 in blocked._blocks()] == [7, 7, 7, 7, 2]
    want = _run_calls(ref, calls, leakage=leakage, **kw)
    got = _run_calls(blocked, calls, leakage=leakage, **kw)
    assert np.abs(want[-1][0]).max() > 1e-3 and np.abs(want[-1][2]).max() > 1e-4
    for w, g in zip(want, got):
        for a, b in zip(g, w):
            np.testing.assert_array_equal(a, b)


def test_column_blocks_bound_the_working_memory():
    """The point of the blocks: the arrays a call allocates (traced by
    tracemalloc, which sees NumPy's buffers) stay near ``block_bytes`` plus
    the call's full-size arrays (currents, leakage and its moments), where
    all columns at once take about :meth:`column_bytes` per column (31.4 MB
    traced against 44.8 MB estimated: the estimate also counts the copies
    inside the batched solve, which tracemalloc does not see on the host and
    which CuPy makes on the device).

    Broken on purpose (2026-12-13, scratch nodalmem/negctl.py): _blocks
    returning one block whatever block_bytes -> peak 31.4 MB against the
    bound of 4.8 MB (2.6 MB with the blocks)."""
    import tracemalloc
    ncol, nz, G = 1000, 6, 4
    peaks = []
    for block_bytes in (None, 2 << 20):
        nod, calls = _random_columns(ncol=ncol, nz=nz, G=G, block_bytes=block_bytes)
        phi, tl = calls[0]
        tracemalloc.start()
        nod.currents(phi, 1.0, tl, sweeps=2)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    full, blocked = peaks
    call_arrays = 12 * G * ncol * (nz + 1) * 8
    assert 0.5 * nod.column_bytes() * ncol < full < 1.3 * nod.column_bytes() * ncol + call_arrays
    assert blocked < (2 << 20) + call_arrays


def test_column_blocks_on_the_gpu_give_the_unblocked_solve():
    """Blocks on the device: the same as all columns at once on the device
    to rounding (the batched device kernels may round differently for
    another batch size), and as the host to the tolerance of the host test
    above."""
    cp = _gpu()
    ref, calls = _random_columns(cp, ncol=600, block_bytes=None)
    blocked, _ = _random_columns(cp, ncol=600)
    blocked.block_bytes = 64.5 * blocked.column_bytes()
    host, _ = _random_columns(ncol=600, block_bytes=None)
    assert len(blocked._blocks()) == 10
    want = _run_calls(ref, calls, cp)
    got = _run_calls(blocked, calls, cp)
    on_host = _run_calls(host, calls)
    for w, g, h in zip(want, got, on_host):
        for a, b, c in zip(g, w, h):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12 * np.abs(b).max())
            np.testing.assert_allclose(a, c, rtol=1e-9, atol=1e-9 * np.abs(c).max())


# ---- the small dense solves of the node responses --------------------------------

class _NoDeviceLinalg:
    """An array module whose own batched solves must not be used."""
    asarray = staticmethod(np.asarray)
    asnumpy = staticmethod(np.asarray)

    class linalg:
        @staticmethod
        def solve(A, B):
            raise AssertionError("device batched solve used")

        @staticmethod
        def inv(A):
            raise AssertionError("device batched inverse used")


def test_small_solves_run_on_the_host_on_rocm(monkeypatch):
    """On ROCm (CuPy's runtime reports HIP) the node systems and the block
    inverses go through NumPy; elsewhere through the array module.

    Broken on purpose (2026-12-12): _small_solve or _small_inv calling the
    array module whatever the runtime -> "device batched solve used"."""
    import garnet.axial_nodal as an
    rng = np.random.default_rng(3)
    A = rng.normal(size=(7, 4, 4)) + 8.0 * np.eye(4)
    B = rng.normal(size=(7, 4, 3))
    monkeypatch.setattr(an, "_on_hip", lambda xp: True)
    np.testing.assert_allclose(an._small_solve(_NoDeviceLinalg, A, B), np.linalg.solve(A, B),
                               rtol=1e-13)
    np.testing.assert_allclose(an._small_inv(_NoDeviceLinalg, A), np.linalg.inv(A), rtol=1e-13)
    monkeypatch.setattr(an, "_on_hip", lambda xp: False)
    with pytest.raises(AssertionError, match="device batched solve"):
        an._small_solve(_NoDeviceLinalg, A, B)
    with pytest.raises(AssertionError, match="device batched inverse"):
        an._small_inv(_NoDeviceLinalg, A)
    monkeypatch.undo()
    assert an._on_hip(np) is False


def _gpu():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no GPU")
    except Exception:
        pytest.skip("no GPU")
    return cp


def test_node_responses_of_many_nodes_on_the_gpu_equal_the_host():
    """6,000 SP3 nodes (10 x 10 systems that need row exchanges) on the
    device against NumPy, and the node solver of 2,000 columns x 3 nodes
    (its 2 x 2 block inverses, its currents and averages).

    Broken on purpose (2026-12-12, Radeon / ROCm; tolerance 1e-9, the host
    route agrees to rounding): _small_solve calling cupy.linalg.solve -> the
    responses are off by 6 (1.6e+3 relative): the batched LU of hipBLAS is
    wrong above about a thousand such systems. _small_inv calling
    cupy.linalg.inv passes here (2 x 2 blocks are inverted correctly); only
    test_small_solves_run_on_the_host_on_rocm sees that route."""
    cp = _gpu()
    rng = np.random.default_rng(7)
    n = 6000
    D = rng.uniform(0.3, 1.5, (n, 2))
    s0, s2 = rng.uniform(0.01, 0.3, n), rng.uniform(0.3, 1.5, n)
    A = np.zeros((n, 2, 2))
    A[:, 0, 0], A[:, 0, 1], A[:, 1, 0] = s0, -2.0 / 3.0 * s0, -2.0 / 3.0 * s0
    A[:, 1, 1] = 4.0 / 9.0 * s0 + 5.0 / 9.0 * s2
    h = rng.uniform(2.0, 25.0, n)
    u = v = [1.0, -2.0 / 3.0]
    host = node_response(D, A, h, u, v)
    dev = cp.asnumpy(node_response(cp.asarray(D), cp.asarray(A), cp.asarray(h), u, v))
    np.testing.assert_allclose(dev, host, rtol=1e-9, atol=1e-9 * np.abs(host).max())

    ncol, nz = 2000, 3
    d1 = rng.uniform(0.5, 1.5, (2, ncol, nz))
    sr = rng.uniform(0.02, 0.2, (2, ncol, nz))
    chi = np.zeros((2, ncol, nz))
    chi[0] = 1.0
    kw = dict(nsf=rng.uniform(0.0, 0.1, (2, ncol, nz)), chi=chi, closure="sp3",
              sigma_l={2: sr + 0.3, 3: sr + 0.5})
    phi = rng.uniform(0.5, 2.0, (2, ncol, nz))
    tl = rng.uniform(-0.01, 0.02, (2, ncol, nz))
    out = []
    for xp in (np, cp):
        nod = AxialNodalSolver(d1, sr, np.array([10.0, 20.0, 10.0]), "vacuum", xp=xp, **kw)
        J = nod.currents(xp.asarray(phi), 1.0, xp.asarray(tl))
        out.append((cp.asnumpy(cp.asarray(J)), cp.asnumpy(cp.asarray(nod.average))))
    assert np.abs(out[0][0]).max() > 1e-3
    for a, b in zip(out[1], out[0]):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9 * np.abs(b).max())
