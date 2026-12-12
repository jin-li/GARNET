"""Coarse-mesh CMFD of the 2D/1D solvers (garnet._coarse_cmfd).

The coarse CMFD only accelerates the outer iteration: the 2D/1D fixed point
is that of the fine-mesh CMFD for every aggregation, partial blocks at the
lattice edge included. References:

* the fine-mesh CMFD solve (``cmfd_coarsening=1``) of the same problem, on
  triangles (C5G7-data rodded extrusion with an inactive cell, blocks that do
  and do not divide the lattice) and on Cartesian planes;
* ``_BlockCMFD`` below: the first, Cartesian-only coarse CMFD (block
  averages by reshape, coarse faces by strided slices of the fine face
  families), an independent implementation that the general aggregation
  must reproduce update by update.

Negative controls (scratch patches of garnet/_coarse_cmfd.py, 2026-12-02):
in the test docstrings.
"""

import types
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from garnet import Grid
from garnet.backend import asnumpy
from garnet.cart_2d1d import CartSN2D1DSolver, cartesian_families
from garnet.sn_2d1d import TriSN2D1DSolver

from test_cart_2d1d import _materials as cart_materials
from test_tri_sn_2d1d import _c5g7_rodded

TIGHT = dict(tol_k=1e-10, tol_source=1e-9)


class _BlockCMFD:
    """Reference: the first, Cartesian-only coarse CMFD of CartSN2D1DSolver
    (2026-12-01), kept as an independent implementation of the same method:
    blocks of r x r
    transport cells per plane (MPACT's pin-cell CMFD under its fine MOC
    mesh). Restriction: block-averaged flux, flux-weighted cross sections
    (fission-source-weighted chi), so the coarse reaction rates are the fine
    ones; coarse radial currents the averages of the fine face currents along
    each coarse face; coarse axial currents the averages of the fine (nodal)
    axial currents over each coarse column, fitted as coarse axial drift.
    Prolongation: each fine flux is scaled by its block's coarse flux ratio.
    At the transport fixed point the ratios are 1."""

    def __init__(self, solver, r):
        from garnet._cmfd_2d1d import StackedCMFD
        from garnet.axial_diffusion import AxialDiffusionOperator
        p = solver.planar
        nx, ny, nz = p.nx, p.ny, p.nz
        if nx % r or ny % r:
            raise ValueError(f"cmfd_coarsening={r} must divide the lattice ({nx} x {ny})")
        self.r, self.s = r, solver
        self.ncx, self.ncy, self.nz = nx // r, ny // r, nz
        self.Nc = self.ncx * self.ncy * nz
        G = self.G = p.G
        self.xp = p.xp
        # volume-averaged data for the fixed parts (coupling beta, start)
        st = np.stack([self.restrict(p.st[g].reshape(-1)) for g in range(G)])
        ss = np.stack([self.restrict(p.ss_self[g].reshape(-1)) for g in range(G)])
        shim = types.SimpleNamespace(xp=p.xp, G=G, N=self.Nc, _act_flat=np.ones(self.Nc, bool),
                                     st=st, ss_self=ss)
        # coarse axial diffusion operator on the coarse columns
        D = solver.axial.diffusion                                   # (G, ncol, nz)
        self.Dc = self.restrict_columns(D)
        self.axial = AxialDiffusionOperator(self.Dc, 0.0 * self.Dc, solver.dz,
                                            solver._axial_bc)
        ncol_c = self.ncx * self.ncy
        self.cols = (np.arange(nz)[None, :] * ncol_c + np.arange(ncol_c)[:, None])
        mats = [self.axial_matrix(g) for g in range(G)]
        self.cmfd = StackedCMFD(
            shim, mats, [self.restrict(p.nsf[g].reshape(-1)) for g in range(G)],
            [self.restrict(p.chi[g].reshape(-1)) for g in range(G)],
            [[None if p.scatter[gf][gt] is None else self.restrict(p.scatter[gf][gt].reshape(-1))
              for gt in range(G)] for gf in range(G)],
            # the preconditioner rule of AggregatedCMFD (exact LU on the host
            # for a coarse CMFD this small): with pyamg installed the solver's
            # cmfd_precond is AMG, the two inexact eigensolves then agree only
            # to their tolerance (3e-7 in k on the GH200 nodes, 2026-12-02)
            precond="lu" if solver._coarse.host else solver.cmfd_precond,
            families=cartesian_families(self.ncx, self.ncy, nz, r * p.hx, r * p.hy),
            **solver.cmfd_options)

    # ---- restriction / prolongation -------------------------------------------
    def restrict(self, x):
        """Fine cell field (N,) -> coarse block averages (Nc,)."""
        r, xp = self.r, np if isinstance(x, np.ndarray) else self.xp
        return x.reshape(self.nz, self.ncx, r, self.ncy, r).mean(axis=(2, 4)).reshape(-1)

    def prolong(self, xc):
        r = self.r
        xc = xc.reshape(self.nz, self.ncx, 1, self.ncy, 1)
        return np.broadcast_to(xc, (self.nz, self.ncx, r, self.ncy, r)).reshape(-1)

    def restrict_columns(self, a):
        """Fine column arrays (..., ncol, n) -> coarse columns (..., ncol_c, n)."""
        r = self.r
        lead, n = a.shape[:-2], a.shape[-1]
        return a.reshape(lead + (self.ncx, r, self.ncy, r, n)).mean(
            axis=(-4, -2)).reshape(lead + (self.ncx * self.ncy, n))

    def restrict_currents(self, J):
        """Fine radial face families (+x, -x, +y, -y), (nz, nx, ny) each ->
        coarse ones: the fine currents on each coarse face, averaged."""
        r, nz, ncx, ncy = self.r, self.nz, self.ncx, self.ncy
        Jpx, Jmx, Jpy, Jmy = J
        return [Jpx[:, r - 1::r, :].reshape(nz, ncx, ncy, r).mean(axis=3),
                Jmx[:, 0::r, :].reshape(nz, ncx, ncy, r).mean(axis=3),
                Jpy[:, :, r - 1::r].reshape(nz, ncx, r, ncy).mean(axis=2),
                Jmy[:, :, 0::r].reshape(nz, ncx, r, ncy).mean(axis=2)]

    def axial_matrix(self, g, drift=None):
        ax, cols = self.axial, self.cols
        dd = (0.0, 0.0, 0.0) if drift is None else drift
        rows, cidx = [cols.ravel()], [cols.ravel()]
        vals = [(ax.diagonal[g] - ax.removal[g] + dd[0]).ravel()]
        if self.nz > 1:
            rows += [cols[:, 1:].ravel(), cols[:, :-1].ravel()]
            cidx += [cols[:, :-1].ravel(), cols[:, 1:].ravel()]
            vals += [(ax.lower[g] + dd[1]).ravel(), (ax.upper[g] + dd[2]).ravel()]
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cidx))),
                             shape=(self.Nc, self.Nc))

    # ---- the coarse eigenproblem ------------------------------------------------
    def update(self, phi_h, cmfd_inputs, k, tol, shift):
        """Coarse CMFD eigensolve from the transport fluxes ``phi_h`` and
        current sweeps; returns (fine fluxes, k, ok)."""
        from garnet.axial_nodal import drift_bands
        s, p, G, xp = self.s, self.s.planar, self.G, self.xp
        phi = [np.asarray(x) for x in phi_h]
        phic = [self.restrict(x) for x in phi]
        safe = [np.where(pc > 0.0, pc, 1.0) for pc in phic]
        rem = [self.restrict((p.st[g] - p.ss_self[g]).reshape(-1) * phi[g]) / safe[g]
               for g in range(G)]
        nsf = [self.restrict(p.nsf[g].reshape(-1) * phi[g]) / safe[g] for g in range(G)]
        fis = sum(p.nsf[g].reshape(-1) * phi[g] for g in range(G))
        fisc = self.restrict(fis)
        chi = [np.where(fisc > 0.0, self.restrict(p.chi[g].reshape(-1) * fis)
                        / np.where(fisc > 0.0, fisc, 1.0), self.restrict(p.chi[g].reshape(-1)))
               for g in range(G)]
        scat = [[None if p.scatter[gf][gt] is None
                 else self.restrict(p.scatter[gf][gt].reshape(-1) * phi[gf]) / safe[gf]
                 for gt in range(G)] for gf in range(G)]
        c = self.cmfd
        c.nsf = [xp.asarray(x) for x in nsf]
        c.chi = [xp.asarray(x) for x in chi]
        c.scat = [[None if x is None else xp.asarray(x) for x in row] for row in scat]
        # axial: fine axial currents (nodal or FD) and their fluxes, averaged
        # over each coarse column
        if s.axial_nodal is not None and getattr(s, "_last_nodal", None) is not None:
            Jf, avg = (asnumpy(a) for a in s._last_nodal)      # device-resident nodal
        else:
            avg = np.stack([x[s._cols] for x in phi])
            Jf = s.axial.currents(avg)
        Jc, avgc = self.restrict_columns(Jf), self.restrict_columns(avg)
        Jfd = self.axial.currents(avgc)
        mats = []
        cond = self.axial.face_conductance if s.axial_drift_positive else None
        for g in range(G):
            drift = drift_bands(Jc[g], Jfd[g], avgc[g], self.axial.widths,
                                None if cond is None else cond[g])
            Jr = self.restrict_currents([xp.asarray(j) for j in cmfd_inputs[g][1]])
            mats.append(c.matrix(g, phic[g], Jr, axial=self.axial_matrix(g, drift).data,
                                 diag=rem[g]))
        before = c.iterations["shifted"]
        phic_new, k_new, ok, _ = c.eigensolve(mats, phic, k, tol, shift)
        if not ok:
            s.cmfd_retries += 1
            phic_new, k_new, ok, _ = c.eigensolve(mats, phic, k, tol, 10.0 * shift)
        s.cmfd_iterations += c.iterations["shifted"] - before
        if not ok:
            return phi_h, k, False
        out = [phi[g] * self.prolong(np.asarray(phic_new[g]) / safe[g]) for g in range(G)]
        return out, float(k_new), True

    def start(self):
        """No-drift coarse diffusion eigenpair (Marshak sides), prolonged flat."""
        c, G = self.cmfd, self.G
        ones = np.ones(self.Nc)
        mats = [c.matrix(g, ones, c.marshak_currents(g)) for g in range(G)]
        phi, k, ok, _ = c.eigensolve(mats, [ones] * G, 1.0, 1e-4, self.s.cmfd_shift)
        if not ok:
            phi, k, ok, _ = c.eigensolve(mats, [ones] * G, 1.0, 1e-4, 10 * self.s.cmfd_shift)
        if not ok:
            return [np.ones(self.s.planar.N) for _ in range(G)], 1.0
        return [np.array(self.prolong(np.asarray(x))) for x in phi], float(k)


def _tri_solver(coarse, disc):
    grid, mats, mm, active = _c5g7_rodded(nz=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TriSN2D1DSolver(grid, mats, mm, active=active, axial_bc="vacuum", n_polar=2,
                               n_azi=8, scheme="scb", axial_solver="diffusion",
                               axial_discretization=disc, cmfd_coarsening=coarse)


@pytest.mark.parametrize("disc", ["fd", "nodal"])
@pytest.mark.parametrize("b", [2, 3])
def test_triangular_coarse_cmfd_converges_to_the_fine_cmfd_fixed_point(b, disc):
    """Blocks of b x b rhombi on a 4 x 4 lattice with an inactive cell (b = 3
    leaves partial blocks): same k and flux as the fine-mesh CMFD.
    Negative controls (b = 2, FD; 2026-12-02): coarse vacuum-face currents
    dropped from the restriction -> no convergence in 60 outers, k off by
    0.13; prolongation by the coarse flux instead of the coarse/restricted
    ratio -> no convergence, k off by 6e-4. All four cases fail on each."""
    ref = _tri_solver(1, disc).solve(**TIGHT)
    s = _tri_solver(b, disc)
    assert s._coarse is not None and s._coarse.Nc < s.planar._act_flat.sum() / 3
    r = s.solve(**TIGHT)
    assert ref.converged and r.converged
    assert r.k_eff == pytest.approx(ref.k_eff, abs=1e-9)
    np.testing.assert_allclose(r.flux / r.flux.max(), ref.flux / ref.flux.max(), atol=1e-7)


def test_coarse_cmfd_under_relaxes_its_axial_drift_like_the_fine_path():
    """With a fixed axial_drift_relaxation w the coarse CMFD assembles, at
    every outer, prev + w (fit - prev) of its own coarse drift fits (the
    first outer: the fit), and keeps the fine fixed point.
    The relaxed drift must differ from the raw fit by far more than the
    tolerance, or the check would pass without relaxation.
    Negative control (2026-12-02): update() without the relaxation (the
    first version of garnet._coarse_cmfd) -> the assembled drift equals
    the raw fit, off from the relaxed value by ~1e-2 relative; fails."""
    import garnet.axial_nodal as an
    w = 0.5
    kw = dict(axial_drift_relaxation=w)
    grid, mats, mm, active = _c5g7_rodded(nz=4)

    def make(coarse):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return TriSN2D1DSolver(grid, mats, mm, active=active, axial_bc="vacuum",
                                   n_polar=2, n_azi=8, scheme="scb", axial_solver="sp3",
                                   axial_discretization="nodal", cmfd_coarsening=coarse, **kw)
    ref = make(1).solve(**TIGHT)
    s = make(2)
    c = s._coarse
    raw, used = [], []
    orig_bands, orig_axial = an.drift_bands, c.axial_matrix

    def bands(J, Jfd, phi, *a, **k):
        out = orig_bands(J, Jfd, phi, *a, **k)
        if np.shape(phi)[0] == c.ncol_c:                     # the coarse fits only
            raw.append(out)
        return out

    def axial_matrix(g, drift=None):
        if drift is not None:
            used.append(drift)
        return orig_axial(g, drift)
    an.drift_bands, c.axial_matrix = bands, axial_matrix
    try:
        r = s.solve(**TIGHT)
    finally:
        an.drift_bands = orig_bands
    G = s.G
    assert r.converged and ref.converged and len(used) == len(raw) >= 4 * G
    gap = 0.0
    for n in range(len(used)):
        expect = raw[n] if n < G else tuple(
            a + w * (b - a) for a, b in zip(used[n - G], raw[n]))
        scale = max(float(np.max(np.abs(x))) for x in raw[n])
        for x, y in zip(used[n], expect):
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-13 * scale)
        gap = max(gap, max(float(np.max(np.abs(x - y))) for x, y in zip(used[n], raw[n])) / scale)
    assert gap > 1e-4                                   # the relaxation is not a no-op
    assert r.k_eff == pytest.approx(ref.k_eff, abs=1e-9)


def _cart_solver(coarse, axial, disc, nx=6, ny=6, **kw):
    mats = cart_materials()
    mm = np.ones((nx, ny), int)
    mm[1:4, 1:4] = 0
    mm[4, 2] = 2
    nz, h = 3, 5.0
    mmap = np.repeat(mm[:, :, None], nz, axis=2)
    mmap[..., -1] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CartSN2D1DSolver(Grid((nx, ny, nz), (nx * h, ny * h, 15.0)), mats, mmap,
                                axial_bc="vacuum", n_polar=2, n_azi=8, device="cpu",
                                axial_solver=axial, axial_discretization=disc,
                                cmfd_coarsening=coarse, **kw)


@pytest.mark.parametrize("axial,disc", [("diffusion", "fd"), ("sp3", "nodal")])
@pytest.mark.parametrize("r", [2, 3])
def test_aggregated_cmfd_reproduces_the_block_cmfd_update_by_update(r, axial, disc):
    """On r x r Cartesian blocks the general aggregation is the block CMFD:
    the same start and, at every outer of a full solve, the same coarse
    eigenpair and prolonged flux for the same inputs.
    Negative controls (2026-12-02), each failing all four cases: currents
    averaged over the aggregate's total face area instead of per coarse face
    -> updates off by 5e-2 in k and 0.21 in flux (r = 2); one vacuum face per
    aggregate instead of one per side -> start k off by 2e-2.
    The drift relaxation is pinned to 1: _BlockCMFD has none, so the
    comparison must not depend on whether the auto switch fires; the
    relaxation has its own test
    (test_coarse_cmfd_under_relaxes_its_axial_drift_like_the_fine_path)."""
    s = _cart_solver(r, axial, disc, axial_drift_relaxation=1.0)
    ref = _BlockCMFD(s, r)
    st_new, st_ref = s._coarse.start(), ref.start()
    assert st_new[1] == pytest.approx(st_ref[1], abs=1e-13)
    for a, b in zip(st_new[0], st_ref[0]):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-14)
    new_update, diffs = s._coarse.update, []

    def both(phi_h, inputs, k, tol, shift):
        a = new_update(phi_h, inputs, k, tol, shift)
        b = ref.update(phi_h, inputs, k, tol, shift)
        diffs.append((abs(a[1] - b[1]), max(float(np.max(np.abs(x - y))) / float(np.max(np.abs(y)))
                                            for x, y in zip(a[0], b[0]))))
        return a
    s._coarse.update = both
    res = s.solve(**TIGHT)
    assert res.converged and len(diffs) > 3
    assert max(d[0] for d in diffs) < 1e-13
    assert max(d[1] for d in diffs) < 1e-11


@pytest.mark.parametrize("r", [2, 4])
def test_cartesian_coarse_cmfd_with_partial_blocks_converges_to_the_fine_fixed_point(r):
    """A 6 x 5 lattice: r = 2 and 4 leave partial blocks along y and x."""
    ref = _cart_solver(1, "sp3", "nodal", ny=5).solve(**TIGHT)
    r_ = _cart_solver(r, "sp3", "nodal", ny=5).solve(**TIGHT)
    assert ref.converged and r_.converged
    assert r_.k_eff == pytest.approx(ref.k_eff, abs=1e-9)


def test_coarse_cmfd_rejects_unsupported_settings():
    grid, mats, mm, active = _c5g7_rodded(nz=4)
    # coarsened, the coarse CMFD takes its own Wielandt solve whatever
    # cmfd_eigen says (a ValueError until 2026-12-27)
    s = TriSN2D1DSolver(grid, mats, mm, active=active, cmfd_coarsening=2, cmfd_eigen="power")
    assert s._coarse is not None
    with pytest.raises(ValueError):
        TriSN2D1DSolver(grid, mats, mm, active=active, cmfd_coarsening=0)


# ---- standalone S_N (TriSNTransportSolver): 2D triangles, 3D prisms ----------
# Negative controls (results/coarse-relax/negative_control_standalone.py,
# 2026-12-02): the coarse boundary (vacuum) currents zeroed in the restriction
# -> the 2D and 3D cases fail; the axial (cap) face currents zeroed -> the 3D
# cases fail; each by far more than the tolerances.


def _standalone(coarse=1, cz=1, nz=0, order=0):
    """C5G7 data (7 groups, upscatter): a 5 x 5 rhombus lattice (blocks of 2
    and 3 leave partial blocks), UO2/MOX/water with a rod, one inactive
    cell; ``nz`` > 0: prisms with a water top layer and the rod partly in."""
    from garnet import TriGrid
    from garnet.benchmarks.c5g7 import c5g7_materials
    from garnet.tri_sn import TriSNTransportSolver
    if order:
        from test_tri_sn_2d1d import p2_materials
        mats = p2_materials()
    else:
        t = c5g7_materials()
        mats = [t[n] for n in ("UO2", "MOX-8.7%", "Water", "Control Rod")]
    shape = (5, 5, 2) + ((nz,) if nz else ())
    grid = (TriGrid(shape, 1.26, height=2.0 * nz) if nz else TriGrid(shape, 1.26))
    mm = np.zeros(shape, int)
    if order:
        mm[3:, :] = 1
    else:
        mm[:2, :2] = 1
        mm[:, 4] = 2
        mm[2, 1] = 3
        if nz:
            mm[..., -1] = 2
            mm[2, 1, ..., : nz - 2] = 0                  # rod only in the upper layers
    active = np.ones(shape[:3], bool)
    active[4, 0] = False
    if nz:
        active = np.repeat(active[..., None], nz, axis=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TriSNTransportSolver(grid, mats, mm, active=active, n_polar=2, n_azi=8,
                                    scheme="scb", cmfd_eigen="wielandt",
                                    cmfd_coarsening=coarse, cmfd_coarsening_z=cz,
                                    scattering_order=order, quadrature_check="warn")


def _same_fixed_point(ref, s, r):
    assert ref.converged and r.converged
    c = s._coarse_cmfd()
    assert c.Nc < s._act_flat.sum() / 3                  # the CMFD really is coarse
    assert r.k_eff == pytest.approx(ref.k_eff, abs=1e-9)
    np.testing.assert_allclose(r.flux / r.flux.max(), ref.flux / ref.flux.max(), atol=1e-7)


@pytest.mark.parametrize("b", [2, 3])
def test_standalone_2d_coarse_cmfd_converges_to_the_fine_cmfd_fixed_point(b):
    ref = _standalone(1).solve(**TIGHT)
    s = _standalone(b)
    _same_fixed_point(ref, s, s.solve(**TIGHT))


@pytest.mark.parametrize("b,bz", [(2, 1), (2, 2), (1, 2), (3, 3)])
def test_standalone_prism_coarse_cmfd_converges_to_the_fine_cmfd_fixed_point(b, bz):
    """Radial blocks and/or several layers per coarse cell (4 layers: bz = 3
    leaves a partial layer block); the axial faces are ordinary face
    families of the coarse mesh."""
    ref = _standalone(1, nz=4).solve(**TIGHT)
    s = _standalone(b, bz, nz=4)
    _same_fixed_point(ref, s, s.solve(**TIGHT))


def test_standalone_coarse_cmfd_with_p2_scattering_converges_to_the_fine_fixed_point():
    """The higher moments follow the prolonged scalar flux."""
    ref = _standalone(1, order=2).solve(**TIGHT)
    s = _standalone(2, order=2)
    _same_fixed_point(ref, s, s.solve(**TIGHT))


def test_standalone_coarse_cmfd_rejects_unsupported_settings():
    from garnet import TriGrid
    from garnet.tri_sn import TriSNTransportSolver
    from garnet.benchmarks.c5g7 import c5g7_materials
    m = c5g7_materials()["UO2"]
    g2, g3 = TriGrid((4, 4, 2), 1.26), TriGrid((4, 4, 2, 2), 1.26, height=4.0)
    with pytest.raises(ValueError):                      # needs the CMFD outers
        TriSNTransportSolver(g2, m, cmfd_coarsening=2, outer_acceleration="power")
    TriSNTransportSolver(g2, m, cmfd_coarsening=2)       # cmfd_eigen "power": Wielandt
    with pytest.raises(ValueError):
        TriSNTransportSolver(g2, m, cmfd_eigen="wielandt", cmfd_coarsening=0)
    with pytest.raises(ValueError):                      # z blocks need prisms
        TriSNTransportSolver(g2, m, cmfd_eigen="wielandt", cmfd_coarsening_z=2)
    TriSNTransportSolver(g3, m, cmfd_eigen="wielandt", cmfd_coarsening=2, cmfd_coarsening_z=2)


# ---- cells taken out of the coarse operator (negative_flux="exclude") --------------
def _exclusion_solver(device="cpu", below=0.01, limit=1.0, disc="fd", **kw):
    """6 x 6 x 3 Cartesian lattice, 2 x 2 blocks (9 coarse columns, 27 coarse
    cells), FD diffusion axially, the coarse CMFD told to exclude cells."""
    mats = cart_materials()
    mm = np.ones((6, 6), int)
    mm[1:4, 1:4] = 0
    backend = {} if device == "cpu" else dict(cmfd_solver="mg", cmfd_coarse_backend="device")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CartSN2D1DSolver(Grid((6, 6, 3), (30.0, 30.0, 15.0)), mats,
                                np.repeat(mm[:, :, None], 3, axis=2), axial_bc="vacuum",
                                n_polar=2, n_azi=8, device=device, axial_solver="diffusion",
                                axial_discretization=disc, cmfd_coarsening=2,
                                cmfd_options=dict(negative_flux="exclude", exclude_below=below,
                                                  exclude_limit=limit),
                                **backend, **kw)


def _block(i, j, k):
    """Coarse cell of block (i, j) in plane k of the 3 x 3 block lattice."""
    return k * 9 + i * 3 + j


def _exclusion_state(G, seed=11):
    """Random fine fluxes (G arrays (nz, nx, ny)) and face currents (per group
    Jx (nz, nx+1, ny), Jy (nz, nx, ny+1), positive in +x, +y; mostly outwards,
    as out of a core in the corner at the origin). Group 0: the corner column
    of blocks (2, 2) negative in every plane. Group 1: block (0, 1) of the
    middle plane negative, block (2, 0) of the top plane positive at 1e-3 of
    the rest."""
    rng = np.random.default_rng(seed)
    phi = [rng.uniform(0.5, 2.0, (3, 6, 6)) for _ in range(G)]
    phi[0][:, 4:, 4:] *= -0.2
    phi[1][1, 0:2, 2:4] *= -0.5
    phi[1][2, 4:6, 0:2] *= 1e-3
    faces = [(rng.uniform(-0.1, 1.0, (3, 7, 6)), rng.uniform(-0.1, 1.0, (3, 6, 7)))
             for _ in range(G)]
    out = [np.zeros(27, bool) for _ in range(G)]
    out[0][[_block(2, 2, k) for k in range(3)]] = True
    out[1][[_block(0, 1, 1), _block(2, 0, 2)]] = True
    return phi, faces, out


def _cmfd_inputs(faces):
    return [(None, [Jx[:, 1:], -Jx[:, :-1], Jy[:, :, 1:], -Jy[:, :, :-1]], None)
            for Jx, Jy in faces]


def _assembled(s, phi, faces):
    """The coarse operators ``update`` assembles for the fine fluxes ``phi``
    and face currents ``faces``, without the eigensolve: (matrices, coarse
    fluxes, excluded cells per group)."""
    c, seen = s._coarse, {}

    def capture(mats, phi_, phic, safe, phi_h, k, tol, shift):
        seen.update(mats=mats, phic=phic)
        return phi_h, k, False
    c._solve_and_prolong = capture
    c.update([x.ravel() for x in phi], _cmfd_inputs(faces), 1.0, 1e-6, 0.03)
    dead = c._excluded
    if dead is None:
        dead = [np.zeros(c.Nc, bool) for _ in phi]
    return ([sp.csr_matrix(m.get() if hasattr(m, "get") else m) for m in seen["mats"]],
            seen["phic"], dead)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_excluded_cells_leave_the_rows_of_the_other_cells_in_balance(device):
    """negative_flux="exclude": the cells whose coarse flux is not positive
    or below exclude_below (here 0.01) of the group's largest are excluded,
    those and no others (set derived by hand, :func:`_exclusion_state`: one
    column in group 0; in group 1 a cell with excluded neighbours above and
    below and a positive cell under the level next to the top boundary).
    With the excluded cells at zero, every other row of the coarse operator,
    minus its in-scatter, equals the block average of removal + radial
    leakage + axial leakage - in-scatter of the fine state, computed here
    from the fine fluxes and face currents alone (no coarse faces, no
    drift). That is the property that keeps the transport fixed point: the
    transport solution still solves the CMFD it produces. The excluded rows
    hold a positive diagonal only, take no fission or scattering source, and
    no other row has an entry in their columns.

    Agreement 1e-15 of the largest term (CPU and ROCm). Broken on purpose
    (2026-12-12), largest miss of a row on the same scale: the face to an
    excluded cell left in its two-point form, 0.30; the axial one-sided
    current with the wrong sign, 0.13; the scattering out of an excluded
    group not moved to the receiving row, 0.045; the axial drift kept on the
    faces of excluded cells, 3.6e-3. Caught by the other assertions: no cell
    excluded in the matrix, or the columns of excluded cells kept (6 entries
    of other rows in those columns); the boundary face of an excluded cell
    kept (diagonal -2.8e28); its axial faces not treated (7 entries in 3
    excluded rows); its flux-weighted removal kept (negative diagonals); its
    fission, production or scattering source kept; exclude_below ignored
    (the cell under the level stays in).

    The scattering moved to the receiving row's own flux is exact at the
    fixed point but not a good model away from it when it carries most of
    that row's removal; see the note on exclude_below in StackedCMFD."""
    if device == "gpu":
        cp = pytest.importorskip("cupy")
        try:
            cp.cuda.runtime.getDeviceCount()
        except Exception:
            pytest.skip("no CUDA device")
    s = _exclusion_solver(device)
    p, c, G = s.planar, s._coarse, s.G
    phi, faces, out = _exclusion_state(G)
    mats, phic, dead = _assembled(s, phi, faces)
    assert [(pc <= 0.0).sum() for pc in phic] == [3, 1]
    for g in range(G):
        assert np.array_equal(dead[g], out[g]), (g, np.flatnonzero(dead[g]))
    assert (dead[0] & ~dead[1]).sum() == 3          # rows that take scattering from an excluded group
    x = [np.where(d, 0.0, pc) for d, pc in zip(dead, phic)]
    flat = [f.ravel() for f in phi]
    avg = np.stack([f[s._cols] for f in flat])                      # (G, ncol, nz)
    Jz = s.axial.currents(avg)
    miss = []
    for g in range(G):
        Jx, Jy = faces[g]
        radial = ((Jx[:, 1:] - Jx[:, :-1]) / p.hx + (Jy[:, :, 1:] - Jy[:, :, :-1]) / p.hy).ravel()
        axial = np.zeros(p.N)
        axial[s._cols] = np.diff(Jz[g], axis=-1) / s.axial.widths
        removal = np.asarray(asnumpy(p.st[g] - p.ss_self[g])).reshape(-1) * flat[g]
        fine = removal + radial + axial
        row = mats[g] @ x[g]
        for h in range(G):
            if h != g and p.scatter[h][g] is not None:
                fine = fine - np.asarray(asnumpy(p.scatter[h][g])).reshape(-1) * flat[h]
                row = row - np.asarray(asnumpy(c.cmfd.scat[h][g])) * x[h]
                assert not np.any(np.asarray(asnumpy(c.cmfd.scat[h][g]))[dead[g]])
        want = c.restrict(fine)
        live = ~dead[g]
        scale = float(np.abs(c.restrict(np.abs(removal) + np.abs(radial))).max())
        miss.append(float(np.abs(row - want)[live].max()) / scale)
        A = mats[g].toarray()
        assert np.count_nonzero(A[np.ix_(live, dead[g])]) == 0
        assert np.count_nonzero(A[np.ix_(dead[g], live)]) == 0
        assert np.all(np.diag(A)[dead[g]] > 0.0)
        assert np.count_nonzero(A[dead[g]]) == dead[g].sum()
        assert not np.any(np.asarray(asnumpy(c.cmfd.chi[g]))[dead[g]])
        assert not np.any(np.asarray(asnumpy(c.cmfd.nsf[g]))[dead[g]])
    assert max(miss) < 1e-12, miss


def test_a_nonpositive_cmfd_flux_is_not_prolonged():
    """negative_flux="exclude": a cell where the coarse eigensolve returns a
    flux that is not positive keeps its transport fluxes (prolongation factor
    1, as an excluded cell; the factor would turn the sign of every fine flux
    of the block) and is excluded for the rest of the solve; ``start`` ends
    that. Hand-made eigensolve: 1.1 x the coarse flux everywhere, -1.1 x in
    the centre block of the middle plane, group 1.
    Broken on purpose (2026-12-12): without the guard the fine fluxes of the
    block come back with the opposite sign (and those of the excluded cells
    scaled, if the factor 1 of excluded cells is dropped); with the cell not
    stored, or the stored cells not applied, the next operator has it."""
    s = _exclusion_solver()
    c, G = s._coarse, s.G
    phi, faces, out = _exclusion_state(G)
    cell = _block(1, 1, 1)

    def eigensolve(mats, phic, k, tol, shift):
        new = [1.1 * np.asarray(x, float) for x in phic]
        new[1][cell] *= -1.0
        return [c.cmfd.xp.asarray(x) for x in new], k, True, None
    c.cmfd.eigensolve = eigensolve
    new, _, ok = c.update([x.ravel() for x in phi], _cmfd_inputs(faces), 1.0, 1e-6, 0.03)
    assert ok
    fmap = c.fmap.reshape(-1)
    for g in range(G):
        kept = out[g].copy()
        if g == 1:
            kept[cell] = True
        want = np.where(kept[fmap], 1.0, 1.1) * phi[g].ravel()
        assert np.allclose(np.asarray(new[g]).ravel(), want, rtol=1e-13, atol=0.0)
    # the next operator leaves the cell out, although its coarse flux is as before
    _, _, dead = _assembled(s, phi, faces)
    assert dead[1][cell] and dead[1].sum() == out[1].sum() + 1
    assert np.array_equal(dead[0], out[0])
    c._kept_out = None                      # what start() does for a new solve
    _, _, dead = _assembled(s, phi, faces)
    assert np.array_equal(dead[1], out[1])


def _corner_solver(n=24, fuel=12, h=4.0, **options):
    """A fuel block in the reflective corner of a thick reflector with vacuum
    beyond: diamond differencing leaves negative fluxes towards the vacuum
    corner, and the coarse flux of the outermost columns is not positive.
    ``options``: cmfd_options."""
    mm = np.ones((n, n), int)
    mm[:fuel, :fuel] = 0
    kw = dict(cmfd_options=options) if options else {}
    R, V = "reflective", "vacuum"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CartSN2D1DSolver(Grid((n, n, 4), (n * h, n * h, 20.0)), cart_materials(),
                                np.repeat(mm[:, :, None], 4, axis=2), axial_bc="vacuum",
                                radial_bc=((R, V), (R, V)), n_polar=2, n_azi=8,
                                cmfd_coarsening=2, **kw)


def _corner_core(**options):
    s = _corner_solver(**options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return s, s.solve(tol_k=1e-9, tol_source=1e-7, max_outer=400)


def test_excluding_cells_keeps_the_acceleration_and_the_fixed_point():
    """A core whose reflector ends in a vacuum corner: with the default every
    CMFD step is rejected for the few coarse cells without a positive flux
    (81 outers); with negative_flux="exclude" no step is rejected and the
    solve takes 17 outers to the same eigenvalue (4e-9) and flux (1e-7 of
    the peak, the tolerance of the solves), with 516 of the 1152 (cell,
    group) pairs excluded, which hold 0.05 % of a group's flux. With
    exclude_below = 0 (72 pairs) it does the same. An exclude_limit below
    the excluded share rejects every step again.
    Broken on purpose (2026-12-12), each with exclusion on: the prolongation
    scaling the excluded cells too -> no convergence in 400 outers; cells
    free to return to the operator in a later outer -> none with
    exclude_below = 0 (k 2e-7 off after 400); exclude_below ignored -> excluded
    share 2.4e-7; the limit ignored -> no step rejected."""
    s0, ref = _corner_core()
    assert ref.converged and s0.cmfd_undefined_drift == ref.outer_iterations
    coarse = np.asarray(ref.flux).reshape(2, 12, 2, 12, 2, 4).mean(axis=(2, 4))
    assert 0 < (coarse <= 0.0).sum() < 0.05 * coarse.size
    s, r = _corner_core(negative_flux="exclude")
    assert r.converged and s.cmfd_undefined_drift == 0
    assert s.cmfd_excluded_cells > (coarse <= 0.0).sum()
    assert 1e-4 < s.cmfd_excluded_share < 1e-3
    assert r.outer_iterations < 0.4 * ref.outer_iterations
    assert r.k_eff == pytest.approx(ref.k_eff, abs=2e-8)
    a, b = np.asarray(r.flux), np.asarray(ref.flux)
    assert np.abs(a / a.sum() - b / b.sum()).max() < 2e-6 * (b / b.sum()).max()
    s2, r2 = _corner_core(negative_flux="exclude", exclude_below=0.0)
    assert r2.converged and r2.outer_iterations < 0.4 * ref.outer_iterations
    assert 0 < s2.cmfd_excluded_cells < 0.5 * s.cmfd_excluded_cells
    assert r2.k_eff == pytest.approx(ref.k_eff, abs=2e-8)
    s1, r1 = _corner_core(negative_flux="exclude", exclude_limit=1e-4)
    assert s1.cmfd_undefined_drift == r1.outer_iterations > 0.9 * ref.outer_iterations
    assert r1.k_eff == pytest.approx(ref.k_eff, abs=2e-8)


def test_excluding_cells_tightens_the_within_group_solves(capsys):
    """negative_flux="exclude" keeps the cells down to exclude_below of a
    group's largest flux in the CMFD, so the within-group solves, which stop
    on a residual relative to the whole group, are held to exclude_below x
    the outer residual instead of 0.05 x (floor 1e-10, cap 1e-3 as before).
    The tolerance handed to each outer's solves is compared with the rule
    applied to the residuals the solver prints (max(rel, dk) of the outer
    before); without the option the tolerances are the former ones.
    With the former tolerance the outer iteration of a large multigroup core
    can stop converging and then grow. No small case reproduces that, so this
    checks the rule.
    Broken on purpose (2026-12-12): without the rule 7 of the 8 tolerances
    are 14 to 25 times the expected ones; with 0.01 for exclude_below, 5
    times."""
    import re
    level = 2e-3
    for options in ({}, dict(negative_flux="exclude", exclude_below=level)):
        s = _corner_solver(**options)
        inner, tols = s._solve_group_krylov, []

        def recorded(g, q, S, phi0, mom0, tol):
            if g == 0:
                tols.append(tol)
            return inner(g, q, S, phi0, mom0, tol)
        s._solve_group_krylov = recorded
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s.solve(tol_k=1e-9, tol_source=1e-7, max_outer=8, verbose=True)
        seen = [max(float(m[1]), float(m[2])) for m in re.finditer(
            r"outer +\d+ +k = \S+ +dk = (\S+) +rel = (\S+)", capsys.readouterr().out)]
        assert len(tols) == len(seen) == 8
        former = [min(1e-3, max(0.05 * x, 1e-10)) for x in [1.0] + seen[:-1]]
        want = former if not options else [
            min(a, max(level * x, 1e-10)) for a, x in zip(former, [1.0] + seen[:-1])]
        assert tols == pytest.approx(want, rel=0.01)
        if options:
            assert max(t / a for t, a in zip(tols[2:], former[2:])) < 0.1


def test_nodal_drift_leaves_out_the_cells_without_a_usable_flux():
    """Nodal axial solve with the coarse CMFD told to exclude cells, for
    transport fluxes with a column that is negative in every group and plane
    and a column at 1e-4 of the rest: the nodal averages of those columns
    are not positive, or below the exclusion level of their group.

    The drift bands applied to the nodal averages give the divergence of the
    nodal-minus-two-point currents of the faces between usable cells only.
    The (current, flux) pairs kept for the coarse CMFD are the nodal ones in
    the columns without such cells; in the others the transport flux and the
    currents the planes' axial operator gives it (two-point, plus the drift
    on the faces that have one). The cells stay out when their flux comes
    back (second call, all fluxes of order one), until a new solve.

    Broken on purpose (2026-12-12; tolerance 1e-12, the correct code closes
    to 1e-16): the code before the guard (every face fitted) -> the balance
    is off by 9e+291, a current over a flux floored at 1e-300 (in a large
    core this made the within-group operators singular at the second
    outer); the level left at zero in _nodal_drifts -> the balance off by
    1.3e-3; the drift fitted on the faces left out -> off by 1.3e-3; the
    nodal pairs kept in the columns with cells left out -> kept fluxes off
    by 2.0; the kept currents without the drift part -> their divergence
    off by 2e-6; cells coming back when their flux does -> the balance off
    by 3e-2 at the second call; no reset at the start of a solve -> the
    first nodal solve of solve() starts with the cells of the last call
    left out."""
    from garnet.axial_nodal import drift_faces
    below = 0.01
    s = _exclusion_solver(disc="nodal", below=below)
    G = s.G
    rng = np.random.default_rng(4)
    phi = [rng.uniform(0.5, 2.0, (3, 6, 6)) for _ in range(G)]
    back = [x.copy() for x in phi]
    for g in range(G):
        phi[g][:, 5, 5] *= -0.3
        phi[g][:, 0, 5] *= 1e-4
    faces = [(rng.uniform(-0.01, 0.01, (3, 7, 6)), rng.uniform(-0.01, 0.01, (3, 6, 7)))
             for _ in range(G)]
    w = s.axial.widths

    def fit(fluxes):
        """Drift bands, kept currents and fluxes, nodal currents and averages,
        transport fluxes by column."""
        drift = s._nodal_drifts([x.ravel() for x in fluxes],
                                [c[1] for c in _cmfd_inputs(faces)], 1.0)
        return (drift,) + tuple(s._last_nodal) + (
            np.asarray(s.axial_nodal.last_currents), np.array(s.axial_nodal.average),
            np.stack([x.ravel()[s._cols] for x in fluxes]))

    def applied(bands, flux):
        d, lo, up = bands
        out = d * flux
        out[:, 1:] += lo * flux[:, :-1]
        out[:, :-1] += up * flux[:, 1:]
        return out

    def check(g, out, drift, kept_J, kept_flux, nodal_J, nodal_flux, transport):
        live = drift_faces(nodal_flux[g], out=out)
        mixed = ~live.all(axis=1)
        dJ = np.where(live, nodal_J[g] - s.axial.currents(nodal_flux)[g], 0.0)
        np.testing.assert_allclose(applied(drift[g], nodal_flux[g]),
                                   (dJ[:, 1:] - dJ[:, :-1]) / w, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(kept_flux[g][~mixed], nodal_flux[g][~mixed])
        np.testing.assert_array_equal(kept_J[g][~mixed], nodal_J[g][~mixed])
        np.testing.assert_array_equal(kept_flux[g][mixed], transport[g][mixed])
        added = (kept_J[g] - s.axial.currents(transport)[g])[mixed]
        assert np.abs(added[~live[mixed]]).max() == 0.0     # two-point on the faces left out
        np.testing.assert_allclose((added[:, 1:] - added[:, :-1]) / w,
                                   applied(drift[g], transport[g])[mixed], rtol=0, atol=1e-12)
        return live, mixed, added

    first = fit(phi)
    out, with_drift = [], 0.0
    for g in range(G):
        avg = first[4][g]
        low = below * avg.max()
        out.append(avg <= low)
        assert (avg <= 0.0).sum() >= 2 and ((avg > 0.0) & (avg <= low)).sum() >= 2
        live, mixed, added = check(g, out[g], *first)
        assert (~live).sum() >= 6 and live.sum() >= 30 and 2 <= mixed.sum() < 36
        nodal_minus = first[3][g] - s.axial.currents(first[4])[g]
        assert np.abs(nodal_minus[~live]).max() > 1e-4          # there was a drift to drop
        assert np.abs((first[4][g] - first[5][g])[mixed]).max() > 1e-2
        with_drift = max(with_drift, float(np.abs(added).max()))
    assert with_drift > 1e-6          # a column with cells left out and a face with a drift
    second = fit(back)
    returned = 0
    for g in range(G):
        avg = second[4][g]
        returned += int((avg[out[g]] > below * avg.max()).sum())
        check(g, out[g], *second)
    assert returned >= 3                                # cells whose flux came back

    seen, plain = [], s._nodal_drifts

    def recorded(*a, **k):
        seen.append([None if m is None else m.copy() for m in s._nodal_out])
        return plain(*a, **k)
    s._nodal_drifts = recorded
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s.solve(max_outer=2)
    assert len(seen) >= 2 and all(m is None for m in seen[0])
    assert all(m is not None for m in seen[1])


def test_negative_flux_option_is_validated():
    with pytest.raises(ValueError, match="negative_flux"):
        _cart_solver(2, "diffusion", "fd", cmfd_options=dict(negative_flux="clip"))
    with pytest.raises(ValueError, match="exclude_below"):
        _cart_solver(2, "diffusion", "fd", cmfd_options=dict(exclude_below=1.0))
    with pytest.raises(ValueError, match="cmfd_coarsening"):
        _cart_solver(1, "diffusion", "fd", cmfd_options=dict(negative_flux="exclude"))
    assert _cart_solver(2, "diffusion", "fd")._coarse.cmfd.negative_flux == "reject"
