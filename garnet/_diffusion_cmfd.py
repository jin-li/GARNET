"""Coarse-mesh CMFD for the fine-mesh Cartesian diffusion eigen solver.

The fine-mesh diffusion solve (:class:`garnet.solver.DiffusionEigenSolver`)
is itself a finite-difference diffusion problem; a coarse-mesh CMFD on top of
it is the classic two-level (nonlinear, D-hat) acceleration: after each outer
group sweep (or Wielandt-shifted solve) the fine face currents are those of
the fine stencil itself,

    J = w h (phi_i - phi_{i+1})         (interior face, w = harm(D) / h^2),
    J = r h phi_i                        (boundary face, r the Robin term),

and :class:`garnet._coarse_cmfd.CoarseMeshCMFD` restricts them, with the
flux-weighted cross sections, to blocks of ``bx x by x bz`` cells, solves the
drift-corrected coarse eigenproblem (Wielandt-shifted) and prolongs by the
flux ratio. Same fixed point as the fine solve: at convergence the coarse
correction is 1.

Cartesian grids only (not cylindrical), no ADF, forward problems.
"""

from __future__ import annotations

import types

import numpy as np

from .backend import asnumpy
from .stencil import face_alpha, normalize_bc, robin_face_term, _face_valid


class DiffusionCoarseCMFD:
    """Coarse CMFD of ``solver`` on blocks ``blocks`` = (bx, by, bz) cells.
    ``shift``: relative Wielandt shift of the coarse eigensolve (k_s = k (1 +
    shift)); ``backend``: "auto", "host" or "device"; ``options``: StackedCMFD
    options (``precond`` "lu"/"amg" ... see :class:`StackedCMFD`)."""

    def __init__(self, solver, blocks, shift=0.03, backend="auto", precond="auto",
                 options=None):
        from ._coarse_cmfd import CoarseMeshCMFD
        s = solver
        grid = s.grid
        if getattr(grid, "cylindrical_metrics", lambda: None)() is not None:
            raise ValueError("diffusion coarse CMFD: Cartesian grids only")
        if getattr(s, "adf", None) is not None:
            raise ValueError("diffusion coarse CMFD: no ADF")
        if not hasattr(s, "_bc"):
            raise ValueError("diffusion coarse CMFD needs a DiffusionEigenSolver")
        self.s, self.xp, self.G = s, s.xp, s.n_groups
        shape = tuple(grid.shape)
        N = int(np.prod(shape))
        self.shape, self.N = shape, N
        bx, by, bz = (int(b) for b in blocks)
        if min(bx, by, bz) < 1:
            raise ValueError("blocks must be >= 1")
        act = (np.ones(shape, bool) if s.active is None
               else np.asarray(asnumpy(s.active), bool).reshape(shape))
        self.act = act
        # ---- fine cell data on the host (the coarse restriction is a host
        #      sparse product), as the 2D/1D solvers' planar shim --------------
        G = self.G
        f = s.fields

        def host(a):
            return np.asarray(asnumpy(a), float).reshape(-1)
        st = np.stack([host(f.sigma_t[g]) for g in range(G)])
        rem = np.stack([host(f.removal[g]) for g in range(G)])
        scatter = [[None if (gf == gt or s.sigma_s[gf][gt] is None)
                    else host(s.sigma_s[gf][gt]) * np.ones(N) for gt in range(G)]
                   for gf in range(G)]
        self.p = types.SimpleNamespace(
            xp=s.xp, G=G, N=N, st=st, ss_self=st - rem,
            nsf=np.stack([host(s.nu_sigma_f[g]) * np.ones(N) for g in range(G)]),
            chi=np.stack([host(s.chi[g]) * np.ones(N) for g in range(G)]),
            scatter=scatter)
        # ---- face families: +x, -x, +y, -y, +z, -z (C order cell index) -------
        idx = np.arange(N).reshape(shape)
        spacing = tuple(float(h) for h in grid.spacing)
        fams, self._fam_axis = [], []
        for axis in range(3):
            for sign in (+1, -1):
                nbr = np.roll(idx, -sign, axis=axis)
                inside = np.ones(shape, bool)
                sl = [slice(None)] * 3
                sl[axis] = -1 if sign > 0 else 0
                inside[tuple(sl)] = False
                nbr_act = inside & act & act.reshape(-1)[nbr]
                fams.append((idx, act, np.where(inside, nbr, idx), nbr_act,
                             1.0 / spacing[axis], None, 1.0, 0.5 * spacing[axis]))
                self._fam_axis.append((axis, sign))
        self.families = fams
        # ---- boundary Robin coefficients per family (per unit volume), the
        #      same terms GroupOperator folds into its diagonal ------------------
        bc = normalize_bc(s._bc)
        mask_alpha = face_alpha(_face_valid(s.mask_bc))
        self._bcoef = []                     # per group: list of 6 (shape) arrays
        for g in range(G):
            D = np.asarray(asnumpy(f.diffusion[g]), float).reshape(shape)
            coefs = []
            for (axis, sign), fam in zip(self._fam_axis, fams):
                h = spacing[axis]
                c = np.zeros(shape)
                # outer box face of this orientation
                alpha = face_alpha(bc[axis][1 if sign > 0 else 0])
                sl = [slice(None)] * 3
                sl[axis] = -1 if sign > 0 else 0
                sl = tuple(sl)
                if alpha != 0.0:
                    c[sl] += np.asarray(robin_face_term(np, D[sl], h, alpha))
                # faces toward an excised cell
                if s.active is not None and mask_alpha != 0.0:
                    nbr_act_flat = act.reshape(-1)[fam[2].reshape(-1)].reshape(shape)
                    inside = np.ones(shape, bool)
                    inside[sl] = False
                    excised = inside & ~nbr_act_flat
                    c += np.where(excised, np.asarray(robin_face_term(np, D, h, mask_alpha)),
                                  0.0)
                coefs.append(np.where(act, c, 0.0) * h)          # J = coef * phi
            self._bcoef.append([s.xp.asarray(c) for c in coefs])
        self._w = [(op.wx, op.wy, op.wz) for op in s.ops]
        self.spacing = spacing
        # ---- coarse mesh: blocks of bx x by x bz cells ---------------------------
        I, J, K = np.indices(shape)
        nby, nbz = -(-shape[1] // by), -(-shape[2] // bz)
        coarse = ((I // bx) * nby + J // by) * nbz + K // bz
        fmap = np.where(act, coarse, -1).ravel()
        self.cmfd_precond = ("amg" if _has_pyamg() else "lu") if precond == "auto" else precond
        self.cmfd_options = dict(options or {})
        self.cmfd_shift = float(shift)
        self.cmfd_retries = 0
        self.cmfd_iterations = 0
        self.c = CoarseMeshCMFD(self, self.p, fmap, fams, backend=backend)

    def currents(self, g, phi):
        """Fine net face currents (per unit area, outward from the source
        cell) of the group-g flux ``phi`` (grid shape), one array per family."""
        xp = self.xp
        phi = xp.asarray(phi).reshape(self.shape)
        out = []
        for f, (axis, sign) in enumerate(self._fam_axis):
            h = self.spacing[axis]
            w = self._w[g][axis]                         # couples i and i+1 along axis
            J = self._bcoef[g][f] * phi
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            if sign > 0:                                 # face i+1/2 seen from i
                J[lo] = J[lo] + w * h * (phi[lo] - phi[hi])
            else:                                        # face i-1/2 seen from i
                J[hi] = J[hi] + w * h * (phi[hi] - phi[lo])
            out.append(J)
        return out

    def update(self, phis, k, tol):
        """One coarse CMFD eigensolve from the fine fluxes ``phis`` (G arrays
        of grid shape): (fine fluxes (grid shape, host), k, ok)."""
        cur = [self.currents(g, phis[g]) for g in range(self.G)]
        flat = [self.xp.asarray(p).reshape(-1) for p in phis]
        phi_c, k_c, ok = self.c.update(flat, cur, k, tol, self.cmfd_shift)
        return [self.xp.asarray(x).reshape(self.shape) for x in phi_c], k_c, ok


def _has_pyamg():
    try:
        import pyamg  # noqa: F401
        return True
    except ImportError:
        return False
