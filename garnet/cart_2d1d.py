"""2D/1D transport on Cartesian (x, y) planes.

:class:`CartSN2D1DSolver` is :class:`garnet.sn_2d1d.TriSN2D1DSolver` on a
Cartesian grid: the same outer iteration (implicit axial coupling in each
group's Krylov solve with a 3D-diffusion DSA preconditioner, Wielandt 3D CMFD,
FD or nodal axial solvers with every closure), with the planes swept by the
diamond-difference S_N of :mod:`garnet.sn` instead of the triangular one.

Rectangular geometries -- LWR pin lattices, the Takeda benchmarks -- are
represented exactly on a Cartesian mesh, where the triangular mesh needs
area-blended cells along every x interface and zigzag outer faces (first-order
convergence of region fluxes on Takeda). The planes are independent in 2D/1D,
so :class:`CartesianPlanes` batches them: every anti-diagonal of the wavefront
is one array update over (4 quadrants) x (M/4 directions) x (all planes) x
(diagonal cells), NumPy or CuPy.

Layout: cell (i, j, k) of the (nx, ny, nz) grid is flat index
k nx ny + i ny + j (plane-major, no separator cells). Radial boundaries are
vacuum; scattering isotropic (P0); the axial coupling implicit.
"""

from __future__ import annotations

import types

import numpy as np
import scipy.sparse as sp

from .backend import asnumpy, get_backend, is_rocm
from .grid import Grid
from .sn import _QUADS, diffusion_matrix, quadrature_2d
from .sn_2d1d import TriSN2D1DSolver
from .solver import Fields
from .stencil import harmonic_mean
from .tri_sn import TriSNTransportSolver


_CART_KERNEL = r"""
extern "C" __global__ void cart_sweep(
    const double* __restrict__ q, const double* __restrict__ st,
    const double* __restrict__ ab, const double* __restrict__ wq,
    const int* __restrict__ fwd, const int nx, const int ny,
    double* phi, double* Jx, double* Jy, const int currents)
{
    /* block = (direction m, plane k); diamond difference, vacuum sides */
    extern __shared__ double edge[];
    double* xe = edge;            /* x-edge flux entering row j (swept coords) */
    double* ye = edge + ny;       /* y-edge flux entering column i */
    const int m = blockIdx.x, k = blockIdx.y;
    for (int t = threadIdx.x; t < nx + ny; t += blockDim.x) edge[t] = 0.0;
    __syncthreads();
    const double a = ab[2 * m], b = ab[2 * m + 1];
    const double w = wq[3 * m], wmu = wq[3 * m + 1], weta = wq[3 * m + 2];
    const int fx = fwd[2 * m], fy = fwd[2 * m + 1];
    const long plane = (long)k * nx * ny;
    for (int d = 0; d < nx + ny - 1; ++d) {
        const int imin = d - ny + 1 > 0 ? d - ny + 1 : 0;
        const int imax = d < nx - 1 ? d : nx - 1;
        for (int i = imin + threadIdx.x; i <= imax; i += blockDim.x) {
            const int j = d - i;
            const int I = fx ? i : nx - 1 - i;
            const int J = fy ? j : ny - 1 - j;
            const long c = plane + (long)I * ny + J;
            const double xin = xe[j], yin = ye[i];
            const double psi = (q[c] + a * xin + b * yin) / (st[c] + a + b);
            const double xo = 2.0 * psi - xin, yo = 2.0 * psi - yin;
            xe[j] = xo;
            ye[i] = yo;
            atomicAdd(&phi[c], w * psi);
            if (currents) {
                const int fi = fx ? I + 1 : I, fj = fy ? J + 1 : J;
                atomicAdd(&Jx[((long)k * (nx + 1) + fi) * ny + J], wmu * xo);
                atomicAdd(&Jy[((long)k * nx + I) * (ny + 1) + fj], weta * yo);
            }
        }
        __syncthreads();
    }
}
"""

# The same sweep without atomic adds: a block is (quadrant, plane) and advances
# the M/4 directions of its quadrant together, so a cell is read once and
# written once per block, into the block's own partial array (the caller sums
# the four). Edge fluxes sit in global scratch, [row or column][direction].
_CART_KERNEL_QUAD = r"""
extern "C" __global__ void cart_sweep_quad(
    const double* __restrict__ q, const double* __restrict__ st,
    const double* __restrict__ ab, const double* __restrict__ wq,
    const int* __restrict__ fwd, const int* __restrict__ qdir, const int mq,
    const int nx, const int ny, const int nz, double* __restrict__ edge,
    double* __restrict__ phi, double* __restrict__ Jx, double* __restrict__ Jy,
    const int currents)
{
    /* block = (quadrant, plane); diamond difference, vacuum sides */
    const int quad = blockIdx.x, k = blockIdx.y;
    const int* dirs = qdir + quad * mq;
    double* xe = edge + ((long)k * 4 + quad) * mq * (nx + ny);   /* [j * mq + l] */
    double* ye = xe + (long)ny * mq;                             /* [i * mq + l] */
    for (int t = threadIdx.x; t < mq * (nx + ny); t += blockDim.x) xe[t] = 0.0;
    __syncthreads();
    const int fx = fwd[2 * dirs[0]], fy = fwd[2 * dirs[0] + 1];
    const long plane = (long)k * nx * ny;
    double* pq = phi + (long)quad * nx * ny * nz;
    double* jxq = Jx + (long)quad * nz * (nx + 1) * ny;
    double* jyq = Jy + (long)quad * nz * nx * (ny + 1);
    for (int d = 0; d < nx + ny - 1; ++d) {
        const int imin = d - ny + 1 > 0 ? d - ny + 1 : 0;
        const int imax = d < nx - 1 ? d : nx - 1;
        for (int i = imin + threadIdx.x; i <= imax; i += blockDim.x) {
            const int j = d - i;
            const int I = fx ? i : nx - 1 - i;
            const int J = fy ? j : ny - 1 - j;
            const long c = plane + (long)I * ny + J;
            const double qc = q[c], sc = st[c];
            double* xr = xe + (long)j * mq;
            double* yr = ye + (long)i * mq;
            double s = 0.0, sx = 0.0, sy = 0.0;
            for (int l = 0; l < mq; ++l) {
                const int m = dirs[l];
                const double a = ab[2 * m], b = ab[2 * m + 1];
                const double xin = xr[l], yin = yr[l];
                const double psi = (qc + a * xin + b * yin) / (sc + a + b);
                const double xo = 2.0 * psi - xin, yo = 2.0 * psi - yin;
                xr[l] = xo;
                yr[l] = yo;
                s += wq[3 * m] * psi;
                sx += wq[3 * m + 1] * xo;
                sy += wq[3 * m + 2] * yo;
            }
            pq[c] = s;
            if (currents) {
                /* each face is the outflow face of one cell of the quadrant;
                   its inflow boundary faces are never written and stay zero */
                const int fi = fx ? I + 1 : I, fj = fy ? J + 1 : J;
                jxq[((long)k * (nx + 1) + fi) * ny + J] = sx;
                jyq[((long)k * nx + I) * (ny + 1) + fj] = sy;
            }
        }
        __syncthreads();
    }
}
"""


def cartesian_families(nx, ny, nz, hx, hy):
    """StackedCMFD radial face families (+x, -x, +y, -y; outward current per
    cell) of an (nx, ny) lattice of nz planes, flat index k nx ny + i ny + j."""
    idx = np.arange(nx * ny * nz).reshape(nz, nx, ny)
    ii = np.broadcast_to(np.arange(nx)[None, :, None], idx.shape)
    jj = np.broadcast_to(np.arange(ny)[None, None, :], idx.shape)
    out = []
    for axis, step, h in ((1, 1, hx), (1, -1, hx), (2, 1, hy), (2, -1, hy)):
        n_axis = nx if axis == 1 else ny
        pos = ii if axis == 1 else jj
        nbr_act = (pos + step >= 0) & (pos + step < n_axis)
        nbr = np.roll(idx, -step, axis=axis)
        out.append((idx, np.ones(idx.shape, bool), nbr, nbr_act, 1.0 / h,
                    (lambda Ds, Dn, h=h: harmonic_mean(Ds, Dn) / h), h, 0.5 * h))
    return out


class CartesianPlanes:
    """The planar transport solver of :class:`CartSN2D1DSolver`: nz
    independent (nx, ny) planes, isotropic sources, vacuum sides, diamond
    differencing, swept together. Exposes the interface the 2D/1D solver uses
    of a planar solver (sweeps, current sweeps as CMFD face families, the
    planar DSA operator, diffusion and CMFD solver factories, cross-section
    fields on the flat layout)."""

    engine = "levels"           # device-resident sweeps (NumPy or CuPy)
    _aniso = False

    def __init__(self, shape, hx, hy, st, ss_self, nsf, chi, scatter, *, n_polar=3,
                 n_azi=12, device="cpu", acceleration="dsa", max_inner=800,
                 cmfd_solver="lu", dsa_rtol=1e-4, dsa_maxiter=100, fused=None,
                 fused_blocks=None):
        nx, ny, nz = shape
        self.nx, self.ny, self.nz = nx, ny, nz
        self.hx, self.hy = float(hx), float(hy)
        self.N = nx * ny * nz
        self.xp = xp = get_backend(device)
        self.G = st.shape[0]
        self.st, self.ss_self, self.nsf, self.chi = st, ss_self, nsf, chi   # (G, nz, nx, ny)
        self.scatter = scatter
        self._act_flat = np.ones(self.N, bool)
        self.acceleration, self.max_inner = acceleration, int(max_inner)
        self.cmfd_solver = cmfd_solver
        self.dsa_rtol, self.dsa_maxiter = dsa_rtol, dsa_maxiter
        self.mu, self.eta, self.w = quadrature_2d(n_polar, n_azi)
        self.M = self.mu.size
        if self.M % 4:
            raise ValueError("the quadrature needs M/4 directions per quadrant")
        fx, fy = self.mu > 0.0, self.eta > 0.0
        self._qsel = [np.where((fx == a) & (fy == b))[0] for a, b in _QUADS]
        if any(s.size != self.M // 4 for s in self._qsel):
            raise ValueError("the quadrature is not quadrant-symmetric")

        def per_quad(v):
            return xp.asarray(np.stack([v[s] for s in self._qsel])[:, :, None, None])
        self._aq = per_quad(2.0 * np.abs(self.mu) / self.hx)    # (4, Mq, 1, 1)
        self._bq = per_quad(2.0 * np.abs(self.eta) / self.hy)
        self._wq = per_quad(self.w)
        self._wmuq = per_quad(self.w * self.mu)
        self._wetaq = per_quad(self.w * self.eta)
        # wavefront tables, as garnet.sn (swept coordinates march +x, +y)
        self._diags = []
        for d in range(nx + ny - 1):
            isw = np.arange(max(0, d - ny + 1), min(d, nx - 1) + 1)
            jsw = d - isw
            fph = np.stack([(isw if a else nx - 1 - isw) * ny + (jsw if b else ny - 1 - jsw)
                            for a, b in _QUADS])
            self._diags.append((xp.asarray(isw), xp.asarray(jsw), xp.asarray(isw * ny + jsw),
                                xp.asarray(fph)))
        self._st_dev = [xp.asarray(st[g].reshape(nz, nx * ny)) for g in range(self.G)]
        self._sweep_count = 0
        # fused sweep (default on the GPU): one kernel per sweep, walking the
        # anti-diagonals with a barrier between them; the vectorized wavefront
        # stays the CPU path. Two kernels (fused_blocks): "direction", a block
        # per (direction, plane) with atomic adds into the flux, the default on
        # CUDA; "quadrant", a block per (quadrant, plane) without atomic adds,
        # the default on ROCm, where the atomic adds of doubles (compare-and-
        # swap loops in HIP) stalled an AMD device into a driver reset whenever
        # the kernel started on an idle GPU (Radeon 8060S, ROCm 7.2, 2026-12).
        self.fused = (xp is not np) if fused is None else bool(fused)
        if self.fused and xp is np:
            raise ValueError("the fused Cartesian sweep needs CuPy (device='gpu')")
        if fused_blocks not in (None, "direction", "quadrant"):
            raise ValueError(f"fused_blocks must be 'direction' or 'quadrant', not {fused_blocks!r}")
        self.fused_blocks = None
        if self.fused:
            self.fused_blocks = fused_blocks or ("quadrant" if is_rocm(xp) else "direction")
        if self.fused_blocks == "quadrant":
            self._kernel = xp.RawModule(code=_CART_KERNEL_QUAD).get_function("cart_sweep_quad")
            self._k_qdir = xp.asarray(np.stack(self._qsel).astype(np.int32).ravel())
            self._k_edge = xp.zeros(4 * nz * (self.M // 4) * (nx + ny))
            self._k_phi4 = xp.zeros((4, self.N))
            self._k_J4 = None               # current partials, on the first current sweep
            self._k_none = xp.zeros(1)
        elif self.fused:
            self._kernel = xp.RawModule(code=_CART_KERNEL).get_function("cart_sweep")
        if self.fused:
            self._k_ab = xp.asarray(np.stack([2.0 * np.abs(self.mu) / self.hx,
                                              2.0 * np.abs(self.eta) / self.hy], 1).ravel())
            self._k_wq = xp.asarray(np.stack([self.w, self.w * self.mu,
                                              self.w * self.eta], 1).ravel())
            self._k_fwd = xp.asarray(np.stack([fx, fy], 1).astype(np.int32).ravel())
            self._k_threads = int(min(256, max(32, 32 * -(-min(nx, ny) // 32))))
        self.families = cartesian_families(nx, ny, nz, self.hx, self.hy)
        self._host_cmfd = None

    # ---- sweeps ------------------------------------------------------------------
    def _sweep_planes(self, g, q, currents=False):
        """Diamond-difference sweep of the isotropic source ``q`` (N,) in all
        planes, vacuum sides. Returns phi (N,) and, with ``currents``, the
        net face currents Jx (nz, nx+1, ny), Jy (nz, nx, ny+1) (+x, +y)."""
        xp, nx, ny, nz = self.xp, self.nx, self.ny, self.nz
        self._sweep_count += 1
        if self.fused:
            return self._sweep_fused(g, q, currents)
        Mq = self.M // 4
        src = xp.asarray(q).reshape(nz, nx * ny)
        stg = self._st_dev[g]
        phi_sw = xp.zeros((4, nz, nx * ny))
        xe = xp.zeros((4, Mq, nz, ny))           # x-edge flux entering each row
        ye = xp.zeros((4, Mq, nz, nx))
        a, b, w = self._aq, self._bq, self._wq
        if currents:
            jx = xp.zeros((4, nz, nx + 1, ny))
            jy = xp.zeros((4, nz, nx, ny + 1))
        for isw, jsw, swf, fph in self._diags:
            s = src[:, fph].transpose(1, 0, 2)[:, None]           # (4, 1, nz, nd)
            t = stg[:, fph].transpose(1, 0, 2)[:, None]
            xin = xe[:, :, :, jsw]
            yin = ye[:, :, :, isw]
            psi = (s + a * xin + b * yin) / (t + a + b)          # (4, Mq, nz, nd)
            xo = 2.0 * psi - xin
            yo = 2.0 * psi - yin
            xe[:, :, :, jsw] = xo
            ye[:, :, :, isw] = yo
            phi_sw[:, :, swf] = (w * psi).sum(axis=1)
            if currents:
                jx[:, :, isw + 1, jsw] = (self._wmuq * xo).sum(axis=1)
                jy[:, :, isw, jsw + 1] = (self._wetaq * yo).sum(axis=1)
        phi = xp.zeros((nz, nx, ny))
        pq = phi_sw.reshape(4, nz, nx, ny)
        if currents:
            Jx = xp.zeros((nz, nx + 1, ny))
            Jy = xp.zeros((nz, nx, ny + 1))
        for qd, (fx, fy) in enumerate(_QUADS):
            sx, sy = (1 if fx else -1), (1 if fy else -1)
            phi = phi + pq[qd][:, ::sx, ::sy]
            if currents:
                Jx = Jx + jx[qd][:, ::sx, ::sy]
                Jy = Jy + jy[qd][:, ::sx, ::sy]
        if currents:
            return phi.reshape(-1), (Jx, Jy)
        return phi.reshape(-1)

    def _sweep_fused(self, g, q, currents):
        xp, nx, ny, nz = self.xp, self.nx, self.ny, self.nz
        qd = xp.ascontiguousarray(xp.asarray(q, dtype=xp.float64).reshape(-1))
        if self.fused_blocks == "quadrant":
            if currents and self._k_J4 is None:
                self._k_J4 = (xp.zeros((4, nz, nx + 1, ny)), xp.zeros((4, nz, nx, ny + 1)))
            Jx4, Jy4 = self._k_J4 if currents else (self._k_none, self._k_none)
            self._kernel((4, nz), (self._k_threads,),
                         (qd, self._st_dev[g], self._k_ab, self._k_wq, self._k_fwd, self._k_qdir,
                          np.int32(self.M // 4), np.int32(nx), np.int32(ny), np.int32(nz),
                          self._k_edge, self._k_phi4, Jx4, Jy4, np.int32(1 if currents else 0)))
            phi = self._k_phi4.sum(axis=0)
            if currents:
                return phi, (Jx4.sum(axis=0), Jy4.sum(axis=0))
            return phi
        phi = xp.zeros(self.N)
        Jx = xp.zeros((nz, nx + 1, ny)) if currents else xp.zeros(1)
        Jy = xp.zeros((nz, nx, ny + 1)) if currents else xp.zeros(1)
        self._kernel((self.M, nz), (self._k_threads,),
                     (qd, self._st_dev[g], self._k_ab, self._k_wq, self._k_fwd,
                      np.int32(nx), np.int32(ny), phi, Jx, Jy, np.int32(1 if currents else 0)),
                     shared_mem=8 * (nx + ny))
        if currents:
            return phi, (Jx, Jy)
        return phi

    def _sweep_dev(self, g, src):
        """Backend in, backend out (the 2D/1D Krylov operator)."""
        return self._sweep_planes(g, src), None

    def _sweep(self, g, src):
        return asnumpy(self._sweep_planes(g, src))

    def _sweep_currents(self, g, src):
        """Host scalar flux and the outward net currents of every cell, one
        array (nz, nx, ny) per face family (+x, -x, +y, -y)."""
        phi, (Jx, Jy) = self._sweep_planes(g, src, currents=True)
        return asnumpy(phi), [Jx[:, 1:, :], -Jx[:, :-1, :], Jy[:, :, 1:], -Jy[:, :, :-1]]

    def _sync(self):
        if self.xp is not np:
            self.xp.cuda.Stream.null.synchronize()

    # ---- diffusion operators -------------------------------------------------------
    def _dsa_matrix(self, g):
        """Planar DSA operator: per-plane finite-volume diffusion, harmonic
        D = 1/(3 Sigma_t), removal Sigma_t - Sigma_s,gg, Marshak-vacuum sides
        (garnet.sn's diffusion_matrix), block diagonal over the planes."""
        st = np.maximum(self.st[g], 1e-12)
        rem = np.maximum(st - self.ss_self[g], 1e-12)
        bc = (("vacuum", "vacuum"), ("vacuum", "vacuum"))
        return sp.block_diag([diffusion_matrix(1.0 / (3.0 * st[k]), rem[k], self.hx, self.hy, bc)
                              for k in range(self.nz)], format="csr")

    _make_diff_solver = TriSNTransportSolver._make_diff_solver
    _make_cmfd_solver = TriSNTransportSolver._make_cmfd_solver

    def _cmfd_matrix(self, g, p_flux, J):
        """Host planar CMFD matrix (drift-corrected radial faces, removal):
        the same assembly as the backend StackedCMFD, on NumPy."""
        if self._host_cmfd is None:
            from ._cmfd_2d1d import StackedCMFD
            shim = types.SimpleNamespace(xp=np, G=self.G, N=self.N, _act_flat=self._act_flat,
                                         st=self.st, ss_self=self.ss_self)
            G = self.G
            self._host_cmfd = StackedCMFD(
                shim, None, [self.nsf[g].reshape(-1) for g in range(G)],
                [self.chi[g].reshape(-1) for g in range(G)],
                [[None] * G for _ in range(G)], precond="lu", families=self.families)
        return self._host_cmfd.matrix(g, np.asarray(asnumpy(p_flux)),
                                      [asnumpy(j) for j in J])

    def marshak_currents(self, g):
        """Face currents of a flat unit flux with Marshak vacuum sides (the
        no-drift diffusion start)."""
        D = 1.0 / (3.0 * np.maximum(self.st[g], 1e-12))
        out = []
        for (_s, _sa, _n, nbr_act, _Lv, _b, _hd, dist) in self.families:
            out.append(np.where(nbr_act, 0.0, 1.0 / (2.0 + dist / D)))
        return out


class CartSN2D1DSolver(TriSN2D1DSolver):
    """2D/1D transport (planar S_N, diffusion/SP_N/SDP_N axially, 3D CMFD) on
    a Cartesian :class:`~garnet.grid.Grid` of shape (nx, ny, nz).

    Same parameters as :class:`~garnet.sn_2d1d.TriSN2D1DSolver`, except: the
    planes use diamond differencing (``scheme`` is ignored), isotropic
    scattering only, implicit axial coupling only, the levels-style sweep on
    NumPy or CuPy; on the GPU a fused sweep kernel, with atomic adds on CUDA
    and without on ROCm (``sweep="wavefront"`` keeps the vectorized one;
    ``engine``, ``lu_cache``, ``graphs`` ignored).
    Radial boundaries are vacuum; ``active`` must cover the whole lattice.

    ``cmfd_coarsening`` r (default 1): the CMFD on blocks of r x r cells per
    plane instead of every transport cell (MPACT's pin-cell CMFD under its
    fine MOC mesh; :class:`garnet._coarse_cmfd.AggregatedCMFD`). Blocks at
    the lattice edge are partial when r does not divide it.
    """

    def __init__(self, grid, materials, material_map=None, **kw):
        super().__init__(grid, materials, material_map, **kw)

    def _coarse_aggregation(self, r):
        """Coarse column of every radial column: r x r blocks of cells."""
        nx, ny = self.radial_shape
        i, j = np.nonzero(self.footprint)
        return (i // r) * (-(-ny // r)) + (j // r)

    @staticmethod
    def _check_grid(grid):
        if not isinstance(grid, Grid) or grid.geometry != "cartesian":
            raise ValueError("CartSN2D1DSolver needs a Cartesian garnet Grid (nx, ny, nz)")

    @staticmethod
    def _layer_height(grid):
        return grid.size[2] / grid.shape[2]

    def _plane_layout(self):
        nx, ny = self.radial_shape
        nz = self.nz
        index = (np.arange(nz)[None, None, :] * nx * ny
                 + np.arange(nx)[:, None, None] * ny + np.arange(ny)[None, :, None])
        return (nz, nx, ny), index

    def _make_planar(self, mats, s_map, s_active, s_mix, s_weight, kw):
        if kw.get("scattering_order", 0):
            raise ValueError("CartSN2D1DSolver supports isotropic scattering only")
        if self.axial_coupling != "implicit":
            raise ValueError("CartSN2D1DSolver supports axial_coupling='implicit' only")
        if not np.all(s_active):
            raise ValueError("CartSN2D1DSolver needs the whole lattice active")
        nz, nx, ny = self.stacked_shape
        g3 = Grid((nz * nx, ny, 1), (1.0, 1.0, 1.0))
        mm = np.asarray(s_map).reshape(nz * nx, ny, 1)
        mix = None if s_mix is None else np.asarray(s_mix).reshape(nz * nx, ny, 1)
        mw = None if s_weight is None else np.asarray(s_weight).reshape(nz * nx, ny, 1)
        f = Fields(np, g3, mats, mm, np.float64, mix_material=mix, mix_weight=mw)
        G = f.n_groups
        shape = (nz, nx, ny)

        def arr(x):
            return np.asarray(x, float).reshape(shape)
        st = np.stack([arr(f.sigma_t[g]) for g in range(G)])
        removal = np.stack([arr(f.removal[g]) for g in range(G)])
        # within-group scattering = total - removal; kept as is with explicit
        # totals (as the triangular solver), clipped at 0 otherwise
        explicit = np.array([m.total is not None for m in mats])
        keep = explicit[np.asarray(s_map).reshape(shape)]
        ss_self = np.where(keep[None], st - removal, np.maximum(st - removal, 0.0))
        scatter = [[None if (gf == gt or f.sigma_s[gf][gt] is None) else arr(f.sigma_s[gf][gt])
                    for gt in range(G)] for gf in range(G)]
        hx = self.grid.size[0] / self.grid.shape[0]
        hy = self.grid.size[1] / self.grid.shape[1]
        return CartesianPlanes(
            (nx, ny, nz), hx, hy, st, ss_self,
            np.stack([arr(f.nu_sigma_f[g]) for g in range(G)]),
            np.stack([arr(f.chi[g]) for g in range(G)]), scatter,
            n_polar=kw["n_polar"], n_azi=kw["n_azi"], device=kw["device"],
            acceleration=kw["acceleration"], max_inner=kw["max_inner"],
            cmfd_solver=kw["cmfd_solver"], dsa_rtol=kw["dsa_rtol"],
            dsa_maxiter=kw["dsa_maxiter"],
            fused=None if kw["device"] != "cpu" and kw["sweep"] != "wavefront" else False)

    def _face_families(self):
        return list(self.planar.families)

    def _diffusion_start(self):
        if self._coarse is not None:
            return self._coarse.start()
        if self.cmfd_eigen == "wielandt":
            return super()._diffusion_start()
        p, G = self.planar, self.G
        ones = np.ones(p.N)
        facs = [self._cmfd_solver(p._cmfd_matrix(g, ones, p.marshak_currents(g))
                                  + self._axial_matrix(g)) for g in range(G)]
        nsf = [p.nsf[g].reshape(-1) for g in range(G)]
        chi = [p.chi[g].reshape(-1) for g in range(G)]
        scat = [[None if p.scatter[gf][g] is None else p.scatter[gf][g].reshape(-1)
                 for g in range(G)] for gf in range(G)]
        phi, k, ok, _ = self._cmfd_eigen(facs, nsf, chi, scat, [ones] * G, 1.0, 1e-4)
        if not ok:
            return [ones.copy() for _ in range(G)], 1.0
        return [np.asarray(asnumpy(x)) for x in phi], float(k)
