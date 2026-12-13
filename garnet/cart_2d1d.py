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
vacuum or reflective, side by side (``radial_bc``); scattering isotropic, or
anisotropic (``scattering_order``, the vectorized wavefront sweep only: the
angular source is formed from its moments direction by direction); the axial
coupling implicit.

Reflective sides. A quadrant of directions that enters through a reflective
side takes there the flux that its mirror quadrant carried out, direction by
direction. The quadrants are swept in that order (:func:`reflection_plan`), so
with at most one reflective side per axis one sweep applies the condition
exactly and stays a linear map of the source. With both sides of an axis
reflective the dependence is circular: the entering flux at the upper side is
then an unknown of the within-group Krylov solve next to the scalar flux
(``CartesianPlanes.n_boundary`` values, ``CartSN2D1DSolver._solve_group_krylov``).
The CMFD and the DSA operator carry no current through a reflective side.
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
# the four). Edge fluxes sit in global scratch, [row or column][direction]: the
# caller sets them to the entering flux before the launch (zero on a vacuum
# side) and finds the leaving flux in them afterwards, which is what a
# reflective side hands to the mirror quadrant. ``qlist`` names the quadrants
# of this launch.
_CART_KERNEL_QUAD = r"""
extern "C" __global__ void cart_sweep_quad(
    const double* __restrict__ q, const double* __restrict__ st,
    const double* __restrict__ ab, const double* __restrict__ wq,
    const int* __restrict__ fwd, const int* __restrict__ qdir, const int mq,
    const int nx, const int ny, const int nz, double* __restrict__ edge,
    double* __restrict__ phi, double* __restrict__ Jx, double* __restrict__ Jy,
    const int currents, const int* __restrict__ qlist)
{
    /* block = (quadrant, plane); diamond difference */
    const int quad = qlist[blockIdx.x], k = blockIdx.y;
    const int* dirs = qdir + quad * mq;
    double* xe = edge + ((long)k * 4 + quad) * mq * (nx + ny);   /* [j * mq + l] */
    double* ye = xe + (long)ny * mq;                             /* [i * mq + l] */
    const int fx = fwd[2 * dirs[0]], fy = fwd[2 * dirs[0] + 1];
    const long plane = (long)k * nx * ny;
    double* pq = phi + (long)quad * nx * ny * nz;
    double* jxq = Jx + (long)quad * nz * (nx + 1) * ny;
    double* jyq = Jy + (long)quad * nz * nx * (ny + 1);
    if (currents) {
        /* the entering current on the two inflow sides */
        for (int j = threadIdx.x; j < ny; j += blockDim.x) {
            double s = 0.0;
            for (int l = 0; l < mq; ++l) s += wq[3 * dirs[l] + 1] * xe[(long)j * mq + l];
            jxq[((long)k * (nx + 1) + (fx ? 0 : nx)) * ny + (fy ? j : ny - 1 - j)] = s;
        }
        for (int i = threadIdx.x; i < nx; i += blockDim.x) {
            double s = 0.0;
            for (int l = 0; l < mq; ++l) s += wq[3 * dirs[l] + 2] * ye[(long)i * mq + l];
            jyq[((long)k * nx + (fx ? i : nx - 1 - i)) * (ny + 1) + (fy ? 0 : ny)] = s;
        }
        __syncthreads();
    }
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
                const int fi = fx ? I + 1 : I, fj = fy ? J + 1 : J;
                jxq[((long)k * (nx + 1) + fi) * ny + J] = sx;
                jyq[((long)k * nx + I) * (ny + 1) + fj] = sy;
            }
        }
        __syncthreads();
    }
}
"""


def radial_boundaries(bc):
    """((x0, x1), (y0, y1)) of "vacuum" / "reflective" from ``bc``: one word
    for all four sides or the pairs themselves."""
    if isinstance(bc, str):
        bc = ((bc, bc), (bc, bc))
    try:
        (x0, x1), (y0, y1) = bc
    except (TypeError, ValueError):
        raise ValueError("radial_bc must be 'vacuum', 'reflective' or "
                         "((x0, x1), (y0, y1))") from None
    for side in (x0, x1, y0, y1):
        if side not in ("vacuum", "reflective"):
            raise ValueError(f"radial_bc sides must be 'vacuum' or 'reflective', not {side!r}")
    return ((x0, x1), (y0, y1))


def reflection_plan(bc):
    """Sweep order of the four quadrants of :data:`garnet.sn._QUADS` under the
    radial boundaries ``bc`` (:func:`radial_boundaries`).

    Returns ``(stages, inflow, cuts)``. ``stages``: lists of quadrants, each
    stage after the quadrants it takes entering fluxes from. ``inflow[q]``:
    for the x and the y inflow side of quadrant q, None (vacuum), ("mirror",
    q') -- the flux quadrant q' carried out through that side -- or ("cut",
    n): the n-th stored boundary vector. ``cuts[n]`` = (axis, q, q'): that
    vector is the flux entering quadrant q along ``axis`` (0: x, 1: y), and a
    sweep returns in its place what q' carried out. A cut appears on the
    upper side of an axis whose two sides both reflect."""
    quads = list(_QUADS)
    inflow = [[None, None] for _ in quads]
    cuts = []
    for axis in (0, 1):
        lo, hi = (side == "reflective" for side in bc[axis])
        for q, fwd in enumerate(quads):
            mirror = quads.index(tuple(not f if a == axis else f for a, f in enumerate(fwd)))
            if fwd[axis] and lo:                 # enters at the lower side
                inflow[q][axis] = ("mirror", mirror)
            elif not fwd[axis] and hi:           # enters at the upper side
                if lo:
                    inflow[q][axis] = ("cut", len(cuts))
                    cuts.append((axis, q, mirror))
                else:
                    inflow[q][axis] = ("mirror", mirror)
    stages, done = [], set()
    while len(done) < len(quads):
        stage = [q for q in range(len(quads)) if q not in done and all(
            src is None or src[0] == "cut" or src[1] in done for src in inflow[q])]
        if not stage:
            raise RuntimeError("circular reflection plan: a cut is missing")
        stages.append(stage)
        done.update(stage)
    return stages, inflow, cuts


def cartesian_families(nx, ny, nz, hx, hy, bc="vacuum"):
    """StackedCMFD radial face families (+x, -x, +y, -y; outward current per
    cell) of an (nx, ny) lattice of nz planes, flat index k nx ny + i ny + j.
    A reflective side (``bc``, :func:`radial_boundaries`) has an infinite
    centroid-to-face distance: no Marshak current in the diffusion start."""
    bc = radial_boundaries(bc)
    idx = np.arange(nx * ny * nz).reshape(nz, nx, ny)
    ii = np.broadcast_to(np.arange(nx)[None, :, None], idx.shape)
    jj = np.broadcast_to(np.arange(ny)[None, None, :], idx.shape)
    out = []
    for axis, step, h in ((1, 1, hx), (1, -1, hx), (2, 1, hy), (2, -1, hy)):
        n_axis = nx if axis == 1 else ny
        pos = ii if axis == 1 else jj
        nbr_act = (pos + step >= 0) & (pos + step < n_axis)
        nbr = np.roll(idx, -step, axis=axis)
        side = bc[axis - 1][1 if step > 0 else 0]
        out.append((idx, np.ones(idx.shape, bool), nbr, nbr_act, 1.0 / h,
                    (lambda Ds, Dn, h=h: harmonic_mean(Ds, Dn) / h), h,
                    np.inf if side == "reflective" else 0.5 * h))
    return out


class _MomentSource(types.SimpleNamespace):
    """An angular source given by its moment sources ``S`` (J, N)
    (:meth:`CartesianPlanes._expand`)."""

    def __init__(self, S):
        super().__init__(S=S)


class CartesianPlanes:
    """The planar transport solver of :class:`CartSN2D1DSolver`: nz
    independent (nx, ny) planes, isotropic or anisotropic scattering
    (``scattering_order``, as :class:`~garnet.tri_sn.TriSNTransportSolver`;
    the wavefront sweep only), vacuum or reflective sides (``bc``,
    :func:`radial_boundaries`), diamond differencing, swept together. Exposes the interface the 2D/1D solver uses of a planar solver
    (sweeps, current sweeps as CMFD face families, the planar DSA operator,
    diffusion and CMFD solver factories, cross-section fields on the flat
    layout).

    ``n_boundary``: number of entering-flux values the sweep takes as an
    argument next to the source (:meth:`_sweep_boundary`); non-zero only when
    both sides of an axis reflect. ``_b[g]`` holds the last ones of group g."""

    engine = "levels"           # device-resident sweeps (NumPy or CuPy)
    _aniso = False

    def __init__(self, shape, hx, hy, st, ss_self, nsf, chi, scatter, *, n_polar=3,
                 n_azi=12, device="cpu", acceleration="dsa", max_inner=800,
                 cmfd_solver="lu", dsa_rtol=1e-4, dsa_maxiter=100, fused=None,
                 fused_blocks=None, bc="vacuum", scattering_order=0, materials=None,
                 material_map=None, mix_material=None, mix_weight=None,
                 quadrature_check="raise"):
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
        self.bc = radial_boundaries(bc)
        self.reflective = any(side == "reflective" for pair in self.bc for side in pair)
        self.mu, self.eta, self.w = quadrature_2d(n_polar, n_azi)
        self.M = self.mu.size
        if self.M % 4:
            raise ValueError("the quadrature needs M/4 directions per quadrant")
        fx, fy = self.mu > 0.0, self.eta > 0.0
        # the directions of a quadrant in the order of their mirror images in
        # the other three: position l is the same (|mu|, |eta|) everywhere, so
        # a reflective side pairs the directions position by position
        self._qsel = []
        for a, b in _QUADS:
            sel = np.where((fx == a) & (fy == b))[0]
            self._qsel.append(sel[np.lexsort((np.round(np.abs(self.eta[sel]), 12),
                                              np.round(np.abs(self.mu[sel]), 12)))])
        if any(s.size != self.M // 4 for s in self._qsel):
            raise ValueError("the quadrature is not quadrant-symmetric")
        for v in (np.abs(self.mu), np.abs(self.eta), self.w):
            if any(not np.allclose(v[s], v[self._qsel[0]], rtol=1e-12, atol=0.0)
                   for s in self._qsel[1:]):
                raise ValueError("the quadrature is not mirror-symmetric")
        Mq = self.M // 4
        stages, self._inflow, self._cuts = reflection_plan(self.bc)
        self._stages = [np.asarray(stage) for stage in stages]
        # boundary vector: one segment per cut, (nz, edge cells, Mq) each
        self._cut_slices, off = [], 0
        for axis, _q, _mirror in self._cuts:
            n = nz * (ny if axis == 0 else nx) * Mq
            self._cut_slices.append(slice(off, off + n))
            off += n
        self.n_boundary = off
        self._b = [xp.zeros(off) for _ in range(self.G)]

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
        # CUDA with vacuum sides; "quadrant", a block per (quadrant, plane)
        # without atomic adds, the default on ROCm, where the atomic adds of
        # doubles (compare-and-swap loops in HIP) stalled an AMD device into a
        # driver reset whenever the kernel started on an idle GPU (Radeon
        # 8060S, ROCm 7.2, 2026-12). Reflective sides need the "quadrant"
        # kernel on both: it is launched once per stage of the reflection
        # plan and keeps the edge fluxes between the launches.
        self.fused = (xp is not np) if fused is None else bool(fused)
        if self.fused and xp is np:
            raise ValueError("the fused Cartesian sweep needs CuPy (device='gpu')")
        if fused_blocks not in (None, "direction", "quadrant"):
            raise ValueError(f"fused_blocks must be 'direction' or 'quadrant', not {fused_blocks!r}")
        if self.fused and self.reflective and fused_blocks == "direction":
            raise ValueError("reflective sides need fused_blocks='quadrant'")
        self.fused_blocks = None
        if self.fused:
            self.fused_blocks = fused_blocks or (
                "quadrant" if is_rocm(xp) or self.reflective else "direction")
        if self.fused_blocks == "quadrant":
            self._kernel = xp.RawModule(code=_CART_KERNEL_QUAD).get_function("cart_sweep_quad")
            self._k_qdir = xp.asarray(np.stack(self._qsel).astype(np.int32).ravel())
            self._k_edge = xp.zeros((nz, 4, Mq * (nx + ny)))
            self._k_phi4 = xp.zeros((4, self.N))
            self._k_J4 = None               # current partials, on the first current sweep
            self._k_none = xp.zeros(1)
            self._k_stages = [xp.asarray(stage.astype(np.int32)) for stage in self._stages]
        elif self.fused:
            self._kernel = xp.RawModule(code=_CART_KERNEL).get_function("cart_sweep")
        if self.fused:
            self._k_ab = xp.asarray(np.stack([2.0 * np.abs(self.mu) / self.hx,
                                              2.0 * np.abs(self.eta) / self.hy], 1).ravel())
            self._k_wq = xp.asarray(np.stack([self.w, self.w * self.mu,
                                              self.w * self.eta], 1).ravel())
            self._k_fwd = xp.asarray(np.stack([fx, fy], 1).astype(np.int32).ravel())
            self._k_threads = int(min(256, max(32, 32 * -(-min(nx, ny) // 32))))
        self.families = cartesian_families(nx, ny, nz, self.hx, self.hy, self.bc)
        self._host_cmfd = None
        # anisotropic scattering: the harmonic basis on the quadrature and the
        # per-cell Legendre tables of the triangular solver, on this layout
        self.quadrature_check = quadrature_check
        self._setup_anisotropy(int(scattering_order), materials, material_map,
                               mix_material, mix_weight)
        if self._aniso:
            if self.fused:
                raise ValueError("anisotropic scattering needs the wavefront sweep "
                                 "(fused=False)")
            self._Rwq = xp.asarray(np.stack([self._Rw[:, s] for s in self._qsel]))   # (4, J, Mq)
            self._Rcq = xp.asarray(np.stack([self._Rc[s] for s in self._qsel]))      # (4, Mq, J)

    # ---- anisotropic scattering (garnet.tri_sn's tables and moment source) --------
    is3d = False
    _setup_anisotropy = TriSNTransportSolver._setup_anisotropy
    _set_aniso_tables = TriSNTransportSolver._set_aniso_tables
    _moment_source = TriSNTransportSolver._moment_source

    def _act_flat_init(self):
        return self._act_flat

    def _expand(self, S):
        """The angular scattering source of the moment sources ``S`` (J, N),
        q_m = sum_j (2 l_j + 1) R_j(O_m) S_j. Kept as the moments: the sweep
        forms q_m cell by cell (M / J times less memory than the (M, N)
        array of the triangular solver)."""
        return _MomentSource(S)

    # ---- sweeps ------------------------------------------------------------------
    def _sweep_planes(self, g, q, currents=False):
        """Diamond-difference sweep of the isotropic source ``q`` (N,) in all
        planes, with the stored entering flux ``_b[g]`` where the plan has a
        cut. Returns phi (N,) and, with ``currents``, the net face currents
        Jx (nz, nx+1, ny), Jy (nz, nx, ny+1) (+x, +y)."""
        phi, J, _, _ = self._sweep_all(g, q, currents, self._b[g])
        return (phi, J) if currents else phi

    def _sweep_boundary(self, g, q, b):
        """The sweep as a map of the source and the entering flux at the cuts:
        ``(q, b) -> (phi, b')``, linear in the pair; ``b'`` is what the mirror
        quadrants carried out, i.e. the entering flux of the next pass."""
        phi, _, b_out, _ = self._sweep_all(g, q, False, b)
        return phi, b_out

    def _sweep_boundary_aniso(self, g, q, ang, b):
        """:meth:`_sweep_boundary` with the angular source ``ang``
        (:meth:`_expand`): ``(q, ang, b) -> (phi, moments, b')``."""
        phi, _, b_out, mom = self._sweep_all(g, q, False, b, ang)
        return phi, mom, b_out

    def _sweep_all(self, g, q, currents, b, ang=None):
        """(phi, (Jx, Jy) or None, b', moments (J, N) or None); ``ang`` the
        angular source of an anisotropic solve (:meth:`_expand`) or None."""
        self._sweep_count += 1
        if self.fused:
            return self._sweep_fused(g, q, currents, b) + (None,)
        return self._sweep_wavefront(g, q, currents, b, ang)

    def _sweep_wavefront(self, g, q, currents, b, ang=None):
        xp, nx, ny, nz = self.xp, self.nx, self.ny, self.nz
        Mq = self.M // 4
        src = xp.asarray(q).reshape(nz, nx * ny)
        # anisotropic scattering: the angular source from its moments, direction
        # by direction (q_m = sum_j Rc[m, j] S_j), and the flux moments
        # (sum_m Rw[j, m] psi_m), both per diagonal
        aniso = self._aniso
        if aniso:
            nJ = len(self._mom_l)
            S = None if ang is None else xp.asarray(ang.S).reshape(nJ, nz, nx * ny)
            mom_sw = xp.zeros((4, nJ, nz, nx * ny))
        stg = self._st_dev[g]
        phi_sw = xp.zeros((4, nz, nx * ny))
        xe = xp.zeros((4, Mq, nz, ny))           # x-edge flux entering each row
        ye = xp.zeros((4, Mq, nz, nx))
        if currents:
            jx = xp.zeros((4, nz, nx + 1, ny))
            jy = xp.zeros((4, nz, nx, ny + 1))
        for stage in self._stages:
            # one stage: its quadrants together; the whole set without a copy
            whole = stage.size == 4
            qs = slice(None) if whole else stage
            if self.reflective:
                for qd in stage:
                    for axis, edge in ((0, xe), (1, ye)):
                        source = self._inflow[qd][axis]
                        if source is None:
                            continue
                        if source[0] == "mirror":
                            edge[qd] = edge[source[1]]
                        else:                    # (nz, edge cells, Mq) -> (Mq, nz, edge cells)
                            edge[qd] = xp.asarray(b)[self._cut_slices[source[1]]].reshape(
                                nz, -1, Mq).transpose(2, 0, 1)
            xs, ys = (xe, ye) if whole else (xe[qs], ye[qs])
            ps = phi_sw if whole else xp.zeros((stage.size, nz, nx * ny))
            a, bq, w = self._aq[qs], self._bq[qs], self._wq[qs]
            if aniso:
                ms = mom_sw if whole else xp.zeros((stage.size, nJ, nz, nx * ny))
                Rw, Rc = self._Rwq[qs], self._Rcq[qs]
                nq = Rw.shape[0]
            if currents:
                jxs, jys = (jx, jy) if whole else (jx[qs], jy[qs])
                wmu, weta = self._wmuq[qs], self._wetaq[qs]
                if self.reflective:              # the entering current on the inflow sides
                    jxs[:, :, 0, :] = (wmu * xs).sum(axis=1)
                    jys[:, :, :, 0] = (weta * ys).sum(axis=1)
            for isw, jsw, swf, fph in self._diags:
                fq = fph[qs]
                s = src[:, fq].transpose(1, 0, 2)[:, None]            # (nq, 1, nz, nd)
                if aniso and S is not None:                           # (nq, Mq, nz, nd)
                    Sd = S[:, :, fq].transpose(2, 0, 1, 3).reshape(nq, nJ, -1)
                    s = s + (Rc @ Sd).reshape(nq, Mq, nz, -1)
                t = stg[:, fq].transpose(1, 0, 2)[:, None]
                xin = xs[:, :, :, jsw]
                yin = ys[:, :, :, isw]
                psi = (s + a * xin + bq * yin) / (t + a + bq)         # (nq, Mq, nz, nd)
                xo = 2.0 * psi - xin
                yo = 2.0 * psi - yin
                xs[:, :, :, jsw] = xo
                ys[:, :, :, isw] = yo
                ps[:, :, swf] = (w * psi).sum(axis=1)
                if aniso:
                    ms[:, :, :, swf] = (Rw @ psi.reshape(nq, Mq, -1)).reshape(nq, nJ, nz, -1)
                if currents:
                    jxs[:, :, isw + 1, jsw] = (wmu * xo).sum(axis=1)
                    jys[:, :, isw, jsw + 1] = (weta * yo).sum(axis=1)
            if not whole:
                xe[qs], ye[qs], phi_sw[qs] = xs, ys, ps
                if aniso:
                    mom_sw[qs] = ms
                if currents:
                    jx[qs], jy[qs] = jxs, jys
        phi = xp.zeros((nz, nx, ny))
        pq = phi_sw.reshape(4, nz, nx, ny)
        mom = None
        if aniso:
            mom = xp.zeros((nJ, nz, nx, ny))
            mq4 = mom_sw.reshape(4, nJ, nz, nx, ny)
        if currents:
            Jx = xp.zeros((nz, nx + 1, ny))
            Jy = xp.zeros((nz, nx, ny + 1))
        for qd, (fx, fy) in enumerate(_QUADS):
            sx, sy = (1 if fx else -1), (1 if fy else -1)
            phi = phi + pq[qd][:, ::sx, ::sy]
            if aniso:
                mom = mom + mq4[qd][:, :, ::sx, ::sy]
            if currents:
                Jx = Jx + jx[qd][:, ::sx, ::sy]
                Jy = Jy + jy[qd][:, ::sx, ::sy]
        b_out = b
        if self.n_boundary:
            b_out = xp.concatenate([
                (xe if axis == 0 else ye)[mirror].transpose(1, 2, 0).ravel()
                for axis, _q, mirror in self._cuts])
        return (phi.reshape(-1), ((Jx, Jy) if currents else None), b_out,
                None if mom is None else mom.reshape(nJ, -1))

    def _sweep_fused(self, g, q, currents, b):
        xp, nx, ny, nz = self.xp, self.nx, self.ny, self.nz
        qd = xp.ascontiguousarray(xp.asarray(q, dtype=xp.float64).reshape(-1))
        if self.fused_blocks == "quadrant":
            Mq = self.M // 4
            if currents and self._k_J4 is None:
                self._k_J4 = (xp.zeros((4, nz, nx + 1, ny)), xp.zeros((4, nz, nx, ny + 1)))
            Jx4, Jy4 = self._k_J4 if currents else (self._k_none, self._k_none)
            E = self._k_edge                     # (nz, 4, [x: ny Mq | y: nx Mq])
            part = (slice(0, ny * Mq), slice(ny * Mq, None))
            E.fill(0.0)
            for stage, qlist in zip(self._stages, self._k_stages):
                if self.reflective:
                    for quad in stage:
                        for axis in (0, 1):
                            source = self._inflow[quad][axis]
                            if source is None:
                                continue
                            if source[0] == "mirror":
                                E[:, quad, part[axis]] = E[:, source[1], part[axis]]
                            else:
                                E[:, quad, part[axis]] = xp.asarray(b)[
                                    self._cut_slices[source[1]]].reshape(nz, -1)
                self._kernel((int(stage.size), nz), (self._k_threads,),
                             (qd, self._st_dev[g], self._k_ab, self._k_wq, self._k_fwd,
                              self._k_qdir, np.int32(Mq), np.int32(nx), np.int32(ny),
                              np.int32(nz), E, self._k_phi4, Jx4, Jy4,
                              np.int32(1 if currents else 0), qlist))
            phi = self._k_phi4.sum(axis=0)
            b_out = b
            if self.n_boundary:
                b_out = xp.concatenate([E[:, mirror, part[axis]].ravel()
                                        for axis, _q, mirror in self._cuts])
            return phi, ((Jx4.sum(axis=0), Jy4.sum(axis=0)) if currents else None), b_out
        phi = xp.zeros(self.N)
        Jx = xp.zeros((nz, nx + 1, ny)) if currents else xp.zeros(1)
        Jy = xp.zeros((nz, nx, ny + 1)) if currents else xp.zeros(1)
        self._kernel((self.M, nz), (self._k_threads,),
                     (qd, self._st_dev[g], self._k_ab, self._k_wq, self._k_fwd,
                      np.int32(nx), np.int32(ny), phi, Jx, Jy, np.int32(1 if currents else 0)),
                     shared_mem=8 * (nx + ny))
        return phi, ((Jx, Jy) if currents else None), b

    def _sweep_dev(self, g, src):
        """Backend in, backend out (the 2D/1D Krylov operator)."""
        return self._sweep_planes(g, src), None

    def _sweep(self, g, src):
        return asnumpy(self._sweep_planes(g, src))

    def _sweep_currents(self, g, src):
        """Host scalar flux and the outward net currents of every cell, one
        array (nz, nx, ny) per face family (+x, -x, +y, -y). Where the plan
        has a cut, the sweep uses the stored entering flux and stores the one
        of the next pass."""
        phi, (Jx, Jy), self._b[g], _ = self._sweep_all(g, src, True, self._b[g])
        return asnumpy(phi), [Jx[:, 1:, :], -Jx[:, :-1, :], Jy[:, :, 1:], -Jy[:, :, :-1]]

    def _sweep_aniso_dev(self, g, src, ang):
        """Sweep with the angular source ``ang`` (:meth:`_expand`, or None)
        next to the isotropic ``src`` (N,): (phi (N,), moments (J, N)),
        backend arrays, with the stored entering flux at the cuts."""
        phi, _, _, mom = self._sweep_all(g, src, False, self._b[g], ang)
        return phi, mom

    def _sweep_currents_aniso(self, g, src, ang):
        """:meth:`_sweep_currents` with an angular source: (phi, J faces,
        moments), phi and moments on the host."""
        phi, (Jx, Jy), self._b[g], mom = self._sweep_all(g, src, True, self._b[g], ang)
        return (asnumpy(phi), [Jx[:, 1:, :], -Jx[:, :-1, :], Jy[:, :, 1:], -Jy[:, :, :-1]],
                asnumpy(mom))

    def _sync(self):
        if self.xp is not np:
            self.xp.cuda.Stream.null.synchronize()

    # ---- diffusion operators -------------------------------------------------------
    def _diffusion_sigma(self, g):
        """Sigma of the diffusion coefficient 1/(3 Sigma) of the planar DSA
        and the diffusion start, (nz, nx, ny): Sigma_t, or with anisotropic
        scattering Sigma_t - Sigma_s1,gg (as the triangular solver)."""
        if self._aniso:
            return self._dsa_sigma[g].reshape(self.nz, self.nx, self.ny)
        return np.maximum(self.st[g], 1e-12)

    def _dsa_matrix(self, g):
        """Planar DSA operator: per-plane finite-volume diffusion, harmonic
        D = 1/(3 Sigma) (:meth:`_diffusion_sigma`), removal Sigma_t -
        Sigma_s,gg, Marshak-vacuum or reflective sides (garnet.sn's
        diffusion_matrix), block diagonal over the planes."""
        st = np.maximum(self.st[g], 1e-12)
        sd = self._diffusion_sigma(g)
        rem = np.maximum(st - self.ss_self[g], 1e-12)
        return sp.block_diag([diffusion_matrix(1.0 / (3.0 * sd[k]), rem[k], self.hx, self.hy,
                                               self.bc) for k in range(self.nz)], format="csr")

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
        """Face currents of a flat unit flux with Marshak vacuum sides and
        none through reflective ones (the no-drift diffusion start)."""
        D = 1.0 / (3.0 * self._diffusion_sigma(g))
        out = []
        for (_s, _sa, _n, nbr_act, _Lv, _b, _hd, dist) in self.families:
            out.append(np.where(nbr_act, 0.0, 1.0 / (2.0 + dist / D)))
        return out


class CartSN2D1DSolver(TriSN2D1DSolver):
    """2D/1D transport (planar S_N, diffusion/SP_N/SDP_N axially, 3D CMFD) on
    a Cartesian :class:`~garnet.grid.Grid` of shape (nx, ny, nz).

    Same parameters as :class:`~garnet.sn_2d1d.TriSN2D1DSolver`, except: the
    planes use diamond differencing (``scheme`` is ignored), implicit axial
    coupling only, the levels-style sweep on NumPy or CuPy; on the GPU a fused
    sweep kernel, with atomic adds on CUDA and without on ROCm or with
    reflective sides (``sweep="wavefront"`` keeps the vectorized one;
    ``engine``, ``lu_cache``, ``graphs`` ignored). Anisotropic scattering
    (``scattering_order`` L > 0, the materials' Legendre moments with the true
    total, as the triangular solver) runs the vectorized sweep, also on the
    GPU: the fused kernels take isotropic sources only.
    ``active`` must cover the whole lattice.

    ``radial_bc``: "vacuum" (default), "reflective", or ((x0, x1), (y0, y1))
    of the two, e.g. (("reflective", "vacuum"), ("reflective", "vacuum")) for
    the quarter of a core with its centre at the origin. See the module
    docstring for how the sweep applies a reflective side.

    ``cmfd_coarsening`` r (default 1): the CMFD on blocks of r x r cells per
    plane instead of every transport cell (MPACT's pin-cell CMFD under its
    fine MOC mesh; :class:`garnet._coarse_cmfd.AggregatedCMFD`). Blocks at
    the lattice edge are partial when r does not divide it.
    """

    def __init__(self, grid, materials, material_map=None, *, radial_bc="vacuum", **kw):
        self.radial_bc = radial_boundaries(radial_bc)
        super().__init__(grid, materials, material_map, **kw)

    def _solve_group_krylov(self, g, q, S_ext, phi0, mom0, tol):
        """The within-group solve; where both sides of an axis reflect, with
        the entering flux b at the cuts as further unknowns:

            (phi, m, b) - T (S phi, S1 m, b) = T (q, S_ext, 0),

        T the sweep as a map of source and entering flux to the scalar flux,
        the flux moments m (anisotropic scattering) and the flux the mirror
        quadrants carry out (:meth:`CartesianPlanes._sweep_boundary`),
        S = Sigma_s,gg - L_z, S1 the within-group scattering of the moments.
        The DSA preconditioner acts on the scalar flux only."""
        p = self.planar
        if not p.n_boundary:
            return super()._solve_group_krylov(g, q, S_ext, phi0, mom0, tol)
        from .linalg import fgmres
        xp, N = p.xp, p.N
        c0 = xp.asarray(p.ss_self[g].reshape(-1))
        fac = (self._dsa3d_factor(g) if p.acceleration in ("dsa", "dsa-gmres")
               else None)
        tol = min(tol, 1e-4)
        couple = self._neighbour_coupling(g, xp)
        nJ = len(p._mom_l) if p._aniso else 0
        nm = N * (1 + nJ)                        # scalar flux and moments
        selfl = ([(j, xp.asarray(p._scat_l[l - 1][g][g])) for j, l in enumerate(p._mom_l)
                  if p._scat_l[l - 1][g][g] is not None] if nJ else [])

        def sweep(src, S, b):
            if not nJ:
                phi, b_out = p._sweep_boundary(g, src, b)
                return xp.concatenate([phi, b_out])
            phi, mom, b_out = p._sweep_boundary_aniso(g, src, p._expand(S), b)
            return xp.concatenate([phi, mom.ravel(), b_out])

        def apply(x):
            phi = x[:N]
            S = None
            if nJ:
                mom = x[N:nm].reshape(nJ, N)
                S = xp.zeros((nJ, N))
                for j, c in selfl:
                    S[j] = c * mom[j]
            return x - sweep(c0 * phi + couple(phi), S, x[nm:])

        def precond(v):
            if fac is None:
                return v
            out = v.copy()
            out[:N] += fac(c0 * v[:N] + couple(v[:N]))
            return out

        rhs = sweep(xp.asarray(q), None if not nJ else xp.asarray(S_ext),
                    xp.zeros(p.n_boundary))
        parts = [xp.asarray(np.asarray(phi0, float))]
        if nJ:
            parts.append(xp.asarray(np.asarray(mom0, float)).ravel())
        x0 = xp.concatenate(parts + [p._b[g]])
        x, its = fgmres(apply, rhs, x0, None, xp, rtol=tol, maxiter=p.max_inner,
                        precond=precond, restart=30, raise_on_fail=False)
        self.inner_iterations += its
        p._b[g] = x[nm:].copy()
        x = asnumpy(x)
        return x[:N].copy(), (x[N:nm].reshape(nJ, N).copy() if nJ else None)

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
            dsa_maxiter=kw["dsa_maxiter"], bc=self.radial_bc,
            # the fused kernels sweep isotropic sources only
            fused=(None if kw["device"] != "cpu" and kw["sweep"] != "wavefront"
                   and not kw["scattering_order"] else False),
            scattering_order=kw["scattering_order"], materials=mats,
            material_map=np.asarray(s_map).reshape(-1), mix_material=s_mix,
            mix_weight=s_weight, quadrature_check=kw["quadrature_check"])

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
