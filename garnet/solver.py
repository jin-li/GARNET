"""Multigroup k-eigenvalue solvers: power iteration over the fission source.

Outer loop: standard power iteration on  M phi = (1/k) F phi, where M is the
block (groups) transport-approximation operator and F the fission production
operator. Within one outer iteration the groups are swept Gauss-Seidel style
(downscatter uses the freshest fluxes), and each within-group system is solved
by matrix-free Jacobi-preconditioned CG with a warm start from the previous
outer iteration.

Two angular approximations share this machinery:

- DiffusionEigenSolver: classic diffusion; group state = scalar flux.
- SP3EigenSolver: simplified P3; group state = (Phi1, phi2) moment pair,
  solved as one SPD block system per group (see SP3GroupOperator).

Each outer settles all intergroup scattering equations for its fixed fission
source before updating k or Anderson history. Within-group solves use a fixed
tight tolerance and warm starts. Convergence additionally requires the complete
current-state eigen-equations to balance.

The same outer loop solves the adjoint (importance) problem via
``solve(adjoint=True)``. The fission and scattering couplings transpose; the
Cartesian ADF leakage operator and the non-symmetric SDPN blocks also use their
algebraic transpose, and the block solvers swap their source and flux-read-out
moment weights. The adjoint flux weights first-order perturbation theory and
adjoint kinetics parameters.

Everything — fluxes, coupling coefficients, sources — lives on the device for
the entire solve; only per-iteration convergence scalars cross the PCIe bus.
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field

import numpy as np

from .backend import asnumpy, device_name, get_backend, synchronize
from .blend import MaterialBlend
from .grid import Grid
from . import kernels
from .linalg import (FGMRESWorkspace, bicgstab, fgmres, get_linear_solver,
                     gmres, neumann_preconditioner, pcg)
from .materials import Material
from .mesh import Mesh, MeshGrid, MeshGroupOperator
from .sp3 import SP3GroupOperator
from .spn import (CongruentSDPNOperator, SDPNGroupOperator, _SDPN_C, _SDPN_G,
                  _SPN_C, _SPN_G, _congruence_available, _diag_similarity,
                  _marshak_applies)
from .stencil import BC_VACUUM, BC_ZERO_FLUX, GroupOperator


def _fixed_source_krylov_restart(xp, state, remaining_sweeps):
    """Bound full-group Krylov storage; zero selects ordinary group sweeps."""
    block_bytes = sum(value.nbytes for value in state)
    budget = 256 * 1024**2
    if xp is not np:
        try:
            budget = min(budget, int(xp.cuda.Device().mem_info[0]) // 8)
        except Exception:
            return 0
    # FGMRES retains V and Z; reserve another twenty full blocks for its
    # stacked arguments, residual/operator/preconditioner temporaries, and
    # within-group moment/Krylov work. Include every moment, not just phi0.
    restart = min(30, remaining_sweeps, (budget // block_bytes - 20) // 2)
    return restart if restart >= 2 else 0


def _anderson_source(hist, raw, xp, integration_weights=None):
    """Anderson-accelerated next iterate from a history of (input, raw_output).

    Given the recent (S_j, G(S_j)) pairs (latest last) and the latest raw iterate
    G(S), return the residual-minimizing affine combination that collapses the
    slow fixed-point modes. With fewer than two pairs it is the plain iterate.
    A tiny diagonal regularization and a magnitude guard on the coefficients keep
    it robust; the fixed point (and hence the eigenpair) is unchanged.
    """
    if len(hist) < 2:
        return raw
    res = [Gj - Sj for Sj, Gj in hist]                    # residuals f_j = G_j - S_j
    dres = [res[i] - res[-1] for i in range(len(res) - 1)]
    m = len(dres)
    def inner(a, b):
        product = a * b
        return float(xp.sum(product if integration_weights is None else product * integration_weights))
    A = np.array([[inner(dres[i], dres[j]) for j in range(m)] for i in range(m)])
    b = np.array([-inner(dres[i], res[-1]) for i in range(m)])
    A[np.diag_indices(m)] += 1e-12 * (np.trace(A) + 1e-300)
    try:
        gamma = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return raw
    if not np.all(np.abs(gamma) < 1e4):
        return raw
    out = raw
    for j in range(m):
        out = out + float(gamma[j]) * (hist[j][1] - hist[-1][1])
    return out


@dataclass
class Result:
    k_eff: float
    flux: object  # scalar flux, (G, nx, ny, nz) array on the solve device
    converged: bool
    outer_iterations: int
    inner_iterations: int
    solve_seconds: float
    device: str
    k_history: list = field(default_factory=list)
    source_error_history: list = field(default_factory=list)
    balance_error: float = float('inf')
    failure_reason: str | None = None
    fixed_source_error: float = float('inf')
    fixed_source_tolerance: float = float('nan')
    group_rtol: float = float('nan')
    scalar_flux_min: float = float('nan')
    scalar_flux_scale: float = float('nan')
    scalar_flux_negative_tolerance: float = float('nan')
    # Wielandt-shifted solves only: FGMRES applications of the shifted
    # multigroup operator, summed over the outers (0 on the plain path).
    multigroup_iterations: int = 0
    # coarse-mesh CMFD (solve(cmfd=...)) only: shifted coarse multigroup solves.
    cmfd_iterations: int = 0

    @property
    def flux_numpy(self) -> np.ndarray:
        return asnumpy(self.flux)

    def __repr__(self):
        status = "converged" if self.converged else "NOT CONVERGED"
        mg = (f" / {self.multigroup_iterations} multigroup"
              if self.multigroup_iterations else "")
        return (
            f"Result(k_eff={self.k_eff:.6f}, {status}, "
            f"{self.outer_iterations} outers{mg} / {self.inner_iterations} inners, "
            f"{self.solve_seconds:.2f} s on {self.device})"
        )


def scatter_stack(xp, sigma_s, G, adjoint, shape, dtype):
    """Dense in-scatter fields with shape (target groups, source groups, *shape).

    The diagonal and absent couplings are zero. Forward assembly reads
    sigma_s[source][target]; adjoint assembly reads sigma_s[target][source].
    Explicit axis names make this transpose testable independently of GPU
    source contractions.
    """
    scatter_to_from = xp.zeros((G, G) + tuple(shape), dtype=dtype)
    for target_group in range(G):
        for source_group in range(G):
            scatter = (sigma_s[target_group][source_group] if adjoint
                       else sigma_s[source_group][target_group])
            if source_group != target_group and scatter is not None:
                scatter_to_from[target_group, source_group] = scatter
    return scatter_to_from


class Fields:
    """Per-cell, per-group cross-section fields on the solve device.

    Attributes (lists of (nx, ny, nz) device arrays, length G, except
    sigma_s which is a G x G nested list with None for empty couplings):
    nu_sigma_f, chi, removal, diffusion, sigma_t, sigma_a, sigma_s.

    ``xs_update`` is an optional callable ``fields -> None`` run as the LAST
    step of construction, free to modify the assembled per-cell arrays in
    place. It is the seam for state-dependent cross sections -- a temperature
    feedback is one (see :mod:`garnet.feedback`) -- expressed per CELL, which is
    something a per-material table cannot represent.

    Two consequences worth knowing before using it:

    * Operators COPY these arrays when they are built, so mutating a
      ``Fields`` after its solver exists changes nothing. A driver that varies
      the state must rebuild the solver (cheap: ~0.1% of a solve).
    * ``TransientSolver`` rebuilds its fields only when ``problem_at(t)``
      returns different *objects* (an identity check), so a hook that depends
      on state rather than on t would silently freeze at t = 0. Feeding a
      transient back needs that trigger widened first.
    """

    def __init__(self, xp, grid, materials, material_map, dtype,
                 mix_material=None, mix_weight=None, xs_update=None):
        mats = [materials] if isinstance(materials, Material) else list(materials)
        G = mats[0].n_groups
        if any(m.n_groups != G for m in mats):
            raise ValueError("all materials must have the same number of groups")
        self.n_groups = G
        self.fissile = any(m.is_fissile for m in mats)

        # Optional per-cell two-material blend on top of the base integer map:
        # cell XS = (1 - w) * base + w * mix, for a per-cell mix material and
        # weight w (sentinel mix_material < 0 = no blend). This is the volume-
        # mixing homogenization used for a partially-present material -- e.g. a
        # control-drum absorber arc that covers a fraction w of the cell, a
        # partially-inserted rod tip, or a rasterized fuel-pin rim. Cross
        # sections blend linearly (exact reaction-rate averaging under a flat
        # flux); the diffusion coefficient blends *harmonically* (i.e. its
        # transport cross section 1/(3D) volume-averages), so a trace of a
        # strong absorber correctly chokes the cell; the emission spectrum chi
        # blends by fission-production share (see below). Non-blended cells
        # stay bit-identical to the pure-index map.
        mix = mix_material is not None
        blend = MaterialBlend(xp, grid.shape, material_map, len(mats),
                              dtype=dtype, mix_material=mix_material,
                              mix_weight=mix_weight)
        self.blend = blend
        lin, harm = blend.linear, blend.harmonic

        # Per-cell lookup of an arbitrary per-material table (linear blend on
        # mixed cells) -- also used by the transient solver to map per-material
        # kinetics data (1/v, beta) onto the grid, and by the thermal solver to
        # map conductivities onto the same cells under the same rules.
        self.map_table = lin

        def per_group(attr, lookup=None):
            lookup = lookup or lin
            table = np.array([getattr(m, attr) for m in mats])  # (M, G)
            return [lookup(table[:, g]) for g in range(G)]

        self.nu_sigma_f = per_group("nu_sigma_f")
        # chi is an emission *spectrum*, not a cross section: blending it
        # linearly by volume would leave a fissile material mixed with a
        # non-fissile one emitting a spectrum that sums to w -- silently losing
        # (1 - w) of the cell's fission neutrons. The correct merge weights
        # each component's spectrum by its share of the cell's fission
        # production, w * sum_g nuSigma_f (flat-flux proxy; exact whenever at
        # most one component is fissile, e.g. a fuel pin blended with
        # moderator). Cells where neither component is fissile keep the base
        # spectrum (it multiplies a zero source).
        if mix:
            prod = np.array([np.sum(m.nu_sigma_f) for m in mats])
            fission_weighted = lambda table: blend.fission_weighted(table, prod)
        else:
            fission_weighted = lin
        # Per-cell lookup of a per-material quantity that rides on the fission
        # source (chi, delayed fraction beta): mixed cells weight each
        # component by its share of the cell's fission production, so e.g. a
        # fuel/moderator rim cell keeps the fuel's spectrum and beta exactly.
        self.map_table_fission_weighted = fission_weighted

        chi_t = np.array([m.chi for m in mats])  # (M, G)
        self.chi = [fission_weighted(chi_t[:, g]) for g in range(G)]
        # sigma_a is kept alongside removal (= sigma_a + out-scatter) because a
        # temperature feedback adds to ABSORPTION: scaling removal instead
        # would silently scale the out-scatter with it.
        self.sigma_a = per_group("sigma_a")
        self.removal = per_group("removal")
        self.diffusion = per_group("diffusion", lookup=harm)
        self.sigma_t = per_group("sigma_t")

        sig_s = np.array([m.sigma_s for m in mats])  # (M, G, G)
        self.sigma_s = [[lin(sig_s[:, gf, gt]) if np.any(sig_s[:, gf, gt]) else None
                         for gt in range(G)] for gf in range(G)]

        # The per-material tables, for xs_update hooks that evaluate each
        # material's law separately before blending (ThermalFeedback).
        self.materials = mats
        self._lin = lin
        if xs_update is not None:
            xs_update(self)

    def sigma_moment(self, order):
        """Per-group per-cell P_l removal Sigma_l = Sigma_t - Sigma_s,l[g->g]
        (:meth:`garnet.Material.sigma_moment`), linearly blended like the other
        cross sections; built on request only (anisotropic SPN solves), after
        any xs_update -- which sees, and can change, only the isotropic fields."""
        table = np.array([m.sigma_moment(order) for m in self.materials])  # (M, G)
        return [self._lin(table[:, g]) for g in range(self.n_groups)]

    def exclude_inactive(self, active):
        """Remove the group-coupling sources of excised (inactive) cells.

        The operators decouple an excised cell and give it a unit diagonal,
        which keeps its flux at zero only if nothing sources it. Whatever
        material the map assigns there, its fission production and emission
        (nu_sigma_f, chi) and in-scatter would otherwise drive an isolated
        one-cell eigenproblem phi = (nu_sigma_f / k) phi -- a fuel material
        with nu_sigma_f = 1.5 under the mask reported k = 1.5. The arrays are
        replaced (not modified in place), so shared tables stay untouched.
        """
        xp = kernels.module_of(self.nu_sigma_f[0])
        keep = xp.asarray(active).astype(bool)
        mask = lambda field: xp.where(keep, field, 0.0).astype(field.dtype)
        self.nu_sigma_f = [mask(f) for f in self.nu_sigma_f]
        self.chi = [mask(f) for f in self.chi]
        self.sigma_s = [[None if f is None else mask(f) for f in row]
                        for row in self.sigma_s]
        self.fissile = bool(any(float(xp.max(f)) > 0.0
                                for f in self.nu_sigma_f))

    def fission_source(self, phi_by_group):
        """Sum_g nuSigma_f,g * phi_g over an iterable of per-group fluxes."""
        src = self.nu_sigma_f[0] * phi_by_group[0]
        for g in range(1, self.n_groups):
            src += self.nu_sigma_f[g] * phi_by_group[g]
        return src


# Adaptive Wielandt shift (wielandt_mode="adaptive"): the offset delta of
# k_s = max(k, k_anchor) + delta is steered so each shifted solve costs this many
# FGMRES iterations -- a solve cheaper than that affords a smaller shift (a
# faster outer contraction), a dearer one asks for a larger one. delta stays
# within [max(_ADAPTIVE_SHIFT_FLOOR, _ADAPTIVE_DK_MARGIN * |dk|),
# _ADAPTIVE_SHIFT_CEILING * wielandt_shift]; the |dk| margin keeps k_s above
# the converging estimate.
_ADAPTIVE_TARGET_ITERATIONS = 6.0
_ADAPTIVE_SHIFT_FLOOR = 1e-4
_ADAPTIVE_SHIFT_CEILING = 10.0
_ADAPTIVE_DK_MARGIN = 10.0
WIELANDT_MODES = ("fixed", "adaptive")

_MULTIGROUP_DEFAULTS = dict(scatter_sweeps=None, inner_rtol=0.1, inner_maxiter=200,
                            restart=20, maxiter=200, rtol_cap=0.1)


class _ShiftedMultigroupSystem:
    r"""The Wielandt-shifted multigroup system of one outer iteration.

    .. math::

       (M - \lambda_s F)\,\Psi = b, \qquad \lambda_s = 1/k_s,

    over every group at once: ``M`` is the within-group operators minus the
    in-scatter coupling, ``F`` the fission coupling (rank one in energy per
    cell). The group state ``Psi`` is whatever the angular approximation
    keeps -- the scalar flux for diffusion, the moment stack for SP3/SPN/SDPN
    -- stacked to ``(G, *state)``; the scalar source enters a group's rows
    through the solver's ``_rhs`` (and cylindrical ``rhs_weight``) and the
    scalar flux is read back through ``_phi``, exactly as in the plain group
    sweep, so every subclass is covered by the same code, forward and adjoint.

    It is solved by flexible GMRES, right-preconditioned by ``scatter_sweeps``
    Gauss--Seidel sweeps over the groups of ``M`` alone (no fission), each
    within-group system solved inexactly (``inner_rtol``) by the solver's own
    Krylov method and preconditioner. Fission is left to FGMRES: near the
    shift, ``(M - lambda_s F) M^{-1}`` has one isolated eigenvalue close to
    ``1 - k/k_s`` and the rest near 1, which Krylov resolves in a few
    iterations, whereas a fission-lagged sweep would converge only at the
    rate ``k/k_s``. The same design is used by the monolithic transient step
    (:mod:`garnet.multigroup`). FGMRES stores every preconditioned vector, so
    the variable inner iteration counts are admissible.
    """

    def __init__(self, solver, adjoint, production_weights, emission_spectrum,
                 batch, options):
        unknown = set(options) - set(_MULTIGROUP_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown multigroup_kwargs {sorted(unknown)}; "
                             f"use {sorted(_MULTIGROUP_DEFAULTS)}")
        opts = dict(_MULTIGROUP_DEFAULTS, **options)
        G = solver.n_groups
        # Sweep in the order the scattering mostly flows: fast to thermal for
        # the forward problem, the reverse for the adjoint (transposed
        # downscatter). One sweep then inverts the in-scatter exactly unless
        # there is upscatter, which gets a second sweep by default.
        self.order = tuple(range(G - 1, -1, -1) if adjoint else range(G))
        upscatter = any(solver.sigma_s[h][g] is not None
                        for g in range(G) for h in range(g + 1, G))
        if opts["scatter_sweeps"] is None:
            opts["scatter_sweeps"] = 2 if upscatter else 1
        self.scatter_sweeps = int(opts["scatter_sweeps"])
        self.inner_rtol = float(opts["inner_rtol"])
        self.inner_maxiter = int(opts["inner_maxiter"])
        self.restart = int(opts["restart"])
        self.maxiter = int(opts["maxiter"])
        self.rtol_cap = float(opts["rtol_cap"])
        if self.scatter_sweeps < 1:
            raise ValueError("scatter_sweeps must be positive")
        if not np.isfinite(self.rtol_cap) or not 0.0 < self.rtol_cap < 1.0:
            raise ValueError("rtol_cap must lie in (0, 1)")
        if not 0.0 < self.inner_rtol < 1.0:
            raise ValueError("inner_rtol must lie in (0, 1)")
        if min(self.inner_maxiter, self.restart, self.maxiter) < 1:
            raise ValueError("inner_maxiter, restart and maxiter must be positive")
        self.solver = solver
        self.xp = solver.xp
        self.groups = solver.n_groups
        self.adjoint = bool(adjoint)
        self.production = production_weights
        self.emission = emission_spectrum
        self.batch = batch
        self.components = [solver._linear_components(g, adjoint)
                           for g in range(self.groups)]
        # The first sweep starts every group solve from zero; the built-in
        # Krylov solvers then skip the initial operator application.
        self.zero_start = solver._linsolve in (pcg, gmres, bicgstab)
        self.lam_s = 0.0
        self.inner_iterations = 0
        self.workspace = None

    # -- couplings ------------------------------------------------------------
    def _phis(self, X):
        s = self.solver
        return self.xp.stack([s._phi(X[g], self.adjoint) for g in range(self.groups)])

    def _in_scatter(self, g, phi):
        """Sum over g' != g of Sigma_s(g' -> g) phi_g' (transposed for the
        adjoint), or None when group g receives nothing."""
        xp = self.xp
        if self.batch is not None:
            q = xp.zeros_like(phi[0])
            kernels.group_accumulate(xp, q, self.batch["scatter_to_from"][g], phi)
            return q
        s, q = self.solver, None
        for h in range(self.groups):
            sig = s.sigma_s[g][h] if self.adjoint else s.sigma_s[h][g]
            if h != g and sig is not None:
                term = sig * phi[h]
                q = term if q is None else q + term
        return q

    def _production(self, phi):
        xp = self.xp
        if self.batch is not None:
            out = xp.zeros_like(phi[0])
            return kernels.group_accumulate(xp, out, self.batch["production_weights"], phi)
        out = self.production[0] * phi[0]
        for h in range(1, self.groups):
            out = out + self.production[h] * phi[h]
        return out

    def _into_rows(self, g, q):
        """Group g's block right-hand side for the isotropic source q."""
        s = self.solver
        if s._src_weight is not None:
            q = q * s._src_weight
        return s._rhs(g, _as_dtype(self.xp, q, s.dtype), self.adjoint)

    # -- operator and preconditioner -----------------------------------------
    def apply(self, X):
        phi = self._phis(X)
        fission = self._production(phi) if self.lam_s else None
        out = self.xp.empty_like(X)
        for g in range(self.groups):
            q = self._in_scatter(g, phi)
            if fission is not None:
                term = (self.lam_s * self.emission[g]) * fission
                q = term if q is None else q + term
            out[g] = self.components[g][0](X[g])
            if q is not None:
                out[g] -= self._into_rows(g, q)
        return out

    def precondition(self, R):
        """Approximate M^{-1} R: Gauss--Seidel sweeps over the groups, the
        in-scatter from the freshest group values, fission omitted."""
        xp, s = self.xp, self.solver
        Z = xp.zeros_like(R)
        phi = xp.zeros((self.groups,) + tuple(s._phi(R[0], self.adjoint).shape),
                       dtype=R.dtype)
        for sweep in range(self.scatter_sweeps):
            for g in self.order:
                rhs = R[g]
                q = self._in_scatter(g, phi)
                if q is not None:
                    rhs = rhs + self._into_rows(g, q)
                if not bool(xp.any(rhs)):
                    Z[g] = 0
                    phi[g] = 0
                    continue
                apply_A, precond = self.components[g]
                x0 = None if (sweep == 0 and self.zero_start) else Z[g]
                Z[g], n_it = s._linsolve(
                    apply_A, rhs, x0, s.ops[g].inv_diag, xp,
                    rtol=self.inner_rtol, maxiter=self.inner_maxiter,
                    precond=precond, raise_on_fail=False)
                phi[g] = s._phi(Z[g], self.adjoint)
                self.inner_iterations += n_it
        return Z

    def solve(self, state, fission_source, coefficient, lam_s, rtol):
        """New group state for (M - lam_s F) Psi = coefficient * chi (x) source.

        ``state`` (the current iterate) is the initial guess. Returns the new
        per-group state list and the FGMRES iteration count.
        """
        xp = self.xp
        self.lam_s = float(lam_s)
        X0 = xp.stack(state)
        b = xp.stack([self._into_rows(g, coefficient * self.emission[g] * fission_source)
                      for g in range(self.groups)])
        if self.workspace is None:
            self.workspace = FGMRESWorkspace.like(X0, restart=self.restart)
        # rtol is relative to ||b||. A tolerance relative to the unshifted
        # source (looser by lambda / (lambda - lambda_s)) was tried: the
        # noisier solves cost Anderson more outers than they saved (HP-MR
        # r2/nz20, shift 0.1: 3670 -> 11777 inner iterations).
        X, n_mg = fgmres(self.apply, b, X0, None, xp, precond=self.precondition,
                         rtol=rtol, restart=self.restart, maxiter=self.maxiter,
                         raise_on_fail=False, workspace=self.workspace)
        X = X.copy()                     # X is the workspace's; free it for the next solve
        return [X[g] for g in range(self.groups)], n_mg


def _as_dtype(xp, value, dtype):
    """``value`` as ``dtype`` without a copy when it already is (keeps an
    FP32 solve FP32 against float64 host scalars)."""
    return xp.asarray(value, dtype=dtype)


class _PowerIterationSolver:
    """Shared field construction and power-iteration outer loop.

    Subclasses set self.ops (one operator per group, exposing .apply and
    .inv_diag) in _build_operators() and define the group state layout via
    _initial_state / _rhs / _phi.

    Parameters
    ----------
    grid         : Grid
    materials    : a single Material, or a list of Materials indexed by
                   material_map.
    material_map : optional int array of shape grid.shape assigning a material
                   index to every cell (omit for a homogeneous reactor).
    bc           : "zero-flux" (default) or "reflective"; a single string
                   applies to all six faces, or pass 3 per-axis entries /
                   6 per-face values, e.g. bc=(("reflective", "zero-flux"),
                   ("reflective", "zero-flux"), "reflective") for a quarter
                   core with reflective symmetry planes, solved in 2D.
    device       : "auto" | "gpu" | "cpu"
    dtype        : floating dtype for the solve (float64 default; float32
                   roughly doubles GPU throughput at ~1e-6 k accuracy).
    precond_degree : degree of the Neumann-polynomial preconditioner for the
                   inner CG (0 = plain Jacobi, the default). Each degree adds
                   one stencil apply per CG iteration but cuts the iteration
                   count -- and with it the global reductions that are the
                   GPU's only synchronization points. On a GPU degree 3 (or 1)
                   is the setting to use: on a GH200 degree 3 was 1.21-1.31x
                   faster than degree 0 at matched accuracy on IAEA-3D (2.8e6,
                   9.5e6 cells) and HP-MR 3-D (4.3e6 cells), degree 1 1.19-1.30x,
                   degree 2 no gain (vv/studies/neumann-precond-gpu;
                   cf. E et al., NED 320 (2017)). On a CPU every degree >= 1 is
                   slower than Jacobi, hence the default 0. The splitting is damped automatically so odd degrees stay
                   SPD on the SP5/SP7 blocks too (see neumann_preconditioner).
    linear_solver : "cg" (default), "gmres", or "bicgstab" -- the within-group
                   Krylov solver. CG applies to symmetric positive definite
                   operators; nonsymmetric ADF or cylindrical divergence
                   operators require GMRES or BiCGStab.
    symmetric_operator : cylindrical grids only (True default). False builds
                   the natural divergence-form (per-unit-volume) stencil,
                   which is non-symmetric -- pair it with
                   linear_solver="gmres" or "bicgstab". Same discrete
                   solution as the default volume-weighted SPD form; exists
                   as a cross-check and a template for genuinely
                   non-symmetrizable operators. Diffusion only (the SP3
                   block symmetrization assumes SPD moment operators).
    """

    def __init__(self, grid: Grid, materials, material_map=None,
                 bc: str = BC_ZERO_FLUX, device: str = "auto", dtype=np.float64,
                 active=None, mask_bc=BC_VACUUM, precond_degree: int = 0,
                 mix_material=None, mix_weight=None, linear_solver="cg",
                 symmetric_operator: bool = True, hybrid_mask=None,
                 hybrid_confine: bool = False, xs_update=None):
        self.grid = grid
        self.xp = xp = get_backend(device)
        self.device = device_name(xp)
        self.dtype = np.dtype(dtype)
        self.active = active
        self.mask_bc = mask_bc
        # Hybrid transport/diffusion: a per-cell bool mask marking the cells that
        # keep the full angular block (e.g. the control-drum absorber); every
        # other cell runs pure diffusion. The angular blocks restrict their
        # higher moments to this mask, so the driver must likewise zero the
        # higher-moment rows of the RHS outside it (see _rhs). None (default) =
        # the uniform angular approximation everywhere. Diffusion has no higher
        # moments, so it ignores the mask.
        self.hybrid_mask = (None if hybrid_mask is None
                            else xp.asarray(hybrid_mask).astype(self.dtype))
        self.hybrid_confine = bool(hybrid_confine)
        self.symmetric_operator = bool(symmetric_operator)
        self._linsolve = get_linear_solver(linear_solver)
        # BiCGStab's residual is non-monotone: it stops anywhere below rtol, so
        # its solve-to-solve error is irregular at the rtol level. That noise
        # is invisible to plain power iteration but poisons the Anderson
        # history of the outer loop (default SDP3 on BIBLIS stalled at
        # src_err ~3e-4 for 2000 outers); one decade of extra inner accuracy
        # restores the GMRES outer count (BIBLIS SDP3: 28 outers vs 30).
        self._inner_rtol_scale = 0.1 if self._linsolve is bicgstab else 1.0
        self._precond_degree = int(precond_degree)
        if (not self.symmetric_operator and self._linsolve is pcg
                and getattr(grid, "geometry", "cartesian") == "cylindrical"):
            raise ValueError(
                "symmetric_operator=False builds the non-symmetric divergence-"
                "form cylindrical stencil; use linear_solver='gmres' or 'bicgstab'")

        # xs_update runs inside Fields, i.e. BEFORE _build_operators and before
        # the fissile check -- so the operators and the "is this a k-eigenvalue
        # problem at all" test both see the post-feedback data. Every solver
        # that subclasses this one (Tri*, SP3, SPN, SDPN) only overrides
        # _build_operators, so they inherit the hook unchanged.
        f = Fields(xp, grid, materials, material_map, self.dtype,
                   mix_material=mix_material, mix_weight=mix_weight,
                   xs_update=xs_update)
        if active is not None:
            f.exclude_inactive(active)
        if not f.fissile:
            raise ValueError("no fissile material: k-eigenvalue problem is undefined")
        self.fields = f
        self.n_groups = f.n_groups
        self.nu_sigma_f = f.nu_sigma_f  # list of (nx,ny,nz), len G
        self.chi = f.chi
        self.sigma_s = f.sigma_s

        self._build_operators(grid, f.diffusion, f.sigma_t, f.removal, bc)
        # Cylindrical grids: the operators are volume-weighted, so the
        # isotropic source must carry the same per-cell metric factor
        # (None on Cartesian grids -- the source is used as-is).
        self._src_weight = getattr(self.ops[0], "rhs_weight", None)
        weights = getattr(grid, "integration_weights", None)
        self.integration_weights = None if weights is None else xp.asarray(weights, dtype=self.dtype)
        self.preconds = [neumann_preconditioner(op.apply, op.inv_diag,
                                                int(precond_degree))
                         for op in self.ops]

    # ---- hooks implemented by the angular approximation -------------------
    def _build_operators(self, grid, diffusion, sigma_t, removal, bc):
        raise NotImplementedError

    def _linear_components(self, g, adjoint):
        return self.ops[g].apply, self.preconds[g]

    def _initial_state(self):
        """Per-group solution state, as a list of device arrays."""
        raise NotImplementedError

    def _rhs(self, g, q0, adjoint=False):
        """Within-group right-hand side from the isotropic source q0.

        The block solvers couple groups through a rank-one map: the scalar
        source enters the moment rows by one weight vector (``_rhs``) and the
        scalar flux is read back by another (``_phi``). The transposed
        (adjoint) problem exchanges the two, hence the ``adjoint`` flag.
        """
        raise NotImplementedError

    def _phi(self, state_g, adjoint=False):
        """Scalar flux phi0 of one group's state (view or expression); with
        ``adjoint`` the scalar importance read by the transposed coupling."""
        raise NotImplementedError

    # -----------------------------------------------------------------------
    def _make_group_batch(self, state, adjoint, production_weights):
        r"""Stacked group data for the batched source assembly, or None.

        The per-group Python loops in ``solve`` cost O(G^2) kernel launches per
        outer -- two per (g, g') in-scatter pair plus O(G) for the fission
        source -- which for the 11-group HP-MR library is a few hundred small
        launches per outer, independent of grid size. Stacking the scattering
        matrix into (G, G, \*grid) and the scalar fluxes into (G, \*grid) lets
        one kernel walk a whole row, taking that to O(G).

        Returned only on GPU (the launch cost is the whole point; on CPU the
        sparse loop is strictly better because it skips absent couplings rather
        than multiplying by materialized zeros) and only when the stack is worth
        its memory: G >= 3, and the (G, G, \*grid) array must fit comfortably in
        free device memory. ``S[g][gf]`` is the in-scatter coupling g' -> g with
        the diagonal zeroed, matching the ``gf != g`` skip it replaces.
        """
        xp, G = self.xp, self.n_groups
        if not kernels.use_fused(xp, "groups") or G < 3:
            return None
        phi0 = self._phi(state[0], adjoint)
        nbytes = G * G * phi0.size * phi0.dtype.itemsize
        try:
            free = xp.cuda.Device().mem_info[0]
        except Exception:
            free = 0
        if free and nbytes > free // 8:
            return None                       # not worth the footprint
        scatter_to_from = scatter_stack(xp, self.sigma_s, G, adjoint, phi0.shape, phi0.dtype)
        production_stack = xp.stack([production_weights[g] for g in range(G)])
        phi = xp.stack([self._phi(state[g], adjoint) for g in range(G)])
        return {"scatter_to_from": scatter_to_from,
                "production_weights": production_stack, "phi": phi}

    def _fission_source(self, state, weight, adjoint=False):
        """Sum_g weight[g] * phi0_g -- the field that drives the outer loop.

        Forward: weight = nu_sigma_f (fission neutron production per cell).
        Adjoint: weight = chi (the transpose of F distributes production by
        nu_sigma_f and collects it against chi, so the driving field is the
        chi-weighted importance).
        """
        src = weight[0] * self._phi(state[0], adjoint)
        for g in range(1, self.n_groups):
            src += weight[g] * self._phi(state[g], adjoint)
        return src

    def solve(self, tol_k: float = 1e-7, tol_source: float = 1e-6,
              max_outer: int = 2000, inner_rtol_floor: float = 1e-10,
              k_guess: float = 1.0, verbose: bool = False,
              adjoint: bool = False, anderson_depth: int = 8,
              state0=None, tol_balance: float | None = None,
              tol_fixed_source: float | None = None, max_group_sweeps: int = 100,
              wielandt_shift: float | None = None, wielandt_mode: str = "fixed",
              multigroup_kwargs: dict | None = None,
              cmfd: dict | None = None) -> Result:
        """Run power iteration until |dk| < tol_k and the relative L2 change of
        the normalized fission source < tol_source, with the full current-state
        group equation residual < tol_balance (default: tol_source).

        The balance norm is ||loss-RHS||_2/||loss||_2 across all group-state
        components, including moment RHS transforms and source metric weights.
        It uses the actual current flux's fission and scattering sources, not
        the extrapolated fission source supplied to a previous group sweep.

        Each outer first solves the complete fixed-fission-source intergroup
        problem to ``tol_fixed_source`` using at most ``max_group_sweeps``
        Gauss-Seidel sweeps. For three or more groups, remaining sweeps after
        the first are used as flexible-GMRES preconditioner applications to
        accelerate coupled scattering. Its restart uses a storage estimate
        bounded by 256 MiB and one eighth of free GPU memory, including full
        moment states and temporary headroom. This is not a peak-allocation
        guarantee; insufficient or unknown device memory selects
        ordinary group sweeps. None selects max(1e-11, 100*eps(dtype)); an explicit
        fixed-source threshold is never relaxed. The fixed within-group rtol
        is max(8*eps(dtype), min(inner_rtol_floor, 0.1*tol_fixed_source)). These
        internal precision defaults do not relax the caller's source, k or
        final balance thresholds. Result records both resolved tolerances.
        Scalar flux permits only 64*eps(dtype)*max(abs(phi0)) negative roundoff,
        without clipping; zero source groups may be empty. An exhausted group
        budget returns an unconverged result without advancing k or Anderson
        history. Invalid extrapolated sources are rejected whole, not clipped.

        The fission-source fixed point is Anderson-accelerated (a short history of
        source residuals, the same scheme used in the transient step and SPH
        solve): plain power iteration converges at the dominance ratio, which is
        near 1 for a loosely-coupled core (hundreds of outers), whereas Anderson
        collapses the slow modes into a handful. ``anderson_depth`` <= 1 recovers
        the plain power iteration; the converged eigenpair is identical either way.
        If Anderson keeps restarting without progress (a map made noisy by its
        inner solves) the loop first tightens the inner tolerance a decade and
        restarts Anderson; only if that stalls too does it fall back to plain
        power iteration.

        Stopping test: with Anderson it is on the per-outer change (|dk|,
        src_err). Plain power iteration (anderson_depth <= 1, and always for
        the adjoint) converges geometrically at the dominance ratio rho, so its
        remaining error is ~ change / (1 - rho); there both tolerances are
        multiplied by (1 - rho_hat), rho_hat estimated from the src_err history,
        so tol_source bounds the error rather than the step (floored at what
        the dtype / inner_rtol_floor can resolve).

        adjoint : solve the adjoint (importance) k-eigenproblem M* phi* =
        (1/k) F* phi* instead of the forward one. Fission swaps the production
        weight nu_sigma_f and the emission spectrum chi, scattering swaps its group indices
        (sigma_s[g'->g] becomes sigma_s[g->g']). The dominant eigenvalue is
        identical to the forward k; the eigenvector is the adjoint flux, used
        for adjoint-weighted kinetics and first-order perturbation theory.
        Cartesian ADF diffusion and the non-symmetric SDPN blocks (SDP3 with
        vacuum faces, any order with Marshak) also transpose the within-group
        operator, and the block solvers exchange their source and scalar-flux
        moment weights; for them the returned flux is the scalar importance
        src_weights . U*.

        wielandt_shift : None (default) for the plain power iteration above, or
        a positive ``delta_k`` for the Wielandt-shifted iteration. Each outer
        after the first then solves, with ``lambda = 1/k`` and a shift
        ``k_s > k``,

            (M - lambda_s F) Psi_new = (lambda - lambda_s) F Psi,

        and updates ``lambda_new = lambda_s + (lambda - lambda_s) S/S_new`` from
        the fission-source totals S. The error of the fundamental mode then
        contracts per outer by ``(lambda_0 - lambda_s)/(lambda_1 - lambda_s)``
        instead of the dominance ratio ``k_1/k_0``: a smaller shift means
        fewer outers but a shifted system closer to singular, hence more
        FGMRES iterations per outer. The shifted system couples all groups
        through fission and scattering (upscatter included) and is solved by
        FGMRES preconditioned with the group sweep (see
        :class:`_ShiftedMultigroupSystem`). Its residual must satisfy
        ``tol_fixed_source`` before k or Anderson history advances. The first
        outer settles the plain fixed-source problem to supply the first k
        estimate. The eigenpair is the same,
        and Anderson acceleration (``anderson_depth``) may be combined with it.
        Upstream benchmarks reported benefits for strong upscatter and
        adjoints; those timings used upstream's looser inner-solve policy and
        do not establish a speedup with this solver's settled-source gates.

        wielandt_mode : how ``k_s`` follows the iteration.
        ``k_anchor`` is the largest component ratio of settled output to input
        source; after a shifted solve it is mapped back to the k scale. This
        is a Collatz upper bound for exact entrywise nonnegative source maps;
        for moment discretizations and inexact solves it is an anchor estimate,
        still subject to the residual and physical-flux checks. Negative source
        entries (including admitted roundoff) decline ratio updates. Expanding
        zero source support delays shifting until a finite estimate exists.
        ``"fixed"`` (default): ``k_s = max(k, k_anchor) + wielandt_shift``
        frozen after startup (re-anchored only if k climbs past half the offset).
        ``"adaptive"``: ``k_s = max(k, k_anchor) + delta`` at every outer, with
        ``delta`` starting at ``wielandt_shift`` and steered so a shifted solve
        costs about ``_ADAPTIVE_TARGET_ITERATIONS`` FGMRES iterations (cheap
        solves afford a smaller shift), kept above ten times the latest |dk|.

        cmfd : None (default), or a dict switching on the coarse-mesh CMFD
        of :mod:`garnet._diffusion_cmfd` (Cartesian DiffusionEigenSolver,
        forward): ``blocks`` (bx, by, bz) cells per coarse cell (required),
        ``shift`` (relative Wielandt shift of the coarse eigensolve, 0.03),
        ``backend`` ("auto"/"host"/"device"), ``precond`` ("auto"/"amg"/"lu"),
        ``options`` (StackedCMFD options). After every outer -- group sweep
        or, with ``wielandt_shift``, shifted solve -- the coarse
        drift-corrected eigenproblem replaces the iterate (flux-ratio
        prolongation) and k; Anderson mixing is off while it runs. Same
        eigenpair. ``result.cmfd_iterations`` / ``self.cmfd_seconds``.

        multigroup_kwargs : tunes the shifted solve: ``scatter_sweeps`` (2 with
        upscatter, else 1), ``inner_rtol`` (0.1), ``inner_maxiter`` (200),
        ``restart`` (20), ``maxiter`` (200) and ``rtol_cap`` (0.1, an upper
        bound on the FGMRES tolerance, further limited by the fixed-source
        precision requirement).
        FGMRES keeps ``2*restart + 4`` copies of the multigroup state, which
        on the largest GPU meshes calls for a shorter ``restart``.
        """
        xp, G = self.xp, self.n_groups
        dtype_eps = np.finfo(self.dtype).eps
        tol_balance = tol_source if tol_balance is None else tol_balance
        tol_fixed_source = max(1e-11, 100*dtype_eps) if tol_fixed_source is None else tol_fixed_source
        if not np.isfinite(tol_balance) or tol_balance <= 0:
            raise ValueError('tol_balance must be finite and positive')
        if not np.isfinite(tol_fixed_source) or tol_fixed_source <= 0:
            raise ValueError('tol_fixed_source must be finite and positive')
        if not np.isfinite(inner_rtol_floor) or inner_rtol_floor <= 0:
            raise ValueError('inner_rtol_floor must be finite and positive')
        if isinstance(max_group_sweeps, (bool, np.bool_)) or not isinstance(max_group_sweeps, (int, np.integer)) or max_group_sweeps < 1:
            raise ValueError('max_group_sweeps must be a positive integer')
        if not np.isfinite(k_guess) or k_guess <= 0:
            raise ValueError('k_guess must be finite and positive')
        if (adjoint and getattr(self.grid, "geometry", None) == "mesh"
                and not getattr(self, "_mesh_adjoint_verified", False)):
            raise ValueError("mesh adjoints require a separately verified volume inner product")
        weights = self.integration_weights
        def integral(field):
            return xp.sum(field if weights is None else weights * field)
        norm_measure = self.grid.n_cells if weights is None else xp.sum(weights)
        # Moving fuel (garnet.precursor_drift): a callable F -> per-group
        # extra emission sum_i chi_d,i (lambda_i C_i(F) - beta_i F), with F
        # the fission source over k, set by the transient that owns the flow.
        drift = getattr(self, "delayed_drift", None)
        if drift is not None and (adjoint or wielandt_shift is not None or cmfd is not None):
            raise NotImplementedError("precursor drift in the eigenproblem: forward power "
                                      "iteration only (no adjoint, Wielandt shift or CMFD yet)")
        if wielandt_mode not in WIELANDT_MODES:
            raise ValueError(f"wielandt_mode must be one of {WIELANDT_MODES}")
        if wielandt_shift is not None:
            wielandt_shift = float(wielandt_shift)
            if not (np.isfinite(wielandt_shift) and wielandt_shift > 0.0):
                raise ValueError("wielandt_shift must be a positive, finite delta_k")
        elif multigroup_kwargs:
            raise ValueError("multigroup_kwargs applies only with wielandt_shift")
        cm = None
        if cmfd is not None:
            if adjoint:
                raise ValueError("cmfd is forward-only")
            from ._diffusion_cmfd import DiffusionCoarseCMFD
            opts = dict(cmfd)
            key = repr(sorted(opts.items()))
            if getattr(self, "_dcmfd", (None, None))[0] != key:
                blocks = opts.pop("blocks")
                self._dcmfd = (key, DiffusionCoarseCMFD(self, blocks, **opts))
            cm = self._dcmfd[1]
            anderson_depth = 1                  # the CMFD does the outer acceleration
        self.cmfd_seconds = 0.0
        cmfd_shifted0 = 0 if cm is None else cm.c.cmfd.iterations["shifted"]
        synchronize(xp)
        t0 = time.perf_counter()

        # Anderson reliably accelerates the forward source, but on the adjoint
        # (chi-weighted) source it can lock onto a subdominant eigenpair, so it is
        # disabled there -- plain power iteration is used for the adjoint.
        if adjoint:
            anderson_depth = 1

        # Fission couples groups as F[g,g'] = chi_g * nu_sigma_f_g'. Its
        # transpose F* moves chi to the production weight and nu_sigma_f to the
        # emission spectrum; scattering transposes independently (below).
        production_weights = self.chi if adjoint else self.nu_sigma_f
        emission_spectrum = self.nu_sigma_f if adjoint else self.chi

        # state0 warm-starts the power iteration from a previous solve's group
        # state -- the payoff in an outer coupling loop, where each iteration
        # perturbs the cross sections only slightly and a flat start throws
        # away a converged flux shape. It is a starting point only: the
        # converged eigenpair is unchanged, and passing None (the default) is
        # the cold start every existing caller gets.
        state = self._initial_state() if state0 is None else [
            self.xp.asarray(s, dtype=self.dtype).copy() for s in state0]
        batch = self._make_group_batch(state, adjoint, production_weights)
        linear_components = [self._linear_components(g, adjoint) for g in range(G)]
        k_s = delta = n_mg = None              # Wielandt shift state
        k_anchor = float("inf")
        shifted = (None if wielandt_shift is None else _ShiftedMultigroupSystem(
            self, adjoint, production_weights, emission_spectrum, batch,
            dict(multigroup_kwargs or {})))
        mg_total = 0

        def fission_source():
            """Sum production_weights[g] * phi0_g with optional group batching."""
            if batch is None:
                return self._fission_source(state, production_weights, adjoint)
            out = xp.zeros_like(batch["phi"][0])
            return kernels.group_accumulate(xp, out, batch["production_weights"], batch["phi"])

        drift_seen = [None, None, None]          # (source, k, emission) of the last evaluation

        def drift_emission(current_source, current_k):
            """Moving fuel: the drifting families' extra emission for the source
            over k, per group (None without a flow). The hook solves every
            family's transport, so one evaluation serves all groups and all
            group sweeps of an outer: the source object is the same there."""
            if drift is None:
                return None
            if drift_seen[0] is not current_source or drift_seen[1] != current_k:
                drift_seen[:] = [current_source, current_k, drift(current_source / current_k)]
            return drift_seen[2]

        def emission(g, current_source, current_k):
            """The group's fixed source without in-scatter: fission over k and,
            with moving fuel, the drifting families' extra emission. Fork: the
            drift is linear in the source, so it enters the settled fixed-source
            solve (k = 1) and the balance checks alike."""
            q0 = xp.asarray((emission_spectrum[g] / current_k) * current_source, dtype=self.dtype)
            extra = drift_emission(current_source, current_k)
            if extra is not None and np.ndim(extra[g]):
                q0 = q0 + xp.asarray(extra[g], dtype=self.dtype)
            return q0

        def group_rhs(g, current_source, current_k):
            q0 = emission(g, current_source, current_k)
            if batch is not None:
                kernels.group_accumulate(xp, q0, batch["scatter_to_from"][g], batch["phi"])
            else:
                for gf in range(G):
                    s = self.sigma_s[g][gf] if adjoint else self.sigma_s[gf][g]
                    if gf != g and s is not None:
                        q0 += s * self._phi(state[gf], adjoint)
            if self._src_weight is not None:
                q0 = q0 * self._src_weight
            return self._rhs(g, q0, adjoint)

        def scattering_rhs(g, values, origins):
            source = xp.zeros_like(self._phi(values[g], adjoint))
            for origin in origins:
                scatter = (self.sigma_s[g][origin] if adjoint
                           else self.sigma_s[origin][g])
                if origin != g and scatter is not None:
                    source += scatter * self._phi(values[origin], adjoint)
            if self._src_weight is not None:
                source *= self._src_weight
            return self._rhs(g, source, adjoint)

        def coupled_loss(values):
            return xp.stack([
                linear_components[g][0](values[g])
                - scattering_rhs(g, values, range(G)) for g in range(G)])

        def scattering_preconditioner(residual):
            nonlocal inner_total
            values = xp.zeros_like(residual)
            for g in range(G):
                rhs = residual[g] + scattering_rhs(g, values, range(g))
                if not bool(xp.any(rhs)):
                    continue
                values[g], iterations = self._linsolve(
                    linear_components[g][0], rhs, values[g],
                    self.ops[g].inv_diag, xp, rtol=rtol,
                    precond=linear_components[g][1])
                inner_total += iterations
            return values

        def current_balance(fixed_source=None):
            actual_source = fission_source() if fixed_source is None else fixed_source
            residual2 = loss2 = 0.
            for g in range(G):
                loss = linear_components[g][0](state[g])
                rhs = group_rhs(g, actual_source, k if fixed_source is None else 1.)
                residual2 += xp.sum((loss-rhs)**2)
                loss2 += xp.sum(loss**2)
            residual2, loss2 = float(residual2), float(loss2)
            if not np.isfinite(residual2) or not np.isfinite(loss2) or loss2 <= 0:
                return float('inf')
            return float(np.sqrt(residual2/loss2))

        def admissible_source(source, negative_tolerance=0.):
            return (bool(xp.all(xp.isfinite(source)))
                    and bool(xp.all(source >= -negative_tolerance))
                    and np.isfinite(float(integral(source))) and float(integral(source)) > 0)

        def physical_scalar_flux():
            # Check the physical scalar trace, never the signed moments. Zero
            # source groups may be empty; permit only rounding-scale negatives
            # relative to the largest physical scalar flux, without clipping.
            nonlocal scalar_min, scalar_scale, scalar_negative_tolerance
            phi = [self._phi(s, adjoint) for s in state]
            scalar_min = min(float(xp.min(p)) for p in phi)
            scalar_scale = max(float(xp.max(xp.abs(p))) for p in phi)
            scalar_negative_tolerance = 64 * dtype_eps * scalar_scale
            return (all(bool(xp.all(xp.isfinite(p))) for p in phi)
                    and scalar_min >= -scalar_negative_tolerance)

        def physical_source(source):
            if not physical_scalar_flux():
                return False
            # A source assembled from accepted scalar traces can inherit their
            # negative roundoff (notably chi-weighted adjoint sources outside
            # the core). Propagate the existing scalar bound through the
            # nonnegative production weights, without clipping either field.
            # Extrapolated Anderson sources still require exact nonnegativity.
            source_roundoff = scalar_negative_tolerance * sum(production_weights)
            return admissible_source(source, source_roundoff)

        fsrc = fission_source()
        total = integral(fsrc)
        if not physical_source(fsrc):
            raise RuntimeError("initial fission source must be physical with positive integral")
        k = float(k_guess)

        k_hist, err_hist = [], []
        inner_total = 0
        src_err = 1.0
        converged = False
        balance_error = float('inf')
        fixed_source_error = float('inf')
        failure_reason = 'maximum outer iterations exhausted'
        scalar_min = scalar_scale = scalar_negative_tolerance = float('nan')
        rtol = max(8*dtype_eps, min(inner_rtol_floor, .1*tol_fixed_source))
        hist = []                                # (fsrc_in, raw_iterate) for Anderson
        # Plain power iteration contracts the error by the dominance ratio rho
        # per outer, so the error left after a step of size src_err is
        # ~ src_err * rho / (1 - rho): the step alone overstates convergence by
        # 1/(1 - rho) (~100x on a 400 cm PWR). On the un-accelerated path the
        # stopping test is therefore scaled by an estimate of rho from the
        # src_err sequence (Anderson's error is not a geometric sequence, so
        # its test is left as is). The tightened tolerances never go below
        # what the inner solves / arithmetic can resolve.
        rho_hat = 0.0
        resolvable = 10.0 * max(float(np.finfo(self.dtype).eps), inner_rtol_floor)

        for outer in range(1, max_outer + 1):
            fsrc_in = fsrc                       # this iteration's input (for Anderson)

            if shifted is not None and outer > 1 and np.isfinite(k_anchor):
                lam = 1.0 / k
                if wielandt_mode == "fixed":
                    # Anchor above the component-ratio estimate, then hold
                    # the shift fixed unless the k estimate approaches it.
                    if k_s is None or k > k_s - 0.5 * wielandt_shift:
                        k_s = max(k, k_anchor) + wielandt_shift
                else:
                    # Adaptive: delta is steered by the cost of
                    # the previous shifted solve (see _ADAPTIVE_TARGET_ITERATIONS).
                    if delta is None:
                        delta = wielandt_shift
                    else:
                        ratio = max(n_mg, 1) / _ADAPTIVE_TARGET_ITERATIONS
                        delta = min(_ADAPTIVE_SHIFT_CEILING * wielandt_shift,
                                    max(_ADAPTIVE_SHIFT_FLOOR, _ADAPTIVE_DK_MARGIN * dk,
                                        delta * ratio ** 0.5))
                    k_s = max(k, k_anchor) + delta
                lam_s = 1.0 / k_s
                if mg_total == 0:
                    hist = []                    # the map changed: fresh Anderson history
                state, n_mg = shifted.solve(state, fsrc, lam - lam_s, lam_s, min(shifted.rtol_cap, rtol))
                mg_total += n_mg
                if verbose:
                    print(f"  outer {outer:4d}  shifted solve: k_s = {k_s:.6f}, "
                          f"{n_mg} FGMRES iterations, rtol {rtol:.1e}")
                if batch is not None:
                    batch["phi"][...] = xp.stack([self._phi(state[g], adjoint)
                                                  for g in range(G)])
                fsrc_new = fission_source()
                # Require the actual shifted equations to settle before updating
                # k or Anderson history, just as on the plain fixed-source path.
                fixed_source_error = current_balance(
                    lam_s * fsrc_new + (lam - lam_s) * fsrc)
                if fixed_source_error > tol_fixed_source:
                    hist = []
                    failure_reason = 'shifted multigroup budget exhausted before requested balance'
                    break
                if not physical_source(fsrc_new):
                    hist = []
                    failure_reason = 'nonphysical shifted iterate'
                    break
                total_new = integral(fsrc_new)
                k_new = 1.0 / (lam_s + (lam - lam_s) * float(total / total_new))
                positive = fsrc > 0
                if (bool(xp.all(fsrc >= 0)) and bool(xp.all(fsrc_new >= 0))
                        and not bool(xp.any((~positive) & (fsrc_new > 0)))):
                    ratio_max = float(xp.max(fsrc_new[positive] / fsrc[positive]))
                    if ratio_max > 0:
                        k_anchor = 1.0 / (lam_s + (lam - lam_s) / ratio_max)
            else:
                # Anderson's map is P L^-1 E S, not one group sweep with hidden
                # intergroup state. Settle scattering from the FIRST outer and do
                # not use k to scale this fixed-source solve: its production ratio
                # determines the next k after all group equations have balanced.
                scattering_settled = False
                for group_sweep in range(max_group_sweeps):
                    for g in range(G):
                        # Keep the FP32 RHS and the batched scalar flux current.
                        rhs = group_rhs(g, fsrc, 1.)
                        if not bool(xp.any(rhs)):
                            # The exact homogeneous solution avoids a Krylov
                            # relative-to-zero stopping target in empty groups.
                            state[g], n_it = xp.zeros_like(state[g]), 0
                        else:
                            state[g], n_it = self._linsolve(
                                linear_components[g][0], rhs, state[g],
                                self.ops[g].inv_diag, xp, rtol=rtol,
                                precond=linear_components[g][1])
                        if batch is not None:
                            batch["phi"][g] = self._phi(state[g], adjoint)
                        inner_total += n_it
                    fixed_source_error = current_balance(fsrc)
                    if fixed_source_error <= tol_fixed_source:
                        scattering_settled = True
                        break
                    krylov_restart = (_fixed_source_krylov_restart(
                        xp, state, max_group_sweeps - 1)
                        if G >= 3 and group_sweep == 0 else 0)
                    if krylov_restart:
                        # Many-group upscatter can have a dominance ratio near
                        # one. Krylov acceleration solves the same fixed-source
                        # equations; each preconditioner application is one group
                        # sweep and consumes the remaining declared sweep budget.
                        rows = []
                        for g in range(G):
                            source = emission(g, fsrc, 1.)
                            if self._src_weight is not None:
                                source = source * self._src_weight
                            rows.append(self._rhs(g, source, adjoint))
                        values, _ = fgmres(
                            coupled_loss, xp.stack(rows), xp.stack(state), None,
                            xp, rtol=.1 * tol_fixed_source,
                            maxiter=max_group_sweeps - 1,
                            restart=krylov_restart,
                            precond=scattering_preconditioner,
                            raise_on_fail=False)
                        state = [values[g] for g in range(G)]
                        if batch is not None:
                            for g in range(G):
                                batch["phi"][g] = self._phi(state[g], adjoint)
                        fixed_source_error = current_balance(fsrc)
                        scattering_settled = fixed_source_error <= tol_fixed_source
                        break
                if not scattering_settled:
                    hist = []
                    failure_reason = 'fixed-source group budget exhausted before requested balance'
                    break

                fsrc_new = fission_source()
                if not physical_source(fsrc_new):
                    hist = []
                    failure_reason = 'nonphysical fixed-source iterate'
                    break
                total_new = integral(fsrc_new)
                k_new = float(total_new / total)
                # For a nonnegative source map this component ratio bounds k.
                # For moment discretizations it is a startup estimate, still
                # subject to the shifted residual and physical-flux gates.
                # The first adjoint k estimate can be far below the dominant
                # eigenvalue; k + delta alone could cross the dominant pole.
                if shifted is not None:
                    positive = fsrc > 0
                    valid_ratio = (bool(xp.all(fsrc >= 0)) and bool(xp.all(fsrc_new >= 0))
                                   and not bool(xp.any((~positive) & (fsrc_new > 0))))
                    k_anchor = (float(xp.max(fsrc_new[positive] / fsrc[positive]))
                                if valid_ratio else float('inf'))

            if cm is not None:
                # coarse-mesh CMFD on the fine iterate: currents of the fine
                # stencil, drift-corrected coarse eigensolve, flux-ratio prolongation
                tcm = time.perf_counter()
                phis = [self._phi(state[g]) for g in range(G)]
                tol_c = min(1e-4, max(1e-10, 0.01 * src_err))
                phi_c, k_c, ok_c = cm.update(phis, k_new, tol_c)
                if ok_c:
                    for g in range(G):
                        state[g] = xp.asarray(phi_c[g], dtype=self.dtype)
                    if batch is not None:
                        batch["phi"][...] = xp.stack([state[g] for g in range(G)])
                    fsrc_new = fission_source()
                    total_new = integral(fsrc_new)
                    k_new = k_c
                synchronize(xp)
                self.cmfd_seconds += time.perf_counter() - tcm

            diff = fsrc_new / total_new - fsrc / total
            src_err = float(xp.sqrt(integral(diff * diff) / integral((fsrc_new / total_new) ** 2)))
            dk = abs(k_new - k)

            # Normalize so the mean fission source stays at 1 (avoids drift).
            scale = norm_measure / total_new
            for g in range(G):
                state[g] *= scale
            if batch is not None:
                batch["phi"] *= scale         # phi0 is linear in the state
            raw_fission_source = fsrc_new * scale                     # raw power iterate, mean 1
            k = k_new

            k_hist.append(k)
            err_hist.append(src_err)
            if verbose:
                print(f"  outer {outer:4d}  k = {k:.8f}  dk = {dk:.2e}  src_err = {src_err:.2e}")

            # Dominance-ratio estimate for the un-accelerated stopping test:
            # the ratio of successive three-outer sums of src_err (smoother than
            # one step ratio). A non-contracting window (noise at the inner
            # tolerance floor, or the transient of a restart) keeps the last
            # trustworthy estimate.
            tol_k_eff, tol_source_eff = tol_k, tol_source
            if anderson_depth <= 1:
                if len(err_hist) >= 4:
                    num, den = sum(err_hist[-3:]), sum(err_hist[-4:-1])
                    if 0.0 < num < den:
                        rho_hat = min(num / den, 0.999)
                tol_k_eff = max(tol_k * (1.0 - rho_hat), min(tol_k, resolvable))
                tol_source_eff = max(tol_source * (1.0 - rho_hat),
                                     min(tol_source, resolvable))

            # Accept only if this outer's inner solves were at least as tight as
            # the source tolerance (or at the floor). A loose warm-started inner
            # solve can return in zero iterations; when that hits every group
            # that drives the source (e.g. the adjoint, driven by chi = fast
            # group only) the source is bit-identical, dk = src_err = 0, and
            # the loop would stop short. src_err is then tiny, so the next
            # outer runs tight inners and settles it honestly.
            if (dk < tol_k_eff and src_err < tol_source_eff
                    and rtol <= max(tol_source, inner_rtol_floor)):
                fsrc = raw_fission_source
                balance_error = current_balance()
                if (np.isfinite(k) and k > 0 and balance_error < tol_balance
                        and physical_source(fission_source())):
                    converged = True
                    failure_reason = None
                    break
                # A fission-only extrapolation can stagnate while another
                # group's flux is still changing. Discard its stale history,
                # restore the source consistent with this state, and sweep
                # again instead of accepting the apparent fixed point.
                hist = []
                total = integral(fsrc)
                continue

            # Anderson update of the fission source (state stays the plain iterate).
            fsrc = raw_fission_source
            if anderson_depth > 1:
                # Anderson can take nonmonotone steps while resolving clustered
                # eigenmodes. Bound growth against the residuals represented
                # by its retained history, rather than restarting whenever a
                # successful extrapolation beats its immediate successor.
                if hist and src_err > 1.1 * max(err_hist[-len(hist)-1:-1]):
                    hist = []
                hist.append((fsrc_in, raw_fission_source))
                if len(hist) > anderson_depth:
                    hist.pop(0)
                proposed = _anderson_source(hist, raw_fission_source, xp, weights)
                if admissible_source(proposed):
                    fsrc = proposed * (norm_measure / float(integral(proposed)))
                else:
                    # Restore the admissible raw power iterate as a whole;
                    # higher-moment state is untouched and never positivity-clipped.
                    hist = []
            total = integral(fsrc)

        synchronize(xp)
        if not converged:
            balance_error = current_balance()
        physical_scalar_flux()
        if shifted is not None:
            inner_total += shifted.inner_iterations
        # Retain the converged per-group state (moment vectors for the block
        # solvers) so a transient can start from the exact steady moments.
        self.state = state
        return Result(
            k_eff=k,
            flux=xp.stack([self._phi(state[g], adjoint) for g in range(G)]),
            converged=converged,
            outer_iterations=outer,
            inner_iterations=inner_total,
            solve_seconds=time.perf_counter() - t0,
            device=self.device,
            k_history=k_hist,
            source_error_history=err_hist,
            balance_error=balance_error,
            failure_reason=failure_reason,
            fixed_source_error=fixed_source_error,
            fixed_source_tolerance=float(tol_fixed_source),
            group_rtol=float(rtol),
            scalar_flux_min=scalar_min,
            scalar_flux_scale=scalar_scale,
            scalar_flux_negative_tolerance=scalar_negative_tolerance,
            multigroup_iterations=mg_total,
            cmfd_iterations=(0 if cm is None
                             else cm.c.cmfd.iterations["shifted"] - cmfd_shifted0),
        )


def _conjugated_by_row_scale(op):
    """Transpose of a row-scaled symmetric operator diag(s) A_w: A_w diag(s)
    = diag(s)^-1 (diag(s) A_w) diag(s), applied through ``op.apply``."""
    scale = op.row_scale

    def apply_transpose(phi):
        return op.apply(phi * scale) / scale

    return apply_transpose


class DiffusionEigenSolver(_PowerIterationSolver):
    """Multigroup neutron diffusion k-eigenvalue solver (see base for args).

    ``adf`` is an optional three-tuple of (low-side, high-side) interior
    face arrays, each shaped (G, *face_shape). Factors are heterogeneous over
    homogeneous surface flux, and must already be unity on faces internal to
    a homogenized region. Only Cartesian grids are supported. Use
    GMRES or BiCGStab; supplying factors conservatively rejects CG even when
    the supplied arrays happen to produce a symmetric operator.
    """

    def __init__(self, *args, adf=None, **kwargs):
        if adf is not None and type(self) is not DiffusionEigenSolver:
            raise ValueError("Cartesian ADFs are not supported by this solver")
        self.adf = adf
        super().__init__(*args, **kwargs)
        if adf is not None and self._linsolve is pcg:
            raise ValueError("ADF may produce a nonsymmetric operator; use linear_solver='gmres' or 'bicgstab'")
        # Non-symmetric within-group operators solve the adjoint on their
        # algebraic transpose: the Cartesian ADF stencil has its own; the r-z
        # divergence form (symmetric_operator=False) is W^-1 A_w with A_w
        # symmetric, whose transpose is W (W^-1 A_w) W^-1 -- the same operator
        # conjugated by the row scale 1/W. The Jacobi diagonal is unchanged.
        self._adjoint_ops = None
        if adf is not None:
            self._adjoint_ops = [op.apply_transpose for op in self.ops]
        elif getattr(self.ops[0], "row_scale", None) is not None:
            self._adjoint_ops = [_conjugated_by_row_scale(op) for op in self.ops]
        if self._adjoint_ops is not None:
            self._adjoint_preconds = [neumann_preconditioner(
                apply_t, op.inv_diag, self._precond_degree)
                for apply_t, op in zip(self._adjoint_ops, self.ops)]

    def _linear_components(self, g, adjoint):
        if adjoint and self._adjoint_ops is not None:
            return self._adjoint_ops[g], self._adjoint_preconds[g]
        return super()._linear_components(g, adjoint)

    def _build_operators(self, grid, diffusion, sigma_t, removal, bc):
        if self.hybrid_mask is not None:
            raise ValueError("hybrid_mask has no effect on the diffusion solver "
                             "(diffusion has no higher moments); use an SP3/SDPN "
                             "solver to run transport on the masked subdomain")
        adf = self.adf
        if adf is not None:
            if len(adf) != 3 or any(len(pair) != 2 for pair in adf):
                raise ValueError("adf must contain three (low, high) face-array pairs")
            adf = tuple(tuple(self.xp.asarray(a) for a in pair) for pair in adf)
            for axis, pair in enumerate(adf):
                shape = list(grid.shape)
                shape[axis] -= 1
                expected = (self.n_groups, *shape)
                if any(a.shape != expected for a in pair):
                    raise ValueError(f"adf axis {axis} factors must have shape {expected}")
        self._bc = bc                        # for the coarse-mesh CMFD (_diffusion_cmfd)
        self.ops = [GroupOperator(self.xp, grid, diffusion[g], removal[g], bc=bc,
                                  active=self.active, mask_bc=self.mask_bc,
                                  symmetric=self.symmetric_operator,
                                  adf=None if adf is None else tuple((lo[g], hi[g]) for lo, hi in adf))
                    for g in range(self.n_groups)]

    def _initial_state(self):
        return [self.xp.ones(self.grid.shape, dtype=self.dtype)
                for _ in range(self.n_groups)]

    def _rhs(self, g, q0, adjoint=False):
        return q0

    def _phi(self, state_g, adjoint=False):
        return state_g


class SP3EigenSolver(_PowerIterationSolver):
    """Multigroup simplified-P3 k-eigenvalue solver (see base for args).

    Same interface and cost structure as DiffusionEigenSolver with ~2x the
    work per group; captures leading transport effects that diffusion misses
    (steep flux gradients, strong absorbers, small cores).
    """

    # Angular variant of the two-moment block: "sp3" (Brantley & Larsen) or
    # "sdp1" (simplified double-P1); see SP3GroupOperator. Same solve otherwise.
    _sp_variant = "sp3"

    def __init__(self, *args, marshak_vacuum: bool | None = None,
                 anisotropic_scattering: bool = False, **kwargs):
        # anisotropic_scattering: False (default) is the isotropic data model
        # -- D1 from the material's (transport-corrected) diffusion
        # coefficient, Sigma_2 = Sigma_3 = Sigma_t. True builds every moment
        # slot from the P_l removals Sigma_l = Sigma_t - Sigma_s,l of the
        # materials' ``sigma_s_moments`` (Material.sigma_moment): D1 =
        # 1/(3 Sigma_1) (the material's ``diffusion`` is then not used),
        # D2 from Sigma_3, the phi2 reaction from Sigma_2. Needs the true
        # ``total``. Exact in one group; with several groups only within-group
        # moments enter (Material.sigma_moment). Verified against the
        # semi-analytic SP3 solutions of Babcsany & Kis (2020)
        # (tests/verification/test_sp3_semianalytic.py).
        self._anisotropic = bool(anisotropic_scattering)
        # marshak_vacuum: vacuum-face treatment of the block (see
        # SP3GroupOperator's ``marshak``). None (default) = the coupled
        # Brantley-Larsen Marshak condition wherever it is available (SP3 on
        # Cartesian grids, also on active-mask vacuum faces; on r-z grids only
        # with marshak_vacuum=True, so the r-z default is unchanged) and the per-moment
        # alpha = 1/2 Robin term elsewhere (SDP1, hybrid); True = require the
        # coupled form; False = per-moment Robin everywhere (the pre-2026
        # behaviour). The coupled form is symmetric, so CG is unaffected.
        self._marshak = marshak_vacuum
        super().__init__(*args, **kwargs)

    def _build_operators(self, grid, diffusion, sigma_t, removal, bc):
        if not self.symmetric_operator:
            raise ValueError("symmetric_operator=False is diffusion-only: the "
                             "SP3 block symmetrization assumes SPD moment operators")
        D1, sig2, sig3 = self._sp3_moment_data(diffusion)
        self.ops = [SP3GroupOperator(self.xp, grid, D1[g], sigma_t[g],
                                     removal[g], bc=bc, variant=self._sp_variant,
                                     active=self.active, mask_bc=self.mask_bc,
                                     hybrid_mask=self.hybrid_mask,
                                     hybrid_confine=self.hybrid_confine,
                                     marshak=self._marshak,
                                     sigma2=sig2[g], sigma3=sig3[g])
                    for g in range(self.n_groups)]

    def _sp3_moment_data(self, diffusion):
        """(D1, Sigma_2, Sigma_3) per group: the isotropic data model
        (diffusion, None, None) unless ``anisotropic_scattering``."""
        G = self.n_groups
        if not getattr(self, "_anisotropic", False):
            return diffusion, [None] * G, [None] * G
        f = self.fields
        s1, s2, s3 = (f.sigma_moment(order) for order in (1, 2, 3))
        return [1.0 / (3.0 * s1[g]) for g in range(G)], s2, s3

    def _initial_state(self):
        state = []
        for _ in range(self.n_groups):
            u = self.xp.zeros((2,) + self.grid.shape, dtype=self.dtype)
            u[0] = 1.0
            state.append(u)
        return state

    def _rhs(self, g, q0, adjoint=False):
        # Symmetrized block RHS: (q0, 5 * (-2/5) q0). Hybrid: the phi2 source is
        # confined to the phi2 subdomain (zero elsewhere), so phi2 stays exactly
        # zero outside it and the first row is pure diffusion there. The block
        # is symmetric and the source/flux weights coincide, so the adjoint
        # differs only in where that mask sits: the transpose of (masked
        # source, unmasked read-out) is (unmasked source, masked read-out).
        rhs = self.xp.empty((2,) + self.grid.shape, dtype=self.dtype)
        rhs[0] = q0
        rhs[1] = -2.0 * q0
        if self.hybrid_mask is not None and not adjoint:
            rhs[1] = rhs[1] * self.hybrid_mask
        return rhs

    def _phi(self, state_g, adjoint=False):
        if adjoint and self.hybrid_mask is not None:
            return state_g[0] - 2.0 * (self.hybrid_mask * state_g[1])
        return state_g[0] - 2.0 * state_g[1]


class SDP1EigenSolver(SP3EigenSolver):
    """Multigroup simplified double-P1 (SDP1) k-eigenvalue solver.

    The N=1 simplified double-PN approximation of Carreno et al., Ann. Nucl.
    Energy 207 (2024) 110675. Same two-moment block, cost, and interface as
    :class:`SP3EigenSolver` (SDP1 and SP3 have the identical number of degrees
    of freedom), differing only in the second-moment diffusion coefficient
    (see :class:`~garnet.operator.SP3GroupOperator`). Derived from a half-range
    (double-PN) angular expansion, it resolves discontinuous angular flux more
    faithfully than SP3, giving more accurate results across strongly
    heterogeneous media at equal cost.

    Vacuum faces always take the per-moment Robin (alpha = 1/2) term here: the
    coupled Marshak matrix is not symmetric in this two-moment basis, so it
    would cost the CG path this solver exists for. On a leaky core that is
    73 pcm low on Brantley-Larsen. ``SDPNEigenSolver`` of order 1 is the same
    SDP1 with the Marshak boundary by default (GMRES, about 5x the cost there).
    """

    _sp_variant = "sdp1"


def _peek_base_args(args, kwargs):
    """(grid, bc, active, mask_bc) as _PowerIterationSolver.__init__ will see
    them -- for subclasses that must make per-problem decisions before calling
    super().__init__. Falls back to the defaults on a bad call signature (the
    real error is then raised by super().__init__ itself)."""
    sig = inspect.signature(_PowerIterationSolver.__init__)
    try:
        bound = sig.bind_partial(None, *args, **kwargs).arguments
    except TypeError:
        bound = {}
    return (bound.get("grid"), bound.get("bc", BC_ZERO_FLUX),
            bound.get("active"), bound.get("mask_bc", BC_VACUUM))


class SDPNEigenSolver(_PowerIterationSolver):
    """Multigroup simplified double-PN (SDPN) k-eigenvalue solver, order N in
    {1, 2, 3}, in the diffusive U-form of Carreno et al., Ann. Nucl. Energy 207
    (2024) 110675 (see :class:`~garnet.operator.SDPNGroupOperator`).

    The group state is the M = N+1 even-moment vector U; the block reaction
    matrix is non-symmetric (the double-PN closure), so the within-group solve
    runs on CG in a symmetrizing basis whenever the tables and boundary
    conditions admit one (see ``symmetrize`` below) and on GMRES otherwise. Successive orders match
    the degrees of freedom of SP3/SP5/SP7 respectively and, for strongly
    heterogeneous media, converge toward the transport solution from fewer
    moments. Order 1 is equivalent to :class:`SDP1EigenSolver`, which is kept as
    a faster symmetric (CG) special case; use N = 2, 3 for the higher orders.
    """

    _order = 2
    _coeffs = None                 # None -> SDPN (operator default); _SPN_C -> SPN
    _g_coeffs = _SDPN_G            # Marshak boundary matrices for this family

    def __init__(self, *args, linear_solver: str | None = None,
                 marshak_vacuum: bool | None = None, symmetrize: bool | None = None,
                 spn_precondition: int | bool = 0,
                 anisotropic_scattering: bool = False, **kwargs):
        # anisotropic_scattering: as for SP3EigenSolver -- True builds every
        # moment slot from the P_l removals Sigma_l = Sigma_t - Sigma_s,l
        # (D_0 = 1/(3 Sigma_1), D_i = 1/((4i+3) Sigma_{2i+1}), the reactions
        # from Sigma_{2m}) instead of the isotropic model (material D,
        # Sigma_l = Sigma_t for l >= 2). Valid for SPN and SDPN alike: the
        # SymPy derivation keeps a separate Sigma_l per Legendre order and
        # both families' tables come out free of them
        # (test_sdpn_derivation.py::test_tables_hold_for_per_order_cross_sections).
        # The SDP3 congruence (auto-CG) path assumes one Sigma_t field for
        # every higher moment, so anisotropic SDP3 runs the plain form.
        self._anisotropic = bool(anisotropic_scattering)
        # marshak_vacuum: vacuum-face treatment. None (default) applies the
        # exact moment-coupled Marshak condition -n.D grad U = (g (x) I) U, the
        # boundary of Carreno et al. (2024), wherever it is available and has a
        # vacuum face to act on (spn._marshak_applies: Cartesian GroupOperator
        # grids without a hybrid mask), and the per-moment Robin (alpha = 1/2)
        # term elsewhere, or when symmetrize=True is requested (the coupled
        # term breaks the symmetrizing transforms). False selects per-moment
        # Robin everywhere, the default before 2026-10-30, kept for comparison:
        # it is 52-73 pcm low on the leaky Brantley-Larsen core and depends on
        # the moment variables it is applied to
        # (vv/validation/carreno2024-sdpn). True requires Marshak.
        # Marshak makes every SDPN block non-symmetric (GMRES), which costs
        # SDP2 its CG path (about 6x slower on Brantley-Larsen); the SPN
        # family's Marshak g is symmetric and keeps CG.
        #
        # symmetrize (default auto): put the block in a symmetric basis so
        # the within-group solve runs on CG. Auto turns on the *diagonal
        # similarity* whenever the tables admit one (SDP1/SDP2; works with
        # every boundary type except Marshak). SDP3 admits no diagonal
        # similarity, so auto falls back to the full symmetrizing *congruence*
        # (CongruentSDPNOperator) whenever this problem's boundaries allow it
        # -- every face (and the active-mask boundary, if any) reflective or
        # zero-flux, e.g. C5G7; vacuum-Robin faces are moment-dependent and
        # break the symmetry, so those problems keep the plain non-symmetric
        # form. The SPN family is symmetric as-is -- including its Marshak g
        # -- and takes CG without any transform. linear_solver=None resolves
        # to "cg" for a symmetric block and "gmres" otherwise: GMRES's
        # monotone true-residual stop gives the Anderson-accelerated outer loop
        # a smooth map, whereas BiCGStab's irregular error stalled it (default
        # SDP3 on vacuum-bounded BIBLIS: NOT converged after 2000 outers with
        # BiCGStab, 30 outers with GMRES). An explicit "bicgstab" still works
        # (the outer loop then tightens its inner tolerance a decade).
        #
        # spn_precondition: for the blocks that stay non-symmetric (SDP3 with
        # vacuum faces, any SDPN order with Marshak), precondition BiCGStab/
        # GMRES with `spn_precondition` Neumann (damped-Jacobi) sweeps of the
        # matched-order standard-SPN block -- the symmetric operator that
        # differs from SDPN only in the closure rows of the c tables (same
        # D_i, same boundary structure; with Marshak it carries SPN's own
        # symmetric g). The sweeps are a fixed linear operator, so both
        # BiCGStab and right-preconditioned GMRES remain valid. 0/False = off
        # (plain Jacobi, the default); True = 2 sweeps. The block's moment
        # coupling makes undamped Jacobi non-contractive (lambda_max(D^-1 A)
        # > 2), which made odd sweep counts indefinite (degree 1 was 10x
        # WORSE than plain Jacobi); the sweeps are now damped automatically
        # (see linalg.neumann_preconditioner), so every count helps. 1-3
        # sweeps cut the Krylov applies by 40-60% (Brantley-Larsen SDP3/vacuum
        # and SDP2/Marshak, GMRES: 568 -> 347/328/264) but each sweep costs one
        # block apply, so on CPU it is roughly break-even with Jacobi; it is
        # aimed at GPU runs, where applies are
        # streaming kernels and the saved iterations remove global reductions
        # (cf. the same trade-off for precond_degree / Neumann-PCG).
        # Meaningless on a path that already runs symmetric/CG (the companion
        # lives in the untransformed basis), so that combination raises.
        hybrid = kwargs.get("hybrid_mask") is not None
        grid, bc, active, mask_bc = _peek_base_args(args, kwargs)
        if marshak_vacuum is None:
            marshak_vacuum = symmetrize is not True and _marshak_applies(
                grid, bc, active, mask_bc, self._moment_op_cls, hybrid)
        self.marshak_vacuum = bool(marshak_vacuum)
        coeffs = self._coeffs if self._coeffs is not None else _SDPN_C
        r = _diag_similarity(coeffs[self._order])
        identity = r is not None and all(abs(x - 1.0) < 1e-12 for x in r)
        # The symmetrizing congruence (SDP3 CG path) mixes the moments over the
        # whole domain, so it cannot carry a per-moment hybrid mask; the plain
        # non-symmetric block can. Diagonal-similarity symmetrization (SDP1/SDP2)
        # keeps the moments separable and stays compatible.
        if symmetrize is None:
            if r is not None:
                symmetrize = not identity and not self.marshak_vacuum
            elif hybrid:
                symmetrize = False
            else:
                symmetrize = (not self.marshak_vacuum and not self._anisotropic
                              and _congruence_available(self._order, grid, bc,
                                                        active, mask_bc,
                                                        coeffs=self._coeffs))
        if symmetrize and r is None and self._anisotropic:
            raise ValueError("the symmetrizing-congruence path assumes one "
                             "Sigma_t for every higher moment; anisotropic "
                             "scattering needs symmetrize=False")
        if hybrid and symmetrize and r is None:
            raise ValueError("hybrid_mask cannot use the symmetrizing-congruence "
                             "path (it mixes moments across the whole domain); "
                             "pass symmetrize=False for a hybrid SDP3 solve")
        self._symmetrize = bool(symmetrize)
        self._diag_sym = r is not None                # similarity vs congruence
        if self._symmetrize and self.marshak_vacuum:
            raise ValueError("symmetrize is incompatible with marshak_vacuum")
        symmetric = identity or self._symmetrize
        self._spn_precond = 2 if spn_precondition is True else int(spn_precondition)
        if self._spn_precond < 0:
            raise ValueError("spn_precondition must be a non-negative sweep count")
        if self._spn_precond and symmetric:
            raise ValueError("spn_precondition applies only to the "
                             "non-symmetric SDPN path; this block is "
                             "symmetric(-ized) and already runs CG")
        if linear_solver is None:
            linear_solver = "cg" if symmetric else "gmres"
        super().__init__(*args, linear_solver=linear_solver, **kwargs)
        if self._spn_precond:
            self.preconds = [neumann_preconditioner(op.apply, op.inv_diag,
                                                    self._spn_precond)
                             for op in self._precond_ops]
        # Adjoint solve of a non-symmetric block runs on its algebraic
        # transpose, so the Neumann preconditioner must sweep the transpose
        # too (the Jacobi diagonal is shared). The SPN companion is symmetric,
        # hence equally close to the SDPN block and to its transpose: reuse it.
        self._adjoint_preconds = None
        if (not all(op.symmetric for op in self.ops)
                and getattr(self, "mesh_discretization", None) != "corrected"):
            self._adjoint_preconds = (self.preconds if self._spn_precond else [
                neumann_preconditioner(op.apply_transpose, op.inv_diag,
                                       self._precond_degree)
                for op in self.ops])

    def _linear_components(self, g, adjoint):
        if adjoint and not self.ops[g].symmetric:
            return self.ops[g].apply_transpose, self._adjoint_preconds[g]
        return super()._linear_components(g, adjoint)

    def _build_operators(self, grid, diffusion, sigma_t, removal, bc):
        if not self.symmetric_operator:
            raise ValueError("symmetric_operator=False is diffusion-only")
        if self._symmetrize and not self._diag_sym:
            self.ops = [CongruentSDPNOperator(
                self.xp, grid, diffusion[g], sigma_t[g], removal[g],
                order=self._order, bc=bc, active=self.active,
                mask_bc=self.mask_bc, op_cls=self._moment_op_cls,
                coeffs=self._coeffs) for g in range(self.n_groups)]
            return
        bg = self._g_coeffs[self._order] if self.marshak_vacuum else None
        diffusion, sig_m = self._spn_moment_data(diffusion)
        self.ops = [SDPNGroupOperator(self.xp, grid, diffusion[g], sigma_t[g],
                                      removal[g], order=self._order, bc=bc,
                                      active=self.active, mask_bc=self.mask_bc,
                                      op_cls=self._moment_op_cls,
                                      coeffs=self._coeffs, boundary_g=bg,
                                      symmetrize=self._symmetrize,
                                      hybrid_mask=self.hybrid_mask,
                                      hybrid_confine=self.hybrid_confine,
                                      sigma_moments=sig_m[g])
                    for g in range(self.n_groups)]
        if self._spn_precond:
            # Matched-order standard-SPN companion blocks (symmetric tables,
            # same D_i and boundary treatment) for the Neumann preconditioner.
            bg_spn = _SPN_G[self._order] if self.marshak_vacuum else None
            self._precond_ops = [SDPNGroupOperator(
                self.xp, grid, diffusion[g], sigma_t[g], removal[g],
                order=self._order, bc=bc, active=self.active,
                mask_bc=self.mask_bc, op_cls=self._moment_op_cls,
                coeffs=_SPN_C, boundary_g=bg_spn,
                hybrid_mask=self.hybrid_mask,
                hybrid_confine=self.hybrid_confine, sigma_moments=sig_m[g])
                for g in range(self.n_groups)]

    def _spn_moment_data(self, diffusion):
        """(D_0 per group, {l: Sigma_l} per group) -- (diffusion, None) in the
        isotropic data model, else D_0 = 1/(3 Sigma_1) and the P_l removals
        l = 2 .. 2N+1 of :meth:`Fields.sigma_moment`."""
        G = self.n_groups
        if not self._anisotropic:
            return diffusion, [None] * G
        f = self.fields
        orders = range(2, 2 * (self._order + 1))
        tables = {l: f.sigma_moment(l) for l in orders}
        s1 = f.sigma_moment(1)
        return ([1.0 / (3.0 * s1[g]) for g in range(G)],
                [{l: tables[l][g] for l in orders} for g in range(G)])

    # Spatial stencil for each moment (overridden by the triangular solver).
    _moment_op_cls = None

    def _initial_state(self):
        M = self._order + 1
        state = []
        for _ in range(self.n_groups):
            u = self.xp.zeros((M,) + self.grid.shape, dtype=self.dtype)
            u[0] = 1.0
            state.append(u)
        return state

    def _moment_weights(self, g, adjoint):
        """(source weights, flux read-out weights) of group g's block.

        Group coupling enters the block as the rank-one map src (x) phi0; its
        transpose is phi0 (x) src, so the adjoint swaps the two. For SDPN they
        genuinely differ (SDP2: src = c1[:, 0], phi0 = c1[0, :]).
        """
        op = self.ops[g]
        if adjoint:
            return op.phi0_weights, op.src_weights
        return op.src_weights, op.phi0_weights

    def _rhs(self, g, q0, adjoint=False):
        # Isotropic source (fission/k + in-scatter into phi0) distributed over
        # the moment rows by the first column of c^(1).
        w, _ = self._moment_weights(g, adjoint)
        M = self._order + 1
        rhs = self.xp.empty((M,) + self.grid.shape, dtype=self.dtype)
        for i in range(M):
            rhs[i] = w[i] * q0
            # Hybrid: confine the higher-moment source to the subdomain so those
            # moments stay exactly zero (pure diffusion) outside it. The
            # adjoint carries this mask on the read-out instead (transpose).
            if i > 0 and self.hybrid_mask is not None and not adjoint:
                rhs[i] = rhs[i] * self.hybrid_mask
        return rhs

    def _phi(self, state_g, adjoint=False):
        _, w = self._moment_weights(0, adjoint)
        phi = w[0] * state_g[0]
        for j in range(1, len(w)):
            if w[j] != 0.0:
                u = state_g[j]
                if adjoint and self.hybrid_mask is not None:
                    u = self.hybrid_mask * u
                phi = phi + w[j] * u
        return phi


class SDP2EigenSolver(SDPNEigenSolver):
    """Simplified double-P2 (SDP2) k-eigenvalue solver -- 3-moment block, the
    degrees of freedom of SP5. See :class:`SDPNEigenSolver`."""

    _order = 2


class SDP3EigenSolver(SDPNEigenSolver):
    """Simplified double-P3 (SDP3) k-eigenvalue solver -- 4-moment block, the
    degrees of freedom of SP7. See :class:`SDPNEigenSolver`."""

    _order = 3


class SPNEigenSolver(SDPNEigenSolver):
    """Standard simplified-PN (SPN) k-eigenvalue solver in the unified U-form,
    order N in {1, 2, 3} = SP3/SP5/SP7 (SP3 here reproduces the dedicated
    symmetric :class:`SP3EigenSolver`). Same block machinery as
    :class:`SDPNEigenSolver` with the standard SPN coefficient matrices, so SP5
    and SP7 -- which garnet otherwise lacks -- come for free and enable the
    matched-DoF SPN-vs-SDPN comparison of Carreno et al. (2024): SP3/SDP1,
    SP5/SDP2, SP7/SDP3."""

    _coeffs = _SPN_C
    _g_coeffs = _SPN_G


class SP1EigenSolver(SPNEigenSolver):
    """Standard SP1 k-eigenvalue solver (1-moment block) -- the P1/diffusion
    equation run through the general U-form machinery, so it must reproduce
    :class:`DiffusionEigenSolver` exactly (same D = 1/(3 Sigma_1), removal and
    boundary law; with marshak_vacuum=True the coupled condition degenerates
    to the same alpha = 1/2 Robin term). Exists as the order-0 member of the
    SPN family for like-for-like hierarchy comparisons and as an end-to-end
    consistency check of the block machinery."""

    _order = 0


class SP5EigenSolver(SPNEigenSolver):
    """Standard SP5 k-eigenvalue solver (3-moment block)."""

    _order = 2


class SP7EigenSolver(SPNEigenSolver):
    """Standard SP7 k-eigenvalue solver (4-moment block)."""

    _order = 3


class _MeshSolverMixin:
    """Mesh setup and explicit capability gates for the shared drivers."""

    def __init__(self, mesh, materials, cell_material=None, *,
                 boundary_conditions=None, bc=None, material_map=None, **kwargs):
        self.mesh_discretization = kwargs.pop("mesh_discretization", "tpfa")
        self.mesh_preconditioner_model = kwargs.pop("mesh_preconditioner", None)
        if self.mesh_discretization == "tpfa" and self.mesh_preconditioner_model is not None:
            raise ValueError("mesh_preconditioner is only available for corrected meshes")
        if self.mesh_discretization == "corrected":
            self.mesh_preconditioner_model = self.mesh_preconditioner_model or "tpfa_ilu"
            if self.mesh_preconditioner_model not in ("tpfa_ilu", "corrected_ilu", "corrected_block_ilu", "tpfa_neumann"):
                raise ValueError("mesh_preconditioner must be 'tpfa_ilu', 'corrected_ilu', 'corrected_block_ilu', or 'tpfa_neumann'")
            if self.mesh_preconditioner_model == "corrected_block_ilu" and (
                    not isinstance(self, SDPNEigenSolver) or self._order != 1):
                raise ValueError("corrected_block_ilu supports only order-1 mesh SP3/SDP1")
        if self.mesh_discretization not in ("tpfa", "corrected"):
            raise ValueError("mesh_discretization must be 'tpfa' or 'corrected'")
        if self.mesh_discretization == "corrected":
            if kwargs.get("linear_solver") is None:
                kwargs["linear_solver"] = "gmres"
            if kwargs.get("symmetrize"):
                raise ValueError("corrected mesh operators cannot be symmetrized")
            if isinstance(self, SDPNEigenSolver):
                kwargs["symmetrize"] = False
            if kwargs.get("moment_df_model") is not None:
                raise ValueError("corrected mesh discontinuity factors are unsupported")
        face_df = kwargs.pop("face_df", None)
        boundary_df = kwargs.pop("boundary_df", None)
        if (face_df is not None or boundary_df is not None) and not isinstance(self, DiffusionEigenSolver):
            raise ValueError("ambiguous scalar face_df/boundary_df on a mesh moment solver (scalar DF is diffusion-only); use moment_df_model='common_trace' and moment factors")
        model = kwargs.pop("moment_df_model", None)
        moment_face_df = kwargs.pop("moment_face_df", None)
        moment_boundary_df = kwargs.pop("moment_boundary_df", None)
        if model is None and (moment_face_df is not None or moment_boundary_df is not None):
            raise ValueError("moment factors require moment_df_model='common_trace'")
        if model is not None and (model != "common_trace" or
                                  not isinstance(self, SDPNEigenSolver) or self._order != 1):
            raise ValueError("moment_df_model supports only 'common_trace' on order-1 mesh SP3/SDP1")
        self.moment_df_model = model
        if kwargs.get("active") is not None or kwargs.get("hybrid_mask") is not None or kwargs.get("hybrid_confine", False):
            raise ValueError("mesh active/hybrid masks are unsupported; classify exposed faces explicitly")
        if kwargs.pop("df", None) is not None or kwargs.pop("bcf", None) is not None:
            raise ValueError("mesh moment discontinuity factors are unsupported (DF-off only)")
        if kwargs.get("spn_precondition", 0):
            raise ValueError("mesh SPN companion preconditioning is not yet verified")
        if boundary_conditions is not None and bc is not None:
            raise ValueError("pass boundary_conditions or bc, not both")
        specs = boundary_conditions if boundary_conditions is not None else bc
        # A MeshGrid keeps its own non-orthogonal correction setting; a bare
        # Mesh gets the correction, as UnstructuredDiffusionSolver (the plain
        # two-point scheme is inconsistent on a skewed mesh: -1813 pcm on a
        # jittered triangulation). The moment solvers then refuse a skewed
        # bare Mesh below; MeshGrid(..., nonorthogonal_correction=False) is the
        # explicit opt-in to the plain scheme.
        if isinstance(mesh, MeshGrid):
            grid = (mesh if specs is None else
                    MeshGrid(mesh.mesh, specs, mesh.nonorthogonal_correction))
        elif isinstance(mesh, Mesh):
            grid = MeshGrid(mesh, "vacuum" if specs is None else specs,
                            nonorthogonal_correction=self.mesh_discretization != "corrected")
        else:
            raise TypeError("mesh solver expects a Mesh or MeshGrid")
        if (grid.nonorthogonal and self.mesh_discretization == "tpfa"
                and not isinstance(self, DiffusionEigenSolver)):
            raise ValueError("the mesh is non-orthogonal and the implicit non-orthogonal "
                             "correction is diffusion-only; use "
                             "MeshGrid(..., nonorthogonal_correction=False) or "
                             "mesh_discretization='corrected' for mesh moment solvers")
        if model is not None:
            from .mesh import _mesh_df
            if any(spec not in ("reflective", "zero-flux", "vacuum")
                   for spec in grid.boundary_conditions):
                raise ValueError("common_trace supports only reflective, zero-flux, or coupled Marshak vacuum boundaries")
            if "vacuum" in grid.boundary_conditions and not kwargs.get("marshak_vacuum", False):
                raise ValueError("common_trace vacuum requires marshak_vacuum=True")
            G = materials.n_groups if isinstance(materials, Material) else materials[0].n_groups
            self.moment_face_df = _mesh_df(moment_face_df, (G, len(grid.mesh.faces), 2), "moment_face_df")
            self.moment_boundary_df = _mesh_df(moment_boundary_df, (G, len(grid.mesh.bfaces)), "moment_boundary_df")
            unequal = np.any(self.moment_face_df[..., 0] != self.moment_face_df[..., 1])
            if unequal and kwargs.get("linear_solver") is None:
                kwargs["linear_solver"] = "bicgstab"
        if cell_material is not None and material_map is not None:
            raise ValueError("pass cell_material or material_map, not both")
        mapping = cell_material if cell_material is not None else material_map
        if mapping is not None:
            mapping = np.asarray(mapping)
            if mapping.size != grid.n_cells:
                raise ValueError("cell_material must have one entry per mesh cell")
            mapping = mapping.reshape(grid.shape)
        if isinstance(self, SDPNEigenSolver):
            coeffs = self._coeffs if self._coeffs is not None else _SDPN_C
            if self._order not in coeffs:
                raise ValueError(f"order must be one of {sorted(coeffs)}")
            if kwargs.get("symmetrize") and _diag_similarity(coeffs[self._order]) is None:
                raise ValueError("mesh symmetrizing congruence lacks integrated reaction/source weighting")
        super().__init__(grid, materials, material_map=mapping,
                         bc=grid.boundary_conditions, **kwargs)
        if self._linsolve is pcg and any(not op.symmetric for op in self.ops):
            raise ValueError("CG cannot solve a nonsymmetric mesh operator (unequal face factors "
                             "or the non-orthogonal correction); use linear_solver='gmres' "
                             "or 'bicgstab'")

        if self.mesh_discretization == "corrected":
            if self.mesh_preconditioner_model == "tpfa_ilu":
                from .mesh_preconditioner import build_tpfa_ilu
                self.preconds = [build_tpfa_ilu(op._tpfa, self.xp) for op in self.ops]
            elif self.mesh_preconditioner_model == "corrected_ilu":
                from .mesh_preconditioner import build_corrected_ilu
                self.preconds = [build_corrected_ilu(op.host_matrix, op.diag.shape, self.xp)
                                 for op in self.ops]
            elif self.mesh_preconditioner_model == "corrected_block_ilu":
                from .mesh_preconditioner import build_corrected_block_ilu
                self.preconds = [build_corrected_block_ilu(op.host_matrix, op.diag.shape, self.xp)
                                 for op in self.ops]
                for group, precondition in enumerate(self.preconds):
                    precondition.group = group
            else:
                self.preconds = [neumann_preconditioner(op.tpfa_apply, op.tpfa_inv_diag,
                                                        2) for op in self.ops]

    def _build_operators(self, grid, diffusion, sigma_t, removal, bc):
        if self.mesh_discretization == "corrected":
            from .corrected_mesh_moments import CorrectedMeshMomentOperator
            self.ops = [CorrectedMeshMomentOperator(
                self.xp, grid, diffusion[g], sigma_t[g], removal[g],
                order=self._order, bc=bc, coeffs=self._coeffs,
                boundary_g=(self._g_coeffs[self._order] if self.marshak_vacuum else None))
                for g in range(self.n_groups)]
            return
        if self.moment_df_model is None:
            return super()._build_operators(grid, diffusion, sigma_t, removal, bc)
        if not self.symmetric_operator:
            raise ValueError("symmetric_operator=False is diffusion-only")
        bg = self._g_coeffs[self._order] if self.marshak_vacuum else None
        self.ops = [SDPNGroupOperator(
            self.xp, grid, diffusion[g], sigma_t[g], removal[g],
            order=self._order, bc=bc, op_cls=self._moment_op_cls,
            coeffs=self._coeffs, boundary_g=bg, symmetrize=self._symmetrize,
            moment_df_model=self.moment_df_model,
            moment_face_df=self.moment_face_df[g],
            moment_boundary_df=self.moment_boundary_df[g])
            for g in range(self.n_groups)]


class MeshDiffusionEigenSolver(_MeshSolverMixin, DiffusionEigenSolver):
    """Integrated mesh diffusion; flux shape is ``(G, n_cells)``.

    The mesh runs in the structured-solver framework: material maps, per-cell
    blends (``mix_material``, ``mix_weight``: linear cross sections, harmonic
    D), ``xs_update``, and the initial state of
    :class:`garnet.transient.TransientSolver` (with
    ``group_operator=MeshGroupOperator``).

    ``face_df`` has shape ``(G,n_interior_faces,2)`` in face i/j order;
    ``boundary_df`` has shape ``(G,n_boundary_faces)``. Both default to ones.
    Factors are finite and positive. Unequal face factors, or the
    non-orthogonal correction, make the operator nonsymmetric; the default
    linear solver is then GMRES, otherwise CG.
    ``bcf`` (G, n_cells) multiplies the Robin coefficient of every boundary
    face by its owner cell's value (the boundary factors of
    :func:`garnet.sph.sph_bcf_correct`); it and ``boundary_df`` multiply.

    A bare :class:`~garnet.mesh.Mesh` gets the non-orthogonal correction, as
    :class:`~garnet.mesh.UnstructuredDiffusionSolver`; a
    :class:`~garnet.mesh.MeshGrid` keeps its own setting
    (``nonorthogonal_correction=False`` is the plain two-point scheme). On a
    non-orthogonal mesh the implicit correction makes the operator
    nonsymmetric, and the default linear solver is GMRES. The adjoint solves with
    the exact transpose of every nonsymmetric operator. For steady solves
    :class:`~garnet.mesh.UnstructuredDiffusionSolver` is the faster path
    (lagged correction, CG).
    """

    def __init__(self, mesh, materials, cell_material=None, *, face_df=None,
                 boundary_df=None, linear_solver=None, bcf=None, **kwargs):
        from .mesh import _mesh_df
        raw_mesh = mesh.mesh if isinstance(mesh, MeshGrid) else mesh
        if not isinstance(raw_mesh, Mesh):
            raise TypeError("mesh solver expects a Mesh or MeshGrid")
        G = materials.n_groups if isinstance(materials, Material) else materials[0].n_groups
        self.face_df = _mesh_df(face_df, (G, len(raw_mesh.faces), 2), "face_df")
        self.boundary_df = _mesh_df(boundary_df, (G, len(raw_mesh.bfaces)), "boundary_df")
        if bcf is not None:
            if kwargs.get("mesh_discretization", "tpfa") != "tpfa":
                raise ValueError("bcf is supported only by the TPFA mesh discretization")
            bcf = np.asarray(asnumpy(bcf), dtype=float)
            if bcf.shape != (G, raw_mesh.n_cells):
                raise ValueError(f"bcf must be (G, n_cells) = {(G, raw_mesh.n_cells)}, "
                                 f"got {np.shape(bcf)}")
            if np.any(bcf < 0) or not np.all(np.isfinite(bcf)):
                raise ValueError("bcf must be finite and non-negative")
        self.bcf = bcf
        if not isinstance(mesh, MeshGrid):
            # a bare Mesh: the corrected grid now (the default solver depends
            # on whether it is non-orthogonal), with the boundary given
            specs, bc_given = kwargs.pop("boundary_conditions", None), kwargs.pop("bc", None)
            if specs is not None and bc_given is not None:
                raise ValueError("pass boundary_conditions or bc, not both")
            specs = specs if specs is not None else bc_given
            mesh = MeshGrid(raw_mesh, "vacuum" if specs is None else specs,
                            nonorthogonal_correction=kwargs.get("mesh_discretization", "tpfa") != "corrected")
        nonsymmetric = (bool(np.any(self.face_df[..., 0] != self.face_df[..., 1]))
                        or mesh.nonorthogonal)
        if linear_solver is None:
            # GMRES for a nonsymmetric operator: BiCGSTAB stalled the
            # Anderson outer loop on the SDP_N path (SDP3, BIBLIS)
            linear_solver = ("gmres" if nonsymmetric or kwargs.get("mesh_discretization") == "corrected"
                             else "cg")
        if nonsymmetric and get_linear_solver(linear_solver) is pcg:
            raise ValueError("CG cannot solve a nonsymmetric mesh diffusion operator (unequal face "
                             "factors or the non-orthogonal correction); use gmres or bicgstab")
        super().__init__(mesh, materials, cell_material, linear_solver=linear_solver, **kwargs)
        # TPFA adjoints solve the exact algebraic transpose. The volume weights
        # are cell-diagonal and commute with the cell-local fission and
        # scattering blocks, so the transposed source needs no extra weight.
        self._mesh_adjoint_verified = self.mesh_discretization == "tpfa"

    def _build_operators(self, grid, diffusion, sigma_t, removal, bc):
        if self.mesh_discretization == "corrected":
            from .corrected_mesh import CorrectedMeshGroupOperator
            self.ops = [CorrectedMeshGroupOperator(
                self.xp, grid, diffusion[g], removal[g], bc=bc,
                symmetric=self.symmetric_operator,
                face_df=self.face_df[g], boundary_df=self.boundary_df[g])
                for g in range(self.n_groups)]
            return
        bcf = self.bcf
        self._transpose_preconds = None
        self.ops = [MeshGroupOperator(self.xp, grid, diffusion[g], removal[g], bc=bc,
                                      symmetric=self.symmetric_operator,
                                      face_df=self.face_df[g], boundary_df=self.boundary_df[g],
                                      bcf=None if bcf is None else bcf[g])
                    for g in range(self.n_groups)]

    def _linear_components(self, g, adjoint):
        op = self.ops[g]
        if adjoint and self.mesh_discretization == "tpfa" and not op.symmetric:
            if getattr(self, "_transpose_preconds", None) is None:
                self._transpose_preconds = [neumann_preconditioner(
                    o.apply_transpose, o.inv_diag, self._precond_degree) for o in self.ops]
            return op.apply_transpose, self._transpose_preconds[g]
        return super()._linear_components(g, adjoint)


class MeshSDPNEigenSolver(_MeshSolverMixin, SDPNEigenSolver):
    """General integrated mesh SDPN using the existing coefficient tables.

    ``order=1`` is SDP1, ``order=2`` SDP2 and ``order=3`` SDP3. The last
    supports only the plain nonsymmetric path. Coupled Marshak vacuum is
    selected by ``marshak_vacuum=True``; default scalar Robin is also available.

    Order 1 accepts opt-in ``moment_df_model='common_trace'`` with finite
    positive ``moment_face_df`` of shape ``(G,n_interior_faces,2)`` and
    ``moment_boundary_df`` of shape ``(G,n_boundary_faces)`` (default ones).
    One scalar factor corrects every stored moment trace. Unequal face sides
    select BiCGSTAB by default and reject CG. This generic algebraic
    closure does not qualify Serpent scalar DFs as SP3 EPDFs or SDP1 factors.
    Vacuum requires coupled Marshak; reflective and zero-flux are supported.
    Numeric Robin boundaries are excluded from this opt-in closure.
    """

    _moment_op_cls = MeshGroupOperator

    def __init__(self, *args, order=1, **kwargs):
        self._order = order
        super().__init__(*args, **kwargs)


class MeshSPNEigenSolver(MeshSDPNEigenSolver):
    """General integrated mesh SPN: order 0/1/2/3 gives SP1/SP3/SP5/SP7."""

    _coeffs = _SPN_C
    _g_coeffs = _SPN_G


class MeshSP1EigenSolver(MeshSPNEigenSolver):
    """One-moment mesh SP1, equivalent to integrated mesh diffusion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, order=0, **kwargs)


class MeshSP3EigenSolver(MeshSPNEigenSolver):
    """Mesh SP3 through the general order-1 SPN block (coupled Marshak ready)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, order=1, **kwargs)


class MeshSDP1EigenSolver(MeshSDPNEigenSolver):
    """Mesh SDP1 through the general order-1 SDPN block."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, order=1, **kwargs)
