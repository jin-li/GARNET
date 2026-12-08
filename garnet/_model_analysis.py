"""Analysis workflows on model results (model-API overhaul P3).

Thin wrappers: each takes a model or a :class:`~garnet.model.ReactorResult`,
builds the arrays or solvers the low-level function needs from it, and calls
that function unchanged. The solvers are rebuilt from the model (cheap next
to a solve) rather than kept, except where the low-level function reads the
state of the solve itself (S_N effective kinetics: ``keep_solver=True``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


# ------------------------------------------------------------------ results
@dataclass(frozen=True)
class ReactivityWorth:
    """Reactivity of a perturbation, in pcm.

    first_order_pcm : first-order perturbation theory, <phi*, (dF/k - dA) phi>
                      / <phi*, F' phi> (:func:`garnet.perturbation.first_order_reactivity`).
    exact_pcm       : 1/k - 1/k' from two eigenvalue solves, or ``None`` when
                      not asked for (``exact=False``).
    """

    first_order_pcm: float
    exact_pcm: float | None = None


@dataclass(frozen=True)
class Homogenized:
    """Flux-volume weighted region constants of a solved reactor.

    materials     : one homogenized :class:`~garnet.Material` per region.
    region_flux   : (R, G) volume-average scalar flux per region.
    region_volume : (R,) volume per region.
    """

    materials: list
    region_flux: np.ndarray
    region_volume: np.ndarray


@dataclass(frozen=True)
class DrumWorth:
    """k and worth of a drum-angle sweep; worth relative to the first angle."""

    angles: np.ndarray
    k_eff: np.ndarray
    worth_pcm: np.ndarray


@dataclass(frozen=True)
class CriticalAngle:
    """Drum angle at which k equals the target, and the k found there."""

    angle_deg: float
    k_eff: float
    evaluations: int


# ------------------------------------------------------------------ helpers
def _device_of(raw):
    flux = raw.flux[0] if isinstance(raw.flux, (list, tuple)) else raw.flux
    return "cpu" if isinstance(flux, np.ndarray) else "gpu"


def _check_pair(forward, adjoint, model):
    from .model import ReactorResult
    for name, result, want_adjoint in (("forward", forward, False), ("adjoint", adjoint, True)):
        if not isinstance(result, ReactorResult):
            raise TypeError(f"{name} must be a result of this model's steady()")
        if result.model is not model:
            raise ValueError(f"{name} was solved on a different model")
        if bool(result.adjoint) != want_adjoint:
            raise ValueError(f"{name} must be a{'n adjoint' if want_adjoint else ' forward'} solve")
    if forward.method != adjoint.method:
        raise ValueError(f"forward ({forward.method}) and adjoint ({adjoint.method}) "
                         "use different methods")


def _boundary_key(model):
    """Everything that fixes the boundary of a model's problem."""
    from .stencil import normalize_bc
    if hasattr(model, "mask_bc"):                       # TriReactor
        return (normalize_bc(model.bc), model.mask_bc, model.active.tobytes())
    return normalize_bc(model._full_bc())


def _same_problem_shape(model, other):
    if type(other) is not type(model):
        raise TypeError(f"the perturbed model must be a {type(model).__name__}")
    if other.grid != model.grid:
        raise ValueError("the perturbed model must be on the same grid")
    if _boundary_key(model) != _boundary_key(other):
        raise ValueError("the perturbed model must keep the boundary conditions")


# ------------------------------------------------------------------ P3 calls
def reactivity_worth(model, perturbed, forward=None, adjoint=None, exact=False,
                     device="auto", tol_k=1e-8, tol_source=1e-7):
    from .perturbation import first_order_reactivity
    _same_problem_shape(model, perturbed)
    if forward is None:
        forward = model.steady(device=device, tol_k=tol_k, tol_source=tol_source)
    if adjoint is None:
        adjoint = model.steady(device=device, adjoint=True, tol_k=tol_k, tol_source=tol_source)
    _check_pair(forward, adjoint, model)
    if forward.method != "diffusion":
        raise NotImplementedError("first-order perturbation theory is implemented for "
                                  f"diffusion, not {forward.method!r}")
    dev = _device_of(forward.raw)
    reference = model._eigen_solver("diffusion", dev)
    changed = perturbed._eigen_solver("diffusion", dev)
    rho = first_order_reactivity(reference, forward.raw, adjoint.raw, changed)
    exact_pcm = None
    if exact:
        k_new = perturbed.steady(device=device, tol_k=tol_k, tol_source=tol_source).k_eff
        exact_pcm = (1.0 / forward.k_eff - 1.0 / k_new) * 1e5
    return ReactivityWorth(float(rho) * 1e5, exact_pcm)


def effective_kinetics(forward, adjoint, kinetics=None):
    from .quasistatic import project_effective_kinetics
    model = forward.model
    _check_pair(forward, adjoint, model)
    kinetics = model.kinetics if kinetics is None else kinetics
    if kinetics is None:
        raise ValueError("no kinetics: set_kinetics() on the model or pass kinetics=")
    if forward.method == "sn":
        from .tri_sn import TriSNTransportSolver, sn_effective_kinetics
        if forward.solver is None or adjoint.solver is None:
            raise ValueError("S_N effective kinetics reads the angular moments of both "
                             "solves: run them with steady(..., keep_solver=True)")
        if not isinstance(forward.solver, TriSNTransportSolver):
            raise NotImplementedError("S_N effective kinetics needs the triangular engine")
        return sn_effective_kinetics(forward.solver, forward.raw, adjoint.solver, adjoint.raw,
                                     kinetics)
    if forward.method != "diffusion":
        raise NotImplementedError(f"effective kinetics for {forward.method!r} is not "
                                  "implemented (diffusion and triangular S_N are)")
    if not hasattr(model, "_eigen_solver"):
        raise NotImplementedError(f"{type(model).__name__} has no effective kinetics")
    solver = model._eigen_solver("diffusion", _device_of(forward.raw))
    return project_effective_kinetics(solver, forward.raw, adjoint.raw, kinetics)


def _raster_of(result):
    raster = getattr(result.model, "raster", None)
    if raster is None:
        raise ValueError("pin powers need the raster of a HexLattice/benchmark reactor; "
                         "this model has none")
    return raster


def pin_powers(result, sites, pin_centres, form, pin_kind=None, layer=None):
    from .pin_power import reconstruct_pin_powers
    return reconstruct_pin_powers(
        _raster_of(result), result.flux, list(result._materials), result._material_map,
        np.asarray(sites, float), np.asarray(pin_centres, float), np.asarray(form, float),
        pin_kind=pin_kind, mix_material=result._mix_material, mix_weight=result._mix_weight,
        active=result._active, layer=layer)


def power_at(result, points, layer=None):
    from .pin_power import sample_power_shape
    return sample_power_shape(
        _raster_of(result), result.flux, list(result._materials), result._material_map,
        np.asarray(points, float), mix_material=result._mix_material,
        mix_weight=result._mix_weight, active=result._active, layer=layer)


def _region_cells(result, regions):
    """Active-cell views: (flux (G, n), map (n,), volumes (n,), mix pair, regions (n,))."""
    shape = result.flux.shape[1:]
    regions = np.asarray(regions)
    if regions.size != int(np.prod(shape)) or not np.issubdtype(regions.dtype, np.integer):
        raise ValueError(f"regions must be an integer map with one entry per cell {shape}")
    act = result._active.reshape(-1)
    regions = regions.reshape(-1)[act]
    if regions.min() < 0:
        raise ValueError("every active cell needs a region index >= 0")
    present = np.unique(regions)
    if present.size != regions.max() + 1:
        missing = sorted(set(range(int(regions.max()) + 1)) - set(present.tolist()))
        raise ValueError(f"regions {missing} have no active cell")
    flux = result.flux.reshape(result.n_groups, -1)[:, act]
    mmap = np.asarray(result._material_map).reshape(-1)[act]
    vol = result.cell_volumes.reshape(-1)[act]
    mix = (None, None) if result._mix_material is None else (
        np.asarray(result._mix_material).reshape(-1)[act],
        np.asarray(result._mix_weight).reshape(-1)[act])
    return flux, mmap, vol, mix, regions


def homogenize(result, regions):
    from .sph import flux_weighted_homogenize
    flux, mmap, vol, (mix, weight), reg = _region_cells(result, regions)
    mats, rflux, rvol = flux_weighted_homogenize(
        flux, list(result._materials), mmap, reg, cell_volume=vol,
        mix_material=mix, mix_weight=weight,
        mix_region_map=None if mix is None else reg)
    return Homogenized(list(mats), np.asarray(rflux), np.asarray(rvol))


def region_flux(result, regions):
    from .sph import region_average
    flux, _, vol, _, reg = _region_cells(result, regions)
    return np.asarray(region_average(flux, reg, cell_volume=vol))


def sph(coarse, reference, reference_regions, method="diffusion", device="auto",
        tol_k=1e-9, tol_source=1e-8, **options):
    """SPH factors that make ``coarse`` reproduce ``reference``'s region rates.

    The coarse model holds one material per region, region i being the cells
    of material i (its material map is the region map); the reference result
    is collapsed onto ``reference_regions`` (same numbering).
    """
    from .sph import sph_correct
    hom = reference.homogenize(reference_regions)
    count = len(hom.materials)
    if len(coarse.materials) != count:
        raise ValueError(f"the coarse model has {len(coarse.materials)} materials, the "
                         f"reference regions {count}: one coarse material per region")
    regions = np.asarray(coarse.material_map).reshape(coarse.grid.shape)

    def solve(materials):
        r = coarse.with_materials(list(materials)).steady(method, device, tol_k=tol_k,
                                                          tol_source=tol_source)
        return region_flux(r, regions), r.k_eff

    out = sph_correct(hom.materials, None, hom.region_flux, solve,
                      region_volume=hom.region_volume, **options)
    out.model = coarse.with_materials(list(out.corrected_materials))
    return out


def noise_source(model, source):
    """A NoiseSource on the grid from a NoiseSource or {material name: NoiseSource}."""
    from .noise import NoiseSource
    if isinstance(source, NoiseSource):
        return source
    if not isinstance(source, Mapping):
        raise TypeError("source must be a NoiseSource or {material name: NoiseSource}")
    names = [m.name for m in model.materials]
    cells = np.asarray(model._noise_map()).reshape(model.grid.shape)
    groups = model.n_groups
    total = dict(d_sigma_a=[None] * groups, d_nu_sigma_f=[None] * groups,
                 d_sigma_s=[[None] * groups for _ in range(groups)])
    for name, part in source.items():
        if name not in names:
            raise ValueError(f"noise source names no material: {name!r}; materials: {names}")
        if not isinstance(part, NoiseSource):
            raise TypeError(f"source[{name!r}] must be a NoiseSource")
        where = (cells == names.index(name)).astype(float)
        if not where.any():
            raise ValueError(f"material {name!r} fills no cell")

        def add(acc, value):
            if value is None:
                return acc
            if np.ndim(value) != 0:
                raise ValueError("per-material noise sources take scalar entries; "
                                 "pass a grid-shaped NoiseSource for spatial detail")
            field = complex(value) * where
            return field if acc is None else acc + field

        for key in ("d_sigma_a", "d_nu_sigma_f"):
            values = getattr(part, key)
            if values is not None:
                for g, v in enumerate(values):
                    total[key][g] = add(total[key][g], v)
        if part.d_sigma_s is not None:
            for g, row in enumerate(part.d_sigma_s):
                for gf, v in enumerate(row):
                    total["d_sigma_s"][g][gf] = add(total["d_sigma_s"][g][gf], v)
    return NoiseSource(**total)


def noise(model, omega, source, angular="diffusion", device="auto", **solve_kw):
    from .noise import NoiseSolver
    if model.kinetics is None:
        raise ValueError("noise needs kinetics: call set_kinetics() first")
    solver = NoiseSolver(model.grid, model.materials, model._noise_map(),
                         kinetics=model.kinetics, angular=angular, device=device,
                         **model._noise_geometry())
    return solver.solve(source=noise_source(model, source), omega=omega, **solve_kw)


# -------------------------------------------------------------- drum sweeps
def _all_drums(lattice, drums):
    sites = list(lattice._drums) if drums is None else [tuple(rc) for rc in drums]
    if not sites:
        raise ValueError("the lattice has no control drum (set_drum)")
    unknown = [rc for rc in sites if rc not in lattice._drums]
    if unknown:
        raise KeyError(f"no drum at {unknown}")
    return sites


def drum_worth(lattice, angles, drums=None, method="diffusion", device="auto",
               tol_k=1e-8, tol_source=1e-7, **solve_kw):
    sites = _all_drums(lattice, drums)
    saved = {rc: lattice._drums[rc]["angle_deg"] for rc in sites}
    k = []
    try:
        for angle in angles:
            for rc in sites:
                lattice.set_drum_angle(rc, angle)
            k.append(lattice.build().steady(method, device, tol_k=tol_k, tol_source=tol_source,
                                            **solve_kw).k_eff)
    finally:
        for rc, angle in saved.items():
            lattice.set_drum_angle(rc, angle)
    k = np.asarray(k)
    return DrumWorth(np.asarray(list(angles), float), k, (1.0 / k[0] - 1.0 / k) * 1e5)


def critical_angle(lattice, bracket=(0.0, 180.0), target_k=1.0, drums=None,
                   method="diffusion", device="auto", tol_angle=1e-3, tol_k=1e-9,
                   tol_source=1e-8, **solve_kw):
    from scipy.optimize import brentq
    sites = _all_drums(lattice, drums)
    saved = {rc: lattice._drums[rc]["angle_deg"] for rc in sites}
    seen = {}

    def excess(angle):
        for rc in sites:
            lattice.set_drum_angle(rc, angle)
        seen[angle] = lattice.build().steady(method, device, tol_k=tol_k, tol_source=tol_source,
                                             **solve_kw).k_eff
        return seen[angle] - target_k

    try:
        lo, hi = (float(a) for a in bracket)
        f_lo, f_hi = excess(lo), excess(hi)
        if f_lo * f_hi > 0.0:
            raise ValueError(f"k - {target_k} has the same sign at {lo} and {hi} deg "
                             f"(k = {seen[lo]:.6f}, {seen[hi]:.6f}): no critical angle between")
        angle = brentq(excess, lo, hi, xtol=tol_angle)
        k = seen[angle] if angle in seen else excess(angle) + target_k
    finally:
        for rc, a in saved.items():
            lattice.set_drum_angle(rc, a)
    return CriticalAngle(float(angle), float(k), len(seen))
