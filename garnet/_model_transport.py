"""S_N and hybrid S_N/diffusion behind ``steady(method="sn" | "hybrid-sn")``.

The model classes call these to build the transport solver from their own
arrays. Boundary laws are mapped one to one and never changed: a law the
engine cannot represent raises (maintainer decision 2026-12-07), and so does
any model feature the engine lacks (volume mix, adjoint, a spatial scheme).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .options import checked_sn
from .stencil import normalize_bc

SN_METHODS = ("sn", "hybrid-sn")


def transport_mask(region, materials, material_map, shape):
    """Bool mask of the transport region over the grid.

    region : a material name, a list of names, or a bool array shaped like
             the grid (or squeezed to the model's dimension).
    """
    if region is None:
        raise ValueError('method="hybrid-sn" needs transport_region= (material names or a mask)')
    if isinstance(region, str):
        region = [region]
    if isinstance(region, np.ndarray) and region.dtype == bool:
        if region.size != int(np.prod(shape)):
            raise ValueError(f"transport_region mask has {region.size} cells, the grid {shape}")
        mask = region.reshape(shape)
    else:
        names = [m.name for m in materials]
        wanted = list(region)
        unknown = [n for n in wanted if not isinstance(n, str) or n not in names]
        if unknown:
            raise ValueError(f"transport_region names no material: {unknown}; materials: {names}")
        cells = np.asarray(material_map).reshape(shape)
        empty = [n for n in wanted if not np.any(cells == names.index(n))]
        if empty:
            raise ValueError(f"transport_region material(s) {empty} fill no cell; a material "
                             "that enters only through the volume mix (mix_material) "
                             "cannot name a region")
        mask = np.isin(cells, [i for i, n in enumerate(names) if n in wanted])
    if not mask.any():
        raise ValueError("transport_region selects no cell")
    return mask


def sn_result(raw, grid_shape, device, method):
    """The S_N result in the fields the model results read.

    Only the pure S_N engines count their sweeps per solve; the hybrid ones
    leave the count at 0 (triangular) or accumulate it over solves
    (Cartesian), so a hybrid result reports ``sweeps=None``.
    """
    flux = np.asarray(raw.flux)
    sweeps = int(raw.n_sweeps) if method == "sn" else None
    return SimpleNamespace(
        k_eff=raw.k_eff, converged=raw.converged, outer_iterations=raw.outer_iterations,
        inner_iterations=sweeps or 0, solve_seconds=raw.solve_seconds, device=device,
        flux_numpy=flux.reshape((flux.shape[0],) + tuple(grid_shape)), sweeps=sweeps,
        sn=raw)


def _no_overlap(transport_kw, solver_kwargs):
    both = set(transport_kw).intersection(solver_kwargs or {})
    if both:
        raise ValueError("set these through transport=SN(...), not solver_kwargs: "
                         + ", ".join(sorted(both)))


def cartesian_solver(model, method, device, adjoint, transport, region, solver_kwargs):
    """SNTransportSolver / HybridSNDiffusionSolver for a 2-D Cartesian Model."""
    from .hybrid_sn import HybridSNDiffusionSolver
    from .sn import SNTransportSolver
    from ._model_support import solver_options

    sn = checked_sn(transport)
    if model.grid.geometry == "cylindrical":
        raise NotImplementedError("S_N is not available on r-z (CylindricalModel) grids")
    if model.grid.shape[2] != 1:
        raise NotImplementedError("Cartesian S_N is 2-D; a 3-D Model needs the 2D/1D "
                                  "method (planned) or a TriReactor")
    if adjoint:
        raise NotImplementedError("Cartesian S_N has no adjoint; use a TriReactor")
    if model._mix_material is not None:
        raise NotImplementedError("Cartesian S_N has no volume mixing (mix_material)")
    if sn.scheme not in (None, "diamond"):
        raise ValueError(f"Cartesian S_N is diamond difference only, not {sn.scheme!r}")
    if sn.scattering_order:
        raise NotImplementedError("Cartesian S_N has isotropic scattering only")
    if sn.engine is not None:
        raise ValueError("SN.engine applies to triangular S_N only")
    faces = normalize_bc(model._full_bc())
    for axis, pair in zip("xy", faces[:2]):
        for face in pair:
            if face not in ("vacuum", "reflective"):
                raise ValueError(f"S_N {axis} faces must be 'vacuum' or 'reflective', not "
                                 f"{face!r} (no zero-flux or albedo law in S_N)")
    materials = model._materials
    kw = dict(n_polar=sn.n_polar, n_azi=sn.n_azi, device=device)
    if sn.acceleration is not None:
        kw["acceleration"] = sn.acceleration
    if sn.outer is not None:
        kw["outer_acceleration"] = sn.outer
    _no_overlap(kw, solver_kwargs)
    if method == "sn":
        options = solver_options(dict(kw, bc=faces, material_map=model._map), solver_kwargs)
        return SNTransportSolver(model.grid, materials, **options)
    # hybrid: the bulk diffusion and the S_N boxes share one law on every face
    laws = {face for pair in faces[:2] for face in pair}
    if len(laws) != 1:
        raise ValueError("the Cartesian hybrid takes one boundary law for every face, "
                         f"got {sorted(laws)}")
    if sn.outer is not None:
        raise ValueError("the Cartesian hybrid has no SN.outer setting")
    kw.pop("outer_acceleration", None)
    mask = transport_mask(region, materials, model._map, model.grid.shape)
    options = solver_options(dict(kw, bc=laws.pop(), material_map=model._map,
                                  sn_mask=mask.reshape(model.grid.shape[:2])), solver_kwargs)
    return HybridSNDiffusionSolver(model.grid, materials, **options)


def tri_solver(reactor, method, device, adjoint, transport, region, solver_kwargs):
    """TriSNTransportSolver / HybridTriSNDiffusionSolver for a TriReactor."""
    from .hybrid_tri_sn import HybridTriSNDiffusionSolver
    from .tri_sn import TriSNTransportSolver
    from ._model_support import solver_options

    sn = checked_sn(transport)
    three_d = len(reactor.grid.shape) == 4
    mix = dict(mix_material=reactor.mix_material, mix_weight=reactor.mix_weight)
    kw = dict(n_polar=sn.n_polar, n_azi=sn.n_azi, device=device)
    for field, key in (("scheme", "scheme"), ("acceleration", "acceleration"),
                       ("outer", "outer_acceleration"), ("engine", "engine")):
        if getattr(sn, field) is not None:
            kw[key] = getattr(sn, field)
    if sn.scheme == "diamond":
        raise ValueError("triangular S_N schemes are 'step' and 'scb', not 'diamond'")
    if method == "sn":
        if reactor.mask_bc != "vacuum":
            raise ValueError("triangular S_N has a vacuum core edge only; this reactor's "
                             f"edge law is {reactor.mask_bc!r}")
        bc = "vacuum"
        if three_d:
            spec = reactor.bc
            if not isinstance(spec, (str, float, int)) and len(spec) == 3:
                spec = spec[2]                    # a per-axis spec: the z entry
            axial = (spec, spec) if isinstance(spec, (str, float, int)) else tuple(spec)
            if any(face != "vacuum" for face in axial):
                raise ValueError("triangular S_N has vacuum (or periodic) axial faces only; "
                                 f"this reactor's z law is {reactor.bc!r}")
        if sn.scattering_order:
            kw["scattering_order"] = sn.scattering_order
        _no_overlap(kw, solver_kwargs)
        options = solver_options(dict(kw, bc=bc, active=reactor.active, adjoint=bool(adjoint),
                                      **mix), solver_kwargs)
        return TriSNTransportSolver(reactor.grid, reactor.materials, reactor.material_map,
                                    **options)
    # hybrid
    if three_d:
        raise NotImplementedError("the triangular hybrid S_N/diffusion solver is 2-D")
    if adjoint:
        raise NotImplementedError("the hybrid S_N/diffusion solver has no adjoint")
    if sn.scattering_order:
        raise NotImplementedError("the hybrid solver's S_N region is isotropic")
    if sn.scheme not in (None, "scb") or sn.outer is not None:
        raise ValueError("the triangular hybrid uses scheme 'scb' and its own outer "
                         "iteration; leave SN.scheme and SN.outer unset")
    kw.pop("scheme", None)
    mask = transport_mask(region, reactor.materials, reactor.material_map, reactor.grid.shape)
    _no_overlap(kw, solver_kwargs)
    options = solver_options(dict(kw, sn_mask=mask, active=reactor.active,
                                  mask_bc=reactor.mask_bc, **mix), solver_kwargs)
    return HybridTriSNDiffusionSolver(reactor.grid, reactor.materials, reactor.material_map,
                                      **options)
