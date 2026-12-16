"""What a transient's ``problem_at(t)`` returns, as one typed value.

Every transient asks its ``problem_at(t)`` (``at=`` on the model API) for the
problem at time ``t``: the materials and their cell map, optionally the
per-cell volume blend (a rotating drum's absorber arc, a homogenized mixed
cell) and, for the diffusion transient of an SPH-DF corrected model, the
boundary-condition factors. Callables return a tuple of 2, 4 or 5 entries or
a :class:`ProblemState`; :func:`normalize_problem` turns any of them into a
:class:`ProblemState` under one rule set (refactor Stage 2, 2026-12-16;
before, five copies of the unpacking disagreed on the defaults, see
results/code-review-2026-12-15/stage2/DESIGN.md section 1a).

A :class:`ProblemState` is a ``NamedTuple``: it IS the 5-tuple ``(materials,
material_map, mix_material, mix_weight, bcf)`` that code unpacking a problem
already expects, so a tuple consumer and a ``ProblemState`` consumer read the
same thing.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

#: the forms ``problem_at`` may return, for the error messages
FORMS = ("(materials, material_map), (materials, material_map, mix_material, "
         "mix_weight) or (materials, material_map, mix_material, mix_weight, bcf)")


class ProblemState(NamedTuple):
    """The problem at one time of a transient.

    materials : the materials (a sequence of :class:`~garnet.Material`).
    material_map : per-cell index into ``materials`` (grid shape), or None
        for a single material.
    mix_material, mix_weight : the per-cell volume blend -- the index of the
        material blended into each cell (-1 where the cell is pure) and its
        volume fraction -- or both None for no blend.
    bcf : the diffusion boundary-condition factors (``(G, *grid.shape)``) of
        an SPH-DF corrected model, or None. Only the diffusion transient
        takes them; the transport transients refuse a non-None ``bcf``.

    The operators of a transient are cached by the identity of these
    entries: return the SAME objects while nothing changed (a new array is a
    change, e.g. a drum's new ``mix_weight``).
    """

    materials: Any
    material_map: Any
    mix_material: Any = None
    mix_weight: Any = None
    bcf: Any = None

    @property
    def arrays(self) -> tuple:
        """``(materials, material_map, mix_material, mix_weight)``: what the
        material fields and the transport engines take (a plain tuple)."""
        return tuple(self[:4])

    def same(self, other) -> bool:
        """True when ``other`` holds the same objects (identity), entry by
        entry: the test the operator caches apply."""
        return other is not None and len(other) == len(self) and all(
            a is b for a, b in zip(self, other))


def normalize_problem(spec, *, default_mix=(None, None), grid_shape=None,
                      bcf: str = "allow", who: str = "these", allowed=(2, 4, 5),
                      message: str | None = None) -> ProblemState:
    """The :class:`ProblemState` of what a ``problem_at`` returned.

    ``spec``: a :class:`ProblemState` (taken as it is) or a sequence of 2
    entries (materials, map: the blend is ``default_mix``), 4 (with the
    blend) or 5 (with the boundary-condition factors). ``default_mix``: the
    ``(mix_material, mix_weight)`` a 2-entry return takes -- the static blend
    of the model or solver the problem belongs to. ``grid_shape``: when
    given, a non-None ``bcf`` must be ``(G, *grid_shape)``. ``bcf="none"``:
    a non-None ``bcf`` raises :class:`~garnet.capabilities.Unsupported`
    (``who`` names the transients in the message). ``allowed`` / ``message``:
    the entry counts accepted and the ValueError text otherwise (``{n}``:
    the count).

    Checked for every caller: ``mix_material`` and ``mix_weight`` are given
    together."""
    if isinstance(spec, ProblemState):
        state = spec
    else:
        spec = tuple(spec)
        n = len(spec)
        if n not in allowed or n not in (2, 4, 5):
            text = message if message is not None else (
                "problem_at must return " + FORMS + ", got {n} elements")
            raise ValueError(text.format(n=n))
        if n == 2:
            state = ProblemState(spec[0], spec[1], default_mix[0], default_mix[1], None)
        else:
            state = ProblemState(*spec)
    if bcf == "none" and state.bcf is not None:
        from .capabilities import Unsupported
        raise Unsupported(f"the {who} transients have no boundary-condition factors "
                          "(bcf) in problem_at")
    if (state.mix_material is None) != (state.mix_weight is None):
        raise ValueError("problem_at's mix_material and mix_weight must be given together")
    if grid_shape is not None and state.bcf is not None:
        shape = np.shape(state.bcf)
        if len(shape) != 1 + len(grid_shape) or tuple(shape[1:]) != tuple(grid_shape):
            raise ValueError(f"problem_at bcf must be (G, *grid.shape), got {shape}")
    return state
