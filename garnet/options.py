"""Typed option sets for the model API.

The model API takes solver settings as these frozen dataclasses only (one way
to pass each setting; a plain dict is refused). Each field maps to a solver
constructor argument; a field the chosen engine does not have raises rather
than being dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

_SCHEMES = ("step", "scb", "diamond")
_INNER = ("dsa", "dsa-gmres", "gmres", "si")
_OUTER = ("cmfd", "power")
_ENGINES = ("lu", "levels")


@dataclass(frozen=True)
class SN:
    """Discrete-ordinates settings for ``steady(method="sn" | "hybrid-sn")``.

    n_polar, n_azi   : product quadrature order (polar levels per hemisphere,
                       azimuthal directions per octant set).
    scheme           : spatial scheme on triangles, ``"step"`` or ``"scb"``
                       (``None``: the engine default, step). Cartesian S_N is
                       diamond difference only (``None`` or ``"diamond"``).
    scattering_order : Legendre order of the scattering source (triangular
                       2-D only; Cartesian S_N is isotropic).
    acceleration     : within-group iteration, ``"dsa"``, ``"dsa-gmres"``,
                       ``"gmres"`` or ``"si"`` (``None``: engine default).
    outer            : fission-source iteration, ``"cmfd"`` or ``"power"``
                       (``None``: engine default).
    engine           : triangular sweep engine, ``"lu"`` (CPU) or
                       ``"levels"`` (``None``: lu on CPU, levels on GPU).
    """

    n_polar: int = 3
    n_azi: int = 12
    scheme: str | None = None
    scattering_order: int = 0
    acceleration: str | None = None
    outer: str | None = None
    engine: str | None = None

    def __post_init__(self):
        for name in ("n_polar", "n_azi"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"SN.{name} must be a positive integer, got {value!r}")
        if (isinstance(self.scattering_order, bool) or not isinstance(self.scattering_order, int)
                or self.scattering_order < 0):
            raise ValueError("SN.scattering_order must be a non-negative integer")
        for name, allowed in (("scheme", _SCHEMES), ("acceleration", _INNER),
                              ("outer", _OUTER), ("engine", _ENGINES)):
            value = getattr(self, name)
            if value is not None and value not in allowed:
                raise ValueError(f"SN.{name} must be one of {allowed} or None, got {value!r}")


def checked_sn(transport):
    """``transport`` as an :class:`SN` (``None``: the defaults)."""
    if transport is None:
        return SN()
    if not isinstance(transport, SN):
        raise TypeError("transport must be a garnet.SN options object, "
                        f"got {type(transport).__name__}")
    return transport
