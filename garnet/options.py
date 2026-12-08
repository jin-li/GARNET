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


# ------------------------------------------------------------ time stepping
def _set_fields(obj):
    """The fields given (not None), as keyword arguments for the solver."""
    from dataclasses import fields
    return {f.name: getattr(obj, f.name) for f in fields(obj) if getattr(obj, f.name) is not None}


@dataclass(frozen=True)
class AdaptiveBDF:
    """Error-controlled step sizes for the BDF schemes (``scheme`` "bdf1".."bdf6").

    Every field left at ``None`` keeps the controller's default: rtol 1e-3,
    atol 0, min_dt max(1e-12, 1e-4 dt), max_dt max(dt, t_end), safety 1.25,
    floor 1e-6, min_factor 0.2, max_factor 5, max_rejections 20,
    automatic_order False, order_hysteresis 1.05, rejection_strategy "half",
    reject_max_factor 0.5, error_norm "blockwise".
    """

    rtol: float | None = None
    atol: float | None = None
    min_dt: float | None = None
    max_dt: float | None = None
    safety: float | None = None
    floor: float | None = None
    min_factor: float | None = None
    max_factor: float | None = None
    max_rejections: int | None = None
    automatic_order: bool | None = None
    order_hysteresis: float | None = None
    rejection_strategy: str | None = None
    reject_max_factor: float | None = None
    error_norm: str | None = None


@dataclass(frozen=True)
class AdaptiveFTM:
    """Error-controlled step sizes for the exponential schemes ("ftm2",
    "ftm-bdf2"). ``None`` keeps the controller's default (as AdaptiveBDF,
    except max_factor 1.2 and rejection_strategy "error"; estimator
    "step-doubling", "history" or "history-audit")."""

    rtol: float | None = None
    atol: float | None = None
    min_dt: float | None = None
    max_dt: float | None = None
    safety: float | None = None
    floor: float | None = None
    min_factor: float | None = None
    max_factor: float | None = None
    max_rejections: int | None = None
    rejection_strategy: str | None = None
    reject_max_factor: float | None = None
    output_rtol: float | None = None
    output_atol: float | None = None
    estimator: str | None = None


@dataclass(frozen=True)
class FTM:
    """Frequency-transform settings of the exponential schemes ("ftm", "ftm2",
    "ftm-bdf2"); ``None`` keeps the scheme's default. ``startup_be_steps`` and
    ``precursor_production`` apply to "ftm2"."""

    frequency: float | None = None
    max_exponent: float | None = None
    frequency_iterations: int | None = None
    frequency_tolerance: float | None = None
    frequency_relaxation: float | None = None
    startup_be_steps: int | None = None
    precursor_production: str | None = None


@dataclass(frozen=True)
class TimeControl:
    """Time integration of ``transient(time=TimeControl(...))``.

    scheme   : "backward-euler" (default), "bdf1".."bdf6", "crank-nicolson",
               "theta" (with ``weight``), "ftm", "ftm2", "ftm-bdf2"; ``None``
               means backward Euler, or bdf1 / ftm-bdf2 under an adaptive
               controller.
    weight   : theta-method weight (``scheme="theta"`` or "backward-euler").
    startup  : BDF start-up, "uniform" (default) or "graded" (BDF3/BDF4).
    adaptive : :class:`AdaptiveBDF` or :class:`AdaptiveFTM` for error-
               controlled steps (``dt`` is then the first step).
    ftm      : :class:`FTM` frequency-transform settings.
    """

    scheme: str | None = None
    weight: float | None = None
    startup: str | None = None
    adaptive: AdaptiveBDF | AdaptiveFTM | None = None
    ftm: FTM | None = None

    def __post_init__(self):
        if self.scheme is not None and not isinstance(self.scheme, str):
            raise TypeError("TimeControl.scheme must be a string")
        if self.adaptive is not None and not isinstance(self.adaptive, (AdaptiveBDF, AdaptiveFTM)):
            raise TypeError("TimeControl.adaptive must be AdaptiveBDF or AdaptiveFTM, got "
                            f"{type(self.adaptive).__name__}")
        if self.ftm is not None and not isinstance(self.ftm, FTM):
            raise TypeError(f"TimeControl.ftm must be an FTM, got {type(self.ftm).__name__}")

    def solve_options(self):
        """The transient solver's keyword arguments for these settings."""
        out = {}
        if self.scheme is not None:
            out["time_scheme"] = self.scheme
        if self.weight is not None:
            out["time_weight"] = self.weight
        if self.startup is not None:
            out["bdf_startup"] = self.startup
        if isinstance(self.adaptive, AdaptiveBDF):
            out["adaptive_bdf"] = _set_fields(self.adaptive)
        elif isinstance(self.adaptive, AdaptiveFTM):
            out["adaptive_ftm"] = _set_fields(self.adaptive)
        if self.ftm is not None:
            out["ftm_kwargs"] = _set_fields(self.ftm)
        return out


LOOSE_TIME_KEYWORDS = ("time_scheme", "time_weight", "bdf_startup", "adaptive_bdf",
                       "adaptive_ftm", "ftm_kwargs")
