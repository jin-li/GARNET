"""The thermal problem of a water-cooled core, independent of any solver.

Closed parallel channels with single-phase water flowing upward and one
representative fuel rod for each channel (docs/th_coupling.md, section 2).
Every adapter in :mod:`garnet.th.adapters` builds its solver's input from a
:class:`ThermalProblem`, so that two solvers given the same object are solving
the same problem; where a solver cannot, its adapter says so in
``limitations``.

All quantities are SI.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Table:
    """A function of temperature as a piecewise-linear table, held constant
    outside its range. ``x`` strictly increasing, in K."""

    x: np.ndarray
    y: np.ndarray

    def __post_init__(self):
        x = np.array(self.x, dtype=float)
        y = np.array(self.y, dtype=float)
        if x.ndim != 1 or x.shape != y.shape or x.size < 2:
            raise ValueError("a table needs two or more points, x and y of one length")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError("table values must be finite")
        if np.any(np.diff(x) <= 0.0):
            raise ValueError("table x must be strictly increasing")
        x.setflags(write=False)
        y.setflags(write=False)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)

    @classmethod
    def from_function(cls, fn, lo: float, hi: float, n: int = 1025) -> "Table":
        x = np.linspace(float(lo), float(hi), int(n))
        return cls(x, np.array([float(fn(v)) for v in x]))

    def __call__(self, t):
        return np.interp(np.asarray(t, dtype=float), self.x, self.y)


def evaluate(law, t):
    """A material law at temperature ``t``: a :class:`Table` or a constant."""
    if isinstance(law, Table):
        return law(t)
    return np.full(np.shape(t), float(law)) if np.ndim(t) else float(law)


def is_constant(law) -> bool:
    return not isinstance(law, Table)


@dataclass(frozen=True)
class Solid:
    """conductivity in W/(m K), volumetric_heat_capacity (rho * c_p) in
    J/(m^3 K); each a constant or a :class:`Table` of temperature."""

    conductivity: object
    volumetric_heat_capacity: object

    def __post_init__(self):
        for name in ("conductivity", "volumetric_heat_capacity"):
            law = getattr(self, name)
            lo = float(np.min(law.y)) if isinstance(law, Table) else float(law)
            if not lo > 0.0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class Rod:
    fuel_radius: float                 # m, pellet radius
    gap_width: float                   # m
    clad_thickness: float              # m
    fuel: Solid
    clad: Solid
    gap_conductance: float             # W/(m^2 K), per unit pellet surface
    doppler_weight: float = 0.7        # a in T_doppler = (1 - a) T_centre + a T_surface
    direct_fraction: float = 0.0       # fraction of the power released in the coolant
    fuel_rings: int = 10               # requested radial resolution
    clad_rings: int = 2

    def __post_init__(self):
        for name in ("fuel_radius", "clad_thickness", "gap_conductance"):
            if not float(getattr(self, name)) > 0.0:
                raise ValueError(f"{name} must be positive")
        if float(self.gap_width) < 0.0:
            raise ValueError("gap_width must not be negative")
        if not 0.0 <= float(self.doppler_weight) <= 1.0:
            raise ValueError("doppler_weight must lie in [0, 1]")
        if not 0.0 <= float(self.direct_fraction) < 1.0:
            raise ValueError("direct_fraction must lie in [0, 1)")
        if int(self.fuel_rings) < 1 or int(self.clad_rings) < 1:
            raise ValueError("at least one ring in fuel and cladding")

    @property
    def clad_inner_radius(self) -> float:
        return float(self.fuel_radius) + float(self.gap_width)

    @property
    def clad_outer_radius(self) -> float:
        return self.clad_inner_radius + float(self.clad_thickness)


HEAT_TRANSFER_LAWS = ("dittus-boelter",)
WATER_FORMULATIONS = ("if97",)


@dataclass(frozen=True)
class ThermalProblem:
    z_faces: np.ndarray                # (n_cells + 1,) m, ascending, inlet first
    n_rods: np.ndarray                 # (n_channels,) may be fractional
    flow_area: np.ndarray              # (n_channels,) m^2
    hydraulic_diameter: np.ndarray     # (n_channels,) m
    mass_flow: np.ndarray              # (n_channels,) kg/s
    inlet_temperature: np.ndarray      # (n_channels,) K
    pressure: float                    # Pa
    rod: Rod
    heat_transfer: str = "dittus-boelter"
    water: str = "if97"
    names: tuple = field(default=())   # optional channel labels

    def __post_init__(self):
        z = np.array(self.z_faces, dtype=float)
        if z.ndim != 1 or z.size < 2 or np.any(np.diff(z) <= 0.0):
            raise ValueError("z_faces must be ascending, with two or more entries")
        n = np.atleast_1d(np.array(self.n_rods, dtype=float)).size
        cols = {}
        for name in ("n_rods", "flow_area", "hydraulic_diameter", "mass_flow",
                     "inlet_temperature"):
            a = np.atleast_1d(np.array(getattr(self, name), dtype=float))
            if a.size == 1 and n > 1:
                a = np.full(n, float(a[0]))
            if a.shape != (n,):
                raise ValueError(f"{name} must have one value for each of the {n} channels")
            if not np.all(np.isfinite(a)) or np.any(a <= 0.0):
                raise ValueError(f"{name} must be finite and positive")
            cols[name] = a
        if not float(self.pressure) > 0.0:
            raise ValueError("pressure must be positive")
        if self.heat_transfer not in HEAT_TRANSFER_LAWS:
            raise ValueError(f"heat_transfer must be one of {HEAT_TRANSFER_LAWS}")
        if self.water not in WATER_FORMULATIONS:
            raise ValueError(f"water must be one of {WATER_FORMULATIONS}")
        if self.names and len(self.names) != n:
            raise ValueError("names must have one label for each channel")
        for name, a in dict(cols, z_faces=z).items():
            a.setflags(write=False)
            object.__setattr__(self, name, a)

    @property
    def n_channels(self) -> int:
        return int(self.n_rods.size)

    @property
    def n_cells(self) -> int:
        return int(self.z_faces.size - 1)

    @property
    def shape(self) -> tuple:
        return (self.n_channels, self.n_cells)

    @property
    def dz(self) -> np.ndarray:
        return np.diff(self.z_faces)

    @property
    def z_centres(self) -> np.ndarray:
        return 0.5 * (self.z_faces[1:] + self.z_faces[:-1])

    @property
    def heated_perimeter(self) -> np.ndarray:
        """(n_channels,) m: cladding outer surface per unit height."""
        return self.n_rods * 2.0 * np.pi * self.rod.clad_outer_radius

    def with_(self, **changes) -> "ThermalProblem":
        return replace(self, **changes)

    def fingerprint(self) -> dict:
        """What a restored checkpoint must match."""
        return dict(n_channels=self.n_channels, n_cells=self.n_cells,
                    height=float(self.z_faces[-1] - self.z_faces[0]),
                    pressure=float(self.pressure),
                    fuel_rings=int(self.rod.fuel_rings), clad_rings=int(self.rod.clad_rings))
