"""A small S_N <-> conduction steady coupling, for testing coupling machinery.

2-D triangular core (12 x 12 rhombi, side 1.5 cm, 1 cm slab): a 8 x 8 fuel
block split into four zones, a reflector around it. Two-group cross sections
with P1 scattering moments; each fuel zone's nu Sigma_f and fast absorption
follow the zone-mean temperature (fission -5e-5 /K, Doppler on the fast
absorption). Conduction with a volumetric heat-pipe-like sink in the fuel and
an adiabatic outer boundary (well posed through the sink).

Small enough for a CPU eigen solve per coupling iteration in well under a
second, and strongly enough coupled that the Picard iteration takes ~10
iterations: the feedback moves the power between the zones.

Used by tests/verification/test_steady_coupling_rollback.py and by the preCICE
participants of examples/precice_sn/ (both processes build the identical
problem from :func:`build`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..materials import Material
from ..thermal import ConductionSolver, ThermalMaterial
from ..tri import TriGrid

N, SIDE = 12, 1.5
T_REF = 900.0                       # K, cross sections tabulated here
NSF_PER_K = 1e-3                    # relative nu Sigma_f change per K
DOPPLER_PER_K = 2e-4                # fast absorption increase, 1/cm per K
TOTAL_POWER_W = 2500.0              # in the 1 cm slab
FUEL_S0 = [[0.40, 0.05], [0.0, 1.05]]
FUEL_S1 = [[0.12, 0.01], [0.0, 0.25]]
FUEL_ST, FUEL_NSF = [0.5, 1.2], [0.019, 0.48]
N_ZONES = 4                         # fuel zones 0..3, reflector = 4


def _mat(name, st, s0, s1, nsf, chi=(1.0, 0.0)):
    st, s0, s1 = np.array(st, float), np.array(s0, float), np.array(s1, float)
    return Material(name=name, diffusion=list(1 / (3 * st)), sigma_a=list(st - s0.sum(1)),
                    nu_sigma_f=list(nsf), sigma_s=s0.tolist(), total=list(st), chi=list(chi),
                    sigma_s_moments=np.array([s0, s1]))


REFLECTOR = _mat("refl", [0.6, 1.8], [[0.50, 0.09], [0.0, 1.76]],
                 [[0.20, 0.02], [0.0, 0.50]], [0.0, 0.0], chi=(0.0, 0.0))


def fuel_at(temperature: float, zone: int) -> Material:
    d = float(temperature) - T_REF
    st = [FUEL_ST[0] + DOPPLER_PER_K * d, FUEL_ST[1]]
    nsf = [x * (1.0 - NSF_PER_K * d) for x in FUEL_NSF]
    return _mat(f"fuel{zone}", st, FUEL_S0, FUEL_S1, nsf)


def material_map() -> np.ndarray:
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    fuel = (i >= 2) & (i < N - 2) & (j >= 2) & (j < N - 2)
    zone = 2 * (i >= N // 2) + (j >= N // 2)
    m = np.where(fuel, zone, N_ZONES)
    return np.repeat(m[:, :, None], 2, axis=2).astype(int)


@dataclass
class ToyCoupledProblem:
    grid: TriGrid
    material_map: np.ndarray
    thermal: ConductionSolver
    n_polar: int = 2
    n_azi: int = 8
    scheme: str = "scb"
    scattering_order: int = 1
    eigen_kwargs: dict = field(default_factory=lambda: {"tol_k": 1e-11, "tol_source": 1e-10})

    @property
    def total_power(self) -> float:
        return TOTAL_POWER_W

    @property
    def cell_volume(self):
        return self.thermal.cell_volume

    def zone_temperatures(self, temperature) -> np.ndarray:
        t = np.asarray(temperature, float)
        return np.array([t[self.material_map == z].mean() for z in range(N_ZONES)])

    def problem_at(self, inputs):
        """Cross sections at ``inputs["temperature"]`` (zone means; T_REF
        everywhere before any temperature has been received)."""
        temp = inputs.get("temperature")
        tz = np.full(N_ZONES, T_REF) if temp is None else self.zone_temperatures(temp)
        return [fuel_at(tz[z], z) for z in range(N_ZONES)] + [REFLECTOR], self.material_map

    def make_solver(self, materials, mmap):
        from ..tri_sn import TriSNTransportSolver
        return TriSNTransportSolver(self.grid, materials, mmap, n_polar=self.n_polar,
                                    n_azi=self.n_azi, bc="vacuum", scheme=self.scheme,
                                    scattering_order=self.scattering_order)

    def initial_temperature(self) -> np.ndarray:
        return np.full(self.grid.shape, T_REF)

    def sn_stepper(self, warm_start: bool = True):
        from ..steady_steppers import SNEigenStepper
        return SNEigenStepper(self.problem_at, self.make_solver,
                              eigen_kwargs=self.eigen_kwargs, total_power=self.total_power,
                              cell_volume=self.cell_volume, warm_start=warm_start)

    def conduction_stepper(self, warm_start: bool = True):
        from ..steady_steppers import ConductionStepper
        return ConductionStepper(self.thermal, self.initial_temperature(),
                                 warm_start=warm_start)

    def field_map(self):
        """Every triangle as a coupling vertex, at its centroid in a generic
        lattice frame (rhombus (r, c) spanned by (h, 0) and (h/2, h sqrt3/2);
        triangle 0 the lower, 1 the upper). Only the vertex set's identity
        matters: both participants build it from this function, so preCICE's
        nearest-neighbour mapping is the identity."""
        from ..coupling_backends import CellFieldMap
        h, s3 = self.grid.side, np.sqrt(3.0)
        r, c, t = np.meshgrid(*(np.arange(n) for n in self.grid.shape), indexing="ij")
        x = c * h + r * h / 2 + np.where(t == 0, h / 2, h)
        y = r * h * s3 / 2 + np.where(t == 0, h * s3 / 6, h * s3 / 3)
        coords = np.stack([x.ravel(), y.ravel()], axis=1)
        return CellFieldMap(coords, np.arange(coords.shape[0]), self.grid.shape)


def build(**kw) -> ToyCoupledProblem:
    grid = TriGrid(shape=(N, N, 2), side=SIDE)
    mmap = material_map()
    fuel_th = ThermalMaterial(conductivity=0.05, sink_coeff=0.1, sink_temperature=800.0,
                              name="fuel")
    refl_th = ThermalMaterial(conductivity=0.2, name="reflector")
    thermal = ConductionSolver(grid, [fuel_th] * N_ZONES + [refl_th], mmap,
                               bc="adiabatic", device="cpu")
    return ToyCoupledProblem(grid, mmap, thermal, **kw)
