"""A small neutronics <-> conduction coupling, for testing coupling machinery.

``method``: "sn" (the default) is the 2-D triangular S_N problem below;
"diffusion" and "spn" (SP3) are the same core on a Cartesian 12 x 12 mesh of
1.5 cm squares (the SPN transient operators are Cartesian / r-z), steady
through DiffusionEigenSolver / the SP3 eigen solver, transient through the
SPN-family stepper (SP1 = P1 / diffusion kinetics, SP3).

2-D triangular core (12 x 12 rhombi, side 1.5 cm, 1 cm slab): a 8 x 8 fuel
block split into four zones, a reflector around it. Two-group cross sections
with P1 scattering moments; each fuel zone's nu Sigma_f and fast absorption
follow the zone-mean temperature (fission -5e-5 /K, Doppler on the fast
absorption). Conduction with a volumetric heat-pipe-like sink in the fuel and
an adiabatic outer boundary (well posed through the sink).

Small enough for a CPU eigen solve per coupling iteration in well under a
second, and strongly enough coupled that the Picard iteration takes ~10
iterations: the feedback moves the power between the zones.

Transient: one delayed group, heat capacity 1 J/(cm^3 K), and a +1.5 %
step in zone 0's nu Sigma_f at t > 0 from the coupled steady state; the
temperature feedback pulls the power back within a fraction of a second.

Used by tests/verification/test_steady_coupling_rollback.py,
tests/verification/test_transient_coupling_windows.py and by the preCICE
participants of examples/precice_sn/ (both processes build the identical
problem from :func:`build`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..backend import asnumpy
from ..materials import Kinetics, Material
from ..thermal import ConductionSolver, ThermalMaterial
from ..grid import Grid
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
# transient: delayed neutrons, heat capacity, a step in zone 0's nu Sigma_f
KINETICS = Kinetics(velocities=[2.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
RHO_CP_FUEL, RHO_CP_REFL = 1.0, 1.0  # J/(cm^3 K)
INSERT_ZONE, INSERT = 0, 0.015      # +1.5 % nu Sigma_f in zone 0 at t > 0


def _mat(name, st, s0, s1, nsf, chi=(1.0, 0.0)):
    st, s0, s1 = np.array(st, float), np.array(s0, float), np.array(s1, float)
    return Material(name=name, diffusion=list(1 / (3 * st)), sigma_a=list(st - s0.sum(1)),
                    nu_sigma_f=list(nsf), sigma_s=s0.tolist(), total=list(st), chi=list(chi),
                    sigma_s_moments=np.array([s0, s1]))


REFLECTOR = _mat("refl", [0.6, 1.8], [[0.50, 0.09], [0.0, 1.76]],
                 [[0.20, 0.02], [0.0, 0.50]], [0.0, 0.0], chi=(0.0, 0.0))


def fuel_at(temperature: float, zone: int, insert: float = 0.0) -> Material:
    d = float(temperature) - T_REF
    st = [FUEL_ST[0] + DOPPLER_PER_K * d, FUEL_ST[1]]
    nsf = [x * (1.0 + insert) * (1.0 - NSF_PER_K * d) for x in FUEL_NSF]
    return _mat(f"fuel{zone}", st, FUEL_S0, FUEL_S1, nsf)


def material_map(per_cell: int = 2, offset: int = 0) -> np.ndarray:
    """(N, N, per_cell): 2 triangles per rhombus, or 1 Cartesian cell. The
    fuel block is shifted by ``offset`` cells towards the low corner (the
    Cartesian mesh is mirror-symmetric between the quadrants, so a centred
    block would give four identical zones and no shape feedback)."""
    i, j = np.meshgrid(np.arange(N) + offset, np.arange(N) + offset, indexing="ij")
    fuel = (i >= 2) & (i < N - 2) & (j >= 2) & (j < N - 2)
    zone = 2 * (i >= N // 2) + (j >= N // 2)
    m = np.where(fuel, zone, N_ZONES)
    return np.repeat(m[:, :, None], per_cell, axis=2).astype(int)


#: Cartesian boundary conditions: vacuum in x and y, the 2-D slab in z
CARTESIAN_BC = ["vacuum", "vacuum", "reflective"]
METHODS = ("sn", "diffusion", "spn")


@dataclass
class ToyCoupledProblem:
    grid: TriGrid
    material_map: np.ndarray
    thermal: ConductionSolver
    device: str = "cpu"
    method: str = "sn"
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
        return asnumpy(self.thermal.cell_volume)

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
        """The steady eigen solver of ``method``."""
        if self.method == "sn":
            from ..tri_sn import TriSNTransportSolver
            return TriSNTransportSolver(self.grid, materials, mmap, n_polar=self.n_polar,
                                        n_azi=self.n_azi, bc="vacuum", scheme=self.scheme,
                                        scattering_order=self.scattering_order,
                                        device=self.device)
        from ..solver import DiffusionEigenSolver, SPNEigenSolver
        cls = (DiffusionEigenSolver if self.method == "diffusion"
               else type("SP3", (SPNEigenSolver,), {"_order": 1}))
        return cls(self.grid, materials, mmap, bc=CARTESIAN_BC,
                   device="gpu" if self.device == "gpu" else "cpu")

    def initial_temperature(self) -> np.ndarray:
        return np.full(self.grid.shape, T_REF)

    def eigen_stepper(self, warm_start: bool = True):
        from ..steady_steppers import EigenStepper
        return EigenStepper(self.problem_at, self.make_solver,
                              eigen_kwargs=self.eigen_kwargs, total_power=self.total_power,
                              cell_volume=self.cell_volume, warm_start=warm_start)

    sn_stepper = eigen_stepper                   # the name the S_N tests use

    def conduction_stepper(self, warm_start: bool = True):
        from ..steady_steppers import ConductionStepper
        return ConductionStepper(self.thermal, self.initial_temperature(),
                                 warm_start=warm_start)

    # ---- transient -------------------------------------------------------------------
    def transient_problem_at(self, t, inputs):
        """As :meth:`problem_at`, with zone 0's nu Sigma_f stepped up by
        ``INSERT`` for t > 0 (an asymmetric insertion: the power shifts
        between the zones while the feedback pushes back)."""
        mats, mmap = self.problem_at(inputs)
        if t > 0:
            temp = inputs.get("temperature")
            tz = (np.full(N_ZONES, T_REF) if temp is None
                  else self.zone_temperatures(temp))
            mats = list(mats)
            mats[INSERT_ZONE] = fuel_at(tz[INSERT_ZONE], INSERT_ZONE, INSERT)
        return mats, mmap

    def transient_stepper(self, temperature, *, tol_step: float = 1e-10, **options):
        """The transient of ``method``, initialized (by the caller) at
        ``temperature``: the S_N stepper; for "diffusion" the diffusion
        TransientSolver through DiffusionTransientStepper (``options``: its
        solve options, e.g. ``t_end`` + ``adaptive_bdf`` for adaptive
        windows); for "spn" the SP3 stepper."""
        if self.method == "sn":
            return self.sn_transient_stepper(temperature, tol_step=tol_step)
        if self.method == "diffusion":
            from ..diffusion_stepper import DiffusionTransientStepper
            from ..transient import TransientSolver
            solver = TransientSolver(self.grid, None, KINETICS, bc=CARTESIAN_BC,
                                     device=self.device)
            st = DiffusionTransientStepper(solver, tol_step=tol_step,
                                           steady_kwargs=self.eigen_kwargs, **options)
            st.set_problem(self.transient_problem_at, with_inputs=True)
            st.set_input("temperature", temperature)
            return st
        from ..spn_stepper import SDPNTransientStepper
        from ..transient import TransientSPNSolver
        solver = TransientSPNSolver(self.grid, None, KINETICS, order=1,
                                    bc=CARTESIAN_BC, device=self.device)
        st = SDPNTransientStepper(solver, tol_step=tol_step, steady_kwargs=self.eigen_kwargs)
        st.set_problem(self.transient_problem_at, with_inputs=True)
        st.set_input("temperature", temperature)
        return st

    def sn_transient_stepper(self, temperature, *, tol_step: float = 1e-10,
                             time_scheme: str = "backward-euler"):
        """The S_N transient (level-scheduled engine, materials reloaded in
        place), initialized at ``temperature`` (critical: k0-adjusted)."""
        from ..sn_stepper import SNTransientStepper
        from ..transient import TransientSNSolver
        from ..tri_sn import TriSNTransportSolver
        solver = TransientSNSolver(self.grid, None, KINETICS, bc="vacuum",
                                   engine_cls=TriSNTransportSolver, n_polar=self.n_polar,
                                   n_azi=self.n_azi, scheme=self.scheme, engine="levels",
                                   scattering_order=self.scattering_order, device=self.device)
        st = SNTransientStepper(solver, tol_step=tol_step, steady_kwargs=self.eigen_kwargs,
                                time_scheme=time_scheme)
        st.set_problem(self.transient_problem_at, with_inputs=True)
        st.set_input("temperature", temperature)
        return st

    def transient_power_density(self, stepper) -> np.ndarray:
        """W/cm^3 from the S_N transient's fission source (sum = 1 at t = 0):
        the rated power times each cell's share, over the (uniform) cell
        volume. kappa / nu is the same in every fuel zone, so the fission
        source share is the power share."""
        share = asnumpy(stepper.fission_rate_density()).reshape(self.grid.shape)
        return self.total_power * share / self.cell_volume

    def conduction_transient_stepper(self, temperature):
        from ..steady_steppers import ConductionTransientStepper
        return ConductionTransientStepper(lambda dt: self.thermal_solver(time_step=dt),
                                          temperature)

    def thermal_solver(self, time_step=None) -> ConductionSolver:
        return _thermal_solver(self.grid, self.material_map, self.device, time_step)

    def steady_temperature(self, iterations: int | None = None) -> np.ndarray:
        """The coupled steady state (plain Picard, converged to round-off:
        40 iterations for S_N, 160 for the slower Cartesian cores): the
        transient's initial condition."""
        sn, th = self.eigen_stepper(), self.conduction_stepper()
        if iterations is None:
            iterations = 40 if self.method == "sn" else 160
        for _ in range(iterations):
            sn.set_input("temperature", th.temperature)
            sn.advance(1.0)
            th.set_input("power", sn.power_density())
            th.advance(1.0)
        return th.temperature.copy()

    def field_map(self):
        """Every triangle as a coupling vertex, at its centroid in a generic
        lattice frame (rhombus (r, c) spanned by (h, 0) and (h/2, h sqrt3/2);
        triangle 0 the lower, 1 the upper). Only the vertex set's identity
        matters: both participants build it from this function, so preCICE's
        nearest-neighbour mapping is the identity."""
        from ..coupling_backends import CellFieldMap
        if self.method != "sn":                  # Cartesian: (x, y) cell centres
            x, y = np.meshgrid(self.grid.cell_centers(0), self.grid.cell_centers(1),
                               indexing="ij")
            coords = np.stack([x.ravel(), y.ravel()], axis=1)
            return CellFieldMap(coords, np.arange(coords.shape[0]), self.grid.shape)
        h, s3 = self.grid.side, np.sqrt(3.0)
        r, c, t = np.meshgrid(*(np.arange(n) for n in self.grid.shape), indexing="ij")
        x = c * h + r * h / 2 + np.where(t == 0, h / 2, h)
        y = r * h * s3 / 2 + np.where(t == 0, h * s3 / 6, h * s3 / 3)
        coords = np.stack([x.ravel(), y.ravel()], axis=1)
        return CellFieldMap(coords, np.arange(coords.shape[0]), self.grid.shape)


def _thermal_solver(grid, mmap, device, time_step=None) -> ConductionSolver:
    fuel_th = ThermalMaterial(conductivity=0.05, sink_coeff=0.1, sink_temperature=800.0,
                              heat_capacity=RHO_CP_FUEL, name="fuel")
    refl_th = ThermalMaterial(conductivity=0.2, heat_capacity=RHO_CP_REFL, name="reflector")
    return ConductionSolver(grid, [fuel_th] * N_ZONES + [refl_th], mmap, bc="adiabatic",
                            device=device, time_step=time_step)


def build(device: str = "cpu", method: str = "sn", **kw) -> ToyCoupledProblem:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method == "sn":
        grid, mmap = TriGrid(shape=(N, N, 2), side=SIDE), material_map()
    else:
        grid = Grid(shape=(N, N, 1), size=(N * SIDE, N * SIDE, 1.0))
        mmap = material_map(per_cell=1, offset=1)
    return ToyCoupledProblem(grid, mmap, _thermal_solver(grid, mmap, device), device=device,
                             method=method, **kw)
