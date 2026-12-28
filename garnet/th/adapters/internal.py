"""Adapter of GARNET's own rod-and-channel solver
(:mod:`garnet.th.channel`) to the participant contract
(docs/th_coupling.md, section 3).

The solver runs in the host's process and works on the thermal problem as it
is given: there is no input file and nothing is translated. A steady solve is
a march without iteration; a transient step is one linear solve for each
cell. The state is the solver's own (face enthalpies and the rod's
conductivity integrals, with the diagnostics of the solve that made it), kept
as arrays that no later step changes, so the base class's checkpoint is a
plain copy.

Besides the contract's outputs the adapter gives ``diagnostics``: the number
of cells whose cladding surface is above the saturation temperature, the
largest such superheat (negative when no cell is) and the smallest Reynolds
number of the last solve.
"""

from __future__ import annotations

import numpy as np

from ...backend import asnumpy
from ..channel import ChannelSolver
from ..participant import ThermalParticipant
from ..problem import ThermalProblem


class InternalParticipant(ThermalParticipant):
    """GARNET's own solver behind the contract.

    ``omega`` and ``omega_t`` are the solver's two weights
    (:class:`~garnet.th.channel.ChannelSolver`); the contract's
    ``coolant_temperature`` is at the cell's mean enthalpy for the default
    ``omega = 1/2`` only. ``xp`` is the array module of the solve (NumPy;
    CuPy has not been run).
    """

    name = "internal"
    #: measured 4e-16 (the face enthalpies are running sums of power over
    #: mass flow); the bound leaves room for the rounding of longer sums
    balance_tolerance = 1e-12
    deterministic = True
    #: What the conformance tests may ask (garnet.th.conformance), with the
    #: largest value each test measured on the reference problem and on the
    #: other meshes of tests/verification/test_th_conformance_internal.py,
    #: and the reason the value is what it is. Rounding-sized values are
    #: given a margin.
    conformance = dict(
        zero_power=1e-10,    # 2.3e-13 K: T(h(T)) and a law's inverse return their argument
        causality=0.0,       # bit-equal: a cell reads only the faces at and below its top
        independence=0.0,    # bit-equal: no operation combines the values of two channels
        rod=1e-12,           # 3.8e-15: the steady rod is exact in the conductivity integral
        film=1e-12,          # 3.8e-15: Dittus-Boelter with the water module the test uses
        average=1e-12,       # 8.9e-16: the trapezoidal rule in r^2 is exact for a parabola
        integral=1e-11,      # 1.4e-14: a table's integral and its inverse are closed forms
        fixed_point=1e-10,   # 4.5e-13 K: a steady state leaves the step no right-hand side
        relaxation=1e-9,     # 3.2e-12 K after 40 steps of 5 s, the tail of the rod's
                             # slowest mode (6.4e-10 K with one fuel ring), and 4.5e-13 K
                             # after 60: the step's fixed point is the steady state
        rollback=0.0,        # bit-equal: a state is never changed in place
        bytes=0.0,           # bit-equal: the state is a dict of arrays and numbers
        water=1e-10,         # 2.4e-13 K: IF97 at the cell's mean enthalpy (omega = 1/2 only)
    )

    def __init__(self, problem: ThermalProblem, *, omega: float = 0.5,
                 omega_t: float = 1.0, xp=np, block_cells: int = 32768):
        super().__init__(problem)
        self.solver = ChannelSolver(problem, omega=omega, omega_t=omega_t, xp=xp,
                                    block_cells=block_cells)
        self.xp = xp
        water = self.solver.water
        limit = (f"saturation ({water.t_max:.2f} K)" if water.saturated
                 else f"{water.t_max:.2f} K, where IF97 region 1 ends")
        notes = [
            "single-phase liquid only: a coolant enthalpy that reaches "
            f"{limit} at a cell face stops the solve with ThermalSolveError",
            "a cladding surface above the saturation temperature keeps the single-phase "
            "Dittus-Boelter film (no subcooled boiling); such cells are counted in diagnostics",
            "transients: implicit Euler with the coefficients of the old state, first order "
            "in the time step" + (", and with the coolant's storage upwind, first order in "
                                  "the cell height" if float(omega_t) == 1.0 else ""),
            "the mass flow of a channel is the same at every height also during a transient "
            "(the coolant's expansion is not followed), as the thermal problem states it",
            "fuel_temperature_average is a trapezoidal rule in r^2 over the "
            f"{self.solver.nf + 1} radial nodes: exact for a parabolic profile, second order "
            "otherwise",
        ]
        if float(omega) != 0.5:
            notes.append(f"coolant_temperature and coolant_density are taken at the fraction "
                         f"{float(omega):g} of a cell's enthalpy rise, not at its mean "
                         f"enthalpy, and the steady axial profile is first order in the cell "
                         f"height")
            # the water test compares with the mean enthalpy: not stated for this weight
            self.conformance = {key: value for key, value in type(self).conformance.items()
                                if key != "water"}
        self.limitations = tuple(notes)

    # ---- what the contract asks of an adapter -----------------------------------------
    def _solve_steady(self, inputs: dict):
        state, fields = self.solver.steady(inputs["power"], inputs["mass_flow"],
                                           inputs["inlet_temperature"])
        return state, self._host(fields)

    def _step(self, state, inputs: dict, dt: float):
        state, fields = self.solver.step(state, inputs["power"], dt, inputs["mass_flow"],
                                         inputs["inlet_temperature"])
        return state, self._host(fields)

    @staticmethod
    def _host(fields: dict) -> dict:
        return {name: asnumpy(values) for name, values in fields.items()}

    # ---- beyond the contract ----------------------------------------------------------
    @property
    def diagnostics(self) -> dict:
        """Of the last solve: ``wall_above_saturation`` (cells),
        ``wall_superheat`` (K, the largest cladding surface temperature minus
        the saturation temperature) and ``reynolds_min``."""
        if self._state is None:
            raise RuntimeError("no solution yet: advance() first")
        return dict(self._state["diagnostics"])

    def stored_energy(self) -> np.ndarray:
        """J in each channel at the current state
        (:meth:`garnet.th.channel.ChannelSolver.stored_energy`)."""
        if self._state is None:
            raise RuntimeError("no solution yet: advance() first")
        return asnumpy(self.solver.stored_energy(self._state))

    def checkpoint_fingerprint(self) -> dict:
        return dict(super().checkpoint_fingerprint(), omega=self.solver.omega,
                    omega_t=self.solver.omega_t)

    def describe(self) -> dict:
        info = super().describe()
        info.update(omega=self.solver.omega, omega_t=self.solver.omega_t,
                    water="IAPWS-IF97 region 1; IAPWS 2008 viscosity; IAPWS 2011 thermal "
                          "conductivity with the critical enhancement for industrial use")
        if self._state is not None:
            info["diagnostics"] = self.diagnostics
        return info
