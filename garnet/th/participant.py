"""The contract a thermal-hydraulic solver meets to be coupled with GARNET.

docs/th_coupling.md, section 3. A participant is a
:class:`garnet.rollback.Steppable` with named inputs and outputs on the mesh
of its :class:`~garnet.th.problem.ThermalProblem`: arrays of shape
``(n_channels, n_cells)`` in SI units. :class:`ThermalParticipant` keeps the
clock, the inputs, the outputs and the checkpoint; an adapter implements two
methods::

    _solve_steady(inputs) -> (state, outputs)
    _step(state, inputs, dt) -> (state, outputs)

``inputs`` always holds ``power`` (W per cell), ``mass_flow`` (kg/s per
channel) and ``inlet_temperature`` (K per channel). ``state`` is whatever the
solver needs to continue a transient; it must survive ``copy.deepcopy`` and
must not be changed in place once returned (a solver that keeps its state in
files returns a handle to a folder that it never writes to again).
``outputs`` maps output names to arrays.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..rollback import StateCheckpointMixin, backend_name
from .problem import ThermalProblem

#: name -> ("cells" | "channels", unit)
INPUTS = {
    "power": ("cells", "W"),
    "mass_flow": ("channels", "kg/s"),
    "inlet_temperature": ("channels", "K"),
}
REQUIRED_OUTPUTS = {
    "fuel_temperature": ("cells", "K"),
    "coolant_temperature": ("cells", "K"),
    "coolant_density": ("cells", "kg/m^3"),
    "outlet_enthalpy_rise": ("channels", "J/kg"),
}
OPTIONAL_OUTPUTS = {
    "fuel_temperature_average": ("cells", "K"),
    "fuel_temperature_centre": ("cells", "K"),
    "fuel_temperature_surface": ("cells", "K"),
    "clad_temperature_inner": ("cells", "K"),
    "clad_temperature_outer": ("cells", "K"),
    "heat_transfer_coefficient": ("cells", "W/(m^2 K)"),
    "outlet_temperature": ("channels", "K"),
}
OUTPUTS = {**REQUIRED_OUTPUTS, **OPTIONAL_OUTPUTS}
#: the fields a neutronics solver receives
FEEDBACK_FIELDS = ("fuel_temperature", "coolant_temperature", "coolant_density")


class ThermalSolveError(RuntimeError):
    """The solver did not produce a solution (it did not converge, refused
    the input, or its run failed). The participant's state is unchanged."""


@dataclass
class ThermalStepInfo:
    time: float              # clock after the step
    dt: float
    mode: str                # "steady" or "transient"
    seconds: float           # wall time of the solve
    balance: float           # (heat carried away - power) / power; nan with no power


class ThermalParticipant(StateCheckpointMixin):
    """Base class of the adapters. See the module docstring."""

    #: short name of the solver behind the adapter
    name = "abstract"
    #: where the adapter departs from the thermal problem, in words
    limitations: tuple = ()
    #: relative steady energy balance the adapter guarantees
    balance_tolerance = 1e-8
    #: True if equal states and inputs give bit-equal outputs
    deterministic = True
    #: What the conformance tests (garnet.th.conformance; docs/th_coupling.md,
    #: section 7) may ask of this adapter. An adapter that needs a looser
    #: value overrides the entry and says why in ``limitations``.
    conformance = dict(
        zero_power=1e-9,     # K: every temperature equals the inlet temperature with no power
        causality=1e-9,      # K: coolant below a cell in which power was added
        independence=0.0,    # K: another channel when power is added in one
        rod=1e-6,            # relative: analytic rod differences, constant conductivities
        fixed_point=1e-9,    # K: a transient step from a steady state, inputs unchanged
        relaxation=1e-3,     # K: the transient's end state against the new steady state
        rollback=0.0,        # K: after save, step, restore, step (0: bit-equal)
        bytes=0.0,           # K: after a state_to_bytes / state_from_bytes round trip
    )

    _STATE_KEYS = ("_t", "_n", "mode", "inputs", "_state", "_outputs", "_solved")

    def __init__(self, problem: ThermalProblem):
        if not isinstance(problem, ThermalProblem):
            raise TypeError("problem must be a garnet.th.ThermalProblem")
        self.problem = problem
        self.xp = np
        self._t, self._n = 0.0, 0
        self.mode = "steady"
        self.inputs: dict = {
            "mass_flow": np.array(problem.mass_flow, dtype=float),
            "inlet_temperature": np.array(problem.inlet_temperature, dtype=float),
        }
        self._state = None
        self._outputs: dict = {}
        self._solved: dict = {}      # the inputs the last solve was made with

    # ---- what an adapter implements --------------------------------------------
    def _solve_steady(self, inputs: dict):
        raise NotImplementedError

    def _step(self, state, inputs: dict, dt: float):
        raise NotImplementedError

    # ---- inputs and outputs ---------------------------------------------------------
    def _shape_of(self, kind: str) -> tuple:
        return self.problem.shape if kind == "cells" else (self.problem.n_channels,)

    def set_input(self, name: str, values) -> None:
        if name not in INPUTS:
            raise KeyError(f"unknown input {name!r}; inputs are {sorted(INPUTS)}")
        a = np.array(values, dtype=float, copy=True)
        shape = self._shape_of(INPUTS[name][0])
        if a.shape != shape:
            raise ValueError(f"input {name!r} has shape {a.shape}, expected {shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"input {name!r} is not finite")
        if name == "power" and np.any(a < 0.0):
            raise ValueError("power must not be negative")
        if name != "power" and np.any(a <= 0.0):
            raise ValueError(f"input {name!r} must be positive")
        self.inputs[name] = a

    @property
    def fields(self) -> tuple:
        """Names of the outputs available after the last solve."""
        return tuple(self._outputs)

    def output(self, name: str) -> np.ndarray:
        if not self._outputs:
            raise RuntimeError("no solution yet: advance() first")
        if name not in self._outputs:
            raise KeyError(f"{self.name} does not give {name!r}; it gives {sorted(self._outputs)}")
        return self._outputs[name].copy()

    def feedback(self) -> dict:
        """The three fields a neutronics solver receives."""
        return {name: self.output(name) for name in FEEDBACK_FIELDS}

    def _checked(self, outputs: dict) -> dict:
        out = {}
        for name, values in outputs.items():
            if name not in OUTPUTS:
                raise KeyError(f"{self.name} returned an unknown output {name!r}")
            a = np.array(values, dtype=float, copy=True)
            shape = self._shape_of(OUTPUTS[name][0])
            if a.shape != shape:
                raise ValueError(f"output {name!r} has shape {a.shape}, expected {shape}")
            if not np.all(np.isfinite(a)):
                raise ThermalSolveError(f"{self.name}: output {name!r} is not finite")
            out[name] = a
        missing = [n for n in REQUIRED_OUTPUTS if n not in out]
        if missing:
            raise KeyError(f"{self.name} did not return {missing}")
        return out

    # ---- Steppable ----------------------------------------------------------------------
    @property
    def time(self) -> float:
        return self._t

    @property
    def step_count(self) -> int:
        return self._n

    def advance(self, dt: float) -> ThermalStepInfo:
        """Steady mode: the steady state of the current inputs (pseudo time).
        Transient mode: from the current state over ``dt`` with the inputs held
        at their current values. On :class:`ThermalSolveError` nothing changes."""
        dt = float(dt)
        if not dt > 0.0:
            raise ValueError("dt must be positive")
        if "power" not in self.inputs:
            raise RuntimeError("set_input('power', ...) before advance()")
        inputs = {k: v.copy() for k, v in self.inputs.items()}
        solved = {k: v.copy() for k, v in inputs.items()}
        t0 = time.perf_counter()
        if self.mode == "steady":
            state, outputs = self._solve_steady(inputs)
        elif self.mode == "transient":
            state, outputs = self._step(self._state, inputs, dt)
        else:
            raise RuntimeError(f"mode is {self.mode!r}")
        outputs = self._checked(outputs)
        self._state, self._outputs, self._solved = state, outputs, solved
        self._t += dt
        self._n += 1
        return ThermalStepInfo(self._t, dt, self.mode, time.perf_counter() - t0,
                               self.balance())

    def start_transient(self, time: float | None = None) -> None:
        """Continue from the last steady state as a transient. The clock keeps
        its value (the pseudo time of the steady solves) unless ``time`` gives
        the start time of the transient, for example the neutronics clock."""
        if self._state is None:
            raise RuntimeError("no steady state to start from: advance() in steady mode first")
        self.mode = "transient"
        if time is not None:
            self._t = float(time)

    def balance(self) -> float:
        """(heat carried away by the coolant - power) / power of the last
        solve, with the power and mass flow that solve was made with (inputs
        set since then do not count); a steady state has it within
        ``balance_tolerance``. nan before the first solve and with no power."""
        if not self._outputs or not self._solved:
            return float("nan")
        power = float(np.sum(self._solved["power"]))
        if not power > 0.0:
            return float("nan")
        carried = float(np.sum(self._solved["mass_flow"]
                               * self._outputs["outlet_enthalpy_rise"]))
        return (carried - power) / power

    # ---- checkpoint ---------------------------------------------------------------------
    def checkpoint_fingerprint(self) -> dict:
        return dict(stepper=type(self).__name__, solver=self.name,
                    backend=backend_name(self.xp), **self.problem.fingerprint())

    def describe(self) -> dict:
        return dict(name=self.name, mode=self.mode, time=self._t, steps=self._n,
                    limitations=list(self.limitations),
                    balance_tolerance=self.balance_tolerance,
                    deterministic=self.deterministic, **self.problem.fingerprint())
