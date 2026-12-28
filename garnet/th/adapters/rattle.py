"""The Rattle thermal engine behind the thermal-hydraulic participant contract
(experimental; docs/th_coupling.md).

The engine (its specification ``SPEC.md``, version 2.0) computes closed parallel
channels with one representative rod each, using only ``+ - * /`` on IEEE
binary64: everything transcendental enters as piecewise-linear tables and
coefficients that a front end computes. It exists twice, as an executable
compiled from a proved Rattle program and as a Python reference; the two give
the same output bytes for the same input bytes. It is stateless: a transient
step reads the state from its input and writes the new state to its output.

The engine is not part of GARNET. Its folder (the one that holds ``rth/``,
``twin/`` and ``bin/thermal-app``) is given to the constructor or
by the environment variable ``RATTLE_TH_KERNEL``, and its Python layer is
imported when the first participant is built, never when this module is
imported. The front end needs the ``iapws`` package for the water tables.

How the thermal problem becomes an engine input
-----------------------------------------------
Tables (the engine's eleven, in its order):

* 0-4, water against enthalpy: temperature, density, viscosity,
  conductivity and ``Pr^0.4`` from IAPWS-IF97 at the problem's pressure by
  the engine's own front end (``frontend.water_tables``: ``water_points``
  points, uniform in enthalpy from ``h(p, 280 K)`` to the saturated liquid).
* 5-6, against the Reynolds number: ``0.023 Re^0.8`` and a friction factor
  (``frontend.reynolds_tables``: ``reynolds_points`` points, log-spaced from
  1e3 to 1e7). The friction factor feeds only the engine's pressure drop,
  which is not an output here.
* 7-10, fuel and cladding: the conductivity integral ``I(T) = int k dT`` and
  the volumetric heat capacity. The problem's laws are constants or
  piecewise-linear tables, so ``I`` is computed here exactly at the knots
  (trapezoids over the union of the law's knots and the table's):
  ``solid_points`` knots, uniform from 250 K to 3100 K (fuel) and to 1800 K
  (cladding). A constant law gives a two-point table, on which the engine's
  interpolation is exact.

Rod: ``frontend.rod_coefficients`` with the problem's radii and rings and the
gap conductance referred to the pellet surface (``r_gap = fuel_radius``), as
the problem defines it. The fuel nodes and the cladding nodes are equally
spaced in radius (the conductance between two cladding nodes is that of a
cylindrical shell, with the logarithm of the radius ratio), the power profile
in the pellet flat.

Channels: mass flow and inlet temperature from the participant's inputs. The
inlet enthalpy is read from table 0 backwards (the engine's inverse lookup),
so that the coolant temperature at zero power is the inlet temperature and
not the table's interpolation of it. ``power[c, k]`` (W) becomes
``q_rod = (1 - f) power / (n_rods dz)`` (W/m for one rod) and
``q_dir = f power / dz`` (W/m for the channel), ``f`` the problem's
``direct_fraction``. No mixing between channels, no loss coefficients.

Numerics: ``omega = 1/2`` (the cell's enthalpy is the mean of its faces:
second order in the cell height in a steady state, and what the contract
calls the cell's mean enthalpy), ``omega_t = 1`` (the engine's
recommendation: monotone transport).

Steady mode is the engine's mode 0. Transient mode is its mode 1: implicit
Euler with one Newton linearisation for each step. The state
``(hf, thf, thc)`` (face enthalpies and the conductivity-integral variables
of the rod nodes) is kept by the participant as arrays that are never changed
once made, and goes into every step's input. ``max_step`` divides a step of
the host into equal engine steps (one engine call).

Outputs: ``tb``, ``rho``, ``tdop`` are the three feedback fields; ``tavg``,
``tcl``, ``tfs``, ``tci``, ``tco`` and ``htc`` the optional ones;
``outlet_enthalpy_rise = hf[:, -1] - hf[:, 0]``; ``outlet_temperature`` is
table 0 at the outlet enthalpy.

A status of the engine other than 0, an input its user layer refuses, or a
lookup outside a table (the engine clamps and counts; the result is then
outside the model) raises :class:`~garnet.th.participant.ThermalSolveError`
with the user layer's text. Nothing is extrapolated.

Measured (2026-12-25, one CPU core, medians of two runs of seven calls;
vv/verification/th-coupling/core.md), ``advance()`` with the default tables
(an input of 280 kB): for 2 channels of 12 cells about 3 ms, steady or a
transient step, with the executable and 5 to 7 ms with the Python reference;
for 157 channels of 18 cells 10 to 11 ms steady and 25 to 27 ms for a
transient step, against 88 and 230 to 240 ms. Ten engine steps in one call:
2 to 3.5 ms and 38 to 40 ms with the executable. The first participant at a
pressure takes 0.6 s (the water tables); a checkpoint of the larger problem
is 0.57 MB and takes 0.03 ms to save or restore.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import sys
import time
import warnings

import numpy as np

from ..participant import ThermalParticipant, ThermalSolveError
from ..problem import ThermalProblem, evaluate, is_constant

#: environment variable naming the engine's ``kernel`` folder
KERNEL_VARIABLE = "RATTLE_TH_KERNEL"
ENGINES = ("app", "python")
GRAVITY = 9.80665                       # m/s^2: only the pressure drop uses it
#: K: range of the fuel and cladding tables (the engine's front end uses the same)
FUEL_RANGE = (250.0, 3100.0)
CLAD_RANGE = (250.0, 1800.0)
#: the engine's limits (its SPEC, section 7)
MAX_CELLS, MAX_FUEL_RINGS, MAX_CLAD_RINGS, MAX_CHANNELS = 1024, 64, 16, 65536
MAX_TABLE, MAX_STEPS = 4096, 1048576

_KERNELS: dict = {}                     # kernel folder -> (rth, frontend, engine)
_SOLVERS: dict = {}                     # (kernel folder, engine) -> rth.Solver
_TABLES: dict = {}                      # key of problem and sizes -> the eleven tables
_TABLES_KEPT = 8


class RattleUnavailable(RuntimeError):
    """The engine, its Python layer or a package it needs is not there."""


# ---- finding and loading the engine ----------------------------------------------------
def find_kernel(kernel: str | None = None) -> str:
    """The engine's kernel folder: the argument, else ``RATTLE_TH_KERNEL``."""
    path = kernel if kernel is not None else os.environ.get(KERNEL_VARIABLE)
    if not path:
        raise RattleUnavailable(
            f"the Rattle thermal engine is not configured: give kernel=... or set "
            f"{KERNEL_VARIABLE} to its kernel folder")
    path = os.path.realpath(os.fspath(path))
    for part in (os.path.join("rth", "__init__.py"), os.path.join("twin", "engine.py"),
                 os.path.join("twin", "frontend.py")):
        if not os.path.isfile(os.path.join(path, part)):
            raise RattleUnavailable(f"{path} is not the engine's kernel folder: no {part}")
    return path


def load_kernel(kernel: str | None = None) -> tuple:
    """Import the engine's Python layer from its folder: the modules
    ``(rth, frontend, engine)``. One process uses one kernel folder (the
    layer's modules have fixed top-level names)."""
    path = find_kernel(kernel)
    if path in _KERNELS:
        return _KERNELS[path]
    if importlib.util.find_spec("iapws") is None:
        raise RattleUnavailable("the engine's front end needs the iapws package for its "
                                "water tables")
    added = path not in sys.path
    if added:
        sys.path.insert(0, path)
    try:
        rth = importlib.import_module("rth")
    except Exception as exc:
        raise RattleUnavailable(f"the engine's Python layer in {path} cannot be imported: "
                                f"{exc!r}") from exc
    finally:
        if added and path in sys.path:
            sys.path.remove(path)
    modules = (rth, sys.modules.get("frontend"), sys.modules.get("engine"))
    for name, module in zip(("rth", "frontend", "engine"), modules):
        origin = getattr(module, "__file__", None)
        if not origin:
            raise RattleUnavailable(f"the engine's Python layer in {path} did not load its "
                                    f"module {name!r}")
        origin = os.path.realpath(origin)
        if os.path.commonpath([origin, path]) != path:
            raise RattleUnavailable(
                f"a module named {name!r} is already imported from {origin}, not from "
                f"{path}: one process can use one kernel folder")
    _KERNELS[path] = modules
    return modules


def _solver(path: str, engine: str):
    key = (path, engine)
    if key not in _SOLVERS:
        rth = load_kernel(path)[0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _SOLVERS[key] = rth.Solver(engine)
        except RuntimeError as exc:                 # the executable is missing or too old
            raise RattleUnavailable(str(exc)) from exc
    return _SOLVERS[key]


def available(engine: str = "app", kernel: str | None = None) -> tuple:
    """``(True, "")`` if a participant with this engine can be built here,
    otherwise ``(False, why)``. For tests that skip without the engine."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    try:
        _solver(find_kernel(kernel), engine)
    except RattleUnavailable as exc:
        return False, str(exc)
    return True, ""


# ---- tables ------------------------------------------------------------------------------
def conductivity_integral(law, knots) -> np.ndarray:
    """``I(T) = int k dT`` from ``knots[0]`` to each knot, for a law that is a
    constant or a piecewise-linear :class:`~garnet.th.problem.Table` (held
    constant outside its range): exact but for rounding, by trapezoids over
    the union of the knots and the law's own points."""
    knots = np.asarray(knots, dtype=float)
    if is_constant(law):
        return float(law) * (knots - knots[0])
    inside = law.x[(law.x > knots[0]) & (law.x < knots[-1])]
    t = np.union1d(knots, inside)
    k = evaluate(law, t)
    total = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(t))])
    return total[np.searchsorted(t, knots)]


def solid_tables(solid, t_range, points: int) -> tuple:
    """The engine's two tables of a solid: ``(T, I)`` and ``(T, rho c_p)``,
    each a pair of lists. Two points where the law is a constant."""
    def knots(law):
        n = 2 if is_constant(law) else int(points)
        return np.linspace(float(t_range[0]), float(t_range[1]), n)

    tk = knots(solid.conductivity)
    tc = knots(solid.volumetric_heat_capacity)
    integral = conductivity_integral(solid.conductivity, tk)
    capacity = np.asarray(evaluate(solid.volumetric_heat_capacity, tc), dtype=float)
    return ((tk.tolist(), integral.tolist()), (tc.tolist(), capacity.tolist()))


def _law_key(law):
    return ("constant", float(law)) if is_constant(law) else ("table", law.x.tobytes(),
                                                             law.y.tobytes())


def _tables(frontend, path, problem, water_points, reynolds_points, solid_points) -> list:
    """The eleven tables of a problem, one list object for each distinct set
    (the user layer's admissibility check remembers a list it has verified)."""
    rod = problem.rod
    key = (path, float(problem.pressure), water_points, reynolds_points, solid_points,
           _law_key(rod.fuel.conductivity), _law_key(rod.fuel.volumetric_heat_capacity),
           _law_key(rod.clad.conductivity), _law_key(rod.clad.volumetric_heat_capacity))
    if key not in _TABLES:
        try:
            water = frontend.water_tables(float(problem.pressure) / 1.0e6, int(water_points))
        except Exception as exc:
            raise ThermalSolveError(
                f"rattle: no water tables at {float(problem.pressure):.6g} Pa "
                f"({exc!r})") from exc
        reynolds = frontend.reynolds_tables(int(reynolds_points))
        tables = (list(water) + list(reynolds)
                  + list(solid_tables(rod.fuel, FUEL_RANGE, solid_points))
                  + list(solid_tables(rod.clad, CLAD_RANGE, solid_points)))
        while len(_TABLES) >= _TABLES_KEPT:
            _TABLES.pop(next(iter(_TABLES)))
        _TABLES[key] = tables
    return _TABLES[key]


# ---- the participant ---------------------------------------------------------------------
class RattleParticipant(ThermalParticipant):
    """A :class:`~garnet.th.problem.ThermalProblem` solved by the Rattle
    thermal engine (see the module docstring).

    kernel : the engine's ``kernel`` folder; default the environment variable
        ``RATTLE_TH_KERNEL``.
    engine : ``"app"``, the proved executable ``bin/thermal-app`` (default;
        refused, not replaced, if it is missing), or ``"python"``, the
        reference in process. Same bytes from both.
    max_step : s; a transient step wider than this is made of equal engine
        steps no wider (inputs held). None: one engine step for each step.
    water_points, reynolds_points, solid_points : table sizes, 2 to 4096.

    ``last_raw`` holds the output bytes of the last engine call,
    ``last_seconds`` its wall time and ``calls`` the number of calls.
    """

    name = "rattle"
    limitations = (
        "water: piecewise-linear tables against enthalpy (1025 points by default, from "
        "h(p, 280 K) to the saturated liquid) built by the iapws package from IAPWS-IF97; "
        "against IF97 evaluated directly the reference problem differs by 3e-5 K in the "
        "coolant temperature, 2e-4 kg/m^3 in its density and 6e-7 (relative) in the film "
        "coefficient",
        "the inlet enthalpy is the table's (inverse lookup at the inlet temperature): "
        "enthalpy rises are exact, the enthalpy level is the table's",
        "the Reynolds factor of the Nusselt number is a table (4096 log-spaced points "
        "from 1e3 to 1e7 by default)",
        "solids: the conductivity integral is exact at the table knots (1025 by default, "
        "250 to 3100 K fuel, 250 to 1800 K cladding) and linear between them, so the "
        "conductivity is constant in a table interval and a feature of the law narrower "
        "than the knot spacing (2.8 K in the fuel) is not resolved; second order in that "
        "spacing (reference problem: 1.1e-5 relative in the integral across the pellet, "
        "1.6e-3 K at the fuel centre); the volumetric heat capacity is the law sampled at "
        "the knots",
        "fuel_temperature_average is the engine's volume-weighted sum of the node "
        "temperatures: below the true average by 1 / (2 n^2) of (average - surface) for "
        "a flat power profile and n fuel rings (0.5 %, 1.2 K at the reference power, with "
        "10 rings); the Doppler temperature uses centre and surface and is not affected",
        "single-phase liquid only, and nothing is extrapolated: a coolant enthalpy "
        "outside the water tables (below 280 K, at or above saturation), a Reynolds "
        "number outside 1e3 to 1e7 or a solid temperature outside its table is refused "
        "with ThermalSolveError",
        "transient: implicit Euler with one Newton linearisation for each step, the film "
        "coefficient, heat capacities and coolant density taken at the old state: first "
        "order in time, and first order in the cell height (the steady state is second "
        "order)",
        "transient: the coolant's expansion during a step is neglected (one mass flow at "
        "every height of a channel); the energy the model stores is the integral of the "
        "density over the enthalpy, not rho h",
        "at most 1024 axial cells, 64 fuel rings and 16 cladding rings",
    )
    # The engine adds power / mass_flow to the enthalpy cell by cell: the balance is the
    # rounding of those sums. Measured 2.2e-15 in a channel
    balance_tolerance = 1e-13
    deterministic = True
    # Allowed values of garnet.th.conformance, each from what that suite measures on its
    # reference problem with the default tables (the same numbers from both engines;
    # vv/verification/th-coupling/core.md). "Other states" are nine more runs of the
    # suite: three other meshes, flows of 0.6 and 1.5 times, inlets at 520 and 570 K, 12 MPa,
    # and 7 MPa with an inlet at 500 K
    conformance = dict(
        ThermalParticipant.conformance,
        # K. The inlet enthalpy is the inverse lookup of the inlet temperature and the
        # rod variables go through a table and back: rounding. Measured 1.1e-13 K
        zero_power=1e-11,
        # K. The steady march goes upward cell by cell. Measured 0 (bit-equal)
        causality=0.0,
        # K. Without mixing gaps the channels share no number. Measured 0 (bit-equal)
        independence=0.0,
        # relative. Pellet, gap and cladding differences are exact in the
        # conductivity-integral variable for a flat power profile. Measured 3.8e-15
        rod=1e-11,
        # relative. The film against Dittus-Boelter with IF97 evaluated directly: the
        # interpolation in the water and Reynolds tables. Measured 6.2e-7; other states
        # 1.8e-7 to 4.2e-6, the largest where the outlet is 0.8 K below saturation
        film=5e-6,
        # relative. The engine's average of the pellet: 1 / (2 n^2) with n fuel rings,
        # measured 5.000e-3 at 10 rings; set for the problem's rings in __init__
        average=5.1e-3,
        # relative. Conductivity-integral balances with temperature-dependent laws: the
        # integral is linear between 1025 knots. Measured 1.1e-5; other states to 2.3e-5
        integral=1e-4,
        # K. Coolant temperature, density and outlet enthalpy against IF97 evaluated
        # directly: the water tables. Measured 3.1e-5, 8.6e-5 and 4.0e-5 K; other states
        # to 9.3e-5 K
        water=1e-3,
        # K. The step is written for increments: a steady state moves by the rounding
        # of its residuals. Measured 6.8e-13 K over steps of 0.01, 1 and 100 s
        fixed_point=1e-10,
        # K. Forty steps of 5 s after a power step of +10 %. Measured 3.0e-12 K
        relaxation=1e-9,
        # K. The state goes into every step by value. Measured 0 (bit-equal)
        rollback=0.0,
        # K. The checkpoint holds the three state arrays. Measured 0 (bit-equal)
        bytes=0.0,
    )

    def __init__(self, problem: ThermalProblem, *, kernel: str | None = None,
                 engine: str = "app", max_step: float | None = None,
                 water_points: int = 1025, reynolds_points: int = 4096,
                 solid_points: int = 1025):
        super().__init__(problem)
        if engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}, not {engine!r}")
        if max_step is not None and not float(max_step) > 0.0:
            raise ValueError("max_step must be positive")
        for what, n in (("water_points", water_points), ("reynolds_points", reynolds_points),
                        ("solid_points", solid_points)):
            if not 2 <= int(n) <= MAX_TABLE:
                raise ValueError(f"{what} must lie in 2 .. {MAX_TABLE} (the engine's limit)")
        rod = problem.rod
        for what, n, limit in (("axial cells", problem.n_cells, MAX_CELLS),
                               ("fuel rings", rod.fuel_rings, MAX_FUEL_RINGS),
                               ("cladding rings", rod.clad_rings, MAX_CLAD_RINGS),
                               ("channels", problem.n_channels, MAX_CHANNELS)):
            if int(n) > limit:
                raise ValueError(f"the engine takes at most {limit} {what}, the problem "
                                 f"has {int(n)}")
        self.kernel = find_kernel(kernel)
        self.engine = engine
        self.max_step = None if max_step is None else float(max_step)
        self.table_points = dict(water=int(water_points), reynolds=int(reynolds_points),
                                 solid=int(solid_points))
        self._rth, self._frontend, self._engine = load_kernel(self.kernel)
        self._solver = _solver(self.kernel, engine)
        self._tables = _tables(self._frontend, self.kernel, problem, int(water_points),
                               int(reynolds_points), int(solid_points))
        self._rod = self._frontend.rod_coefficients(
            float(rod.fuel_radius), rod.clad_inner_radius, rod.clad_outer_radius,
            int(rod.fuel_rings), int(rod.clad_rings), float(rod.gap_conductance),
            r_gap=float(rod.fuel_radius))
        self._rod_perimeter = 2.0 * math.pi * rod.clad_outer_radius
        self._height = float(problem.z_faces[-1] - problem.z_faces[0])
        self.conformance = dict(type(self).conformance,
                                average=0.5 / int(rod.fuel_rings) ** 2 * (1.0 + 1e-6) + 1e-11)
        self.last_raw: bytes | None = None
        self.last_seconds = float("nan")
        self.calls = 0

    # ---- the engine input ------------------------------------------------------------
    def inlet_enthalpy(self, temperature: float) -> float:
        """J/kg: table 0 read backwards at ``temperature`` (K)."""
        h, t = self._tables[0]
        counters = [0, 0, 0]
        value, _ = self._engine.lookup(t, h, float(temperature), counters, 0)
        if counters[0]:
            raise ThermalSolveError(
                f"rattle: the inlet temperature {float(temperature):.6g} K is outside the "
                f"water table, {t[0]:.6g} K to {t[-1]:.6g} K (the saturated liquid at "
                f"{float(self.problem.pressure):.6g} Pa)")
        return float(value)

    def _case(self, inputs: dict, **changes):
        p = self.problem
        f = float(p.rod.direct_fraction)
        power = inputs["power"]
        dz = p.dz
        channels = [dict(mdot=float(inputs["mass_flow"][c]),
                         h_in=self.inlet_enthalpy(inputs["inlet_temperature"][c]),
                         area=float(p.flow_area[c]), d_h=float(p.hydraulic_diameter[c]),
                         n_rod=float(p.n_rods[c]), p_rod=self._rod_perimeter, gcos=GRAVITY)
                    for c in range(p.n_channels)]
        q_rod = (1.0 - f) * power / (p.n_rods[:, None] * dz[None, :])
        q_dir = f * power / dz[None, :]
        fields = dict(
            mode=0, omega=0.5, omega_t=1.0, a_dopp=float(p.rod.doppler_weight), dt=0.0,
            n_steps=1, tables=self._tables, rod=self._rod, dz=dz.tolist(),
            kloss=[0.0] * p.n_cells, channels=channels, q_rod=q_rod.tolist(),
            q_dir=q_dir.tolist())
        fields.update(changes)
        return self._frontend.Case(**fields)

    def _clamp_text(self, clamped) -> str:
        names = self._rth.solver.COUNTER_NAMES
        t = self._tables[0][1]
        text = ("lookups outside the tables (%s): the results are outside the model"
                % ", ".join("%s %d" % (n, v) for n, v in zip(names, clamped) if v))
        hints = (f"the coolant left the tabulated liquid, {t[0]:.2f} K to {t[-1]:.2f} K "
                 f"(saturation)",
                 "a Reynolds number left 1e3 .. 1e7",
                 f"a fuel temperature left {FUEL_RANGE[0]:g} .. {FUEL_RANGE[1]:g} K or a "
                 f"cladding temperature {CLAD_RANGE[0]:g} .. {CLAD_RANGE[1]:g} K")
        return ("rattle: " + text + " ["
                + "; ".join(h for h, v in zip(hints, clamped) if v) + "]")

    def _run(self, case):
        rth = self._rth
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", rth.ClampWarning)
                result = self._solver.run(case, length=self._height)
        except rth.EngineError as exc:              # CaseRejected is one
            raise ThermalSolveError(f"rattle: {exc}") from exc
        self.last_seconds = time.perf_counter() - t0
        self.calls += 1
        if any(result.clamped):
            raise ThermalSolveError(self._clamp_text(result.clamped))
        self.last_raw = result.raw
        return result

    @staticmethod
    def _results(result) -> tuple:
        state = dict(hf=result.hf, thf=result.thf, thc=result.thc)
        outputs = dict(
            fuel_temperature=result.tdop,
            coolant_temperature=result.tb,
            coolant_density=result.rho,
            outlet_enthalpy_rise=result.hf[:, -1] - result.hf[:, 0],
            fuel_temperature_average=result.tavg,
            fuel_temperature_centre=result.tcl,
            fuel_temperature_surface=result.tfs,
            clad_temperature_inner=result.tci,
            clad_temperature_outer=result.tco,
            heat_transfer_coefficient=result.htc,
            outlet_temperature=result.T_outlet,
        )
        return state, outputs

    # ---- what the contract asks ------------------------------------------------------
    def _solve_steady(self, inputs: dict):
        return self._results(self._run(self._case(inputs)))

    def _step(self, state, inputs: dict, dt: float):
        n = 1
        if self.max_step is not None and dt > self.max_step:
            n = math.ceil(dt / self.max_step * (1.0 - 1e-12))
        if n > MAX_STEPS:
            raise ThermalSolveError(f"rattle: {n} engine steps in one step of {dt:g} s; the "
                                    f"engine takes at most {MAX_STEPS}")
        old = [(state["hf"][c], state["thf"][c], state["thc"][c])
               for c in range(self.problem.n_channels)]
        return self._results(self._run(self._case(inputs, mode=1, dt=dt / n, n_steps=n,
                                                  state=old)))

    def describe(self) -> dict:
        return dict(super().describe(), engine=self.engine, kernel=self.kernel,
                    max_step=self.max_step, table_points=dict(self.table_points))
