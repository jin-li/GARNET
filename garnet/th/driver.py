"""The in-process host of the thermal-hydraulic coupling.

docs/th_coupling.md, section 5. Two solvers run in one process: a neutronics
stepper with named inputs (GARNET's conventions: ``set_input(name, field)``,
``advance(dt)``) and a :class:`~garnet.th.participant.ThermalParticipant`.
Between them a :class:`~garnet.th.mapping.ChannelMap` carries the power
density to the TH cells and the three feedback fields back::

    x = (fuel_temperature, coolant_temperature, coolant_density) on the TH mesh
    x -> to_cells(x, fill) -> neutronics inputs -> advance -> q (W/cm^3)
      -> to_channels(q) = P (W) -> thermal power -> advance -> G(x)

The host knows nothing about cross sections: it hands the three fields, on
the neutronics cells and under those three names, to the stepper, whose
``problem_at(inputs)`` turns them into cross sections. Cells without a
channel receive the caller's ``fill`` values.

Steady state (:func:`coupled_steady`)
-------------------------------------
The fixed point ``x = G(x)``. What is tested is the fixed-point residual
``max |G(x) - x|`` of each field against its own absolute tolerance, not the
size of the last step: under relaxation the step is ``omega`` times the
residual, and an Anderson step can be small while the residual is not. The
next iterate is ``omega * G(x) + (1 - omega) * x`` (constant relaxation, in
that literal form) or an Anderson step (:class:`garnet.linalg.AndersonAccelerator`,
Walker and Ni's difference form with restart) on the three fields stacked
into one vector, each divided by its tolerance, so that a unit of every
component is one tolerance and kelvins and kg/m^3 weigh alike in the least
squares.

The result is one evaluated state: ``fields`` is the ``x`` the neutronics was
solved with, ``k_eff``, ``flux``, ``power_density`` and ``power`` belong to
exactly that ``x``, and ``response`` is the thermal solver's answer ``G(x)``,
within the tolerances of ``x`` if the iteration converged. Every iteration is
one pseudo-time step of both solvers (``garnet.steady_steppers``), so their
clocks count the solves.

Transient (:func:`coupled_transient`)
-------------------------------------
Windows of equal width, each solver driven through its own
:class:`garnet.rollback.RollbackController` (``begin_window``,
``advance_window``, ``retry_window``, ``accept_window``):

* explicit: the neutronics advances over the window with the TH fields of
  the window start; then the thermal solver advances over the same window.
  One pass, no rollback: the feedback lags by one window, an error of first
  order in the window.
* implicit: the window is repeated, both solvers rolled back to its start
  before every repetition, with the neutronics given the latest estimate of
  the TH fields at the window END, until those fields stop changing (the
  same residual test and the same relaxation or Anderson step as in the
  steady state; the first pass is the explicit one).

The power a window's thermal step receives is, with ``power="end"`` (the
default), the mapped power at the END of the window, from the neutronics
pass over that same window; the participant holds it over the window, as its
contract says (inputs are the values at the end of the step). With
``power="mean"`` it is the mean of the mapped powers at the start and at the
end of the window, the trapezoidal estimate of the window's mean power,
which deposits the energy of a fast power change at second order in the
window instead of first.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..backend import asnumpy
from ..linalg import AndersonAccelerator
from ..rollback import RollbackController
from .participant import FEEDBACK_FIELDS

#: absolute tolerances of the fixed-point residual: K, K, kg/m^3
DEFAULT_TOLERANCES = {
    "fuel_temperature": 1e-2,
    "coolant_temperature": 1e-3,
    "coolant_density": 1e-2,
}


# ---- records ---------------------------------------------------------------------------
@dataclass
class SteadyIteration:
    """One coupling iteration: the neutronics at ``x``, the thermal solver
    with the power of ``x``."""
    k_eff: float | None          # of the neutronics solve (None if the stepper has none)
    residual: dict               # field -> max |G(x) - x|
    power: float                 # W: total mapped power
    unmapped_power: float        # W: power outside every channel (nan without cell volumes)
    balance: float               # the participant's energy balance, (carried - power) / power
    neutronics_seconds: float    # wall time: inputs, solve, power density, map
    thermal_seconds: float       # wall time: input, solve, outputs
    monitor: dict = field(default_factory=dict)   # the caller's monitor(neutronics, thermal)


@dataclass
class CoupledSteadyResult:
    converged: bool
    iterations: int
    k_eff: float | None          # at ``fields``
    fields: dict                 # x: the TH fields the neutronics was solved with
    response: dict               # G(x): the thermal solver's fields for the power of x
    residual: dict               # field -> max |G(x) - x|
    power: np.ndarray            # W in each TH cell, at ``fields``
    power_density: np.ndarray    # W/cm^3 on the neutronics cells, at ``fields``
    flux: object                 # the stepper's flux at ``fields`` (None if it has none)
    history: list                # SteadyIteration, one for each iteration
    tolerances: dict
    seconds: float

    @property
    def k_history(self) -> list:
        return [h.k_eff for h in self.history]

    @property
    def residual_history(self) -> dict:
        return {name: [h.residual[name] for h in self.history] for name in FEEDBACK_FIELDS}

    @property
    def peak_fuel_temperature(self) -> float:
        return float(np.max(self.fields["fuel_temperature"]))

    def __repr__(self):
        status = "converged" if self.converged else "NOT CONVERGED"
        k = "none" if self.k_eff is None else f"{self.k_eff:.6f}"
        return (f"CoupledSteadyResult(k_eff = {k}, fuel up to "
                f"{self.peak_fuel_temperature:.1f} K, {status} in {self.iterations} "
                f"coupling iterations, {self.seconds:.2f} s)")


@dataclass
class CoupledWindow:
    """One accepted time window."""
    t_start: float
    time: float                    # the end of the window (the neutronics clock)
    iterations: int                # passes over the window (1: no rollback)
    converged: bool                # explicit: True by definition
    power: float                   # W: total mapped power at the end of the window
    thermal_power: float           # W: total power the thermal step received
    peak_fuel_temperature: float   # K, at the end of the window
    residual: dict                 # implicit: max |G(x) - x| of the accepted pass;
    #                                explicit: the change of the fields over the window
    balance: float                 # the participant's (carried - power) / power at the end
    neutronics_seconds: float      # wall time of all passes
    thermal_seconds: float
    monitor: dict = field(default_factory=dict)   # the caller's monitor(neutronics, thermal)


@dataclass
class CoupledTransientResult:
    scheme: str                    # "explicit" or "implicit"
    power_rule: str                # "end" or "mean"
    windows: list                  # CoupledWindow, one for each window
    fields: dict                   # the TH fields at the end
    power: np.ndarray              # W in each TH cell at the end
    seconds: float

    def _column(self, name):
        return np.array([getattr(w, name) for w in self.windows])

    @property
    def times(self) -> np.ndarray:
        return self._column("time")

    @property
    def total_power(self) -> np.ndarray:
        return self._column("power")

    @property
    def peak_fuel_temperature(self) -> np.ndarray:
        return self._column("peak_fuel_temperature")

    @property
    def iterations(self) -> np.ndarray:
        return self._column("iterations")

    @property
    def converged(self) -> bool:
        return all(w.converged for w in self.windows)

    def __repr__(self):
        status = "" if self.converged else ", NOT every window converged"
        return (f"CoupledTransientResult({self.scheme}, {len(self.windows)} windows to "
                f"t = {self.times[-1]:g} s, power {self.total_power.min():.4g} .. "
                f"{self.total_power.max():.4g} W, fuel up to "
                f"{self.peak_fuel_temperature.max():.1f} K{status}, {self.seconds:.2f} s)")


# ---- pieces shared by the two hosts ---------------------------------------------------
def _reader(neutronics, power_density) -> Callable:
    if power_density is not None:
        return power_density
    if callable(getattr(neutronics, "power_density", None)):
        return lambda stepper: stepper.power_density()
    raise TypeError(f"{type(neutronics).__name__} has no power_density() method: give "
                    f"power_density(stepper) -> W/cm^3 on the neutronics cells")


def _checked_tolerances(tolerances) -> dict:
    out = dict(DEFAULT_TOLERANCES)
    for name, value in dict(tolerances or {}).items():
        if name not in out:
            raise KeyError(f"no field {name!r}; tolerances are given for {FEEDBACK_FIELDS}")
        out[name] = float(value)
    if any(not v > 0.0 for v in out.values()):
        raise ValueError("tolerances must be positive")
    return out


def _checked_fill(fill) -> dict:
    missing = [name for name in FEEDBACK_FIELDS if name not in fill]
    if missing:
        raise KeyError(f"fill needs a value for each of {FEEDBACK_FIELDS}; missing {missing}")
    return {name: fill[name] for name in FEEDBACK_FIELDS}


def _checked_setup(thermal, channel_map, relaxation, max_iterations):
    shape = getattr(getattr(thermal, "problem", None), "shape", None)
    if shape is not None and tuple(shape) != tuple(channel_map.th_shape):
        raise ValueError(f"the map has (n_channels, n_cells) = {channel_map.th_shape}, the "
                         f"thermal problem {tuple(shape)}")
    if not 0.0 < float(relaxation) < 2.0:
        raise ValueError("relaxation must lie in (0, 2)")
    if int(max_iterations) < 1:
        raise ValueError("max_iterations must be 1 or more")


def _fields(values, shape) -> dict:
    out = {}
    for name in FEEDBACK_FIELDS:
        a = np.array(values[name], dtype=float, copy=True)
        if a.shape != tuple(shape):
            raise ValueError(f"{name} has shape {a.shape}, the TH mesh {tuple(shape)}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} is not finite")
        out[name] = a
    return out


def _residual(g, x) -> dict:
    return {name: float(np.max(np.abs(g[name] - x[name]))) for name in FEEDBACK_FIELDS}


def _within(residual, tolerances) -> bool:
    return all(residual[name] <= tolerances[name] for name in FEEDBACK_FIELDS)


def _balance(thermal) -> float:
    return float(thermal.balance()) if callable(getattr(thermal, "balance", None)) \
        else float("nan")


class _Mixer:
    """The next iterate from ``x`` and ``G(x)``: constant relaxation, or
    (depth > 1) Anderson on the fields stacked and divided by their
    tolerances."""

    def __init__(self, tolerances: dict, relaxation: float, anderson_depth: int):
        self.scale = tolerances
        self.relaxation = float(relaxation)
        self.anderson = (AndersonAccelerator(depth=int(anderson_depth), beta=self.relaxation)
                         if int(anderson_depth) > 1 else None)

    def reset(self) -> None:
        if self.anderson is not None:
            self.anderson.reset()

    def _stacked(self, fields) -> np.ndarray:
        return np.concatenate([fields[name].ravel() / self.scale[name]
                               for name in FEEDBACK_FIELDS])

    def __call__(self, x: dict, g: dict) -> dict:
        if self.anderson is None:
            w = self.relaxation
            return {name: w * g[name] + (1.0 - w) * x[name] for name in FEEDBACK_FIELDS}
        new = self.anderson.step(self._stacked(x), self._stacked(g))
        out, start = {}, 0
        for name in FEEDBACK_FIELDS:
            stop = start + x[name].size
            out[name] = (new[start:stop] * self.scale[name]).reshape(x[name].shape)
            start = stop
        return out


def apply_feedback(neutronics, fields, channel_map, fill) -> None:
    """Hand the three TH fields (on the TH mesh) to a neutronics stepper as
    cell fields: ``neutronics.set_input(name, channel_map.to_cells(
    fields[name], fill[name]))`` for each name of ``FEEDBACK_FIELDS``. The
    mapping step of both hosts; a caller uses it to give a transient stepper
    the steady fields before its ``initialize()``."""
    for name in FEEDBACK_FIELDS:
        neutronics.set_input(name, channel_map.to_cells(fields[name], fill[name]))


def _monitored(monitor, neutronics, thermal) -> dict:
    return {} if monitor is None else dict(monitor(neutronics, thermal))


def _neutronics_pass(neutronics, channel_map, fill, read, x, advance):
    """The neutronics with the TH fields ``x``: (q on the cells, P on the TH
    mesh, the result of ``advance()``, wall seconds)."""
    t0 = time.perf_counter()
    apply_feedback(neutronics, x, channel_map, fill)
    info = advance()
    q = np.array(asnumpy(read(neutronics)), dtype=float, copy=True)
    power = channel_map.to_channels(q)
    return q, power, info, time.perf_counter() - t0


def _thermal_pass(thermal, power, advance):
    """The thermal solver with ``power``: (its three fields, wall seconds)."""
    t0 = time.perf_counter()
    thermal.set_input("power", power)
    advance()
    g = _fields(thermal.feedback(), power.shape)
    return g, time.perf_counter() - t0


# ---- steady state ------------------------------------------------------------------------
def coupled_steady(neutronics, thermal, channel_map, *, fill: dict,
                   power_density: Callable | None = None, x0: dict | None = None,
                   tolerances: dict | None = None, relaxation: float = 1.0,
                   anderson_depth: int = 0, max_iterations: int = 50,
                   pseudo_dt: float = 1.0, monitor: Callable | None = None,
                   verbose: bool = False) -> CoupledSteadyResult:
    """The coupled steady state as a fixed point on the TH fields (see the
    module docstring).

    neutronics : a steady stepper with ``set_input(name, cell_field)`` and
        ``advance(dt)`` (for example :class:`garnet.steady_steppers.EigenStepper`,
        whose ``problem_at(inputs)`` receives ``fuel_temperature``,
        ``coolant_temperature`` and ``coolant_density`` on the cells). Its
        ``k_eff`` and ``flux`` attributes, if it has them, go into the result.
    thermal : a :class:`~garnet.th.participant.ThermalParticipant` in steady
        mode.
    channel_map : the :class:`~garnet.th.mapping.ChannelMap` of the two meshes.
    fill : field name -> value on the neutronics cells without a channel (a
        scalar or a cell field), for each of the three fields.
    power_density : ``power_density(stepper) -> W/cm^3`` on the neutronics
        cells; default the stepper's own ``power_density()`` method
        (``EigenStepper``: normalized to its ``total_power``).
    x0 : the starting fields on the TH mesh. Default: the participant's
        present fields if it has a solution, otherwise its response to zero
        power (one more thermal solve; every temperature at the inlet value).
    tolerances : field name -> absolute tolerance of ``max |G(x) - x|``;
        defaults 0.01 K (fuel), 0.001 K (coolant), 0.01 kg/m^3. They must
        stay above what the two solvers resolve with their own stopping
        tests: below that the residual falls at the rate of the neutronics
        solver's iteration and no longer of the coupling (measured with the
        diffusion eigenvalue solver at its stepper's default tolerances:
        below about 5e-7 K in the fuel temperature).
    relaxation : ``omega`` of the constant relaxation, or the mixing factor
        of the Anderson step.
    anderson_depth : more than 1 switches to Anderson acceleration over that
        many iterates.
    max_iterations : the result says ``converged = False`` if the residual
        test is not met after this many iterations; nothing is raised.
    pseudo_dt : the pseudo-time step of both solvers for one iteration.
    monitor : ``monitor(neutronics, thermal) -> dict`` of scalars, called
        once after each iteration; the dict goes into that iteration's
        ``SteadyIteration.monitor`` (for example the boron of a critical
        boron search).

    Returns a :class:`CoupledSteadyResult`, an evaluated state. A
    :class:`~garnet.th.participant.ThermalSolveError` of the participant is
    not caught.
    """
    read = _reader(neutronics, power_density)
    tol = _checked_tolerances(tolerances)
    fill = _checked_fill(fill)
    _checked_setup(thermal, channel_map, relaxation, max_iterations)
    if getattr(thermal, "mode", "steady") != "steady":
        raise RuntimeError("coupled_steady needs the thermal participant in steady mode")
    shape = channel_map.th_shape
    started = time.perf_counter()
    if x0 is not None:
        x = _fields(x0, shape)
    else:
        if not getattr(thermal, "fields", ()):
            thermal.set_input("power", np.zeros(shape))
            thermal.advance(pseudo_dt)
        x = _fields(thermal.feedback(), shape)

    mixer = _Mixer(tol, relaxation, anderson_depth)
    history: list = []
    converged = False
    evaluated = g = q = power = None
    for n in range(1, int(max_iterations) + 1):
        q, power, info, seconds_n = _neutronics_pass(
            neutronics, channel_map, fill, read, x, lambda: neutronics.advance(pseudo_dt))
        g, seconds_t = _thermal_pass(thermal, power, lambda: thermal.advance(pseudo_dt))
        evaluated = x
        residual = _residual(g, x)
        k = getattr(info, "k_eff", None)
        if k is None:
            k = getattr(neutronics, "k_eff", None)
        unmapped = (channel_map.unmapped_power(q) if channel_map.cell_volume is not None
                    else float("nan"))
        history.append(SteadyIteration(None if k is None else float(k), residual,
                                       float(power.sum()), unmapped, _balance(thermal),
                                       seconds_n, seconds_t,
                                       _monitored(monitor, neutronics, thermal)))
        if verbose:
            print(f"  coupling {n:3d}  k = {history[-1].k_eff}  residual "
                  + "  ".join(f"{residual[name]:.3e}" for name in FEEDBACK_FIELDS)
                  + f"  P = {power.sum():.6e} W", flush=True)
        if _within(residual, tol):
            converged = True
            break
        x = mixer(x, g)

    last = history[-1]
    flux = getattr(neutronics, "flux", None)
    if callable(getattr(flux, "copy", None)):
        flux = flux.copy()
    return CoupledSteadyResult(
        converged=converged, iterations=len(history), k_eff=last.k_eff,
        fields={name: evaluated[name].copy() for name in FEEDBACK_FIELDS}, response=g,
        residual=dict(last.residual), power=power, power_density=q, flux=flux,
        history=history, tolerances=tol, seconds=time.perf_counter() - started)


# ---- transient ---------------------------------------------------------------------------
def coupled_transient(neutronics, thermal, channel_map, *, fill: dict, window: float,
                      n_windows: int | None = None, t_end: float | None = None,
                      scheme: str = "implicit", power: str = "end",
                      power_density: Callable | None = None, tolerances: dict | None = None,
                      relaxation: float = 1.0, anderson_depth: int = 0,
                      max_iterations: int = 30, neutronics_max_step: float | None = None,
                      thermal_max_step: float | None = None,
                      monitor: Callable | None = None,
                      on_window: Callable | None = None,
                      verbose: bool = False) -> CoupledTransientResult:
    """March both solvers in windows of width ``window`` (see the module
    docstring for the two schemes and for the power a window's thermal step
    receives).

    neutronics : a transient stepper (:class:`garnet.rollback.Steppable` with
        ``set_input``), initialized at the start time; its ``problem_at``
        receives the three fields on the cells.
    thermal : a :class:`~garnet.th.participant.ThermalParticipant` holding the
        initial state, after ``start_transient()``.
    window, n_windows, t_end : the window width in s, and either the number
        of windows or the end time on the neutronics clock (a whole number
        of windows from its present time).
    scheme : ``"implicit"`` or ``"explicit"``.
    power : ``"end"`` (the mapped power at the end of the window) or
        ``"mean"`` (the mean of the mapped powers at its start and end).
    power_density, fill, tolerances, relaxation, anderson_depth : as in
        :func:`coupled_steady`; the last three act inside an implicit window.
    max_iterations : passes over an implicit window. A window that has not
        met the residual test by then is accepted as it is and recorded with
        ``converged = False``.
    neutronics_max_step, thermal_max_step : each solver's own step limit
        inside a window (equal sub-steps, inputs held).
    monitor : as in :func:`coupled_steady`, called once after each accepted
        window; the dict goes into ``CoupledWindow.monitor``.
    on_window : ``on_window(window)`` with the :class:`CoupledWindow`, called
        as soon as each window is accepted and recorded (for progress lines);
        default None. It must not change the solvers.

    Returns a :class:`CoupledTransientResult` with one :class:`CoupledWindow`
    for each window: time, total power, iterations, peak fuel temperature.
    If a solver raises inside a window, both are rolled back to the start of
    that window, the window is closed, and the exception is raised again.
    """
    if scheme not in ("implicit", "explicit"):
        raise ValueError("scheme must be 'implicit' or 'explicit'")
    if power not in ("end", "mean"):
        raise ValueError("power must be 'end' or 'mean'")
    read = _reader(neutronics, power_density)
    tol = _checked_tolerances(tolerances)
    fill = _checked_fill(fill)
    _checked_setup(thermal, channel_map, relaxation, max_iterations)
    if getattr(thermal, "mode", "transient") != "transient":
        raise RuntimeError("coupled_transient needs the thermal participant in transient mode: "
                           "call start_transient() on its steady state first")
    window = float(window)
    if not window > 0.0:
        raise ValueError("the window width must be positive")
    if (n_windows is None) == (t_end is None):
        raise ValueError("give exactly one of n_windows and t_end")
    if n_windows is None:
        span = float(t_end) - float(neutronics.time)
        n_windows = int(round(span / window))
        if n_windows < 1 or abs(n_windows * window - span) > 1e-9 * max(abs(span), window):
            raise ValueError(f"t_end - time = {span!r} s is not a whole number of windows of "
                             f"{window!r} s")
    if int(n_windows) < 1:
        raise ValueError("n_windows must be 1 or more")

    shape = channel_map.th_shape
    started = time.perf_counter()
    controllers = (RollbackController(neutronics, max_step=neutronics_max_step),
                   RollbackController(thermal, max_step=thermal_max_step))
    ctl_n, ctl_t = controllers
    mixer = _Mixer(tol, relaxation, anderson_depth)
    passes = int(max_iterations) if scheme == "implicit" else 1
    x_start = _fields(thermal.feedback(), shape)
    p_start = channel_map.to_channels(read(neutronics)) if power == "mean" else None
    windows: list = []
    p_end = None
    for _ in range(int(n_windows)):
        t0 = float(neutronics.time)
        seconds_n = seconds_t = 0.0
        try:
            ctl_n.begin_window(window)
            ctl_t.begin_window(window)
            mixer.reset()
            x, converged = x_start, scheme == "explicit"
            for iteration in range(1, passes + 1):
                if iteration > 1:
                    ctl_n.retry_window()
                    ctl_t.retry_window()
                _, p_end, _, dt_n = _neutronics_pass(neutronics, channel_map, fill, read, x,
                                                     ctl_n.advance_window)
                p_thermal = p_end if power == "end" else 0.5 * (p_start + p_end)
                g, dt_t = _thermal_pass(thermal, p_thermal, ctl_t.advance_window)
                seconds_n, seconds_t = seconds_n + dt_n, seconds_t + dt_t
                residual = _residual(g, x)
                if scheme == "explicit":
                    break
                if _within(residual, tol):
                    converged = True
                    break
                if iteration < passes:
                    x = mixer(x, g)
            ctl_n.accept_window()
            ctl_t.accept_window()
        except Exception:
            for ctl in controllers:
                if ctl.has():
                    ctl.abort_window()
            raise
        windows.append(CoupledWindow(
            t_start=t0, time=float(neutronics.time), iterations=iteration, converged=converged,
            power=float(p_end.sum()), thermal_power=float(p_thermal.sum()),
            peak_fuel_temperature=float(np.max(g["fuel_temperature"])), residual=residual,
            balance=_balance(thermal), neutronics_seconds=seconds_n, thermal_seconds=seconds_t,
            monitor=_monitored(monitor, neutronics, thermal)))
        if verbose:
            w = windows[-1]
            print(f"  window to t = {w.time:.6g} s  {w.iterations} pass(es)  "
                  f"P = {w.power:.6e} W  fuel up to {w.peak_fuel_temperature:.2f} K",
                  flush=True)
        if on_window is not None:
            on_window(windows[-1])
        x_start, p_start = g, p_end
    return CoupledTransientResult(scheme=scheme, power_rule=power, windows=windows,
                                  fields=x_start, power=p_end,
                                  seconds=time.perf_counter() - started)
