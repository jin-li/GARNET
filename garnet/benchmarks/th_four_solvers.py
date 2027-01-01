"""Test problem TP1 of docs/th_coupling.md, section 8: one fuel assembly of the
NEACRP core coupled with each of the four thermal-hydraulic adapters through
the same host calls, judged by the criteria TP1-1 ... TP1-11.

The problem
-----------
:func:`garnet.benchmarks.neacrp.build_neacrp_assembly` of case A2 at position
(0, 1) of the quarter-core map (an unrodded fuel assembly): the assembly with
its axial reflectors, reflective on its four sides, at the rated power of one
assembly (2775 MW / 157 = 17.675 MW). Radial mesh ``refine = 1`` (2 x 2 cells:
the assembly is homogeneous, so this is as coarse as the model allows), nz = 57.
Thermal side: ``model.thermal_problem()``, one channel with the benchmark's
thermal data on the benchmark's 16 fuel layers, the same thermal mesh the core
driver :mod:`garnet.benchmarks.neacrp_coupled` uses.

Steady state: :func:`garnet.th.coupled_steady` with the critical boron stepper
and the host's defaults (tolerances, relaxation 1, no Anderson), at most
``MAX_ITERATIONS`` iterations; the boron comes through the monitor.

Transients: 2 s in implicit windows of 50 ms (:func:`garnet.th.
coupled_transient` with the host's default tolerances and ``max_iterations``),
each run from its own steady state, the neutronics one BDF2 step per window:

* event ``i``: the boron concentration changed at t = 0 by ``BORON_STEP_PPM``
  (a reactivity step of +0.25 $, sized ONCE on the internal solver's steady
  state with the TH fields frozen, :func:`size_boron_step`); every adapter gets
  the same change of ppm from its own critical boron. The NEACRP transient
  stepper takes the boron of the model and the rod of the ejection, so the
  event is wrapped here (:class:`BoronStepStepper`), without a change to
  neacrp.py: the cross sections and the power edit use ``boron + step`` for
  t > 0, and the rods stay where they are (this assembly has none);
* event ``ii``: the inlet temperature lowered by 5 K at t = 0
  (``thermal.set_input("inlet_temperature", ...)`` before the first window;
  the input is part of the participant's checkpoint, so every repeated window
  keeps it).

Runs (``RUNS``), each one participant from :func:`garnet.th.adapters.make`,
except the matched internal solver:

====================  ==================================================================
``internal``          GARNET's solver, defaults
``rattle``            the Rattle engine, defaults
``moose_thm``         MOOSE THM through a spool (options ``runner``, ``work_dir``)
``genfoam``           GeN-Foam through a spool, solids at ``SOLID_REFERENCE`` (900 K,
                      600 K), otherwise its defaults (``coolant="mean"``)
``genfoam_cell``      the same with ``coolant="cell"``: the coolant output at GeN-Foam's
                      own cell values, the convention of its upwind scheme
``internal_matched``  GARNET's solver given GeN-Foam's declared model
                      (:func:`matched_internal`): the solid laws replaced by the constants
                      GeN-Foam derives from them, upwind coolant (``omega = 1``; the
                      default ``omega_t = 1`` already is), and the transient in GeN-Foam's
                      own steps of at most its ``max_time_step`` (0.01 s)
====================  ==================================================================

TP1-5 and TP1-9 judge ``genfoam_cell`` against ``internal_matched``: with
``omega = 1`` the internal solver's rod sees, and its output reports, the water
leaving a cell, which is what GeN-Foam's upwind cell value is; that pairing is
the one of ``test_code_to_code_on_the_reference_problem`` in
tests/benchmarks/test_th_genfoam.py. The GeN-Foam default (``coolant="mean"``)
reports the coolant at the cell's mean enthalpy while its rod sees the cell
value, which no internal option reproduces; its differences from the matched
solver are given beside the criteria, not judged.

Edits (:func:`garnet.benchmarks.neacrp_coupled.edits`): fission power,
Doppler temperature (fuel-volume weighted ``0.3 T_centre + 0.7 T_surface``),
mixed outlet temperature.

TP1-11: every window's ``converged`` from the host's records, the passes of
every window, a rollback probe of each participant (save, a window's step,
restore, the same step again: the two outputs compared) and for every adapter
event (i) run a second time from the same steady state: the two power
histories compared (``deterministic`` adapters: bit-equal).

Command line (from the GARNET folder)::

    python -m garnet.benchmarks.th_four_solvers size --out DIR/size.json
    python -m garnet.benchmarks.th_four_solvers run internal --out-dir DIR
    python -m garnet.benchmarks.th_four_solvers run moose_thm --out-dir DIR \\
        --adapter-option runner=spool:SPOOL_FOLDER \\
        --adapter-option work_dir=CASE_FOLDER
    python -m garnet.benchmarks.th_four_solvers report DIR

A run whose adapter cannot be built (no live worker in its spool folder)
writes a record with ``status = "not run"`` and the reason; its criteria then
say "not run".
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..backend import asnumpy
from .neacrp import (TRANSIENT_KWARGS, TRANSIENT_STEADY_KWARGS, NEACRPTransientStepper,
                     build_neacrp_assembly)
from .neacrp_coupled import (FIELDS, STARTED_AT_IMPORT, _boron_monitor, _plain, _water, edits,
                             parse_adapter_options, resolve_adapter_options, versions,
                             write_record)

CASE = "A2"
POSITION = (0, 1)
REFINE = 1
NZ = 57
#: the host's limit of steady iterations; TP1-1 allows 30
MAX_ITERATIONS = 50
WINDOW = 0.05
T_END = 2.0
#: where GeN-Foam's constant solids are evaluated (K)
SOLID_REFERENCE = {"fuel": 900.0, "clad": 600.0}
#: GeN-Foam's default max_time_step (s), the matched solver's thermal step
GENFOAM_TIME_STEP = 0.01
TARGET_DOLLARS = 0.25
#: ppm: the change of boron of event (i), fixed ONCE on 2026-12-25 by
#: size_boron_step() on the internal solver's steady state (critical boron
#: 446.3638 ppm): -22.81 ppm gives +0.24996 $ (189.97 pcm, beta 760 pcm) with
#: the TH fields frozen (command ``size``; vv/verification/th-coupling/four-solvers.md)
BORON_STEP_PPM = -22.81
INLET_STEP_K = -5.0
EVENTS = ("i", "ii")
#: times (s) at which the power histories are tabulated
TABLE_TIMES = (0.1, 0.5, 1.0, 2.0)
RECORD_FORMAT = "tp1-1"
FILE_BASED = ("moose_thm", "genfoam", "genfoam_cell")
CELSIUS = 273.15


# ---- the runs ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Run:
    name: str                          # the run's name in the records
    adapter: str                       # the adapter's name in garnet.th.adapters
    options: dict = field(default_factory=dict)   # fixed options of this run
    file_based: bool = False


RUNS = {
    "internal": Run("internal", "internal"),
    "rattle": Run("rattle", "rattle"),
    "moose_thm": Run("moose_thm", "moose_thm", file_based=True),
    "genfoam": Run("genfoam", "genfoam", dict(solid_reference_temperature=SOLID_REFERENCE),
                   file_based=True),
    "genfoam_cell": Run("genfoam_cell", "genfoam",
                        dict(solid_reference_temperature=SOLID_REFERENCE, coolant="cell"),
                        file_based=True),
    "internal_matched": Run("internal_matched", "internal",
                            dict(omega=1.0, max_time_step=GENFOAM_TIME_STEP)),
    "internal_matched_mean": Run("internal_matched_mean", "internal",
                                 dict(omega=1.0, max_time_step=GENFOAM_TIME_STEP)),
}


def build_model():
    """The one-assembly model of TP1 (a new one: the boron search writes into it)."""
    return build_neacrp_assembly(CASE, POSITION, refine=REFINE, nz=NZ)


def constant_solids(problem, reference=SOLID_REFERENCE) -> dict:
    """The constants GeN-Foam's adapter puts in place of the problem's solid
    laws (``GeNFoamParticipant._constant_solids``): each law evaluated at the
    reference temperature of its solid."""
    from ..th import evaluate, is_constant
    out = {}
    for part in ("fuel", "clad"):
        solid = getattr(problem.rod, part)
        for law_name, key in (("conductivity", "k"), ("volumetric_heat_capacity", "rhocp")):
            law = getattr(solid, law_name)
            out[f"{part}_{key}"] = (float(law) if is_constant(law)
                                    else float(evaluate(law, float(reference[part]))))
    return out


def constant_problem(problem, reference=SOLID_REFERENCE):
    """``problem`` with GeN-Foam's constant solids."""
    from ..th import Rod, Solid
    c = constant_solids(problem, reference)
    rod = Rod(**{**problem.rod.__dict__, "fuel": Solid(c["fuel_k"], c["fuel_rhocp"]),
                 "clad": Solid(c["clad_k"], c["clad_rhocp"])})
    return problem.with_(rod=rod)


def _matched_class():
    from ..th.adapters.internal import InternalParticipant

    class MatchedInternalParticipant(InternalParticipant):
        """GARNET's solver with a transient step cut into equal steps of at
        most ``max_time_step`` (inputs held), as GeN-Foam's adapter cuts one
        ``advance``: ``ceil(dt / max_time_step)`` implicit Euler steps."""

        name = "internal_matched"

        def __init__(self, problem, *, max_time_step: float, **options):
            super().__init__(problem, **options)
            self.max_time_step = float(max_time_step)
            self.limitations = tuple(self.limitations) + (
                f"transient: equal steps of at most {self.max_time_step:g} s in each advance",)

        def _step(self, state, inputs, dt):
            n = max(1, int(math.ceil(dt / self.max_time_step * (1.0 - 1e-12))))
            fields = None
            for _ in range(n):
                state, fields = self.solver.step(state, inputs["power"], dt / n,
                                                 inputs["mass_flow"],
                                                 inputs["inlet_temperature"])
            return state, self._host(fields)

        def checkpoint_fingerprint(self) -> dict:
            return dict(super().checkpoint_fingerprint(), max_time_step=self.max_time_step)

    return MatchedInternalParticipant


def _matched_mean_class():
    from ..th.water import LiquidWater
    base = _matched_class()

    class MatchedMeanParticipant(base):
        """The matched solver whose coolant outputs are rebuilt at the mean
        enthalpy of each cell (TP1-5b, TP1-9b): for cell k the enthalpy
        entering it (the first cell: the enthalpy at the inlet temperature of
        the solve) and the enthalpy leaving it, both from the solver's face
        enthalpies; ``coolant_temperature`` the IF97 temperature at their mean
        and the problem's pressure, ``coolant_density`` the IF97 density at
        that temperature (garnet.th.water.LiquidWater). Nothing else changes:
        the rod still exchanges heat with the water leaving the cell
        (``omega = 1``), and the outlet outputs are the solver's. Built here
        from GARNET's water functions, independently of the GeN-Foam
        adapter's own rebuild. The checkpoint is the base class's: the
        rebuilt outputs are stored with the state like any output."""

        name = "internal_matched_mean"

        def __init__(self, problem, **options):
            super().__init__(problem, **options)
            self._liquid = LiquidWater(problem.pressure)
            self.limitations = tuple(self.limitations) + (
                "coolant_temperature and coolant_density are rebuilt at the mean of the "
                "enthalpies entering and leaving each cell; the rod's sink stays the water "
                "leaving the cell",)

        def _rebuilt(self, state, outputs, inputs):
            hf = np.asarray(asnumpy(state["enthalpy"]), dtype=float)       # (nz + 1, nch)
            h_in = self._liquid.enthalpy(np.asarray(inputs["inlet_temperature"], dtype=float))
            entering = np.concatenate([np.reshape(h_in, (1, -1)), hf[1:-1]], axis=0)
            mean = 0.5 * (entering + hf[1:])
            t = self._liquid.temperature(mean.T)
            out = dict(outputs)
            out["coolant_temperature"] = t
            out["coolant_density"] = self._liquid.density(t)
            return out

        def _solve_steady(self, inputs):
            state, outputs = super()._solve_steady(inputs)
            return state, self._rebuilt(state, outputs, inputs)

        def _step(self, state, inputs, dt):
            state, outputs = super()._step(state, inputs, dt)
            return state, self._rebuilt(state, outputs, inputs)

    return MatchedMeanParticipant


def matched_internal(problem, *, omega=1.0, max_time_step=GENFOAM_TIME_STEP,
                     reference=SOLID_REFERENCE, mean_coolant=False):
    """GARNET's solver with GeN-Foam's declared model: constant solids at
    ``reference``, upwind coolant, GeN-Foam's transient steps; with
    ``mean_coolant`` its coolant outputs rebuilt at each cell's mean
    enthalpy (:func:`_matched_mean_class`)."""
    cls = _matched_mean_class() if mean_coolant else _matched_class()
    return cls(constant_problem(problem, reference), omega=omega,
               max_time_step=max_time_step)


def make_participant(run: str, problem, adapter_options=None):
    """The participant of run ``run`` for ``problem``. ``adapter_options``:
    added to the run's own (``runner`` as ``"spool:FOLDER"`` is resolved and
    refused without a live worker, as in neacrp_coupled)."""
    spec = RUNS[run]
    options = {**spec.options, **parse_adapter_options(adapter_options)}
    if run in ("internal_matched", "internal_matched_mean"):
        return matched_internal(problem, omega=options.get("omega", 1.0),
                                max_time_step=options.get("max_time_step", GENFOAM_TIME_STEP),
                                mean_coolant=run == "internal_matched_mean")
    from ..th.adapters import make
    return make(spec.adapter, problem, **resolve_adapter_options(options))


# ---- steady state ------------------------------------------------------------------------
@dataclass
class Steady:
    run: str
    model: object
    problem: object
    thermal: object
    channel_map: object
    result: object
    fill: dict
    boron: float
    edits: dict
    costs: dict
    thermal_state: dict


def steady_state(run: str, adapter_options=None, *, participant=None,
                 verbose=False) -> Steady:
    """The coupled steady state with the critical boron search for ``run``.
    Host call: ``coupled_steady`` with its default tolerances, relaxation
    and mixing, ``max_iterations = MAX_ITERATIONS``."""
    from ..th import ChannelMap, coupled_steady
    model = build_model()
    problem = model.thermal_problem()
    thermal = participant if participant is not None else make_participant(
        run, problem, adapter_options)
    cmap = ChannelMap.from_grid(model.grid, model.channel, problem.z_faces,
                                z_offset=model.heated_bottom)
    neutronics = model.critical_boron_stepper()
    fill = {name: np.nan for name in FIELDS}
    result = coupled_steady(neutronics, thermal, cmap, fill=fill,
                            max_iterations=MAX_ITERATIONS, monitor=_boron_monitor,
                            verbose=verbose)
    ed = edits(model, thermal, cmap, result.power_density, _water(problem))
    t = [h.thermal_seconds for h in result.history]
    costs = dict(seconds=result.seconds, iterations=result.iterations,
                 eigen_solves=len(neutronics.solve_log),
                 neutronics_seconds=float(sum(h.neutronics_seconds for h in result.history)),
                 thermal_seconds=float(np.sum(t)), thermal_seconds_per_solve=float(np.mean(t)),
                 thermal_seconds_max=float(np.max(t)))
    return Steady(run=run, model=model, problem=problem, thermal=thermal, channel_map=cmap,
                  result=result, fill=fill, boron=float(result.history[-1].monitor["boron"]),
                  edits=ed, costs=costs, thermal_state=thermal.save_state())


# ---- event (i): the boron step -----------------------------------------------------------
class BoronStepStepper(NEACRPTransientStepper):
    """The NEACRP transient stepper with the boron changed by ``boron_step``
    (ppm) for t > 0 and the rods held at their initial positions. The cross
    sections of the steps and the power edit use the same function, so the
    edit at t = 0 is that of the steady boron."""

    def __init__(self, model, solver, *, boron_step: float = 0.0, **options):
        super().__init__(model, solver, **options)
        self.boron0 = float(model.boron)
        self.boron_step = float(boron_step)

    def boron_at(self, t: float) -> float:
        return self.boron0 + (self.boron_step if float(t) > 1e-12 else 0.0)

    def problem_at_time(self, t, inputs=None):
        return self.model.materials_at(inputs, boron=self.boron_at(t),
                                       bank_steps=self.model.initial_bank_steps)


def transient_stepper(model, boron_step=0.0, time_scheme="bdf2") -> BoronStepStepper:
    """As ``model.transient_stepper`` (same solver and defaults), with the
    boron step of :class:`BoronStepStepper`."""
    from ..transient import TransientSolver
    solver = TransientSolver(model.grid, None, model.kinetics, bc=model.bc, device="cpu",
                             active=model.active, mask_bc=model.mask_bc)
    stepper = BoronStepStepper(model, solver, boron_step=boron_step,
                               steady_kwargs=dict(TRANSIENT_STEADY_KWARGS),
                               **{**TRANSIENT_KWARGS, "time_scheme": time_scheme})
    stepper.set_problem(stepper.problem_at_time, with_inputs=True)
    return stepper


def reactivity_dollars(steady: Steady, boron_step: float) -> dict:
    """Static reactivity of a boron change at the steady state with the TH
    fields frozen (the thermal response), with the tolerances of a
    transient's initial state: ``(1/k0 - 1/k1) / beta``."""
    model, cmap = steady.model, steady.channel_map
    cells = {n: cmap.to_cells(steady.result.response[n], steady.fill[n]) for n in FIELDS}
    b0 = steady.boron
    k0 = float(model.solve(cells, boron=b0, **TRANSIENT_STEADY_KWARGS)[0].k_eff)
    k1 = float(model.solve(cells, boron=b0 + boron_step, **TRANSIENT_STEADY_KWARGS)[0].k_eff)
    beta = float(np.sum(model.kinetics.beta))
    rho = 1.0 / k0 - 1.0 / k1
    return dict(boron=b0, boron_step=float(boron_step), k0=k0, k1=k1, beta=beta,
                rho=rho, pcm=1e5 * rho, dollars=rho / beta)


def size_boron_step(steady: Steady | None = None, target=TARGET_DOLLARS, tol=1e-4):
    """The boron change (ppm) that gives ``target`` dollars with the TH fields
    frozen, by the secant rule, on the internal solver's steady state; then
    rounded to 0.01 ppm and evaluated again. Returns a dict."""
    steady = steady or steady_state("internal")
    if steady.run != "internal":
        raise ValueError("the boron step is sized on the internal solver's steady state")
    points = []
    db = -20.0
    for _ in range(12):
        r = reactivity_dollars(steady, db)
        points.append((db, r["dollars"]))
        if abs(r["dollars"] - target) <= tol:
            break
        if len(points) == 1:
            db2 = db * target / r["dollars"]
        else:
            (x0, y0), (x1, y1) = points[-2], points[-1]
            db2 = x1 + (target - y1) * (x1 - x0) / (y1 - y0)
        db = db2
    rounded = round(db, 2)
    final = reactivity_dollars(steady, rounded)
    return dict(boron_step_ppm=rounded, dollars=final["dollars"], pcm=final["pcm"],
                beta=final["beta"], k0=final["k0"], k1=final["k1"],
                critical_boron_ppm=steady.boron, search=points, target=target,
                within_0_02=abs(final["dollars"] - target) <= 0.02)


# ---- transients --------------------------------------------------------------------------
@dataclass
class Transient:
    run: str
    event: str
    history: list
    results: object
    costs: dict
    rollback_probe: dict | None = None
    inlet_before: list | None = None   # K: the participant's inlet input before the event
    inlet_after: list | None = None    # K: and after it (the value every window used)


def _rollback_probe(thermal, power, dt) -> dict:
    """Save, one step of ``dt`` with ``power`` (the steady power + 10 % in
    :func:`transient`, so that the step changes the state), restore, the same
    step again:
    the largest difference of the feedback fields between the two steps."""
    snap = thermal.save_state()
    thermal.set_input("power", power)
    thermal.advance(dt)
    a = thermal.feedback()
    thermal.restore_state(snap)
    thermal.set_input("power", power)
    thermal.advance(dt)
    b = thermal.feedback()
    thermal.restore_state(snap)
    return {n: float(np.max(np.abs(np.asarray(a[n]) - np.asarray(b[n])))) for n in FIELDS}


def transient(steady: Steady, event: str, *, boron_step=None, window=WINDOW, t_end=T_END,
              probe=False, thermal_max_step=None, verbose=False) -> Transient:
    """Event ``"i"`` (boron step) or ``"ii"`` (inlet 5 K lower) from
    ``steady``: the participant is put back to its steady state first.
    Host call: ``coupled_transient`` implicit, windows of ``window``, its
    default tolerances and ``max_iterations``."""
    from ..th import apply_feedback, coupled_transient
    if event not in EVENTS:
        raise ValueError(f"event must be one of {EVENTS}")
    db = (BORON_STEP_PPM if boron_step is None else float(boron_step)) if event == "i" else 0.0
    if db is None:
        raise RuntimeError("the boron step is not sized: run size_boron_step() first")
    model, thermal, cmap, fill = steady.model, steady.thermal, steady.channel_map, steady.fill
    model.boron = steady.boron
    water = _water(steady.problem)
    t0 = time.perf_counter()
    thermal.restore_state(steady.thermal_state)
    thermal.start_transient(time=0.0)
    inlet_before = np.array(thermal.inputs["inlet_temperature"], dtype=float)
    if event == "ii":
        thermal.set_input("inlet_temperature",
                          np.asarray(steady.problem.inlet_temperature, dtype=float) + INLET_STEP_K)
    inlet_after = np.array(thermal.inputs["inlet_temperature"], dtype=float)
    stepper = transient_stepper(model, boron_step=db)
    apply_feedback(stepper, steady.result.response, cmap, fill)
    stepper.initialize(window)
    init_seconds = time.perf_counter() - t0
    probe_result = None
    if probe:
        probe_result = _rollback_probe(thermal, 1.1 * np.asarray(steady.result.power), window)

    def row():
        e = edits(model, thermal, cmap, stepper.power_density(), water)
        e.update(time=float(stepper.time), boron=stepper.boron_at(stepper.time),
                 inlet_temperature_K=float(np.mean(thermal.inputs["inlet_temperature"])))
        out = {k: v for k, v in e.items() if isinstance(v, (float, int))}
        out["feedback"] = {k: np.asarray(v).tolist() for k, v in thermal.feedback().items()}
        return out

    history = [dict(row(), passes=0, converged=True)]
    res = coupled_transient(stepper, thermal, cmap, fill=fill, window=window, t_end=t_end,
                            scheme="implicit", thermal_max_step=thermal_max_step,
                            monitor=lambda n, t: row(), verbose=False)
    for w in res.windows:
        e = dict(w.monitor)
        e.update(time=float(w.time), passes=int(w.iterations), converged=bool(w.converged),
                 host_power_W=float(w.power), neutronics_seconds=float(w.neutronics_seconds),
                 thermal_seconds=float(w.thermal_seconds),
                 residual={k: float(v) for k, v in w.residual.items()})
        history.append(e)
        if verbose:
            print(f"  {steady.run} ({event}) t = {e['time']:.3f} s  P = "
                  f"{100 * e['power_fraction']:.5f} %  passes {e['passes']}  "
                  f"Tdop {e['doppler_K']:.3f} K  {e['thermal_seconds']:.2f} s TH", flush=True)
    rows = history[1:]
    passes = sum(h["passes"] for h in rows)
    th = float(sum(h["thermal_seconds"] for h in rows))
    costs = dict(initialize_seconds=init_seconds, seconds=res.seconds, windows=len(rows),
                 passes=passes, passes_per_window=passes / max(len(rows), 1),
                 thermal_seconds=th, thermal_seconds_per_step=th / max(passes, 1),
                 neutronics_seconds_per_pass=float(sum(h["neutronics_seconds"] for h in rows))
                 / max(passes, 1))
    return Transient(run=steady.run, event=event, history=history, results=res, costs=costs,
                     rollback_probe=probe_result, inlet_before=inlet_before.tolist(),
                     inlet_after=inlet_after.tolist())


# ---- records -----------------------------------------------------------------------------
def _describe(thermal) -> dict:
    out = dict(name=getattr(thermal, "name", type(thermal).__name__),
               cls=type(thermal).__name__,
               balance_tolerance=float(getattr(thermal, "balance_tolerance", float("nan"))),
               deterministic=bool(getattr(thermal, "deterministic", False)),
               limitations=list(getattr(thermal, "limitations", ())))
    solids = getattr(thermal, "_solids", None)
    if isinstance(solids, dict):
        out["constant_solids"] = {k: v for k, v in solids.items()
                                  if k not in ("replaced", "reference")}
    for key in ("omega", "max_time_step", "coolant"):
        v = getattr(thermal, key, None)
        if v is None and key == "omega":
            v = getattr(getattr(thermal, "solver", None), "omega", None)
        if isinstance(v, (int, float, str)):
            out[key] = v
    return out


def steady_record(st: Steady) -> dict:
    res = st.result
    return dict(format=RECORD_FORMAT, kind="steady", run=st.run, status="done",
                case=CASE, position=list(POSITION), refine=REFINE, nz=NZ,
                converged=res.converged, iterations=res.iterations, k_eff=res.k_eff,
                critical_boron_ppm=st.boron,
                boron_history=[h.monitor["boron"] for h in res.history],
                residual=res.residual, residual_history=res.residual_history,
                balance=float(res.history[-1].balance), tolerances=res.tolerances,
                max_iterations=MAX_ITERATIONS, edits=st.edits, costs=st.costs,
                fields={k: res.fields[k] for k in FIELDS},
                response={k: res.response[k] for k in FIELDS},
                participant=_describe(st.thermal))


def transient_record(tr: Transient, repeat=False) -> dict:
    return dict(format=RECORD_FORMAT, kind="transient", run=tr.run, event=tr.event,
                repeat=bool(repeat), status="done", window=WINDOW, t_end=T_END,
                boron_step_ppm=(BORON_STEP_PPM if tr.event == "i" else 0.0),
                inlet_step_K=(INLET_STEP_K if tr.event == "ii" else 0.0),
                applied=dict(boron_change_ppm=tr.history[1]["boron"] - tr.history[0]["boron"]
                             if len(tr.history) > 1 else None,
                             inlet_before_K=tr.inlet_before, inlet_after_K=tr.inlet_after),
                converged=tr.results.converged, history=tr.history, costs=tr.costs,
                rollback_probe=tr.rollback_probe,
                fields_end={k: tr.results.fields[k] for k in FIELDS})


def _finish(rec: dict, **extra) -> dict:
    rec = dict(rec)
    rec.update(started=STARTED_AT_IMPORT, finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               versions=versions(), **extra)
    return _plain(rec)


def run_all(run: str, out_dir, adapter_options=None, *, events=("steady", "i", "ii", "repeat"),
            verbose=False) -> list:
    """Steady state, both events and the repeat of event (i) for ``run``; a
    JSON record for each, written as soon as it is done. A participant that
    cannot be built (no live worker) gives one record ``status = "not run"``
    with the reason. Returns the file names."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    command = dict(run=run, adapter_options=parse_adapter_options(adapter_options))
    try:
        st = steady_state(run, adapter_options, verbose=verbose)
    except Exception as exc:                 # noqa: BLE001 - the reason goes into the record
        status = ("not run" if isinstance(exc, RuntimeError) and "worker" in str(exc)
                  else "failed")
        rec = _finish(dict(format=RECORD_FORMAT, kind="steady", run=run, status=status,
                           reason=f"{type(exc).__name__}: {exc}",
                           traceback=traceback.format_exc()), command=command)
        path = out_dir / f"{run}_steady.json"
        write_record(rec, path)
        print(f"{run}: {status}: {rec['reason']}", flush=True)
        return [str(path)]
    path = out_dir / f"{run}_steady.json"
    write_record(_finish(steady_record(st), command=command), path)
    written.append(str(path))
    print(f"{run}: steady {st.result}; boron {st.boron:.6f} ppm; TH "
          f"{st.costs['thermal_seconds_per_solve']:.3f} s per solve", flush=True)
    plan = [(e, False) for e in ("i", "ii") if e in events]
    if "repeat" in events:
        plan.append(("i", True))
    for event, repeat in plan:
        try:
            tr = transient(st, event, probe=not repeat, verbose=verbose)
            rec = transient_record(tr, repeat)
        except Exception as exc:             # noqa: BLE001
            rec = dict(format=RECORD_FORMAT, kind="transient", run=run, event=event,
                       repeat=repeat, status="failed", reason=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc())
            tr = None
        name = f"{run}_event_{event}" + ("_repeat" if repeat else "") + ".json"
        write_record(_finish(rec, command=command), out_dir / name)
        written.append(str(out_dir / name))
        if tr is None:
            print(f"{run}: event {event}{' repeat' if repeat else ''} FAILED: {rec['reason']}",
                  flush=True)
        else:
            p = [h["fission_power_W"] for h in tr.history]
            print(f"{run}: event {event}{' repeat' if repeat else ''}: P(2 s)/P(0) = "
                  f"{p[-1] / p[0]:.6f}, max {max(p) / p[0]:.6f}, {tr.costs['passes']} passes "
                  f"in {tr.costs['windows']} windows, converged {tr.results.converged}, "
                  f"{tr.costs['seconds']:.1f} s", flush=True)
    return written


# ---- reading the records -----------------------------------------------------------------
def read_records(folder) -> list:
    out = []
    for name in sorted(glob.glob(os.path.join(str(folder), "*.json"))):
        try:
            with open(name, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(rec, dict) and rec.get("format") == RECORD_FORMAT:
            rec.setdefault("file", os.path.basename(name))
            out.append(rec)
    return out


def _index(records) -> dict:
    """(kind, run, event, repeat) -> the last record."""
    out = {}
    for r in sorted(records, key=lambda r: r.get("finished", "")):
        key = (r.get("kind"), r.get("run"), r.get("event"), bool(r.get("repeat", False)))
        out[key] = r
    return out


def _done(r) -> bool:
    return r is not None and r.get("status") == "done"


def _why(r) -> str:
    if r is None:
        return "no record"
    return f"{r.get('status')}: {r.get('reason', '')}".strip()


# ---- criteria ----------------------------------------------------------------------------
@dataclass
class Row:
    id: str
    subject: str
    measured: str
    allowed: str
    status: str                       # "pass", "fail", "not run", "reported"


def field_differences(a: dict, b: dict) -> dict:
    return {k: float(np.max(np.abs(np.asarray(a[k], dtype=float)
                                   - np.asarray(b[k], dtype=float)))) for k in FIELDS}


def power_difference(a: dict, b: dict) -> tuple:
    """Largest ``|P_a - P_b| / P_b`` over the windows (t > 0) of two event
    records, and the number of windows compared (inf if a window is missing)."""
    hb = {round(h["time"], 9): h for h in b["history"][1:]}
    worst, n = 0.0, 0
    for h in a["history"][1:]:
        o = hb.get(round(h["time"], 9))
        if o is None:
            return float("inf"), n
        n += 1
        worst = max(worst, abs(h["fission_power_W"] - o["fission_power_W"])
                    / abs(o["fission_power_W"]))
    if n != len(b["history"]) - 1:
        return float("inf"), n
    return worst, n


def repeat_field_difference(a: dict, b: dict) -> tuple:
    """Largest difference of the three feedback fields between two event
    records: in every window where both records hold the fields of every
    window (records written after 2026-12-25 17:00), else at the end
    (``fields_end``; the saved MOOSE and GeN-Foam records). Returns (value,
    which)."""
    ha, hb = a["history"], b["history"]
    if len(ha) == len(hb) and all("feedback" in h for h in ha + hb):
        worst = 0.0
        for x, y in zip(ha, hb):
            if abs(x["time"] - y["time"]) > 1e-9:
                return float("inf"), "windows differ"
            worst = max(worst, max(field_differences(x["feedback"], y["feedback"]).values()))
        return worst, f"every window, {len(ha)} states"
    return max(field_differences(a["fields_end"], b["fields_end"]).values()), "at 2 s only"


def applied_changes(records) -> list:
    """What each event record applied, read from what the run did, not from
    the module's constants: the boron change from the run's boron history
    (first window minus t = 0); the inlet change from the participant's
    input before and after the event where the record has it, otherwise
    reconstructed from the t = 0 edit of the outlet temperature (written
    with the new inlet and the steady enthalpy rise):
    ``T_in' = T(h(T_out,0) - h(T_out,steady) + h(T_in))``."""
    records = read_records(records) if isinstance(records, (str, os.PathLike)) else list(records)
    ix = _index(records)
    out = []
    for (kind, run, event, repeat), r in sorted(ix.items(), key=lambda kv: str(kv[0])):
        if kind != "transient" or not _done(r):
            continue
        h = r["history"]
        row = dict(run=run, event=event, repeat=repeat,
                   boron_change_ppm=h[1]["boron"] - h[0]["boron"])
        applied = r.get("applied") or {}
        if applied.get("inlet_before_K") is not None:
            row["inlet_change_K"] = float(np.mean(applied["inlet_after_K"])
                                          - np.mean(applied["inlet_before_K"]))
            row["inlet_source"] = "participant input"
        else:
            st = ix.get(("steady", run, None, False))
            from ..th.water import LiquidWater
            model = build_model()
            problem = model.thermal_problem()
            w = LiquidWater(problem.pressure)
            t_in = float(np.mean(problem.inlet_temperature))
            h_new = (float(w.enthalpy(np.array([h[0]["outlet_K"]]))[0])
                     - float(w.enthalpy(np.array([st["edits"]["outlet_K"]]))[0])
                     + float(w.enthalpy(np.array([t_in]))[0]))
            row["inlet_change_K"] = float(w.temperature(np.array([h_new]))[0]) - t_in
            row["inlet_source"] = "reconstructed from the t = 0 outlet edit"
        out.append(row)
    return out


def applied_table(records) -> str:
    lines = ["| Run | Event | Boron change (ppm), from the boron history | Inlet change (K) | "
             "Inlet change from |", "|---|---|---|---|---|"]
    for r in applied_changes(records):
        lines.append(f"| {r['run']} | ({r['event']}){' repeat' if r['repeat'] else ''} | "
                     f"{r['boron_change_ppm']:+.4f} | {r['inlet_change_K']:+.6f} | "
                     f"{r['inlet_source']} |")
    return "\n".join(lines)


def _power_at(rec, t):
    for h in rec["history"]:
        if abs(h["time"] - t) <= 1e-9:
            return h["fission_power_W"]
    return None


#: what a row of a comparison of unlike quantities says (TP1-5 and TP1-9 with GeN-Foam's
#: default output against internal_matched: the note of 16:24 in the specification)
UNLIKE = "unlike quantities, see the note in the specification"
_CELL = 'genfoam (coolant="cell")'
_MEAN = 'genfoam (coolant="mean", default)'
#: the steady comparisons: (id, run, against, ppm, K, kg/m^3, label of run, judged)
STEADY_PAIRS = (("TP1-3", "rattle", "internal", 0.01, 0.001, 0.001, "rattle", True),
                ("TP1-4", "moose_thm", "internal", 0.1, 0.05, 0.05, "moose_thm", True),
                ("TP1-5", "genfoam_cell", "internal_matched", 0.1, 0.05, 0.05, _CELL, True),
                ("TP1-5", "genfoam", "internal_matched", 0.1, 0.05, 0.05, _MEAN, False),
                ("TP1-5b", "genfoam", "internal_matched_mean", 0.1, 0.05, 0.05, _MEAN, True))
#: the event (i) comparisons: (id, run, against, relative, label of run, judged)
EVENT_PAIRS = (("TP1-7", "rattle", "internal", 1e-4, "rattle", True),
               ("TP1-8", "moose_thm", "internal", 2e-3, "moose_thm", True),
               ("TP1-9", "genfoam_cell", "internal_matched", 2e-3, _CELL, True),
               ("TP1-9", "genfoam", "internal_matched", 2e-3, _MEAN, False),
               ("TP1-9b", "genfoam", "internal_matched_mean", 2e-3, _MEAN, True))
#: the runs TP1-1, TP1-2 and TP1-11 judge
ALL_RUNS = ("internal", "rattle", "moose_thm", "genfoam", "genfoam_cell", "internal_matched",
            "internal_matched_mean")


def _verdict(ok: bool, judged: bool) -> str:
    if judged:
        return "pass" if ok else "fail"
    return (f"{'inside' if ok else 'outside'} the allowed values ({UNLIKE})")


def criteria(results) -> list:
    """The rows TP1-1 ... TP1-11 of docs/th_coupling.md, section 8, from a
    list of records or a folder of them, evaluated as written."""
    records = read_records(results) if isinstance(results, (str, os.PathLike)) else list(results)
    ix = _index(records)
    nr = "not run"
    rows = []

    def st(run):
        return ix.get(("steady", run, None, False))

    def ev(run, event, repeat=False):
        return ix.get(("transient", run, event, repeat))

    # TP1-1: convergence with the same host call
    tols = {json.dumps(st(r)["tolerances"], sort_keys=True) for r in ALL_RUNS if _done(st(r))}
    for run in ALL_RUNS:
        r = st(run)
        if not _done(r):
            rows.append(Row("TP1-1", run, _why(r), "30 iterations", nr))
            continue
        ok = bool(r["converged"]) and r["iterations"] <= 30 and len(tols) == 1
        rows.append(Row("TP1-1", run, f"{'converged' if r['converged'] else 'NOT converged'} "
                        f"in {r['iterations']} iterations"
                        + ("" if len(tols) == 1 else "; tolerances differ between runs"),
                        "30 iterations", "pass" if ok else "fail"))
    # TP1-2: energy balance
    for run in ALL_RUNS:
        r = st(run)
        if not _done(r):
            rows.append(Row("TP1-2", run, _why(r), "its balance_tolerance", nr))
            continue
        b, tol = abs(r["balance"]), r["participant"]["balance_tolerance"]
        rows.append(Row("TP1-2", run, f"{b:.2e}", f"{tol:.1e}",
                        "pass" if b <= tol else "fail"))
    # TP1-3 ... TP1-5
    for cid, run, ref, ppm, kelvin, density, label, judged in STEADY_PAIRS:
        a, b = st(run), st(ref)
        allowed = f"{ppm:g} ppm; {kelvin:g} K, {density:g} kg/m^3"
        if not (_done(a) and _done(b)):
            rows.append(Row(cid, f"{label} vs {ref}", _why(a if not _done(a) else b), allowed,
                            nr))
            continue
        d = abs(a["critical_boron_ppm"] - b["critical_boron_ppm"])
        f = field_differences(a["response"], b["response"])
        ok = (d <= ppm and f["fuel_temperature"] <= kelvin
              and f["coolant_temperature"] <= kelvin and f["coolant_density"] <= density)
        rows.append(Row(cid, f"{label} vs {ref}",
                        f"{d:.3g} ppm; Tf {f['fuel_temperature']:.3g} K, Tc "
                        f"{f['coolant_temperature']:.3g} K, rho {f['coolant_density']:.3g} "
                        f"kg/m^3", allowed, _verdict(ok, judged)))
    # TP1-6: GeN-Foam as it is
    for run in ("genfoam", "genfoam_cell"):
        a, b = st(run), st("internal")
        if not (_done(a) and _done(b)):
            rows.append(Row("TP1-6", f"{run} vs internal", _why(a if not _done(a) else b),
                            "reported", nr))
            continue
        rows.append(Row("TP1-6", f"{run} vs internal",
                        f"boron {a['critical_boron_ppm'] - b['critical_boron_ppm']:+.3f} ppm; "
                        f"Doppler {a['edits']['doppler_K'] - b['edits']['doppler_K']:+.3f} K",
                        "reported; no criterion", "reported"))
    # TP1-7 ... TP1-9
    for cid, run, ref, rel, label, judged in EVENT_PAIRS:
        a, b = ev(run, "i"), ev(ref, "i")
        allowed = f"{rel:g} relative"
        if not (_done(a) and _done(b)):
            rows.append(Row(cid, f"event (i), {label} vs {ref}",
                            _why(a if not _done(a) else b), allowed, nr))
            continue
        d, n = power_difference(a, b)
        rows.append(Row(cid, f"event (i), {label} vs {ref}", f"{d:.2e} over {n} windows",
                        allowed, _verdict(d <= rel, judged)))
    # TP1-10: event (ii), reported
    for run, ref in (("rattle", "internal"), ("moose_thm", "internal"), ("genfoam", "internal"),
                     ("genfoam_cell", "internal"), ("internal_matched", "internal"),
                     ("genfoam_cell", "internal_matched"),
                     ("genfoam", "internal_matched_mean")):
        a, b = ev(run, "ii"), ev(ref, "ii")
        if not (_done(a) and _done(b)):
            rows.append(Row("TP1-10", f"event (ii), {run} vs {ref}",
                            _why(a if not _done(a) else b), "reported", nr))
            continue
        d, n = power_difference(a, b)
        rows.append(Row("TP1-10", f"event (ii), {run} vs {ref}",
                        f"largest {d:.2e} over {n} windows", "reported; no criterion",
                        "reported"))
    # TP1-11: every window converged; repeated windows start from the same state
    for run in ALL_RUNS:
        recs = [ev(run, e) for e in EVENTS] + [ev(run, "i", True)]
        if not all(_done(r) for r in recs):
            missing = [n for n, r in zip(("event i", "event ii", "repeat of i"), recs)
                       if not _done(r)]
            rows.append(Row("TP1-11", run, "missing " + ", ".join(missing)
                            + (f" ({_why(next(r for r in recs if not _done(r)))})"),
                            "all windows converged", nr))
            continue
        bad = sum(not h["converged"] for r in recs for h in r["history"][1:])
        n_w = sum(len(r["history"]) - 1 for r in recs)
        passes = {e: [h["passes"] for h in r["history"][1:]] for e, r in zip(("i", "ii"), recs)}
        rep, _ = power_difference(recs[2], recs[0])
        rep_fields, how = repeat_field_difference(recs[2], recs[0])
        probes = [v for k in (0, 1) for v in (recs[k].get("rollback_probe") or {}).values()]
        probe = max(probes) if probes and all(v is not None for v in probes) else float("nan")
        det = bool(st(run)["participant"]["deterministic"]) if _done(st(run)) else True
        ok = bad == 0 and (rep == 0.0 and rep_fields == 0.0 and probe == 0.0 if det else True)
        rows.append(Row("TP1-11", run,
                        f"{n_w - bad} of {n_w} windows converged; passes per window (i) "
                        f"{min(passes['i'])}..{max(passes['i'])}, total {sum(passes['i'])}; "
                        f"(ii) {min(passes['ii'])}..{max(passes['ii'])}, total "
                        f"{sum(passes['ii'])}; repeat of (i) from the same steady state: "
                        f"largest relative power difference {rep:.1e}, feedback fields "
                        f"{rep_fields:.1e} K or kg/m^3 ({how}); rollback probe "
                        f"{probe:.1e} K or kg/m^3",
                        "all windows converged" + ("; repeat bit-equal (deterministic)"
                                                   if det else ""),
                        "pass" if ok else "fail"))
    return rows


def markdown_table(rows) -> str:
    lines = ["| Id | Subject | Measured | Allowed | Result |", "|---|---|---|---|---|"]
    lines += [f"| {r.id} | {r.subject} | {r.measured} | {r.allowed} | {r.status} |"
              for r in rows]
    return "\n".join(lines)


def as_it_is_table(results, pairs=None) -> str:
    """Every run against the internal solver (and the GeN-Foam runs against
    the matched one): steady critical boron, Doppler and outlet temperature;
    relative power differences of both events at TABLE_TIMES."""
    records = read_records(results) if isinstance(results, (str, os.PathLike)) else list(results)
    ix = _index(records)
    pairs = pairs or [("rattle", "internal"), ("moose_thm", "internal"),
                      ("genfoam", "internal"), ("genfoam_cell", "internal"),
                      ("internal_matched", "internal"), ("genfoam", "internal_matched"),
                      ("genfoam_cell", "internal_matched"),
                      ("internal_matched_mean", "internal_matched"),
                      ("genfoam", "internal_matched_mean")]
    times = " | ".join(f"{t:g} s" for t in TABLE_TIMES)
    lines = ["| Run vs reference | Boron (ppm) | Doppler (K) | Outlet (K) | Event (i): "
             f"P/P_ref - 1 at {', '.join(f'{t:g}' for t in TABLE_TIMES)} s | Event (ii): "
             f"same |", "|---|---|---|---|---|---|"]
    for run, ref in pairs:
        a, b = ix.get(("steady", run, None, False)), ix.get(("steady", ref, None, False))
        if not (_done(a) and _done(b)):
            lines.append(f"| {run} vs {ref} | not run | | | | |")
            continue
        cells = [f"{a['critical_boron_ppm'] - b['critical_boron_ppm']:+.4f}",
                 f"{a['edits']['doppler_K'] - b['edits']['doppler_K']:+.4f}",
                 f"{a['edits']['outlet_K'] - b['edits']['outlet_K']:+.5f}"]
        for event in EVENTS:
            ea, eb = ix.get(("transient", run, event, False)), ix.get(("transient", ref, event,
                                                                        False))
            if not (_done(ea) and _done(eb)):
                cells.append("not run")
                continue
            vals = []
            for t in TABLE_TIMES:
                pa, pb = _power_at(ea, t), _power_at(eb, t)
                vals.append("-" if pa is None or pb is None else f"{pa / pb - 1.0:+.2e}")
            cells.append(", ".join(vals))
        lines.append(f"| {run} vs {ref} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def history_table(results) -> str:
    """Power P/P(0) of every run at TABLE_TIMES for both events, and the
    steady state of every run."""
    records = read_records(results) if isinstance(results, (str, os.PathLike)) else list(results)
    ix = _index(records)
    lines = ["| Run | Critical boron (ppm) | Doppler (K) | Outlet (K) | Event (i): P/P0 at "
             f"{', '.join(f'{t:g}' for t in TABLE_TIMES)} s | Event (ii): same |",
             "|---|---|---|---|---|---|"]
    for run in ALL_RUNS:
        a = ix.get(("steady", run, None, False))
        if not _done(a):
            lines.append(f"| {run} | {_why(a)} | | | | |")
            continue
        cells = [f"{a['critical_boron_ppm']:.4f}", f"{a['edits']['doppler_K']:.3f}",
                 f"{a['edits']['outlet_K']:.4f}"]
        for event in EVENTS:
            e = ix.get(("transient", run, event, False))
            if not _done(e):
                cells.append(_why(e))
                continue
            p0 = e["history"][0]["fission_power_W"]
            cells.append(", ".join("-" if _power_at(e, t) is None else
                                   f"{_power_at(e, t) / p0:.6f}" for t in TABLE_TIMES))
        lines.append(f"| {run} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def costs_table(results) -> str:
    records = read_records(results) if isinstance(results, (str, os.PathLike)) else list(results)
    ix = _index(records)
    lines = ["| Run | Steady: iterations, s per TH solve (largest) | Event (i): passes / windows, "
             "s per TH step | Event (ii): passes / windows, s per TH step | Wall s (steady, "
             "i, ii, repeat) |", "|---|---|---|---|---|"]
    for run in ALL_RUNS:
        a = ix.get(("steady", run, None, False))
        if not _done(a):
            lines.append(f"| {run} | {_why(a)} | | | |")
            continue
        c = a["costs"]
        cells = [f"{c['iterations']}, {c['thermal_seconds_per_solve']:.4f} "
                 f"({c['thermal_seconds_max']:.4f})"]
        walls = [f"{c['seconds']:.1f}"]
        for event, repeat in (("i", False), ("ii", False)):
            e = ix.get(("transient", run, event, repeat))
            if not _done(e):
                cells.append(_why(e))
                walls.append("-")
                continue
            t = e["costs"]
            cells.append(f"{t['passes']} / {t['windows']} ({t['passes_per_window']:.2f} per "
                         f"window), {t['thermal_seconds_per_step']:.4f}")
            walls.append(f"{t['seconds']:.1f}")
        e = ix.get(("transient", run, "i", True))
        walls.append(f"{e['costs']['seconds']:.1f}" if _done(e) else "-")
        lines.append(f"| {run} | " + " | ".join(cells) + f" | {', '.join(walls)} |")
    return "\n".join(lines)


# ---- sensitivity to the thermal step (internal solver) -----------------------------------
#: thermal steps (s) of the sensitivity study; None: one step per window (the runs as they are)
SENSITIVITY_STEPS = (None, 0.01, 0.002)


def time_step_sensitivity(steps=SENSITIVITY_STEPS) -> dict:
    """Events (i) and (ii) with the internal solver, the thermal step limited
    by the host's ``thermal_max_step`` (None: one step of 50 ms a window, as
    in the run ``internal``): P/P0 at TABLE_TIMES, passes, converged."""
    st = steady_state("internal")
    out = dict(times=list(TABLE_TIMES), runs=[])
    for step in steps:
        for event in EVENTS:
            tr = transient(st, event, thermal_max_step=step)
            p0 = tr.history[0]["fission_power_W"]
            at = {round(h["time"], 9): h["fission_power_W"] / p0 for h in tr.history}
            out["runs"].append(dict(thermal_max_step=step, event=event,
                                    power=[at[round(t, 9)] for t in TABLE_TIMES],
                                    passes=tr.costs["passes"], converged=tr.results.converged,
                                    history=[(h["time"], h["fission_power_W"] / p0)
                                             for h in tr.history]))
    return out


def sensitivity_table(data) -> str:
    times = ", ".join(f"{t:g}" for t in data["times"])
    lines = [f"| Event | Thermal step | P/P0 at {times} s | Change from the 50 ms step | "
             "Passes | Converged |", "|---|---|---|---|---|---|"]
    base = {r["event"]: r for r in data["runs"] if r["thermal_max_step"] is None}
    for r in data["runs"]:
        step = "50 ms (one a window)" if r["thermal_max_step"] is None else \
            f"{1e3 * r['thermal_max_step']:g} ms"
        ref = base[r["event"]]["power"]
        change = ", ".join(f"{p / q - 1.0:+.2e}" for p, q in zip(r["power"], ref))
        lines.append(f"| ({r['event']}) | {step} | " + ", ".join(f"{p:.6f}" for p in r["power"])
                     + f" | {change} | {r['passes']} | {r['converged']} |")
    return "\n".join(lines)


# ---- command line ------------------------------------------------------------------------
def _parser():
    p = argparse.ArgumentParser(prog="python -m garnet.benchmarks.th_four_solvers",
                                description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("size", help="size the boron step of event (i) on the internal solver")
    s.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("run", choices=sorted(RUNS))
    r.add_argument("--out-dir", required=True)
    r.add_argument("--adapter-option", action="append", default=[], metavar="KEY=VALUE")
    r.add_argument("--events", default="steady,i,ii,repeat")
    r.add_argument("--verbose", action="store_true")
    t = sub.add_parser("sensitivity", help="thermal step sensitivity, internal solver")
    t.add_argument("--out", required=True)
    q = sub.add_parser("report")
    q.add_argument("folder")
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "size":
        out = size_boron_step()
        print(json.dumps(out, indent=1))
        write_record(_finish(dict(kind="size", **out)), args.out)
        return 0
    if args.command == "sensitivity":
        data = time_step_sensitivity()
        write_record(_finish(dict(kind="sensitivity", **data)), args.out)
        print(sensitivity_table(data))
        return 0
    if args.command == "run":
        if BORON_STEP_PPM is None and "i" in args.events:
            print("the boron step is not sized: run the command size first", file=sys.stderr)
            return 2
        run_all(args.run, args.out_dir, args.adapter_option,
                events=tuple(args.events.split(",")), verbose=args.verbose)
        return 0
    rows = criteria(args.folder)
    print(markdown_table(rows))
    print()
    print(history_table(args.folder))
    print()
    print(as_it_is_table(args.folder))
    print()
    print(costs_table(args.folder))
    print()
    print(applied_table(args.folder))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
