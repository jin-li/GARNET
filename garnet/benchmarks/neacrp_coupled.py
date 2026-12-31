"""The NEACRP rod-ejection benchmark with thermal-hydraulic feedback: the
coupled steady state with critical boron and the rod ejection, for any
thermal-hydraulic adapter (docs/th_coupling.md, section 8, test problems TP2
and TP3).

The neutronics is :mod:`garnet.benchmarks.neacrp` (cross sections as a
function of boron, fuel temperature, coolant temperature and density); the
thermal side is a participant from :func:`garnet.th.adapters.make` on
``model.thermal_problem()`` (one channel for each fuel assembly, the 16 fuel
layers; ``model_options=dict(th_split=s)`` for s x s channels per assembly);
the two meet in ``ChannelMap.from_grid(grid, model.th_channel,
problem.z_faces, z_offset=model.heated_bottom)`` and the host of
:mod:`garnet.th.driver`. Cells without a channel receive ``nan`` for the three
fields, which the model fills by its nearest-cell rule.

Steady state (:func:`steady_state`): ``coupled_steady`` with the critical
boron stepper, for the full-power and the zero-power cases alike; the boron of
every iteration comes through the host's ``monitor``.

Rod ejection (:func:`rod_ejection`): from that state; the transient stepper
receives the steady TH fields (``apply_feedback``) before ``initialize()``,
the participant is put back to its steady state and switched with
``start_transient(time=0.0)``. Windows: KOMODO's time steps by default
(``cases[c]['komodo_time_steps']``: full power 10 ms to 1 s, then 100 ms;
zero power 5 ms to 1 s, then 50 ms), or one constant width; the neutronics
makes one step for each window unless ``neutronics_max_step`` divides it,
BDF2 by default. The thermal step of a window receives by default the mean of
the powers at the window's start and end (``power="mean"``; ``power="end"``
takes the power at its end); the general driver
(:func:`garnet.th.coupled_transient`) keeps its own default ``"end"``.

Benchmark edits (:func:`edits`), the definitions of section 8:

* power: the fission power of the model (the integral of the power density
  over the model) over the model's share of the rated 2775 MW (a quarter of it
  for cases A and B, a half for cases C);
* core-average Doppler temperature: the participant's ``fuel_temperature``
  (``0.3 T_centre + 0.7 T_surface``) averaged over the cells with the fuel
  volume as weight, rods times cell height (the pellet area is the same in
  every channel);
* highest fuel centre temperature: the largest ``fuel_temperature_centre`` of
  any channel and cell (the average rod of an assembly layer);
* outlet temperature: of the mixed outlet flow, ``T(h_mix)`` with ``h_mix =
  sum(w (h_in + dh)) / sum(w)``, ``h_in = h(T_in)``, by
  :class:`garnet.th.water.LiquidWater` at the problem's pressure;
* power peaking: ``model.peaking(q)`` (assembly, axial, nodal).

Criteria (:func:`criteria`): TP2-1 ... TP2-5 and TP3-1 ... TP3-12 evaluated as
section 8 writes them, from the JSON records the command line writes; a
criterion without its runs says "not run".

Command line::

    python -m garnet.benchmarks.neacrp_coupled steady A2 --adapter internal \\
        --refine 4 --nz 57 --out a2.json
    python -m garnet.benchmarks.neacrp_coupled transient A2 --scheme implicit \\
        [--window 0.01] [--t-end 5] --out a2_tr.json
    python -m garnet.benchmarks.neacrp_coupled report FOLDER

``report`` prints the rows of TP2 and TP3 (:func:`criteria`), the other adapters, the mesh
dependence of the steady state and, last, the rows of TP4 (:func:`criteria_tp4`: cases B2, A1,
B1 and C1 on the mesh r = 8).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..backend import asnumpy
from .neacrp import REFERENCES, TRANSIENT_STEADY_KWARGS, build_neacrp

#: the benchmark's rated core power, W
RATED_POWER = 2775.0e6
FIELDS = ("fuel_temperature", "coolant_temperature", "coolant_density")
CELSIUS = 273.15
FULL_POWER_CASES = ("A2", "B2", "C2")
ZERO_POWER_CASES = ("A1", "B1", "C1")
#: what one JSON record of this module looks like (bumped when it changes)
RECORD_FORMAT = 1


# ---- edits -------------------------------------------------------------------------------
def _water(problem):
    from ..th.water import LiquidWater
    return LiquidWater(problem.pressure)


def _scalar(a) -> float:
    return float(np.asarray(a, dtype=float).reshape(-1)[0])


def edits(model, thermal, channel_map, q, water=None) -> dict:
    """The benchmark edits of the present state: ``q`` the power density
    (W/cm^3) on the grid, ``thermal`` the participant after its last solve.
    Temperatures in K and in degrees C, power as a fraction of rated."""
    q = np.asarray(asnumpy(q), dtype=float)
    problem = thermal.problem
    water = _water(problem) if water is None else water
    fission = float(q.sum() * model.grid.cell_volume)
    mapped = channel_map.mapped_power(q)
    unmapped = channel_map.unmapped_power(q)
    dz = np.diff(np.asarray(problem.z_faces, dtype=float))
    weight = np.asarray(problem.n_rods, dtype=float)[:, None] * dz[None, :]
    doppler = float(np.sum(weight * thermal.output("fuel_temperature")) / np.sum(weight))
    try:
        centre = float(np.max(thermal.output("fuel_temperature_centre")))
    except KeyError:
        centre = float("nan")
    w = np.asarray(thermal.inputs["mass_flow"], dtype=float)
    t_in = np.asarray(thermal.inputs["inlet_temperature"], dtype=float)
    rise = thermal.output("outlet_enthalpy_rise")
    h_in = np.asarray(water.enthalpy(t_in), dtype=float)
    h_mix = float(np.sum(w * (h_in + rise)) / np.sum(w))
    outlet = _scalar(water.temperature(np.array([h_mix])))
    carried = float(np.sum(w * rise))
    received = float(np.sum(thermal.inputs["power"]))
    out = dict(
        fission_power_W=fission, rated_power_W=float(model.rated_power),
        power_fraction=fission / float(model.rated_power),
        power_percent=100.0 * fission / float(model.rated_power),
        mapped_power_W=mapped, unmapped_power_W=unmapped,
        thermal_power_W=received, carried_power_W=carried,
        doppler_K=doppler, doppler_C=doppler - CELSIUS,
        centre_max_K=centre, centre_max_C=centre - CELSIUS,
        outlet_K=outlet, outlet_C=outlet - CELSIUS,
        fuel_max_K=float(np.max(thermal.output("fuel_temperature"))),
        coolant_max_K=float(np.max(thermal.output("coolant_temperature"))),
        balance=float(thermal.balance()))
    out.update({f"peaking_{k}": v for k, v in model.peaking(q).items()})
    return out


# ---- adapter options ---------------------------------------------------------------------
def parse_adapter_options(items) -> dict:
    """Adapter options from the command line: each item is ``key=value`` (the
    value read as JSON if it parses, else kept as a string) or a JSON object.
    A dict is returned unchanged (copied)."""
    if items is None:
        return {}
    if isinstance(items, dict):
        return dict(items)
    if isinstance(items, str):
        items = [items]
    out: dict = {}
    for item in items:
        item = str(item).strip()
        if item.startswith("{"):
            value = json.loads(item)
            if not isinstance(value, dict):
                raise ValueError(f"adapter options {item!r}: not a JSON object")
            out.update(value)
            continue
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"adapter option {item!r}: expected key=value or a JSON object")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        out[key.strip()] = value
    return out


def resolve_adapter_options(options: dict) -> dict:
    """The options as ``make`` receives them. One rule, for any adapter: a
    ``runner`` given as ``"spool:FOLDER"`` becomes a
    :class:`garnet.th.runner.SpoolRunner` of that folder, refused at once
    (``RuntimeError``) if no worker has written its heartbeat
    (``worker.alive``) in the last 10 s; ``"local:COMMAND PREFIX"`` becomes a
    :class:`~garnet.th.runner.LocalRunner`. Everything else is passed on as
    it is."""
    out = dict(options)
    runner = out.get("runner")
    if isinstance(runner, str):
        kind, sep, arg = runner.partition(":")
        from ..th import runner as runners
        if sep and kind == "spool":
            spool = runners.SpoolRunner(arg)
            if not spool.worker_alive():
                raise RuntimeError(
                    f"no live worker in the spool folder {spool.spool}: its worker.alive is "
                    f"missing or older than 10 s; start the solver's worker loop "
                    f"(tools/th_spool_worker.sh) first")
            out["runner"] = spool
        elif sep and kind == "local":
            import shlex
            out["runner"] = runners.LocalRunner(prefix=shlex.split(arg))
        else:
            raise ValueError(f"runner {runner!r}: expected 'spool:FOLDER' or 'local:COMMAND'")
    return out


# ---- steady state ------------------------------------------------------------------------
@dataclass
class CoupledSteady:
    """A coupled steady state of one case (see :func:`steady_state`)."""
    case: str
    adapter: str
    model: object
    problem: object
    thermal: object
    channel_map: object
    neutronics: object                 # the CriticalBoronStepper
    result: object                     # garnet.th.CoupledSteadyResult
    fill: dict
    boron: float                       # ppm, from the monitor of the last iteration
    edits: dict
    costs: dict
    thermal_state: dict                # the participant's steady state (save_state)
    options: dict = field(default_factory=dict)

    @property
    def refine(self) -> int:
        return self.model.refine

    @property
    def nz(self) -> int:
        return self.model.nz


def _boron_monitor(neutronics, thermal) -> dict:
    return dict(boron=float(neutronics.boron), k_eff=float(neutronics.k_eff),
                eigen_solves=len(neutronics.solve_log))


def steady_state(case: str, adapter: str = "internal", refine: int = 4, nz: int = 57, *,
                 adapter_options: dict | None = None, relaxation: float = 1.0,
                 anderson_depth: int = 0, max_iterations: int = 40,
                 tolerances: dict | None = None, model_options: dict | None = None,
                 verbose: bool = False) -> CoupledSteady:
    """The coupled steady state of ``case`` with the critical boron search,
    thermal side ``adapter`` (a name of :func:`garnet.th.adapters.make`, with
    ``adapter_options``), on the mesh ``refine``, ``nz``. Host options as in
    :func:`garnet.th.coupled_steady`. A result that did not converge is
    returned with ``result.converged = False``."""
    from ..th import ChannelMap, coupled_steady
    from ..th.adapters import make
    t0 = time.perf_counter()
    model = build_neacrp(case, refine, nz, **dict(model_options or {}))
    problem = model.thermal_problem()
    adapter_options = parse_adapter_options(adapter_options)
    thermal = make(adapter, problem, **resolve_adapter_options(adapter_options))
    cmap = ChannelMap.from_grid(model.grid, model.th_channel, problem.z_faces,
                                z_offset=model.heated_bottom)
    neutronics = model.critical_boron_stepper()
    fill = {name: np.nan for name in FIELDS}
    setup = time.perf_counter() - t0
    result = coupled_steady(neutronics, thermal, cmap, fill=fill, relaxation=relaxation,
                            anderson_depth=anderson_depth, max_iterations=max_iterations,
                            tolerances=tolerances, monitor=_boron_monitor, verbose=verbose)
    water = _water(problem)
    ed = edits(model, thermal, cmap, result.power_density, water)
    ed["k_eff"] = result.k_eff
    ed["power_defect"] = abs(ed["carried_power_W"] - float(result.power.sum())) / float(
        result.power.sum())
    ed["unmapped_fraction"] = ed["unmapped_power_W"] / ed["fission_power_W"]
    n_solves = len(neutronics.solve_log)
    seconds_n = float(sum(h.neutronics_seconds for h in result.history))
    seconds_t = [h.thermal_seconds for h in result.history]
    costs = dict(setup_seconds=setup, seconds=result.seconds, iterations=result.iterations,
                 eigen_solves=n_solves, neutronics_seconds=seconds_n,
                 seconds_per_eigen_solve=seconds_n / max(n_solves, 1),
                 seconds_per_iteration=seconds_n / max(result.iterations, 1),
                 thermal_seconds_per_solve=float(np.mean(seconds_t)),
                 thermal_seconds=float(np.sum(seconds_t)))
    if verbose:
        print(f"{case} {adapter} r={refine} nz={nz}: {result}; boron "
              f"{result.history[-1].monitor['boron']:.4f} ppm", flush=True)
    return CoupledSteady(case=case, adapter=adapter, model=model, problem=problem,
                         thermal=thermal, channel_map=cmap, neutronics=neutronics,
                         result=result, fill=fill, boron=result.history[-1].monitor["boron"],
                         edits=ed, costs=costs, thermal_state=thermal.save_state(),
                         options=dict(relaxation=relaxation, anderson_depth=anderson_depth,
                                      max_iterations=max_iterations,
                                      tolerances=dict(result.tolerances),
                                      adapter_options=dict(adapter_options or {})))


# ---- rod ejection ------------------------------------------------------------------------
def window_schedule(model, t_end: float = 5.0, window: float | None = None) -> list:
    """Segments ``(width, t_to)`` of equal windows from t = 0 to ``t_end``:
    KOMODO's steps of the case (``window=None``) or one constant width."""
    t_end = float(t_end)
    if window is not None:
        return [(float(window), t_end)]
    s = model.spec["komodo_time_steps"]
    first, switch, second = float(s["first_step"]), float(s["switch"]), float(s["second_step"])
    if t_end <= switch + 1e-12:
        return [(first, t_end)]
    return [(first, switch), (second, t_end)]


@dataclass
class RodEjection:
    """The rod ejection from a coupled steady state (see :func:`rod_ejection`)."""
    steady: CoupledSteady
    scheme: str
    window: float | None               # None: KOMODO's widths
    t_end: float
    null: bool
    history: list                      # one dict for each window (t = 0 first)
    summary: dict
    fields: dict                       # the TH fields at the end
    results: list                      # garnet.th.CoupledTransientResult, one for each segment
    costs: dict
    options: dict = field(default_factory=dict)


def _substeps(width, max_step):
    if max_step is None or max_step >= width:
        return width
    return width / math.ceil(width / max_step - 1e-9)


def rod_worth(steady: CoupledSteady) -> dict:
    """Static worth of the ejected rod at the steady fields and boron: two
    eigenvalue solves, rod in and rod out, with the tolerances of the
    transient's initial state. pcm and dollars."""
    model, cmap = steady.model, steady.channel_map
    cells = {name: cmap.to_cells(steady.result.response[name], steady.fill[name])
             for name in FIELDS}
    t0 = time.perf_counter()
    k_in = float(model.solve(cells, **TRANSIENT_STEADY_KWARGS)[0].k_eff)
    k_out = float(model.solve(cells, bank_steps=model.ejected_bank_steps(),
                              **TRANSIENT_STEADY_KWARGS)[0].k_eff)
    beta = float(np.sum(model.kinetics.beta))
    worth = (1.0 / k_in - 1.0 / k_out) * 1e5
    return dict(k_rod_in=k_in, k_rod_out=k_out, worth_pcm=worth, beta_pcm=beta * 1e5,
                worth_dollars=worth / (beta * 1e5), boron=float(model.boron),
                seconds=time.perf_counter() - t0)


def rod_ejection(steady: CoupledSteady, t_end: float = 5.0, window: float | None = None,
                 scheme: str = "implicit", *, power: str = "mean", time_scheme: str = "bdf2",
                 neutronics_max_step: float | None = None,
                 thermal_max_step: float | None = None, tolerances: dict | None = None,
                 relaxation: float = 1.0, anderson_depth: int = 0, max_iterations: int = 30,
                 null: bool = False, with_rod_worth: bool = True,
                 transient_options: dict | None = None, verbose: bool = False) -> RodEjection:
    """The transient from ``steady`` to ``t_end`` (s): windows of KOMODO's
    widths (``window=None``) or of the constant ``window``; ``scheme``
    ``"implicit"`` or ``"explicit"``. ``power`` is the power that the thermal
    step of a window receives: ``"mean"`` (default), the mean of the powers at
    the window's start and end, or ``"end"``, the power at its end.
    ``null=True`` holds the rod (ejection
    speed 0): the power must stay. The participant of ``steady`` is put back
    to its steady state first, so one steady state serves several
    transients. ``transient_options`` go to ``model.transient_stepper``."""
    from ..th import apply_feedback, coupled_transient
    model, thermal, cmap, fill = steady.model, steady.thermal, steady.channel_map, steady.fill
    schedule = window_schedule(model, t_end, window)
    water = _water(steady.problem)
    speed = model.ejection["speed"]
    if null:
        model.ejection["speed"] = 0.0
    try:
        t0 = time.perf_counter()
        thermal.restore_state(steady.thermal_state)
        thermal.start_transient(time=0.0)
        stepper = model.transient_stepper(time_scheme=time_scheme,
                                          **dict(transient_options or {}))
        apply_feedback(stepper, steady.result.response, cmap, fill)
        stepper.initialize(_substeps(schedule[0][0], neutronics_max_step))
        init_seconds = time.perf_counter() - t0

        def row(n_passes, converged, w_power, seconds_n, seconds_t):
            e = edits(model, thermal, cmap, stepper.power_density(), water)
            e.update(time=float(stepper.time), passes=n_passes, converged=converged,
                     host_power_W=w_power, neutronics_seconds=seconds_n,
                     thermal_seconds=seconds_t)
            return e

        history = [row(0, True, float("nan"), 0.0, 0.0)]

        def monitor(neutronics, participant):
            e = row(0, True, float("nan"), 0.0, 0.0)
            return {k: v for k, v in e.items() if isinstance(v, float)}

        def window_row(w):
            e = dict(w.monitor)
            e.update(time=float(w.time), passes=int(w.iterations),
                     converged=bool(w.converged), host_power_W=float(w.power),
                     neutronics_seconds=float(w.neutronics_seconds),
                     thermal_seconds=float(w.thermal_seconds),
                     residual={k: float(v) for k, v in w.residual.items()})
            return e

        def show(w):                      # called by the host as each window completes
            e = window_row(w)
            print(f"  t = {e['time']:.4f} s  P = {e['power_percent']:.6g} %  passes "
                  f"{e['passes']}  Tdop {e['doppler_C']:.3f} C  Tcl {e['centre_max_C']:.2f}"
                  f" C  Tout {e['outlet_C']:.3f} C  {e['neutronics_seconds']:.1f} s + "
                  f"{1e3 * e['thermal_seconds']:.1f} ms", flush=True)

        results = []
        for width, t_to in schedule:
            res = coupled_transient(
                stepper, thermal, cmap, fill=fill, window=width, t_end=t_to, scheme=scheme,
                power=power, tolerances=tolerances, relaxation=relaxation,
                anderson_depth=anderson_depth, max_iterations=max_iterations,
                neutronics_max_step=neutronics_max_step, thermal_max_step=thermal_max_step,
                monitor=monitor, on_window=show if verbose else None, verbose=False)
            for w in res.windows:
                history.append(window_row(w))
            results.append(res)
        march_seconds = time.perf_counter() - t0 - init_seconds
    finally:
        model.ejection["speed"] = speed
    worth = rod_worth(steady) if with_rod_worth else None
    rows = history[1:]
    powers = np.array([h["power_percent"] for h in history])
    i_max = int(np.argmax(powers))
    passes = np.array([h["passes"] for h in rows])
    n_steps = sum(len(r.windows) for r in results)
    seconds_n = float(sum(h["neutronics_seconds"] for h in rows))
    summary = dict(
        max_power_percent=float(powers[i_max]), time_of_max_power_s=history[i_max]["time"],
        min_power_percent=float(powers.min()),
        final_time_s=history[-1]["time"],
        final_power_percent=history[-1]["power_percent"],
        final_doppler_C=history[-1]["doppler_C"],
        final_centre_C=history[-1]["centre_max_C"],
        final_outlet_C=history[-1]["outlet_C"],
        max_fuel_K=float(max(h["fuel_max_K"] for h in history)),
        max_relative_power_change=float(np.max(np.abs(powers / powers[0] - 1.0))),
        windows=n_steps, passes=int(passes.sum()), unconverged_windows=int(
            sum(not h["converged"] for h in rows)),
        rod_worth=worth)
    costs = dict(initialize_seconds=init_seconds, march_seconds=march_seconds,
                 seconds_per_window=march_seconds / max(n_steps, 1),
                 neutronics_seconds_per_pass=seconds_n / max(int(passes.sum()), 1),
                 thermal_seconds_per_pass=float(sum(h["thermal_seconds"] for h in rows))
                 / max(int(passes.sum()), 1),
                 rod_worth_seconds=None if worth is None else worth["seconds"])
    return RodEjection(steady=steady, scheme=scheme, window=window, t_end=float(t_end),
                       null=bool(null), history=history, summary=summary,
                       fields={k: np.array(v) for k, v in results[-1].fields.items()},
                       results=results, costs=costs,
                       options=dict(power=power, time_scheme=time_scheme,
                                    neutronics_max_step=neutronics_max_step,
                                    thermal_max_step=thermal_max_step,
                                    relaxation=relaxation, anderson_depth=anderson_depth,
                                    max_iterations=max_iterations,
                                    tolerances=None if tolerances is None else dict(tolerances),
                                    transient_options=dict(transient_options or {}),
                                    schedule=schedule))


# ---- records -----------------------------------------------------------------------------
def _package_digest(folder) -> tuple:
    """``(sha256 hex [:16], number of files)`` over every ``*.py`` under ``folder``, in
    sorted order of the POSIX path relative to it; for each file its relative path
    (UTF-8) and then its bytes are hashed."""
    folder = Path(folder)
    names = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.py")
                   if p.is_file())
    whole = hashlib.sha256()
    for name in names:
        whole.update(name.encode("utf-8"))
        whole.update((folder / name).read_bytes())
    return whole.hexdigest()[:16], len(names)


def _sources_digest() -> dict:
    root = Path(__file__).resolve().parents[1]
    names = sorted(glob.glob(str(root / "th" / "*.py")) + glob.glob(str(root / "th" / "adapters"
                                                                        / "*.py"))
                   + [str(root / "benchmarks" / "neacrp.py"), str(root / "benchmarks"
                                                                 / "neacrp_coupled.py"),
                      str(root / "benchmarks" / "data" / "neacrp_pwr.json")])
    files = {}
    whole = hashlib.sha256()
    for name in names:
        data = Path(name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        files[str(Path(name).relative_to(root.parent))] = digest[:16]
        whole.update(digest.encode())
    package, n_package = _package_digest(root)
    return dict(sha256=whole.hexdigest()[:16], files=files, package=package,
                package_files=n_package)


#: computed once, when the module is imported: a record states the sources the run
#: loaded, not what the files hold when the run ends
_SOURCES_AT_IMPORT = _sources_digest()
#: the time the module was imported (the start of a run), in the format of ``finished``
STARTED_AT_IMPORT = time.strftime("%Y-%m-%dT%H:%M:%S%z")


def versions() -> dict:
    """Versions and the source checksums of the run (those of the import)."""
    import scipy
    try:
        from .. import __version__ as garnet_version
    except ImportError:
        garnet_version = None
    return dict(garnet=garnet_version, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, machine=platform.machine(), node=platform.node(),
                threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS",
                                                        "OPENBLAS_NUM_THREADS")},
                sources=dict(_SOURCES_AT_IMPORT, files=dict(_SOURCES_AT_IMPORT["files"])))


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def steady_record(steady: CoupledSteady) -> dict:
    res = steady.result
    model = steady.model
    try:
        describe = steady.thermal.describe()
    except Exception as exc:                       # a record without it is still a record
        describe = dict(error=repr(exc))
    return _plain(dict(
        case=steady.case, adapter=steady.adapter, refine=model.refine, nz=model.nz,
        mesh=dict(grid=list(model.grid.shape), cells=int(np.prod(model.grid.shape)),
                  active_cells=int(model.active.sum()), n_channels=model.th_n_channels,
                  th_shape=list(steady.channel_map.th_shape), geometry=model.geometry,
                  core_fraction=float(model.rated_power) / RATED_POWER,
                  **({"th_split": model.th_split} if model.th_split > 1 else {})),
        converged=res.converged, iterations=res.iterations, k_eff=res.k_eff,
        critical_boron_ppm=steady.boron,
        boron_history=[h.monitor["boron"] for h in res.history],
        residual=res.residual, residual_history=res.residual_history,
        tolerances=res.tolerances, edits=steady.edits, costs=steady.costs,
        fields={k: res.fields[k] for k in FIELDS},
        response={k: res.response[k] for k in FIELDS},
        options=steady.options, participant=describe))


def transient_record(tr: RodEjection) -> dict:
    return _plain(dict(
        scheme=tr.scheme, window=tr.window, t_end=tr.t_end, null=tr.null,
        options=tr.options, summary=tr.summary, costs=tr.costs, history=tr.history,
        fields_end={k: tr.fields[k] for k in FIELDS}))


def record(steady: CoupledSteady, transient: RodEjection | None = None, **extra) -> dict:
    out = dict(format=RECORD_FORMAT, kind="steady" if transient is None else "transient",
               case=steady.case, adapter=steady.adapter, refine=steady.refine, nz=steady.nz,
               steady=steady_record(steady), versions=versions(),
               started=STARTED_AT_IMPORT, finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    if steady.model.th_split != 1:                  # thermal channels per assembly side
        out["th_split"] = int(steady.model.th_split)
    if transient is not None:
        out.update(scheme=transient.scheme, window=transient.window, t_end=transient.t_end,
                   null=transient.null, power_rule=transient.options["power"],
                   transient=transient_record(transient))
    out.update(_plain(extra))
    return out


def write_record(rec: dict, path) -> None:
    """Write ``rec`` as JSON; the file appears only when it is complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_plain(rec), f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def read_records(folder) -> list:
    """Every record (``*.json`` with this module's ``format``) in ``folder``."""
    out = []
    for name in sorted(glob.glob(os.path.join(str(folder), "*.json"))):
        with open(name, encoding="utf-8") as f:
            try:
                rec = json.load(f)
            except json.JSONDecodeError:
                continue
        if isinstance(rec, dict) and rec.get("format") == RECORD_FORMAT:
            rec.setdefault("file", os.path.basename(name))
            out.append(rec)
    return out


# ---- criteria ----------------------------------------------------------------------------
@dataclass
class Row:
    id: str
    subject: str
    measured: str
    allowed: str
    status: str                        # "pass", "fail", "not run", "reported"


def _close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def _pick(records, kind, **match):
    """The last record (by finish time) of ``kind`` matching every item. A
    record without ``power_rule`` counts as ``"end"``."""
    found = []
    for r in records:
        if r.get("kind") != kind:
            continue
        ok = True
        for key, want in match.items():
            have = r.get(key, "end" if key == "power_rule" else None)
            if key == "t_end_min":
                ok = ok and r.get("t_end") is not None and r["t_end"] >= want - 1e-9
                continue
            if isinstance(want, float) or isinstance(have, float):
                ok = ok and (want is None and have is None or _close(have, want))
            else:
                ok = ok and have == want
        if ok:
            found.append(r)
    return sorted(found, key=lambda r: r.get("finished", ""))[-1] if found else None


def _split(r) -> int:
    """Thermal channels per assembly side of a record: 1 for a record without the key
    (written before ``th_split`` existed, or with the default)."""
    value = r.get("th_split")
    if value is None:
        value = ((r.get("steady") or {}).get("mesh") or {}).get("th_split")
    return 1 if value is None else int(value)


def _steady(records, case, adapter="internal", refine=4, nz=57):
    return _pick(records, "steady", case=case, adapter=adapter, refine=refine, nz=nz)


def _reference_transient(records, case, adapter="internal", refine=4):
    out = None
    for r in records:
        if (r.get("kind") == "transient" and r.get("case") == case
                and r.get("adapter") == adapter and r.get("refine") == refine and r.get("nz") == 57
                and r.get("scheme") == "implicit" and r.get("window") is None
                and not r.get("null") and r.get("power_rule", "end") == "end"
                and _split(r) == 1
                and r.get("t_end", 0.0) >= 5.0 - 1e-9):
            if out is None or r.get("finished", "") > out.get("finished", ""):
                out = r
    return out


def _at(history, t, tol=1e-6):
    for h in history:
        if abs(h["time"] - t) <= tol:
            return h
    return None


def _status(ok):
    return "pass" if ok else "fail"


def _field_differences(a: dict, b: dict) -> dict:
    return {k: float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k])))) for k in FIELDS}


#: the rows of TP3 against the published reference: (id, key of REFERENCES, key of the
#: summary of the record, allowed, unit, what); the rows of TP4-1 and TP4-3 reuse them
TP3_FULL = (("TP3-4", "max_power_percent", "max_power_percent", 1.0, "%", "maximum power"),
            ("TP3-5", "time_of_max_power_s", "time_of_max_power_s", 0.03, "s", "time of max"),
            ("TP3-6", "final_power_percent", "final_power_percent", 0.5, "%", "power at 5 s"),
            ("TP3-7", "final_doppler_temperature_C", "final_doppler_C", 5.0, "K",
             "Doppler at 5 s"),
            ("TP3-8", "final_centreline_temperature_C", "final_centre_C", 25.0, "K",
             "max centre at 5 s"),
            ("TP3-9", "final_outlet_temperature_C", "final_outlet_C", 1.0, "K",
             "outlet at 5 s"))
TP3_ZERO = (("TP3-10", "final_power_percent", "final_power_percent", 2.0, "%", "power at 5 s"),
            ("TP3-11", "final_doppler_temperature_C", "final_doppler_C", 10.0, "K",
             "Doppler at 5 s"))


def criteria(results) -> list:
    """Rows (:class:`Row`) of the criteria of docs/th_coupling.md, section 8,
    TP2-1 ... TP2-5 and TP3-1 ... TP3-12, from ``results``: a list of
    records or a folder of JSON records."""
    records = read_records(results) if isinstance(results, (str, os.PathLike)) else list(results)
    # a record with several thermal channels per assembly belongs to no TP2/TP3 row
    records = [r for r in records if _split(r) == 1]
    ref = REFERENCES
    rows: list = []
    nr = "not run"

    # TP2-1, TP2-2: internal against rattle, same mesh
    for case in FULL_POWER_CASES:
        pairs = []
        for r in records:
            if r.get("kind") == "steady" and r["case"] == case and r["adapter"] == "internal":
                other = _pick(records, "steady", case=case, adapter="rattle",
                              refine=r["refine"], nz=r["nz"])
                if other is not None:
                    pairs.append((r, other))
        if not pairs:
            rows.append(Row("TP2-1", f"{case}, internal vs rattle", nr, "0.05 ppm", nr))
            rows.append(Row("TP2-2", f"{case}, internal vs rattle", nr,
                            "0.05 K, 0.05 kg/m^3", nr))
            continue
        seen = set()
        for a, b in pairs:
            mesh = (a["refine"], a["nz"])
            if mesh in seen:
                continue
            seen.add(mesh)
            sub = f"{case}, r={a['refine']}, nz={a['nz']}"
            d = abs(a["steady"]["critical_boron_ppm"] - b["steady"]["critical_boron_ppm"])
            rows.append(Row("TP2-1", sub, f"{d:.4f} ppm", "0.05 ppm", _status(d <= 0.05)))
            f = _field_differences(a["steady"]["response"], b["steady"]["response"])
            ok = (f["fuel_temperature"] <= 0.05 and f["coolant_temperature"] <= 0.05
                  and f["coolant_density"] <= 0.05)
            rows.append(Row("TP2-2", sub, f"Tf {f['fuel_temperature']:.3g} K, Tc "
                            f"{f['coolant_temperature']:.3g} K, rho {f['coolant_density']:.3g}"
                            f" kg/m^3", "0.05 K, 0.05 kg/m^3", _status(ok)))

    # TP2-3: mesh convergence of the boron; TP2-4: r = 8 against the reference
    for case in FULL_POWER_CASES:
        b = {r: _steady(records, case, refine=r) for r in (2, 4, 8)}
        got = {r: (None if v is None else v["steady"]["critical_boron_ppm"]) for r, v in b.items()}
        shown = ", ".join(f"r{r} {v:.2f}" for r, v in got.items() if v is not None)
        if None in got.values():
            rows.append(Row("TP2-3", case, (shown + " ppm; " if shown else "") + "missing "
                            + ", ".join(f"r{r}" for r, v in got.items() if v is None),
                            "ratio >= 2", nr))
        else:
            d1, d2 = abs(got[4] - got[2]), abs(got[8] - got[4])
            ratio = d1 / d2 if d2 > 0 else float("inf")
            rows.append(Row("TP2-3", case, f"{shown} ppm; |d24| / |d48| = {d1:.4f} / {d2:.4f}"
                            f" = {ratio:.4f}", "ratio >= 2", _status(ratio >= 2.0)))
        published = ref["critical_boron_ppm"][case]
        if got[8] is None:
            rows.append(Row("TP2-4", case, nr, f"10 ppm (ref {published})", nr))
        else:
            d = got[8] - published
            rows.append(Row("TP2-4", case, f"{got[8]:.2f} ppm ({d:+.2f})",
                            f"10 ppm (ref {published})", _status(abs(d) <= 10.0)))

    # TP2-5: energy, every steady record of the case with the internal or the Rattle adapter
    for case in FULL_POWER_CASES:
        recs = [r for r in records if r.get("kind") == "steady" and r["case"] == case
                and r.get("adapter") in CRITERIA_ADAPTERS]
        if not recs:
            rows.append(Row("TP2-5", case, nr, "1e-10; 1e-4", nr))
            continue
        e1 = max(r["steady"]["edits"]["power_defect"] for r in recs)
        e2 = max(r["steady"]["edits"]["unmapped_fraction"] for r in recs)
        rows.append(Row("TP2-5", f"{case}, worst of {len(recs)} runs",
                        f"{e1:.2e}; {e2:.2e}", "1e-10; 1e-4",
                        _status(e1 <= 1e-10 and e2 <= 1e-4)))

    # TP3-1, TP3-2: A2, internal against rattle, KOMODO windows
    a, b = _reference_transient(records, "A2"), _reference_transient(records, "A2", "rattle")
    if a is None or b is None:
        rows.append(Row("TP3-1", "A2, internal vs rattle", nr, "1e-4 relative", nr))
        rows.append(Row("TP3-2", "A2, internal vs rattle, 5 s", nr, "0.05 K, 0.05 kg/m^3", nr))
    else:
        ha, hb = a["transient"]["history"], b["transient"]["history"]
        worst = 0.0
        for h in ha[1:]:
            other = _at(hb, h["time"])
            if other is None:
                worst = float("inf")
                break
            worst = max(worst, abs(h["fission_power_W"] - other["fission_power_W"])
                        / abs(other["fission_power_W"]))
        rows.append(Row("TP3-1", "A2, internal vs rattle", f"{worst:.2e}", "1e-4 relative",
                        _status(worst <= 1e-4)))
        f = _field_differences(a["transient"]["fields_end"], b["transient"]["fields_end"])
        ok = (f["fuel_temperature"] <= 0.05 and f["coolant_temperature"] <= 0.05
              and f["coolant_density"] <= 0.05)
        rows.append(Row("TP3-2", "A2, internal vs rattle, 5 s",
                        f"Tf {f['fuel_temperature']:.3g} K, Tc {f['coolant_temperature']:.3g} K,"
                        f" rho {f['coolant_density']:.3g} kg/m^3", "0.05 K, 0.05 kg/m^3",
                        _status(ok)))

    # TP3-3: A2, r = 2, first 0.5 s, constant windows, explicit against implicit
    gaps, missing = {}, []
    for w in (0.02, 0.01, 0.005):
        p = {}
        for scheme in ("explicit", "implicit"):
            r = _pick(records, "transient", case="A2", adapter="internal", refine=2, nz=57,
                      scheme=scheme, window=w, null=False, t_end_min=0.5, power_rule="end")
            h = None if r is None else _at(r["transient"]["history"], 0.5)
            if h is None:
                missing.append(f"{scheme} {1e3 * w:g} ms")
            else:
                p[scheme] = h["power_percent"]
        if len(p) == 2:
            gaps[w] = abs(p["explicit"] - p["implicit"])
    shown = ", ".join(f"{1e3 * w:g} ms {g:.4g} %" for w, g in gaps.items())
    if missing:
        rows.append(Row("TP3-3", "A2, r=2, P(0.5 s), explicit - implicit",
                        (f"gaps {shown}; " if shown else "") + "missing " + ", ".join(missing),
                        "ratios in [1.6, 2.4]", nr))
    else:
        r1 = gaps[0.02] / gaps[0.01] if gaps[0.01] > 0 else float("inf")
        r2 = gaps[0.01] / gaps[0.005] if gaps[0.005] > 0 else float("inf")
        ok = 1.6 <= r1 <= 2.4 and 1.6 <= r2 <= 2.4
        rows.append(Row("TP3-3", "A2, r=2, P(0.5 s), explicit - implicit",
                        f"gaps {shown}; ratios {r1:.3f}, {r2:.3f}", "ratios in [1.6, 2.4]",
                        _status(ok)))

    # TP3-4 ... TP3-9: full-power cases against the published reference
    for cases, table in ((FULL_POWER_CASES, TP3_FULL), (ZERO_POWER_CASES, TP3_ZERO)):
        for cid, ref_key, key, tol, unit, what in table:
            for case in cases:
                published = ref[ref_key][case]
                allowed = (f"{tol:g} % of rated (ref {published} %)" if unit == "%"
                           else f"{tol:g} {unit} (ref {published})")
                r = _reference_transient(records, case)
                if r is None:
                    rows.append(Row(cid, f"{case}, {what}", nr, allowed, nr))
                    continue
                v = r["transient"]["summary"][key]
                if v is None:
                    rows.append(Row(cid, f"{case}, {what}", "no value", allowed, "fail"))
                    continue
                d = v - published
                rows.append(Row(cid, f"{case}, {what}", f"{v:.4g} ({d:+.3g})", allowed,
                                _status(abs(d) <= tol)))
            if cid == "TP3-8" and cases is FULL_POWER_CASES:
                # the same edit on the mesh r = 8, for A2
                published = ref[ref_key]["A2"]
                allowed = f"25 K (ref {published})"
                r = _reference_transient(records, "A2", refine=8)
                if r is None:
                    rows.append(Row("TP3-8b", "A2, r=8, max centre at 5 s", nr, allowed, nr))
                else:
                    v = r["transient"]["summary"]["final_centre_C"]
                    if v is None:
                        rows.append(Row("TP3-8b", "A2, r=8, max centre at 5 s", "no value", allowed,
                                        "fail"))
                    else:
                        d = v - published
                        rows.append(Row("TP3-8b", "A2, r=8, max centre at 5 s",
                                        f"{v:.4g} ({d:+.3g})", allowed, _status(abs(d) <= 25.0)))

    # TP3-12: zero-power peaks, reported next to the reference with the rod worth
    for case in ZERO_POWER_CASES:
        published = (f"{ref['max_power_percent'][case]} % at {ref['time_of_max_power_s'][case]}"
                     f" s, worth {ref['rod_worth_pcm'][case]} pcm")
        r = _reference_transient(records, case)
        if r is None:
            rows.append(Row("TP3-12", f"{case}, maximum power", nr, f"no criterion ({published})",
                            nr))
            continue
        s = r["transient"]["summary"]
        worth = s.get("rod_worth") or {}
        rows.append(Row("TP3-12", f"{case}, maximum power",
                        f"{s['max_power_percent']:.4g} % at {s['time_of_max_power_s']:.3f} s, "
                        f"worth {worth.get('worth_pcm', float('nan')):.1f} pcm "
                        f"({worth.get('worth_dollars', float('nan')):.4f} $)",
                        f"no criterion ({published})", "reported"))
    return rows


#: the adapters the criteria compare (TP2-1, TP2-2, TP3-1, TP3-2); others are listed only
CRITERIA_ADAPTERS = ("internal", "rattle")


def other_adapters(results) -> list:
    """Records of adapters other than internal and Rattle against the
    internal solver's record of the same case and mesh (and, for a
    transient, the same scheme, windows, end time and power rule), without a criterion:
    dicts with the differences of the critical boron, of the core-average
    Doppler temperature and, for transients, of the power history."""
    records = read_records(results) if isinstance(results, (str, os.PathLike)) else list(results)
    records = [r for r in records if _split(r) == 1]
    out = []
    for r in sorted(records, key=lambda r: (r.get("kind", ""), r.get("case", ""),
                                            r.get("adapter", ""), r.get("refine", 0))):
        if r.get("adapter") in CRITERIA_ADAPTERS:
            continue
        mesh = dict(case=r["case"], adapter="internal", refine=r["refine"], nz=r["nz"])
        row = dict(kind=r["kind"], case=r["case"], adapter=r["adapter"],
                   mesh=f"r={r['refine']}, nz={r['nz']}", file=r.get("file", ""),
                   boron=r["steady"]["critical_boron_ppm"],
                   doppler_C=r["steady"]["edits"]["doppler_C"])
        if r["kind"] == "steady":
            ref = _pick(records, "steady", **mesh)
        else:
            ref = _pick(records, "transient", scheme=r["scheme"], window=r["window"],
                        null=r.get("null", False), t_end_min=r["t_end"],
                        power_rule=r.get("power_rule", "end"), **mesh)
            row["subject"] = (f"{r['scheme']}, "
                              + ("KOMODO windows" if r["window"] is None
                                 else f"{1e3 * r['window']:g} ms") + f", to {r['t_end']:g} s")
        row["internal_file"] = None if ref is None else ref.get("file", "")
        if ref is not None:
            row["boron_difference"] = row["boron"] - ref["steady"]["critical_boron_ppm"]
            row["doppler_difference"] = row["doppler_C"] - ref["steady"]["edits"]["doppler_C"]
            if r["kind"] == "transient":
                worst, n = 0.0, 0
                for h in r["transient"]["history"][1:]:
                    o = _at(ref["transient"]["history"], h["time"])
                    if o is not None:
                        n += 1
                        worst = max(worst, abs(h["fission_power_W"] - o["fission_power_W"])
                                    / abs(o["fission_power_W"]))
                row["power_difference"] = worst
                row["windows_compared"] = n
                s_r, s_i = r["transient"]["summary"], ref["transient"]["summary"]
                row["max_power_difference"] = s_r["max_power_percent"] - s_i["max_power_percent"]
                if s_r["final_doppler_C"] is not None and s_i["final_doppler_C"] is not None:
                    row["final_doppler_difference"] = (s_r["final_doppler_C"]
                                                       - s_i["final_doppler_C"])
        out.append(row)
    return out


def other_adapters_table(rows) -> str:
    """The rows of :func:`other_adapters` as a Markdown table."""
    lines = ["Other adapters against internal (no criterion):", "",
             "| Run | Adapter | Mesh | Critical boron (ppm), difference | Doppler (C), "
             "difference | Power history: largest relative difference; max power difference "
             "(% of rated); final Doppler difference (K) |", "|---|---|---|---|---|---|"]
    if not rows:
        lines.append("| none | | | | | |")
    for r in rows:
        what = f"{r['case']} {r['kind']}" + (f" ({r['subject']})" if "subject" in r else "")
        if r["internal_file"] is None:
            lines.append(f"| {what} | {r['adapter']} | {r['mesh']} | {r['boron']:.4f}, no "
                         f"internal run | {r['doppler_C']:.2f}, - | - |")
            continue
        hist = "-"
        if "power_difference" in r:
            hist = (f"{r['power_difference']:.2e} over {r['windows_compared']} windows; "
                    f"{r['max_power_difference']:+.3f}; "
                    f"{r.get('final_doppler_difference', float('nan')):+.2f}")
        lines.append(f"| {what} | {r['adapter']} | {r['mesh']} | {r['boron']:.4f}, "
                     f"{r['boron_difference']:+.4f} | {r['doppler_C']:.2f}, "
                     f"{r['doppler_difference']:+.2f} | {hist} |")
    return "\n".join(lines)


#: (heading, getter, decimals) of the quantities of the mesh-dependence table
MESH_QUANTITIES = (
    ("Critical boron (ppm)", lambda r: r["steady"]["critical_boron_ppm"], 4),
    ("Doppler (C)", lambda r: r["steady"]["edits"]["doppler_C"], 3),
    ("Highest centre (C)", lambda r: r["steady"]["edits"]["centre_max_C"], 3),
    ("Hottest cell / core mean", lambda r: r["steady"]["edits"]["peaking_nodal"], 5))


def geometric_series(v1: float, v2: float, v3: float):
    """For values on the meshes r, 2r, 4r: the ratio of the successive changes
    ``(v2 - v1) / (v3 - v2)`` and, if it is above 1, the value at which the
    series ends if the changes keep falling by that ratio,
    ``v3 + d2 d2 / (d1 - d2)``; ``(ratio, limit)`` with ``None`` for what is
    not defined (ratio not above 1, or no second change)."""
    d1, d2 = v2 - v1, v3 - v2
    if d2 == 0.0:
        return None, None
    ratio = d1 / d2
    if not ratio > 1.0:
        return None, None
    return ratio, v3 + d2 * d2 / (d1 - d2)


def limit_at_ratio_4(v2: float, v3: float) -> float:
    """The value at which the series ends if the changes fall by the factor 4
    from the last one on (second order on finer meshes): ``v3 + d2 / 3``,
    ``d2 = v3 - v2``. Always defined."""
    return v3 + (v3 - v2) / 3.0


def mesh_dependence(records, adapter="internal", nz=57) -> list:
    """The steady state against the mesh, for each case with steady records of
    ``adapter`` (``nz``, one thermal channel per assembly): a list of dicts
    ``case``, ``refines`` (sorted), ``values`` (refine -> the four quantities
    of :data:`MESH_QUANTITIES`) and ``series`` (for each r with records on r,
    2r and 4r: ``(r, [(ratio, limit at the observed ratio, limit at ratio 4) for
    each quantity])``; the first two are None where the ratio is not above 1)."""
    records = [r for r in records if _split(r) == 1]
    out = []
    for case in sorted({r["case"] for r in records if r.get("kind") == "steady"
                        and r.get("adapter") == adapter and r.get("nz") == nz}):
        recs = {}
        for refine in sorted({r["refine"] for r in records if r.get("kind") == "steady"
                              and r["case"] == case and r.get("adapter") == adapter
                              and r.get("nz") == nz}):
            recs[refine] = _steady(records, case, adapter=adapter, refine=refine, nz=nz)
        values = {k: [get(r) for _, get, _ in MESH_QUANTITIES] for k, r in recs.items()}
        series = []
        for k in values:
            if 2 * k in values and 4 * k in values:
                series.append((k, [(*geometric_series(values[k][i], values[2 * k][i],
                                                      values[4 * k][i]),
                                    limit_at_ratio_4(values[2 * k][i], values[4 * k][i]))
                                   for i in range(len(MESH_QUANTITIES))]))
        out.append(dict(case=case, refines=sorted(values), values=values, series=series))
    return out


def mesh_dependence_table(records) -> str:
    """:func:`mesh_dependence` as a Markdown table."""
    title = "Mesh dependence of the steady state (internal adapter, no criterion):"
    lines = [title, "", "| Case | Mesh | " + " | ".join(q[0] for q in MESH_QUANTITIES) + " |",
             "|---|---|---|---|---|---|"]
    rows = mesh_dependence(records)
    if not rows:
        lines.append("| none | | | | | |")
    for row in rows:
        for k in row["refines"]:
            cells = [f"{v:.{q[2]}f}" for v, q in zip(row["values"][k], MESH_QUANTITIES)]
            lines.append(f"| {row['case']} | r={k} | " + " | ".join(cells) + " |")
        for k, parts in row["series"]:
            cells = []
            for (ratio, limit, limit4), q in zip(parts, MESH_QUANTITIES):
                observed = ("ratio -; continued at the observed ratio: -" if ratio is None else
                            f"ratio {ratio:.4f}; continued at the observed ratio: "
                            f"{limit:.{q[2]}f}")
                cells.append(f"{observed}; continued at ratio 4: {limit4:.{q[2]}f}")
            lines.append(f"| {row['case']} | r={k}, {2 * k}, {4 * k}: the band the series ends in | "
                         + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---- TP4: the mesh r = 8 -----------------------------------------------------------------
#: TP4-2 (docs/th_coupling.md, section 8, subsection "TP4, NEACRP rod ejection on the mesh
#: r = 8"): the expectation written before the run, highest fuel centre temperature of B2
#: at 5 s, C
TP4_CENTRE_EXPECTED = (1571.8, 1572.2)
#: TP4-4 (same subsection): the rod worth on the mesh r = 8 of the uncoupled model, pcm,
#: and the allowed difference
TP4_ROD_WORTH_PCM = dict(A1=813.57, B1=829.27, C1=954.5)
TP4_ROD_WORTH_ALLOWED = 1.0
#: TP4-5 (same subsection): the maximum power on r = 4, %; the maximum on r = 8 has to lie
#: above it for A1 and below it for B1 and C1
TP4_MAX_POWER_R4 = dict(A1=73.64, B1=301.97, C1=474.56)
TP4_MAX_POWER_DIRECTION = dict(A1="above", B1="below", C1="below")
#: TP4-6 (same subsection, "Forecast for TP4-6"): maximum power (%) and its time (s) forecast
#: for r = 8, each as (low, high)
TP4_FORECAST = dict(A1=dict(power=(104.0, 121.0), time=(0.50, 0.59)),
                    B1=dict(power=(242.0, 271.0), time=(0.51, 0.54)),
                    C1=dict(power=(417.0, 445.0), time=(0.255, 0.28)))


def _tp4_record(records, case):
    """The record TP4 judges for ``case``: the r = 8 record that the TP3-8b row selects."""
    return _reference_transient(records, case, refine=8)


def _tp3_definition(cid):
    for row in TP3_FULL + TP3_ZERO:
        if row[0] == cid:
            return row
    raise KeyError(cid)


def _tp4_against_reference(rows, tp4_id, tp3_id, case, records):
    """One row of TP4 that is a row of TP3 on the r = 8 record: same reference, same
    allowed value, same reading of the summary."""
    _, ref_key, key, tol, unit, what = _tp3_definition(tp3_id)
    published = REFERENCES[ref_key][case]
    allowed = (f"{tol:g} % of rated (ref {published} %)" if unit == "%"
               else f"{tol:g} {unit} (ref {published})")
    subject = f"{case}, r=8, {what}"
    r = _tp4_record(records, case)
    if r is None:
        rows.append(Row(tp4_id, subject, "not run", allowed, "not run"))
        return
    v = r["transient"]["summary"][key]
    if v is None:
        rows.append(Row(tp4_id, subject, "no value", allowed, "fail"))
        return
    d = v - published
    rows.append(Row(tp4_id, subject, f"{v:.4g} ({d:+.3g})", allowed, _status(abs(d) <= tol)))


def _inside(v, band):
    return "inside" if band[0] <= v <= band[1] else "outside"


def criteria_tp4(results) -> list:
    """Rows (:class:`Row`) of TP4-1 ... TP4-6 of docs/th_coupling.md, section 8, from
    ``results`` (a list of records or a folder of JSON records): the r = 8 records of
    cases B2, A1, B1 and C1, read as the rows of TP3 they name read theirs."""
    records = read_records(results) if isinstance(results, (str, os.PathLike)) else list(results)
    nr = "not run"
    rows: list = []

    # TP4-1: B2 against the published reference, as TP3-4, 5, 6, 7, 9
    for tp3 in ("TP3-4", "TP3-5", "TP3-6", "TP3-7", "TP3-9"):
        _tp4_against_reference(rows, "TP4-1", tp3, "B2", records)

    # TP4-2: the highest fuel centre temperature of B2, with the expectation of the run
    _, ref_key, key, tol, _, _ = _tp3_definition("TP3-8")
    published = REFERENCES[ref_key]["B2"]
    low, high = TP4_CENTRE_EXPECTED
    allowed = (f"{tol:g} K (ref {published}); expected {low:g} to {high:g} C before the run")
    subject = "B2, r=8, max centre at 5 s"
    r = _tp4_record(records, "B2")
    if r is None:
        rows.append(Row("TP4-2", subject, nr, allowed, nr))
    else:
        v = r["transient"]["summary"][key]
        if v is None:
            rows.append(Row("TP4-2", subject, "no value", allowed, "fail"))
        else:
            d = v - published
            # two decimals: the expectation is 0.4 K wide
            rows.append(Row("TP4-2", subject,
                            f"{v:.2f} ({d:+.2f}); {_inside(v, TP4_CENTRE_EXPECTED)} the "
                            f"expectation", allowed, _status(abs(d) <= tol)))

    # TP4-3: the zero-power cases, power and Doppler temperature at 5 s
    for case in ZERO_POWER_CASES:
        for tp3 in ("TP3-10", "TP3-11"):
            _tp4_against_reference(rows, "TP4-3", tp3, case, records)

    # TP4-4: the rod worth of the run against the uncoupled model on the same mesh
    for case in ZERO_POWER_CASES:
        expected = TP4_ROD_WORTH_PCM[case]
        allowed = f"{TP4_ROD_WORTH_ALLOWED:g} pcm (uncoupled {expected} pcm)"
        subject = f"{case}, r=8, rod worth"
        r = _tp4_record(records, case)
        if r is None:
            rows.append(Row("TP4-4", subject, nr, allowed, nr))
            continue
        worth = (r["transient"]["summary"].get("rod_worth") or {}).get("worth_pcm")
        if worth is None:
            rows.append(Row("TP4-4", subject, "no rod worth in the record", allowed, nr))
            continue
        d = worth - expected
        rows.append(Row("TP4-4", subject, f"{worth:.2f} pcm ({d:+.2f})", allowed,
                        _status(abs(d) <= TP4_ROD_WORTH_ALLOWED)))

    # TP4-5: the maximum power moves from its value on r = 4 in the direction of the margin
    for case in ZERO_POWER_CASES:
        bound, direction = TP4_MAX_POWER_R4[case], TP4_MAX_POWER_DIRECTION[case]
        allowed = f"{direction} {bound} % (r=4)"
        subject = f"{case}, r=8, maximum power against r=4"
        r = _tp4_record(records, case)
        if r is None:
            rows.append(Row("TP4-5", subject, nr, allowed, nr))
            continue
        v = r["transient"]["summary"]["max_power_percent"]
        if v is None:
            rows.append(Row("TP4-5", subject, "no value", allowed, "fail"))
            continue
        ok = v > bound if direction == "above" else v < bound
        rows.append(Row("TP4-5", subject, f"{v:.4g} % ({v - bound:+.3g})", allowed,
                        _status(ok)))

    # TP4-6: maximum power and its time, reported next to the reference and the forecast
    for case in ZERO_POWER_CASES:
        fc = TP4_FORECAST[case]
        published = (f"{REFERENCES['max_power_percent'][case]} % at "
                     f"{REFERENCES['time_of_max_power_s'][case]} s")
        forecast = (f"{fc['power'][0]:g} to {fc['power'][1]:g} % at {fc['time'][0]:g} to "
                    f"{fc['time'][1]:g} s")
        allowed = f"no criterion (published {published}; forecast {forecast})"
        subject = f"{case}, r=8, maximum power and its time"
        r = _tp4_record(records, case)
        if r is None:
            rows.append(Row("TP4-6", subject, nr, allowed, nr))
            continue
        s = r["transient"]["summary"]
        p, t = s["max_power_percent"], s["time_of_max_power_s"]
        if p is None or t is None:
            rows.append(Row("TP4-6", subject, "no value", allowed, "reported"))
            continue
        rows.append(Row("TP4-6", subject,
                        f"{p:.4g} % at {t:.3f} s; power {_inside(p, fc['power'])} the forecast"
                        f", time {_inside(t, fc['time'])} the forecast", allowed, "reported"))
    return rows


def markdown_table(rows) -> str:
    """The rows as a Markdown table."""
    lines = ["| Id | Subject | Measured | Allowed | Result |", "|---|---|---|---|---|"]
    lines += [f"| {r.id} | {r.subject} | {r.measured} | {r.allowed} | {r.status} |" for r in rows]
    return "\n".join(lines)


def costs_table(records) -> str:
    """One line for each record: mesh, adapter, costs."""
    lines = ["| Record | Kind | Mesh | Adapter | Iterations / windows | s per eigen solve | "
             "s per window | TH ms per solve | Wall s |", "|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        c = r["steady"]["costs"]
        mesh = f"r={r['refine']}, nz={r['nz']}"
        if r["kind"] == "steady":
            lines.append(f"| {r.get('file', '')} | steady | {mesh} | {r['adapter']} | "
                         f"{c['iterations']} ({c['eigen_solves']} solves) | "
                         f"{c['seconds_per_eigen_solve']:.2f} | - | "
                         f"{1e3 * c['thermal_seconds_per_solve']:.2f} | {c['seconds']:.0f} |")
        else:
            t = r["transient"]["costs"]
            s = r["transient"]["summary"]
            lines.append(f"| {r.get('file', '')} | transient {r['scheme']} | {mesh} | "
                         f"{r['adapter']} | {s['windows']} ({s['passes']} passes) | "
                         f"{c['seconds_per_eigen_solve']:.2f} | {t['seconds_per_window']:.2f} | "
                         f"{1e3 * t['thermal_seconds_per_pass']:.2f} | "
                         f"{c['seconds'] + t['initialize_seconds'] + t['march_seconds']:.0f} |")
    return "\n".join(lines)


# ---- command line ------------------------------------------------------------------------
def _parser():
    p = argparse.ArgumentParser(prog="python -m garnet.benchmarks.neacrp_coupled",
                                description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("steady", "transient"):
        s = sub.add_parser(name)
        s.add_argument("case", choices=("A1", "A2", "B1", "B2", "C1", "C2"))
        s.add_argument("--adapter", default="internal")
        s.add_argument("--adapter-option", action="append", default=[], metavar="KEY=VALUE",
                       help="option of the adapter's participant (repeatable; the value is "
                            "read as JSON if it parses), or a JSON object of options; "
                            "runner=spool:FOLDER or runner=local:COMMAND make a runner")
        s.add_argument("--refine", type=int, default=4)
        s.add_argument("--nz", type=int, default=57)
        s.add_argument("--relaxation", type=float, default=1.0)
        s.add_argument("--anderson", type=int, default=0)
        s.add_argument("--max-iterations", type=int, default=40)
        s.add_argument("--th-split", type=int, default=1,
                       help="thermal channels per assembly side (default 1)")
        s.add_argument("--out", required=True)
        s.add_argument("--quiet", action="store_true")
        if name == "transient":
            s.add_argument("--scheme", choices=("implicit", "explicit"), default="implicit")
            s.add_argument("--window", type=float, default=None,
                           help="constant window width in s (default: KOMODO's steps)")
            s.add_argument("--t-end", type=float, default=5.0)
            s.add_argument("--power-rule", choices=("end", "mean"), default="mean",
                           help="power given to the thermal step of a window: mean, the mean "
                                "of the powers at its start and end (default), or end, the "
                                "power at its end")
            s.add_argument("--time-scheme", default="bdf2")
            s.add_argument("--step", type=float, default=None,
                           help="largest neutronics step inside a window (default: the window)")
            s.add_argument("--window-iterations", type=int, default=30)
            s.add_argument("--null", action="store_true", help="hold the rod")
            s.add_argument("--no-rod-worth", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("folder")
    r.add_argument("--costs", action="store_true")
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "report":
        records = read_records(args.folder)
        print(markdown_table(criteria(records)))
        print()
        print(other_adapters_table(other_adapters(records)))
        print()
        print(mesh_dependence_table(records))
        if args.costs:
            print()
            print(costs_table(records))
        print()
        print("TP4, NEACRP rod ejection on the mesh r = 8:")
        print()
        print(markdown_table(criteria_tp4(records)))
        return 0
    started = time.perf_counter()
    steady = steady_state(args.case, args.adapter, args.refine, args.nz,
                          adapter_options=parse_adapter_options(args.adapter_option),
                          relaxation=args.relaxation, anderson_depth=args.anderson,
                          max_iterations=args.max_iterations,
                          model_options=(dict(th_split=args.th_split) if args.th_split != 1
                                         else None),
                          verbose=not args.quiet)
    print(f"steady: boron {steady.boron:.4f} ppm, converged {steady.result.converged}, "
          f"{steady.result.iterations} iterations, {steady.costs['eigen_solves']} eigen solves, "
          f"{steady.costs['seconds_per_eigen_solve']:.2f} s per solve, TH "
          f"{1e3 * steady.costs['thermal_seconds_per_solve']:.2f} ms", flush=True)
    tr = None
    if args.command == "transient":
        tr = rod_ejection(steady, t_end=args.t_end, window=args.window, scheme=args.scheme,
                          power=args.power_rule, time_scheme=args.time_scheme,
                          neutronics_max_step=args.step, max_iterations=args.window_iterations,
                          null=args.null, with_rod_worth=not args.no_rod_worth,
                          verbose=not args.quiet)
        s = tr.summary
        print(f"transient: max {s['max_power_percent']:.4g} % at {s['time_of_max_power_s']:.3f} s;"
              f" at {s['final_time_s']:g} s: {s['final_power_percent']:.4g} %, Doppler "
              f"{s['final_doppler_C']:.2f} C, centre {s['final_centre_C']:.1f} C, outlet "
              f"{s['final_outlet_C']:.2f} C; {s['windows']} windows, {s['passes']} passes, "
              f"{tr.costs['seconds_per_window']:.1f} s per window", flush=True)
    rec = record(steady, tr, command=["neacrp_coupled"] + list(sys.argv[1:] if argv is None
                                                                else argv),
                 wall_seconds=time.perf_counter() - started)
    write_record(rec, args.out)
    print(f"written {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
