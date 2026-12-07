"""Step 07j coupled-feedback gates rerun against a tight time reference.

    OMP_NUM_THREADS=2 PYTHONPATH=../../.. python run_coupled.py stress-2g
    OMP_NUM_THREADS=2 PYTHONPATH=../../.. python run_coupled.py physical-11g

One gate per process. Writes data/hpmr-coupled-<gate>.json.

The gates are those of 07j (2026-08-18), run through
examples/hpmr_adaptive_coupled_benchmark.py's own `_run` and its problem
helpers (refine 2, polar drums, slow-symmetric 0.8 s drum move, 4 control
intervals, thermal exchange every 0.2 s = at each knot, monolithic FGMRES
steps, tol_step 1e-8):

  stress-2g     2 groups, heat capacity x 0.005 (the accelerated-feedback
                stress test; the 07j command was
                `--groups 2 --thermal-mass-scale 0.005 --candidate-schemes bdf1 bdf5`)
  physical-11g  11 groups, physical thermal mass (`--groups 11 ...`)

Runs per gate (all from ONE converged coupled steady state):
  ref      fixed BDF2, --ref-steps steps, tol_step --ref-tol, multigroup rtol
           1e-11, BDF restart at the knots (= the thermal exchanges)
  check    the same with half the steps (reference time-error estimate)
  be64     fixed backward Euler, 64 steps (the 07j reference), via the example
  adaptive BE and automatic BDF5 at each --rtols, via the example
Errors: power vs `ref` (ref interpolated to each run's accepted times), mean
and peak fuel temperature at the thermal-exchange times (exact grid points
in every run), final normalized flux shape. The Lie-splitting error in
dt_thermal is common to every run here and is NOT measured.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "examples"))
import vvtools as vv  # noqa: E402

from garnet.benchmarks.hpmr_thermal import build_hpmr_coupling  # noqa: E402
from garnet.benchmarks.hpmr_transient_bench import build_case  # noqa: E402
from garnet.coupling import CoupledSolver, coupled_transient  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "hpmr_adaptive_coupled_benchmark", REPO / "examples" / "hpmr_adaptive_coupled_benchmark.py")
EX = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EX)

GATES = {"stress-2g": ("2", 0.005), "physical-11g": ("11", 1.0)}
CASE, REFINE, SAMPLES, INTERVALS, BE_STEPS, CAND_STEPS = "slow-symmetric", 2, 10, 4, 64, 8


def run_ref(ctx, problem_at, duration, steps, scheme, tol_step, steady):
    transient = {"time_scheme": scheme, "step_solver": "monolithic", "tol_step": tol_step,
                 "bdf_restart_times": duration * np.arange(1, INTERVALS) / INTERVALS,
                 "multigroup_kwargs": {"scatter_sweeps": 3, "rtol": 1e-11,
                                       "inner_rtol": 1e-3, "precond_degree": 1}}
    return coupled_transient(ctx, t_end=duration, dt=duration / steps, dt_thermal=duration / INTERVALS,
                             problem_at=problem_at, transient_kwargs=transient, profile=True,
                             initial_coupled_steady=steady)


def run_example(ctx, problem_at, duration, initial_steps, steady, *, adaptive, rtol, scheme):
    """EX._run, with the shared coupled steady state passed through."""
    orig = EX.coupled_transient

    def with_steady(*a, **k):
        return orig(*a, initial_coupled_steady=steady, **k)
    EX.coupled_transient = with_steady
    try:
        return EX._run(ctx, problem_at, duration, initial_steps, duration / INTERVALS,
                       adaptive=adaptive, rtol=rtol, control_intervals=INTERVALS, scheme=scheme)
    finally:
        EX.coupled_transient = orig


def at_exchanges(res, values, duration):
    out = []
    for t in np.linspace(0.0, duration, INTERVALS + 1):
        i = int(np.argmin(np.abs(np.asarray(res.times) - t)))
        assert np.isclose(res.times[i], t, rtol=1e-12, atol=1e-14), (t, res.times[i])
        out.append(values[i])
    return np.asarray(out)


def summary(label, res, active, **extra):
    c = res.counters
    widths = list(res.step_widths)
    return dict(
        label=label, scheme=res.time_scheme, wall_s=res.seconds,
        accepted_steps=int(res.steps), rejected_steps=int(res.rejected_steps),
        inner_iterations=int(c["neutron_inner_iterations"]),
        fgmres_applications=int(c["neutron_total_outer_iterations"]),
        rejected_fgmres_applications=int(c["neutron_rejected_outer_iterations"]),
        thermal_steps=int(c["thermal_steps"]), thermal_iterations=int(c["thermal_iterations"]),
        min_dt=min(widths) if widths else None, max_dt=max(widths) if widths else None,
        order_counts={str(q): list(res.time_orders).count(q) for q in sorted(set(res.time_orders))},
        times=np.asarray(res.times).tolist(), power=np.asarray(res.power).tolist(),
        mean_temperature=np.asarray(res.mean_temperature).tolist(),
        peak_temperature=np.asarray(res.peak_temperature).tolist(),
        mean_temperature_rise_k=float(res.mean_temperature[-1] - res.mean_temperature[0]),
        **extra)


def errors(res, ref, active, duration):
    t, p = np.asarray(res.times), np.asarray(res.power)
    pr = np.interp(t, ref.times, ref.power)
    flux = EX._normalized_flux(res, active) - EX._normalized_flux(ref, active)
    return dict(
        max_power_relative_error=float(np.max(np.abs(p - pr) / np.abs(pr))),
        final_power_relative_error=float(abs(p[-1] - ref.power[-1]) / abs(ref.power[-1])),
        max_mean_temperature_error_k=float(np.max(np.abs(
            at_exchanges(res, res.mean_temperature, duration)
            - at_exchanges(ref, ref.mean_temperature, duration)))),
        max_peak_temperature_error_k=float(np.max(np.abs(
            at_exchanges(res, res.peak_temperature, duration)
            - at_exchanges(ref, ref.peak_temperature, duration)))),
        final_flux_shape_relative_error=float(np.linalg.norm(flux)))


def errors_old_metric(res, be):
    """The example's power metric: run interpolated onto the 64-step BE times."""
    pc = np.interp(be.times, res.times, res.power)
    return dict(max_power_relative_error=float(np.max(np.abs(pc - be.power) / np.abs(be.power))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gate", choices=sorted(GATES))
    ap.add_argument("--ref-steps", type=int, default=256)
    ap.add_argument("--ref-scheme", default="bdf2")
    ap.add_argument("--ref-tol", type=float, default=1e-10)
    ap.add_argument("--rtols", type=float, nargs="+", default=[1e-3, 1e-4])
    args = ap.parse_args()
    groups, mass = GATES[args.gate]
    duration, asymmetric = EX.CASE_DEFINITIONS[CASE]
    t_all = time.perf_counter()

    def log(s):
        print(f"[{args.gate} {time.perf_counter() - t_all:7.1f}s] {s}", flush=True)

    problem, _ = build_case(REFINE, nz=0, groups=groups)
    ctx = EX._scaled_thermal_mass(build_hpmr_coupling(problem, device="cpu"), mass)
    frames = EX._trajectory_frames(problem, REFINE, INTERVALS + 1, asymmetric, samples=SAMPLES)
    problem_at = EX._problem_at(problem, frames, duration)
    t0 = time.perf_counter()
    steady = CoupledSolver(ctx).solve(tol=1e-8, anderson_depth=5)
    assert steady.converged
    steady_s = time.perf_counter() - t0
    log(f"coupled steady {steady_s:.1f}s k={steady.k_eff:.7f}")
    active = problem.active

    ref = run_ref(ctx, problem_at, duration, args.ref_steps, args.ref_scheme, args.ref_tol, steady)
    runs = [summary("ref", ref, active, tol_step=args.ref_tol, requested_steps=args.ref_steps)]
    log(f"ref {args.ref_scheme} N={args.ref_steps}: {ref.seconds:.1f}s P_end={ref.power[-1]:.8f} "
        f"dTmean={runs[-1]['mean_temperature_rise_k']:.5f} K")
    chk = run_ref(ctx, problem_at, duration, args.ref_steps // 2, args.ref_scheme, args.ref_tol, steady)
    runs.append(summary("check", chk, active, tol_step=args.ref_tol, requested_steps=args.ref_steps // 2,
                        vs_ref=errors(chk, ref, active, duration)))
    log(f"check: {chk.seconds:.1f}s vs ref {runs[-1]['vs_ref']}")
    be = run_example(ctx, problem_at, duration, BE_STEPS, steady, adaptive=False, rtol=None, scheme="bdf1")
    runs.append(summary("be64", be, active, tol_step=1e-8, requested_steps=BE_STEPS,
                        vs_ref=errors(be, ref, active, duration)))
    log(f"be64: {be.seconds:.1f}s vs ref {runs[-1]['vs_ref']}")
    for rtol in args.rtols:
        for scheme, label in (("bdf1", "adaptive_be"), ("bdf5", "automatic_bdf5")):
            res = run_example(ctx, problem_at, duration, CAND_STEPS, steady, adaptive=True, rtol=rtol,
                              scheme=scheme)
            runs.append(summary(label, res, active, tol_step=1e-8, adaptive_rtol=rtol,
                                requested_steps=CAND_STEPS, vs_ref=errors(res, ref, active, duration),
                                vs_be64=errors_old_metric(res, be)))
            r = runs[-1]
            log(f"{label} rtol {rtol:g}: {res.seconds:.1f}s acc/rej {r['accepted_steps']}/"
                f"{r['rejected_steps']} inner {r['inner_iterations']} orders {r['order_counts']} "
                f"vs ref {r['vs_ref']}")

    prov = vv.provenance()
    dirty = subprocess.run(["git", "-c", f"safe.directory={REPO}", "status", "--porcelain", "--", "garnet"],
                           cwd=REPO, capture_output=True, text=True).stdout.split("\n")
    dirty = [ln[3:] for ln in dirty if ln.strip()]
    prov["code_state"] = (f"commit {prov['commit']}, " + (
        f"plus uncommitted garnet/ changes by other work (not on this code path): {', '.join(dirty)}"
        if dirty else "garnet/ clean"))
    prov["host_note"] = ("WSL2 laptop (i5-1145G7), OMP_NUM_THREADS=2 pinned to cores 0-5 under nice and "
                         "shared with other agents; one compute process at a time; wall times indicative, "
                         "counts portable")
    vv.Report(__file__).save_json(f"hpmr-coupled-{args.gate}.json", dict(
        provenance=prov,
        setup=dict(gate=args.gate, case=CASE, duration_s=duration, refine=REFINE, groups=int(groups),
                   thermal_mass_scale=mass, samples=SAMPLES, control_intervals=INTERVALS,
                   thermal_exchange_s=duration / INTERVALS, restart_at_knots=True,
                   step_solver="monolithic", candidate_tol_step=1e-8, candidate_multigroup_rtol=1e-9,
                   coupled_steady=dict(tol=1e-8, anderson_depth=5, k_eff=float(steady.k_eff),
                                       seconds=steady_s, shared_by_all_runs=True),
                   reference=dict(scheme=args.ref_scheme, steps=args.ref_steps, tol_step=args.ref_tol,
                                  multigroup_rtol=1e-11),
                   adaptive=dict(rtols=args.rtols, initial_steps=CAND_STEPS, rejection_strategy="error",
                                 reject_max_factor=0.5, min_dt=duration / BE_STEPS / 4096,
                                 max_dt=duration / INTERVALS),
                   error_metric=("vs_ref: power max over the run's accepted times of |P/P_ref - 1| (P_ref "
                                 "linearly interpolated); mean/peak fuel T max abs difference at the 5 "
                                 "thermal-exchange times; final normalized-flux L2 difference. vs_be64: "
                                 "the example's metric (run interpolated onto the 64-step BE times). "
                                 "Lie-splitting error in dt_thermal is common to all runs, not measured.")),
        total_seconds=time.perf_counter() - t_all, runs=runs))
    log("done")


if __name__ == "__main__":
    main()
