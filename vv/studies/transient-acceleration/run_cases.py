"""Steps 07i/07j rerun: HP-MR adaptive BDF against a tight time reference.

    OMP_NUM_THREADS=1 PYTHONPATH=../../.. python run_cases.py slow-symmetric
    OMP_NUM_THREADS=1 PYTHONPATH=../../.. python run_cases.py fast-symmetric
    OMP_NUM_THREADS=1 PYTHONPATH=../../.. python run_cases.py fast-asymmetric

One case per process (each a few minutes on one CPU core). Writes
data/hpmr-bdf-<case>.json.

The problem, trajectory and candidate runs are exactly those of
examples/hpmr_bdf_cpu_benchmark.py (refine 2, 11 groups, polar drums, 4
control intervals with BDF restarts at the knots, monolithic FGMRES steps,
tol_step 1e-8), called through that script's own _trajectory_frames,
_problem_at and _run; the 07i command was

    examples/hpmr_bdf_cpu_benchmark.py --refine 2 --reference-steps 64
        --reference-scheme bdf1 --candidate-steps 8 --schemes bdf5
        --adaptive-rtols 1e-3 --rejection-strategy error

Runs per case:
  ref      fixed BDF2, --ref-steps steps, tol_step --ref-tol, multigroup rtol 1e-11
  check    fixed BDF2, half the steps, same tolerances (reference error estimate)
  be64     fixed backward Euler, 64 steps, tol_step 1e-8 (the old 07i/07j reference)
  adaptive BE and automatic BDF5 at each --rtols, error-scaled rejection,
           initial width duration/8 (as in 07i/07j)
Errors are against `ref` (interpolated to each run's accepted times) and, for
continuity with the old record, against be64 (the example's metric).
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
import vvtools as vv  # noqa: E402

from garnet.benchmarks.hpmr_transient_bench import build_case  # noqa: E402
from garnet.transient import TransientSolver  # noqa: E402
from garnet.tri import TriDiffusionEigenSolver, TriGroupOperator  # noqa: E402

_spec = importlib.util.spec_from_file_location("hpmr_bdf_cpu_benchmark",
                                               REPO / "examples" / "hpmr_bdf_cpu_benchmark.py")
EX = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EX)

DURATION = {"slow-symmetric": 0.8, "fast-symmetric": 0.08, "fast-asymmetric": 0.08}
REFINE, SAMPLES, INTERVALS, BE_STEPS, CAND_STEPS = 2, 10, 4, 64, 8


def run_tight(problem, kinetics, steady, frames, duration, steps, scheme, tol_step):
    """EX._run with a tighter step and multigroup tolerance (reference only)."""
    solver = TransientSolver(
        problem.grid, EX._problem_at(problem, frames, duration), kinetics,
        bc=problem.bc, active=problem.active, mask_bc=problem.mask_bc,
        mix_material=problem.mix_material, mix_weight=problem.mix_weight,
        group_operator=TriGroupOperator, eig_solver=TriDiffusionEigenSolver,
        precond_degree=1, device="cpu")
    start = time.perf_counter()
    result = solver.solve(
        t_end=duration, dt=duration / steps, initial_steady=steady,
        time_scheme=scheme, step_solver="monolithic", tol_step=tol_step,
        bdf_restart_times=duration * np.arange(1, len(frames) - 1) / (len(frames) - 1),
        multigroup_kwargs={"scatter_sweeps": 3, "rtol": 1e-11,
                           "inner_rtol": 1e-3, "precond_degree": 1})
    return result, time.perf_counter() - start


def summary(label, result, wall, **extra):
    widths = list(result.step_widths)
    return dict(
        label=label, scheme=result.time_scheme, wall_s=wall,
        accepted_steps=len(result.times) - 1, rejected_steps=int(result.rejected_steps),
        inner_iterations=int(result.total_inner_iterations),
        fgmres_applications=int(sum(result.step_iterations) + sum(result.rejected_step_iterations)),
        rejected_fgmres_applications=int(sum(result.rejected_step_iterations)),
        min_dt=min(widths) if widths else None, max_dt=max(widths) if widths else None,
        order_counts={str(q): list(result.time_orders).count(q) for q in sorted(set(result.time_orders))},
        times=np.asarray(result.times).tolist(), power=np.asarray(result.power).tolist(), **extra)


def errors(result, ref):
    """Errors of `result` against `ref` at result's accepted times."""
    t, p = np.asarray(result.times), np.asarray(result.power)
    pr = np.interp(t, ref.times, ref.power)
    return dict(max_power_relative_error=float(np.max(np.abs(p - pr) / np.abs(pr))),
                final_power_relative_error=float(abs(p[-1] - ref.power[-1]) / abs(ref.power[-1])),
                final_flux_relative_error=float(np.linalg.norm(result.flux_numpy - ref.flux_numpy)
                                                / np.linalg.norm(ref.flux_numpy)))


def errors_old_metric(result, be):
    """The example's metric: result interpolated onto the 64-step BE times."""
    pc = np.interp(be.times, result.times, result.power)
    return dict(max_power_relative_error=float(np.max(np.abs(pc - be.power) / np.abs(be.power))),
                final_flux_relative_error=float(np.linalg.norm(result.flux_numpy - be.flux_numpy)
                                                / np.linalg.norm(be.flux_numpy)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=sorted(DURATION))
    ap.add_argument("--ref-steps", type=int, default=256)
    ap.add_argument("--ref-scheme", default="bdf2")
    ap.add_argument("--ref-tol", type=float, default=1e-10)
    ap.add_argument("--rtols", type=float, nargs="+", default=[1e-3])
    ap.add_argument("--no-check", action="store_true", help="skip the half-step reference check")
    args = ap.parse_args()
    case, duration = args.case, DURATION[args.case]
    t_all = time.perf_counter()

    problem, kinetics = build_case(REFINE, nz=0, groups="11")
    steady = TriDiffusionEigenSolver(
        problem.grid, problem.materials, problem.material_map, bc=problem.bc,
        active=problem.active, mask_bc=problem.mask_bc, mix_material=problem.mix_material,
        mix_weight=problem.mix_weight, precond_degree=1, device="cpu").solve(tol_k=1e-11, tol_source=1e-10)
    assert steady.converged
    frames = EX._trajectory_frames(problem, REFINE, INTERVALS + 1, case == "fast-asymmetric",
                                   samples=SAMPLES)

    def log(s):
        print(f"[{case} {time.perf_counter() - t_all:7.1f}s] {s}", flush=True)

    ref, w = run_tight(problem, kinetics, steady, frames, duration, args.ref_steps, args.ref_scheme,
                       args.ref_tol)
    runs = [summary("ref", ref, w, tol_step=args.ref_tol, requested_steps=args.ref_steps)]
    log(f"ref {args.ref_scheme} N={args.ref_steps}: {w:.1f}s, P_end={ref.power[-1]:.8f}")
    if not args.no_check:
        chk, w = run_tight(problem, kinetics, steady, frames, duration, args.ref_steps // 2,
                           args.ref_scheme, args.ref_tol)
        runs.append(summary("check", chk, w, tol_step=args.ref_tol, requested_steps=args.ref_steps // 2,
                            vs_ref=errors(chk, ref)))
        log(f"check N={args.ref_steps // 2}: {w:.1f}s, vs ref {runs[-1]['vs_ref']}")

    be, w = EX._run(problem, kinetics, steady, frames, duration, BE_STEPS, "bdf1")
    runs.append(summary("be64", be, w, tol_step=1e-8, requested_steps=BE_STEPS, vs_ref=errors(be, ref)))
    log(f"be64: {w:.1f}s, vs ref {runs[-1]['vs_ref']}")

    for rtol in args.rtols:
        for scheme, label in (("bdf1", "adaptive_be"), ("bdf5", "automatic_bdf5")):
            res, w = EX._run(problem, kinetics, steady, frames, duration, CAND_STEPS, scheme, adaptive_bdf={
                "rtol": rtol, "min_dt": duration / BE_STEPS / 4096, "max_dt": duration / INTERVALS,
                "automatic_order": scheme != "bdf1", "rejection_strategy": "error",
                "reject_max_factor": 0.5})
            runs.append(summary(label, res, w, tol_step=1e-8, adaptive_rtol=rtol,
                                requested_steps=CAND_STEPS, vs_ref=errors(res, ref),
                                vs_be64=errors_old_metric(res, be)))
            log(f"{label} rtol {rtol:g}: {w:.1f}s acc/rej {runs[-1]['accepted_steps']}/"
                f"{runs[-1]['rejected_steps']} orders {runs[-1]['order_counts']} vs ref {runs[-1]['vs_ref']}")

    prov = vv.provenance()
    dirty = subprocess.run(["git", "-c", f"safe.directory={REPO}", "status", "--porcelain", "--", "garnet"],
                           cwd=REPO, capture_output=True, text=True).stdout.split("\n")
    dirty = [ln[3:] for ln in dirty if ln.strip()]
    prov["code_state"] = (f"commit {prov['commit']}, " + (f"plus uncommitted garnet/ changes: {', '.join(dirty)}"
                                                          if dirty else "garnet/ clean"))
    prov["host_note"] = ("WSL2 laptop (i5-1145G7) capped to 3 cores and shared with other work; one "
                         "compute process at a time; wall times indicative, counts portable")
    R = vv.Report(__file__)
    R.save_json(f"hpmr-bdf-{case}.json", dict(
        provenance=prov,
        setup=dict(case=case, duration_s=duration, refine=REFINE, groups=11, samples=SAMPLES,
                   control_intervals=INTERVALS, restart_at_knots=True, step_solver="monolithic",
                   candidate_tol_step=1e-8, candidate_multigroup_rtol=1e-9,
                   reference=dict(scheme=args.ref_scheme, steps=args.ref_steps, tol_step=args.ref_tol,
                                  multigroup_rtol=1e-11),
                   adaptive=dict(rtols=args.rtols, initial_steps=CAND_STEPS, rejection_strategy="error",
                                 reject_max_factor=0.5, min_dt=duration / BE_STEPS / 4096,
                                 max_dt=duration / INTERVALS),
                   error_metric=("vs_ref: max over the run's accepted times of |P/P_ref - 1| with P_ref "
                                 "linearly interpolated; final flux relative L2. vs_be64: the example's "
                                 "metric (run interpolated onto the 64-step BE times)")),
        total_seconds=time.perf_counter() - t_all, runs=runs))
    log("done")


if __name__ == "__main__":
    main()
