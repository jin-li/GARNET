#!/usr/bin/env bash
#
# DRAFT for Monday 2026-12-07 -- not run on the cluster yet.
# Written 2026-12-05. Review, then run on a Merlin login node:
#
#   bash slurm/drafts/neumann_precond_gpu_sweep.sh        # SBATCH=echo for a dry run
#
# Purpose: back up or refute the claim that the Neumann polynomial
# preconditioner (precond_degree 1-3) pays off on the GPU
# (tests/verification/test_preconditioner.py docstring, DiffusionEigenSolver
# docstring; REVIEW_QUEUE.md row "test_preconditioner.py": on CPU degree 3
# cuts iterations but costs 2.0x Jacobi wall time, and no GPU number for
# degree 3 exists). One GH200 job runs
# benchmark-results/neumann-precond-gpu/run_sweep.py --preset gpu:
#   cold  single cold-start CG solve, rtol 1e-10, 2-group PWR cube n = 32/96/192
#         (3.3e4 .. 7.1e6 cells): Jacobi vs Neumann degree 0-3;
#   eigen full k-eigenvalue solves, degree 0-3: IAEA-3D r = 2/4/8/12
#         (4.4e4 .. 9.5e6 cells, 2 groups) and HP-MR 3-D r4z50 / r8z100
#         (2.6e5 / 2.1e6 cells, 11 groups); best of 3 at tol_k 1e-8 /
#         tol_source 1e-7 plus one matched-accuracy run per degree at 1e-9/1e-8,
#         k against plain Jacobi at 1e-9/1e-8 on the same mesh.
# Every row carries k / dk pcm and wall time / outer / inner / apply counts,
# device name and source provenance (staged PROVENANCE.txt).
#
# Expected runtime: ~12-15 min on one GH200 (estimate from the stored GH200
# records of benchmark-results/garnet-vs-femffusion/data/perf: IAEA r12
# 2.5 s and HP-MR r8z100 14.5 s per degree-2 solve at 1e-7, x1.4 for Jacobi,
# x1.2-1.4 for the tighter tolerances, 17 solves per case); limit 40 min.
# Output (in the project, readable through the mount):
#   results/neumann-precond-gpu/sweep-gh200-<stamp>.json   all rows
#   results/neumann-precond-gpu/logs/neumann-precond-<job>.log   progress + table
#   results/neumann-precond-gpu/sweep-gh200-<stamp>.done   exit status (trap)
#   results/neumann-precond-gpu/PROVENANCE.txt             staged source state
# Afterwards, on the workstation:
#   python benchmark-results/neumann-precond-gpu/run_sweep.py \
#       --summarize results/neumann-precond-gpu/sweep-gh200-<stamp>.json
# and follow benchmark-results/neumann-precond-gpu/README.md (verdict rules,
# what to change in the test comment).
#
# Overrides: SBATCH (e.g. "echo"), GARNET_NEUMANN_TIME (default 00:40:00),
# GARNET_NEUMANN_ARGS (extra run_sweep.py arguments, e.g. "--repeats 5").

set -euo pipefail

name=neumann-precond-gpu
project=/data/user/poncet_m/GARNET
results="$project/results/$name"
python_bin=/data/scratch/shared/poncet_m/garnet-gh-py313-v1/bin/python
sbatch_cmd="${SBATCH:-sbatch}"
time_limit="${GARNET_NEUMANN_TIME:-00:40:00}"
stamp="$(date +%Y%m%dT%H%M%S)"
read -r -a extra <<<"${GARNET_NEUMANN_ARGS:-}"

test -x "$python_bin"
mkdir -p "$results/logs"
# Frozen copy of the working tree (uncommitted changes included) + PROVENANCE.txt.
stage="$(bash "$project/slurm/stage_repo.sh" "$name")"
export GARNET_REPO="$stage" GARNET_PYTHON_BIN="$python_bin"

# run_with_done.sh writes the exit status to the .done file on any exit
# (trap on EXIT; 143 = time limit), so completion is visible without squeue.
id="$($sbatch_cmd --parsable --clusters=gmerlin7 --partition=gh-hourly \
    --gres=gpu:1 --nodes=1 --cpus-per-task=1 --hint=nomultithread --mem=46G \
    --time="$time_limit" --job-name=neumann-precond --chdir="$results/logs" \
    --output="$results/logs/neumann-precond-%j.log" --export=ALL \
    "$stage/slurm/run_with_done.sh" "$results/sweep-gh200-$stamp.done" \
    "$python_bin" -u benchmark-results/neumann-precond-gpu/run_sweep.py \
        --device gpu --preset gpu --repeats 3 \
        --output "$results/sweep-gh200-$stamp.json" "${extra[@]}")"
printf 'neumann-precond  job %s  (gh-hourly, %s)\n' "${id%%;*}" "$time_limit"
printf 'done marker: %s\n' "$results/sweep-gh200-$stamp.done"
