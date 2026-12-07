#!/usr/bin/env bash
#
# Bernal 3D ADF benchmark on merlin7 CPU with the map checked against the paper
# (examples/bernal_adf_benchmark.paper_map, 2026-12-07: the inner corners
# (a,b) = (4,4) are reflector, not fuel). Reruns every Bernal record of
# vv/verification/code-to-code/adf-equivalence: run_cases.py bernal (r = 1-6 and the
# axial-ADF variant, ~1.5 min) and run_bernal_ladder.py r = 7, 8, 10, 12, 14,
# 16 plus the r = 7 tight-tolerance check. One single-thread job per step, all
# independent. Run on a Merlin login node:
#
#   bash slurm/stage_and_submit_bernal_ladder.sh          # SBATCH=echo for a dry run
#
# Expected time (2026-12-05 old-map ladder, 2 local threads, ADF off + on):
# r7 1.4 min, r8 2.4, r10 5.4, r12 8.1, r14 15, r16 52 min; one thread here,
# so r14/r16 go to the daily partition (4 h limit), the rest to hourly.
# Output: vv/verification/code-to-code/adf-equivalence/data/{bernal.json,
# bernal_ladder/r<R>.json, r7_tight.json} in the project (overwriting the
# old-map records, which stay in git history); markers and logs in
# results/bernal-ladder/{out/<step>.done, logs/}. Then, on the workstation:
#   cd vv/verification/code-to-code/adf-equivalence && make PYTHON=...   (figures, tables, PDF)
#
# vvtools imports matplotlib, which envs/precice lacks: the jobs put the x86
# cp312 matplotlib copied to results/followups-20261207/bernal/pysite on
# PYTHONPATH (checked in each job before it runs).
#
# Overrides: SBATCH (e.g. "echo"); BERNAL_FINE=1 also submits r = 20 (daily,
# 24 h, 24 GB; single-thread estimate 7-15 h from the r14 -> r16 cost growth)
# and the r = 12 tight-tolerance check (hourly), for a ~1 pcm convergence claim.

set -euo pipefail

project=/data/user/poncet_m/GARNET
python_bin="$project/envs/precice/bin/python"
pysite="$project/results/followups-20261207/bernal/pysite"
sbatch_cmd="${SBATCH:-sbatch}"
results="$project/results/bernal-ladder"

test -x "$python_bin"
test -d "$pysite/matplotlib"
mkdir -p "$results/out" "$results/logs"
rm -f "$results"/out/*.done
stage="$(bash "$project/slurm/stage_repo.sh" bernal-ladder)"
export GARNET_REPO="$stage" BERNAL_PYTHON="$python_bin" \
    BERNAL_DEST="$project/vv/verification/code-to-code/adf-equivalence/data" \
    PYTHONPATH="$pysite" MPLCONFIGDIR="$results/mplconfig"

submit() {   # submit STEP PARTITION LIMIT ARGS...
    local step="$1" partition="$2" limit="$3"; shift 3
    local id
    local mem=16G
    if [[ "$step" == r20 ]]; then mem=24G; fi
    id="$($sbatch_cmd --parsable --clusters=merlin7 --partition="$partition" --nodes=1 \
        --ntasks=1 --cpus-per-task=1 --hint=nomultithread --mem="$mem" --time="$limit" \
        --job-name="bernal-$step" --chdir="$results/logs" \
        --output="$results/logs/$step-%j.log" --export=ALL \
        "$stage/slurm/run_with_done.sh" "$results/out/$step.done" \
        bash "$stage/slurm/run_bernal_job.sh" "$@")"
    printf '%-10s job %s  (%s, %s)\n' "$step" "${id%%;*}" "$partition" "$limit"
}

submit cases   hourly 00:30:00 cases
submit r7      hourly 00:30:00 ladder 7
submit r7tight hourly 00:30:00 ladder 7 tight
submit r8      hourly 00:30:00 ladder 8
submit r10     hourly 00:59:00 ladder 10
submit r12     hourly 00:59:00 ladder 12
submit r14     daily  02:00:00 ladder 14
submit r16     daily  04:00:00 ladder 16
if [[ "${BERNAL_FINE:-0}" == 1 ]]; then
    submit r12tight hourly 00:59:00 ladder 12 tight
    submit r20      daily  24:00:00 ladder 20
fi
