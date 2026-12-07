#!/usr/bin/env bash
#
# Langenbuch/LMW 3-D kinetics on fine meshes against the QUANDRY 10 cm trace
# (V&V review queue, vv-twigl-langenbuch: "Fine-mesh GARNET run (refine 2-4,
# cluster) against the QUANDRY trace"). Stages the working tree and submits
# one GH200 job per case on gmerlin7, plus an afterany marker job. Run on a
# Merlin login node:
#
#   bash slurm/stage_and_submit_langenbuch_fine.sh
#
# Every case runs vv/verification/code-to-code/twigl-langenbuch/run_fine_mesh.py: the
# transient of that report's run_cases.py (TransientSolver, BDF2, corners as
# reflector, to 60 s) at refine R (20/R cm cells) and step DT on the GPU,
# writing P(t) at the QUANDRY times (0, 5, 10, 20, 30, 40, 50, 60 s), the
# full trace and provenance.
#
#   case       cells       partition  limit     measured on GH200 (2026-12-04)
#   r2-dt0.25    9,680     gh-hourly  00:59:00    67 s (240 steps, 174 k inners)
#   r2-dt0.1     9,680     gh-hourly  00:59:00   129 s (600 steps, 366 k inners)
#   r4-dt0.25   77,440     gh-hourly  00:59:00    96 s (240 steps, 361 k inners)
#   r4-dt0.1    77,440     gh-hourly  00:59:00   194 s (600 steps, 756 k inners)
#   r8-dt0.25  619,520     gh-hourly  00:59:00   175 s (240 steps, 775 k inners)
#   r8-dt0.1   619,520     gh-hourly  00:59:00   338 s (600 steps, 1.60 M inners)
#   r16-dt0.25 4,956,160   gh-daily   12:00:00  not submitted by default (not measured)
# The limits were inferred before the first run (refine-4 eigenproblem: 0.36 ms
# per inner iteration on the GH200); refine 8 is 1.2 M unknowns, a few hundred
# MB of GPU memory, refine 16 about 10 M.
#
# Layout:
#   stage  /data/scratch/shared/poncet_m/garnet-stage-langenbuch-fine/repo
#   out    results/langenbuch-fine/out/lmw-r<R>-dt<DT>.json, <case>.done, ALL.done
#   logs   results/langenbuch-fine/logs/<case>-<jobid>.log (20 P(t) lines per run)
# Overrides: GARNET_LMW_CASES (default: the six cases above, r16 excluded),
# SBATCH (e.g. "echo" for a dry run).

set -euo pipefail

project=/data/user/poncet_m/GARNET
# GARNET_LMW_TOP=fuel: top-reflector rod positions as fuel 1 rodded (Smith 1979
# Fig. A4-13) instead of the default reflector + rod; results in a separate folder.
top="${GARNET_LMW_TOP:-reflector}"
name=langenbuch-fine
if [[ "$top" != reflector ]]; then name="langenbuch-fine-$top"; fi
results="$project/results/$name"
python_bin=/data/scratch/shared/poncet_m/garnet-gh-py313-v1/bin/python
sbatch_cmd="${SBATCH:-sbatch}"
read -r -a cases <<<"${GARNET_LMW_CASES:-r8-dt0.1 r8-dt0.25 r4-dt0.1 r4-dt0.25 r2-dt0.1 r2-dt0.25}"

test -x "$python_bin"
mkdir -p "$results/out" "$results/logs"
rm -f "$results"/out/*.done
stage="$(bash "$project/slurm/stage_repo.sh" "$name")"
export GARNET_REPO="$stage" GARNET_PYTHON_BIN="$python_bin"

ids=()
for case_name in "${cases[@]}"; do
    case "$case_name" in
        r2-*|r4-*) partition=gh-hourly; limit=00:59:00 ;;
        r8-*)      partition=gh-hourly; limit=00:59:00 ;;   # 338 s measured at dt 0.1
        r16-*)     partition=gh-daily;  limit=12:00:00 ;;
        *) echo "error: unknown case $case_name" >&2; exit 2 ;;
    esac
    refine="${case_name%%-*}"; refine="${refine#r}"      # r8-dt0.1 -> 8
    dt="${case_name#*-dt}"                               # r8-dt0.1 -> 0.1
    id="$($sbatch_cmd --parsable --clusters=gmerlin7 --partition="$partition" \
        --gres=gpu:1 --nodes=1 --cpus-per-task=1 --hint=nomultithread --mem=46G \
        --time="$limit" --job-name="lmw-$case_name" --chdir="$results/logs" \
        --output="$results/logs/$case_name-%j.log" --export=ALL \
        "$stage/slurm/run_with_done.sh" "$results/out/$case_name.done" \
        "$python_bin" -u vv/verification/code-to-code/twigl-langenbuch/run_fine_mesh.py \
            --refine "$refine" --dt "$dt" --t-end 60 --device gpu --out "$results/out" \
            --top-reflector-rods "$top")"
    id="${id%%;*}"
    ids+=("$id")
    printf '%-11s job %s  (%s, %s)\n' "$case_name" "$id" "$partition" "$limit"
done

deps="$(IFS=:; printf '%s' "${ids[*]}")"
id="$($sbatch_cmd --parsable --clusters=gmerlin7 --partition=gh-hourly --gres=gpu:1 \
    --time=00:02:00 --job-name=lmw-done --dependency="afterany:$deps" \
    --output="$results/logs/done-%j.log" --wrap="date -Is > $results/out/ALL.done")"
printf '%-11s job %s  (afterany:%s)\n' ALL.done "${id%%;*}" "$deps"
