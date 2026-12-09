#!/usr/bin/env bash
#
# FEMFFUSION reference ladders for the V&V review queue (CPU, merlin7):
#   (a) VVER-440 2-D: pin the converged k behind
#       garnet.benchmarks.vver440.K_REFERENCE = 1.00349 (inferred origin
#       examples/2D_VVER440/2D_VVER440_FE3.prm, FE3, 0 refinements, EPS 5e-4)
#   (b) the 1-D noise case of tests/benchmarks/test_noise_femffusion.py
#       (test/1D_noise_SPN/1D_noise_{diffusion,sp3}.prm) at 60/120/240/480 elements
# Stages the working tree and submits three single-core jobs, plus an
# afterany marker job. Run on a Merlin login node:
#
#   bash slurm/stage_and_submit_femffusion_refs.sh
#
# Jobs (tools/femffusion_reference_ladders.py, run with the login Python
# ra-standard_py312; the driver needs only the standard library):
#   explore  hourly 00:10:00  read only: FEMFFUSION commit, binary, build
#                             info, both input directories, their .prm files,
#                             stored .out heads, src/test.cc lines -> explore.txt
#   vver440  daily  06:00:00  as-shipped run, then FE degree:refinements
#                             3:0 3:1 3:2 3:3 4:0 4:1 4:2 5:0 5:1 at EPS 1e-8
#                             (2-D; expected minutes each, the finest tens of
#                             minutes at most -- inferred, not measured)
#   noise    hourly 00:59:00  N_Refinements 0-3, prm as shipped and with
#                             Transport_Appr = Diffusion (1-D; seconds each)
# FEMFFUSION is built with -march=znver2 (slurm/build_femffusion.sh), so the
# jobs ask for the AMD EPYC 7742 nodes. They share nodes (accuracy runs, no
# timing).
#
# Layout:
#   stage  /data/scratch/shared/poncet_m/garnet-stage-femffusion-refs/repo
#   work   /data/scratch/shared/poncet_m/garnet-femffusion-refs/<job>/<tag>/
#          (copies of the input directories and all FEMFFUSION output)
#   out    results/femffusion-refs/out/<job>/{<tag>.json,.log,.out, progress.log}
#          (explore/explore.txt, noise/noise-stored/), <job>.done, ALL.done
#   logs   results/femffusion-refs/logs/<job>-<jobid>.log
# Overrides: FEMFFUSION_DIR (default /data/user/poncet_m/FEMFFUSION, then
# ~/FEMFFUSION), SBATCH (e.g. "echo" for a dry run), FF_NOISE_VARIANTS (noise
# variants, default diffusion,sp3; e.g. fsp3 for the Full_SPN ladder alone).

set -euo pipefail

name=femffusion-refs
project=/data/user/poncet_m/GARNET
results="$project/results/$name"
work=/data/scratch/shared/poncet_m/garnet-femffusion-refs
python_bin=/opt/psi/conda-envs/x86_64/ra-standard_py312/bin/python
sbatch_cmd="${SBATCH:-sbatch}"

ff="${FEMFFUSION_DIR:-/data/user/poncet_m/FEMFFUSION}"
if [[ ! -d "$ff" ]]; then ff="$HOME/FEMFFUSION"; fi
test -x "$ff/build-release/femffusion.exe"
test -f "$ff/examples/2D_VVER440/2D_VVER440_FE3.prm"
test -x "$python_bin"
echo "FEMFFUSION checkout: $ff"

mkdir -p "$results/out" "$results/logs" "$work"
# FF_JOBS: a subset of "explore vver440 noise" (default all); only their markers are reset.
jobs="${FF_JOBS:-explore vver440 noise}"
for job in $jobs; do rm -f "$results/out/$job.done"; done
rm -f "$results/out/ALL.done"
stage="$(bash "$project/slurm/stage_repo.sh" "$name")"
export GARNET_REPO="$stage"

ids=()
for job in $jobs; do
    extra=()
    case "$job" in
        explore) partition=hourly; limit=00:10:00; mem=2G ;;
        vver440) partition=daily;  limit=06:00:00; mem=32G ;;
        noise)   partition=hourly; limit=00:59:00; mem=4G
                 extra=(--variants "${FF_NOISE_VARIANTS:-diffusion,sp3}") ;;
    esac
    id="$($sbatch_cmd --parsable --clusters=merlin7 --partition="$partition" \
        --constraint=AMD_EPYC_7742 --nodes=1 --ntasks=1 --cpus-per-task=1 \
        --hint=nomultithread --mem="$mem" --time="$limit" --job-name="ffref-$job" \
        --chdir="$results/logs" --output="$results/logs/$job-%j.log" --export=ALL \
        "$stage/slurm/run_with_done.sh" "$results/out/$job.done" \
        "$python_bin" -u tools/femffusion_reference_ladders.py "$job" \
            --femffusion "$ff" --out "$results/out/$job" --work "$work/$job" \
            "${extra[@]}")"
    id="${id%%;*}"
    ids+=("$id")
    printf '%-8s job %s  (%s, %s)\n' "$job" "$id" "$partition" "$limit"
done

deps="$(IFS=:; printf '%s' "${ids[*]}")"
id="$($sbatch_cmd --parsable --clusters=merlin7 --partition=hourly --ntasks=1 \
    --cpus-per-task=1 --mem=1G --time=00:02:00 --job-name=ffref-done \
    --dependency="afterany:$deps" --output="$results/logs/done-%j.log" \
    --wrap="date -Is > $results/out/ALL.done")"
printf '%-8s job %s  (afterany:%s)\n' ALL.done "${id%%;*}" "$deps"
