#!/usr/bin/env bash
#
# Stage a GARNET snapshot for the HP-MR IQS guard check (audit O3/O12, V&V
# item 6) and submit its cases to GH200 on gmerlin7. Run on a Merlin login node:
#
#   bash slurm/stage_and_submit_hpmr_iqs_gh.sh
#
# Layout (the results/<name>/ convention of results/full-suite):
#   stage   /data/scratch/shared/poncet_m/garnet-stage-hpmr-iqs/repo  frozen code
#           (+ PROVENANCE.txt: commit, git status, diff stat, since .git is not staged)
#   out     $GARNET_SRC_ROOT/results/hpmr-iqs-rerun/out/<job>-<case>/record.json
#           (+ progress.txt for full-diffusion cases), <case>.done (exit status),
#           ALL.done (written when every case has ended, whatever its status)
#   logs    $GARNET_SRC_ROOT/results/hpmr-iqs-rerun/logs/garnet-hpmr-iqs-<job>.log
#
# Default cases and limits (all gh-daily, whose limit is 24 h; gh-hourly is
# 59 min). Run-time expectations, from the 2026-10-29 GH200 records:
#   reference          23:59  old reference 45,638 s (12.7 h) for 4,000 steps;
#                             the O12-fixed step at tol_step 1e-8 is expected
#                             to be cheaper, but it is unmeasured in 3-D
#   reference-dt0.025  16:00  2,400 steps (60 s), at most ~7.6 h at the old rate
#   guarded-0.02       03:00  old 3,602 s transient + 130 s build (~1.0 h)
#   fixed              02:00  old 1,822 s transient + 132 s build (~0.55 h)
# There is no checkpoint/restart in coupled_transient, so the reference is one
# job; a time-limit cut keeps its per-step history in progress.txt.
#
# Overrides:
#   GARNET_IQS_CASES       subset/order of cases (default:
#                          reference guarded-0.02 fixed reference-dt0.025;
#                          guarded-0.005 and guarded-0.01 are also defined)
#   GARNET_IQS_PARTITION_<CASE>, GARNET_IQS_TIME_<CASE>
#                          partition/time per case, with '-' and '.' in the case
#                          name written as '_', e.g. GARNET_IQS_TIME_GUARDED_0_02=04:00:00
#   GARNET_IQS_REF_TOL_STEP  tol_step of the full-diffusion cases (default 1e-8)
#   GARNET_SLURM_DEPENDENCY  dependency applied to every case
#   SBATCH                 command used to submit (e.g. "echo" for a dry run)
#   GARNET_SRC_ROOT, GARNET_IQS_STAGE_ROOT, GARNET_IQS_OUT_ROOT

set -euo pipefail

src_root="${GARNET_SRC_ROOT:-/data/user/poncet_m/GARNET}"
stage_root="${GARNET_IQS_STAGE_ROOT:-/data/scratch/shared/poncet_m/garnet-stage-hpmr-iqs}"
out_root="${GARNET_IQS_OUT_ROOT:-$src_root/results/hpmr-iqs-rerun}"
read -r -a cases <<<"${GARNET_IQS_CASES:-reference guarded-0.02 fixed reference-dt0.025}"
sbatch_cmd="${SBATCH:-sbatch}"

mkdir -p "$stage_root" "$out_root/out" "$out_root/logs"
rm -f "$out_root/out/ALL.done"
rsync -a --delete \
    --exclude .git --exclude .claude --exclude .claude-remote --exclude .agents \
    --exclude .codex --exclude claude-memory --exclude literature --exclude dist \
    --exclude envs --exclude results --exclude __pycache__ --exclude .pytest_cache \
    "$src_root/" "$stage_root/repo/"

# .git is not staged, so record exactly which source state the jobs ran. The
# driver copies this file into every record.json ("provenance").
{
    printf 'staged: %s by %s on %s\n' "$(date -Is)" "$(id -un)" "$(hostname)"
    printf 'source: %s\n' "$src_root"
    git -C "$src_root" log -1 --format='commit: %H %ad %s' --date=iso
    printf '\n# git status --short\n'
    git -C "$src_root" status --short
    printf '\n# git diff --stat HEAD\n'
    git -C "$src_root" diff --stat HEAD
} >"$stage_root/repo/PROVENANCE.txt" 2>&1 || true
cp "$stage_root/repo/PROVENANCE.txt" "$out_root/PROVENANCE.txt"

export GARNET_REPO="$stage_root/repo"
export GARNET_PYTHON_BIN="${GARNET_PYTHON_BIN:-/data/scratch/shared/poncet_m/garnet-gh-py313-v1/bin/python}"
export GARNET_IQS_RESULTS="$out_root/out"
export GARNET_IQS_DONE_DIR="$out_root/out"
export GARNET_IQS_REF_TOL_STEP="${GARNET_IQS_REF_TOL_STEP:-1e-8}"

ids=()
for case_name in "${cases[@]}"; do
    key="${case_name^^}"; key="${key//[-.]/_}"
    partition_var="GARNET_IQS_PARTITION_$key"; time_var="GARNET_IQS_TIME_$key"
    case "$case_name" in
        reference)         default_time=23:59:00 ;;
        reference-dt0.025) default_time=16:00:00 ;;
        guarded-*)         default_time=03:00:00 ;;
        fixed)             default_time=02:00:00 ;;
        *) echo "error: unknown case $case_name" >&2; exit 2 ;;
    esac
    partition="${!partition_var:-gh-daily}"; limit="${!time_var:-$default_time}"
    rm -f "$out_root/out/$case_name.done"
    args=(--parsable --clusters=gmerlin7 --partition="$partition" --time="$limit"
          --job-name="garnet-iqs-$case_name"
          --chdir="$out_root/logs"
          --output="$out_root/logs/garnet-hpmr-iqs-%j.log"
          --error="$out_root/logs/garnet-hpmr-iqs-%j.log"
          --export="ALL,GARNET_IQS_CASE=$case_name")
    if [[ -n "${GARNET_SLURM_DEPENDENCY:-}" ]]; then
        args+=(--dependency="$GARNET_SLURM_DEPENDENCY")
    fi
    id="$($sbatch_cmd "${args[@]}" "$GARNET_REPO/slurm/run_garnet_hpmr_iqs_gh.sh")"
    id="${id%%;*}"
    ids+=("$id")
    printf '%-18s job %s  (%s, %s)\n' "$case_name" "$id" "$partition" "$limit"
done

# One marker for the whole set: runs after every case has ended (afterany).
deps="$(IFS=:; printf '%s' "${ids[*]}")"
id="$($sbatch_cmd --parsable --clusters=gmerlin7 --partition=gh-hourly --gres=gpu:1 \
    --time=00:02:00 --job-name=garnet-iqs-done --dependency="afterany:$deps" \
    --output="$out_root/logs/done-%j.log" --error="$out_root/logs/done-%j.log" \
    --wrap="date -Is > $out_root/out/ALL.done")"
printf '%-18s job %s  (afterany:%s)\n' "ALL.done" "${id%%;*}" "$deps"
printf 'logs:    %s/logs/garnet-hpmr-iqs-<job>.log\nresults: %s/out/<job>-<case>/, <case>.done, ALL.done\n' \
    "$out_root" "$out_root"
