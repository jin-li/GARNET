#!/usr/bin/env bash
#
# Run one command as a Slurm batch job inside a staged GARNET copy and write
# its exit status to a .done file, whatever the cause of the exit (including a
# failed setup or the time limit: Slurm's SIGTERM is recorded as 143), so
# completion can be seen without polling Slurm. Submitted by the
# slurm/stage_and_submit_* scripts:
#
#   sbatch [--clusters ... --partition ... --time ... --output ...] \
#       slurm/run_with_done.sh DONE_FILE COMMAND [ARG ...]
#
# Environment: GARNET_REPO (the staged copy; the command runs there with
# PYTHONPATH=GARNET_REPO and one BLAS/OpenMP thread). On a GH200 (aarch64)
# node the CUDA runtime libraries of the GH200 venv (GARNET_PYTHON_BIN,
# default /data/scratch/shared/poncet_m/garnet-gh-py313-v1/bin/python) are put
# on LD_LIBRARY_PATH, as in slurm/run_garnet_gh.sh, and nvidia-smi is logged.

set -euo pipefail

done_file="${1:?usage: run_with_done.sh DONE_FILE COMMAND [ARG ...]}"
shift
mkdir -p "$(dirname "$done_file")"
rm -f "$done_file"
# Written last: its presence means the job has ended, its content is the status.
on_exit() { local status=$?; printf '%s\n' "$status" >"$done_file"; }
trap on_exit EXIT
trap 'exit 143' TERM

repo="${GARNET_REPO:?set GARNET_REPO to the staged repository}"
cd "$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

if [[ "$(uname -m)" == "aarch64" ]]; then
    gh_python="${GARNET_PYTHON_BIN:-/data/scratch/shared/poncet_m/garnet-gh-py313-v1/bin/python}"
    # The CUDA 12.6 runtime libraries come from the venv's nvidia-* wheels.
    for lib in "$(dirname "$(dirname "$gh_python")")"/lib/python3.13/site-packages/nvidia/*/lib; do
        LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    done
    export LD_LIBRARY_PATH
fi

printf '=== started %s on %s, job %s (%s/%s) ===\n' "$(date -Is)" "$(hostname)" \
    "${SLURM_JOB_ID:-manual}" "${SLURM_CLUSTER_NAME:-?}" "${SLURM_JOB_PARTITION:-?}"
printf 'repo: %s\ndone: %s\ncommand:' "$repo" "$done_file"
printf ' %q' "$@"
printf '\n'
head -3 "$repo/PROVENANCE.txt" 2>/dev/null || true
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true

status=0
# The command runs in the background and the script waits for it: bash runs a
# trap only between commands, so with a foreground command Slurm's TERM at the
# time limit was held until the command ended, Slurm's KILL came first, and no
# .done file was written (job 749151, 2026-12-10). `wait` returns on the
# signal; the trap passes TERM on to the command, waits for it to stop -- it
# may be flushing results -- and exits 143 (recorded by on_exit). The wait is
# bounded by GARNET_TERM_GRACE seconds (default 20), below Slurm's KillWait
# (30 s by default): past it Slurm would KILL this script too and no .done
# file would be written at all. Until 2026-12-14 the trap exited at once, so
# .done appeared while the command was still flushing (issue #7).
term_grace="${GARNET_TERM_GRACE:-20}"
on_term() {
    kill -TERM "$child" 2>/dev/null || true
    local ticks=0
    while kill -0 "$child" 2>/dev/null && (( ticks < term_grace * 10 )); do
        sleep 0.1
        ticks=$((ticks + 1))
    done
    if kill -0 "$child" 2>/dev/null; then
        printf '=== TERM: the command was still running after %s s ===\n' "$term_grace"
    fi
    exit 143
}
"$@" &
child=$!
trap on_term TERM
wait "$child" || status=$?
printf '=== finished %s with status %d ===\n' "$(date -Is)" "$status"
exit "$status"
