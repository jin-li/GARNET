#!/usr/bin/env bash
# Worker loop for garnet.th.runner.SpoolRunner.
#
# Runs where an external solver is installed (for example inside its
# container) and executes the job files an adapter drops into a spool folder.
#
#   th_spool_worker.sh <spool-folder> [<file to source first>]
#
# A job is <id>.job, a shell script. The worker takes the oldest job first
# (by modification time), renames it to <id>.run, runs it with bash, writes
# its exit code to <id>.rc and removes <id>.run. A background loop touches
# worker.alive every 2 s for as long as the worker lives, also while a job
# runs. The worker stops when a file named "stop" appears in the spool folder
# (after the running job); on exit it removes "stop" and worker.alive.
set -u
spool=${1:?usage: th_spool_worker.sh <spool-folder> [<environment file>]}
if [ "${2:-}" != "" ]; then
    set +u
    # shellcheck disable=SC1090
    source "$2"
    set -u
fi
mkdir -p "$spool"
hb=
cleanup() {
    [ -n "$hb" ] && kill "$hb" 2>/dev/null
    rm -f "$spool/stop" "$spool/worker.alive"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP
touch "$spool/worker.alive"
( while :; do sleep 2; touch "$spool/worker.alive"; done ) &
hb=$!
while [ ! -e "$spool/stop" ]; do
    have=0
    for job in "$spool"/*.job; do
        [ -e "$job" ] && have=1
        break
    done
    if [ "$have" = 0 ]; then
        sleep 0.01
        continue
    fi
    job=$(ls -tr "$spool"/*.job 2>/dev/null | head -n 1)
    [ -n "$job" ] || continue
    id=${job%.job}
    mv "$job" "$id.run" 2>/dev/null || continue
    bash "$id.run"
    echo $? > "$id.rc.tmp"
    mv "$id.rc.tmp" "$id.rc"
    rm -f "$id.run"
done
