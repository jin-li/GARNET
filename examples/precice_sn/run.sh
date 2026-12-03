#!/usr/bin/env bash
# Run both participants of one coupling configuration and wait for them.
#
#   bash examples/precice_sn/run.sh CONFIG.xml OUTDIR
#
# Writes OUTDIR/neutronics.npz, OUTDIR/thermal.npz and the two logs. Needs a
# Python with pyprecice (conda-forge: pyprecice numpy scipy); garnet is taken
# from this checkout.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
config="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
out="$2"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
cd "$out"
rm -rf precice-run precice-profiling
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
# one thread each: the problem is small and the two participants share the node
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$here/participant.py" neutronics "$config" "$out/neutronics.npz" > neutronics.log 2>&1 &
n=$!
python "$here/participant.py" thermal "$config" "$out/thermal.npz" > thermal.log 2>&1 &
t=$!
status=0
wait $n || status=$?
wait $t || status=$?
tail -n 1 neutronics.log thermal.log
exit $status
