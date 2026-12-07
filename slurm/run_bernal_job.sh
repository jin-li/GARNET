#!/usr/bin/env bash
#
# Compute-node body of the Bernal jobs (submitted by
# slurm/stage_and_submit_bernal_ladder.sh through run_with_done.sh, which cds
# into the staged copy GARNET_REPO). Runs one step of the vv-adf-equivalence
# Bernal records in the staged copy, then copies its JSON into the project:
#
#   run_bernal_job.sh cases          run_cases.py bernal  -> data/bernal.json
#   run_bernal_job.sh ladder R       run_bernal_ladder.py R -> data/bernal_ladder/rR.json
#   run_bernal_job.sh ladder R tight run_bernal_ladder.py R tight -> rR_tight.json
#
# Environment: GARNET_REPO (staged copy), BERNAL_PYTHON (x86 python with
# numpy/scipy), BERNAL_DEST (the project's vv-adf-equivalence/data directory).
# vvtools needs matplotlib: PYTHONPATH must carry a site directory with it.
set -euo pipefail

what="${1:?usage: run_bernal_job.sh cases | ladder R [tight]}"
here="$GARNET_REPO/vv/verification/code-to-code/adf-equivalence"
dest="${BERNAL_DEST:?set BERNAL_DEST}"
cd "$here"
"$BERNAL_PYTHON" -c "import numpy, scipy, matplotlib; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'matplotlib', matplotlib.__version__)"

case "$what" in
    cases)
        "$BERNAL_PYTHON" -u run_cases.py bernal
        cp data/bernal.json "$dest/bernal.json" ;;
    ladder)
        r="${2:?ladder needs R}"
        tag="${3:-}"
        "$BERNAL_PYTHON" -u run_bernal_ladder.py "$r" $tag
        name="r${r}${tag:+_tight}.json"
        mkdir -p "$dest/bernal_ladder"
        cp "data/bernal_ladder/$name" "$dest/bernal_ladder/$name" ;;
    *)
        echo "unknown step $what" >&2; exit 2 ;;
esac
