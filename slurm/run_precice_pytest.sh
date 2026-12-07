#!/usr/bin/env bash
#
# Compute-node body of the HP-MR preCICE coupling-verification job (submitted by
# slurm/stage_and_submit_precice_hpmr.sh; never run this on a login node).
# Checks that the preCICE env imports, so a broken env fails the job instead of
# pytest silently skipping the module, then runs the tests.
#
#   run_precice_pytest.sh PYTHON RESULTS_DIR
set -euo pipefail
python_bin="$1"
results="$2"
"$python_bin" -c "import precice, pytest, numpy; print('preCICE', precice.get_version_information().split(b';')[0].decode(), 'pytest', pytest.__version__, 'numpy', numpy.__version__)"
exec "$python_bin" -m pytest tests/benchmarks/test_coupled_precice.py \
    -o addopts= -rs -v -p no:cacheprovider --durations=0 \
    --junitxml="$results/out/junit.xml" --basetemp="$results/out/tmp"
