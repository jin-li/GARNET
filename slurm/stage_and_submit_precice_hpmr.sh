#!/usr/bin/env bash
#
# HP-MR preCICE coupling-verification test on a merlin7 CPU node (V&V review queue,
# vv-precice-coupling: tests/benchmarks/test_coupled_precice.py has never
# been recorded passing; it skips without pyprecice). Stages the working tree
# and submits one job plus an afterany marker job. Run on a Merlin login node:
#
#   bash slurm/stage_and_submit_precice_hpmr.sh
#
# The job runs, in the staged copy, with the x86 conda-forge preCICE env of the
# project (envs/precice, not staged):
#   envs/precice/bin/python -m pytest tests/benchmarks/test_coupled_precice.py
#       -o addopts= -rs -v
# "-o addopts=" drops the default "-m 'not slow'", so the 3-D lockstep test
# (test_lockstep_on_the_extruded_core) runs too. The JUnit XML goes to out/,
# and pytest's basetemp is out/tmp, so the two participants' per-iteration
# traces (neutronics.csv, thermal.csv) and preCICE's own logs survive:
#   out/tmp/precice_const0/        constant relaxation (lockstep, mapping,
#                                  energy balance: four tests share it)
#   out/tmp/test_quasi_newton_*/   IQN-ILS
#   out/tmp/test_lockstep_on_the_*/ 3-D
#
# Expected run time (inferred): the in-process couplings take 2.5 s (2-D, 31
# iterations), 0.3 s (2-D Anderson) and 40 s (3-D refine 2, nz 10, 40
# iterations) on one local core; each test adds two participant processes
# (Python + GARNET import, preCICE setup). A few minutes in all; the
# participants time out at 900 s (2-D) and 1800 s (3-D). Limit 59 min on
# merlin7/hourly.
#
# Layout:
#   stage  /data/scratch/shared/poncet_m/garnet-stage-precice-hpmr/repo
#   out    results/precice-hpmr/out/{junit.xml, tmp/, pytest.done, ALL.done}
#   logs   results/precice-hpmr/logs/pytest-<jobid>.log
# Overrides: SBATCH (e.g. "echo" for a dry run), PRECICE_TARGET (cpu, the
# default, as above; gh200: one GH200 on gmerlin7/gh-hourly with
# envs/precice-aarch64 (preCICE 3.5.0 built from source, cupy 13.6); the HP-MR
# participants and the internal driver use device "auto", i.e. the GPU when
# CuPy finds one (GARNET_TEST_DEVICE is exported for the S_N preCICE tests of
# time-rollback-coupling; this test does not read it); results in
# results/precice-hpmr-gh200/ so the CPU record stays).

set -euo pipefail

project=/data/user/poncet_m/GARNET
sbatch_cmd="${SBATCH:-sbatch}"
target="${PRECICE_TARGET:-cpu}"
case "$target" in
    cpu)   name=precice-hpmr
           python_bin="$project/envs/precice/bin/python"
           where=(--clusters=merlin7 --partition=hourly --cpus-per-task=4 --mem=16G)
           device=cpu; done_where=(--clusters=merlin7 --partition=hourly) ;;
    gh200) name=precice-hpmr-gh200
           python_bin="$project/envs/precice-aarch64/bin/python"
           where=(--clusters=gmerlin7 --partition=gh-hourly --gres=gpu:1
                  --cpus-per-task=4 --mem=46G)
           device=gpu; done_where=(--clusters=gmerlin7 --partition=gh-hourly) ;;
    *)     echo "PRECICE_TARGET must be cpu or gh200, got $target" >&2; exit 2 ;;
esac
results="$project/results/$name"

# Nothing is executed on the login node beyond staging and sbatch: the import
# check of the preCICE env runs inside the job (slurm/run_precice_pytest.sh).
test -x "$python_bin"

mkdir -p "$results/out" "$results/logs"
rm -rf "$results/out/tmp" "$results/out/junit.xml" "$results"/out/*.done
stage="$(bash "$project/slurm/stage_repo.sh" "$name")"
export GARNET_REPO="$stage"

id="$($sbatch_cmd --parsable "${where[@]}" --nodes=1 \
    --ntasks=1 --hint=nomultithread --time=00:59:00 \
    --job-name="$name" --chdir="$results/logs" \
    --output="$results/logs/pytest-%j.log" --export=ALL,GARNET_TEST_DEVICE="$device" \
    "$stage/slurm/run_with_done.sh" "$results/out/pytest.done" \
    bash "$stage/slurm/run_precice_pytest.sh" "$python_bin" "$results")"
id="${id%%;*}"
printf 'pytest   job %s  (%s, GARNET_TEST_DEVICE=%s)\n' "$id" "$target" "$device"

id2="$($sbatch_cmd --parsable "${done_where[@]}" --ntasks=1 \
    --cpus-per-task=1 --mem=1G --time=00:02:00 --job-name="$name-done" \
    --dependency="afterany:$id" --output="$results/logs/done-%j.log" \
    --wrap="date -Is > $results/out/ALL.done")"
printf 'ALL.done job %s (afterany:%s)\n' "${id2%%;*}" "$id"
