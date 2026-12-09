#!/usr/bin/env bash
#
# HP-MR SPH-DF drum-angle tables on merlin7 CPU (x86), one job per angle, plus a
# CPU pytest job of the modules changed on 2026-12-07. Run on a Merlin login node:
#
#   bash slurm/stage_and_submit_sphdf_cpu.sh            # SBATCH=echo for a dry run
#
# Why CPU: before the _SECTOR_TIE fix in garnet/equivalence.py (2026-12-07), 48
# drum-ring cells per angle sat exactly on an aligned sector boundary and were
# assigned by libm round-off, which differs between aarch64 and x86; the GH200
# tables (job 638297-638300) therefore miss their own reference on x86 by up to
# 14 pcm (39 pcm with the fixed zoning). These tables are generated with the
# fix, on the architecture the tests run on.
#
# Per angle (tools/assess_sph_df_tables.py generate, the settings of the GH200
# jobs): SPH_DRUM_SECTORS=8 SPH_OUTER_BE=1 SPH_SECTOR_ALIGN=1, node
# local:4:1:polar, the net refine-16 S_N reference of results/hpmr-pin-ref/out/
# cache-net (scalar flux and boundary currents for all four angles exist, so
# no S_N solve runs). ~9 min per angle on 3 local threads; one thread here
# (run_with_done.sh), so ~15-20 min expected; limit 59 min, hourly.
# Output: results/hpmr-pin-ref/sphdf-cpu/sphdf_<angle>.npz, sphdf-<angle>.done.
# Then, on the workstation:
#   python tools/vendor_hpmr_pin_power_references.py sphdf results/hpmr-pin-ref/sphdf-cpu
#
# The pytest job runs the non-slow tests of the changed modules with the x86
# preCICE env (it has pytest; no SymPy, so test_sdpn_derivation skips):
# results/followups-20261207-tests/out/{junit.xml, pytest.done}.
#
# Overrides: SBATCH (e.g. "echo"), SPHDF_ANGLES (default "0 22.5 45 180").

set -euo pipefail

project=/data/user/poncet_m/GARNET
python_bin="$project/envs/precice/bin/python"
sbatch_cmd="${SBATCH:-sbatch}"
angles="${SPHDF_ANGLES:-0 22.5 45 180}"
out="$project/results/hpmr-pin-ref/sphdf-cpu"
cache="$project/results/hpmr-pin-ref/out/cache-net"
tests="$project/results/followups-20261207-tests"

test -x "$python_bin"
test -d "$cache"
mkdir -p "$out/logs" "$tests/out" "$tests/logs"
rm -f "$out"/*.done "$tests"/out/*.done
stage="$(bash "$project/slurm/stage_repo.sh" sphdf-cpu)"
export GARNET_REPO="$stage"

for angle in $angles; do
    id="$(SPH_DRUM_SECTORS=8 SPH_OUTER_BE=1 SPH_SECTOR_ALIGN=1 \
        $sbatch_cmd --parsable --clusters=merlin7 --partition=hourly --nodes=1 \
        --ntasks=1 --cpus-per-task=1 --hint=nomultithread --mem=8G --time=00:59:00 \
        --job-name="sphdf-cpu-$angle" --chdir="$out/logs" \
        --output="$out/logs/sphdf-$angle-%j.log" --export=ALL \
        "$stage/slurm/run_with_done.sh" "$out/sphdf-$angle.done" \
        "$python_bin" -u tools/assess_sph_df_tables.py generate "$angle" \
            local:4:1:polar cpu "$cache" "$out")"
    printf 'sphdf %-5s job %s\n' "$angle" "${id%%;*}"
done

id="$($sbatch_cmd --parsable --clusters=merlin7 --partition=hourly --nodes=1 \
    --ntasks=1 --cpus-per-task=4 --hint=nomultithread --mem=16G --time=00:59:00 \
    --job-name=followup-tests --chdir="$tests/logs" \
    --output="$tests/logs/pytest-%j.log" --export=ALL \
    "$stage/slurm/run_with_done.sh" "$tests/out/pytest.done" \
    "$python_bin" -m pytest \
        tests/verification/test_hpmr_assembly_pin_power.py \
        tests/verification/test_sph_df.py tests/verification/test_equivalence.py \
        tests/verification/test_sphdf_table.py tests/verification/test_preconditioner.py \
        tests/verification/test_sdpn_derivation.py tests/benchmarks/test_noise_femffusion.py \
        -rs -v -p no:cacheprovider --durations=15 --junitxml="$tests/out/junit.xml")"
printf 'pytest      job %s\n' "${id%%;*}"
