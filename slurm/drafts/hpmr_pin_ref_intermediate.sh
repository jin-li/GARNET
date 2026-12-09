#!/usr/bin/env bash
#
# DRAFT for Monday 2026-12-07 -- not run, not reviewed on the cluster.
# Written 2026-12-04 by the HP-MR pin-power V&V agent. Review, then run on a
# Merlin login node (it stages the working tree like
# slurm/stage_and_submit_hpmr_pin_ref.sh and submits GH200 jobs):
#
#   bash hpmr_pin_ref_intermediate.sh            # or SBATCH=echo for a dry run
#
# What it produces, and which test/report waits for it:
#
#  A. pin-resolved S_N pin-power references (tools/hpmr_pin_power_reference.py,
#     refine 16, sn-p2:4:16, both absorptions) at
#       - the intermediate drum angles 22.5 and 45 deg (all 12 drums), for the
#         form-function/SPH interpolation checks between table angles;
#       - the asymmetric state asym1 = drum 1 in (0), drum 7 at 90, the other
#         ten out (180): no mirror or rotation symmetry left. Today
#         tests/verification/test_hpmr_assembly_pin_power.py checks the
#         reconstruction's orientation on this state against a pin-resolved
#         DIFFUSION reference only (vendored, CPU); the S_N one replaces it.
#     Needs the `--state LABEL=A1,...,A12` option added to
#     tools/hpmr_pin_power_reference.py on 2026-12-04 (uncommitted at the time
#     of writing: stage the working tree, or commit first). ~3 min per S_N
#     solve on a GH200 (jobs 535030/535031: 180-190 s per angle).
#     Output: results/hpmr-pin-ref/out/sn-p2416_r16_a{22.5,45,asym1}_{net,library}.npz
#
#  B. SPH-DF tables (the supported equivalence path, tools/assess_sph_df_tables.py
#     generate: sector zones, inner/outer split, sph_bcf_correct, per-group
#     form functions) at 0, 22.5, 45 and 180 deg on the NET reference, node
#     local:4:1:polar. They need the S_N partial currents of every exposed
#     node cell, which no local file has (results/hpmr-pin-ref/out/cache-net
#     holds the scalar flux only), so the 2026-12-04 test
#     (tests/verification/test_hpmr_assembly_pin_power.py, Kumar form-function
#     section) uses FIXED-K FUEL-ZONE SPH -- the path of
#     docs/qa/sph_audit_evidence/assess_sph_form_functions_g11_p2.out -- not
#     SPH-DF. With these tables the test can switch to SPH-DF, and the 22.5/45
#     references give an interpolation check that is not built from the
#     reference it is compared with.
#     Output: results/hpmr-pin-ref/sphdf/sphdf_<angle>.npz (+ currents in cache-net)
#
# Overrides: SBATCH (e.g. "echo"), GARNET_PIN_REF_TIME (default 00:59:00).

set -euo pipefail

name=hpmr-pin-ref
project=/data/user/poncet_m/GARNET
results="$project/results/$name"
python_bin=/data/scratch/shared/poncet_m/garnet-gh-py313-v1/bin/python
sbatch_cmd="${SBATCH:-sbatch}"
time_limit="${GARNET_PIN_REF_TIME:-00:59:00}"
asym1="asym1=0,180,180,180,180,180,90,180,180,180,180,180"

test -x "$python_bin"
mkdir -p "$results/out" "$results/logs" "$results/sphdf"
stage="$(bash "$project/slurm/stage_repo.sh" "$name-monday")"
export GARNET_REPO="$stage" GARNET_PYTHON_BIN="$python_bin"

last_id=""
submit() {   # submit JOBNAME DONEFILE COMMAND...  (env DEP: afterok job id)
    local job="$1" done_file="$2"; shift 2
    local id
    id="$($sbatch_cmd --parsable --clusters=gmerlin7 --partition=gh-hourly \
        ${DEP:+--dependency=afterok:$DEP} \
        --gres=gpu:1 --nodes=1 --cpus-per-task=1 --hint=nomultithread --mem=46G \
        --time="$time_limit" --job-name="$job" --chdir="$results/logs" \
        --output="$results/logs/$job-%j.log" --export=ALL \
        "$stage/slurm/run_with_done.sh" "$done_file" "$@")"
    last_id="${id%%;*}"
    printf '%-24s job %s%s\n' "$job" "$last_id" "${DEP:+  (after $DEP)}"
}

# A. pin-power references: intermediate angles and the asymmetric state,
# 3 S_N solves per job (~10 min). New file names; the 0/180 files are untouched.
for absorption in net library; do
    submit "pinref-mid-$absorption" "$results/out/mid-$absorption.done" \
        "$python_bin" -u tools/hpmr_pin_power_reference.py \
            --out "$results/out" --refine 16 --angles 22.5,45 --state "$asym1" \
            --method sn-p2:4:16 --device gpu --absorption "$absorption" \
            --cache "$results/out/cache-$absorption"
    if [[ "$absorption" == net ]]; then net_id="$last_id"; fi
done

# B. SPH-DF tables on the net reference (reuses cache-net for 0/180; solves
# 22.5/45 itself if job A has not written them yet -- submit B with
# --dependency=afterok on the net job of A to avoid the duplicate solve).
# Sector zoning of the control-drums skill, section 4.
# 0/180 are already cached and start at once; 22.5/45 wait for the net job of A.
for angle in 0 180 22.5 45; do
    dep=""
    case "$angle" in 22.5|45) dep="$net_id" ;; esac
    DEP="$dep" SPH_DRUM_SECTORS=8 SPH_OUTER_BE=1 SPH_SECTOR_ALIGN=1 \
    submit "sphdf-$angle" "$results/sphdf/sphdf-$angle.done" \
        "$python_bin" -u tools/assess_sph_df_tables.py generate "$angle" \
            local:4:1:polar gpu "$results/out/cache-net" "$results/sphdf"
done

# Afterwards, on the workstation (no cluster access needed):
#  - reduce A into garnet/benchmarks/data (as tools/reduce_hpmr_pin_power_reference.py
#    does for the net 0/180 file) and replace the pin-resolved diffusion
#    reference of the asym1 orientation check by S_N;
#  - re-measure the Kumar form-function test with SPH-DF tables from B and add
#    the 22.5/45 interpolation check (tables 0/45 -> 22.5; 0/180 -> 45).
