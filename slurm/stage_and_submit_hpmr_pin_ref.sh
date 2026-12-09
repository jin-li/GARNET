#!/usr/bin/env bash
#
# HP-MR pin-power S_N reference (V&V review queue, vv-hpmr: "No pin-resolved
# reference available locally"). Stages the working tree and submits two
# GH200 jobs on gmerlin7, one per absorption convention, plus an afterany
# marker job. Run on a Merlin login node:
#
#   bash slurm/stage_and_submit_hpmr_pin_ref.sh
#
# Each job runs tools/hpmr_pin_power_reference.py: the pin-resolved 2-D core
# (build_hpmr2d_pins, refine 16, all 12 drums at 0 and 180 deg), anisotropic
# S_N P2 with 4 polar x 16 azimuthal directions -- the run of
# `tools/hpmr_pin_reference.py 16 0,180 sn-p2:4:16 gpu` -- and writes per-pin
# and per-assembly powers:
#   net      Sigma_a = Sigma_t - sum Sigma_s0 (the default of build_hpmr2d_pins
#            and of the SPH-audit references); compared with the SPH-audit
#            cache /data/scratch/shared/poncet_m/garnet-sph-ref-net if it
#            still holds the same solve (expected k 1.015993 / 1.112618 at
#            0 / 180 deg, ~6 min for both, docs/qa/sph_audit_evidence/
#            hpmr_pin_references_net_same_mesh_r16.out)
#   library  the stored library absorption, i.e. the data convention of the
#            homogenized model in tests/verification/test_hpmr_assembly_pin_power.py
#            (hpmr_materials_builtin, no net_absorption); compared with the
#            pre-2026-11-16 cache /data/scratch/shared/poncet_m/garnet-sph-ref
#
# Layout (results/<name>/ convention of results/full-suite):
#   stage  /data/scratch/shared/poncet_m/garnet-stage-hpmr-pin-ref/repo
#   out    results/hpmr-pin-ref/out/sn-p2416_r16_a{0,180}_<absorption>.npz,
#          sn-p2416_r16_<absorption>.json, cache-<absorption>/ (raw flux),
#          <absorption>.done (exit status), ALL.done
#   logs   results/hpmr-pin-ref/logs/<absorption>-<jobid>.log
#
# Overrides: GARNET_PIN_REF_CASES (default "net library"),
# GARNET_PIN_REF_TIME (default 00:59:00), SBATCH (e.g. "echo" for a dry run).

set -euo pipefail

name=hpmr-pin-ref
project=/data/user/poncet_m/GARNET
results="$project/results/$name"
python_bin=/data/scratch/shared/poncet_m/garnet-gh-py313-v1/bin/python
sbatch_cmd="${SBATCH:-sbatch}"
read -r -a cases <<<"${GARNET_PIN_REF_CASES:-net library}"

test -x "$python_bin"
mkdir -p "$results/out" "$results/logs"
rm -f "$results"/out/*.done
stage="$(bash "$project/slurm/stage_repo.sh" "$name")"
export GARNET_REPO="$stage" GARNET_PYTHON_BIN="$python_bin"

ids=()
for absorption in "${cases[@]}"; do
    case "$absorption" in
        net)     compare=/data/scratch/shared/poncet_m/garnet-sph-ref-net ;;
        library) compare=/data/scratch/shared/poncet_m/garnet-sph-ref ;;
        *) echo "error: unknown absorption $absorption" >&2; exit 2 ;;
    esac
    id="$($sbatch_cmd --parsable --clusters=gmerlin7 --partition=gh-hourly \
        --gres=gpu:1 --nodes=1 --cpus-per-task=1 --hint=nomultithread --mem=46G \
        --time="${GARNET_PIN_REF_TIME:-00:59:00}" --job-name="pinref-$absorption" \
        --chdir="$results/logs" --output="$results/logs/$absorption-%j.log" \
        --export=ALL \
        "$stage/slurm/run_with_done.sh" "$results/out/$absorption.done" \
        "$python_bin" -u tools/hpmr_pin_power_reference.py \
            --out "$results/out" --refine 16 --angles 0,180 --method sn-p2:4:16 \
            --device gpu --absorption "$absorption" --compare-cache "$compare")"
    id="${id%%;*}"
    ids+=("$id")
    printf '%-8s job %s\n' "$absorption" "$id"
done

deps="$(IFS=:; printf '%s' "${ids[*]}")"
id="$($sbatch_cmd --parsable --clusters=gmerlin7 --partition=gh-hourly --gres=gpu:1 \
    --time=00:02:00 --job-name=pinref-done --dependency="afterany:$deps" \
    --output="$results/logs/done-%j.log" --wrap="date -Is > $results/out/ALL.done")"
printf '%-8s job %s (afterany:%s)\n' ALL.done "${id%%;*}" "$deps"
