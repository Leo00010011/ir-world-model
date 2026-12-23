#!/usr/bin/env bash
# DSERT-RoLL test inference (user, 2026-12-14): run frozen DSERT heads on the dsert_v1 test split (official val,
# 58 sequences) and save their raw detections; the metrics are computed locally. ONE SLURM job per head
# (projects/detection/infer_dsert.py heads=[<head>]), so the heads run in parallel.
#
#   slurm/infer_dsert.sh <site> [--heads h1,h2] [--cross-modal] [--dry-run] [-- hydra overrides...]
#
#   --heads        comma list of frozen DSERT heads (dsert_dinopca[_aug|_aug2|_augpt2|_ft2|_ft2clean]_<rgb|ir>) or the
#                  aliases ft2, ft2clean, aug2, augpt2, aug, base (both cameras of that variant), <variant>_<rgb|ir>
#                  (e.g. ft2_ir; rgb / ir = baseline). Default: ft2.
#   --cross-modal  also run each head on the other camera (stages both cameras; cross_modal=true).
#   --dry-run      print the exact sbatch command of every job and submit nothing.
#   after --       extra Hydra overrides for every job (e.g. -- max_images=64 for a smoke run, overwrite=true).
#
#   bash slurm/infer_dsert.sh ctcomp3                     # dsert_dinopca_ft2_rgb on rgb, dsert_dinopca_ft2_ir on thermal
#   bash slurm/infer_dsert.sh ctcomp3 -- max_images=64    # smoke (writes *_test-first64.json.gz)
# After a training job (the head must be exported first):
#   SBATCH_EXTRA="--dependency=afterok:<job>" bash slurm/infer_dsert.sh ctcomp3 ...
#
# Each job stages only its camera (slurm/stage_data.sh, dsert-roll: split/, every label.pkl and
# rectified_crop_RGB_L ~15 GB or rectified_THERMAL_L ~4.4 GB). Output (write-once; overwrite=true to replace):
#   $IRWM_OUTPUT_ROOT/detection/detections/<encoder_tag>/<head>/<rgb|thermal>_test.json.gz
#     (COCO results in common-FOV 560x448 frame px, <= 300 per frame; per-image sequence / weather / light)
#   $IRWM_OUTPUT_ROOT/detection/<run dir>/infer_dsert.json (files, SHA-256, GPU, SLURM job, timing, git)
# Download (from the local machine):
#   rsync -avR <cluster>:<IRWM_OUTPUT_ROOT>/./detection/detections/ <local IRWM_OUTPUT_ROOT>/
#
# Resources: gpu:1 [GRES], 90 min [TIME], 8 CPUs / workers, 32 GB [MEM]. Estimate for the worst GPU a job can land
# on, an L4: ~8-9k test frames per camera, encoded once + 1 head pass at ~30 ms/frame = ~5 min (x2 with
# --cross-modal); RGB JPEG decode of 1920x1200 frames on 8 workers ~5-10 min; staging ~15-20 min for RGB.
# Any GPU at least as fast as an L4 works: never pin a type.
#
# Prints one "<head> <job id>" line per job at the end.
set -euo pipefail

usage() { sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

[[ $# -ge 1 && "$1" != -* ]] || usage
site="$1"; shift
dry=0; cross=0; cross_flag=0; heads_arg="ft2"; extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) dry=1 ;;
        --cross-modal) cross=1; cross_flag=1 ;;
        --heads) [[ $# -ge 2 ]] || usage; heads_arg="$2"; shift ;;
        --heads=*) heads_arg="${1#--heads=}" ;;
        --) shift; extra=("$@"); break ;;
        -h|--help) usage ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
    shift
done

cd "$(dirname "${BASH_SOURCE[0]}")/.."

ALL_HEADS=(dsert_dinopca_rgb dsert_dinopca_ir dsert_dinopca_aug_rgb dsert_dinopca_aug_ir
           dsert_dinopca_aug2_rgb dsert_dinopca_aug2_ir dsert_dinopca_augpt2_rgb dsert_dinopca_augpt2_ir
           dsert_dinopca_ft2_rgb dsert_dinopca_ft2_ir dsert_dinopca_ft2clean_rgb dsert_dinopca_ft2clean_ir)
heads=()
IFS=',' read -ra req <<< "${heads_arg}"
for h in "${req[@]}"; do
    case "${h}" in
        base) heads+=(dsert_dinopca_rgb dsert_dinopca_ir) ;;
        aug|aug2|augpt2|ft2|ft2clean) heads+=("dsert_dinopca_${h}_rgb" "dsert_dinopca_${h}_ir") ;;
        rgb|ir|aug_rgb|aug_ir|aug2_rgb|aug2_ir|augpt2_rgb|augpt2_ir|ft2_rgb|ft2_ir|ft2clean_rgb|ft2clean_ir) heads+=("dsert_dinopca_${h}") ;;
        *) heads+=("${h}") ;;
    esac
done
for h in "${heads[@]}"; do
    [[ " ${ALL_HEADS[*]} " == *" ${h} "* ]] || { echo "unknown head: ${h} (known: ${ALL_HEADS[*]})" >&2; exit 2; }
done
mapfile -t heads < <(printf '%s\n' "${heads[@]}" | awk '!seen[$0]++')

# Overrides that may change the cameras a job runs on also stage both cameras.
for o in ${extra[@]+"${extra[@]}"}; do
    [[ "${o}" == cross_modal=* || "${o}" == test_modalities=* ]] && cross=1
done

export IRWM_STAGE_DATA=1
export IRWM_STAGE_DATASETS="dsert-roll"
[[ "${dry}" == "1" ]] && export IRWM_SUBMIT_DRY_RUN=1
gres="${GRES:-gpu:1}"; mem="${MEM:-32}"; time_min="${TIME:-90}"

declare -a summary=()
for h in "${heads[@]}"; do
    if [[ "${cross}" == "1" ]]; then export IRWM_STAGE_DSERT_MODALITIES="rgb thermal"
    elif [[ "${h}" == *_rgb ]]; then export IRWM_STAGE_DSERT_MODALITIES=rgb
    else export IRWM_STAGE_DSERT_MODALITIES=thermal; fi
    overrides=("heads=[${h}]" "cluster.gres='${gres}'" "cluster.timeout_min=${time_min}"
               "cluster.cpus_per_task=8" "cluster.num_workers=8" "cluster.mem_gb=${mem}")
    [[ "${cross_flag}" == "1" ]] && overrides+=("cross_modal=true")
    overrides+=(${extra[@]+"${extra[@]}"})
    out="$(SBATCH_EXTRA="${SBATCH_EXTRA:-} --job-name=irwm-infer_dsert-${h}" \
        bash slurm/submit.sh "${site}" projects/detection/infer_dsert.py "${overrides[@]}" 2>&1)" || {
        echo "${out}" >&2; echo "[infer_dsert] submission of ${h} FAILED" >&2; exit 1; }
    if [[ "${dry}" == "1" ]]; then
        echo "${out}" | grep '^\[dry-run\]' | sed "s/^\[dry-run\]/[dry-run ${h} cameras=${IRWM_STAGE_DSERT_MODALITIES// /,}]/"
        summary+=("${h} (dry-run)")
    else
        job="$(echo "${out}" | sed -n 's/.*Submitted batch job \([0-9][0-9]*\).*/\1/p' | tail -1)"
        [[ -n "${job}" ]] || { echo "${out}" >&2; echo "[infer_dsert] no job id for ${h}" >&2; exit 1; }
        summary+=("${h} ${job}")
    fi
done

echo "[infer_dsert] $([[ "${dry}" == "1" ]] && echo "would submit" || echo "submitted") jobs:"
printf '  %s\n' "${summary[@]}"
