#!/usr/bin/env bash
# DINO-Foresight roll-outs on DSERT-RoLL test clips (user, 2026-12-14): horizons 1, 2, 3 to the same labelled
# target, L1 maps (raw and z-scored per channel) + detections of the frozen dsert_dinopca_ft2clean_{rgb,ir} heads
# on real / predicted / copy-last features. ONE SLURM job per camera (wm_dsert_rollout.py cameras=<camera>).
#
#   slurm/wm_dsert_rollout.sh <site> [--cameras rgb,thermal] [--dry-run] [-- hydra overrides...]
#   bash slurm/wm_dsert_rollout.sh ctcomp3
#   bash slurm/wm_dsert_rollout.sh ctcomp3 --cameras thermal -- max_clips=16   # smoke (under <clip_set>-first16/)
#   --dry-run prints the exact sbatch command of every camera and submits nothing.
#
# Each job stages only its own camera of dsert-roll to node-local scratch (slurm/stage_data.sh: split/, every
# label.pkl and rectified_crop_RGB_L ≈ 15 GB or rectified_THERMAL_L ≈ 4.4 GB); the clip set is committed
# (lib/irwm/data/clip_sets/dsert_test_s2_c4h3.json), so no frame list is needed.
# Output (write-once; overwrite=true to replace), per camera, never shared between the two jobs:
#   $IRWM_OUTPUT_ROOT/worldmodel/dsert/<clip_set>/<wm_tag>/<encoder_tag>/<tag>/   (tag: ft2clean since 2026-12-16)
#       feature_stats_<camera>.npz (per-channel mean / std of the real test features, for the z-scored L1),
#       h{1,2,3}/<camera>_l1maps.npz, h{1,2,3}/detections/<head>/<camera>_{real,pred,copy_last}.json.gz,
#       wm_dsert_rollout_<camera>.json
# Download (from the local machine):
#   rsync -avR <cluster>:<IRWM_OUTPUT_ROOT>/./worldmodel/dsert/ <local IRWM_OUTPUT_ROOT>/
#
# Resources per job: gpu:1 [GRES], 150 min [TIME], 8 CPUs / workers, 48 GB [MEM]. Estimate, sized for the WORST GPU
# a job can land on (an L4; not measured): KAIST did 5 one-step forecasts per clip in ~15 min per camera for 1.4k clips
# on a V100S (wm_kaist job 5541135: 173 s per 1.4k one-step forecasts). Here 936 clips x 6 forecasts (1 + 2 + 3)
# = 5.6k forecasts ~ 12 min on a V100S, ~25 min on an L4; 7 frames encoded and 9 head passes per clip ~ 5-10 min;
# decoding 6.5k 1920x1200 RGB JPEGs with 8 workers ~ 3 min; staging (15 GB RGB) + checkpoint load ~ 15 min.
# 2026-12-16: + a stats pass over all ~5.6k test frames of the camera (decode + encode, ~5-10 min on an L4).
# ~65 min worst case, x2 margin -> 150 min. Any GPU at least as fast as an L4 is fine: never pin a type.
#
# Prints one "<camera> <job id>" line per job at the end.
set -euo pipefail

usage() { sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

[[ $# -ge 1 && "$1" != -* ]] || usage
site="$1"; shift
dry=0; cams_arg="rgb,thermal"; extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) dry=1 ;;
        --cameras) [[ $# -ge 2 ]] || usage; cams_arg="$2"; shift ;;
        --cameras=*) cams_arg="${1#--cameras=}" ;;
        --) shift; extra=("$@"); break ;;
        -h|--help) usage ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
    shift
done
for arg in ${extra[@]+"${extra[@]}"}; do
    [[ "${arg}" == cameras=* ]] && { echo "pass cameras with --cameras, not as a Hydra override" >&2; exit 2; }
done

cd "$(dirname "${BASH_SOURCE[0]}")/.."

cams=()
IFS=',' read -ra req <<< "${cams_arg}"
for c in "${req[@]}"; do
    case "${c}" in
        rgb|thermal) [[ " ${cams[*]-} " == *" ${c} "* ]] || cams+=("${c}") ;;
        ir) [[ " ${cams[*]-} " == *" thermal "* ]] || cams+=(thermal) ;;
        *) echo "unknown camera: ${c} (rgb | thermal)" >&2; exit 2 ;;
    esac
done
[[ ${#cams[@]} -ge 1 ]] || usage

export IRWM_STAGE_DATA=1
export IRWM_STAGE_DATASETS="dsert-roll"
[[ "${dry}" == "1" ]] && export IRWM_SUBMIT_DRY_RUN=1

gres="${GRES:-gpu:1}"; mem="${MEM:-48}"; time_min="${TIME:-150}"

declare -a summary=()
for cam in "${cams[@]}"; do
    export IRWM_STAGE_DSERT_MODALITIES="${cam}"
    overrides=("cameras=${cam}" "cluster.gres='${gres}'" "cluster.timeout_min=${time_min}"
               "cluster.cpus_per_task=8" "cluster.num_workers=8" "cluster.mem_gb=${mem}")
    overrides+=(${extra[@]+"${extra[@]}"})
    out="$(SBATCH_EXTRA="${SBATCH_EXTRA:-} --job-name=irwm-wm_dsert_rollout-${cam}" \
        bash slurm/submit.sh "${site}" projects/detection/wm_dsert_rollout.py "${overrides[@]}" 2>&1)" || {
        echo "${out}" >&2; echo "[wm_dsert_rollout] submission of ${cam} FAILED" >&2; exit 1; }
    if [[ "${dry}" == "1" ]]; then
        echo "${out}" | grep '^\[dry-run\]' | sed "s/^\[dry-run\]/[dry-run ${cam}]/"
        summary+=("${cam} (dry-run)")
    else
        job="$(echo "${out}" | sed -n 's/.*Submitted batch job \([0-9][0-9]*\).*/\1/p' | tail -1)"
        [[ -n "${job}" ]] || { echo "${out}" >&2; echo "[wm_dsert_rollout] no job id for ${cam}" >&2; exit 1; }
        summary+=("${cam} ${job}")
    fi
done

echo "[wm_dsert_rollout] $([[ "${dry}" == "1" ]] && echo "would submit" || echo "submitted") jobs:"
printf '%s\n' "${summary[@]}"
