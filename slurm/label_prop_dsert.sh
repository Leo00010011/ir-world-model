#!/usr/bin/env bash
# Box label propagation on DSERT-RoLL world-model clips (2026-12-30; projects/detection/label_prop_dsert.py).
# ONE SLURM job per camera; each stages only its camera of dsert-roll.
#
#   slurm/label_prop_dsert.sh <site> [--cameras rgb,thermal] [--dry-run] [-- hydra overrides...]
#   bash slurm/label_prop_dsert.sh ctcomp3
#   bash slurm/label_prop_dsert.sh ctcomp3 --cameras thermal -- max_clips=16     # smoke (under <clip_set>-first16/)
#
# Needs, on the cluster: the detections of the ft2 roll-out (jobs 5550847 / 5550848) under $IRWM_OUTPUT_ROOT, used as
# the "det" seeds. Without them: `-- 'seeds=[gt]'`.
# Output (write-once): $IRWM_OUTPUT_ROOT/worldmodel/dsert/<clip_set>/<wm_tag>/<encoder_tag>/label_prop/
#   <camera>_boxes.npz, label_prop_<camera>.json
# Download (from the local machine):
#   rsync -avR <cluster>:<IRWM_OUTPUT_ROOT>/./worldmodel/dsert/ <local IRWM_OUTPUT_ROOT>/
#
# Resources per job: gpu:1 [GRES], 240 min [TIME], 8 CPUs, 48 GB [MEM]. The propagation time is NOT measured: run the
# smoke job first and read its "s left" line. No compiled detrex op is used.
set -euo pipefail

usage() { sed -n '2,7p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

[[ $# -ge 1 && "$1" != -* ]] || usage
site="$1"; shift
dry=0; cams_arg="rgb,thermal"; extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) dry=1 ;;
        --cameras) [[ $# -ge 2 ]] || usage; cams_arg="$2"; shift ;;
        --) shift; extra=("$@"); break ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
    shift
done
for arg in ${extra[@]+"${extra[@]}"}; do
    [[ "${arg}" == cameras=* ]] && { echo "pass cameras with --cameras, not as a Hydra override" >&2; exit 2; }
done
IFS=',' read -ra cams <<< "${cams_arg}"
[[ ${#cams[@]} -ge 1 ]] || usage
for c in "${cams[@]}"; do
    [[ "${c}" == rgb || "${c}" == thermal ]] || { echo "unknown camera: ${c} (rgb | thermal)" >&2; exit 2; }
done

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export IRWM_STAGE_DATA=1 IRWM_STAGE_DATASETS="dsert-roll"
[[ "${dry}" == "1" ]] && export IRWM_SUBMIT_DRY_RUN=1

for cam in "${cams[@]}"; do
    export IRWM_STAGE_DSERT_MODALITIES="${cam}"
    SBATCH_EXTRA="${SBATCH_EXTRA:-} --job-name=irwm-label_prop-${cam}" \
        bash slurm/submit.sh "${site}" projects/detection/label_prop_dsert.py "cameras=${cam}" \
        "cluster.gres='${GRES:-gpu:1}'" "cluster.timeout_min=${TIME:-240}" "cluster.cpus_per_task=8" \
        "cluster.num_workers=8" "cluster.mem_gb=${MEM:-48}" ${extra[@]+"${extra[@]}"}
done
