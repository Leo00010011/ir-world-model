#!/usr/bin/env bash
# KAIST-Paired test inference (user, 2026-12-01): run frozen KAIST heads on the test split and save their raw
# detections; the metrics are computed locally. One SLURM job (projects/detection/infer_kaist.py).
#
#   slurm/infer_kaist.sh <site> [hydra overrides...]
#   bash slurm/infer_kaist.sh ctcomp3                       # kaist_dinopca_aug_{rgb,ir} on both cameras
#   bash slurm/infer_kaist.sh ctcomp3 'heads=[kaist_dinopca_aug100_rgb,kaist_dinopca_aug100_ir]'
#   bash slurm/infer_kaist.sh ctcomp3 max_images=64         # smoke (writes *_test-first64.json.gz)
# After a training job (the head must be exported first):
#   SBATCH_EXTRA="--dependency=afterok:<job>" bash slurm/infer_kaist.sh ctcomp3 ...
#
# Stages test-all-20 frames (set06-set11) of both cameras and their KAIST-Paired annotations to node-local
# scratch. Output (write-once; overwrite=true to replace):
#   $IRWM_OUTPUT_ROOT/detection/detections/<encoder_tag>/<head>/<rgb|thermal>_test.json.gz
#   $IRWM_OUTPUT_ROOT/detection/<run dir>/infer_kaist.json (files, SHA-256, GPU, timing)
# Download (from the local machine):
#   rsync -avR <cluster>:<IRWM_OUTPUT_ROOT>/./detection/detections/ <local IRWM_OUTPUT_ROOT>/
#
# Resources: 60 min, 8 CPUs / workers, 32 GB [TIME, MEM]. Estimate: 2 cameras x ~2.25k frames, encoded once
# each + 2 head passes at ~30 ms/frame (L4) = ~5 min, plus staging. Any GPU works; never pin a type.
set -euo pipefail

if [[ $# -lt 1 || "$1" == -* ]]; then
    sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

site="$1"; shift
export IRWM_STAGE_DATA=1
export IRWM_STAGE_DATASETS="kaist-cvpr15 kaist-paired"
export IRWM_STAGE_KAIST_LIST="test-all-20.txt"
export IRWM_STAGE_KAIST_CAMERAS="${IRWM_STAGE_KAIST_CAMERAS:-lwir visible}"
export SBATCH_EXTRA="${SBATCH_EXTRA:-} --job-name=irwm-infer_kaist"

exec bash slurm/submit.sh "${site}" projects/detection/infer_kaist.py \
    cluster.timeout_min="${TIME:-60}" cluster.cpus_per_task=8 cluster.num_workers=8 cluster.mem_gb="${MEM:-32}" "$@"
