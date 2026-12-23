#!/usr/bin/env bash
# Multi-step DINO-Foresight roll-outs on KAIST condition-D clips (user, 2026-12-03): horizons 2 and 3 to the
# annotated target, L1 maps + detections on real / predicted / copy-last features. One SLURM job
# (projects/detection/wm_kaist_rollout.py); horizon 1 is slurm/wm_kaist.sh.
#
#   slurm/wm_kaist_rollout.sh <site> [hydra overrides...]
#   bash slurm/wm_kaist_rollout.sh ctcomp3
#   bash slurm/wm_kaist_rollout.sh ctcomp3 max_clips=16      # smoke (writes under kaist_test_D_s4_c4f1-first16/)
#
# Stages the frames of every clip extended max(horizons)-1 steps back (lib/irwm/data/clip_sets/
# <clip_set>_back<N>_frames.txt, from `py -m irwm.data.kaist_clips --back N`) for both cameras, and the
# KAIST-Paired annotations of test-all-20 (targets' GT).
# Output (write-once; overwrite=true to replace):
#   $IRWM_OUTPUT_ROOT/worldmodel/kaist/<clip_set>/<wm_tag>/<encoder_tag>/rollout/
#       h{2,3}/{rgb,thermal}_l1maps.npz, h{2,3}/detections/<head>/<camera>_{real,pred,copy_last}.json.gz,
#       wm_kaist_rollout.json
# Download (from the local machine):
#   rsync -avR <cluster>:<IRWM_OUTPUT_ROOT>/./worldmodel/kaist/ <local IRWM_OUTPUT_ROOT>/
#
# Resources: 90 min, 8 CPUs / workers, 48 GB [TIME, MEM]. Estimate from wm_kaist job 5541135 (V100S: 173 s of
# one-step forecasts per camera): 5 forecasts per clip (2 + 3) ~ 15 min per camera + 6 frames encoded and 6 head
# passes per clip ~ 2 min, so ~35 min plus staging and the checkpoint load. Any GPU works; never pin a type.
set -euo pipefail

if [[ $# -lt 1 || "$1" == -* ]]; then
    sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

site="$1"; shift
clip_set="kaist_test_D_s4_c4f1"
max_h=3
for arg in "$@"; do
    [[ "${arg}" == clip_set=* ]] && clip_set="${arg#clip_set=}"
    if [[ "${arg}" == horizons=* ]]; then
        max_h="$(tr -c '0-9\n' ' ' <<< "${arg#horizons=}" | tr ' ' '\n' | sort -n | tail -1)"
    fi
done
frames="$(pwd)/lib/irwm/data/clip_sets/${clip_set}_back$((max_h - 1))_frames.txt"
[[ -f "${frames}" ]] || { echo "frame list not found: ${frames} (py -m irwm.data.kaist_clips --back $((max_h - 1)))" >&2; exit 2; }

export IRWM_STAGE_DATA=1
export IRWM_STAGE_DATASETS="kaist-cvpr15 kaist-paired"
export IRWM_STAGE_KAIST_LIST="${frames}"
export IRWM_STAGE_KAIST_ANN_LIST="test-all-20.txt"
export IRWM_STAGE_KAIST_CAMERAS="${IRWM_STAGE_KAIST_CAMERAS:-lwir visible}"
export SBATCH_EXTRA="${SBATCH_EXTRA:-} --job-name=irwm-wm_kaist_rollout"

exec bash slurm/submit.sh "${site}" projects/detection/wm_kaist_rollout.py \
    cluster.timeout_min="${TIME:-90}" cluster.cpus_per_task=8 cluster.num_workers=8 cluster.mem_gb="${MEM:-48}" "$@"
