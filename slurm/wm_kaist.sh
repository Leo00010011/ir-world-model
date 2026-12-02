#!/usr/bin/env bash
# DINO-Foresight on KAIST condition-D clips (user, 2026-12-02): L1 maps + detections on real / predicted /
# copy-last features of every clip's target frame. One SLURM job (projects/detection/wm_kaist.py).
#
#   slurm/wm_kaist.sh <site> [hydra overrides...]
#   bash slurm/wm_kaist.sh ctcomp3                     # kaist_dinopca_aug_{rgb,ir}, each on its own camera
#   bash slurm/wm_kaist.sh ctcomp3 max_clips=16        # smoke (writes under kaist_test_D_s4_c4f1-first16/)
#   bash slurm/wm_kaist.sh ctcomp3 'heads.rgb=[kaist_dinopca_aug100_rgb]' 'heads.thermal=[kaist_dinopca_aug100_ir]'
#
# Stages to node-local scratch the 7,000 frames (1,400 clips x 5) of both cameras listed in
# lib/irwm/data/clip_sets/<clip_set>_frames.txt and the KAIST-Paired annotations of test-all-20 (targets' GT).
# Output (write-once; overwrite=true to replace):
#   $IRWM_OUTPUT_ROOT/worldmodel/kaist/<clip_set>/<wm_tag>/<encoder_tag>/
#       {rgb,thermal}_l1maps.npz, detections/<head>/<camera>_{real,pred,copy_last}.json.gz, wm_kaist.json
# Download (from the local machine):
#   rsync -avR <cluster>:<IRWM_OUTPUT_ROOT>/./worldmodel/kaist/ <local IRWM_OUTPUT_ROOT>/
#
# Resources: 60 min, 8 CPUs / workers, 48 GB [TIME, MEM]. Estimate on an L4: 2 cameras x 7,000 frames encoded
# once (~90 frames/s) + 2 x 1,400 one-step forecasts + 3 head passes per target = ~10 min, plus staging and the
# ~1-2 min checkpoint load. Any GPU works; never pin a type (the GPU is recorded in wm_kaist.json).
set -euo pipefail

if [[ $# -lt 1 || "$1" == -* ]]; then
    sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

site="$1"; shift
clip_set="kaist_test_D_s4_c4f1"
for arg in "$@"; do [[ "${arg}" == clip_set=* ]] && clip_set="${arg#clip_set=}"; done
frames="$(pwd)/lib/irwm/data/clip_sets/${clip_set}_frames.txt"
[[ -f "${frames}" ]] || { echo "clip-set frame list not found: ${frames} (py -m irwm.data.kaist_clips)" >&2; exit 2; }

export IRWM_STAGE_DATA=1
export IRWM_STAGE_DATASETS="kaist-cvpr15 kaist-paired"
export IRWM_STAGE_KAIST_LIST="${frames}"
export IRWM_STAGE_KAIST_ANN_LIST="test-all-20.txt"
export IRWM_STAGE_KAIST_CAMERAS="${IRWM_STAGE_KAIST_CAMERAS:-lwir visible}"
export SBATCH_EXTRA="${SBATCH_EXTRA:-} --job-name=irwm-wm_kaist"

exec bash slurm/submit.sh "${site}" projects/detection/wm_kaist.py \
    cluster.timeout_min="${TIME:-60}" cluster.cpus_per_task=8 cluster.num_workers=8 cluster.mem_gb="${MEM:-48}" "$@"
