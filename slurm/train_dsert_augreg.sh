#!/usr/bin/env bash
# Submit the augmented DSERT-RoLL heads, each its OWN SLURM job, no dependency.
#
# Default (2026-12-11): the 3-class heads (vehicle / pedestrian / bike), from scratch
#   dsert_dinopca_aug_rgb   left RGB
#   dsert_dinopca_aug_ir    left thermal
# --merged (2026-12-11): the world-model readers, bike merged into pedestrian (2 classes: vehicle, pedestrian)
#   dsert_dinopca_aug2_<rgb|ir>    from scratch
#   dsert_dinopca_augpt2_<rgb|ir>  head initialised from the FLIR v2 head of the same camera (det_rgb / det_ir;
#                                  car -> vehicle, person -> pedestrian), then the augreg regime (3 encoder layers,
#                                  300 queries, dropout, lr 1e-4, wd 0.05)
#   dsert_dinopca_ft2_<rgb|ir>     conservative fine-tune of the same FLIR heads, architecture unchanged
#                                  (conf/dsert_regime/finetune.yaml: lr 2e-5, wd 1e-4, augmentation, no dropout)
#
# augreg regime (conf/dsert_regime/augreg.yaml = conf/kaist_regime/augreg.yaml): photometric + scale jitter / crop / pad
# (data.augment), wd 0.05, dropout 0.1 in encoder and decoder, 3 encoder layers, 300 queries. The schedule is the
# baseline's (20 epochs, lr x0.1 from epoch 15, validation every 2).
#
#   slurm/train_dsert_augreg.sh <site> [--merged] [--init scratch|pretrained|finetune] [--only rgb|ir] [--smoke] [--dry-run]
#                               [-- hydra overrides...]
#
#   --merged   the bike-merged readers (6 jobs; with --init, 2)
#   --init     with --merged: only the scratch (aug2), FLIR-initialised augreg (augpt2) or FLIR fine-tune (ft2) heads
#   --only     one camera
#
# Examples:
#   bash slurm/train_dsert_augreg.sh ctcomp3
#   bash slurm/train_dsert_augreg.sh ctcomp3 --merged
#   bash slurm/train_dsert_augreg.sh ctcomp3 --merged --init pretrained --smoke
#   bash slurm/train_dsert_augreg.sh ctcomp3 --merged --init finetune
#
# A thin wrapper over slurm/train_dsert.sh --heads ... (same staging, resources and 720-min limit; a timeout
# requeues and resumes). det_rgb / det_ir are read from $IRWM_CKPT_ROOT/detection/frozen/ (checked before
# submitting where it is mounted). Augmentation runs in the CPU workers; if epochs turn out slower, pass TIME=900.
# Any GPU at least as fast as an L4 is fine: never pin a type.
set -euo pipefail

usage() { sed -n '2,36p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

[[ $# -ge 1 && "$1" != -* ]] || usage
site="$1"; shift
merged=0; init="all"; cams="rgb ir"; pass=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --merged) merged=1 ;;
        --init) [[ $# -ge 2 ]] || usage
                case "$2" in scratch|pretrained|finetune) init="$2" ;; *) echo "--init must be scratch, pretrained or finetune" >&2; exit 2 ;; esac
                shift ;;
        --only) [[ $# -ge 2 ]] || usage
                case "$2" in rgb|ir) cams="$2" ;; *) echo "--only must be rgb or ir" >&2; exit 2 ;; esac
                shift ;;
        --smoke|--dry-run) pass+=("$1") ;;
        --) pass+=("$@"); break ;;
        -h|--help) usage ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
    shift
done
[[ "${init}" == "all" || "${merged}" == "1" ]] || { echo "--init needs --merged" >&2; exit 2; }

if [[ "${merged}" == "1" ]]; then
    case "${init}" in all) variants="aug2 augpt2 ft2" ;; scratch) variants="aug2" ;; pretrained) variants="augpt2" ;;
                      finetune) variants="ft2" ;; esac
else
    variants="aug"
fi
heads=()
for v in ${variants}; do for c in ${cams}; do heads+=("${v}_${c}"); done; done

cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash slurm/train_dsert.sh "${site}" --heads "$(IFS=,; echo "${heads[*]}")" ${pass[@]+"${pass[@]}"}
