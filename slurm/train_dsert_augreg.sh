#!/usr/bin/env bash
# Submit the augmented DSERT-RoLL heads of 2026-12-11, each its OWN SLURM job, no dependency:
#
#   dsert_dinopca_aug_rgb   left RGB,     KAIST augreg regime, from scratch
#   dsert_dinopca_aug_ir    left thermal, KAIST augreg regime, from scratch
#
# Regime (conf/dsert_regime/augreg.yaml = conf/kaist_regime/augreg.yaml): photometric + scale jitter / crop / pad
# (data.augment), wd 0.05, dropout 0.1 in encoder and decoder, 3 encoder layers, 300 queries. The schedule is the
# baseline's (20 epochs, lr x0.1 from epoch 15, validation every 2), so only the regime differs from
# dsert_dinopca_{rgb,ir}.
#
#   slurm/train_dsert_augreg.sh <site> [--only rgb|ir] [--smoke] [--dry-run] [-- hydra overrides...]
#
# Examples:
#   bash slurm/train_dsert_augreg.sh ctcomp3
#   bash slurm/train_dsert_augreg.sh ctcomp3 --smoke
#   TIME=900 bash slurm/train_dsert_augreg.sh ctcomp3 --only ir
#
# A thin wrapper over slurm/train_dsert.sh --heads aug (same staging, resources and 720-min limit; a timeout
# requeues and resumes). Augmentation runs in the CPU workers; if epochs turn out slower, pass TIME=900.
# Any GPU at least as fast as an L4 is fine: never pin a type.
set -euo pipefail

usage() { sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

[[ $# -ge 1 && "$1" != -* ]] || usage
site="$1"; shift
heads="aug"; pass=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --only) [[ $# -ge 2 ]] || usage
                case "$2" in rgb|ir) heads="aug_$2" ;; *) echo "--only must be rgb or ir" >&2; exit 2 ;; esac
                shift ;;
        --smoke|--dry-run) pass+=("$1") ;;
        --) pass+=("$@"); break ;;
        -h|--help) usage ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
    shift
done

cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash slurm/train_dsert.sh "${site}" --heads "${heads}" ${pass[@]+"${pass[@]}"}
