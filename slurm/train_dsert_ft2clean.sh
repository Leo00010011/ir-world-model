#!/usr/bin/env bash
# Submit the two "clean data" DSERT-RoLL heads (2026-12-15): dsert_dinopca_ft2clean_rgb and dsert_dinopca_ft2clean_ir.
# Same recipe as dsert_dinopca_ft2_<rgb|ir> (conservative fine-tune of the FLIR v2 heads det_rgb / det_ir,
# conf/dsert_regime/finetune.yaml), with two data changes in train and val (the test split is untouched):
#   - no blank snow sequences (dsert.exclude_conditions): every Heavy_Snow sequence and Light_Snow + Over_Expose
#     (dsert_v1: 4 train + 1 val Heavy_Snow sequences; Light_Snow + Over_Expose occurs only in test)
#   - bike boxes are ignore regions, not pedestrians (dsert.ignore_bike): no loss target, crowd in val GT
# One SLURM job per camera, in parallel, no dependency (slurm/train_dsert.sh does the staging and the checks).
#
#   slurm/train_dsert_ft2clean.sh <site> [--only rgb|ir] [--smoke] [--dry-run] [-- hydra overrides...]
#
#   bash slurm/train_dsert_ft2clean.sh ctcomp3              # the 2 training jobs
#   bash slurm/train_dsert_ft2clean.sh ctcomp3 --dry-run    # print the sbatch commands, submit nothing
#   bash slurm/train_dsert_ft2clean.sh ctcomp3 --smoke      # 2 short pipeline checks first
# Test inference once both heads are exported:
#   SBATCH_EXTRA="--dependency=afterok:<rgb job>:<ir job>" bash slurm/infer_dsert.sh ctcomp3 --heads ft2clean
#
# Resources and time limit: those of slurm/train_dsert.sh (gpu:1, 720 min, 8 CPUs, 32 GB; GRES / TIME / MEM override).
set -euo pipefail

usage() { sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

[[ $# -ge 1 && "$1" != -* ]] || usage
site="$1"; shift
heads="ft2clean"; pass=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --only) [[ $# -ge 2 ]] || usage
                case "$2" in rgb|ir) heads="ft2clean_$2" ;; *) echo "--only takes rgb or ir" >&2; usage ;; esac
                shift ;;
        --smoke|--dry-run) pass+=("$1") ;;
        --) pass+=("$@"); break ;;
        -h|--help) usage ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
    shift
done

exec bash "$(dirname "${BASH_SOURCE[0]}")/train_dsert.sh" "${site}" --heads "${heads}" ${pass[@]+"${pass[@]}"}
