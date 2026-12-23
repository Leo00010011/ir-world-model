#!/usr/bin/env bash
# Submit the DSERT-RoLL detector trainings (2026-12-10): dsert_dinopca_rgb (left RGB) and dsert_dinopca_ir
# (left thermal), vehicle / pedestrian / bike, common field of view, KAIST baseline recipe. Each head is its OWN
# SLURM job, no dependency. 2026-12-11: dsert_dinopca_aug_<rgb|ir>, the same with the KAIST augreg regime
# (augmentation, wd 0.05, dropout 0.1, 3 encoder layers, 300 queries; conf/dsert_regime/augreg.yaml), and the
# bike-merged 2-class readers dsert_dinopca_aug2_<rgb|ir> (scratch) / dsert_dinopca_augpt2_<rgb|ir> (from det_rgb/det_ir,
# augreg) / dsert_dinopca_ft2_<rgb|ir> (conservative fine-tune of det_rgb/det_ir, conf/dsert_regime/finetune.yaml).
#
#   slurm/train_dsert.sh <site> [--smoke] [--heads h1,h2] [--dry-run] [-- hydra overrides...]
#
#   --heads    comma list of dsert_dinopca[_aug|_aug2|_augpt2|_ft2|_ft2clean]_<rgb|ir>, or the aliases rgb, ir (baseline),
#              aug, aug2, augpt2, ft2, ft2clean (both cameras of that variant), <variant>_<rgb|ir>, merged (aug2+augpt2+ft2).
#              Default: both baseline heads.
#   --smoke    pipeline check: 32 frames, 60 steps, val on the same frames (smoke.enabled=true), 45 min.
#   --dry-run  print the exact sbatch command of every head and submit nothing.
#   after --   extra Hydra overrides passed to every job (e.g. -- seed=1 dsert.train_stride=2).
#
# Every job stages only its own camera to node-local scratch (slurm/stage_data.sh, dsert-roll): split/, every
# label.pkl and rectified_crop_RGB_L (≈ 15 GB) or rectified_THERMAL_L (≈ 4.4 GB). The cluster's $IRWM_DATA_ROOT
# must hold dsert-roll (the hf download of DSERT_DATASET.md §1, or a copy of it).
# Resources: gpu:1 [GRES], 720 min [TIME], 8 cpus / 8 workers, 32 GB [MEM].
# Time limit sized for the WORST GPU a job can land on, an L4 (estimate, not measured):
#   train: ~11.7k positive + ~1.9k empty frames (data.empty_ratio 0.25 asks for 2.9k, the pool caps it) / 16
#   = ~850 steps x 1.52 s (F8, L4) = ~21.5 min per epoch, 20 epochs = 7.2 h; 10 validations x ~3.9k frames
#   (2.5k val + ~1.4k train subset) at ~30 ms/frame = ~20 min; total ~7.5 h, x1.5 margin + staging -> 720 min.
#   dsert.train_stride=2 halves the training part (pass TIME=420). A timeout requeues and resumes (max 3 times).
#   Any GPU at least as fast as an L4 is fine: never pin a type.
#
# Prints one "<head> <job id>" line per job at the end.
set -euo pipefail

usage() { sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

[[ $# -ge 1 && "$1" != -* ]] || usage
site="$1"; shift
smoke=0; dry=0; heads_arg="all"; extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke) smoke=1 ;;
        --dry-run) dry=1 ;;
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
        all) heads+=(dsert_dinopca_rgb dsert_dinopca_ir) ;;
        rgb|ir|aug_rgb|aug_ir|aug2_rgb|aug2_ir|augpt2_rgb|augpt2_ir|ft2_rgb|ft2_ir|ft2clean_rgb|ft2clean_ir) heads+=("dsert_dinopca_${h}") ;;
        aug|aug2|augpt2|ft2|ft2clean) heads+=("dsert_dinopca_${h}_rgb" "dsert_dinopca_${h}_ir") ;;
        merged) heads+=(dsert_dinopca_aug2_rgb dsert_dinopca_aug2_ir dsert_dinopca_augpt2_rgb dsert_dinopca_augpt2_ir
                        dsert_dinopca_ft2_rgb dsert_dinopca_ft2_ir) ;;
        *) heads+=("${h}") ;;
    esac
done
for h in "${heads[@]}"; do
    [[ " ${ALL_HEADS[*]} " == *" ${h} "* ]] || { echo "unknown head: ${h} (known: ${ALL_HEADS[*]})" >&2; exit 2; }
done
mapfile -t heads < <(printf '%s\n' "${heads[@]}" | awk '!seen[$0]++')

# FLIR-initialised heads read det_rgb / det_ir from the checkpoint root (only checkable where it is mounted).
ckpt_root="${IRWM_CKPT_ROOT:-}"
if [[ -z "${ckpt_root}" && -f .env ]]; then
    ckpt_root="$(sed -n 's/^IRWM_CKPT_ROOT=//p' .env | tail -1)"; ckpt_root="${ckpt_root/#\~/${HOME}}"
fi
for h in "${heads[@]}"; do
    [[ "${h}" == dsert_dinopca_augpt2_* || "${h}" == dsert_dinopca_ft2_* || "${h}" == dsert_dinopca_ft2clean_* ]] || continue
    src="det_${h##*_}"
    if [[ -n "${ckpt_root}" && -d "${ckpt_root}/detection" && ! -f "${ckpt_root}/detection/frozen/${src}/head.pt" ]]; then
        echo "[train_dsert] ${h} needs ${ckpt_root}/detection/frozen/${src}/head.pt (missing)" >&2; exit 1
    fi
done

export IRWM_STAGE_DATA=1
export IRWM_STAGE_DATASETS="dsert-roll"
[[ "${dry}" == "1" ]] && export IRWM_SUBMIT_DRY_RUN=1

gres="${GRES:-gpu:1}"; mem="${MEM:-32}"
if [[ "${smoke}" == "1" ]]; then time_min="${SMOKE_TIME:-45}"; else time_min="${TIME:-720}"; fi

declare -a summary=()
for h in "${heads[@]}"; do
    if [[ "${h}" == *_rgb ]]; then export IRWM_STAGE_DSERT_MODALITIES=rgb; else export IRWM_STAGE_DSERT_MODALITIES=thermal; fi
    overrides=("dsert=${h}" "cluster.gres='${gres}'" "cluster.timeout_min=${time_min}"
               "cluster.cpus_per_task=8" "cluster.num_workers=8" "cluster.mem_gb=${mem}")
    [[ "${smoke}" == "1" ]] && overrides+=("smoke.enabled=true")
    overrides+=(${extra[@]+"${extra[@]}"})
    tag="${h}$([[ "${smoke}" == "1" ]] && echo "-smoke" || true)"
    out="$(SBATCH_EXTRA="${SBATCH_EXTRA:-} --job-name=irwm-${tag}" \
        bash slurm/submit.sh "${site}" projects/detection/train_dsert.py "${overrides[@]}" 2>&1)" || {
        echo "${out}" >&2; echo "[train_dsert] submission of ${h} FAILED" >&2; exit 1; }
    if [[ "${dry}" == "1" ]]; then
        echo "${out}" | grep '^\[dry-run\]' | sed "s/^\[dry-run\]/[dry-run ${h} modality=${IRWM_STAGE_DSERT_MODALITIES}]/"
        summary+=("${h} (dry-run)")
    else
        job="$(echo "${out}" | sed -n 's/.*Submitted batch job \([0-9][0-9]*\).*/\1/p' | tail -1)"
        [[ -n "${job}" ]] || { echo "${out}" >&2; echo "[train_dsert] no job id for ${h}" >&2; exit 1; }
        summary+=("${h} ${job}")
    fi
done

echo "[train_dsert] $([[ "${dry}" == "1" ]] && echo "would submit" || echo "submitted") $([[ "${smoke}" == "1" ]] && echo "SMOKE " || true)jobs:"
printf '  %s\n' "${summary[@]}"
