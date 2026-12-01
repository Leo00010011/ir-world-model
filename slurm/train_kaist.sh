#!/usr/bin/env bash
# Submit the KAIST-Paired detector trainings (2026-11-27): kaist_dinopca_rgb (visible camera) and
# kaist_dinopca_ir (lwir camera). Each head is its OWN SLURM job, with no dependency between them.
#
#   slurm/train_kaist.sh <site> [--smoke] [--heads h1,h2] [--dry-run] [-- hydra overrides...]
#
#   --heads    comma list of kaist_dinopca[_aug|_augpt|_aug100|_augpt100]_<rgb|ir> (or rgb, ir). Default:
#              the two 2026-11-27 heads. The 2026-11-30 / 2026-12-01 variants: slurm/train_kaist_augreg.sh.
#   --smoke    pipeline check: 32 frames, 60 steps, val on the same frames (smoke.enabled=true), 45 min.
#   --dry-run  print the exact sbatch command of every head and submit nothing.
#   after --   extra Hydra overrides passed to every job (e.g. -- seed=1 data.batch_size=8).
#
# Every job stages only what it reads to node-local scratch (slurm/stage_data.sh): the train-all-04
# frames of its own camera (kaist-cvpr15) and their KAIST-Paired annotations (kaist-paired).
# Resources: gpu:1 [GRES], 270 min [TIME], 8 cpus / 8 workers, 32 GB [MEM].
# Time limit sized for the WORST GPU a job can land on, an L4 (estimate, not measured):
#   train: ~3.4k positive + ~0.85k empty frames (data.empty_ratio 0.25) / 16 = ~265 steps x 1.52 s (F8, L4)
#   = ~6.7 min per epoch, 20 epochs = 2.2 h; 10 validations x ~4.7k frames (2.7k val + 2.0k train subset)
#   at ~30 ms/frame = ~25 min; total ~2.7 h, x1.5 margin + staging/startup -> 270 min.
#   (data.empty_ratio=all: ~9.4k frames per epoch, ~5.5 h total: pass TIME=540.) Any GPU at least as fast as an L4 is fine: never pin a type.
# The 100-epoch heads (*_aug100_*, *_augpt100_*; 2026-12-01) default to 900 min (15 h): 100 x ~6.7 min
#   = ~11.2 h of training + 10 validations x ~2.5 min = ~0.4 h, ~11.6 h, x1.3 margin (estimate, not
#   measured). TIME=... overrides it for every head; a SLURM timeout requeues and resumes (max 3 times).
#
# Prints one "<head> <job id>" line per job at the end.
set -euo pipefail

usage() { sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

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

DEFAULT_HEADS=(kaist_dinopca_rgb kaist_dinopca_ir)
ALL_HEADS=(kaist_dinopca_rgb kaist_dinopca_ir kaist_dinopca_aug_rgb kaist_dinopca_aug_ir
           kaist_dinopca_augpt_rgb kaist_dinopca_augpt_ir kaist_dinopca_aug100_rgb kaist_dinopca_aug100_ir
           kaist_dinopca_augpt100_rgb kaist_dinopca_augpt100_ir)
heads=()
IFS=',' read -ra req <<< "${heads_arg}"
for h in "${req[@]}"; do
    case "${h}" in
        all) heads+=("${DEFAULT_HEADS[@]}") ;;
        rgb|ir) heads+=("kaist_dinopca_${h}") ;;
        *) heads+=("${h}") ;;
    esac
done
for h in "${heads[@]}"; do
    [[ " ${ALL_HEADS[*]} " == *" ${h} "* ]] || { echo "unknown head: ${h} (known: ${ALL_HEADS[*]})" >&2; exit 2; }
done
mapfile -t heads < <(printf '%s\n' "${heads[@]}" | awk '!seen[$0]++')

export IRWM_STAGE_DATA=1
export IRWM_STAGE_DATASETS="kaist-cvpr15 kaist-paired"
export IRWM_STAGE_KAIST_LIST="train-all-04.txt"
[[ "${dry}" == "1" ]] && export IRWM_SUBMIT_DRY_RUN=1

gres="${GRES:-gpu:1}"; mem="${MEM:-32}"
head_time() {  # default time limit (min) of one head: TIME / SMOKE_TIME win when set
    if [[ "${smoke}" == "1" ]]; then echo "${SMOKE_TIME:-45}"
    elif [[ "$1" == *100_* ]]; then echo "${TIME:-900}"
    else echo "${TIME:-270}"; fi
}

declare -a summary=()
for h in "${heads[@]}"; do
    if [[ "${h}" == *_rgb ]]; then export IRWM_STAGE_KAIST_CAMERAS=visible; else export IRWM_STAGE_KAIST_CAMERAS=lwir; fi
    time_min="$(head_time "${h}")"
    overrides=("kaist=${h}" "cluster.gres='${gres}'" "cluster.timeout_min=${time_min}"
               "cluster.cpus_per_task=8" "cluster.num_workers=8" "cluster.mem_gb=${mem}")
    [[ "${smoke}" == "1" ]] && overrides+=("smoke.enabled=true")
    overrides+=(${extra[@]+"${extra[@]}"})
    tag="${h}$([[ "${smoke}" == "1" ]] && echo "-smoke" || true)"
    out="$(SBATCH_EXTRA="${SBATCH_EXTRA:-} --job-name=irwm-${tag}" \
        bash slurm/submit.sh "${site}" projects/detection/train_kaist.py "${overrides[@]}" 2>&1)" || {
        echo "${out}" >&2; echo "[train_kaist] submission of ${h} FAILED" >&2; exit 1; }
    if [[ "${dry}" == "1" ]]; then
        echo "${out}" | grep '^\[dry-run\]' | sed "s/^\[dry-run\]/[dry-run ${h} camera=${IRWM_STAGE_KAIST_CAMERAS}]/"
        summary+=("${h} (dry-run)")
    else
        job="$(echo "${out}" | sed -n 's/.*Submitted batch job \([0-9][0-9]*\).*/\1/p' | tail -1)"
        [[ -n "${job}" ]] || { echo "${out}" >&2; echo "[train_kaist] no job id for ${h}" >&2; exit 1; }
        summary+=("${h} ${job}")
    fi
done

echo "[train_kaist] $([[ "${dry}" == "1" ]] && echo "would submit" || echo "submitted") $([[ "${smoke}" == "1" ]] && echo "SMOKE " || true)jobs:"
printf '  %s\n' "${summary[@]}"
