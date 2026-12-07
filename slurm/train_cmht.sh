#!/usr/bin/env bash
# Submit the CMHT detector trainings (2026-12-07): cmht_dinopca_rgb (RGB camera) and cmht_dinopca_ir
# (thermal camera), car / van / truck, KAIST baseline recipe. Each head is its OWN SLURM job, no dependency.
#
#   slurm/train_cmht.sh <site> [--smoke] [--heads h1,h2] [--dry-run] [-- hydra overrides...]
#
#   --heads    comma list of cmht_dinopca_<rgb|ir> (or rgb, ir). Default: both.
#   --smoke    pipeline check: 32 frames, 60 steps, val on the same frames (smoke.enabled=true), 45 min.
#   --dry-run  print the exact sbatch command of every head and submit nothing.
#   after --   extra Hydra overrides passed to every job (e.g. -- seed=1 data.batch_size=8).
#
# Every job stages only its own camera's extracted frames to node-local scratch (slurm/stage_data.sh,
# cmht-frames): $IRWM_CACHE_ROOT/cmht/frames/<drive>/{index.json,<rgb|thermal>/} (rgb 8.7 GB, thermal 2.2 GB).
# The cluster's $IRWM_CACHE_ROOT must hold the extraction (projects/data_stats/extract_cmht.py, or a copy).
# Resources: gpu:1 [GRES], 240 min [TIME], 8 cpus / 8 workers, 32 GB [MEM].
# Time limit sized for the WORST GPU a job can land on, an L4 (estimate, not measured):
#   train: rgb ~3.0k positive + ~0.75k empty frames (data.empty_ratio 0.25) / 16 = ~235 steps x 1.52 s (F8, L4)
#   = ~6 min per epoch, 20 epochs = 2.0 h (thermal ~2.8k + 0.7k: a little less); 10 validations x ~1.3k
#   frames (~830 val + ~490 train subset) at ~30 ms/frame = ~7 min; total ~2.1 h, x1.5 margin + staging and
#   startup -> 240 min. Any GPU at least as fast as an L4 is fine: never pin a type.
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

ALL_HEADS=(cmht_dinopca_rgb cmht_dinopca_ir)
heads=()
IFS=',' read -ra req <<< "${heads_arg}"
for h in "${req[@]}"; do
    case "${h}" in
        all) heads+=("${ALL_HEADS[@]}") ;;
        rgb|ir) heads+=("cmht_dinopca_${h}") ;;
        *) heads+=("${h}") ;;
    esac
done
for h in "${heads[@]}"; do
    [[ " ${ALL_HEADS[*]} " == *" ${h} "* ]] || { echo "unknown head: ${h} (known: ${ALL_HEADS[*]})" >&2; exit 2; }
done
mapfile -t heads < <(printf '%s\n' "${heads[@]}" | awk '!seen[$0]++')

export IRWM_STAGE_DATA=1
export IRWM_STAGE_DATASETS="cmht-frames"
[[ "${dry}" == "1" ]] && export IRWM_SUBMIT_DRY_RUN=1

gres="${GRES:-gpu:1}"; mem="${MEM:-32}"
if [[ "${smoke}" == "1" ]]; then time_min="${SMOKE_TIME:-45}"; else time_min="${TIME:-240}"; fi

declare -a summary=()
for h in "${heads[@]}"; do
    if [[ "${h}" == *_rgb ]]; then export IRWM_STAGE_CMHT_MODALITIES=rgb; else export IRWM_STAGE_CMHT_MODALITIES=thermal; fi
    overrides=("cmht=${h}" "cluster.gres='${gres}'" "cluster.timeout_min=${time_min}"
               "cluster.cpus_per_task=8" "cluster.num_workers=8" "cluster.mem_gb=${mem}")
    [[ "${smoke}" == "1" ]] && overrides+=("smoke.enabled=true")
    overrides+=(${extra[@]+"${extra[@]}"})
    tag="${h}$([[ "${smoke}" == "1" ]] && echo "-smoke" || true)"
    out="$(SBATCH_EXTRA="${SBATCH_EXTRA:-} --job-name=irwm-${tag}" \
        bash slurm/submit.sh "${site}" projects/detection/train_cmht.py "${overrides[@]}" 2>&1)" || {
        echo "${out}" >&2; echo "[train_cmht] submission of ${h} FAILED" >&2; exit 1; }
    if [[ "${dry}" == "1" ]]; then
        echo "${out}" | grep '^\[dry-run\]' | sed "s/^\[dry-run\]/[dry-run ${h} modality=${IRWM_STAGE_CMHT_MODALITIES}]/"
        summary+=("${h} (dry-run)")
    else
        job="$(echo "${out}" | sed -n 's/.*Submitted batch job \([0-9][0-9]*\).*/\1/p' | tail -1)"
        [[ -n "${job}" ]] || { echo "${out}" >&2; echo "[train_cmht] no job id for ${h}" >&2; exit 1; }
        summary+=("${h} ${job}")
    fi
done

echo "[train_cmht] $([[ "${dry}" == "1" ]] && echo "would submit" || echo "submitted") $([[ "${smoke}" == "1" ]] && echo "SMOKE " || true)jobs:"
printf '  %s\n' "${summary[@]}"
