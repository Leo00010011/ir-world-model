#!/usr/bin/env bash
# Submit the augmented KAIST-Paired heads of 2026-11-30 (user), each its OWN SLURM job, no dependencies:
#
#   kaist_dinopca_aug_rgb    visible, augmentation + stronger regularisation, from scratch
#   kaist_dinopca_aug_ir     lwir,    augmentation + stronger regularisation, from scratch
#   kaist_dinopca_augpt_rgb  visible, the same, head initialised from a FLIR head (default det_rgb)
#   kaist_dinopca_augpt_ir   lwir,    the same, head initialised from a FLIR head (default det_ir)
#
# With --long (user, 2026-12-01) the same four on a 100-epoch schedule (lr x0.1 from epoch 75, validation
# every 10 epochs) with cyclists merged into person (1 class), as kaist_dinopca_aug100_<rgb|ir> /
# kaist_dinopca_augpt100_<rgb|ir> (own names: frozen exports are write-once).
#
#   slurm/train_kaist_augreg.sh <site> [options] [-- hydra overrides for every job...]
#
#   --only all|scratch|pretrained   which jobs to submit (default: all four)
#   --long                          100 epochs, lr drop at 75, person only (the *100 heads; 900 min)
#   --rgb-pretrained NAME           FLIR head for kaist_dinopca_augpt_rgb (default det_rgb)
#   --ir-pretrained NAME            FLIR head for kaist_dinopca_augpt_ir  (default det_ir)
#   --rgb-class-map MAP             class_map for the rgb head, e.g. "[0,1]" (default: from NAME)
#   --ir-class-map MAP              class_map for the ir head (default: from NAME)
#   --smoke / --dry-run             passed to slurm/train_kaist.sh
#
# NAME is a frozen head in $IRWM_CKPT_ROOT/detection/frozen/<NAME>/ of the SAME camera:
#   det_rgb / det_ir                     FLIR v2      class_map [0,1]  (person->person, bike->cyclist)
#   aligned_dinopca_rgb / _ir            aligned v1   class_map [0,0]  (person->person, person->cyclist)
# Other heads need an explicit --*-class-map; train_kaist.py rejects heads that do not fit.
# With --long the head has 1 class and the default map is [0] (source person) for all four sources.
#
# Examples:
#   bash slurm/train_kaist_augreg.sh ctcomp3
#   bash slurm/train_kaist_augreg.sh ctcomp3 --long --only scratch
#   bash slurm/train_kaist_augreg.sh ctcomp3 --only pretrained \
#       --rgb-pretrained aligned_dinopca_rgb --ir-pretrained aligned_dinopca_ir
#
# A thin wrapper over slurm/train_kaist.sh (same staging and resources). The pretrained heads are
# submitted one call each, so each gets its own pretrained.* override. Time: 270 min as the 2026-11-27
# runs (2.8 h on an L4); pass TIME=360 if augmentation slows epochs. --long: 900 min (slurm/train_kaist.sh). Any GPU at least as fast as an L4
# is fine: never pin a type.
set -euo pipefail

usage() { sed -n '2,34p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

[[ $# -ge 1 && "$1" != -* ]] || usage
site="$1"; shift
only="all"; long=""; rgb_src="det_rgb"; ir_src="det_ir"; rgb_map=""; ir_map=""; pass=(); extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --only) [[ $# -ge 2 ]] || usage; only="$2"; shift ;;
        --long) long="100" ;;
        --rgb-pretrained) [[ $# -ge 2 ]] || usage; rgb_src="$2"; shift ;;
        --ir-pretrained) [[ $# -ge 2 ]] || usage; ir_src="$2"; shift ;;
        --rgb-class-map) [[ $# -ge 2 ]] || usage; rgb_map="$2"; shift ;;
        --ir-class-map) [[ $# -ge 2 ]] || usage; ir_map="$2"; shift ;;
        --smoke|--dry-run) pass+=("$1") ;;
        --) shift; extra=("$@"); break ;;
        -h|--help) usage ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
    shift
done
[[ "${only}" =~ ^(all|scratch|pretrained)$ ]] || { echo "--only must be all, scratch or pretrained" >&2; exit 2; }

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Default class_map of a source head (KAIST person = 0, cyclist = 1 <- source class indices).
default_map() {
    if [[ -n "${long}" ]]; then  # person-only head: source person is index 0 in FLIR v2 and aligned v1
        case "$1" in det_rgb|det_ir|aligned_dinopca_rgb|aligned_dinopca_ir) echo "[0]" ;; *) echo "" ;; esac
        return
    fi
    case "$1" in
        det_rgb|det_ir) echo "[0,1]" ;;
        aligned_dinopca_rgb|aligned_dinopca_ir) echo "[0,0]" ;;
        *) echo "" ;;
    esac
}
check_src() {  # name, expected suffix (rgb|ir), map variable value
    local name="$1" suffix="$2" map="$3"
    [[ "${name}" == *_"${suffix}" ]] || { echo "--${suffix}-pretrained ${name}: not a ${suffix} head" >&2; exit 2; }
    [[ -n "${map}" ]] || { echo "--${suffix}-pretrained ${name}: no default class_map, pass --${suffix}-class-map" >&2; exit 2; }
}
[[ -n "${rgb_map}" ]] || rgb_map="$(default_map "${rgb_src}")"
[[ -n "${ir_map}" ]] || ir_map="$(default_map "${ir_src}")"

if [[ "${only}" != "scratch" ]]; then
    check_src "${rgb_src}" rgb "${rgb_map}"
    check_src "${ir_src}" ir "${ir_map}"
    # The heads must exist (only checkable where the checkpoint root is mounted).
    ckpt_root="${IRWM_CKPT_ROOT:-}"
    if [[ -z "${ckpt_root}" && -f .env ]]; then
        ckpt_root="$(sed -n 's/^IRWM_CKPT_ROOT=//p' .env | tail -1)"; ckpt_root="${ckpt_root/#\~/${HOME}}"
    fi
    if [[ -n "${ckpt_root}" && -d "${ckpt_root}/detection" ]]; then
        for src in "${rgb_src}" "${ir_src}"; do
            [[ -f "${ckpt_root}/detection/frozen/${src}/head.pt" ]] || {
                echo "[train_kaist_augreg] missing ${ckpt_root}/detection/frozen/${src}/head.pt" >&2; exit 1; }
        done
    fi
fi

submit() {  # heads, then extra hydra overrides
    local heads="$1"; shift
    bash slurm/train_kaist.sh "${site}" --heads "${heads}" ${pass[@]+"${pass[@]}"} -- \
        ${extra[@]+"${extra[@]}"} "$@"
}

if [[ "${only}" != "pretrained" ]]; then
    submit "kaist_dinopca_aug${long}_rgb,kaist_dinopca_aug${long}_ir"
fi
if [[ "${only}" != "scratch" ]]; then
    echo "[train_kaist_augreg] augpt${long}_rgb <- ${rgb_src} class_map ${rgb_map}; augpt${long}_ir <- ${ir_src} class_map ${ir_map}"
    submit "kaist_dinopca_augpt${long}_rgb" "pretrained.name=${rgb_src}" "pretrained.class_map=${rgb_map}"
    submit "kaist_dinopca_augpt${long}_ir" "pretrained.name=${ir_src}" "pretrained.class_map=${ir_map}"
fi
