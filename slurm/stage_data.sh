# shellcheck shell=bash
# Copy datasets to node-local scratch and point IRWM_DATA_ROOT at the copy (R11).
# SOURCE it inside a job, after slurm/env.sh:
#   source slurm/env.sh && source slurm/stage_data.sh
# IRWM_STAGE_DATASETS picks what is copied: a space-separated list of dirs under $IRWM_DATA_ROOT.
# The default is FLIR v2 alone (unchanged behaviour). Known entries:
#   teledyne_flir_adas_v2   FLIR ADAS v2 (all splits + top-level files)
#   aligned/align           aligned FLIR v1 (F16): split lists, JPEGImages/, Annotations/*.xml;
#                           AnnotatedImages/ and Annotations/*_mask.jpg are not read, so not copied
#   kaist-cvpr15            KAIST images (2026-11-27): imageSets/ + only the frames listed in
#                           imageSets/$IRWM_STAGE_KAIST_LIST (default train-all-04.txt) for the cameras in
#                           $IRWM_STAGE_KAIST_CAMERAS (default "lwir visible"); all 37 GB are never copied
#   kaist-paired            KAIST-Paired annotations: annotations/ .txt of the same frames and cameras, or of
#                           the frames of $IRWM_STAGE_KAIST_ANN_LIST when set (e.g. images of a clip set, labels
#                           of test-all-20). Either list may be an absolute path to a file in imageSets format.
#   cmht-frames             CMHT extracted frames (2026-12-07). Source is the CACHE, not the data root:
#                           $IRWM_CACHE_ROOT/cmht/frames/<drive>/index.json + <drive>/<modality>/*.png for the
#                           modalities in $IRWM_STAGE_CMHT_MODALITIES (default "rgb thermal"). Also exports
#                           IRWM_CMHT_FRAMES_ROOT (read by irwm.data.cmht.cmht_frames_root) at the copy.
#   dsert-roll              DSERT-RoLL (2026-12-10): split/, every <Weather>/<seq>/label.pkl and the image dirs of
#                           the modalities in $IRWM_STAGE_DSERT_MODALITIES (default "rgb thermal"; rgb =
#                           rectified_crop_RGB_L ≈ 15 GB, thermal = rectified_THERMAL_L ≈ 5 GB). Read via
#                           $IRWM_DATA_ROOT/dsert-roll as usual (irwm.data.dsert.dsert_root).
# e.g. IRWM_STAGE_DATASETS="aligned/align" source slurm/stage_data.sh
#      IRWM_STAGE_DATASETS="kaist-cvpr15 kaist-paired" IRWM_STAGE_KAIST_CAMERAS=lwir source slurm/stage_data.sh
#      IRWM_STAGE_DATASETS="cmht-frames" IRWM_STAGE_CMHT_MODALITIES=thermal source slurm/stage_data.sh
#      IRWM_STAGE_DATASETS="dsert-roll" IRWM_STAGE_DSERT_MODALITIES=thermal source slurm/stage_data.sh
# Afterwards IRWM_DATA_ROOT holds ONLY the staged datasets: stage everything the job reads.
# $LOCAL_SCRATCH is wiped when the job ends: the copy is read-only input, never write results there.
# Subdirectories are copied in parallel (the shared filesystem is latency-bound on small files).

# _irwm_copy_parallel <src> <dst> <tar args...> -- <subdir>...: one tar pipe per subdir, in parallel.
_irwm_copy_parallel() {
    local src="$1" dst="$2"; shift 2
    local targs=() d pids=() rc=0
    while [[ "$1" != "--" ]]; do targs+=("$1"); shift; done
    shift
    for d in "$@"; do
        ( tar -C "${src}" "${targs[@]}" -cf - "${d}" | tar -C "${dst}" -xf - ) &
        pids+=($!)
    done
    for d in "${pids[@]}"; do wait "${d}" || rc=1; done
    return "${rc}"
}

# _irwm_kaist_files <prefix> <ext> [list]: relative paths "<prefix>/setXX/VYYY/<cam>/I#####.<ext>" of every
# frame in the KAIST list (CRLF line endings are stripped), for each staged camera, one per line. [list] defaults
# to $IRWM_STAGE_KAIST_LIST (default train-all-04.txt): a name in kaist-cvpr15/imageSets/ or an absolute path.
_irwm_kaist_files() {
    local list="${3:-${IRWM_STAGE_KAIST_LIST:-train-all-04.txt}}"
    [[ "${list}" == /* ]] || list="${IRWM_DATA_ROOT}/kaist-cvpr15/imageSets/${list}"
    [[ -f "${list}" ]] || { echo "[stage] KAIST list ${list} not found" >&2; return 1; }
    awk -v p="$1" -v e="$2" -v cams="${IRWM_STAGE_KAIST_CAMERAS:-lwir visible}" '
        BEGIN { n = split(cams, c, " ") }
        { gsub(/\r/, "") } NF { split($1, f, "/"); for (i = 1; i <= n; i++) print p "/" f[1] "/" f[2] "/" c[i] "/" f[3] "." e }
    ' "${list}"
}

# _irwm_copy_listed <src> <dst> <list file>: copy the listed relative paths, one tar pipe per set, in parallel.
# Every destination directory is created first: parallel extracting tars racing to create the same parent
# directory fail with "Cannot open: No such file or directory" (seen on ctcomp3, job 5541053). Files directly
# under a top-level directory (imageSets/*.txt) form one part, not one part each.
_irwm_copy_listed() {
    local src="$1" dst="$2" list="$3" part pids=() rc=0 p
    local parts; parts="$(mktemp -d)"
    awk -F/ 'NF > 1 { NF--; print }' OFS=/ "${list}" | sort -u | (cd "${dst}" && xargs -r mkdir -p) || return 1
    awk -v d="${parts}" '{ n = split($0, f, "/"); print > (d "/" (n > 2 ? f[2] : f[1])) }' "${list}"
    for part in "${parts}"/*; do
        ( tar -C "${src}" -cf - -T "${part}" | tar -C "${dst}" -xf - ) &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "${p}" || rc=1; done
    rm -rf "${parts}"
    return "${rc}"
}

# _irwm_cmht_parts <src>: "<drive>/<modality>" of every extracted drive (one with an index.json) and staged modality.
_irwm_cmht_parts() {
    local d m
    for m in ${IRWM_STAGE_CMHT_MODALITIES:-rgb thermal}; do
        [[ "${m}" == rgb || "${m}" == thermal ]] || { echo "[stage] bad CMHT modality '${m}' (rgb | thermal)" >&2; return 1; }
    done
    for d in "$1"/*/; do
        d="$(basename "${d}")"
        [[ -f "$1/${d}/index.json" ]] || continue
        for m in ${IRWM_STAGE_CMHT_MODALITIES:-rgb thermal}; do echo "${d}/${m}"; done
    done
}

# _irwm_dsert_dirs: the DSERT image dir name of every staged modality, one per line.
_irwm_dsert_dirs() {
    local m
    for m in ${IRWM_STAGE_DSERT_MODALITIES:-rgb thermal}; do
        case "${m}" in
            rgb) echo rectified_crop_RGB_L ;;
            thermal) echo rectified_THERMAL_L ;;
            *) echo "[stage] bad DSERT modality '${m}' (rgb | thermal)" >&2; return 1 ;;
        esac
    done
}

# _irwm_dsert_files <src>: relative paths of split/*, every label.pkl and every file of the staged image dirs.
_irwm_dsert_files() {
    local dirs d args=()
    dirs="$(_irwm_dsert_dirs)" || return 1
    for d in ${dirs}; do args+=(-o -path "./*/*/${d}/*"); done
    # find's -path wildcards also match "/", so the hf CLI's .cache/ (lock + metadata files) is pruned first.
    (cd "$1" && find . -path ./.cache -prune -o -type f \( -path './split/*' -o -path './*/*/label.pkl' "${args[@]}" \) \
        -print | sed 's|^\./||')
}

# _irwm_src <name>: where a dataset is copied from ($IRWM_DATA_ROOT/<name>; the cache for cmht-frames).
_irwm_src() {
    if [[ "$1" == cmht-frames ]]; then
        echo "${IRWM_CACHE_ROOT:?IRWM_CACHE_ROOT is not set (source slurm/env.sh first)}/cmht/frames"
    else
        echo "${IRWM_DATA_ROOT:?IRWM_DATA_ROOT is not set (source slurm/env.sh first)}/$1"
    fi
}

# _irwm_stage_one <name> <src> <dst>: copy one dataset; prints the expected file count on stdout.
_irwm_stage_one() {
    local name="$1" src="$2" dst="$3" d subdirs=()
    case "${name}" in
        teledyne_flir_adas_v2)
            mkdir -p "${dst}/FLIR_ADAS_v2"
            # Top-level files (README, rgb_to_thermal_vid_map.json, ...), then the split dirs.
            find "${src}" -maxdepth 1 -type f -exec cp -p {} "${dst}/" \; >&2
            for d in "${src}"/FLIR_ADAS_v2/*/; do subdirs+=("$(basename "${d}")"); done
            _irwm_copy_parallel "${src}/FLIR_ADAS_v2" "${dst}/FLIR_ADAS_v2" -- "${subdirs[@]}" >&2 || return 1
            find "${src}" -type f | wc -l
            ;;
        aligned/align)
            mkdir -p "${dst}"
            find "${src}" -maxdepth 1 -type f -name '*.txt' -exec cp -p {} "${dst}/" \; >&2
            _irwm_copy_parallel "${src}" "${dst}" --exclude='*_mask.jpg' -- JPEGImages Annotations >&2 || return 1
            echo $(( $(find "${src}" -maxdepth 1 -type f -name '*.txt' | wc -l)
                     + $(find "${src}/JPEGImages" -type f | wc -l)
                     + $(find "${src}/Annotations" -type f ! -name '*_mask.jpg' | wc -l) ))
            ;;
        kaist-cvpr15|kaist-paired)
            local list; list="$(mktemp)"
            mkdir -p "${dst}"
            if [[ "${name}" == kaist-cvpr15 ]]; then
                _irwm_kaist_files images jpg > "${list}" || return 1
                find "${src}/imageSets" -maxdepth 1 -type f -printf 'imageSets/%f\n' >> "${list}"
            else
                _irwm_kaist_files annotations txt "${IRWM_STAGE_KAIST_ANN_LIST:-}" > "${list}" || return 1
            fi
            _irwm_copy_listed "${src}" "${dst}" "${list}" >&2 || { rm -f "${list}"; return 1; }
            wc -l < "${list}"
            rm -f "${list}"
            ;;
        cmht-frames)
            local parts n_idx=0 n_png=0
            parts="$(_irwm_cmht_parts "${src}")" || return 1
            [[ -n "${parts}" ]] || { echo "[stage] no extracted CMHT drive under ${src}" >&2; return 1; }
            mapfile -t subdirs <<< "${parts}"
            for d in $(printf '%s\n' "${subdirs[@]}" | cut -d/ -f1 | sort -u); do
                mkdir -p "${dst}/${d}" && cp -p "${src}/${d}/index.json" "${dst}/${d}/" >&2 || return 1
                n_idx=$(( n_idx + 1 ))
            done
            _irwm_copy_parallel "${src}" "${dst}" -- "${subdirs[@]}" >&2 || return 1
            for d in "${subdirs[@]}"; do n_png=$(( n_png + $(find "${src}/${d}" -type f | wc -l) )); done
            echo $(( n_idx + n_png ))
            ;;
        dsert-roll)
            # One tar pipe per top-level dir (split/ and the 6 weathers); parents are created first (see
            # _irwm_copy_listed for the race this avoids).
            local list group pids=() rc=0 p
            list="$(mktemp)"
            _irwm_dsert_files "${src}" > "${list}" || { rm -f "${list}"; return 1; }
            mkdir -p "${dst}" && awk -F/ 'NF > 1 { NF--; print }' OFS=/ "${list}" | sort -u \
                | (cd "${dst}" && xargs -r mkdir -p) || { rm -f "${list}"; return 1; }
            for group in $(cut -d/ -f1 "${list}" | sort -u); do
                ( grep "^${group}/" "${list}" | tar -C "${src}" -cf - -T - | tar -C "${dst}" -xf - ) >&2 &
                pids+=($!)
            done
            for p in "${pids[@]}"; do wait "${p}" || rc=1; done
            wc -l < "${list}"
            rm -f "${list}"
            return "${rc}"
            ;;
        *)
            echo "[stage] unknown dataset '${name}'; known: teledyne_flir_adas_v2 aligned/align kaist-cvpr15 kaist-paired cmht-frames dsert-roll" >&2
            return 1
            ;;
    esac
}

_irwm_need_kb() {  # _irwm_need_kb <name> <src>: KB that will be copied
    case "$1" in
        aligned/align) du -sck "$2"/*.txt "$2/JPEGImages" "$2/Annotations" | tail -1 | cut -f1 ;;
        kaist-cvpr15) echo $(( $(_irwm_kaist_files images jpg | wc -l) * 250 )) ;;  # <= 250 KB per frame (37 GB / 190k)
        kaist-paired) echo $(( $(_irwm_kaist_files annotations txt "${IRWM_STAGE_KAIST_ANN_LIST:-}" | wc -l) * 4 )) ;;
        cmht-frames) (cd "$2" && du -sck $(_irwm_cmht_parts "$2") */index.json | tail -1 | cut -f1) ;;
        dsert-roll) (cd "$2" && du -sck split */*/label.pkl $(for d in $(_irwm_dsert_dirs); do echo */*/"${d}"; done) \
                     | tail -1 | cut -f1) ;;
        *) du -sk "$2" | cut -f1 ;;
    esac
}

_irwm_stage() {
    local src_root="${IRWM_DATA_ROOT:?IRWM_DATA_ROOT is not set (source slurm/env.sh first)}"
    local scratch="${LOCAL_SCRATCH:?LOCAL_SCRATCH is not set (not on a compute node?)}"
    local datasets="${IRWM_STAGE_DATASETS:-teledyne_flir_adas_v2}"
    local name src dst need_kb free_kb t0 dt n_exp n_dst

    for name in ${datasets}; do
        src="$(_irwm_src "${name}")" || return 1
        dst="${scratch}/irwm_data/${name}"
        [[ -d "${src}" ]] || { echo "[stage] ${src} does not exist" >&2; return 1; }

        need_kb="$(_irwm_need_kb "${name}" "${src}")"
        free_kb="$(df -Pk "${scratch}" | awk 'NR==2 {print $4}')"
        if (( free_kb < need_kb * 11 / 10 )); then
            echo "[stage] not enough space in ${scratch}: need ${need_kb} KB, free ${free_kb} KB" >&2
            return 1
        fi

        echo "[stage] ${src} -> ${dst} ($((need_kb / 1024)) MB)"
        t0=${SECONDS}
        n_exp="$(_irwm_stage_one "${name}" "${src}" "${dst}")" || { echo "[stage] copy failed" >&2; return 1; }

        n_dst="$(find "${dst}" -type f | wc -l)"
        if [[ "${n_exp}" != "${n_dst}" ]]; then
            echo "[stage] file count mismatch for ${name}: ${n_exp} expected, ${n_dst} copied" >&2
            return 1
        fi
        dt=$(( SECONDS - t0 ))
        echo "[stage] copied ${n_dst} files in ${dt} s ($(( need_kb / 1024 / (dt > 0 ? dt : 1) )) MB/s)"
    done

    export IRWM_DATA_ROOT_SHARED="${src_root}"
    export IRWM_DATA_ROOT="${scratch}/irwm_data"
    if [[ " ${datasets} " == *" cmht-frames "* ]]; then
        export IRWM_CMHT_FRAMES_ROOT="${scratch}/irwm_data/cmht-frames"
        echo "[stage] IRWM_CMHT_FRAMES_ROOT=${IRWM_CMHT_FRAMES_ROOT}"
    fi
    echo "[stage] IRWM_DATA_ROOT=${IRWM_DATA_ROOT} (staged: ${datasets})"
}

_irwm_stage
