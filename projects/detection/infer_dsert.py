"""Run frozen DSERT-RoLL heads on the DSERT test split and save their raw detections (no scoring).

Inference only (user, 2026-12-14): the metrics are computed locally from the downloaded files, as for KAIST
(``infer_kaist.py``). Default heads: ``dsert_dinopca_ft2_{rgb,ir}`` (bike merged into pedestrian: 2 classes,
vehicle / pedestrian), each on its OWN camera (rgb head on left RGB, ir head on left thermal); ``cross_modal=true``
also runs every head on the other camera. Frames are the common-FOV crop resampled to 560×448 (``DsertSplit.load(
fov="common")``), so the ``native`` policy is an identity; every camera is decoded once per batch and encoded once by
the heads' shared frozen encoder (DINOv2-Reg + PCA, SDPA, fp16), then every head that runs on it reads those features
(``irwm.detection.inference.predict_heads``). Test split: ``dsert_v1`` test = the official val (58 sequences).
Launch with ``slurm/infer_dsert.sh`` (one SLURM job per head, each staging only its camera)::

    bash slurm/infer_dsert.sh ctcomp3

Writes one detections file per (head, camera), write-once (``save_detections``)::

    $IRWM_OUTPUT_ROOT/detection/detections/<encoder_tag>/<head>/<rgb|thermal>_test.json.gz

gzipped JSON: COCO results **in the common-FOV 560×448 frame px** (not native camera px; ``image_id``,
``category_id`` 1 vehicle / 2 pedestrian, ``bbox`` xywh, ``score``; up to 300 per frame, no score threshold), the
split's image list with per-image ``sequence``, ``weather``, ``light`` and ``frame_idx`` (per-condition scoring), and
the head/encoder provenance. Read it with ``irwm.detection.inference.load_detections``; score it against
``DsertSplit.load(camera, "test", merge_bike=True).to_coco_gt()``. ``<run_dir>/infer_dsert.json`` lists the files,
their SHA-256, the GPU, the SLURM job and timing.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from irwm.utils.paths import load_env
from irwm.utils.tracking import git_info

# Must run before @hydra.main resolves hydra.run.dir, which reads ${oc.env:IRWM_OUTPUT_ROOT}.
load_env()

CAMERAS = ("rgb", "thermal")


def merge_bike_for(n_classes: dict[str, int]) -> bool:
    """``True`` if every head is 2-class (vehicle, pedestrian; bike merged), ``False`` if all 3-class.

    ``ValueError`` if the heads disagree or a count is neither 2 nor 3: they need different ground truths, so
    they run in separate jobs.
    """
    counts = set(n_classes.values())
    if len(counts) != 1 or next(iter(counts)) not in (2, 3):
        raise ValueError(f"heads must all be 2-class (vehicle, pedestrian; bike merged) or all 3-class "
                         f"(vehicle, pedestrian, bike): {n_classes}; run them in separate jobs")
    return next(iter(counts)) == 2


def plan(heads: Sequence[str]) -> dict:
    """Shared encoder meta, class count and ``merge_bike`` of ``heads``; ``ValueError`` if not compatible DSERT heads."""
    from irwm.data.dsert import FRAME_SIZE
    from irwm.detection.frozen import frozen_meta
    from irwm.detection.inference import check_same_dataset, shared_encoder_meta

    heads = list(heads)
    if not heads or len(set(heads)) != len(heads):
        raise ValueError(f"heads must be a non-empty list without repeats, got {heads}")
    for h in heads:
        check_same_dataset(h, "dsert")
    shared = shared_encoder_meta(heads)
    if shared["encoder"].get("policy") != "native" or tuple(shared["image_size"]) != (FRAME_SIZE[1], FRAME_SIZE[0]):
        raise ValueError(f"DSERT heads read the common-FOV {FRAME_SIZE[0]}x{FRAME_SIZE[1]} frame at policy 'native', "
                         f"got policy {shared['encoder'].get('policy')!r}, image_size {list(shared['image_size'])}")
    n_classes = {h: int(frozen_meta(h)["detector"]["num_classes"]) for h in heads}
    merge = merge_bike_for(n_classes)
    return {**shared, "num_classes": next(iter(n_classes.values())), "merge_bike": merge}


def camera_plan(heads: Sequence[str], *, cross_modal: bool = False,
                test_modalities: Sequence[str] | None = None) -> dict[str, list[str]]:
    """``{camera: [heads run on it]}`` in ``CAMERAS`` order, cameras without heads left out.

    Default: each head on its own camera (``FROZEN_MODALITY``). ``cross_modal``: every head on both cameras.
    ``test_modalities`` (explicit list): every head on each of those cameras (overrides both).
    """
    from irwm.detection.frozen import FROZEN_MODALITY

    heads = list(heads)
    unknown = [h for h in heads if h not in FROZEN_MODALITY]
    if unknown:
        raise ValueError(f"unknown frozen heads: {unknown}")
    if test_modalities is not None:
        cams = list(test_modalities)
        if not cams or not set(cams) <= set(CAMERAS):
            raise ValueError(f"test_modalities must be a non-empty subset of {list(CAMERAS)}, got {cams}")
        wanted = {h: set(cams) for h in heads}
    elif cross_modal:
        wanted = {h: set(CAMERAS) for h in heads}
    else:
        wanted = {h: {FROZEN_MODALITY[h]} for h in heads}
    out = {m: [h for h in heads if m in wanted[h]] for m in CAMERAS}
    return {m: hs for m, hs in out.items() if hs}


@hydra.main(version_base="1.3", config_path="conf", config_name="infer_dsert")
def main(cfg: DictConfig) -> None:
    from irwm.detection.inference import check_outputs_free, detections_path

    heads = list(cfg.heads)
    tm = None if cfg.test_modalities is None else list(cfg.test_modalities)
    try:
        p = plan(heads)  # fails before any data or weights are loaded
        cams = camera_plan(heads, cross_modal=bool(cfg.cross_modal), test_modalities=tm)
    except ValueError as e:
        sys.exit(f"projects/detection/infer_dsert.py: {e}")
    file_split = cfg.split if cfg.max_images is None else f"{cfg.split}-first{int(cfg.max_images)}"
    paths = {m: {h: detections_path(h, m, file_split) for h in hs} for m, hs in cams.items()}
    check_outputs_free([q for per in paths.values() for q in per.values()], overwrite=cfg.overwrite)
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("projects/detection/infer_dsert.py: device=cuda but CUDA is not available")

    from irwm.data.dsert import SPLIT_SET, DsertSplit, dsert_root
    from irwm.detection.detrex_adapter import select_msda
    from irwm.detection.frozen import frozen_meta, load_frozen_detector
    from irwm.detection.inference import HeadGroup, predict_heads, save_detections
    from irwm.features.encoder import frozen_encoder_from_config
    from irwm.utils.paths import output_root

    msda = select_msda(cfg.msda)
    t_start = time.perf_counter()
    dets_by_head = {h: load_frozen_detector(h, device=cfg.device) for h in heads}
    encoder = frozen_encoder_from_config(p["encoder"], device=cfg.device)

    files: dict[str, dict[str, dict]] = {h: {} for h in heads}
    timing: dict[str, dict] = {}
    conditions: dict[str, dict] = {}
    for m, hs in cams.items():
        split = DsertSplit.load(m, cfg.split, fov="common", merge_bike=p["merge_bike"])
        if cfg.max_images is not None:
            split = split.subset([r.image_id for r in split.records[:int(cfg.max_images)]])
        group = HeadGroup(heads={h: dets_by_head[h] for h in hs}, policy=p["encoder"]["policy"],
                          image_size=tuple(p["image_size"]), encoder=encoder)
        pred = predict_heads({"enc": group}, split, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                             device=cfg.device, label_to_category_id=split.label_to_category_id,
                             log_every=cfg.log_every)
        timing[m] = {"encode_s": pred.encode_s["enc"], "head_s": pred.head_s, "n_images": len(pred.image_ids)}
        conditions[m] = {"n_sequences": len(split.sequences()),
                         "frames_per_condition": _count_conditions(split.records)}
        for h in hs:
            dets = pred.detections[h]
            sha = save_detections(paths[m][h], dets, head=h, split=split, overwrite=cfg.overwrite)
            files[h][m] = {"path": paths[m][h].relative_to(output_root()).as_posix(), "sha256": sha,
                           "n_images": len(split.records), "n_detections": len(dets)}
            print(f"[infer_dsert] {h} on {m}: {len(dets)} detections on {len(split.records)} frames -> {paths[m][h]}",
                  flush=True)

    cuda = cfg.device.startswith("cuda")
    result = {
        "dataset": "dsert", "split_set": SPLIT_SET, "split": cfg.split, "max_images": cfg.max_images,
        "fov": "common", "frame_size": [p["image_size"][1], p["image_size"][0]], "box_frame": "common-FOV frame px",
        "merge_bike": p["merge_bike"], "num_classes": p["num_classes"], "cameras": cams, "files": files,
        "conditions": conditions,
        "heads": {h: {k: frozen_meta(h).get(k) for k in ("modality", "head_sha256", "source_ckpt", "epoch",
                                                          "val_metrics")} for h in heads},
        "encoder": p["encoder"], "image_size": list(p["image_size"]), "msda": msda,
        "timing": {**timing, "wall_s": time.perf_counter() - t_start},
        "device": {"name": torch.cuda.get_device_name() if cuda else "cpu",
                   "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_node": os.environ.get("SLURMD_NODENAME")},
        "data_root": str(dsert_root()),
        "config": OmegaConf.to_container(cfg, resolve=True), "git": git_info(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    out = Path(HydraConfig.get().runtime.output_dir) / "infer_dsert.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"[infer_dsert] {result['device']['name']}, {result['timing']['wall_s']:.0f} s -> {out}", flush=True)
    print(f"[infer_dsert] download: rsync -avR <cluster>:{output_root()}/./detection/detections/ <local IRWM_OUTPUT_ROOT>/",
          flush=True)


def _count_conditions(records: Sequence) -> dict[str, int]:
    """Frames per ``"<weather>/<light>"`` (sorted keys)."""
    counts: dict[str, int] = {}
    for r in records:
        key = f"{r.weather}/{r.light}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    main()
