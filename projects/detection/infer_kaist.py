"""Run frozen KAIST heads on the KAIST-Paired test split and save their raw detections (no scoring).

Inference only (user, 2026-12-01): the metrics are computed locally from the downloaded files. Each test
camera is decoded once per batch and encoded once by the heads' shared frozen encoder (DINOv2-Reg + PCA,
``native`` 448×560, SDPA, fp16); every head then runs on those features (``irwm.detection.inference.predict_heads``).
Default heads: ``kaist_dinopca_aug_{rgb,ir}`` (the 2026-11-30 augreg heads trained from scratch), each on both
cameras, so the in-domain and cross-modal cells come from one job. Test split: set06–set11, ``test-all-20``
(``irwm.data.kaist``). Launch with ``slurm/infer_kaist.sh`` (stages the test frames + annotations)::

    bash slurm/infer_kaist.sh ctcomp3
    bash slurm/infer_kaist.sh ctcomp3 'heads=[kaist_dinopca_aug100_rgb,kaist_dinopca_aug100_ir]'

Writes one detections file per (head, camera), write-once (``save_detections``)::

    $IRWM_OUTPUT_ROOT/detection/detections/<encoder_tag>/<head>/<rgb|thermal>_test.json.gz

gzipped JSON: COCO results in native 640×512 px (``image_id``, ``category_id`` 1 person / 2 cyclist,
``bbox`` xywh, ``score``; up to 300 per frame, no score threshold) plus the split's image list and the
head/encoder provenance. Read it with ``irwm.detection.inference.load_detections``; score it against
``KaistSplit.load(camera, "test").to_coco_gt()``. A cross-modal file (rgb head on thermal) is scored against
the GT of the camera it ran on. ``<run_dir>/infer_kaist.json`` lists the files, their SHA-256, the GPU and timing.
"""

from __future__ import annotations

import json
import os
import sys
import time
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


def plan(heads: list[str]) -> dict:
    """Shared encoder meta + class count of ``heads``; ``ValueError`` if they are not compatible KAIST heads."""
    from irwm.detection.frozen import frozen_meta
    from irwm.detection.inference import check_same_dataset, shared_encoder_meta

    if not heads or len(set(heads)) != len(heads):
        raise ValueError(f"heads must be a non-empty list without repeats, got {heads}")
    for h in heads:
        check_same_dataset(h, "kaist")
    shared = shared_encoder_meta(heads)
    n_classes = {h: int(frozen_meta(h)["detector"]["num_classes"]) for h in heads}
    if len(set(n_classes.values())) != 1 or next(iter(n_classes.values())) not in (1, 2):
        raise ValueError(f"heads must all be 2-class (person, cyclist) or all 1-class (person): {n_classes}; "
                         "run them in separate jobs")
    return {**shared, "num_classes": next(iter(n_classes.values()))}


@hydra.main(version_base="1.3", config_path="conf", config_name="infer_kaist")
def main(cfg: DictConfig) -> None:
    from irwm.detection.inference import check_outputs_free, detections_path

    heads, cameras = list(cfg.heads), list(cfg.test_modalities)
    if not set(cameras) <= {"rgb", "thermal"} or not cameras:
        sys.exit(f"test_modalities must be a subset of [rgb, thermal], got {cameras}")
    p = plan(heads)  # fails before any data or weights are loaded
    file_split = cfg.split if cfg.max_images is None else f"{cfg.split}-first{int(cfg.max_images)}"
    paths = {h: {m: detections_path(h, m, file_split) for m in cameras} for h in heads}
    check_outputs_free([q for per in paths.values() for q in per.values()], overwrite=cfg.overwrite)
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("projects/detection/infer_kaist.py: device=cuda but CUDA is not available")

    from irwm.data.kaist import KaistSplit, kaist_paired_root, kaist_root
    from irwm.detection.detrex_adapter import select_msda
    from irwm.detection.frozen import frozen_meta, load_frozen_detector
    from irwm.detection.inference import HeadGroup, predict_heads, save_detections
    from irwm.features.encoder import frozen_encoder_from_config
    from irwm.utils.paths import output_root

    msda = select_msda(cfg.msda)
    t_start = time.perf_counter()
    merge = p["num_classes"] == 1
    group = HeadGroup(heads={h: load_frozen_detector(h, device=cfg.device) for h in heads},
                      policy=p["encoder"]["policy"], image_size=tuple(p["image_size"]),
                      encoder=frozen_encoder_from_config(p["encoder"], device=cfg.device))

    files: dict[str, dict[str, dict]] = {h: {} for h in heads}
    timing: dict[str, dict] = {}
    for m in cameras:
        split = KaistSplit.load(m, cfg.split, merge_cyclist=merge)
        if cfg.max_images is not None:
            split = split.subset([r.image_id for r in split.records[:int(cfg.max_images)]])
        pred = predict_heads({"enc": group}, split, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                             device=cfg.device, label_to_category_id=split.label_to_category_id,
                             log_every=cfg.log_every)
        timing[m] = {"encode_s": pred.encode_s["enc"], "head_s": pred.head_s, "n_images": len(pred.image_ids)}
        for h in heads:
            dets = pred.detections[h]
            sha = save_detections(paths[h][m], dets, head=h, split=split, overwrite=cfg.overwrite)
            files[h][m] = {"path": paths[h][m].relative_to(output_root()).as_posix(), "sha256": sha,
                           "n_images": len(split.records), "n_detections": len(dets)}
            print(f"[infer_kaist] {h} on {m}: {len(dets)} detections on {len(split.records)} frames -> {paths[h][m]}",
                  flush=True)

    cuda = cfg.device.startswith("cuda")
    result = {
        "dataset": "kaist", "split": cfg.split, "max_images": cfg.max_images, "merge_cyclist": merge,
        "files": files,
        "heads": {h: {k: frozen_meta(h).get(k) for k in ("modality", "head_sha256", "source_ckpt", "epoch",
                                                          "val_metrics")} for h in heads},
        "encoder": p["encoder"], "image_size": list(p["image_size"]), "msda": msda,
        "timing": {**timing, "wall_s": time.perf_counter() - t_start},
        "device": {"name": torch.cuda.get_device_name() if cuda else "cpu",
                   "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_node": os.environ.get("SLURMD_NODENAME")},
        "data_root": str(kaist_root()), "annotations_root": str(kaist_paired_root()),
        "config": OmegaConf.to_container(cfg, resolve=True), "git": git_info(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    out = Path(HydraConfig.get().runtime.output_dir) / "infer_kaist.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"[infer_kaist] {result['device']['name']}, {result['timing']['wall_s']:.0f} s -> {out}", flush=True)
    print(f"[infer_kaist] download: rsync -avR <cluster>:{output_root()}/./detection/detections/ <local IRWM_OUTPUT_ROOT>/",
          flush=True)


if __name__ == "__main__":
    main()
