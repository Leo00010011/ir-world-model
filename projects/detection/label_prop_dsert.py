"""Box label propagation on DSERT-RoLL world-model clips (user, 2026-12-30).

Question: how much of the world-model gap is the detector's? Instead of asking a head to *find* objects in the
forecast, take boxes that are already known in one frame and *move* them to the target ``T`` by matching features
(``irwm.features.label_propagation``: mask_knn, template, flow). Same clips, horizons, encoder and roll-outs as
``wm_dsert_rollout.py`` (h = 1, 2, 3 all forecast the same labelled ``T``).

Two directions (``source``)::

    last    boxes and real features of the newest real frame T - h·s
            -> real(T): what the method can do with perfect features (ceiling)
            -> pred(T): the same with the forecast. ceiling - pred is the cost of forecasting, without a detector
            identity (box not moved) is the floor: it is also what copy-last features give
    target  boxes and real features of T itself
            -> pred(T): where the forecast puts each object; a perfect forecast does not move the box
            -> copy_last (real features of T - h·s): the same for a stale frame

Two kinds of ``seed``: ``gt`` (annotated boxes; DSERT labels every frame, tracks are linked by ``object_id``) and
``det`` (boxes the frozen head found on the source frame's real features, read from the saved roll-out detections;
no head is run here). ``det`` lists have scores and false positives, so they give an AP comparable with the head's
own AP on predicted features.

Limits: propagation needs a box to start from, so an object that appears after the source frame is never found, and
GT-seeded recall is not a detection rate. Compare variants and cameras, not this recall with a detector's.

Outputs per camera (write-once), under ``<roll-out run dir>/label_prop/``::

    <camera>_boxes.npz        one row per (clip, horizon, source, seed, box):
        clip_id, image_id (of T), horizon, source, seed, label (0 vehicle, 1 pedestrian, 2 bike), object_id (-1: det),
        score (1: gt), sequence, src_box, gt_box (the same track at T; NaN if not annotated there or det),
        box/<method>/<target>, conf/<method>/<target>     NaN where not computed
        box/<method>/self     source propagated to its own frame (first horizon only): the method's own error
    label_prop_<camera>.json  provenance, timing, "gt" and "det" score tables (irwm.eval.propagation), "head": AP of
                              the head on real / pred / copy-last features, cut to the same score and box limits

Boxes are xyxy px of the 560×448 common-FOV frame, which is also the encoder input. Launch::

    bash slurm/label_prop_dsert.sh ctcomp3
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import hydra
import numpy as np
import torch
from irwm.features.label_propagation import METHODS, PropagationConfig, normalise, propagate
from irwm.utils.paths import load_env
from irwm.utils.tracking import git_info
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wm_dsert_rollout import RolloutFrames, _collate, check_horizons, run_name, selected_cameras  # noqa: E402
from wm_kaist_rollout import frame_layout, rollout  # noqa: E402

load_env()

TARGETS = {"last": ("real", "pred"), "target": ("pred", "copy_last")}  # source -> target features
SEEDS = ("gt", "det")
CLASS_NAMES = ("vehicle", "pedestrian")  # scored; bike boxes are propagated and saved but are ignore regions in AP


def _subset(values, allowed, what: str) -> list[str]:
    v = list(values)
    if not v or not set(v) <= set(allowed) or len(set(v)) != len(v):
        raise ValueError(f"{what} must be a non-empty subset of {tuple(allowed)} without repeats, got {v}")
    return v


def xywh_to_xyxy(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, np.float32).reshape(-1, 4)
    return np.concatenate([b[:, :2], b[:, :2] + b[:, 2:]], 1)


def gt_rows(src, tgt) -> dict[str, np.ndarray]:
    """Seeds from the boxes of record ``src``; ``gt_box`` = the box of the same track in record ``tgt``."""
    at_t = {int(o): b for o, b in zip(tgt.object_ids, xywh_to_xyxy(tgt.boxes))}
    if len(at_t) != len(tgt.object_ids):
        raise ValueError(f"image {tgt.image_id}: repeated object_id")
    none = np.full(4, np.nan, np.float32)
    return {"src_box": xywh_to_xyxy(src.boxes), "label": np.asarray(src.labels, np.int64),
            "object_id": np.asarray(src.object_ids, np.int64), "score": np.ones(len(src.boxes), np.float32),
            "gt_box": np.array([at_t.get(int(o), none) for o in src.object_ids], np.float32).reshape(-1, 4)}


def cut_detections(dets: list[dict], min_score: float, max_per_image: int) -> dict[int, list[dict]]:
    """Per image, the ``max_per_image`` best detections with ``score >= min_score``."""
    by: dict[int, list[dict]] = defaultdict(list)
    for d in dets:
        if d["score"] >= min_score:
            by[int(d["image_id"])].append(d)
    return {i: sorted(v, key=lambda d: -d["score"])[:max_per_image] for i, v in by.items()}


def det_rows(dets: list[dict]) -> dict[str, np.ndarray]:
    n = len(dets)
    return {"src_box": xywh_to_xyxy(np.array([d["bbox"] for d in dets])),
            "label": np.array([d["category_id"] - 1 for d in dets], np.int64), "object_id": np.full(n, -1, np.int64),
            "score": np.array([d["score"] for d in dets], np.float32), "gt_box": np.full((n, 4), np.nan, np.float32)}


@hydra.main(version_base="1.3", config_path="conf", config_name="label_prop_dsert")
def main(cfg: DictConfig) -> None:
    from irwm.data.dsert_clips import DsertClipSet
    from irwm.detection.frozen import frozen_meta
    from irwm.detection.inference import check_same_dataset, load_detections, shared_encoder_meta
    from irwm.features.encoder import encoder_tag
    from irwm.utils.paths import output_root
    from irwm.worldmodel.foresight import wm_tag

    # ---- everything that can fail cheaply fails here, before data or weights are loaded
    cams = selected_cameras(cfg)
    horizons = check_horizons(cfg.horizons)
    sources, seeds = _subset(cfg.sources, TARGETS, "sources"), _subset(cfg.seeds, SEEDS, "seeds")
    methods = _subset(cfg.methods, METHODS, "methods")
    heads = {c: str(cfg.heads[c]) for c in cams}
    for hd in heads.values():
        check_same_dataset(hd, "dsert")
    shared = shared_encoder_meta(sorted(set(heads.values())))
    enc_cfg, image_size = shared["encoder"], tuple(shared["image_size"])
    if enc_cfg.get("kind", "dinopca") != "dinopca" or enc_cfg.get("policy") != "native":
        raise ValueError("the world model reads DINOv2+PCA features at policy 'native'")
    pcfg = PropagationConfig(**OmegaConf.to_container(cfg.propagation, resolve=True))
    lay = frame_layout(horizons)
    clip_set = DsertClipSet.load(cfg.clip_set)
    if max(lay["encode"]) > clip_set.clip_len - 1:
        raise ValueError(f"horizons {horizons} need more history than clip set {clip_set.name} holds")

    def run_dir(max_clips) -> Path:
        d = (output_root() / "worldmodel" / "dsert" / run_name(clip_set.name, max_clips) / wm_tag(image_size)
             / encoder_tag(enc_cfg["policy"]))
        return d / str(cfg.det_tag) if cfg.det_tag else d

    out_dir = run_dir(cfg.max_clips) / "label_prop"
    paths = {c: (out_dir / f"{c}_boxes.npz", out_dir / f"label_prop_{c}.json") for c in cams}
    existing = [str(p) for ps in paths.values() for p in ps if p.exists()]
    if existing and not cfg.overwrite:
        sys.exit(f"outputs exist (pass overwrite=true to replace): {existing}")

    def det_path(cam: str, h: int, variant: str) -> Path:  # the full run's lists, also for smoke runs
        return run_dir(None) / f"h{h}" / "detections" / heads[cam] / f"{cam}_{variant}.json.gz"

    if "det" in seeds:
        need = [det_path(c, h, v) for c in cams for h in horizons for v in ("real", "pred", "copy_last")]
        missing = [str(p) for p in need if not p.is_file()]
        if missing:
            sys.exit("seeds=[gt,det] needs the detections of the roll-out job (slurm/wm_dsert_rollout.sh with these "
                     f"heads), or pass seeds=[gt]. Missing: {missing[:3]}{' ...' if len(missing) > 3 else ''}")
    if cfg.max_clips is not None:
        clip_set = clip_set.head(int(cfg.max_clips))
    clips = list(clip_set)
    if not clips:
        sys.exit("no clips to run")
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("projects/detection/label_prop_dsert.py: device=cuda but CUDA is not available")

    from irwm.data.dsert import DsertSplit
    from irwm.detection.coco_val import coco_map
    from irwm.eval.propagation import score_det, summarise_gt
    from irwm.features.encoder import frozen_encoder_from_config
    from irwm.worldmodel.foresight import load_foresight

    device = torch.device(cfg.device)
    encoder = frozen_encoder_from_config(enc_cfg, device=device)
    model, wm_info = load_foresight(image_size, device=device)
    pos = {o: k for k, o in enumerate(lay["encode"])}

    for cam in cams:
        t_cam = time.perf_counter()
        full = DsertSplit.load(cam, "test")  # vehicle / pedestrian / bike
        if (full.frame_size[1], full.frame_size[0]) != image_size:
            raise ValueError(f"frame size {full.frame_size} (W, H) != encoder input {image_size} (H, W)")
        dets: dict = {}
        if "det" in seeds:
            for h in horizons:
                for v in ("real", "pred", "copy_last"):
                    dets[h, v] = cut_detections(load_detections(det_path(cam, h, v))["detections"],
                                                cfg.det_min_score, cfg.det_max_per_image)
        loader = DataLoader(RolloutFrames(clips, clip_set.stride, lay["encode"], full, enc_cfg["policy"]),
                            batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                            pin_memory=device.type == "cuda", collate_fn=_collate)
        columns = [f"{m}/{t}" for m in methods for t in ("real", "pred", "copy_last", "self")]
        rows: dict[str, list[np.ndarray]] = defaultdict(list)
        t_method = dict.fromkeys(methods, 0.0)
        done = 0
        with torch.no_grad():
            for i, batch in enumerate(loader, 1):
                imgs = batch["images"].to(device, non_blocking=True)
                b, n = imgs.shape[:2]
                feats = encoder.encode_pca(imgs.flatten(0, 1)).unflatten(0, (b, n))  # [B, K, H', W', C]
                nfeats = normalise(feats)
                preds = {h: normalise(rollout(model, feats[:, [pos[o] for o in lay["ctx"][h]]], h, feats[:, pos[0]],
                                              autocast=cfg.wm_autocast)[0]) for h in horizons}
                for k, cid in enumerate(batch["clip_ids"]):
                    clip = clip_set[cid]
                    rec_t = full.by_image_id(clip.target_image_id)
                    for h in horizons:
                        var = {"real": nfeats[k, pos[0]], "pred": preds[h][k], "copy_last": nfeats[k, pos[h]]}
                        rec_s = full.by_image_id(clip.image_id_at(h, clip_set.stride))
                        for source in sources:
                            src = var["copy_last" if source == "last" else "real"]
                            parts = []
                            if "gt" in seeds:
                                parts.append(("gt", gt_rows(rec_s if source == "last" else rec_t, rec_t)))
                            if "det" in seeds:
                                lst = dets[h, "copy_last" if source == "last" else "real"]
                                parts.append(("det", det_rows(lst.get(clip.target_image_id, []))))
                            r = {c: np.concatenate([p[c] for _, p in parts]) for c in parts[0][1]}
                            m_rows = len(r["label"])
                            if m_rows == 0:
                                continue
                            r["seed"] = np.concatenate([np.full(len(p["label"]), s) for s, p in parts])
                            for key, val in (("clip_id", cid), ("image_id", clip.target_image_id), ("horizon", h),
                                             ("source", source), ("sequence", clip.sequence)):
                                r[key] = np.full(m_rows, val)
                            boxes = torch.as_tensor(r["src_box"], device=device)
                            tgts = {t: var[t] for t in TARGETS[source]}
                            if h == horizons[0]:
                                tgts["self"] = src
                            for m in methods:
                                t0 = time.perf_counter()
                                for t in ("real", "pred", "copy_last", "self"):
                                    if t in tgts:
                                        bx, cf = propagate(m, src, tgts[t], boxes, pcfg)
                                        bx, cf = bx.cpu().numpy(), cf.cpu().numpy()
                                    else:
                                        bx = np.full((m_rows, 4), np.nan, np.float32)
                                        cf = np.full(m_rows, np.nan, np.float32)
                                    r[f"box/{m}/{t}"], r[f"conf/{m}/{t}"] = bx, cf
                                t_method[m] += time.perf_counter() - t0
                            for key, val in r.items():
                                rows[key].append(val)
                done += b
                if cfg.log_every and (i % cfg.log_every == 0 or i == len(loader)):
                    el = time.perf_counter() - t_cam
                    print(f"[label_prop] {cam}: {done}/{len(clips)} clips, {el:.0f} s, "
                          f"~{el / done * (len(clips) - done):.0f} s left", flush=True)
        if not rows:
            raise RuntimeError(f"{cam}: no box to propagate in {len(clips)} clips")
        table = {k: np.concatenate(v) for k, v in rows.items()}
        npz, js = paths[cam]
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = npz.with_name(npz.stem + ".tmp.npz")
        np.savez_compressed(tmp, **table)
        tmp.replace(npz)

        # ---- scores (the npz holds everything needed to recompute them offline)
        excluded = set(cfg.summary_exclude or [])
        keep = ~np.isin(table["sequence"], sorted(excluded))
        gt_table = summarise_gt(table, CLASS_NAMES, keep, pcfg.search_px)
        det_table, head_table = [], []
        kept_ids = [c.target_image_id for c in clips if c.sequence not in excluded]
        if "det" in seeds and kept_ids:
            gt = DsertSplit.load(cam, "test", ignore_bike=True).subset(kept_ids).to_coco_gt()
            det_table = score_det(table, gt, CLASS_NAMES, keep)
            ids = set(kept_ids)
            for (h, v), by in dets.items():
                lst = [d for i, ds in by.items() if i in ids for d in ds]
                head_table.append({"horizon": h, "variant": v, **coco_map(gt, lst, class_names=CLASS_NAMES)})
        result = {
            "dataset": "dsert", "camera": cam, "clip_set": clip_set.name, "n_clips": len(clips),
            "n_clips_scored": len(kept_ids), "n_rows": len(table["label"]), "horizons": horizons, "sources": sources,
            "seeds": seeds, "methods": methods, "columns": columns, "propagation": asdict(pcfg), "head": heads[cam],
            "head_sha256": frozen_meta(heads[cam]).get("head_sha256"), "summary_exclude": sorted(excluded),
            "scores": {"gt": gt_table, "det": det_table, "head": head_table},
            "encoder": enc_cfg, "world_model": {k: wm_info[k] for k in ("wm_tag", "ckpt", "ckpt_sha256", "pca_sha256")},
            "timing": {"wall_s": time.perf_counter() - t_cam, "propagate_s": t_method},
            "device": {"name": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                       "slurm_job_id": os.environ.get("SLURM_JOB_ID")},
            "config": OmegaConf.to_container(cfg, resolve=True), "git": git_info(),
            "created_at": datetime.now(timezone.utc).isoformat()}
        js.write_text(json.dumps(result, indent=2))
        print(f"[label_prop] {cam}, vehicle, GT boxes moved from the last real frame:", flush=True)
        for s in gt_table:
            if s["source"] == "last" and s["class"] == "vehicle" and s["subset"] == "all":
                print(f"  h{s['horizon']} {s['boxes']:<20} n={s['n']:<5} IoU {s['mean_iou']:.3f}  R50 {s['recall50']:.3f}"
                      f"  R75 {s['recall75']:.3f}  centre {s['median_centre_err_px']:.1f} px", flush=True)
        print(f"[label_prop] {cam}: {result['timing']['wall_s']:.0f} s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
