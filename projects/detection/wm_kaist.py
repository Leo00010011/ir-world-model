"""DINO-Foresight on KAIST condition-D clips: L1 error maps + detections on real and predicted features.

Clips: ``irwm.data.kaist_clips`` (default ``kaist_test_D_s4_c4f1``, 1,400 clips): 4 context frames + 1 target at
5 Hz (stride 4 of the 20 Hz video); the target is a KAIST-Paired test frame with boxes in both cameras.

Per camera, per batch of clips, the 5 frames of each clip are encoded **once** by the frozen KAIST heads' shared
encoder (DINOv2-Reg + PCA, ``native`` 448×560 → 32×40 tokens, SDPA, fp16). The same window feeds:

- **pred**: DINO-Foresight (``dinof_highres``, zero-shot, positional tables interpolated to 32×40) forecasts the
  target from the 4 context frames (``irwm.worldmodel.foresight.predict_next``; the target slot is masked);
- **real**: the encoder's features of the target frame (oracle);
- **copy_last**: the last context frame's features (naive forecast baseline; ``variants`` can drop it).

Saved per camera (write-once; ``overwrite=true`` replaces)::

    $IRWM_OUTPUT_ROOT/worldmodel/kaist/<clip_set>/<wm_tag>/<encoder_tag>/
        <camera>_l1maps.npz                       # see MAPS below
        detections/<head>/<camera>_<variant>.json.gz   # irwm.detection.inference.save_detections format
        wm_kaist.json                             # summary, provenance, GPU, timing (also in the Hydra run dir)

MAPS (``np.load``): ``l1map_pred`` / ``l1map_copy_last`` float32 ``[N, H', W']`` = mean over the 1152 PCA channels of
``|pred - real|`` / ``|copy_last - real|`` (PCA space, where DINO-Foresight's loss lives); per-clip scalars
``{l1,smoothl1,cos}_{pred,copy_last}`` ``[N]`` (SmoothL1 with the checkpoint's beta, mean token cosine),
``ref_loss [N]`` (the reference SmoothL1 of the clip's batch, a cross-check); ids
``clip_id [N]``, ``image_ids [N, 5]`` (last = target), ``time_of_day [N]``. Row ``i`` is clip ``clip_id[i]``.

Detections: every head of ``heads.<camera>`` on every ``variants`` feature map of that camera's targets, COCO
results in native 640×512 px (≤ 300 per frame, no threshold), ``image_id`` = the target frame. Score against
``KaistSplit.load(camera, "test", merge_cyclist=...).subset(clip_set.target_image_ids()).to_coco_gt()``.
Launch with ``slurm/wm_kaist.sh`` (stages the clip frames + annotations)::

    bash slurm/wm_kaist.sh ctcomp3
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from irwm.utils.paths import load_env
from irwm.utils.tracking import git_info
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

# Must run before @hydra.main resolves hydra.run.dir, which reads ${oc.env:IRWM_OUTPUT_ROOT}.
load_env()

VARIANTS = ("real", "pred", "copy_last")
CAMERAS = ("rgb", "thermal")


class ClipFrames(Dataset):
    """Clip ``i`` → ``{"images": float32 [L, 3, H, W], "geometry": target ResizeGeometry, "clip_id": i}``."""

    def __init__(self, clip_set, modality: str, policy: str, root: Path) -> None:
        from irwm.features.preprocess import Preprocess

        self.clip_set, self.modality, self.root = clip_set, modality, Path(root)
        self.pre = Preprocess(policy, modality)  # type: ignore[arg-type]
        self._mode = "RGB" if modality == "rgb" else "L"

    def __len__(self) -> int:
        return len(self.clip_set)

    def __getitem__(self, i: int) -> dict:
        from PIL import Image

        clip = self.clip_set[i]
        xs, geom = [], None
        for k in range(len(clip.frames)):
            with Image.open(self.root / clip.file_name(k, self.modality)) as im:
                x, geom = self.pre(np.array(im.convert(self._mode), dtype=np.uint8))
            xs.append(x)
        return {"images": torch.stack(xs), "geometry": geom, "clip_id": clip.clip_id}


def _collate(items: list[dict]) -> dict:
    return {"images": torch.stack([it["images"] for it in items]),
            "geometries": [it["geometry"] for it in items], "clip_ids": [it["clip_id"] for it in items]}


def plan(cfg: DictConfig) -> dict:
    """Validate heads/cameras/variants before any data or weights are loaded; returns the shared head meta."""
    from irwm.detection.frozen import frozen_meta
    from irwm.detection.inference import check_same_dataset, shared_encoder_meta

    heads = {m: list(v) for m, v in cfg.heads.items() if v}
    if not heads or not set(heads) <= set(CAMERAS):
        raise ValueError(f"heads must map a subset of {CAMERAS} to head lists, got {dict(cfg.heads)}")
    variants = list(cfg.variants)
    if not variants or not set(variants) <= set(VARIANTS) or len(set(variants)) != len(variants):
        raise ValueError(f"variants must be a non-empty subset of {VARIANTS}, got {variants}")
    names = sorted({h for v in heads.values() for h in v})
    for h in names:
        check_same_dataset(h, "kaist")
    shared = shared_encoder_meta(names)
    if shared["encoder"].get("kind", "dinopca") != "dinopca":
        raise ValueError("the world model reads DINOv2+PCA features: heads must use a dinopca encoder")
    n_cls = {h: int(frozen_meta(h)["detector"]["num_classes"]) for h in names}
    if len(set(n_cls.values())) != 1 or next(iter(n_cls.values())) not in (1, 2):
        raise ValueError(f"heads must all be 2-class or all 1-class: {n_cls}")
    return {**shared, "num_classes": next(iter(n_cls.values())), "heads": heads, "variants": variants}


def per_clip_metrics(x: torch.Tensor, real: torch.Tensor, beta: float) -> dict[str, torch.Tensor]:
    """``x, real [B, H', W', C]`` → L1 map ``[B, H', W']`` and per-clip L1 / SmoothL1 / mean token cosine ``[B]``."""
    diff = (x - real).abs()
    sl1 = torch.where(diff < beta, 0.5 * diff ** 2 / beta, diff - 0.5 * beta)
    return {"map": diff.mean(-1), "l1": diff.mean((1, 2, 3)), "smoothl1": sl1.mean((1, 2, 3)),
            "cos": torch.nn.functional.cosine_similarity(x, real, dim=-1).mean((1, 2))}


def _summary(arrs: dict[str, np.ndarray], tod: np.ndarray) -> dict:
    out = {}
    for sel_name, sel in (("all", np.ones(tod.size, bool)), ("day", tod == "day"), ("night", tod == "night")):
        if not sel.any():
            continue
        out[sel_name] = {k: float(np.mean(arrs[k][sel])) for k in arrs if arrs[k].ndim == 1 and arrs[k].dtype.kind == "f"}
        out[sel_name]["n_clips"] = int(sel.sum())
    return out


@hydra.main(version_base="1.3", config_path="conf", config_name="wm_kaist")
def main(cfg: DictConfig) -> None:
    from irwm.data.kaist_clips import KaistClipSet
    from irwm.features.encoder import encoder_tag
    from irwm.utils.paths import output_root
    from irwm.worldmodel.foresight import wm_tag

    p = plan(cfg)  # fails before any data or weights are loaded
    clip_set = KaistClipSet.load(cfg.clip_set)
    if cfg.max_clips is not None:
        clip_set = type(clip_set)(clip_set.name, clip_set.stride, clip_set.clip_len, clip_set.condition,
                                  clip_set.clips[: int(cfg.max_clips)])
    image_size = tuple(p["image_size"])
    run_name = clip_set.name if cfg.max_clips is None else f"{clip_set.name}-first{int(cfg.max_clips)}"
    out_dir = (output_root() / "worldmodel" / "kaist" / run_name / wm_tag(image_size)
               / encoder_tag(p["encoder"]["policy"]))
    maps_path = {m: out_dir / f"{m}_l1maps.npz" for m in p["heads"]}
    det_path = {(h, m, v): out_dir / "detections" / h / f"{m}_{v}.json.gz"
                for m, hs in p["heads"].items() for h in hs for v in p["variants"]}
    existing = [str(q) for q in [*maps_path.values(), *det_path.values()] if q.exists()]
    if existing and not cfg.overwrite:
        sys.exit(f"outputs exist (pass overwrite=true to replace): {existing[:4]}{' ...' if len(existing) > 4 else ''}")
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("projects/detection/wm_kaist.py: device=cuda but CUDA is not available")

    from irwm.data.kaist import KaistSplit, kaist_paired_root, kaist_root
    from irwm.detection.coco_val import to_flir_detections
    from irwm.detection.detrex_adapter import select_msda
    from irwm.detection.frozen import frozen_meta, load_frozen_detector
    from irwm.detection.inference import save_detections
    from irwm.features.encoder import frozen_encoder_from_config
    from irwm.worldmodel.foresight import load_foresight, predict_next

    t_start = time.perf_counter()
    device = torch.device(cfg.device)
    msda = select_msda(cfg.msda)
    encoder = frozen_encoder_from_config(p["encoder"], device=device)
    model, wm_info = load_foresight(image_size, device=device)
    beta = wm_info["beta_smoothl1"]
    detectors = {h: load_frozen_detector(h, device=device) for hs in p["heads"].values() for h in hs}
    merge = p["num_classes"] == 1
    head_autocast = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    print(f"[wm_kaist] {len(clip_set)} clips, heads {p['heads']}, variants {p['variants']}, "
          f"wm grid {wm_info['grid']}, load {time.perf_counter() - t_start:.0f} s", flush=True)

    def sync() -> float:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    files: dict = {}
    summary: dict = {}
    timing: dict = {}
    for cam, cam_heads in p["heads"].items():
        split = KaistSplit.load(cam, "test", merge_cyclist=merge).subset(clip_set.target_image_ids())
        loader = DataLoader(ClipFrames(clip_set, cam, p["encoder"]["policy"], kaist_root()), batch_size=cfg.batch_size,
                            shuffle=False, num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                            collate_fn=_collate)
        rows: dict[str, list] = {k: [] for k in ("l1_pred", "l1_copy_last", "l1_map_pred", "l1_map_copy_last",
                                                 "smoothl1_pred", "smoothl1_copy_last", "cos_pred", "cos_copy_last",
                                                 "ref_loss")}
        clip_ids: list[int] = []
        dets = {(h, v): [] for h in cam_heads for v in p["variants"]}
        t_enc = t_wm = t_det = 0.0
        t_cam = time.perf_counter()
        with torch.no_grad():
            for i, batch in enumerate(loader, 1):
                imgs = batch["images"].to(device, non_blocking=True)  # [B, 5, 3, H, W]
                b, n = imgs.shape[:2]
                t0 = sync()
                win = encoder.encode_pca(imgs.flatten(0, 1)).unflatten(0, (b, n))  # [B, 5, H', W', C] fp32
                t1 = sync()
                pred, ref_loss = predict_next(model, win, autocast=cfg.wm_autocast)
                t2 = sync()
                real, last = win[:, -1], win[:, -2]
                for name, x in (("pred", pred), ("copy_last", last)):
                    m = per_clip_metrics(x, real, beta)
                    rows[f"l1_map_{name}"].append(m["map"].cpu().numpy().astype(np.float32))
                    for k in ("l1", "smoothl1", "cos"):
                        rows[f"{k}_{name}"].append(m[k].cpu().numpy().astype(np.float64))
                rows["ref_loss"].append(np.full(b, ref_loss))
                clip_ids.extend(batch["clip_ids"])
                targets = [clip_set[c].target_image_id for c in batch["clip_ids"]]
                feats = {"real": real, "pred": pred, "copy_last": last}
                t3 = sync()
                for v in p["variants"]:
                    x = feats[v].permute(0, 3, 1, 2).contiguous()  # [B, C, H', W'] detector input
                    for h in cam_heads:
                        with head_autocast:
                            out = detectors[h](x, image_size=image_size)
                        dets[h, v].extend(to_flir_detections(out, targets, batch["geometries"],
                                                             label_to_category_id=split.label_to_category_id))
                t4 = sync()
                t_enc, t_wm, t_det = t_enc + t1 - t0, t_wm + t2 - t1, t_det + t4 - t3
                if cfg.log_every and (i % cfg.log_every == 0 or i == len(loader)):
                    done, el = len(clip_ids), time.perf_counter() - t_cam
                    print(f"[wm_kaist] {cam}: {done}/{len(clip_set)} clips, {el:.0f} s, ~{el / done * (len(clip_set) - done):.0f} s left",
                          flush=True)

        if clip_ids != [c.clip_id for c in clip_set]:
            raise RuntimeError("clips came back out of order")
        arrs = {k: np.concatenate(v) for k, v in rows.items()}
        tod = np.array([c.time_of_day for c in clip_set])
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = maps_path[cam].with_name(maps_path[cam].stem + ".tmp.npz")
        np.savez_compressed(tmp, l1map_pred=arrs.pop("l1_map_pred"), l1map_copy_last=arrs.pop("l1_map_copy_last"),
                            clip_id=np.array(clip_ids, dtype=np.int64),
                            image_ids=np.array([c.image_ids for c in clip_set], dtype=np.int64),
                            time_of_day=tod, **arrs)
        tmp.replace(maps_path[cam])
        files[cam] = {"l1maps": maps_path[cam].relative_to(output_root()).as_posix(), "detections": {}}
        for (h, v), d in dets.items():
            sha = save_detections(det_path[h, cam, v], d, head=h, split=split, overwrite=cfg.overwrite)
            files[cam]["detections"].setdefault(h, {})[v] = {
                "path": det_path[h, cam, v].relative_to(output_root()).as_posix(), "sha256": sha, "n_detections": len(d)}
        summary[cam] = _summary(arrs, tod)
        timing[cam] = {"encode_s": t_enc, "wm_s": t_wm, "heads_s": t_det, "wall_s": time.perf_counter() - t_cam,
                       "n_clips": len(clip_ids), "n_frames_encoded": len(clip_ids) * clip_set.clip_len}
        s = summary[cam]["all"]
        print(f"[wm_kaist] {cam}: L1 pred {s['l1_pred']:.4f} vs copy-last {s['l1_copy_last']:.4f}, "
              f"cos {s['cos_pred']:.4f} vs {s['cos_copy_last']:.4f}, {timing[cam]['wall_s']:.0f} s -> {out_dir}", flush=True)

    cuda = device.type == "cuda"
    result = {
        "dataset": "kaist", "clip_set": clip_set.name, "n_clips": len(clip_set), "stride": clip_set.stride,
        "clip_len": clip_set.clip_len, "condition": clip_set.condition, "merge_cyclist": merge,
        "variants": p["variants"], "heads": {m: hs for m, hs in p["heads"].items()},
        "head_meta": {h: {k: frozen_meta(h).get(k) for k in ("modality", "head_sha256", "source_ckpt", "epoch")}
                      for h in detectors},
        "encoder": p["encoder"], "encoder_tag": encoder_tag(p["encoder"]["policy"]), "image_size": list(image_size),
        "world_model": {k: wm_info[k] for k in ("wm_tag", "ckpt", "ckpt_sha256", "pca_sha256", "grid", "beta_smoothl1",
                                                "args_diff", "missing_keys", "unexpected_keys", "hub_version")},
        "wm_autocast": cfg.wm_autocast, "msda": msda, "files": files, "summary": summary,
        "timing": {**timing, "total_wall_s": time.perf_counter() - t_start},
        "device": {"name": torch.cuda.get_device_name() if cuda else "cpu",
                   "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_node": os.environ.get("SLURMD_NODENAME")},
        "data_root": str(kaist_root()), "annotations_root": str(kaist_paired_root()),
        "config": OmegaConf.to_container(cfg, resolve=True), "git": git_info(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    text = json.dumps(result, indent=2)
    (out_dir / "wm_kaist.json").write_text(text)
    (Path(HydraConfig.get().runtime.output_dir) / "wm_kaist.json").write_text(text)
    print(f"[wm_kaist] {result['device']['name']}, {result['timing']['total_wall_s']:.0f} s -> {out_dir}", flush=True)
    print(f"[wm_kaist] download: rsync -avR <cluster>:{output_root()}/./worldmodel/kaist/ <local IRWM_OUTPUT_ROOT>/",
          flush=True)


if __name__ == "__main__":
    main()
