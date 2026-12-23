"""Multi-step DINO-Foresight roll-outs on KAIST condition-D clips: L1 maps + detections at horizons 2 and 3.

Companion of ``wm_kaist.py`` (horizon 1, whose results are reused, not recomputed). The **target stays the
annotated KAIST-Paired frame** ``T`` of each clip (user, 2026-12-03), and the context starts ``h - 1`` steps earlier,
so every horizon is scored on the same frames with the same GT. With stride ``s`` (4 = 0.2 s):

- horizon ``h``: context = real features of ``T-(h+3)s … T-hs``; the world model forecasts ``T-(h-1)s``, the window
  slides by one (its first frame dropped, the forecast appended as the newest context frame), and so on ``h`` times::

      h2: [T-20, T-16, T-12, T-8] -> p(T-4);  [T-16, T-12, T-8, p(T-4)] -> p(T)
      h3: [T-24, T-20, T-16, T-12] -> p(T-8); [T-20, T-16, T-12, p(T-8)] -> p(T-4); [T-16, T-12, p(T-8), p(T-4)] -> p(T)

- variants at ``T``: **pred** = the last forecast; **real** = the encoder's features of ``T`` (oracle, identical for
  every horizon); **copy_last** = the last *real* frame of the context, ``T - hs``.

Intermediate forecasts are not scored (no GT there); only ``T`` is. Each needed frame (here ``T-24 … T-8`` and ``T``;
``T-4`` is only real context at horizon 1) is encoded once per clip and camera and shared by the horizons.
Clips whose extended context starts before frame 0 are skipped (11 of 1,400 for ``max(horizons) = 3``); the
remaining clips are the same for every horizon, and their ``clip_id`` is that of ``wm_kaist``'s clip set, so
horizon-1 results are compared on the same subset by selecting those ids.

Saved per camera, horizon (write-once; ``overwrite=true`` replaces)::

    $IRWM_OUTPUT_ROOT/worldmodel/kaist/<clip_set>/<wm_tag>/<encoder_tag>/rollout/
        h<h>/<camera>_l1maps.npz                       # same keys as wm_kaist's MAPS; image_ids = the 4 real
                                                       # context frames + T, [N, 5]; ref_loss of the last step
        h<h>/detections/<head>/<camera>_<variant>.json.gz
        wm_kaist_rollout.json                          # summary, provenance, GPU, timing (also in the Hydra run dir)

Launch with ``slurm/wm_kaist_rollout.sh`` (stages ``<clip_set>_back<max(h)-1>_frames.txt``)::

    bash slurm/wm_kaist_rollout.sh ctcomp3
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wm_kaist import _summary, per_clip_metrics, plan  # noqa: E402  (shared with the horizon-1 job)

load_env()

N_CTX = 4  # DINO-Foresight context length (sequence_length - 1)


def frame_layout(horizons: list[int]) -> dict:
    """Offsets (in steps before the target ``T``) of the frames each horizon reads, and the union to encode.

    ``{"ctx": {h: [h+3, …, h]}, "encode": sorted offsets incl. 0 (T), largest first, "n_back": max(h) - 1}``.
    """
    ctx = {h: list(range(h + N_CTX - 1, h - 1, -1)) for h in horizons}
    encode = sorted({o for offs in ctx.values() for o in offs} | {0}, reverse=True)
    return {"ctx": ctx, "encode": encode, "n_back": max(horizons) - 1}


class RolloutFrames(Dataset):
    """Item ``i`` → ``{"images": float32 [K, 3, H, W] (frames ``T - o·s`` for o in ``offsets``), "geometry",
    "clip_id"}`` for the ``i``-th kept clip."""

    def __init__(self, clips: list, stride: int, offsets: list[int], modality: str, policy: str, root: Path) -> None:
        from irwm.features.preprocess import Preprocess

        self.clips, self.stride, self.offsets, self.modality, self.root = clips, stride, offsets, modality, Path(root)
        self.pre = Preprocess(policy, modality)  # type: ignore[arg-type]
        self._mode = "RGB" if modality == "rgb" else "L"

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int) -> dict:
        from irwm.data.kaist_clips import frame_file_name
        from PIL import Image

        c = self.clips[i]
        xs, geom = [], None
        for o in self.offsets:
            f = c.target_frame - o * self.stride
            with Image.open(self.root / frame_file_name(c.set_name, c.video, f, self.modality)) as im:
                x, geom = self.pre(np.array(im.convert(self._mode), dtype=np.uint8))
            xs.append(x)
        return {"images": torch.stack(xs), "geometry": geom, "clip_id": c.clip_id}


def _collate(items: list[dict]) -> dict:
    return {"images": torch.stack([it["images"] for it in items]),
            "geometries": [it["geometry"] for it in items], "clip_ids": [it["clip_id"] for it in items]}


def rollout(model, ctx: torch.Tensor, steps: int, target: torch.Tensor, *, autocast: bool) -> tuple[torch.Tensor, float]:
    """Forecast ``steps`` frames autoregressively from ``ctx [B, 4, H', W', C]`` → (last forecast, its ref loss).

    Each step masks the 5th slot (``predict_next``), drops the window's oldest frame and appends the forecast.
    The masked slot holds ``target`` at the last step (so the reference loss is against ``T``) and a copy of the
    newest context frame before (its content never reaches the model; that loss is discarded).
    """
    from irwm.worldmodel.foresight import predict_next

    pred, loss = None, float("nan")
    for k in range(steps):
        slot = target if k == steps - 1 else ctx[:, -1]
        pred, loss = predict_next(model, torch.cat([ctx, slot[:, None]], 1), autocast=autocast)
        ctx = torch.cat([ctx[:, 1:], pred[:, None]], 1)
    return pred, loss


@hydra.main(version_base="1.3", config_path="conf", config_name="wm_kaist_rollout")
def main(cfg: DictConfig) -> None:
    from irwm.data.kaist_clips import KaistClipSet
    from irwm.features.encoder import encoder_tag
    from irwm.utils.paths import output_root
    from irwm.worldmodel.foresight import wm_tag

    p = plan(cfg)  # heads / variants, before any data or weights are loaded
    horizons = sorted({int(h) for h in cfg.horizons})
    if not horizons or horizons[0] < 2 or len(horizons) != len(cfg.horizons):
        raise ValueError(f"horizons must be distinct integers >= 2 (horizon 1 is wm_kaist.py), got {list(cfg.horizons)}")
    lay = frame_layout(horizons)
    clip_set = KaistClipSet.load(cfg.clip_set)
    all_clips = list(clip_set)[: None if cfg.max_clips is None else int(cfg.max_clips)]
    clips = [c for c in all_clips if c.frames_back(lay["n_back"], clip_set.stride) is not None]
    skipped = [c.clip_id for c in all_clips if c.frames_back(lay["n_back"], clip_set.stride) is None]
    if not clips:
        sys.exit("no clip has enough frames before it for these horizons")
    image_size = tuple(p["image_size"])
    run_name = clip_set.name if cfg.max_clips is None else f"{clip_set.name}-first{int(cfg.max_clips)}"
    out_dir = (output_root() / "worldmodel" / "kaist" / run_name / wm_tag(image_size)
               / encoder_tag(p["encoder"]["policy"]) / "rollout")
    maps_path = {(h, m): out_dir / f"h{h}" / f"{m}_l1maps.npz" for h in horizons for m in p["heads"]}
    det_path = {(h, hd, m, v): out_dir / f"h{h}" / "detections" / hd / f"{m}_{v}.json.gz"
                for h in horizons for m, hs in p["heads"].items() for hd in hs for v in p["variants"]}
    existing = [str(q) for q in [*maps_path.values(), *det_path.values()] if q.exists()]
    if existing and not cfg.overwrite:
        sys.exit(f"outputs exist (pass overwrite=true to replace): {existing[:4]}{' ...' if len(existing) > 4 else ''}")
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("projects/detection/wm_kaist_rollout.py: device=cuda but CUDA is not available")

    from irwm.data.kaist import KaistSplit, kaist_paired_root, kaist_root
    from irwm.detection.coco_val import to_flir_detections
    from irwm.detection.detrex_adapter import select_msda
    from irwm.detection.frozen import frozen_meta, load_frozen_detector
    from irwm.detection.inference import save_detections
    from irwm.features.encoder import frozen_encoder_from_config
    from irwm.worldmodel.foresight import load_foresight

    t_start = time.perf_counter()
    device = torch.device(cfg.device)
    msda = select_msda(cfg.msda)
    encoder = frozen_encoder_from_config(p["encoder"], device=device)
    model, wm_info = load_foresight(image_size, device=device)
    beta = wm_info["beta_smoothl1"]
    detectors = {h: load_frozen_detector(h, device=device) for hs in p["heads"].values() for h in hs}
    merge = p["num_classes"] == 1
    head_autocast = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    pos = {o: k for k, o in enumerate(lay["encode"])}  # offset -> index in the encoded stack
    print(f"[wm_kaist_rollout] {len(clips)} clips ({len(skipped)} skipped: context before frame 0), horizons "
          f"{horizons}, offsets encoded {lay['encode']}, heads {p['heads']}, load {time.perf_counter() - t_start:.0f} s",
          flush=True)

    def sync() -> float:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    tod = np.array([c.time_of_day for c in clips])
    targets_all = [c.target_image_id for c in clips]
    files: dict = {f"h{h}": {} for h in horizons}
    summary: dict = {f"h{h}": {} for h in horizons}
    timing: dict = {}
    for cam, cam_heads in p["heads"].items():
        split = KaistSplit.load(cam, "test", merge_cyclist=merge).subset(targets_all)
        loader = DataLoader(RolloutFrames(clips, clip_set.stride, lay["encode"], cam, p["encoder"]["policy"], kaist_root()),
                            batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                            pin_memory=device.type == "cuda", collate_fn=_collate)
        rows = {h: {k: [] for k in ("l1_pred", "l1_copy_last", "l1_map_pred", "l1_map_copy_last", "smoothl1_pred",
                                    "smoothl1_copy_last", "cos_pred", "cos_copy_last", "ref_loss")} for h in horizons}
        clip_ids: list[int] = []
        dets = {(h, hd, v): [] for h in horizons for hd in cam_heads for v in p["variants"]}
        t_enc = t_wm = t_det = 0.0
        t_cam = time.perf_counter()
        with torch.no_grad():
            for i, batch in enumerate(loader, 1):
                imgs = batch["images"].to(device, non_blocking=True)  # [B, K, 3, H, W]
                b, n = imgs.shape[:2]
                t0 = sync()
                feats = encoder.encode_pca(imgs.flatten(0, 1)).unflatten(0, (b, n))  # [B, K, H', W', C] fp32
                t1 = sync()
                real = feats[:, pos[0]]
                targets = [clip_set[c].target_image_id for c in batch["clip_ids"]]
                clip_ids.extend(batch["clip_ids"])
                for h in horizons:
                    ctx = feats[:, [pos[o] for o in lay["ctx"][h]]]  # oldest first
                    ta = sync()
                    pred, ref_loss = rollout(model, ctx, h, real, autocast=cfg.wm_autocast)
                    tb = sync()
                    last = ctx[:, -1]  # newest real frame, T - h·s
                    for name, x in (("pred", pred), ("copy_last", last)):
                        m = per_clip_metrics(x, real, beta)
                        rows[h][f"l1_map_{name}"].append(m["map"].cpu().numpy().astype(np.float32))
                        for k in ("l1", "smoothl1", "cos"):
                            rows[h][f"{k}_{name}"].append(m[k].cpu().numpy().astype(np.float64))
                    rows[h]["ref_loss"].append(np.full(b, ref_loss))
                    var_feats = {"real": real, "pred": pred, "copy_last": last}
                    for v in p["variants"]:
                        x = var_feats[v].permute(0, 3, 1, 2).contiguous()  # [B, C, H', W'] detector input
                        for hd in cam_heads:
                            with head_autocast:
                                out = detectors[hd](x, image_size=image_size)
                            dets[h, hd, v].extend(to_flir_detections(out, targets, batch["geometries"],
                                                                     label_to_category_id=split.label_to_category_id))
                    tc = sync()
                    t_wm, t_det = t_wm + tb - ta, t_det + tc - tb
                t_enc += t1 - t0
                if cfg.log_every and (i % cfg.log_every == 0 or i == len(loader)):
                    done, el = len(clip_ids), time.perf_counter() - t_cam
                    print(f"[wm_kaist_rollout] {cam}: {done}/{len(clips)} clips, {el:.0f} s, "
                          f"~{el / done * (len(clips) - done):.0f} s left", flush=True)

        if clip_ids != [c.clip_id for c in clips]:
            raise RuntimeError("clips came back out of order")
        for h in horizons:
            arrs = {k: np.concatenate(v) for k, v in rows[h].items()}
            path = maps_path[h, cam]
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".tmp.npz")
            ids = np.array([[c.target_image_id - o * clip_set.stride for o in lay["ctx"][h]] + [c.target_image_id]
                            for c in clips], dtype=np.int64)  # image_id is linear in the frame within a video
            np.savez_compressed(tmp, l1map_pred=arrs.pop("l1_map_pred"), l1map_copy_last=arrs.pop("l1_map_copy_last"),
                                clip_id=np.array(clip_ids, dtype=np.int64), image_ids=ids, time_of_day=tod,
                                horizon=np.int64(h), **arrs)
            tmp.replace(path)
            f = files[f"h{h}"].setdefault(cam, {"l1maps": path.relative_to(output_root()).as_posix(), "detections": {}})
            for hd in cam_heads:
                for v in p["variants"]:
                    d = dets[h, hd, v]
                    q = det_path[h, hd, cam, v]
                    sha = save_detections(q, d, head=hd, split=split, overwrite=cfg.overwrite)
                    f["detections"].setdefault(hd, {})[v] = {"path": q.relative_to(output_root()).as_posix(),
                                                             "sha256": sha, "n_detections": len(d)}
            summary[f"h{h}"][cam] = _summary(arrs, tod)
            s = summary[f"h{h}"][cam]["all"]
            print(f"[wm_kaist_rollout] {cam} h{h}: L1 pred {s['l1_pred']:.4f} vs copy-last {s['l1_copy_last']:.4f}, "
                  f"cos {s['cos_pred']:.4f} vs {s['cos_copy_last']:.4f}", flush=True)
        timing[cam] = {"encode_s": t_enc, "wm_s": t_wm, "heads_s": t_det, "wall_s": time.perf_counter() - t_cam,
                       "n_clips": len(clip_ids), "n_frames_encoded": len(clip_ids) * len(lay["encode"])}

    cuda = device.type == "cuda"
    result = {
        "dataset": "kaist", "clip_set": clip_set.name, "n_clips": len(clips), "skipped_clip_ids": skipped,
        "stride": clip_set.stride, "horizons": horizons, "context_offsets": {f"h{h}": o for h, o in lay["ctx"].items()},
        "encoded_offsets": lay["encode"], "merge_cyclist": merge, "variants": p["variants"],
        "heads": {m: hs for m, hs in p["heads"].items()},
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
    (out_dir / "wm_kaist_rollout.json").write_text(text)
    (Path(HydraConfig.get().runtime.output_dir) / "wm_kaist_rollout.json").write_text(text)
    print(f"[wm_kaist_rollout] {result['device']['name']}, {result['timing']['total_wall_s']:.0f} s -> {out_dir}",
          flush=True)
    print(f"[wm_kaist_rollout] download: rsync -avR <cluster>:{output_root()}/./worldmodel/kaist/ <local IRWM_OUTPUT_ROOT>/",
          flush=True)


if __name__ == "__main__":
    main()
