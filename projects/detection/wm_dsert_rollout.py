"""DINO-Foresight roll-outs on DSERT-RoLL test clips (2026-12-14): L1 maps + detections at horizons 1, 2 and 3.

The KAIST multi-step protocol (``wm_kaist.py`` horizon 1, ``wm_kaist_rollout.py`` horizons 2-3) ported to DSERT-RoLL,
all horizons in one job. Design (user, 2026-12-14):

- **Clips**: ``irwm.data.dsert_clips`` (default ``dsert_test_s2_c4h3``, 936 clips over the 58 ``dsert_v1`` test
  sequences). DSERT is 10 Hz with every frame labelled; **stride 2** = 0.2 s per step (KAIST's 5 Hz step, inside
  DINO-Foresight's 0.118-0.235 s training range), 4 context frames, targets every 5 frames (0.5 s) with ≥ 1 visible
  box in both cameras (KAIST condition-D analogue).
- **Horizons**: every horizon forecasts the **same target** ``T``. With stride ``s``, horizon ``h`` reads the real
  features of ``T-(h+3)s … T-hs`` and rolls out autoregressively ``h`` times (``wm_kaist_rollout.rollout``)::

      h1: [T-8, T-6, T-4, T-2] -> p(T)
      h2: [T-10, T-8, T-6, T-4] -> p(T-2);  [T-8, T-6, T-4, p(T-2)] -> p(T)
      h3: [T-12, T-10, T-8, T-6] -> p(T-4); [T-10, T-8, T-6, p(T-4)] -> p(T-2); [T-8, T-6, p(T-4), p(T-2)] -> p(T)

  Variants at ``T``: **real** = encoder features of ``T`` (oracle, the same for every horizon); **pred** = the last
  forecast; **copy_last** = the newest real context frame ``T - hs``. Each of the 7 frames ``T-12 … T`` is encoded
  once per clip and camera and shared by the horizons (6 forecasts per clip).
- **Heads**: ``dsert_dinopca_ft2_rgb`` on rgb, ``dsert_dinopca_ft2_ir`` on thermal (frozen exports, cluster only):
  2-class vehicle / pedestrian with bike merged into pedestrian, so the GT split is loaded with ``merge_bike=True``.
  The flag is derived from the heads' ``num_classes`` (2 → merged, 3 → vehicle / pedestrian / bike), as KAIST's
  ``merge_cyclist``. Frames: common field of view, 560×448 (``DsertSplit`` reader) → ``native`` policy (identity)
  → frozen DINOv2-Reg + PCA (the heads' shared encoder) → 32×40 tokens, the same preprocessing as ``train_dsert.py``.
- **One camera per process** on the cluster: ``slurm/wm_dsert_rollout.sh`` submits one job per camera
  (``cameras=rgb`` / ``cameras=thermal``), each staging only its camera. A local run may list both cameras; they
  are processed one after the other with exactly the same outputs. Every file name carries the camera, so the two
  jobs never write the same file.

Saved per camera and horizon (write-once; ``overwrite=true`` replaces)::

    $IRWM_OUTPUT_ROOT/worldmodel/dsert/<clip_set>/<wm_tag>/<encoder_tag>/
        h<h>/<camera>_l1maps.npz                          # see MAPS
        h<h>/detections/<head>/<camera>_<variant>.json.gz  # irwm.detection.inference.save_detections format
        wm_dsert_rollout_<camera>.json                    # provenance, wm info, GPU, SLURM job, timing, summary per
                                                          # horizon / weather / light, git (also in the Hydra run dir)

MAPS (``np.load``), the keys of ``wm_kaist`` with ``time_of_day`` replaced by ``weather`` / ``light`` / ``sequence``:
``l1map_pred`` / ``l1map_copy_last`` float32 ``[N, H', W']`` (mean over the 1152 PCA channels of ``|x - real|``);
per-clip ``{l1,smoothl1,cos}_{pred,copy_last}`` ``[N]``; ``ref_loss [N]`` (reference SmoothL1 of the last roll-out
step of the clip's batch); ``clip_id [N]``; ``image_ids [N, 5]`` (the horizon's 4 real context frames + ``T``);
``horizon`` (scalar); ``weather`` / ``light`` / ``sequence`` ``[N]`` (str).

Detections: COCO results in common-FOV frame px (560×448, ≤ 300 per frame, no threshold), ``image_id`` = the
target. Score against ``DsertSplit.load(camera, "test", merge_bike=<num_classes == 2>)
.subset(clip_set.target_image_ids()).to_coco_gt()``. Launch::

    bash slurm/wm_dsert_rollout.sh ctcomp3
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
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from irwm.utils.paths import load_env
from irwm.utils.tracking import git_info
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wm_kaist import VARIANTS, per_clip_metrics  # noqa: E402  (shared with the KAIST jobs)
from wm_kaist_rollout import frame_layout, rollout  # noqa: E402

load_env()

CAMERAS = ("rgb", "thermal")
ROW_KEYS = ("l1_pred", "l1_copy_last", "l1_map_pred", "l1_map_copy_last", "smoothl1_pred", "smoothl1_copy_last",
            "cos_pred", "cos_copy_last", "ref_loss")


def selected_cameras(cfg: DictConfig) -> list[str]:
    """``cfg.cameras`` as a list (a bare string is one camera), validated, in config order, without repeats."""
    cams = cfg.cameras
    cams = [cams] if isinstance(cams, str) else list(cams)
    if not cams or not set(cams) <= set(CAMERAS) or len(set(cams)) != len(cams):
        raise ValueError(f"cameras must be a non-empty subset of {CAMERAS} without repeats, got {cams}")
    return cams


def check_horizons(horizons: Sequence[int]) -> list[int]:
    """Distinct integers ≥ 1, sorted."""
    hs = sorted({int(h) for h in horizons})
    if not hs or hs[0] < 1 or len(hs) != len(list(horizons)):
        raise ValueError(f"horizons must be distinct integers >= 1, got {list(horizons)}")
    return hs


def plan(cfg: DictConfig) -> dict:
    """Validate cameras / heads / variants / horizons before any data or weights are loaded.

    Returns ``{"encoder", "image_size", "precision", "num_classes", "merge_bike", "heads": {camera: [heads]},
    "variants", "horizons"}`` for the selected cameras only (the other camera's heads are never touched).
    """
    from irwm.detection.frozen import frozen_meta
    from irwm.detection.inference import check_same_dataset, shared_encoder_meta

    cams = selected_cameras(cfg)
    heads = {m: list(cfg.heads.get(m) or []) for m in cams}
    missing = [m for m, hs in heads.items() if not hs]
    if missing:
        raise ValueError(f"no heads configured for camera(s) {missing}: set heads.<camera>")
    variants = list(cfg.variants)
    if not variants or not set(variants) <= set(VARIANTS) or len(set(variants)) != len(variants):
        raise ValueError(f"variants must be a non-empty subset of {VARIANTS}, got {variants}")
    horizons = check_horizons(cfg.horizons)
    names = sorted({h for v in heads.values() for h in v})
    for h in names:
        check_same_dataset(h, "dsert")
    shared = shared_encoder_meta(names)
    if shared["encoder"].get("kind", "dinopca") != "dinopca" or shared["encoder"].get("policy") != "native":
        raise ValueError("the world model reads DINOv2+PCA features of the 560x448 common-FOV frame: heads must use "
                         "a dinopca encoder at policy 'native'")
    n_cls = {h: int(frozen_meta(h)["detector"]["num_classes"]) for h in names}
    if len(set(n_cls.values())) != 1 or next(iter(n_cls.values())) not in (2, 3):
        raise ValueError(f"heads must all be 2-class (bike merged) or all 3-class: {n_cls}")
    k = next(iter(n_cls.values()))
    return {**shared, "num_classes": k, "merge_bike": k == 2, "heads": heads, "variants": variants,
            "horizons": horizons}


def output_paths(out_dir: Path, camera: str, heads: Sequence[str], horizons: Sequence[int],
                 variants: Sequence[str]) -> dict:
    """Every file one camera writes: ``{"maps": {h: path}, "dets": {(h, head, variant): path}, "json": path}``."""
    return {"maps": {h: out_dir / f"h{h}" / f"{camera}_l1maps.npz" for h in horizons},
            "dets": {(h, hd, v): out_dir / f"h{h}" / "detections" / hd / f"{camera}_{v}.json.gz"
                     for h in horizons for hd in heads for v in variants},
            "json": out_dir / f"wm_dsert_rollout_{camera}.json"}


def run_name(clip_set_name: str, max_clips: int | None) -> str:
    """``<clip_set>`` or ``<clip_set>-first<N>`` for smoke runs."""
    return clip_set_name if max_clips is None else f"{clip_set_name}-first{int(max_clips)}"


def summarise(arrs: dict[str, np.ndarray], weather: np.ndarray, light: np.ndarray) -> dict:
    """Mean of every per-clip float array over all clips, each weather and each light (``n_clips`` per group)."""
    groups = [("all", np.ones(weather.size, bool))]
    groups += [(f"weather={w}", weather == w) for w in sorted(set(weather.tolist()))]
    groups += [(f"light={li}", light == li) for li in sorted(set(light.tolist()))]
    out = {}
    for name, sel in groups:
        if not sel.any():
            continue
        out[name] = {k: float(np.mean(v[sel])) for k, v in arrs.items() if v.ndim == 1 and v.dtype.kind == "f"}
        out[name]["n_clips"] = int(sel.sum())
    return out


class RolloutFrames(Dataset):
    """Item ``i`` → ``{"images": float32 [K, 3, H, W] (frames ``T - o·s`` for o in ``offsets``), "geometry" (of the
    target), "clip_id"}``. Pixels come from ``split.image_dataset()`` (common-FOV crop + resize to 560×448), then
    ``Preprocess(policy, camera)``, exactly as the DSERT training / validation path."""

    def __init__(self, clips: Sequence, stride: int, offsets: Sequence[int], split, policy: str) -> None:
        from irwm.features.preprocess import Preprocess

        self.clips, self.stride, self.offsets = list(clips), stride, list(offsets)
        self.images = split.image_dataset()
        self.pos = {r.image_id: k for k, r in enumerate(split.records)}
        self.pre = Preprocess(policy, split.modality)  # type: ignore[arg-type]

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int) -> dict:
        c = self.clips[i]
        xs, geom = [], None
        for o in self.offsets:
            item = self.images[self.pos[c.image_id_at(o, self.stride)]]
            x, geom = self.pre(item["image"])
            xs.append(x)
        return {"images": torch.stack(xs), "geometry": geom, "clip_id": c.clip_id}


def _collate(items: list[dict]) -> dict:
    return {"images": torch.stack([it["images"] for it in items]),
            "geometries": [it["geometry"] for it in items], "clip_ids": [it["clip_id"] for it in items]}


@hydra.main(version_base="1.3", config_path="conf", config_name="wm_dsert_rollout")
def main(cfg: DictConfig) -> None:
    from irwm.data.dsert_clips import DsertClipSet
    from irwm.features.encoder import encoder_tag
    from irwm.utils.paths import output_root
    from irwm.worldmodel.foresight import wm_tag

    p = plan(cfg)  # fails before any data or weights are loaded
    horizons = p["horizons"]
    lay = frame_layout(horizons)
    clip_set = DsertClipSet.load(cfg.clip_set)
    if max(lay["encode"]) > clip_set.clip_len - 1:
        raise ValueError(f"horizons {horizons} need {max(lay['encode'])} steps of history; clip set {clip_set.name} "
                         f"holds {clip_set.clip_len - 1} (max_horizon {clip_set.max_horizon})")
    if cfg.max_clips is not None:
        clip_set = clip_set.head(int(cfg.max_clips))
    clips = list(clip_set)
    if not clips:
        sys.exit("no clips to run")
    image_size = tuple(p["image_size"])
    out_dir = (output_root() / "worldmodel" / "dsert" / run_name(clip_set.name, cfg.max_clips) / wm_tag(image_size)
               / encoder_tag(p["encoder"]["policy"]))
    paths = {m: output_paths(out_dir, m, hs, horizons, p["variants"]) for m, hs in p["heads"].items()}
    existing = [str(q) for ps in paths.values() for q in [*ps["maps"].values(), *ps["dets"].values(), ps["json"]]
                if q.exists()]
    if existing and not cfg.overwrite:
        sys.exit(f"outputs exist (pass overwrite=true to replace): {existing[:4]}{' ...' if len(existing) > 4 else ''}")
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("projects/detection/wm_dsert_rollout.py: device=cuda but CUDA is not available")

    from irwm.data.dsert import DsertSplit, dsert_root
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
    head_autocast = (torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda"
                     else torch.autocast("cpu", enabled=False))
    pos = {o: k for k, o in enumerate(lay["encode"])}  # offset -> index in the encoded stack
    t_load = time.perf_counter() - t_start
    print(f"[wm_dsert_rollout] {len(clips)} clips of {clip_set.name}, cameras {list(p['heads'])}, horizons {horizons}, "
          f"offsets encoded {lay['encode']}, heads {p['heads']}, merge_bike {p['merge_bike']}, load {t_load:.0f} s",
          flush=True)

    def sync() -> float:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    weather = np.array([c.weather for c in clips])
    light = np.array([c.light for c in clips])
    sequence = np.array([c.sequence for c in clips])
    targets_all = [c.target_image_id for c in clips]
    for cam, cam_heads in p["heads"].items():
        t_cam = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        detectors = {hd: load_frozen_detector(hd, device=device) for hd in cam_heads}
        full = DsertSplit.load(cam, "test", merge_bike=p["merge_bike"])  # context frames are looked up here
        split = full.subset(targets_all)  # GT frames of the detections files
        loader = DataLoader(RolloutFrames(clips, clip_set.stride, lay["encode"], full, p["encoder"]["policy"]),
                            batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                            pin_memory=device.type == "cuda", collate_fn=_collate)
        rows = {h: {k: [] for k in ROW_KEYS} for h in horizons}
        clip_ids: list[int] = []
        dets = {(h, hd, v): [] for h in horizons for hd in cam_heads for v in p["variants"]}
        t_enc = t_wm = t_det = 0.0
        with torch.no_grad():
            for i, batch in enumerate(loader, 1):
                imgs = batch["images"].to(device, non_blocking=True)  # [B, K, 3, H, W]
                b, n = imgs.shape[:2]
                t0 = sync()
                feats = encoder.encode_pca(imgs.flatten(0, 1)).unflatten(0, (b, n))  # [B, K, H', W', C] fp32
                t1 = sync()
                t_enc += t1 - t0
                real = feats[:, pos[0]]
                targets = [clip_set[c].target_image_id for c in batch["clip_ids"]]
                clip_ids.extend(batch["clip_ids"])
                for h in horizons:
                    ctx = feats[:, [pos[o] for o in lay["ctx"][h]]]  # [B, 4, H', W', C], oldest first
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
                if cfg.log_every and (i % cfg.log_every == 0 or i == len(loader)):
                    done, el = len(clip_ids), time.perf_counter() - t_cam
                    print(f"[wm_dsert_rollout] {cam}: {done}/{len(clips)} clips, {el:.0f} s, "
                          f"~{el / done * (len(clips) - done):.0f} s left", flush=True)

        if clip_ids != [c.clip_id for c in clips]:
            raise RuntimeError("clips came back out of order")
        files: dict = {}
        summary: dict = {}
        for h in horizons:
            arrs = {k: np.concatenate(v) for k, v in rows[h].items()}
            path = paths[cam]["maps"][h]
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".tmp.npz")
            ids = np.array([[c.image_id_at(o, clip_set.stride) for o in lay["ctx"][h]] + [c.target_image_id]
                            for c in clips], dtype=np.int64)
            np.savez_compressed(tmp, l1map_pred=arrs.pop("l1_map_pred"), l1map_copy_last=arrs.pop("l1_map_copy_last"),
                                clip_id=np.array(clip_ids, dtype=np.int64), image_ids=ids, weather=weather,
                                light=light, sequence=sequence, horizon=np.int64(h), **arrs)
            tmp.replace(path)
            f = files[f"h{h}"] = {"l1maps": path.relative_to(output_root()).as_posix(), "detections": {}}
            for hd in cam_heads:
                for v in p["variants"]:
                    d, q = dets[h, hd, v], paths[cam]["dets"][h, hd, v]
                    sha = save_detections(q, d, head=hd, split=split, overwrite=cfg.overwrite)
                    f["detections"].setdefault(hd, {})[v] = {"path": q.relative_to(output_root()).as_posix(),
                                                             "sha256": sha, "n_detections": len(d)}
            summary[f"h{h}"] = summarise(arrs, weather, light)
            s = summary[f"h{h}"]["all"]
            print(f"[wm_dsert_rollout] {cam} h{h}: L1 pred {s['l1_pred']:.4f} vs copy-last {s['l1_copy_last']:.4f}, "
                  f"cos {s['cos_pred']:.4f} vs {s['cos_copy_last']:.4f}", flush=True)

        cuda = device.type == "cuda"
        wall = time.perf_counter() - t_cam
        result = {
            "dataset": "dsert", "camera": cam, "clip_set": clip_set.name, "n_clips": len(clips),
            "split_set": clip_set.split_set, "stride": clip_set.stride, "step_s": clip_set.stride / 10,
            "horizons": horizons, "context_offsets": {f"h{h}": o for h, o in lay["ctx"].items()},
            "encoded_offsets": lay["encode"], "merge_bike": p["merge_bike"], "num_classes": p["num_classes"],
            "class_names": list(split.class_names), "variants": p["variants"], "heads": cam_heads,
            "head_meta": {hd: {k: frozen_meta(hd).get(k) for k in ("modality", "head_sha256", "source_ckpt", "epoch",
                                                                   "dataset")} for hd in cam_heads},
            "encoder": p["encoder"], "encoder_tag": encoder_tag(p["encoder"]["policy"]), "image_size": list(image_size),
            "frame_size": list(full.frame_size), "fov": full.fov,
            "world_model": {k: wm_info[k] for k in ("wm_tag", "ckpt", "ckpt_sha256", "pca_sha256", "grid",
                                                    "beta_smoothl1", "args_diff", "missing_keys", "unexpected_keys",
                                                    "hub_version")},
            "wm_autocast": cfg.wm_autocast, "msda": msda, "files": files, "summary": summary,
            "timing": {"load_s": t_load, "encode_s": t_enc, "wm_s": t_wm, "heads_s": t_det, "wall_s": wall,
                       "total_wall_s": time.perf_counter() - t_start, "n_clips": len(clip_ids),
                       "n_frames_encoded": len(clip_ids) * len(lay["encode"]),
                       "n_forecasts": len(clip_ids) * sum(horizons)},
            "device": {"name": torch.cuda.get_device_name() if cuda else "cpu",
                       "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
                       "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_node": os.environ.get("SLURMD_NODENAME")},
            "data_root": str(dsert_root()), "output_dir": out_dir.relative_to(output_root()).as_posix(),
            "config": OmegaConf.to_container(cfg, resolve=True), "git": git_info(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        text = json.dumps(result, indent=2)
        paths[cam]["json"].write_text(text)
        (Path(HydraConfig.get().runtime.output_dir) / paths[cam]["json"].name).write_text(text)
        print(f"[wm_dsert_rollout] {cam}: {result['device']['name']}, {wall:.0f} s -> {out_dir}", flush=True)
        del detectors
    print(f"[wm_dsert_rollout] download: rsync -avR <cluster>:{output_root()}/./worldmodel/dsert/ "
          "<local IRWM_OUTPUT_ROOT>/", flush=True)


if __name__ == "__main__":
    main()
