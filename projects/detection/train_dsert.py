"""Train one DSERT-RoLL detector (2026-12-10): ``dsert_dinopca_rgb`` (left RGB) or ``dsert_dinopca_ir`` (left thermal).

DSERT frames, both cameras cropped to their **common field of view** and resampled to 560×448 by the reader
(``irwm.data.dsert``: RGB x 259..1850 of 1920×1200, thermal x 7..474 / y 15..369 of 480×384), so the ``native``
policy is an identity → flip → frozen DINOv2-Reg + PCA (SDPA, fp16) → F7 head (vehicle, pedestrian, bike). Each
head trains on its own camera's boxes; both are projections of the same 3D LiDAR annotation, so inside the common
FOV the two cameras label the same objects in 99.6 % of frames. Every epoch uses all positive frames plus a fresh
draw of empty frames (``data.empty_ratio`` × positives, default 0.25). Splits: the committed ``dsert_v1``
(train / val carved from the official train by sequence, stratified by weather × light; test = official val,
never touched here). Recipe: ``conf/train_dsert.yaml``, the KAIST / CMHT baseline (20 epochs, lr 1e-4, ×0.1 from
epoch 15, validation every 2 epochs, flip only).

Variants: ``dsert_dinopca_aug_<rgb|ir>`` (2026-12-11) add the KAIST augreg regime (``conf/dsert_regime/augreg.yaml``).
``dsert_dinopca_aug2_<rgb|ir>`` (2026-12-11) also merge bike into pedestrian (``dsert.merge_bike``: a bike box holds
its rider, and bike has only 12 train / 3 val tracks), a 2-class head (vehicle, pedestrian) selected on their mean AP.
``dsert_dinopca_augpt2_<rgb|ir>`` are the same, with the head initialised from the FLIR v2 head of the same camera
(``pretrained.name`` ``det_rgb`` / ``det_ir``, class_map ``[2, 0]``: car → vehicle, person → pedestrian;
``irwm.detection.pretrained``), for more diverse readers. ``dsert_dinopca_ft2_<rgb|ir>`` fine-tune the same FLIR
heads conservatively: their architecture unchanged (every tensor but the class rows copied), lr 2e-5, wd 1e-4,
augmentation (``conf/dsert_regime/finetune.yaml``). ``dsert_dinopca_ft2clean_<rgb|ir>`` (2026-12-15) are ft2 trained and
selected without the snow sequences whose frames are blank in both cameras (``dsert.exclude_conditions``: every
Heavy_Snow sequence and Light_Snow + Over_Expose), with bike boxes as ignore regions instead of pedestrians
(``dsert.ignore_bike``: few tracks, and riders confused the pedestrian class). Smoke mode turns augmentation off but still loads the
pretrained head.

Each validation scores the val sequences (``val/*``) and a fixed train subset (``train_eval/*``): AP, AP50 and
per-class AP/AP50, then splits each set by frame: ``*_nonempty/*`` (AP on frames with a box) and
``*_empty/*`` (FPPI and the fraction of frames with a false positive at ``dsert.fp_thresholds``)::

    bash slurm/train_dsert.sh ctcomp3 [--smoke] [--heads dsert_dinopca_ir]
    # one head by hand (what the launcher runs):
    IRWM_STAGE_DATA=1 IRWM_STAGE_DATASETS=dsert-roll IRWM_STAGE_DSERT_MODALITIES=thermal \\
        bash slurm/submit.sh ctcomp3 projects/detection/train_dsert.py dsert=dsert_dinopca_ir cluster.timeout_min=720
    # locally:
    uv run python projects/detection/train_dsert.py dsert=dsert_dinopca_ir smoke.enabled=true

Writes ``<run_dir>/val_metrics/epoch_<NNN>.json`` per validation (``metrics`` = val, ``eval`` = every set),
then ``train_summary.json`` (or ``smoke.json``), with the GPU and GPU-hours. Checkpoints
(``best-eNNN.ckpt`` on ``val/AP``, ``last.ckpt``) in ``${paths.ckpt_root}/detection/<run_name>/``. After a
complete (non-smoke) fit, rank 0 exports the best checkpoint as ``$IRWM_CKPT_ROOT/detection/frozen/<name>/``.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
from pathlib import Path

import hydra
import lightning as L
import torch
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from omegaconf import DictConfig, OmegaConf

from irwm.utils.paths import load_env
from irwm.utils.slurm import cluster_plugins, on_slurm, resume_ckpt_path
from irwm.utils.tracking import git_info, make_wandb_logger

# Must run before @hydra.main resolves hydra.run.dir, which reads ${oc.env:IRWM_OUTPUT_ROOT}.
load_env()


class ValRecorder(Callback):
    """Keeps every scored validation (all prefixes) for the run summary."""

    def __init__(self) -> None:
        self.validations: list[dict] = []

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if trainer.sanity_checking:
            return
        metrics = {k: float(v) for k, v in trainer.callback_metrics.items()
                   if k.startswith(("val", "train_eval"))}
        self.validations.append({"epoch": trainer.current_epoch, "global_step": trainer.global_step,
                                 "metrics": metrics})


def _container(node: DictConfig | dict) -> dict:
    """A plain container of ``node``; a plain dict (e.g. the ``or {}`` default of an empty node) passes through."""
    if not OmegaConf.is_config(node):
        return dict(node)
    return OmegaConf.to_container(node, resolve=True)  # type: ignore[return-value]


def _exclude_conditions(cfg: DictConfig) -> list[dict[str, str]]:
    """``dsert.exclude_conditions``: a list of ``{weather[, light]}`` (an absent ``light`` matches every light)."""
    excl = cfg.dsert.get("exclude_conditions")
    return [] if not excl else [dict(_container(c)) for c in excl]


def _sequences(cfg: DictConfig) -> tuple[str, ...] | None:
    """The train / val sequences of the run: ``dsert.sequences`` (null = all of them), minus every sequence whose
    ``(weather, light)`` matches one of ``dsert.exclude_conditions`` (2026-12-15: blank snow sequences). The test
    split is never loaded here, so the filter does not touch it."""
    seqs = cfg.dsert.get("sequences")
    excl = _exclude_conditions(cfg)
    if not excl:
        return None if seqs is None else tuple(seqs)
    from irwm.data.dsert import load_split_set

    doc = load_split_set()
    strata = doc["strata"]
    weathers = {w for w, _ in strata.values()}
    lights = {li for _, li in strata.values()}
    for c in excl:
        if set(c) - {"weather", "light"} or "weather" not in c:
            raise ValueError(f"dsert.exclude_conditions entries are {{weather[, light]}}, got {c}")
        if c["weather"] not in weathers or ("light" in c and c["light"] not in lights):
            raise ValueError(f"dsert.exclude_conditions {c}: unknown value (weather {sorted(weathers)}, "
                             f"light {sorted(lights)})")
    pool = list(seqs) if seqs is not None else [s for sp in ("train", "val") for s in doc["splits"][sp]]

    def excluded(s: str) -> bool:
        w, li = strata[s]
        return any(c["weather"] == w and c.get("light", li) == li for c in excl)

    return tuple(s for s in pool if not excluded(s))


def dsert_class_names(cfg: DictConfig) -> tuple[str, ...]:
    """The head's classes: vehicle / pedestrian / bike, or vehicle / pedestrian with ``dsert.merge_bike`` or
    ``dsert.ignore_bike``."""
    from irwm.data.dsert import DSERT_CLASS_NAMES, DSERT_MERGED_CLASS_NAMES

    two = cfg.dsert.get("merge_bike", False) or cfg.dsert.get("ignore_bike", False)
    return DSERT_MERGED_CLASS_NAMES if two else DSERT_CLASS_NAMES


def check_config(cfg: DictConfig) -> None:
    """Fail fast on an inconsistent DSERT config (before any data or weights are loaded)."""
    from irwm.data.dsert import FRAME_SIZE
    from irwm.detection.frozen import FROZEN_DATASET, FROZEN_MODALITY
    from irwm.detection.lightning import detector_arch
    from irwm.features.preprocess import POLICY_SIZE

    if cfg.dataset != "dsert":
        raise ValueError(f"train_dsert.py trains DSERT heads, got dataset={cfg.dataset!r}")
    if FROZEN_DATASET.get(cfg.name) != "dsert":
        raise ValueError(f"{cfg.name!r} is not a DSERT head name (dsert_<backbone>_<rgb|ir>)")
    if FROZEN_MODALITY[cfg.name] != cfg.modality:
        raise ValueError(f"{cfg.name}: modality {cfg.modality!r}, expected {FROZEN_MODALITY[cfg.name]!r}")
    if cfg.dsert.get("merge_bike", False) and cfg.dsert.get("ignore_bike", False):
        raise ValueError("dsert.merge_bike and dsert.ignore_bike are exclusive")
    names = dsert_class_names(cfg)
    if cfg.detector.num_classes != len(names):
        raise ValueError(f"detector.num_classes {cfg.detector.num_classes} != {len(names)} {names} "
                         f"(dsert.merge_bike={cfg.dsert.get('merge_bike', False)}, "
                         f"dsert.ignore_bike={cfg.dsert.get('ignore_bike', False)})")
    if detector_arch(cfg.detector) != "dino" or cfg.encoder.policy != "native":
        raise ValueError(f"{cfg.name}: DSERT heads use the frozen-encoder DINO head at policy 'native'")
    if cfg.dsert.fov not in ("common", "full"):
        raise ValueError(f"dsert.fov must be 'common' or 'full', got {cfg.dsert.fov!r}")
    if cfg.dsert.fov == "common":
        h, w = POLICY_SIZE[cfg.encoder.policy]
        if tuple(cfg.dsert.frame_size) != (w, h) or (w, h) != FRAME_SIZE:
            # the common-FOV frame is resampled once, to exactly the encoder input: native is then an identity
            raise ValueError(f"dsert.frame_size {list(cfg.dsert.frame_size)} must equal the native input (W, H) "
                             f"{[w, h]}")
    if not (cfg.data.empty_ratio == "all" or (isinstance(cfg.data.empty_ratio, (int, float))
                                               and cfg.data.empty_ratio >= 0)):
        raise ValueError(f"data.empty_ratio must be a number >= 0 or 'all', got {cfg.data.empty_ratio!r}")
    for key in ("val_stride", "train_stride"):
        if int(cfg.dsert[key]) < 1:
            raise ValueError(f"dsert.{key} must be >= 1, got {cfg.dsert[key]}")
    seqs = _sequences(cfg)
    if seqs is not None and not seqs:
        raise ValueError("dsert.sequences must be null or a non-empty list")
    pre = cfg.get("pretrained") or {}
    if pre.get("name") is not None:
        if pre["name"] not in FROZEN_DATASET or FROZEN_DATASET[pre["name"]] == "dsert":
            raise ValueError(f"pretrained.name {pre['name']!r} must be a frozen head of another dataset "
                             "(e.g. det_rgb / det_ir)")
        if FROZEN_MODALITY[pre["name"]] != cfg.modality:
            raise ValueError(f"pretrained.name {pre['name']!r} is a {FROZEN_MODALITY[pre['name']]} head, "
                             f"this run is {cfg.modality}")
        if len(pre.get("class_map") or []) != len(names):
            raise ValueError(f"pretrained.class_map needs {len(names)} entries {names}, got {pre.get('class_map')}")
    aug = cfg.data.get("augment") or {}
    if aug.get("enabled"):
        from irwm.data.augment import DetectionAugment

        DetectionAugment.from_config(_container(aug), cfg.modality)  # validates the values


def fit_complete(trainer: L.Trainer) -> bool:
    """True iff ``trainer.fit`` ran to ``max_epochs`` (not interrupted, not a requeue's partial run)."""
    from lightning.pytorch.trainer.states import TrainerStatus

    max_epochs = trainer.max_epochs if trainer.max_epochs is not None else -1
    return (trainer.state.status == TrainerStatus.FINISHED and not trainer.interrupted
            and max_epochs > 0 and trainer.current_epoch >= max_epochs)


@hydra.main(version_base="1.3", config_path="conf", config_name="train_dsert")
def main(cfg: DictConfig) -> None:
    check_config(cfg)
    if not torch.cuda.is_available():
        sys.exit("projects/detection/train_dsert.py: CUDA is not available; DINO training needs a GPU "
                 "(detrex hard-codes .cuda() in denoising).")
    # Heavy imports after the checks, so a misconfigured machine fails in seconds.
    from irwm.data.augment import DetectionAugment
    from irwm.data.detection import DsertDetectionDataModule, first_nonempty_ids
    from irwm.data.dsert import SPLIT_SET, dsert_root
    from irwm.detection.detrex_adapter import select_msda
    from irwm.detection.frozen import export_frozen
    from irwm.detection.lightning import DetectorModule

    msda = select_msda(cfg.msda)
    L.seed_everything(cfg.seed, workers=True)
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    ckpt_dir = Path(cfg.paths.ckpt_root) / cfg.project / cfg.run_name  # stable across SLURM requeues
    smoke = cfg.smoke.enabled
    policy = cfg.encoder.policy
    te_stride = cfg.dsert.train_eval_stride
    seqs = _sequences(cfg)
    root = dsert_root()

    dm_kwargs = dict(modality=cfg.modality, policy=policy, batch_size=cfg.data.batch_size,
                     num_workers=cfg.data.num_workers, flip_p=cfg.data.flip_p, root=root, fov=cfg.dsert.fov,
                     frame_size=list(cfg.dsert.frame_size), sequences=seqs,
                     train_stride=cfg.dsert.train_stride, val_stride=cfg.dsert.val_stride,
                     train_eval_stride=None if te_stride is None else int(te_stride),
                     empty_ratio=cfg.data.empty_ratio, seed=cfg.seed, merge_bike=bool(cfg.dsert.merge_bike),
                     ignore_bike=bool(cfg.dsert.get("ignore_bike", False)),
                     augment=DetectionAugment.from_config(_container(cfg.data.augment), cfg.modality))
    if smoke:
        train = DsertDetectionDataModule(**dm_kwargs).load_split("train")
        ids = first_nonempty_ids(train, cfg.smoke.n_frames, policy)
        dm_kwargs.update(flip_p=0.0, augment=None, train_image_ids=ids, val_split="train", val_image_ids=ids)
    dm = DsertDetectionDataModule(**dm_kwargs)
    dm.setup("fit")
    class_names = dsert_class_names(cfg)
    assert dm.train_set.split.class_names == class_names, (dm.train_set.split.class_names, class_names)
    optim = _container(cfg.optim)
    if smoke:
        optim["lr_drop_epoch"] = None
    model = DetectorModule(detector=_container(cfg.detector), encoder=_container(cfg.encoder), optim=optim,
                           val_gt=dm.val_gt, class_names=list(class_names),
                           label_to_category_id=dm.label_to_category_id,
                           val_variants=dm.val_variants, extra_eval=dm.extra_eval(),
                           val_subsets=dm.val_subsets, val_negatives=dm.val_negatives,
                           fp_thresholds=list(cfg.dsert.fp_thresholds))
    model.metrics_dir = run_dir / "val_metrics"
    pretrained = None
    if cfg.pretrained.name is not None:  # a SLURM requeue then restores its own checkpoint over it
        from irwm.detection.pretrained import init_from_frozen
        from irwm.features.encoder import encoder_tag

        pretrained = init_from_frozen(model.detector, cfg.pretrained.name, list(cfg.pretrained.class_map),
                                      encoder_tag=encoder_tag(policy, cfg.encoder.kind))
        print(f"[train_dsert] head initialised from {cfg.pretrained.name}: {pretrained['copied']} copied, "
              f"{pretrained['class_mapped']} class-mapped, {pretrained['query_sliced']} query-sliced, "
              f"{pretrained['n_dropped']} dropped", flush=True)

    logger = make_wandb_logger(cfg, save_dir=run_dir)
    counts = {"n_train_frames": dm.train_epoch_size, "n_train_positive": dm.n_positive,
              "n_train_empty_pool": dm.n_empty_pool, "n_train_empty_per_epoch": dm.n_empty_per_epoch,
              "n_train_ignore_only_dropped": dm.n_ignore_only, "n_val_frames": len(dm.val_set),
              "n_train_eval_frames": len(dm.train_eval_set) if dm.train_eval_set is not None else 0,
              "n_train_hidden_boxes": dm.train_set.split.n_hidden,
              "n_train_outside_fov_boxes": dm.train_set.split.n_outside_fov}
    logger.log_metrics({f"data/{k}": v for k, v in counts.items()}, step=0)
    print(f"[train_dsert] {cfg.name}: data {root}, fov {cfg.dsert.fov}, {counts}", flush=True)

    trainer_kwargs = _container(cfg.trainer)
    recorder = ValRecorder()
    if smoke:
        callbacks = [ModelCheckpoint(dirpath=ckpt_dir, save_top_k=0, save_last=True), recorder]
        trainer_kwargs.update(max_steps=cfg.smoke.max_steps, max_epochs=-1, val_check_interval=cfg.smoke.eval_every,
                              check_val_every_n_epoch=None)
    else:
        best = ModelCheckpoint(dirpath=ckpt_dir, monitor="val/AP", mode="max", save_top_k=1, save_last=True,
                               filename="best-e{epoch:03d}", auto_insert_metric_name=False)
        callbacks = [best, recorder]
    trainer = L.Trainer(
        accelerator=cfg.cluster.accelerator,
        devices=cfg.cluster.devices,
        num_nodes=cfg.cluster.num_nodes,
        logger=logger,
        plugins=cluster_plugins(),
        callbacks=callbacks,
        default_root_dir=ckpt_dir,  # SLURM auto-requeue writes hpc_ckpt_*.ckpt here
        enable_progress_bar=not on_slurm(),
        **trainer_kwargs,
    )
    t0 = time.perf_counter()
    trainer.fit(model, datamodule=dm, ckpt_path=resume_ckpt_path(ckpt_dir))
    fit_s = time.perf_counter() - t0
    if not trainer.is_global_zero:
        return

    gpu = model.gpu_info or {}
    common = {"name": cfg.name, "dataset": cfg.dataset, "modality": cfg.modality, "arch": model.arch,
              "encoder_kind": cfg.encoder.get("kind"), "policy": policy, "image_size": list(model.image_size),
              "msda": msda, "class_names": list(class_names), "sequences": list(seqs) if seqs else None,
              "exclude_conditions": _exclude_conditions(cfg) or None,
              "merge_bike": bool(cfg.dsert.merge_bike), "ignore_bike": bool(cfg.dsert.get("ignore_bike", False)),
              "pretrained": pretrained,
              "split_set": SPLIT_SET, "fov": cfg.dsert.fov, "frame_size": list(cfg.dsert.frame_size),
              "train_stride": int(cfg.dsert.train_stride), **counts, "fit_wall_s": fit_s,
              "augment": _container(cfg.data.augment) if dm.augment is not None else None,
              "regularisation": {"weight_decay": float(cfg.optim.weight_decay),
                                 "detector_overrides": _container(cfg.detector.get("overrides") or {})},
              "gpu": gpu, "gpu_hours": fit_s / 3600 * max(1, int(gpu.get("world_size", 1))),
              "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30,
              "data_root": str(root), "git": git_info()}
    step_ms = model._step_ms
    common["median_step_ms"] = statistics.median(step_ms) if step_ms else None
    if smoke:
        result = {"smoke": True, "batch_size": cfg.data.batch_size, "max_steps": cfg.smoke.max_steps,
                  "global_step": trainer.global_step, "validations": recorder.validations,
                  "nonfinite_steps": int(model._nonfinite_steps), **common}
        out = run_dir / "smoke.json"
    else:
        m = re.search(r"best-e(\d+)\.ckpt$", best.best_model_path or "")
        complete = fit_complete(trainer)
        result = {"best_ckpt": best.best_model_path or None,
                  "best_val_AP": float(best.best_model_score) if best.best_model_score is not None else None,
                  "best_epoch": int(m.group(1)) if m else None, "fit_complete": complete,
                  "validations": recorder.validations, **common}
        export_error: Exception | None = None
        result["export"] = {"enabled": bool(cfg.export.enabled), "path": None, "error": None}
        if cfg.export.enabled and complete and best.best_model_path:
            try:
                result["export"]["path"] = str(export_frozen(cfg.name, Path(best.best_model_path),
                                                             overwrite=cfg.export.overwrite, dataset="dsert"))
            except Exception as e:  # recorded, then re-raised so afterok dependants do not run
                export_error = e
                result["export"]["error"] = f"{type(e).__name__}: {e}"
        elif cfg.export.enabled:
            result["export"]["error"] = ("skipped: no best checkpoint" if complete
                                         else "skipped: fit not complete (interrupted / requeued)")
        out = run_dir / "train_summary.json"
    out.write_text(json.dumps(result, indent=2))
    logger.log_metrics({"perf/gpu_hours": result["gpu_hours"]}, step=trainer.global_step)
    print(f"[train_dsert] {cfg.name} on {gpu.get('name')}: {out}", flush=True)
    if not smoke:
        print(f"[train_dsert] export: {result['export']}", flush=True)
        if export_error is not None:
            raise export_error
        if cfg.export.enabled and complete and result["export"]["path"] is None:
            sys.exit(f"[train_dsert] {cfg.name}: no frozen export ({result['export']['error']})")


if __name__ == "__main__":
    main()
