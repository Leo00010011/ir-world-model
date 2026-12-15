"""FLIR detection data for training the DINO-DETR head on features encoded on the fly.

Spec: spec/2026-10-26-detector-training-pipeline (FR2, FR3). Each item is one FLIR frame,
preprocessed for the frozen encoder (``irwm.features.preprocess.Preprocess``, ``native`` by
default), with its 6-class boxes mapped into the encoder input as xyxy pixels by the same
``ResizeGeometry`` the image went through.

- **Ignore regions are not targets** (user decision 2026-10-23, F7 plan.md "Notes for F8"):
  boxes of other FLIR classes are dropped here and never reach the model. They stay crowd GT
  in val mAP (``FlirSplit.to_coco_gt``, F2).
- **Empty frames** (no kept box after the crop mapping) are dropped from train, as detrex's
  ``filter_empty=True`` does, and kept in val.
- **Augmentation:** horizontal flip, on the preprocessed image before the encoder. KAIST heads may add
  ``augment`` (``irwm.data.augment.DetectionAugment``: photometric + scale jitter, 2026-11-30), applied
  after the flip; without it (the default) items are unchanged.

Frame selection uses metadata only (``Preprocess.geometry``), so no image is decoded in ``__init__``.

Aligned FLIR v1 (F18): ``FlirDetectionDataset`` also takes an ``irwm.data.aligned.AlignedSplit``
(duck-typed; its pixels come from ``split.image_dataset()``), and ``AlignedDetectionDataModule``
loads aligned train / aligned val (person + car, no ignore regions). FLIR v2 behaviour is unchanged.

CMHT (2026-12-07): ``CmhtDetectionDataModule`` loads the CMHT time-window splits (``irwm.data.cmht``) with
the KAIST module's negative sampling.

DSERT-RoLL (2026-12-10): ``DsertDetectionDataModule`` loads the ``dsert_v1`` splits (``irwm.data.dsert``), both
cameras cropped to their common field of view, with the same negative sampling.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from irwm.data.flir import FlirImageDataset, FlirRecord, FlirSplit, Modality
from irwm.features.preprocess import Policy, Preprocess


def _kept_boxes(pre: Preprocess, r: FlirRecord) -> tuple[np.ndarray, np.ndarray]:
    """``r``'s kept boxes as (``float32 [N, 4]`` xyxy encoder-input px, ``int64 [N]`` labels)."""
    xywh, keep = pre.geometry(r.width, r.height).apply_boxes(r.boxes)
    xywh = xywh[keep]
    xyxy = np.concatenate([xywh[:, :2], xywh[:, :2] + xywh[:, 2:]], axis=1).astype(np.float32)
    return xyxy, r.labels[keep].astype(np.int64)


class FlirDetectionDataset(Dataset):
    """Frames of one ``FlirSplit`` → ``{"image" [3, H, W], "boxes" [N, 4] xyxy px, "labels" [N], ...}``.

    Any split object with ``modality``, ``split``, ``records`` and ``by_image_id`` works; one with an
    ``image_dataset()`` method (``AlignedSplit``) supplies its own pixel reader.
    """

    def __init__(self, split: FlirSplit, *, policy: Policy = "native", flip_p: float = 0.0,
                 filter_empty: bool = False, image_ids: Sequence[int] | None = None,
                 augment: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], tuple] | None = None) -> None:
        if not 0.0 <= flip_p <= 1.0:
            raise ValueError(f"flip_p must be in [0, 1], got {flip_p}")
        self.split = split
        self.policy = policy
        self.flip_p = flip_p
        self.augment = augment  # train only; ``geometry`` then describes the un-augmented mapping
        self.preprocess = Preprocess(policy, split.modality)
        image_dataset = getattr(split, "image_dataset", None)
        # decoding + mode/size checks (F2 / F16), no transform
        self._images = image_dataset() if callable(image_dataset) else FlirImageDataset(split)
        position = {r.image_id: i for i, r in enumerate(split.records)}

        if image_ids is None:
            records = split.records
        else:
            wanted = {split.by_image_id(int(i)).image_id for i in image_ids}  # KeyError on unknown ids
            records = [r for r in split.records if r.image_id in wanted]

        self._positions: list[int] = []
        self._targets: list[tuple[np.ndarray, np.ndarray]] = []
        self.n_dropped_empty = 0
        for r in records:
            boxes, labels = _kept_boxes(self.preprocess, r)
            if filter_empty and len(boxes) == 0:
                self.n_dropped_empty += 1
                continue
            self._positions.append(position[r.image_id])
            self._targets.append((boxes, labels))

    def _selected_records(self) -> list[FlirRecord]:
        """The selected records, ascending ``image_id``."""
        return [self.split.records[p] for p in self._positions]

    def _image_ids(self) -> list[int]:
        return [self.split.records[p].image_id for p in self._positions]

    def __len__(self) -> int:
        return len(self._positions)

    def __getitem__(self, i: int) -> dict:
        item = self._images[self._positions[i]]
        image, geometry = self.preprocess(item["image"])
        boxes_np, labels_np = self._targets[i]
        boxes, labels = torch.from_numpy(boxes_np.copy()), torch.from_numpy(labels_np.copy())
        flipped = bool(self.flip_p > 0 and torch.rand(()) < self.flip_p)
        if flipped:
            width = image.shape[-1]
            image = image.flip(-1)
            boxes = torch.stack([width - boxes[:, 2], boxes[:, 1], width - boxes[:, 0], boxes[:, 3]], dim=1)
        if self.augment is not None:
            image, boxes, labels = self.augment(image, boxes, labels)
        return {"image": image, "boxes": boxes, "labels": labels, "image_id": item["image_id"],
                "geometry": geometry, "flipped": flipped}


def collate_detection(items: list[dict]) -> dict:
    """Items → ``{"images" [B, 3, H, W], "targets": [{"boxes", "labels"}], "image_ids", "geometries"}``."""
    return {
        "images": torch.stack([it["image"] for it in items]),
        "targets": [{"boxes": it["boxes"], "labels": it["labels"]} for it in items],
        "image_ids": [int(it["image_id"]) for it in items],
        "geometries": [it["geometry"] for it in items],
    }


def first_nonempty_ids(split: FlirSplit, n: int, policy: Policy = "native") -> list[int]:
    """The first ``n`` ``image_id``s (ascending) with ≥ 1 kept box after the ``policy`` mapping."""
    ids = FlirDetectionDataset(split, policy=policy, filter_empty=True)._image_ids()
    if n > len(ids):
        raise ValueError(f"asked for {n} non-empty frames, {split.modality}/{split.split} has {len(ids)}")
    return ids[:n]


class FlirDetectionDataModule(L.LightningDataModule):
    """Train (flip, empty frames dropped) and val (all frames) of one modality, plus the val COCO GT."""

    def __init__(self, *, modality: Modality, policy: Policy = "native", batch_size: int = 16,
                 num_workers: int = 0, flip_p: float = 0.5, train_image_ids: Sequence[int] | None = None,
                 val_split: Literal["val", "train"] = "val", val_image_ids: Sequence[int] | None = None) -> None:
        super().__init__()
        if val_split not in ("val", "train"):
            raise ValueError(f"val_split must be 'val' or 'train', got {val_split!r}")
        self.modality = modality
        self.policy = policy
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.flip_p = flip_p
        self.train_image_ids = None if train_image_ids is None else list(train_image_ids)
        self.val_split = val_split
        self.val_image_ids = None if val_image_ids is None else list(val_image_ids)
        self.train_set: FlirDetectionDataset | None = None
        self.val_set: FlirDetectionDataset | None = None
        self.val_gt: dict = {}

    def setup(self, stage: str | None = None) -> None:
        if self.train_set is not None:  # the entry point calls setup before Lightning does
            return
        train_split = FlirSplit.load(self.modality, "train")
        val_split = train_split if self.val_split == "train" else FlirSplit.load(self.modality, "val")
        self.train_set = FlirDetectionDataset(train_split, policy=self.policy, flip_p=self.flip_p,
                                              filter_empty=True, image_ids=self.train_image_ids)
        self.val_set = FlirDetectionDataset(val_split, policy=self.policy, flip_p=0.0,
                                            filter_empty=False, image_ids=self.val_image_ids)
        self.val_gt = FlirSplit(self.modality, val_split.split, val_split.root,
                                self.val_set._selected_records()).to_coco_gt("normalised")

    def _loader(self, dataset: FlirDetectionDataset, train: bool) -> DataLoader:
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=train, drop_last=train,
                          num_workers=self.num_workers, pin_memory=True,
                          persistent_workers=self.num_workers > 0, collate_fn=collate_detection)

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_set, train=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, train=False)


class AlignedDetectionDataModule(FlirDetectionDataModule):
    """Aligned FLIR v1 (F16/F18): aligned train (flip, empty frames dropped) and aligned val, plus its COCO GT.

    Same loaders and arguments as ``FlirDetectionDataModule``; ``val_split="train"`` with
    ``val_image_ids`` validates on train frames (smoke / overfit mode). ``root`` defaults to
    ``irwm.data.aligned.aligned_root()``; ``val_file`` defaults to the committed val-ids file. The GT
    has categories ``{1: person, 2: car}`` and no crowd.
    """

    def __init__(self, *, root=None, val_file=None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.root = root
        self.val_file = val_file

    def setup(self, stage: str | None = None) -> None:
        if self.train_set is not None:
            return
        from irwm.data.aligned import AlignedSplit

        load = dict(root=self.root, **({} if self.val_file is None else {"val_file": self.val_file}))
        train_split = AlignedSplit.load(self.modality, "train", **load)
        val_split = train_split if self.val_split == "train" else AlignedSplit.load(self.modality, "val", **load)
        self.train_set = FlirDetectionDataset(train_split, policy=self.policy, flip_p=self.flip_p,
                                              filter_empty=True, image_ids=self.train_image_ids)
        self.val_set = FlirDetectionDataset(val_split, policy=self.policy, flip_p=0.0,
                                            filter_empty=False, image_ids=self.val_image_ids)
        self.val_gt = val_split.subset(self.val_set._image_ids()).to_coco_gt("normalised")


EmptyRatio = float | Literal["all"]


class EmptyMixSampler(Sampler[int]):
    """Every positive index once per epoch, plus a fresh random draw of ``n_empty`` empty indices, shuffled.

    The draw depends only on ``(seed, epoch)``: Lightning calls ``set_epoch`` before each epoch (also after
    a resume), so a requeued run sees the same frames. Across epochs different empty frames are drawn,
    so the whole empty pool is covered over a run. ``len`` is constant: ``len(positive) + n_empty``.
    """

    def __init__(self, positive: Sequence[int], empty: Sequence[int], n_empty: int, seed: int = 0) -> None:
        if not 0 <= n_empty <= len(empty):
            raise ValueError(f"n_empty must be in [0, {len(empty)}], got {n_empty}")
        self.positive = [int(i) for i in positive]
        self.empty = [int(i) for i in empty]
        self.n_empty = int(n_empty)
        self.seed = int(seed)
        self.epoch = 0
        self._calls = 0  # iterations within this epoch (only > 0 if iterated without set_epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._calls = 0

    def __len__(self) -> int:
        return len(self.positive) + self.n_empty

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch * 1_009 + self._calls)
        self._calls += 1
        drawn = [self.empty[i] for i in torch.randperm(len(self.empty), generator=g)[: self.n_empty].tolist()]
        idx = self.positive + drawn
        return iter([idx[i] for i in torch.randperm(len(idx), generator=g).tolist()])


def n_empty_per_epoch(empty_ratio: EmptyRatio, n_positive: int, n_pool: int) -> int:
    """Empty frames drawn per epoch: ``round(empty_ratio · n_positive)`` capped at the pool, or all of it."""
    if empty_ratio == "all":
        return n_pool
    ratio = float(empty_ratio)
    if ratio < 0:
        raise ValueError(f"empty_ratio must be >= 0 or 'all', got {empty_ratio!r}")
    return min(round(ratio * n_positive), n_pool)


class KaistDetectionDataModule(FlirDetectionDataModule):
    """KAIST-Paired: train (flip, empty frames dropped), val, and a fixed train subset for train-set metrics.

    - ``train`` / ``val`` are the splits of ``irwm.data.kaist`` (whole sets, ``train-all-04`` frames),
      read from ``modality``'s own camera annotations.
    - ``val_stride`` keeps 1 frame in ``val_stride`` per val video (1 = every ``train-all-04`` frame).
    - ``train_eval_stride`` (``None`` disables it) adds a second validation dataloader: 1 in
      ``train_eval_stride`` frames per train video, never flipped, empty frames kept, the same frames
      at every validation. Its GT is ``train_eval_gt``.
    - ``occlusion_variants`` (``{name: levels}``, default ``OCCLUSION_LEVELS``) builds the extra GTs
      ``val_variants`` / ``train_eval_variants``: only person boxes at those occlusion levels are GT.
    - ``val_split="train"`` with ``val_image_ids`` validates on train frames (smoke / overfit mode).
    - ``augment`` (2026-11-30; default ``None``): a ``DetectionAugment`` applied to train items only
      (after the flip). Val and the train subset are never augmented.
    - **Frame subsets (user, 2026-11-28)** for val and the train subset: ``nonempty`` = frames with
      ≥ 1 person/cyclist box (``val_subsets``: its own GT, scored with AP) and ``empty`` = frames with
      no box at all (``val_negatives``: scored with FPPI), the same definition as the training negatives.
      Frames whose only boxes are ignore regions are in neither (they stay in the all-frames metrics).
      ``extra_eval()`` carries the train subset's.
    - ``empty_ratio`` (user, 2026-11-28; default 0.25): train frames with no box at all are negatives.
      Each epoch keeps every positive frame and draws ``round(empty_ratio · n_positive)`` empty frames
      afresh (``EmptyMixSampler``, seeded by ``seed`` and the epoch); ``"all"`` keeps every empty frame,
      ``0`` drops them all (the F8/F18 convention). Frames whose only boxes are ignore regions are never
      negatives: they are dropped, since training on them as background would teach the head to suppress
      the people / person? groups that scoring ignores.

    - ``merge_cyclist`` (user, 2026-12-01; default ``False``): cyclists are trained and scored as person
      (``KaistSplit.load(merge_cyclist=True)``), a one-class head.

    GT categories are ``{1: person, 2: cyclist}`` (``{1: person}`` when merged); ``people``, ``person?``
    and ``unpaired`` are crowd.
    """

    def __init__(self, *, root=None, paired_root=None, val_stride: int = 1, train_eval_stride: int | None = None,
                 occlusion_variants: dict[str, Sequence[int]] | None = None, empty_ratio: EmptyRatio = 0.25,
                 seed: int = 0, augment: Callable | None = None, merge_cyclist: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.augment = augment
        self.merge_cyclist = bool(merge_cyclist)
        from irwm.data.kaist import OCCLUSION_LEVELS

        n_empty_per_epoch(empty_ratio, 0, 0)  # validates the value
        self.empty_ratio = empty_ratio
        self.seed = int(seed)
        self.train_sampler: EmptyMixSampler | None = None
        self.n_positive = self.n_empty_pool = self.n_ignore_only = self.n_empty_per_epoch = 0

        self.root = root
        self.paired_root = paired_root
        self.val_stride = int(val_stride)
        self.train_eval_stride = None if train_eval_stride is None else int(train_eval_stride)
        self.occlusion_variants = {k: tuple(v) for k, v in
                                   (OCCLUSION_LEVELS if occlusion_variants is None else occlusion_variants).items()}
        self.train_eval_set: FlirDetectionDataset | None = None
        self.train_eval_gt: dict = {}
        self.val_variants: dict[str, dict] = {}
        self.train_eval_variants: dict[str, dict] = {}
        self.val_subsets: dict[str, dict] = {}
        self.val_negatives: dict[str, list[int]] = {}
        self.train_eval_subsets: dict[str, dict] = {}
        self.train_eval_negatives: dict[str, list[int]] = {}

    def _gts(self, split) -> tuple[dict, dict[str, dict]]:
        return (split.to_coco_gt("normalised"),
                {name: split.to_coco_gt("normalised", occlusion=lv) for name, lv in self.occlusion_variants.items()})

    @staticmethod
    def _frame_subsets(dataset: FlirDetectionDataset, split) -> tuple[dict[str, dict], dict[str, list[int]]]:
        """``({"nonempty": {"gt", "image_ids"}}, {"empty": image_ids})`` of an evaluation dataset."""
        nonempty, empty = [], []
        for r, (boxes, _) in zip(dataset._selected_records(), dataset._targets):
            if len(boxes):
                nonempty.append(r.image_id)
            elif not len(r.ignore_boxes):
                empty.append(r.image_id)
        return ({"nonempty": {"gt": split.subset(nonempty).to_coco_gt("normalised"), "image_ids": nonempty}},
                {"empty": empty})

    def setup(self, stage: str | None = None) -> None:
        if self.train_set is not None:
            return
        from irwm.data.kaist import KaistSplit, train_eval_ids

        load = dict(root=self.root, paired_root=self.paired_root, merge_cyclist=self.merge_cyclist)
        train_split = KaistSplit.load(self.modality, "train", **load)
        if self.val_split == "train":
            val_split, val_ids = train_split, self.val_image_ids
        else:
            val_split = KaistSplit.load(self.modality, "val", **load)
            val_ids = self.val_image_ids if self.val_image_ids is not None else train_eval_ids(val_split, self.val_stride)
        self._setup_train(train_split)
        self.val_set = FlirDetectionDataset(val_split, policy=self.policy, flip_p=0.0,
                                            filter_empty=False, image_ids=val_ids)
        self.val_gt, self.val_variants = self._gts(val_split.subset(self.val_set._image_ids()))
        self.val_subsets, self.val_negatives = self._frame_subsets(self.val_set, val_split)
        if self.train_eval_stride is not None:
            ids = train_eval_ids(train_split, self.train_eval_stride)
            if self.train_image_ids is not None:  # smoke mode: score only frames that are trained on
                wanted = set(self.train_image_ids)
                ids = [i for i in ids if i in wanted] or sorted(wanted)
            self.train_eval_set = FlirDetectionDataset(train_split, policy=self.policy, flip_p=0.0,
                                                       filter_empty=False, image_ids=ids)
            self.train_eval_gt, self.train_eval_variants = self._gts(
                train_split.subset(self.train_eval_set._image_ids()))
            self.train_eval_subsets, self.train_eval_negatives = self._frame_subsets(self.train_eval_set, train_split)

    def _setup_train(self, train_split) -> None:
        """Train set over every frame, then positives / empty pool / ignore-only frames and the sampler."""
        full = FlirDetectionDataset(train_split, policy=self.policy, flip_p=self.flip_p,
                                    filter_empty=False, image_ids=self.train_image_ids)
        records = full._selected_records()
        positive, empty, ignore_only = [], [], []
        for i, (r, (boxes, _)) in enumerate(zip(records, full._targets)):
            if len(boxes):
                positive.append(i)
            elif len(r.ignore_boxes):
                ignore_only.append(i)
            else:
                empty.append(i)
        n_empty = n_empty_per_epoch(self.empty_ratio, len(positive), len(empty))
        if n_empty == 0:  # no negatives: exactly the F8/F18 dataset (empty frames filtered out)
            self.train_set = FlirDetectionDataset(train_split, policy=self.policy, flip_p=self.flip_p,
                                                  filter_empty=True, image_ids=self.train_image_ids,
                                                  augment=self.augment)
            self.train_sampler = None
        else:
            keep = sorted(positive + empty)  # drop the ignore-only frames
            self.train_set = FlirDetectionDataset(train_split, policy=self.policy, flip_p=self.flip_p,
                                                  filter_empty=False,
                                                  image_ids=[records[i].image_id for i in keep],
                                                  augment=self.augment)
            pos = set(positive)
            self.train_sampler = EmptyMixSampler([k for k, i in enumerate(keep) if i in pos],
                                                 [k for k, i in enumerate(keep) if i not in pos],
                                                 n_empty, seed=self.seed)
        self.n_positive, self.n_empty_pool, self.n_ignore_only = len(positive), len(empty), len(ignore_only)
        self.n_empty_per_epoch = n_empty

    @property
    def train_epoch_size(self) -> int:
        """Frames seen per training epoch (positives + the empty draw)."""
        return self.n_positive + self.n_empty_per_epoch

    def train_dataloader(self) -> DataLoader:
        if self.train_sampler is None:
            return self._loader(self.train_set, train=True)
        return DataLoader(self.train_set, batch_size=self.batch_size, sampler=self.train_sampler, drop_last=True,
                          num_workers=self.num_workers, pin_memory=True,
                          persistent_workers=self.num_workers > 0, collate_fn=collate_detection)

    def extra_eval(self, prefix: str = "train_eval") -> list[dict]:
        """``DetectorModule(extra_eval=...)`` for the train subset (empty if it is disabled)."""
        if self.train_eval_set is None:
            return []
        return [{"prefix": prefix, "gt": self.train_eval_gt, "variants": self.train_eval_variants,
                 "subsets": self.train_eval_subsets, "negatives": self.train_eval_negatives}]

    def val_dataloader(self) -> DataLoader | list[DataLoader]:
        val = self._loader(self.val_set, train=False)
        if self.train_eval_set is None:
            return val
        return [val, self._loader(self.train_eval_set, train=False)]


class CmhtDetectionDataModule(KaistDetectionDataModule):
    """CMHT (``irwm.data.cmht``): train (flip, negatives drawn per epoch), val, optional fixed train subset.

    Same loaders, negative sampling (``empty_ratio`` / ``EmptyMixSampler``), ``augment``, ``val_stride``,
    ``train_eval_stride`` and smoke-mode arguments as ``KaistDetectionDataModule``, on the CMHT time-window
    splits of ``modality``'s own camera labels. A labelled frame with no box is a negative; unlabelled
    frames are never used. CMHT has no occlusion levels, so there are no GT variants. ``drives`` restricts
    every split to some drives; ``split_set`` replaces the committed split document
    (``irwm.data.cmht.load_split_set``), e.g. in tests. GT categories are ``{1: car, 2: van, 3: truck}``;
    LongVehicle / Bus / Pedestrian / BicycleRider / BabyCart boxes are ignore regions (crowd), and train
    frames whose only boxes are ignore regions are dropped, as in KAIST.
    """

    def __init__(self, *, root=None, drives: Sequence[str] | None = None, split_set: dict | None = None,
                 val_stride: int = 1,
                 train_eval_stride: int | None = None, empty_ratio: EmptyRatio = 0.25, seed: int = 0,
                 augment: Callable | None = None, **kwargs) -> None:
        from irwm.data.cmht import DRIVES

        super().__init__(root=root, val_stride=val_stride, train_eval_stride=train_eval_stride,
                         occlusion_variants={}, empty_ratio=empty_ratio, seed=seed, augment=augment, **kwargs)
        self.drives = tuple(DRIVES if drives is None else drives)
        self.split_set = split_set
        unknown = set(self.drives) - set(DRIVES)
        if unknown:
            raise ValueError(f"unknown CMHT drives {sorted(unknown)}; expected a subset of {DRIVES}")

    @property
    def class_names(self) -> tuple[str, ...]:
        from irwm.data.cmht import CMHT_CLASS_NAMES

        return CMHT_CLASS_NAMES

    @property
    def label_to_category_id(self) -> dict[int, int]:
        from irwm.data.cmht import CMHT_LABEL_TO_CATEGORY_ID

        return dict(CMHT_LABEL_TO_CATEGORY_ID)

    def setup(self, stage: str | None = None) -> None:
        if self.train_set is not None:
            return
        from irwm.data.cmht import CmhtSplit, train_eval_ids

        load = dict(root=self.root, drives=self.drives, split_set=self.split_set)
        train_split = CmhtSplit.load(self.modality, "train", **load)
        if self.val_split == "train":
            val_split, val_ids = train_split, self.val_image_ids
        else:
            val_split = CmhtSplit.load(self.modality, "val", **load)
            val_ids = self.val_image_ids if self.val_image_ids is not None else train_eval_ids(val_split, self.val_stride)
        self._setup_train(train_split)
        self.val_set = FlirDetectionDataset(val_split, policy=self.policy, flip_p=0.0,
                                            filter_empty=False, image_ids=val_ids)
        self.val_gt, self.val_variants = self._gts(val_split.subset(self.val_set._image_ids()))
        self.val_subsets, self.val_negatives = self._frame_subsets(self.val_set, val_split)
        if self.train_eval_stride is not None:
            ids = train_eval_ids(train_split, self.train_eval_stride)
            if self.train_image_ids is not None:  # smoke mode: score only frames that are trained on
                wanted = set(self.train_image_ids)
                ids = [i for i in ids if i in wanted] or sorted(wanted)
            self.train_eval_set = FlirDetectionDataset(train_split, policy=self.policy, flip_p=0.0,
                                                       filter_empty=False, image_ids=ids)
            self.train_eval_gt, self.train_eval_variants = self._gts(
                train_split.subset(self.train_eval_set._image_ids()))
            self.train_eval_subsets, self.train_eval_negatives = self._frame_subsets(self.train_eval_set, train_split)


class DsertDetectionDataModule(KaistDetectionDataModule):
    """DSERT-RoLL (``irwm.data.dsert``): train (flip, negatives drawn per epoch), val, optional fixed train subset.

    Same loaders, negative sampling (``empty_ratio`` / ``EmptyMixSampler``), ``augment``, ``val_stride``,
    ``train_eval_stride`` and smoke-mode arguments as ``KaistDetectionDataModule``, on the ``dsert_v1`` splits
    (``train`` / ``val`` carved from the official train; the official val is ``test``). Each camera trains on its
    own boxes, which are the same 3D objects projected into it. ``fov="common"`` (default) crops both cameras to
    the region both see and resamples it to ``frame_size``; ``fov="full"`` keeps native frames.
    ``train_stride`` keeps 1 labelled frame in ``train_stride`` per sequence for training (10 Hz frames are near
    duplicates); 1 = every frame. ``sequences`` restricts every split. No occlusion levels.
    GT categories are ``{1: vehicle, 2: pedestrian, 3: bike}``; with ``merge_bike`` (2026-12-11) bike boxes are
    pedestrian boxes and the categories are ``{1: vehicle, 2: pedestrian}``; with ``ignore_bike`` (2026-12-15) bike
    boxes are ignore regions (KAIST's handling: no target, ignore-only frames left out of training, crowd in GT)
    and the categories are ``{1: vehicle, 2: pedestrian}``.
    """

    def __init__(self, *, root=None, fov: str = "common", frame_size: Sequence[int] | None = None,
                 split_set: dict | None = None, sequences: Sequence[str] | None = None, train_stride: int = 1,
                 val_stride: int = 1, train_eval_stride: int | None = None, empty_ratio: EmptyRatio = 0.25,
                 seed: int = 0, augment: Callable | None = None, merge_bike: bool = False,
                 ignore_bike: bool = False, **kwargs) -> None:
        from irwm.data.dsert import FRAME_SIZE

        super().__init__(root=root, val_stride=val_stride, train_eval_stride=train_eval_stride,
                         occlusion_variants={}, empty_ratio=empty_ratio, seed=seed, augment=augment, **kwargs)
        if fov not in ("common", "full"):
            raise ValueError(f"fov must be 'common' or 'full', got {fov!r}")
        if int(train_stride) < 1:
            raise ValueError(f"train_stride must be >= 1, got {train_stride}")
        self.fov = fov
        self.frame_size = tuple(FRAME_SIZE if frame_size is None else (int(v) for v in frame_size))
        self.split_set = split_set
        self.sequences = None if sequences is None else tuple(sequences)
        self.train_stride = int(train_stride)
        self.merge_bike = bool(merge_bike)
        self.ignore_bike = bool(ignore_bike)
        if self.merge_bike and self.ignore_bike:
            raise ValueError("merge_bike and ignore_bike are exclusive")

    @property
    def class_names(self) -> tuple[str, ...]:
        from irwm.data.dsert import DSERT_CLASS_NAMES, DSERT_MERGED_CLASS_NAMES

        return DSERT_MERGED_CLASS_NAMES if self.merge_bike or self.ignore_bike else DSERT_CLASS_NAMES

    @property
    def label_to_category_id(self) -> dict[int, int]:
        return {k: k + 1 for k in range(len(self.class_names))}

    def load_split(self, split: str):
        """``DsertSplit.load`` of ``split`` with this module's root, fov, frame size, split set and sequences."""
        from irwm.data.dsert import DsertSplit

        seqs = None
        if self.sequences is not None:
            doc = self.split_set
            if doc is None:
                from irwm.data.dsert import load_split_set

                doc = load_split_set()
            seqs = [s for s in self.sequences if s in set(doc["splits"][split])]
        return DsertSplit.load(self.modality, split, self.root, fov=self.fov, frame_size=self.frame_size,
                               split_set=self.split_set, sequences=seqs, merge_bike=self.merge_bike,
                               ignore_bike=self.ignore_bike)

    def setup(self, stage: str | None = None) -> None:
        if self.train_set is not None:
            return
        from irwm.data.dsert import train_eval_ids

        train_split = self.load_split("train")
        if self.val_split == "train":
            val_split, val_ids = train_split, self.val_image_ids
        else:
            val_split = self.load_split("val")
            val_ids = self.val_image_ids if self.val_image_ids is not None else train_eval_ids(val_split, self.val_stride)
        if self.train_image_ids is None and self.train_stride > 1:
            self.train_image_ids = train_eval_ids(train_split, self.train_stride)
        self._setup_train(train_split)
        self.val_set = FlirDetectionDataset(val_split, policy=self.policy, flip_p=0.0,
                                            filter_empty=False, image_ids=val_ids)
        self.val_gt, self.val_variants = self._gts(val_split.subset(self.val_set._image_ids()))
        self.val_subsets, self.val_negatives = self._frame_subsets(self.val_set, val_split)
        if self.train_eval_stride is not None:
            ids = train_eval_ids(train_split, self.train_eval_stride)
            if self.train_image_ids is not None:  # smoke mode / train_stride: score only frames trained on
                wanted = set(self.train_image_ids)
                ids = [i for i in ids if i in wanted] or sorted(wanted)
            self.train_eval_set = FlirDetectionDataset(train_split, policy=self.policy, flip_p=0.0,
                                                       filter_empty=False, image_ids=ids)
            self.train_eval_gt, self.train_eval_variants = self._gts(
                train_split.subset(self.train_eval_set._image_ids()))
            self.train_eval_subsets, self.train_eval_negatives = self._frame_subsets(self.train_eval_set, train_split)
