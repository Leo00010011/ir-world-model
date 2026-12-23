"""Read-only CMHT readers: extracted frames, 2D boxes, time-window splits, image dataset.

CMHT Autonomous Dataset (Zhang et al., Data in Brief 60, 2025; McMaster, Hamilton ON), Voxel51's MCAP
repackaging: 4 drives, one MCAP each, under ``$IRWM_DATA_ROOT/cmht-autonomous-driving/data/``. Each has a
FLIR A65 thermal camera (``/IR_Image``, 640×512 ``mono8``) and a Logitech Brio RGB camera (``/Camera`` on
``dusk_clear_0``, ``/Cam_Image`` on the night drives, 1280×720 ``bgr8``). The LiDAR triggers both, so both
run at ≈ 10 Hz. They are separate cameras (not pixel-aligned) and fire ≈ 25 ms apart.

**Frames are extracted once** from the MCAPs by ``irwm.data.cmht_extract`` (raw 1280×720 images read at
random out of a 58 GB file every epoch would be far too slow) to::

    $IRWM_CACHE_ROOT/cmht/frames/<drive>/index.json                 # every frame + every 2D label
    $IRWM_CACHE_ROOT/cmht/frames/<drive>/{rgb,thermal}/<frame:06d>.png   # lossless (user, 2026-12-07)

**Every** non-empty image of both cameras is extracted, labelled or not, so world-model clips can use
unlabelled context frames. 28 empty thermal messages (night drives, none labelled) are skipped and listed
in the index; clip builders must step by log time, not by frame number, to see those holes. This module reads only the extraction, never the MCAPs.

- **Labels:** ``/Labels_2D_front`` (RGB) and ``/Labels_2D_ir`` (thermal), ``vision_msgs/Detection2DArray``
  in pixels (centre + size). They are **not hand-drawn**: the repackager projected the hand-labelled 3D
  LiDAR boxes into each camera. A label message has the exact log time of its image. Each camera
  trains and scores on its own boxes (as in KAIST-Paired). All labels are kept, including the ≈ 10 % of
  night-drive IR frames whose boxes look shifted (user, 2026-12-07).
- **Label space (user, 2026-12-07, revised the same day to study car / van / truck classification):**
  car = 0 (Car), van = 1 (Van), truck = 2 (Truck); COCO category ids 1..3. ``LongVehicle``, ``Bus``,
  ``Pedestrian``, ``BicycleRider`` and ``BabyCart`` are **ignore regions** (``IGNORE_CLASSES``, the FLIR /
  KAIST convention): neither targets nor background, crowd in the COCO GT. ``FireHydrant`` boxes are
  dropped (background). Any other class raises. The first mapping (car = Car+Van+LongVehicle, truck,
  bus, pedestrian) was replaced before any head was trained on it.
- **Frames:** only frames with a label message are in a split. A labelled frame with no box at all
  (kept or ignore) is a negative frame. Unlabelled frames are extracted but never in a detection split.
- **Splits (user, 2026-12-07):** by time, per drive, on the drive's MCAP time span. Trim 15 s at both
  ends (the car starts / stops), then 70 % train, 30 s gap, 10 % val, 30 s gap, 20 % test of what is
  left. ``night_rain_2`` (67 s) is too short to split: all of it, after the trim, is train. The windows
  are committed (``cmht_splits/cmht_v1.json``) and apply to both cameras.
- **Boxes:** COCO ``xywh`` in native pixels, clipped to the frame. A box with no area left after
  clipping is dropped and counted in ``CmhtSplit.n_degenerate``.
- **ids:** ``image_id = drive_no·10⁶ + frame`` with ``drive_no`` 1..4 in ``DRIVES`` order and ``frame``
  the position of the image in its camera's stream (by log time). Unique within a modality; the same
  id in the two cameras is **not** the same instant. ``ann_id = image_id·1000 + k`` for kept boxes
  (k < 500) and ``image_id·1000 + 500 + 3j + c`` for ignore box ``j`` emitted under category index ``c``
  (j < 166), as in ``irwm.data.kaist``.

Metadata loading never decodes images. Pixels come back at native resolution as ``uint8``:
``[H, W, 3]`` for RGB, ``[H, W]`` for thermal.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from irwm.data.classes import normalised_area
from irwm.data.flir import Modality
from irwm.utils.paths import cache_root, data_root

CMHT_DIRNAME = "cmht-autonomous-driving"  # raw MCAPs: $IRWM_DATA_ROOT/<this>/data/<drive>.mcap
CMHT_FRAMES_DIRNAME = "cmht/frames"  # extraction: $IRWM_CACHE_ROOT/<this>/<drive>/
FRAMES_ROOT_ENV = "IRWM_CMHT_FRAMES_ROOT"  # overrides it (a node-local staged copy)
INDEX_FORMAT = 1

DRIVES: tuple[str, ...] = ("dusk_clear_0", "night_rain_0", "night_rain_1", "night_rain_2")
DRIVE_NO: dict[str, int] = {d: k + 1 for k, d in enumerate(DRIVES)}
LIGHTING: dict[str, str] = {"dusk_clear_0": "dusk", "night_rain_0": "night", "night_rain_1": "night",
                            "night_rain_2": "night"}
TRAIN_ONLY_DRIVES: frozenset[str] = frozenset({"night_rain_2"})

IMAGE_TOPICS: dict[str, tuple[str, ...]] = {"rgb": ("/Camera", "/Cam_Image"), "thermal": ("/IR_Image",)}
LABEL_TOPICS: dict[str, str] = {"rgb": "/Labels_2D_front", "thermal": "/Labels_2D_ir"}
IMAGE_SIZE: dict[str, tuple[int, int]] = {"rgb": (1280, 720), "thermal": (640, 512)}  # (W, H)

CMHT_CLASS_NAMES: tuple[str, ...] = ("car", "van", "truck")
CMHT_NUM_CLASSES: int = len(CMHT_CLASS_NAMES)
CMHT_LABEL_TO_CATEGORY_ID: dict[int, int] = {k: k + 1 for k in range(CMHT_NUM_CLASSES)}
SOURCE_TO_LABEL: dict[str, int] = {"Car": 0, "Van": 1, "Truck": 2}
IGNORE_CLASSES: frozenset[str] = frozenset({"LongVehicle", "Bus", "Pedestrian", "BicycleRider", "BabyCart"})
DROPPED_CLASSES: frozenset[str] = frozenset({"FireHydrant"})

CmhtSplitName = Literal["train", "val", "test"]
SPLIT_SET = "cmht_v1"
SPLIT_TRIM_S = 15.0
SPLIT_GAP_S = 30.0
SPLIT_FRACTIONS: dict[str, float] = {"train": 0.7, "val": 0.1, "test": 0.2}
_SPLITS_DIR = Path(__file__).with_name("cmht_splits")
_MAX_KEPT = 500  # ann_id = image_id * 1000 + k (kept) | + 500 + 3j + c (ignore j, category c)


def cmht_raw_root() -> Path:
    """``$IRWM_DATA_ROOT/cmht-autonomous-driving/data`` (the MCAPs, read-only). Existence is not checked."""
    return data_root() / CMHT_DIRNAME / "data"


def cmht_frames_root() -> Path:
    """The extraction: ``$IRWM_CMHT_FRAMES_ROOT`` if set, else ``$IRWM_CACHE_ROOT/cmht/frames``. Not checked.

    ``IRWM_CMHT_FRAMES_ROOT`` is set by ``slurm/stage_data.sh`` (``cmht-frames``) at a node-local copy.
    """
    override = os.environ.get(FRAMES_ROOT_ENV, "").strip()
    return Path(override).expanduser() if override else cache_root() / CMHT_FRAMES_DIRNAME


def image_id_of(drive: str, frame: int) -> int:
    """``drive_no·10⁶ + frame``."""
    if not 0 <= frame < 1_000_000:
        raise ValueError(f"frame {frame} out of range")
    return DRIVE_NO[drive] * 1_000_000 + int(frame)


def frame_path(root: Path, drive: str, modality: Modality, frame: int) -> Path:
    """``<root>/<drive>/<modality>/<frame:06d>.png``."""
    return Path(root) / drive / modality / f"{frame:06d}.png"


# ----------------------------------------------------------------------------------------------- splits


def split_windows(t_start_ns: int, t_end_ns: int, train_only: bool = False, *, trim_s: float = SPLIT_TRIM_S,
                  gap_s: float = SPLIT_GAP_S, fractions: Mapping[str, float] = SPLIT_FRACTIONS
                  ) -> dict[str, list[int]]:
    """``{split: [lo_ns, hi_ns)}`` of one drive (user recipe, 2026-12-07).

    ``[trim] train | gap | val | gap | test [trim]``, with train/val/test taking ``fractions`` of the time
    left after the trims and gaps. ``train_only``: ``{"train": [start + trim, end - trim)}``.
    """
    trim, gap = round(trim_s * 1e9), round(gap_s * 1e9)
    lo, hi = int(t_start_ns) + trim, int(t_end_ns) - trim
    if train_only:
        if hi <= lo:
            raise ValueError("drive shorter than its two trims")
        return {"train": [lo, hi]}
    if abs(sum(fractions.values()) - 1.0) > 1e-9 or list(fractions) != ["train", "val", "test"]:
        raise ValueError(f"fractions must be train/val/test summing to 1, got {dict(fractions)}")
    usable = hi - lo - 2 * gap
    if usable <= 0:
        raise ValueError(f"drive too short to split: {(t_end_ns - t_start_ns) / 1e9:.1f} s")
    train_hi = lo + round(fractions["train"] * usable)
    val_lo = train_hi + gap
    val_hi = val_lo + round(fractions["val"] * usable)
    test_lo = val_hi + gap
    return {"train": [lo, train_hi], "val": [val_lo, val_hi], "test": [test_lo, hi]}


def build_split_set(spans: Mapping[str, tuple[int, int]]) -> dict:
    """The committed split document from each drive's ``(t_start_ns, t_end_ns)`` MCAP span."""
    if set(spans) != set(DRIVES):
        raise ValueError(f"need spans of exactly {DRIVES}, got {sorted(spans)}")
    drives = {}
    for d in DRIVES:
        t0, t1 = (int(v) for v in spans[d])
        drives[d] = {"t_start_ns": t0, "t_end_ns": t1, "windows": split_windows(t0, t1, d in TRAIN_ONLY_DRIVES)}
    return {"split_set": SPLIT_SET, "trim_s": SPLIT_TRIM_S, "gap_s": SPLIT_GAP_S,
            "fractions": dict(SPLIT_FRACTIONS), "train_only": sorted(TRAIN_ONLY_DRIVES), "drives": drives}


def split_set_path(name: str = SPLIT_SET) -> Path:
    """``lib/irwm/data/cmht_splits/<name>.json``."""
    return _SPLITS_DIR / f"{name}.json"


def dump_split_set(doc: dict) -> bytes:
    """Canonical bytes of a split document (sorted keys, 1-space indent, trailing newline)."""
    return (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8")


def write_split_set(doc: dict, path: Path | None = None) -> bool:
    """Write ``dump_split_set(doc)`` to ``path`` (default: the committed location of ``doc["split_set"]``).

    Returns ``False`` without writing if the file already holds exactly these bytes, and raises
    ``FileExistsError`` (file untouched) if it holds anything else: a split set is never overwritten.
    """
    path = split_set_path(doc["split_set"]) if path is None else Path(path)
    data = dump_split_set(doc)
    if path.exists():
        if path.read_bytes() == data:
            return False
        raise FileExistsError(f"{path} exists with different content; a split set is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


@cache
def load_split_set(name: str = SPLIT_SET) -> dict:
    """The committed split document. Raises ``FileNotFoundError`` before it is installed."""
    path = split_set_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"CMHT split set not installed: {path} (run the extractor with install=true)")
    return json.loads(path.read_text(encoding="utf-8"))


def split_of(drive: str, log_time_ns: int, doc: Mapping | None = None) -> str | None:
    """The split whose window holds ``log_time_ns`` in ``drive``, or ``None`` (trim or gap)."""
    doc = load_split_set() if doc is None else doc
    for name, (lo, hi) in doc["drives"][drive]["windows"].items():
        if lo <= log_time_ns < hi:
            return name
    return None


# ------------------------------------------------------------------------------------------------ index


@cache
def _read_index(path: str, mtime_ns: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_index(drive: str, root: Path | None = None) -> dict:
    """``<root>/<drive>/index.json`` as written by ``irwm.data.cmht_extract`` (cached per file version).

    Layout: ``{"format", "drive", "t_start_ns", "t_end_ns", "source", "cameras": {modality: {"topic",
    "label_topic", "width", "height", "encoding", "log_time_ns": [per frame], "dropped_log_time_ns":
    [empty image messages, no frame number], "labels": {"<frame>": [[class, object_id, cx, cy, w, h], ...]}}}}``.
    """
    if drive not in DRIVES:
        raise ValueError(f"Unknown drive {drive!r}; expected one of {DRIVES}")
    root = cmht_frames_root() if root is None else Path(root)
    path = root / drive / "index.json"
    if not path.is_file():
        raise FileNotFoundError(f"CMHT index not found: {path} (run projects/data_stats/extract_cmht.py)")
    doc = _read_index(str(path), path.stat().st_mtime_ns)
    if doc.get("format") != INDEX_FORMAT or doc.get("drive") != drive:
        raise ValueError(f"{path}: format {doc.get('format')} / drive {doc.get('drive')!r}, "
                         f"expected {INDEX_FORMAT} / {drive!r}")
    return doc


def frame_times(drive: str, modality: Modality, root: Path | None = None) -> np.ndarray:
    """``int64 [N]`` log times of every frame of one camera (labelled or not), in frame order."""
    return np.asarray(load_index(drive, root)["cameras"][modality]["log_time_ns"], dtype=np.int64)


# ----------------------------------------------------------------------------------------------- records


@dataclass(frozen=True)
class CmhtRecord:
    """One labelled CMHT frame of one camera, with its kept and ignore boxes.

    Boxes are COCO ``xywh`` in native pixels, clipped to the frame, in message order.
    """

    image_id: int
    file_name: str  # relative to the frames root, e.g. "dusk_clear_0/thermal/000123.png"
    path: Path  # absolute
    width: int
    height: int
    boxes: np.ndarray  # float32 [N, 4]
    labels: np.ndarray  # int64 [N], 0..3
    ann_ids: np.ndarray  # int64 [N]
    object_ids: np.ndarray  # int64 [N], the 3D tracklet id (shared across cameras and time)
    source_classes: tuple[str, ...]  # [N], the dataset's class names before merging
    ignore_boxes: np.ndarray  # float32 [M, 4]: IGNORE_CLASSES boxes (LongVehicle, Bus, Pedestrian, ...)
    ignore_classes: tuple[str, ...]  # [M], their source class names
    drive: str
    frame: int
    log_time_ns: int
    lighting: str  # "dusk" | "night"


def _clip(cx: float, cy: float, w: float, h: float, W: int, H: int) -> tuple[float, float, float, float] | None:
    x0, y0 = min(max(cx - w / 2, 0.0), W), min(max(cy - h / 2, 0.0), H)
    x1, y1 = min(max(cx + w / 2, 0.0), W), min(max(cy + h / 2, 0.0), H)
    if not (x1 > x0 and y1 > y0):  # also catches NaN
        return None
    return x0, y0, x1 - x0, y1 - y0


@dataclass(frozen=True)
class ParsedLabels:
    """``parse_labels`` output: kept boxes (with labels, object ids, source classes) and ignore boxes."""

    boxes: np.ndarray  # float32 [N, 4] xywh
    labels: np.ndarray  # int64 [N]
    object_ids: np.ndarray  # int64 [N]
    source_classes: tuple[str, ...]  # [N]
    ignore_boxes: np.ndarray  # float32 [M, 4] xywh
    ignore_classes: tuple[str, ...]  # [M]
    n_degenerate: int  # kept or ignore boxes with no area left after clipping
    n_dropped: int  # DROPPED_CLASSES boxes


def parse_labels(dets: Iterable[Iterable[Any]], width: int, height: int) -> ParsedLabels:
    """Map one frame's ``[class, object_id, cx, cy, w, h]`` rows (index.json). Raises on an unknown class."""
    boxes, labels, oids, classes, ignore, ignore_classes, n_degenerate, n_dropped = [], [], [], [], [], [], 0, 0
    for cls, oid, cx, cy, w, h in dets:
        if cls in DROPPED_CLASSES:
            n_dropped += 1
            continue
        if cls not in SOURCE_TO_LABEL and cls not in IGNORE_CLASSES:
            raise ValueError(f"unknown CMHT class {cls!r}")
        box = _clip(float(cx), float(cy), float(w), float(h), width, height)
        if box is None:
            n_degenerate += 1
            continue
        if cls in IGNORE_CLASSES:
            ignore.append(box)
            ignore_classes.append(cls)
            continue
        boxes.append(box)
        labels.append(SOURCE_TO_LABEL[cls])
        oids.append(int(oid))
        classes.append(cls)
    if len(boxes) >= _MAX_KEPT or CMHT_NUM_CLASSES * len(ignore) > 1000 - _MAX_KEPT:
        raise ValueError(f"{len(boxes)} kept / {len(ignore)} ignore boxes exceed the ann_id scheme")
    return ParsedLabels(np.asarray(boxes, dtype=np.float32).reshape(-1, 4), np.asarray(labels, dtype=np.int64),
                        np.asarray(oids, dtype=np.int64), tuple(classes),
                        np.asarray(ignore, dtype=np.float32).reshape(-1, 4), tuple(ignore_classes),
                        n_degenerate, n_dropped)


class CmhtSplit:
    """Parsed metadata of one (modality, split) of CMHT: labelled records by ``image_id``, no pixels.

    Duck-type compatible with ``KaistSplit`` / ``AlignedSplit`` for ``FlirDetectionDataset``:
    ``modality``, ``split``, ``root``, ``records``, ``by_image_id``, ``image_dataset``, ``subset`` and
    ``to_coco_gt``. ``dataset = "cmht"`` tags frozen heads and saved detections.
    """

    dataset = "cmht"
    class_names: tuple[str, ...] = CMHT_CLASS_NAMES

    def __init__(self, modality: Modality, split: CmhtSplitName, root: Path, records: list[CmhtRecord],
                 n_degenerate: int = 0, n_dropped: int = 0) -> None:
        if modality not in get_args(Modality):
            raise ValueError(f"Unknown modality {modality!r}; expected one of {list(get_args(Modality))}")
        self.modality = modality
        self.split = split
        self.root = root
        self.records = records
        self.n_degenerate = n_degenerate
        self.n_dropped = n_dropped
        self._by_id = {r.image_id: r for r in records}
        if len(self._by_id) != len(records):
            raise ValueError("duplicate image_id in records")

    @classmethod
    def load(cls, modality: Modality, split: CmhtSplitName, root: Path | None = None,
             drives: Iterable[str] = DRIVES, split_set: Mapping | None = None) -> CmhtSplit:
        """The labelled frames of ``modality`` whose log time falls in ``split``'s windows. No image I/O.

        ``drives`` restricts to some drives (e.g. one drive for a per-drive breakdown).
        """
        if modality not in get_args(Modality):
            raise ValueError(f"Unknown modality {modality!r}; expected one of {list(get_args(Modality))}")
        if split not in get_args(CmhtSplitName):
            raise ValueError(f"Unknown split {split!r}; expected one of {list(get_args(CmhtSplitName))}")
        root = cmht_frames_root() if root is None else Path(root)
        doc = load_split_set() if split_set is None else split_set
        records, n_degenerate, n_dropped = [], 0, 0
        for d in drives:
            window = doc["drives"][d]["windows"].get(split)
            if window is None:
                continue
            lo, hi = window
            cam = load_index(d, root)["cameras"][modality]
            W, H = int(cam["width"]), int(cam["height"])
            times = cam["log_time_ns"]
            for key in sorted(cam["labels"], key=int):
                frame = int(key)
                t = int(times[frame])
                if not lo <= t < hi:
                    continue
                p = parse_labels(cam["labels"][key], W, H)
                n_degenerate += p.n_degenerate
                n_dropped += p.n_dropped
                image_id = image_id_of(d, frame)
                file_name = f"{d}/{modality}/{frame:06d}.png"
                records.append(CmhtRecord(
                    image_id=image_id, file_name=file_name, path=(root / file_name).resolve(), width=W, height=H,
                    boxes=p.boxes, labels=p.labels,
                    ann_ids=image_id * 1000 + np.arange(len(p.labels), dtype=np.int64),
                    object_ids=p.object_ids, source_classes=p.source_classes, ignore_boxes=p.ignore_boxes,
                    ignore_classes=p.ignore_classes, drive=d, frame=frame, log_time_ns=t, lighting=LIGHTING[d],
                ))
        records.sort(key=lambda r: r.image_id)
        return cls(modality, split, root, records, n_degenerate, n_dropped)

    @property
    def label_to_category_id(self) -> dict[int, int]:
        """Label → COCO category id: ``{0: 1, 1: 2, 2: 3}``."""
        return dict(CMHT_LABEL_TO_CATEGORY_ID)

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[CmhtRecord]:
        return iter(self.records)

    def by_image_id(self, image_id: int) -> CmhtRecord:
        """The record with this ``image_id``. Raises ``KeyError`` if it is not in this split."""
        try:
            return self._by_id[image_id]
        except KeyError:
            raise KeyError(f"image_id {image_id} not in CMHT {self.modality}/{self.split}") from None

    def image_ids(self) -> np.ndarray:
        """``int64 [N]``, ascending."""
        return np.array([r.image_id for r in self.records], dtype=np.int64)

    def drives(self) -> list[str]:
        """The drives with at least one record, in ``DRIVES`` order."""
        present = {r.drive for r in self.records}
        return [d for d in DRIVES if d in present]

    def subset(self, image_ids: Iterable[int]) -> CmhtSplit:
        """A copy restricted to ``image_ids`` (order kept ascending). ``KeyError`` on unknown ids."""
        wanted = {self.by_image_id(int(i)).image_id for i in image_ids}
        return CmhtSplit(self.modality, self.split, self.root, [r for r in self.records if r.image_id in wanted],
                         self.n_degenerate, self.n_dropped)

    def image_dataset(self, transform: Callable[[np.ndarray], Any] | None = None) -> CmhtImageDataset:
        """``CmhtImageDataset(self, transform)``: the pixel reader for this split."""
        return CmhtImageDataset(self, transform)

    def to_coco_gt(self, area: Literal["normalised", "native"] = "normalised") -> dict:
        """COCO ground truth over car / van / truck (ids 1..3), ignore regions as crowd. JSON-serialisable.

        Ignore boxes are emitted once per category with ``iscrowd: 1`` (COCOeval matches crowd only
        within a category), so a detection of any class on a bus or pedestrian is neither TP nor FP.

        ``normalised`` areas are rescaled to a 640×512 frame (TechStack §3.4), so RGB (1280×720) and
        thermal size buckets cover comparable objects.
        """
        if area not in ("normalised", "native"):
            raise ValueError(f"Unknown area {area!r}; expected 'normalised' or 'native'")
        def _area(b: np.ndarray, r: CmhtRecord) -> float:
            bw, bh = float(b[2]), float(b[3])
            return normalised_area(bw, bh, r.width, r.height) if area == "normalised" else bw * bh

        images, annotations = [], []
        for r in self.records:
            images.append({"id": int(r.image_id), "file_name": r.file_name,
                           "width": int(r.width), "height": int(r.height)})
            for b, lab, aid in zip(r.boxes, r.labels, r.ann_ids):
                annotations.append({"id": int(aid), "image_id": int(r.image_id),
                                    "category_id": CMHT_LABEL_TO_CATEGORY_ID[int(lab)],
                                    "bbox": [float(v) for v in b], "area": _area(b, r), "iscrowd": 0})
            base = int(r.image_id) * 1000 + _MAX_KEPT
            for j, b in enumerate(r.ignore_boxes):
                for c in range(CMHT_NUM_CLASSES):  # COCOeval matches crowd only within a category
                    annotations.append({"id": base + CMHT_NUM_CLASSES * j + c, "image_id": int(r.image_id),
                                        "category_id": CMHT_LABEL_TO_CATEGORY_ID[c], "bbox": [float(v) for v in b],
                                        "area": _area(b, r), "iscrowd": 1})
        categories = [{"id": CMHT_LABEL_TO_CATEGORY_ID[k], "name": n} for k, n in enumerate(CMHT_CLASS_NAMES)]
        return {"images": images, "annotations": annotations, "categories": categories}


def train_eval_ids(split: CmhtSplit, stride: int) -> list[int]:
    """Every ``stride``-th labelled frame of each drive of ``split`` (the first one included), ascending ids."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    by_drive: dict[str, list[int]] = {}
    for r in split.records:
        by_drive.setdefault(r.drive, []).append(r.image_id)
    return sorted(i for ids in by_drive.values() for i in sorted(ids)[::stride])


class CmhtImageDataset(Dataset):
    """Lazily decoded native-resolution pixels of a ``CmhtSplit``.

    ``__getitem__(i)`` → ``{"image": transform(img) | img, "image_id": int}`` with ``img`` ``uint8
    [720, 1280, 3]`` (rgb) or ``uint8 [512, 640]`` (thermal). The decoded size and mode are checked; no
    file handle stays open, so the dataset pickles for workers.
    """

    def __init__(self, split: CmhtSplit, transform: Callable[[np.ndarray], Any] | None = None) -> None:
        self.split = split
        self.transform = transform
        self._mode = "RGB" if split.modality == "rgb" else "L"

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, i: int) -> dict:
        r = self.split.records[i]
        with Image.open(r.path) as im:
            if im.size != (r.width, r.height) or im.mode != self._mode:
                raise ValueError(f"{r.path}: decoded {im.size} {im.mode} != {(r.width, r.height)} {self._mode}")
            img = np.array(im, dtype=np.uint8)
        return {"image": self.transform(img) if self.transform else img, "image_id": r.image_id}


def file_sha256(path: Path) -> str:
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
