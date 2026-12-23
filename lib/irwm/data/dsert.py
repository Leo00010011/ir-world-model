"""Read-only DSERT-RoLL readers: labels, common field of view, splits, image dataset (2026-12-10).

DSERT-RoLL (Cho, Kang, Jeong et al., CVPR 2026; Hugging Face ``jeongyh98/DSERT-RoLL``, CC-BY-4.0). The left RGB
and left thermal cameras of a nearly coaxial rig, 190 clips of ≤ 15 s at 10 Hz, every frame labelled. Only that
subset is downloaded, under ``$IRWM_DATA_ROOT/dsert-roll/`` (``notebooks/dsert/DSERT_DATASET.md``)::

    split/{train,val}.txt                                   official split, sequence level ("Weather/sequence")
    <Weather>/<YYYY_MM_DD_hh_mm_ss>/label.pkl               {"meta": ..., "info": [one dict per frame]}
    <Weather>/<sequence>/rectified_crop_RGB_L/NNNN.jpg      1920×1200 RGB
    <Weather>/<sequence>/rectified_THERMAL_L/NNNN.png       480×384, 8-bit tone-mapped, 3 identical channels

- **Labels are projected 3D LiDAR cuboids** (DSERT_DATASET.md §3): ``gt_boxes_rgb`` / ``gt_boxes_thermal`` are
  ``[x, y, w, h]`` per camera, one row per 3D object; a camera that does not see the object has a zero-size box.
  Both cameras label the **same** objects with the same track ids, so RGB and thermal share one ground truth up to
  geometry. ``label.pkl`` is a pickle from the internet: it is read with an allow-list unpickler (numpy only).
- **Label space (2026-12-10):** the dataset's 3 classes, vehicle = 0, pedestrian = 1, bike = 2 (COCO ids 1..3).
  No other class exists, so there are no ignore regions by default. ``merge_bike`` (2026-12-11) relabels bike as
  pedestrian; ``ignore_bike`` (2026-12-15) instead makes every bike box an **ignore region** (KAIST's rule: not a
  loss target, ``iscrowd: 1`` once per category in COCO GT, so a detection on a bike is neither TP nor FP). Both
  give the 2-class label space vehicle = 0, pedestrian = 1.
- **Common field of view (``fov="common"``, the default).** The two cameras do not see the same region: thermal
  misses strips at the left and right of RGB, and RGB misses strips at the top and bottom of thermal. Each frame is
  cropped to the region both cameras see (``COMMON_FOV_CROP``, from the calibration homography, inside the common
  FOV of all 3 calibration sets) and resampled to ``frame_size`` (default 560×448 = the ``native`` encoder input,
  so the ``native`` policy is then an identity). Boxes are clipped to the crop and scaled the same way. Measured
  on all 21,679 frames: identical visible object sets in both cameras in 99.8 % of frames (95.5 % uncropped),
  and object sizes in encoder pixels agree to ≈ 1–2 % (thermal ≈ 7 % smaller under the plain ``native`` crop).
  ``fov="full"`` keeps the native frame and boxes (no crop, no resize), for analysis.
- **Visibility:** a box is kept iff, after clipping to the crop, its width and height are both > 1 native px
  (the DSERT_DATASET.md rule for hidden boxes, applied inside the crop). Dropped boxes are counted per split.
- **Frames:** indexed from ``label.pkl``, never from a directory listing (7 sequences have unlabelled extra
  images). A frame with no visible box is a negative frame.
- **Splits (``dsert_v1``, committed in ``dsert_splits/``):** ``test`` = the official ``val.txt`` (58 sequences).
  ``val`` = a sequence-level carve of the official ``train.txt``: in each (weather, light) stratum with ≥ 3
  sequences, ``round(VAL_FRACTION · n)`` sequences (at least 1), in SHA-256 order of their names. It is not split
  by recording session: fog and snow each come from 1–2 sessions, so a session split would take them out of
  train, and the official test split shares sessions with train anyway (a sequence-level val mirrors how test
  relates to train). ``train`` = the rest.
- **ids:** ``image_id = seq_no·1000 + frame_idx``, ``seq_no`` = 1 + the position of the sequence in the split
  set's sorted ``sequences`` list. The same id is the **same instant** in both cameras. ``ann_id = image_id·100 + k``.

Boxes are COCO ``xywh`` in frame pixels (``frame_size`` under ``common``, native under ``full``). Pixels come back
as ``uint8`` ``[H, W, 3]`` (rgb) or ``[H, W]`` (thermal) at the frame size.
"""

from __future__ import annotations

import hashlib
import json
import pickle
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
from irwm.utils.paths import data_root

DSERT_DIRNAME = "dsert-roll"
WEATHERS: tuple[str, ...] = ("Clear", "Fog", "Light_Rain", "Heavy_Rain", "Light_Snow", "Heavy_Snow")
LIGHTS: tuple[str, ...] = ("Normal", "Low_Light", "HDR", "Over_Expose")
IMAGE_DIRS: dict[str, str] = {"rgb": "rectified_crop_RGB_L", "thermal": "rectified_THERMAL_L"}
PATH_KEYS: dict[str, str] = {"rgb": "rgb_left_path", "thermal": "thermal_left_path"}
BOX_KEYS: dict[str, str] = {"rgb": "gt_boxes_rgb", "thermal": "gt_boxes_thermal"}
NATIVE_SIZE: dict[str, tuple[int, int]] = {"rgb": (1920, 1200), "thermal": (480, 384)}  # (W, H)
# (left, top, w, h) in native px of the region both cameras see under all 3 calibration sets of the release,
# = derive_common_fov_crops(every sequence's calibration) (checked by a data test). RGB keeps x 259..1850 (the
# thermal footprint, which also spans beyond the RGB height); thermal keeps x 7..474, y 15..369 (the RGB footprint).
# Aspect 1.326 (RGB) vs 1.319 (thermal): resampled to 5:4, both squeeze by the same ≈ 6 %.
COMMON_FOV_CROP: dict[str, tuple[int, int, int, int]] = {"rgb": (259, 0, 1591, 1200), "thermal": (7, 15, 467, 354)}
FRAME_SIZE: tuple[int, int] = (560, 448)  # (W, H) of the common-FOV frame = the ``native`` encoder input
FovMode = Literal["common", "full"]

DSERT_CLASS_NAMES: tuple[str, ...] = ("vehicle", "pedestrian", "bike")
DSERT_NUM_CLASSES: int = len(DSERT_CLASS_NAMES)
DSERT_LABEL_TO_CATEGORY_ID: dict[int, int] = {k: k + 1 for k in range(DSERT_NUM_CLASSES)}
# merge_bike=True (2026-12-11): a bike box holds the rider (no separate pedestrian box, IoU 0 with every pedestrian
# box), and bike has 12 train / 3 val / 5 test tracks, so it is trained and scored as pedestrian (cf. KAIST's
# merge_cyclist). Vehicle = 0, pedestrian = 1 (bike boxes included).
DSERT_MERGED_CLASS_NAMES: tuple[str, ...] = ("vehicle", "pedestrian")
SOURCE_TO_LABEL: dict[str, int] = {"Vehicle": 0, "Pedestrian": 1, "Bike": 2}

DsertSplitName = Literal["train", "val", "test"]
SPLIT_SET = "dsert_v1"
VAL_FRACTION = 0.15
VAL_MIN_STRATUM = 3  # strata with fewer sequences stay whole in train
_SPLITS_DIR = Path(__file__).with_name("dsert_splits")
_MAX_FRAMES = 1000  # image_id = seq_no * 1000 + frame_idx
_MAX_OBJECTS = 100  # ann_id = image_id * 100 + k
_CROWD_ID_OFFSET = 10**8  # ignore-region ann ids (ignore_bike): above every image_id * 100 + k (< 2e7)

_ALLOWED_GLOBALS = frozenset({
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),  # newer numpy pickles
})


class _SafeUnpickler(pickle.Unpickler):
    """Admits numpy array reconstruction and builtin containers only; any other global raises."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name} in a DSERT label file")


def dsert_root() -> Path:
    """``$IRWM_DATA_ROOT/dsert-roll`` (read-only). Existence is not checked."""
    return data_root() / DSERT_DIRNAME


def load_label(path: Path) -> dict:
    """One ``label.pkl``, read with the allow-list unpickler."""
    with open(path, "rb") as f:
        return _SafeUnpickler(f).load()


@cache
def _label_cached(path: str, mtime_ns: int) -> dict:
    return load_label(Path(path))


def sequence_label(root: Path, sequence: str) -> dict:
    """``<root>/<sequence>/label.pkl`` (``sequence`` = ``"Weather/YYYY_MM_DD_hh_mm_ss"``), cached per file version."""
    path = Path(root) / sequence / "label.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"DSERT label file not found: {path}")
    return _label_cached(str(path), path.stat().st_mtime_ns)


def list_sequences(root: Path) -> list[str]:
    """Every ``Weather/sequence`` with a ``label.pkl`` under ``root``, sorted."""
    return sorted(f"{p.parent.parent.name}/{p.parent.name}" for p in Path(root).glob("*/*/label.pkl"))


def read_official_split(root: Path) -> dict[str, list[str]]:
    """``{"train": [...], "val": [...]}`` from ``split/{train,val}.txt``, entries normalised to ``Weather/sequence``.

    The files have duplicate or blank lines (raw ``wc -l`` says 136 / 60); entries are de-duplicated, sorted.
    """
    out = {}
    for name in ("train", "val"):
        text = (Path(root) / "split" / f"{name}.txt").read_text(encoding="utf-8")
        out[name] = sorted({line.strip().strip("/") for line in text.split() if line.strip().strip("/")})
    if set(out["train"]) & set(out["val"]):
        raise ValueError("official DSERT train and val share sequences")
    return out


# ------------------------------------------------------------------------------------------------ geometry


def fov_crop(modality: Modality, fov: FovMode) -> tuple[int, int, int, int]:
    """``(left, top, w, h)`` in native px of the region kept under ``fov``."""
    if fov == "common":
        return COMMON_FOV_CROP[modality]
    if fov == "full":
        return (0, 0, *NATIVE_SIZE[modality])
    raise ValueError(f"Unknown fov {fov!r}; expected one of {list(get_args(FovMode))}")


def calibration_homography(calibration: Mapping) -> np.ndarray:
    """``float64 [3, 3]`` infinite homography RGB_L px → Thermal_L px, ``K_t · R · K_rgb⁻¹``.

    ``R`` comes from ``Livox.Thermal_L @ inv(Livox.RGB_L)``, not from ``Thermal_L.extrinsic``, which is stale on
    2025-07-04 / 07-06 (DSERT_DATASET.md §2).
    """
    k_rgb = np.asarray(calibration["RGB_L"]["intrinsic"], dtype=np.float64)
    k_t = np.asarray(calibration["Thermal_L"]["intrinsic"], dtype=np.float64)
    livox = calibration["Livox"]
    rel = np.asarray(livox["Thermal_L"], dtype=np.float64) @ np.linalg.inv(np.asarray(livox["RGB_L"], dtype=np.float64))
    return k_t @ rel[:3, :3] @ np.linalg.inv(k_rgb)


def common_fov(calibration: Mapping) -> dict[str, tuple[float, float, float, float]]:
    """The region both cameras see under one calibration, ``{modality: (x0, y0, x1, y1)}`` in native px.

    Axis-aligned inner bound: the thermal frame's edges mapped into RGB (clipped to the RGB frame), and the RGB
    frame's edges mapped into thermal (clipped to the thermal frame). Parallax is ignored (infinite homography).
    """
    h = calibration_homography(calibration)

    def warp(m: np.ndarray, pts: list[tuple[float, float]]) -> np.ndarray:
        q = np.c_[np.asarray(pts, dtype=np.float64), np.ones(len(pts))] @ m.T
        return q[:, :2] / q[:, 2:]

    (wr, hr), (wt, ht) = NATIVE_SIZE["rgb"], NATIVE_SIZE["thermal"]
    t_in_rgb = warp(np.linalg.inv(h), [(0, 0), (0, ht), (wt, 0), (wt, ht)])
    rgb_in_t = warp(h, [(0, 0), (wr, 0), (0, hr), (wr, hr)])
    rgb = (max(0.0, t_in_rgb[:2, 0].max()), max(0.0, t_in_rgb[[0, 2], 1].max()),
           min(float(wr), t_in_rgb[2:, 0].min()), min(float(hr), t_in_rgb[[1, 3], 1].min()))
    thermal = (max(0.0, rgb_in_t[[0, 2], 0].max()), max(0.0, rgb_in_t[:2, 1].max()),
               min(float(wt), rgb_in_t[[1, 3], 0].min()), min(float(ht), rgb_in_t[2:, 1].min()))
    return {"rgb": rgb, "thermal": thermal}


def derive_common_fov_crops(calibrations: Iterable[Mapping]) -> dict[str, tuple[int, int, int, int]]:
    """Integer ``(left, top, w, h)`` crops of the region both cameras see under **every** calibration given.

    RGB: the intersection of each calibration's thermal footprint (``common_fov``). Thermal: the intersection of
    the RGB crop's image under each calibration (its vertical edges mapped at the top and bottom of RGB), within
    each calibration's RGB footprint. Under any one calibration the thermal crop then holds only scene the RGB
    crop also holds; the RGB crop may hold a few px more at its edges (calibrations differ by ≈ 1 %).
    """
    cals = list(calibrations)
    if not cals:
        raise ValueError("need at least one calibration")
    fovs = [common_fov(c) for c in cals]
    wr, hr = NATIVE_SIZE["rgb"]
    rx0 = int(np.ceil(max(f["rgb"][0] for f in fovs)))
    rx1 = int(np.floor(min(f["rgb"][2] for f in fovs)))
    ry0 = int(np.ceil(max(f["rgb"][1] for f in fovs)))
    ry1 = int(np.floor(min(f["rgb"][3] for f in fovs)))
    tx0s, tx1s = [], []
    for c in cals:
        q = np.c_[np.array([(rx0, ry0), (rx0, ry1), (rx1, ry0), (rx1, ry1)], dtype=np.float64), np.ones(4)]
        q = q @ calibration_homography(c).T
        x = q[:, 0] / q[:, 2]
        tx0s.append(x[:2].max())
        tx1s.append(x[2:].min())
    wt, ht = NATIVE_SIZE["thermal"]
    tx0 = max(0, int(np.ceil(max(tx0s))))
    tx1 = min(wt, int(np.floor(min(tx1s))))
    ty0 = int(np.ceil(max(f["thermal"][1] for f in fovs)))
    ty1 = int(np.floor(min(f["thermal"][3] for f in fovs)))
    return {"rgb": (rx0, ry0, rx1 - rx0, ry1 - ry0), "thermal": (tx0, ty0, tx1 - tx0, ty1 - ty0)}


def map_boxes(boxes_xywh: np.ndarray, crop: tuple[int, int, int, int], frame_size: tuple[int, int]
              ) -> tuple[np.ndarray, np.ndarray]:
    """Native ``xywh [N, 4]`` → (``float32 [N, 4]`` xywh in frame px, ``keep bool [N]``).

    Clipped to ``crop``; kept iff the clipped box is > 1 native px wide and high. Then shifted and scaled to
    ``frame_size`` (W, H). Dropped rows hold zeros.
    """
    b = np.asarray(boxes_xywh, dtype=np.float64).reshape(-1, 4)
    left, top, cw, ch = crop
    x0 = np.clip(b[:, 0], left, left + cw)
    y0 = np.clip(b[:, 1], top, top + ch)
    x1 = np.clip(b[:, 0] + b[:, 2], left, left + cw)
    y1 = np.clip(b[:, 1] + b[:, 3], top, top + ch)
    w, h = x1 - x0, y1 - y0
    keep = (w > 1) & (h > 1)  # also False for NaN
    sx, sy = frame_size[0] / cw, frame_size[1] / ch
    out = np.stack([(x0 - left) * sx, (y0 - top) * sy, w * sx, h * sy], axis=1)
    out[~keep] = 0.0
    return out.astype(np.float32), keep


# --------------------------------------------------------------------------------------------------- splits


def _stratum_order(name: str) -> str:
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


def build_split_set(official: Mapping[str, Iterable[str]], strata: Mapping[str, tuple[str, str]],
                    n_frames: Mapping[str, int]) -> dict:
    """The committed split document from the official split and each sequence's ``(weather, light)``.

    ``test`` = official val; ``val`` = the stratified carve of official train (module docstring); ``train`` = rest.
    """
    train_all, test = sorted(official["train"]), sorted(official["val"])
    sequences = sorted(set(train_all) | set(test))
    missing = set(sequences) - set(strata)
    if missing:
        raise ValueError(f"no (weather, light) for {sorted(missing)[:3]} ...")
    by_stratum: dict[tuple[str, str], list[str]] = {}
    for s in train_all:
        by_stratum.setdefault(tuple(strata[s]), []).append(s)
    val = []
    for _, seqs in sorted(by_stratum.items()):
        if len(seqs) < VAL_MIN_STRATUM:
            continue
        n = max(1, round(VAL_FRACTION * len(seqs)))
        val += sorted(seqs, key=_stratum_order)[:n]
    val = sorted(val)
    train = sorted(set(train_all) - set(val))
    splits = {"train": train, "val": val, "test": test}
    return {"split_set": SPLIT_SET, "val_fraction": VAL_FRACTION, "val_min_stratum": VAL_MIN_STRATUM,
            "rule": "test = official val; val = per (weather, light) stratum of official train with >= "
                    f"{VAL_MIN_STRATUM} sequences, max(1, round({VAL_FRACTION} n)) sequences in sha256(name) order",
            "sequences": sequences, "splits": splits,
            "n_sequences": {k: len(v) for k, v in splits.items()},
            "n_frames": {k: int(sum(n_frames[s] for s in v)) for k, v in splits.items()},
            "strata": {s: list(strata[s]) for s in sequences}}


def split_set_path(name: str = SPLIT_SET) -> Path:
    """``lib/irwm/data/dsert_splits/<name>.json``."""
    return _SPLITS_DIR / f"{name}.json"


def dump_split_set(doc: dict) -> bytes:
    """Canonical bytes of a split document (sorted keys, 1-space indent, trailing newline)."""
    return (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8")


def write_split_set(doc: dict, path: Path | None = None) -> bool:
    """Write ``dump_split_set(doc)``; ``False`` if identical bytes exist, ``FileExistsError`` if different ones do."""
    path = split_set_path(doc["split_set"]) if path is None else Path(path)
    data = dump_split_set(doc)
    if path.exists():
        if path.read_bytes() == data:
            return False
        raise FileExistsError(f"{path} exists with different content; a split set is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def build_split_set_from_data(root: Path | None = None) -> dict:
    """``build_split_set`` on the dataset under ``root`` (reads every ``label.pkl``, no images)."""
    root = dsert_root() if root is None else Path(root)
    official = read_official_split(root)
    seqs = sorted(set(official["train"]) | set(official["val"]))
    on_disk = set(list_sequences(root))
    if set(seqs) != on_disk:
        raise ValueError(f"official split and disk disagree: {sorted(set(seqs) ^ on_disk)[:5]}")
    strata, n_frames = {}, {}
    for s in seqs:
        lab = sequence_label(root, s)
        strata[s] = (str(lab["meta"]["weather"]), str(lab["meta"]["light"]))
        n_frames[s] = len(lab["info"])
    return build_split_set(official, strata, n_frames)


@cache
def load_split_set(name: str = SPLIT_SET) -> dict:
    """The committed split document. Raises ``FileNotFoundError`` before it is installed."""
    path = split_set_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"DSERT split set not installed: {path} (projects/data_stats/dsert_splits.py install=true)")
    return json.loads(path.read_text(encoding="utf-8"))


# -------------------------------------------------------------------------------------------------- records


@dataclass(frozen=True)
class DsertRecord:
    """One labelled DSERT frame of one camera. Boxes are COCO ``xywh`` in frame px, in ``label.pkl`` order."""

    image_id: int
    file_name: str  # relative to the dataset root, e.g. "Fog/2025_04_16_06_45_43/rectified_THERMAL_L/0012.png"
    path: Path  # absolute
    width: int  # frame size (frame_size under fov="common", native under "full")
    height: int
    boxes: np.ndarray  # float32 [N, 4]
    labels: np.ndarray  # int64 [N], 0..2
    ann_ids: np.ndarray  # int64 [N]
    object_ids: np.ndarray  # int64 [N], track id (local to the sequence, shared by both cameras)
    distances: np.ndarray  # float32 [N], horizontal distance of the 3D box centre (Livox frame), m
    ignore_boxes: np.ndarray  # float32 [0, 4]: DSERT has no ignore class (kept for the shared data module)
    sequence: str  # "Weather/YYYY_MM_DD_hh_mm_ss"
    weather: str
    light: str
    frame_idx: int
    time_stamp_ns: int  # UTC epoch
    crop_box: tuple[int, int, int, int]  # native (left, top, w, h) the frame was cut from
    native_size: tuple[int, int]  # (W, H)


class DsertSplit:
    """Parsed metadata of one (modality, split) of DSERT-RoLL: records by ``image_id``, no pixels.

    Duck-type compatible with ``CmhtSplit`` / ``KaistSplit`` for ``FlirDetectionDataset`` and the KAIST data module.
    ``n_hidden``: boxes of 3D objects this camera does not see; ``n_outside_fov``: visible natively but dropped by
    the crop (always 0 under ``fov="full"``).
    """

    dataset = "dsert"
    class_names: tuple[str, ...] = DSERT_CLASS_NAMES
    # per-image keys save_detections copies into detections files (per-condition scoring offline, 2026-12-14)
    detection_image_fields: tuple[str, ...] = ("sequence", "weather", "light", "frame_idx")

    def __init__(self, modality: Modality, split: str, root: Path, records: list[DsertRecord], *,
                 fov: FovMode = "common", frame_size: tuple[int, int] = FRAME_SIZE, n_hidden: int = 0,
                 n_outside_fov: int = 0, class_names: tuple[str, ...] = DSERT_CLASS_NAMES) -> None:
        if modality not in get_args(Modality):
            raise ValueError(f"Unknown modality {modality!r}; expected one of {list(get_args(Modality))}")
        if tuple(class_names) not in (DSERT_CLASS_NAMES, DSERT_MERGED_CLASS_NAMES):
            raise ValueError(f"class_names must be {DSERT_CLASS_NAMES} or {DSERT_MERGED_CLASS_NAMES}, got {class_names}")
        self.class_names = tuple(class_names)
        self.modality = modality
        self.split = split
        self.root = root
        self.records = records
        self.fov = fov
        self.frame_size = tuple(frame_size)
        self.n_hidden = n_hidden
        self.n_outside_fov = n_outside_fov
        self._by_id = {r.image_id: r for r in records}
        if len(self._by_id) != len(records):
            raise ValueError("duplicate image_id in records")

    @classmethod
    def load(cls, modality: Modality, split: DsertSplitName, root: Path | None = None, *, fov: FovMode = "common",
             frame_size: tuple[int, int] = FRAME_SIZE, split_set: Mapping | None = None,
             sequences: Iterable[str] | None = None, merge_bike: bool = False,
             ignore_bike: bool = False) -> DsertSplit:
        """Every labelled frame of the sequences of ``split`` (``sequences`` restricts them). No image I/O.

        ``merge_bike=True``: bike boxes become pedestrian boxes (label 1); classes ``DSERT_MERGED_CLASS_NAMES``.
        ``ignore_bike=True`` (2026-12-15): bike boxes become ``ignore_boxes`` (no target, crowd in GT); same classes.
        """
        if merge_bike and ignore_bike:
            raise ValueError("merge_bike and ignore_bike are exclusive")
        if modality not in get_args(Modality):
            raise ValueError(f"Unknown modality {modality!r}; expected one of {list(get_args(Modality))}")
        if split not in get_args(DsertSplitName):
            raise ValueError(f"Unknown split {split!r}; expected one of {list(get_args(DsertSplitName))}")
        root = dsert_root() if root is None else Path(root)
        doc = load_split_set() if split_set is None else split_set
        seq_no = {s: k + 1 for k, s in enumerate(doc["sequences"])}
        chosen = doc["splits"][split]
        if sequences is not None:
            wanted = set(sequences)
            unknown = wanted - set(chosen)
            if unknown:
                raise ValueError(f"sequences not in {split}: {sorted(unknown)[:3]}")
            chosen = [s for s in chosen if s in wanted]
        crop = fov_crop(modality, fov)
        size = tuple(frame_size) if fov == "common" else NATIVE_SIZE[modality]
        records, n_hidden, n_outside = [], 0, 0
        for s in chosen:
            lab = sequence_label(root, s)
            meta = lab["meta"]
            native = tuple(int(v) for v in meta["calibration"]["Thermal_L" if modality == "thermal" else "RGB_L"]["shape"])
            if native != NATIVE_SIZE[modality]:
                raise ValueError(f"{s}: {modality} shape {native} != {NATIVE_SIZE[modality]}")
            for i, f in enumerate(lab["info"]):
                frame_idx = int(f["frame_idx"])
                if frame_idx != i or frame_idx >= _MAX_FRAMES:
                    raise ValueError(f"{s}: frame_idx {f['frame_idx']!r} at position {i}")
                a = f["annos"]
                names = [str(n) for n in a["name"]]
                unknown = set(names) - set(SOURCE_TO_LABEL)
                if unknown:
                    raise ValueError(f"{s}/{frame_idx}: unknown DSERT classes {sorted(unknown)}")
                raw = np.asarray(a[BOX_KEYS[modality]], dtype=np.float64).reshape(-1, 4)
                natively_visible = (raw[:, 2] > 1) & (raw[:, 3] > 1)
                boxes, keep = map_boxes(raw, crop, size)
                n_hidden += int((~natively_visible).sum())
                n_outside += int((natively_visible & ~keep).sum())
                if len(names) >= _MAX_OBJECTS:
                    raise ValueError(f"{s}/{frame_idx}: {len(names)} objects exceed the ann_id scheme")
                image_id = seq_no[s] * _MAX_FRAMES + frame_idx
                loc = np.asarray(a["location"], dtype=np.float64).reshape(-1, 3)
                is_bike = np.array([SOURCE_TO_LABEL[n] == 2 for n in names], dtype=bool).reshape(-1)
                ign = np.flatnonzero(keep & is_bike) if ignore_bike else np.zeros(0, dtype=np.int64)
                idx = np.flatnonzero(keep & ~is_bike) if ignore_bike else np.flatnonzero(keep)
                file_name = str(f["sensor"][PATH_KEYS[modality]])
                records.append(DsertRecord(
                    image_id=image_id, file_name=file_name, path=(root / file_name).resolve(),
                    width=int(size[0]), height=int(size[1]), boxes=boxes[idx],
                    labels=np.array([_label(names[k], merge_bike) for k in idx], dtype=np.int64),
                    ann_ids=image_id * _MAX_OBJECTS + idx.astype(np.int64),
                    object_ids=np.asarray(a["obj_ids"], dtype=np.int64)[idx],
                    distances=np.hypot(loc[idx, 0], loc[idx, 1]).astype(np.float32),
                    ignore_boxes=np.asarray(boxes[ign], dtype=np.float32).reshape(-1, 4), sequence=s,
                    weather=str(meta["weather"]), light=str(meta["light"]), frame_idx=frame_idx,
                    time_stamp_ns=int(f["time_stamp"]), crop_box=crop, native_size=NATIVE_SIZE[modality]))
        records.sort(key=lambda r: r.image_id)
        return cls(modality, split, root, records, fov=fov, frame_size=frame_size, n_hidden=n_hidden,
                   n_outside_fov=n_outside,
                   class_names=DSERT_MERGED_CLASS_NAMES if merge_bike or ignore_bike else DSERT_CLASS_NAMES)

    @property
    def label_to_category_id(self) -> dict[int, int]:
        """Label → COCO category id: ``{0: 1, 1: 2, 2: 3}`` (``{0: 1, 1: 2}`` with ``merge_bike``)."""
        return {k: k + 1 for k in range(len(self.class_names))}

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[DsertRecord]:
        return iter(self.records)

    def by_image_id(self, image_id: int) -> DsertRecord:
        """The record with this ``image_id``. Raises ``KeyError`` if it is not in this split."""
        try:
            return self._by_id[image_id]
        except KeyError:
            raise KeyError(f"image_id {image_id} not in DSERT {self.modality}/{self.split}") from None

    def image_ids(self) -> np.ndarray:
        """``int64 [N]``, ascending."""
        return np.array([r.image_id for r in self.records], dtype=np.int64)

    def sequences(self) -> list[str]:
        """The sequences with at least one record, sorted."""
        return sorted({r.sequence for r in self.records})

    def subset(self, image_ids: Iterable[int]) -> DsertSplit:
        """A copy restricted to ``image_ids`` (order kept ascending). ``KeyError`` on unknown ids."""
        wanted = {self.by_image_id(int(i)).image_id for i in image_ids}
        return DsertSplit(self.modality, self.split, self.root, [r for r in self.records if r.image_id in wanted],
                          fov=self.fov, frame_size=self.frame_size, n_hidden=self.n_hidden,
                          n_outside_fov=self.n_outside_fov, class_names=self.class_names)

    def image_dataset(self, transform: Callable[[np.ndarray], Any] | None = None) -> DsertImageDataset:
        """``DsertImageDataset(self, transform)``: the pixel reader for this split."""
        return DsertImageDataset(self, transform)

    def to_coco_gt(self, area: Literal["normalised", "native"] = "normalised") -> dict:
        """COCO ground truth over ``class_names`` (vehicle / pedestrian / bike = ids 1..3). JSON-serialisable.

        Ignore boxes (``ignore_bike``) are emitted once per category with ``iscrowd: 1`` (COCOeval matches crowd only
        within a category), ids ``(c + 1)·10⁸ + image_id·100 + j``, above every object id.

        ``normalised`` areas are rescaled to a 640×512 frame from the **record's frame** (TechStack §3.4): under
        ``fov="common"`` both cameras' frames cover the same scene, so their size buckets hold the same objects.
        """
        if area not in ("normalised", "native"):
            raise ValueError(f"Unknown area {area!r}; expected 'normalised' or 'native'")
        images, annotations = [], []
        label_to_cat = self.label_to_category_id
        for r in self.records:
            images.append({"id": int(r.image_id), "file_name": r.file_name,
                           "width": int(r.width), "height": int(r.height)})
            for b, lab, aid in zip(r.boxes, r.labels, r.ann_ids):
                bw, bh = float(b[2]), float(b[3])
                annotations.append({"id": int(aid), "image_id": int(r.image_id),
                                    "category_id": label_to_cat[int(lab)],
                                    "bbox": [float(v) for v in b],
                                    "area": normalised_area(bw, bh, r.width, r.height) if area == "normalised"
                                    else bw * bh, "iscrowd": 0})
            for j, b in enumerate(r.ignore_boxes):
                bw, bh = float(b[2]), float(b[3])
                for c, cid in enumerate(label_to_cat.values()):
                    annotations.append({"id": (c + 1) * _CROWD_ID_OFFSET + int(r.image_id) * _MAX_OBJECTS + j,
                                        "image_id": int(r.image_id), "category_id": cid,
                                        "bbox": [float(v) for v in b],
                                        "area": normalised_area(bw, bh, r.width, r.height) if area == "normalised"
                                        else bw * bh, "iscrowd": 1})
        categories = [{"id": label_to_cat[k], "name": n} for k, n in enumerate(self.class_names)]
        return {"images": images, "annotations": annotations, "categories": categories}


def _label(name: str, merge_bike: bool) -> int:
    """The training label of a DSERT class name; with ``merge_bike`` bike (2) becomes pedestrian (1)."""
    lab = SOURCE_TO_LABEL[name]
    return 1 if merge_bike and lab == 2 else lab


def train_eval_ids(split: DsertSplit, stride: int) -> list[int]:
    """Every ``stride``-th labelled frame of each sequence of ``split`` (the first included), ascending ids."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    by_seq: dict[str, list[int]] = {}
    for r in split.records:
        by_seq.setdefault(r.sequence, []).append(r.image_id)
    return sorted(i for ids in by_seq.values() for i in sorted(ids)[::stride])


class DsertImageDataset(Dataset):
    """Lazily decoded frames of a ``DsertSplit``: native image → crop → resize to the frame size (PIL bilinear).

    ``__getitem__(i)`` → ``{"image": transform(img) | img, "image_id": int}`` with ``img`` ``uint8 [H, W, 3]``
    (rgb) or ``uint8 [H, W]`` (thermal: the PNG's first channel; all three are identical). The native size is
    checked. No file handle stays open, so the dataset pickles for workers.
    """

    def __init__(self, split: DsertSplit, transform: Callable[[np.ndarray], Any] | None = None) -> None:
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, i: int) -> dict:
        r = self.split.records[i]
        with Image.open(r.path) as im:
            if im.size != r.native_size:
                raise ValueError(f"{r.path}: decoded size {im.size} != {r.native_size}")
            if self.split.modality == "rgb":
                im = im.convert("RGB")
            else:
                arr = np.asarray(im)
                im = Image.fromarray(arr if arr.ndim == 2 else np.ascontiguousarray(arr[..., 0]))
            left, top, cw, ch = r.crop_box
            if (r.width, r.height) != (cw, ch) or (left, top) != (0, 0):
                im = im.resize((r.width, r.height), Image.BILINEAR, box=(left, top, left + cw, top + ch))
            img = np.array(im, dtype=np.uint8)
        return {"image": self.transform(img) if self.transform else img, "image_id": r.image_id}
