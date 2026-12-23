"""DSERT-RoLL (2026-12-10): safe label loading, common field of view, split set, readers, data module, training
configs, launcher and the ``dsert-roll`` staging entry.

CPU tests build a tiny synthetic dataset in the release layout (``label.pkl`` pickles of numpy arrays, 1920×1200
JPEG / 480×384 3-channel PNG frames). ``data`` tests check the real download under ``$IRWM_DATA_ROOT``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from irwm.data.detection import DsertDetectionDataModule, FlirDetectionDataset
from irwm.data.dsert import (
    COMMON_FOV_CROP,
    DSERT_CLASS_NAMES,
    DSERT_MERGED_CLASS_NAMES,
    FRAME_SIZE,
    NATIVE_SIZE,
    DsertSplit,
    build_split_set,
    calibration_homography,
    derive_common_fov_crops,
    dump_split_set,
    load_label,
    map_boxes,
    read_official_split,
    split_set_path,
    train_eval_ids,
    write_split_set,
)
from irwm.utils.paths import repo_root

REPO = repo_root()
PROJECT = REPO / "projects" / "detection"
K_RGB = [[1473.5, 0.0, 960.0], [0.0, 1473.5, 600.0], [0.0, 0.0, 1.0]]
K_T = [[439.0, 0.0, 240.0], [0.0, 439.0, 192.0], [0.0, 0.0, 1.0]]


def _calibration() -> dict:
    eye = np.eye(4)
    return {"RGB_L": {"intrinsic": np.array(K_RGB), "shape": np.array([1920, 1200])},
            "Thermal_L": {"intrinsic": np.array(K_T), "extrinsic": eye.copy(), "shape": np.array([480, 384])},
            "Livox": {"RGB_L": eye.copy(), "Thermal_L": eye.copy()}}


# ----------------------------------------------------------------------------------------- synthetic data

# (class, obj_id, rgb xywh, thermal xywh, location) of frame 0 of every sequence; frame 1 is empty, frame 2
# repeats frame 0. Common-FOV crops: rgb (259, 0, 1591, 1200), thermal (7, 15, 467, 354).
OBJECTS = [
    ("Vehicle", 1, [400, 300, 200, 100], [100, 100, 60, 30], [20.0, 0.0, 0.0]),   # inside both crops
    ("Pedestrian", 2, [50, 400, 100, 200], [0, 0, 0, 0], [8.0, 6.0, 0.0]),        # rgb: left strip; thermal: hidden
    ("Bike", 3, [200, 500, 100, 50], [0, 200, 20, 20], [3.0, 4.0, 0.0]),          # straddles both left crop edges
    ("Vehicle", 4, [0, 0, 0, 0], [100, 5, 30, 20], [30.0, 0.0, 0.0]),             # rgb hidden; thermal: top edge
]
SEQS = {  # sequence -> (weather, light, official split)
    "Clear/2025_04_01_15_33_39": ("Clear", "Normal", "train"),
    "Clear/2025_04_01_15_37_31": ("Clear", "Normal", "train"),
    "Clear/2025_04_01_15_38_05": ("Clear", "Normal", "train"),
    "Fog/2025_04_15_07_10_51": ("Fog", "Over_Expose", "train"),
    "Clear/2025_04_01_16_03_50": ("Clear", "Normal", "val"),
}


def _annos(objs) -> dict:
    n = len(objs)
    return {"name": np.array([o[0] for o in objs], dtype="<U10"), "obj_ids": np.array([o[1] for o in objs], dtype=np.int64),
            "dimensions": np.ones((n, 3)), "location": np.array([o[4] for o in objs], dtype=np.float64).reshape(n, 3),
            "heading_angles": np.zeros(n), "gt_boxes_livox": np.zeros((n, 9)),
            "gt_boxes_rgb": np.array([o[2] for o in objs], dtype=np.float64).reshape(n, 4),
            "gt_boxes_thermal": np.array([o[3] for o in objs], dtype=np.float64).reshape(n, 4),
            "gt_boxes_event": np.zeros((n, 4))}


def make_dsert(root: Path, n_frames: int = 3) -> Path:
    """The synthetic release under ``root`` (images only for the first ``n_frames`` frames of each sequence)."""
    (root / "split").mkdir(parents=True)
    for name in ("train", "val"):  # with a duplicate and a blank line, as in the release
        seqs = [s for s, v in SEQS.items() if v[2] == name]
        (root / "split" / f"{name}.txt").write_text("\n".join(seqs + seqs[:1]) + "\n\n")
    for s, (weather, light, _) in SEQS.items():
        d = root / s
        (d / "rectified_crop_RGB_L").mkdir(parents=True)
        (d / "rectified_THERMAL_L").mkdir()
        info = []
        for i in range(n_frames):
            objs = [] if i == 1 else OBJECTS
            info.append({"time_stamp": 1_743_489_219_000_000_000 + i * 98_400_000, "sample_idx": i,
                         "frame_idx": f"{i:04d}", "sequence_name": s.split("/")[1],
                         "sensor": {"rgb_left_path": f"{s}/rectified_crop_RGB_L/{i:04d}.jpg",
                                    "thermal_left_path": f"{s}/rectified_THERMAL_L/{i:04d}.png"},
                         "pose": np.eye(4), "annos": _annos(objs)})
            rgb = np.zeros((1200, 1920, 3), dtype=np.uint8)
            rgb[300:400, 400:600] = (255, 0, 0)  # object 1's box
            Image.fromarray(rgb).save(d / "rectified_crop_RGB_L" / f"{i:04d}.jpg", quality=95)
            th = np.full((384, 480), 20, dtype=np.uint8)
            th[177:207, 247:287] = 230
            Image.fromarray(np.stack([th] * 3, axis=-1)).save(d / "rectified_THERMAL_L" / f"{i:04d}.png")
        # an unlabelled extra image after the last labelled frame (as in 7 real sequences): never indexed
        Image.fromarray(np.zeros((384, 480, 3), dtype=np.uint8)).save(d / "rectified_THERMAL_L" / f"{n_frames:04d}.png")
        label = {"meta": {"weather": weather, "light": light, "sequence_len": n_frames,
                          "calibration": _calibration()}, "info": info}
        with open(d / "label.pkl", "wb") as f:
            pickle.dump(label, f)
    return root


@pytest.fixture
def dsert(tmp_path):
    from irwm.data.dsert import build_split_set_from_data

    root = make_dsert(tmp_path / "dsert-roll")
    return root, build_split_set_from_data(root)


# ------------------------------------------------------------------------------------------ label loading


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_safe_unpickler_blocks_globals(tmp_path):
    p = tmp_path / "label.pkl"
    p.write_bytes(pickle.dumps({"meta": _Evil()}))
    with pytest.raises(pickle.UnpicklingError, match="blocked global"):
        load_label(p)
    p.write_bytes(pickle.dumps({"a": np.arange(3), "b": np.array(["Vehicle"]), "c": np.float64(1.5)}))
    d = load_label(p)
    assert d["a"].tolist() == [0, 1, 2] and d["b"][0] == "Vehicle" and d["c"] == 1.5


def test_official_split_dedup(dsert):
    root, _ = dsert
    off = read_official_split(root)
    assert len(off["train"]) == 4 and len(off["val"]) == 1


# ---------------------------------------------------------------------------------------------- geometry


def test_map_boxes_clip_visibility_scale():
    crop, size = (259, 0, 1591, 1200), (560, 448)
    boxes = np.array([[400, 300, 200, 100], [50, 400, 100, 200], [200, 500, 100, 50], [0, 0, 0, 0],
                      [258.5, 10, 1.4, 50]], dtype=np.float64)
    out, keep = map_boxes(boxes, crop, size)
    assert keep.tolist() == [True, False, True, False, False]  # outside, hidden, and 0.9 px after clipping
    sx, sy = 560 / 1591, 448 / 1200
    np.testing.assert_allclose(out[0], [(400 - 259) * sx, 300 * sy, 200 * sx, 100 * sy], rtol=1e-6)
    np.testing.assert_allclose(out[2], [0, 500 * sy, 41 * sx, 50 * sy], rtol=1e-6)
    assert (out[~keep] == 0).all()


def test_common_fov_from_calibration():
    cal = _calibration()
    s = 439.0 / 1473.5
    np.testing.assert_allclose(calibration_homography(cal), [[s, 0, 240 - 960 * s], [0, s, 192 - 600 * s], [0, 0, 1]])
    crops = derive_common_fov_crops([cal])
    # thermal footprint in RGB: x = 960 ± 240 / s; RGB covers thermal y = 192 ± 600 s (and all of its width)
    x0, x1 = int(np.ceil(960 - 240 / s)), int(np.floor(960 + 240 / s))
    assert crops["rgb"] == (x0, 0, x1 - x0, 1200)
    tx0, tx1 = int(np.ceil(240 + (x0 - 960) * s)), int(np.floor(240 + (x1 - 960) * s))
    ty0, ty1 = int(np.ceil(192 - 600 * s)), int(np.floor(192 + 600 * s))
    assert crops["thermal"] == (tx0, ty0, tx1 - tx0, ty1 - ty0)
    # aspect ratios agree (same scene region in both cameras)
    assert crops["rgb"][2] / crops["rgb"][3] == pytest.approx(crops["thermal"][2] / crops["thermal"][3], rel=0.01)


# ------------------------------------------------------------------------------------------------- splits


def test_build_split_set_rule_and_write_once(tmp_path):
    train = [f"Clear/s{k:02d}" for k in range(20)] + ["Fog/f0", "Fog/f1", "Fog/f2", "Heavy_Snow/h0", "Heavy_Snow/h1"]
    val = ["Clear/t0", "Fog/t1"]
    strata = {s: (s.split("/")[0], "Normal") for s in train + val}
    doc = build_split_set({"train": train, "val": val}, strata, {s: 100 for s in train + val})
    sp = doc["splits"]
    assert sp["test"] == sorted(val)
    clear_val = [s for s in sp["val"] if s.startswith("Clear")]
    assert len(clear_val) == 3  # round(0.15 * 20)
    assert len([s for s in sp["val"] if s.startswith("Fog")]) == 1  # max(1, round(0.45))
    assert not [s for s in sp["val"] if s.startswith("Heavy_Snow")]  # 2 < VAL_MIN_STRATUM: stays in train
    assert set(sp["train"]) | set(sp["val"]) == set(train) and not set(sp["train"]) & set(sp["val"])
    assert doc["n_frames"] == {"train": 2100, "val": 400, "test": 200}
    assert build_split_set({"train": train[::-1], "val": val}, strata, {s: 100 for s in train + val}) == doc
    p = tmp_path / "s.json"
    assert write_split_set(doc, p) and not write_split_set(doc, p)
    doc2 = json.loads(json.dumps(doc))
    doc2["val_fraction"] = 0.2
    with pytest.raises(FileExistsError):
        write_split_set(doc2, p)


# ------------------------------------------------------------------------------------------------ readers


def test_split_load_common_fov(dsert):
    root, doc = dsert
    assert doc["n_sequences"] == {"train": 3, "val": 1, "test": 1}  # Clear/Normal: 3 of 3 -> 1 to val
    rgb = DsertSplit.load("rgb", "train", root, split_set=doc)
    th = DsertSplit.load("thermal", "train", root, split_set=doc)
    assert len(rgb) == len(th) == 3 * 3  # 3 labelled frames per sequence; the extra image is not indexed
    assert rgb.image_ids().tolist() == th.image_ids().tolist()  # same id = same instant in both cameras
    r0, t0 = rgb.records[0], th.records[0]
    assert r0.image_id == (doc["sequences"].index(r0.sequence) + 1) * 1000
    assert (r0.width, r0.height) == FRAME_SIZE == (t0.width, t0.height)
    assert r0.crop_box == COMMON_FOV_CROP["rgb"] and r0.native_size == NATIVE_SIZE["rgb"]
    # rgb: vehicle 1 + bike 3 kept; pedestrian 2 outside the crop, vehicle 4 hidden
    assert r0.object_ids.tolist() == [1, 3] and r0.labels.tolist() == [0, 2]
    assert r0.ann_ids.tolist() == [r0.image_id * 100 + 0, r0.image_id * 100 + 2]
    # thermal: vehicle 1, bike 3 (x 7..20), vehicle 4 (y 15..25) kept; pedestrian 2 hidden
    assert t0.object_ids.tolist() == [1, 3, 4] and t0.labels.tolist() == [0, 2, 0]
    l, t, cw, ch = COMMON_FOV_CROP["thermal"]
    sx, sy = FRAME_SIZE[0] / cw, FRAME_SIZE[1] / ch
    np.testing.assert_allclose(t0.boxes[1], [0, (200 - t) * sy, (20 - l) * sx, 20 * sy], rtol=1e-5)
    np.testing.assert_allclose(t0.boxes[2], [(100 - l) * sx, 0, 30 * sx, 10 * sy], rtol=1e-5)
    np.testing.assert_allclose(t0.distances, [20.0, 5.0, 30.0])
    assert len(rgb.records[1].boxes) == 0 and rgb.records[1].ignore_boxes.shape == (0, 4)
    assert (rgb.n_hidden, rgb.n_outside_fov) == (6, 6) and (th.n_hidden, th.n_outside_fov) == (6, 0)
    assert r0.weather == "Clear" and r0.light == "Normal" and r0.frame_idx == 0
    full = DsertSplit.load("rgb", "train", root, fov="full", split_set=doc)
    assert (full.records[0].width, full.records[0].height) == (1920, 1200)
    assert full.records[0].object_ids.tolist() == [1, 2, 3] and full.n_outside_fov == 0
    np.testing.assert_allclose(full.records[0].boxes[0], OBJECTS[0][2])
    with pytest.raises(ValueError, match="sequences not in"):
        DsertSplit.load("rgb", "train", root, split_set=doc, sequences=doc["splits"]["test"])


def test_coco_gt_round_trip(dsert):
    from irwm.detection.coco_val import coco_map

    root, doc = dsert
    sp = DsertSplit.load("thermal", "train", root, split_set=doc)
    gt = sp.to_coco_gt()
    assert [c["name"] for c in gt["categories"]] == list(DSERT_CLASS_NAMES)
    assert all(a["iscrowd"] == 0 for a in gt["annotations"])
    ids = [a["id"] for a in gt["annotations"]]
    assert len(ids) == len(set(ids))
    a0 = gt["annotations"][0]
    assert a0["area"] == pytest.approx(a0["bbox"][2] * a0["bbox"][3] * (640 * 512) / (560 * 448))
    dets = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 0.9}
            for a in gt["annotations"]]
    m = coco_map(gt, dets, class_names=DSERT_CLASS_NAMES)
    assert m["AP_vehicle"] == pytest.approx(1.0) and m["AP_bike"] == pytest.approx(1.0)
    fp = dets + [{"image_id": sp.records[1].image_id, "category_id": 1, "bbox": [10, 10, 50, 50], "score": 0.95}]
    assert coco_map(gt, fp, class_names=DSERT_CLASS_NAMES)["AP_vehicle"] < 1.0
    sub = sp.subset([sp.records[0].image_id])
    assert len(sub) == 1 and sub.fov == "common"
    assert train_eval_ids(sp, 2) == sorted(i for s in sp.sequences()
                                           for i in [r.image_id for r in sp.records if r.sequence == s][::2])


def test_merge_bike(dsert):
    """merge_bike (2026-12-11): bike boxes become pedestrian boxes; 2 classes everywhere downstream."""
    from irwm.detection.coco_val import coco_map

    root, doc = dsert
    full = DsertSplit.load("thermal", "train", root, split_set=doc)
    merged = DsertSplit.load("thermal", "train", root, split_set=doc, merge_bike=True)
    assert merged.class_names == DSERT_MERGED_CLASS_NAMES and full.class_names == DSERT_CLASS_NAMES
    assert merged.label_to_category_id == {0: 1, 1: 2}
    for a, b in zip(full.records, merged.records):  # same boxes and objects, only bike -> pedestrian
        np.testing.assert_array_equal(a.boxes, b.boxes)
        assert a.object_ids.tolist() == b.object_ids.tolist()
        assert b.labels.tolist() == [1 if lab == 2 else lab for lab in a.labels.tolist()]
    assert merged.records[0].labels.tolist() == [0, 1, 0]  # vehicle, bike -> pedestrian, vehicle
    assert merged.subset([merged.records[0].image_id]).class_names == DSERT_MERGED_CLASS_NAMES
    gt = merged.to_coco_gt()
    assert [c["name"] for c in gt["categories"]] == ["vehicle", "pedestrian"]
    assert {a["category_id"] for a in gt["annotations"]} == {1, 2}
    dets = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 0.9}
            for a in gt["annotations"]]
    m = coco_map(gt, dets, class_names=DSERT_MERGED_CLASS_NAMES)
    assert m["AP_pedestrian"] == pytest.approx(1.0) and "AP_bike" not in m
    dm = DsertDetectionDataModule(modality="rgb", root=root, split_set=doc, batch_size=1, merge_bike=True)
    dm.setup()
    assert dm.class_names == DSERT_MERGED_CLASS_NAMES and dm.label_to_category_id == {0: 1, 1: 2}
    assert dm.train_set.split.class_names == DSERT_MERGED_CLASS_NAMES
    assert [c["name"] for c in dm.val_gt["categories"]] == ["vehicle", "pedestrian"]


def test_ignore_bike(dsert):
    """ignore_bike (2026-12-15): bike boxes become ignore regions (no target, crowd in GT); 2 classes."""
    from irwm.detection.coco_val import coco_map

    root, doc = dsert
    full = DsertSplit.load("thermal", "train", root, split_set=doc)
    ign = DsertSplit.load("thermal", "train", root, split_set=doc, ignore_bike=True)
    assert ign.class_names == DSERT_MERGED_CLASS_NAMES and ign.label_to_category_id == {0: 1, 1: 2}
    n_bike = 0
    for a, b in zip(full.records, ign.records):
        bike = a.labels == 2
        n_bike += int(bike.sum())
        np.testing.assert_array_equal(b.boxes, a.boxes[~bike])
        np.testing.assert_array_equal(b.ignore_boxes, a.boxes[bike].astype(np.float32))
        assert b.labels.tolist() == a.labels[~bike].tolist() and 2 not in b.labels.tolist()
    assert n_bike > 0
    assert ign.records[0].labels.tolist() == [0, 0] and len(ign.records[0].ignore_boxes) == 1
    gt = ign.to_coco_gt()
    crowd = [a for a in gt["annotations"] if a["iscrowd"]]
    assert len(crowd) == 2 * n_bike and {a["category_id"] for a in crowd} == {1, 2}
    ids = [a["id"] for a in gt["annotations"]]
    assert len(ids) == len(set(ids))
    # a detection on a bike is neither TP nor FP: AP stays 1 with or without it
    dets = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 0.9}
            for a in gt["annotations"] if not a["iscrowd"]]
    on_bike = [{"image_id": a["image_id"], "category_id": 2, "bbox": a["bbox"], "score": 0.95}
               for a in crowd if a["category_id"] == 2]
    assert coco_map(gt, dets + on_bike, class_names=DSERT_MERGED_CLASS_NAMES)["AP"] == pytest.approx(
        coco_map(gt, dets, class_names=DSERT_MERGED_CLASS_NAMES)["AP"])
    with pytest.raises(ValueError, match="exclusive"):
        DsertSplit.load("thermal", "train", root, split_set=doc, merge_bike=True, ignore_bike=True)
    dm = DsertDetectionDataModule(modality="rgb", root=root, split_set=doc, batch_size=1, ignore_bike=True)
    dm.setup()
    assert dm.class_names == DSERT_MERGED_CLASS_NAMES and dm.train_set.split.class_names == DSERT_MERGED_CLASS_NAMES
    assert any(a["iscrowd"] for a in dm.val_gt["annotations"]) or not any(
        len(r.ignore_boxes) for r in dm.val_set.split.records)


def test_image_dataset_crop_and_resize(dsert):
    root, doc = dsert
    th = DsertSplit.load("thermal", "train", root, split_set=doc)
    img = th.image_dataset()[0]["image"]
    assert img.shape == (448, 560) and img.dtype == np.uint8
    l, t, cw, ch = COMMON_FOV_CROP["thermal"]
    sx, sy = 560 / cw, 448 / ch
    cy, cx = round((192 - t) * sy), round((267 - l) * sx)  # centre of the bright square (y 177..207, x 247..287)
    assert img[cy, cx] > 200 and img[5, 5] < 40
    rgb = DsertSplit.load("rgb", "train", root, split_set=doc)
    im = rgb.image_dataset()[0]["image"]
    assert im.shape == (448, 560, 3)
    b = rgb.records[0].boxes[0]  # object 1's box was painted red: the mapped box covers it
    y, x = int(b[1] + b[3] / 2), int(b[0] + b[2] / 2)
    assert im[y, x, 0] > 200 and im[y, x, 2] < 60
    ds = FlirDetectionDataset(rgb, policy="native")
    item = ds[0]
    assert tuple(item["image"].shape) == (3, 448, 560)
    assert item["geometry"].crop_box == (0, 0, 560, 448)  # native is an identity on the common-FOV frame
    np.testing.assert_allclose(item["boxes"][0].numpy(), [b[0], b[1], b[0] + b[2], b[1] + b[3]], rtol=1e-5)


def test_data_module(dsert):
    root, doc = dsert
    dm = DsertDetectionDataModule(modality="thermal", root=root, split_set=doc, batch_size=2, empty_ratio="all",
                                  train_eval_stride=1)
    dm.setup()
    assert dm.n_positive == 6 and dm.n_empty_pool == 3 and dm.n_ignore_only == 0 and dm.train_epoch_size == 9
    assert len(dm.val_set) == 3 and dm.val_variants == {}
    assert len(dm.val_subsets["nonempty"]["image_ids"]) == 2 and len(dm.val_negatives["empty"]) == 1
    assert dm.class_names == DSERT_CLASS_NAMES and dm.label_to_category_id == {0: 1, 1: 2, 2: 3}
    batch = next(iter(dm.train_dataloader()))
    assert batch["images"].shape == (2, 3, 448, 560)
    strided = DsertDetectionDataModule(modality="rgb", root=root, split_set=doc, batch_size=1, empty_ratio="all",
                                       train_stride=2, train_eval_stride=1)
    strided.setup()
    assert strided.n_positive + strided.n_empty_pool == 3 * 2  # frames 0 and 2 of each sequence
    assert len(strided.train_eval_set) == 6
    one = DsertDetectionDataModule(modality="rgb", root=root, split_set=doc, batch_size=1,
                                   sequences=[doc["splits"]["train"][0], doc["splits"]["val"][0]])
    one.setup()
    assert one.n_positive == 2 and len(one.val_set) == 3
    with pytest.raises(ValueError, match="fov"):
        DsertDetectionDataModule(modality="rgb", fov="wide")


@pytest.mark.parametrize("merge_bike", [False, True])
def test_validate_three_classes(dsert, tmp_path, merge_bike):
    """A real CPU ``Trainer.validate`` of a reduced DINO head (stub encoder) on the DSERT data module
    (3 classes, or 2 with ``merge_bike``)."""
    import lightning as L
    import torch
    import torch.nn.functional as F
    from lightning.pytorch.loggers import CSVLogger
    from torch import nn

    from irwm.detection.detrex_adapter import select_msda
    from irwm.detection.lightning import DetectorModule

    class StubEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(0)
            self.proj = nn.Linear(3, 1152)
            self.requires_grad_(False)

        def encode(self, x):
            with torch.no_grad():
                return self.proj(F.avg_pool2d(x, 14).permute(0, 2, 3, 1)).float().permute(0, 3, 1, 2).contiguous()

    select_msda("auto")
    root, doc = dsert
    dm = DsertDetectionDataModule(modality="rgb", root=root, split_set=doc, batch_size=2, empty_ratio="all",
                                  train_eval_stride=1, merge_bike=merge_bike)
    dm.setup()
    names = DSERT_MERGED_CLASS_NAMES if merge_bike else DSERT_CLASS_NAMES
    reduced = {"num_queries": 100, "dn_number": 10, "transformer.encoder.num_layers": 1,
               "transformer.decoder.num_layers": 2}
    m = DetectorModule(detector={"in_channels": 1152, "in_proj": None, "stem_dim": 768, "num_classes": len(names),
                                 "overrides": reduced},
                       encoder={"policy": "native", "kind": "dinopca", "precision": "fp16",
                                "hub_version": "dinof_release", "attention": "sdpa"},
                       optim={"lr": 1e-4, "betas": [0.9, 0.999], "weight_decay": 1e-4, "backbone_lr_factor": 1.0,
                              "lr_drop_epoch": 15},
                       encoder_module=StubEncoder(), val_gt=dm.val_gt, class_names=list(names),
                       label_to_category_id=dm.label_to_category_id, val_variants=dm.val_variants,
                       extra_eval=dm.extra_eval(), val_subsets=dm.val_subsets, val_negatives=dm.val_negatives)
    m.detector.detr.select_box_nums_for_evaluation = 100
    m.metrics_dir = tmp_path / "val_metrics"
    trainer = L.Trainer(accelerator="cpu", devices=1, logger=CSVLogger(tmp_path, name="csv"),
                        enable_progress_bar=False, enable_model_summary=False)
    trainer.validate(m, datamodule=dm)
    keys = set(trainer.callback_metrics)
    for prefix in ("val", "train_eval"):
        assert {f"{prefix}/AP", f"{prefix}/AP50", f"{prefix}/AP_vehicle", f"{prefix}/AP_pedestrian",
                f"{prefix}_nonempty/AP"} <= keys, sorted(keys)
        assert (f"{prefix}/AP_bike" in keys) == (not merge_bike)
    assert {"val_empty/FPPI@0.3"} <= keys


# ----------------------------------------------------------------------------------- configs and launcher


def _compose(overrides: list[str]):
    with initialize_config_dir(config_dir=str(PROJECT / "conf"), version_base="1.3"):
        return compose("train_dsert", overrides=overrides)


def _entry():
    spec = importlib.util.spec_from_file_location("detection_train_dsert", PROJECT / "train_dsert.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestConfigs:
    @pytest.mark.parametrize("head,modality", [("dsert_dinopca_rgb", "rgb"), ("dsert_dinopca_ir", "thermal")])
    def test_heads(self, irwm_env, head, modality):
        cfg = _compose([f"dsert={head}"])
        _entry().check_config(cfg)
        assert cfg.name == head and cfg.modality == modality and cfg.dataset == "dsert"
        assert cfg.trainer.max_epochs == 20 and cfg.optim.lr_drop_epoch == 15 and cfg.optim.lr == 1e-4
        assert cfg.trainer.check_val_every_n_epoch == 2 and cfg.optim.weight_decay == 1e-4
        assert not cfg.data.augment.enabled and cfg.data.flip_p == 0.5 and cfg.data.empty_ratio == 0.25
        assert cfg.detector.num_classes == 3 and cfg.detector.in_channels == 1152
        assert cfg.encoder.kind == "dinopca" and cfg.encoder.policy == "native" and cfg.encoder.attention == "sdpa"
        assert cfg.dsert.fov == "common" and list(cfg.dsert.frame_size) == list(FRAME_SIZE)
        assert cfg.dsert.train_stride == 1 and cfg.dsert.val_stride == 1 and cfg.dsert.sequences is None
        assert not cfg.detector.get("overrides")  # the baseline keeps the full F7 head

    @pytest.mark.parametrize("head,modality", [("dsert_dinopca_aug_rgb", "rgb"), ("dsert_dinopca_aug_ir", "thermal")])
    def test_augreg_heads(self, irwm_env, head, modality):
        cfg = _compose([f"dsert={head}"])
        _entry().check_config(cfg)
        assert cfg.name == head and cfg.modality == modality and cfg.dataset == "dsert"
        # the KAIST augreg regime, same schedule as the baseline
        assert cfg.data.augment.enabled and cfg.optim.weight_decay == 0.05
        assert cfg.trainer.max_epochs == 20 and cfg.optim.lr_drop_epoch == 15 and cfg.optim.lr == 1e-4
        ov = cfg.detector.overrides
        assert ov.num_queries == 300 and ov["transformer.encoder.num_layers"] == 3
        for k in ("encoder.attn_dropout", "encoder.ffn_dropout", "decoder.attn_dropout", "decoder.ffn_dropout"):
            assert ov[f"transformer.{k}"] == 0.1
        assert cfg.detector.num_classes == 3 and cfg.encoder.policy == "native" and cfg.dsert.fov == "common"
        kaist = OmegaConf.load(PROJECT / "conf" / "kaist_regime" / "augreg.yaml")
        dsert = OmegaConf.load(PROJECT / "conf" / "dsert_regime" / "augreg.yaml")
        assert OmegaConf.to_container(kaist) == OmegaConf.to_container(dsert)  # identical regime

    @pytest.mark.parametrize("cam,modality", [("rgb", "rgb"), ("ir", "thermal")])
    def test_finetune_heads(self, irwm_env, cam, modality):
        cfg = _compose([f"dsert=dsert_dinopca_ft2_{cam}"])
        _entry().check_config(cfg)
        assert cfg.name == f"dsert_dinopca_ft2_{cam}" and cfg.modality == modality
        assert cfg.dsert.merge_bike and cfg.detector.num_classes == 2
        assert cfg.pretrained.name == f"det_{cam}" and list(cfg.pretrained.class_map) == [2, 0]
        assert not cfg.detector.get("overrides")  # FLIR architecture unchanged: no layer / query cuts, no dropout
        assert cfg.optim.lr == 2e-5 and cfg.optim.weight_decay == 1e-4 and cfg.data.augment.enabled
        assert cfg.trainer.max_epochs == 20 and cfg.optim.lr_drop_epoch == 15

    @pytest.mark.parametrize("variant", ["aug2", "augpt2"])
    @pytest.mark.parametrize("cam,modality", [("rgb", "rgb"), ("ir", "thermal")])
    def test_merged_heads(self, irwm_env, variant, cam, modality):
        head = f"dsert_dinopca_{variant}_{cam}"
        cfg = _compose([f"dsert={head}"])
        entry = _entry()
        entry.check_config(cfg)
        assert cfg.name == head and cfg.modality == modality
        assert cfg.dsert.merge_bike and cfg.detector.num_classes == 2
        assert entry.dsert_class_names(cfg) == DSERT_MERGED_CLASS_NAMES
        assert cfg.data.augment.enabled and cfg.optim.weight_decay == 0.05 and cfg.detector.overrides.num_queries == 300
        assert cfg.trainer.max_epochs == 20 and cfg.optim.lr_drop_epoch == 15
        if variant == "augpt2":
            assert cfg.pretrained.name == f"det_{cam}" and list(cfg.pretrained.class_map) == [2, 0]
        else:
            assert cfg.pretrained.name is None

    @pytest.mark.parametrize("cam,modality", [("rgb", "rgb"), ("ir", "thermal")])
    def test_ft2clean_heads(self, irwm_env, cam, modality):
        """ft2 + no blank snow sequences in train / val + bike as ignore regions (2026-12-15)."""
        from irwm.data.dsert import load_split_set

        entry = _entry()
        cfg = _compose([f"dsert=dsert_dinopca_ft2clean_{cam}"])
        entry.check_config(cfg)
        ft2 = _compose([f"dsert=dsert_dinopca_ft2_{cam}"])
        assert cfg.name == f"dsert_dinopca_ft2clean_{cam}" and cfg.modality == modality
        assert cfg.dsert.ignore_bike and not cfg.dsert.merge_bike and cfg.detector.num_classes == 2
        assert entry.dsert_class_names(cfg) == DSERT_MERGED_CLASS_NAMES
        for key in ("optim", "data", "trainer", "pretrained", "encoder"):  # the ft2 recipe, unchanged
            assert OmegaConf.to_container(cfg[key]) == OmegaConf.to_container(ft2[key]), key
        doc = load_split_set()
        seqs = entry._sequences(cfg)
        strata = {s: tuple(doc["strata"][s]) for s in seqs}
        assert not any(w == "Heavy_Snow" or (w, li) == ("Light_Snow", "Over_Expose") for w, li in strata.values())
        dropped = [s for sp in ("train", "val") for s in doc["splits"][sp] if s not in set(seqs)]
        assert dropped and all(doc["strata"][s][0] == "Heavy_Snow" for s in dropped)
        assert not set(seqs) & set(doc["splits"]["test"])
        assert len(seqs) + len(dropped) == doc["n_sequences"]["train"] + doc["n_sequences"]["val"]
        assert entry._sequences(ft2) is None

    def test_bad_ft2clean_config(self, irwm_env):
        check = _entry().check_config
        with pytest.raises(ValueError, match="exclusive"):
            check(_compose(["dsert=dsert_dinopca_ft2clean_ir", "dsert.merge_bike=true"]))
        with pytest.raises(ValueError, match="unknown value"):
            check(_compose(["dsert=dsert_dinopca_ft2clean_ir", "dsert.exclude_conditions=[{weather: Heavy Snow}]"]))
        with pytest.raises(ValueError, match="weather"):
            check(_compose(["dsert=dsert_dinopca_ft2clean_ir", "dsert.exclude_conditions=[{light: Over_Expose}]"]))

    def test_bad_merged_config(self, irwm_env):
        check = _entry().check_config
        with pytest.raises(ValueError, match="num_classes"):
            check(_compose(["dsert=dsert_dinopca_aug2_ir", "detector.num_classes=3"]))
        with pytest.raises(ValueError, match="num_classes"):
            check(_compose(["dsert=dsert_dinopca_aug_ir", "dsert.merge_bike=true"]))
        with pytest.raises(ValueError, match="is a rgb head"):
            check(_compose(["dsert=dsert_dinopca_augpt2_ir", "pretrained.name=det_rgb"]))
        with pytest.raises(ValueError, match="another dataset"):
            check(_compose(["dsert=dsert_dinopca_augpt2_ir", "pretrained.name=dsert_dinopca_ir"]))
        with pytest.raises(ValueError, match="class_map needs 2"):
            check(_compose(["dsert=dsert_dinopca_augpt2_ir", "pretrained.class_map=[2,0,1]"]))
        check(_compose(["dsert=dsert_dinopca_aug_ir", "pretrained.name=det_ir", "pretrained.class_map=[2,0,1]"]))

    def test_flir_init_into_merged_head(self, irwm_env):
        """det_ir (6 FLIR classes, full F7 head) -> the merged augreg head: car -> vehicle, person -> pedestrian."""
        import hashlib

        import torch

        from irwm.detection.detector import DINODetector
        from irwm.detection.frozen import frozen_dir
        from irwm.detection.pretrained import init_from_frozen
        from irwm.features.encoder import encoder_tag

        cfg = _compose(["dsert=dsert_dinopca_augpt2_ir"])
        torch.manual_seed(0)
        src = DINODetector(num_classes=6)
        out = frozen_dir("det_ir")
        out.mkdir(parents=True)
        torch.save(src.state_dict(), out / "head.pt")
        tag = encoder_tag(cfg.encoder.policy, cfg.encoder.kind)
        (out / "meta.json").write_text(json.dumps({
            "name": "det_ir", "modality": "thermal", "dataset": "flir_v2", "epoch": 34,
            "detector": {"in_channels": 1152, "stem_dim": 768, "num_classes": 6, "overrides": {}},
            "encoder": {"policy": "native", "encoder_tag": tag},
            "head_sha256": hashlib.sha256((out / "head.pt").read_bytes()).hexdigest()}))
        det = DINODetector(num_classes=cfg.detector.num_classes, in_channels=cfg.detector.in_channels,
                           overrides=_entry()._container(cfg.detector.overrides))
        rep = init_from_frozen(det, cfg.pretrained.name, list(cfg.pretrained.class_map), encoder_tag=tag)
        s, d = src.state_dict(), det.state_dict()
        assert rep["class_mapped"] > 0 and rep["query_sliced"] == 1 and rep["n_dropped"] > 0
        assert torch.equal(d["detr.label_enc.weight"][0], s["detr.label_enc.weight"][2])  # vehicle <- car
        assert torch.equal(d["detr.label_enc.weight"][1], s["detr.label_enc.weight"][0])  # pedestrian <- person
        assert torch.equal(d["detr.class_embed.6.bias"], s["detr.class_embed.6.bias"][[2, 0]])
        # ft2 keeps the FLIR architecture: nothing dropped or sliced, every non-class tensor identical
        ft = _compose(["dsert=dsert_dinopca_ft2_ir"])
        det = DINODetector(num_classes=ft.detector.num_classes, in_channels=ft.detector.in_channels,
                           overrides=_entry()._container(ft.detector.get("overrides") or {}) or None)
        rep = init_from_frozen(det, ft.pretrained.name, list(ft.pretrained.class_map), encoder_tag=tag)
        assert rep["n_dropped"] == 0 and rep["query_sliced"] == 0 and rep["class_mapped"] > 0
        d = det.state_dict()
        assert all(torch.equal(d[k], s[k]) for k in d if not (".class_embed." in k or "label_enc" in k))

    def test_bad_config(self, irwm_env):
        check = _entry().check_config
        with pytest.raises(ValueError, match="num_classes"):
            check(_compose(["dsert=dsert_dinopca_ir", "detector.num_classes=4"]))
        with pytest.raises(ValueError, match="modality"):
            check(_compose(["dsert=dsert_dinopca_ir", "modality=rgb"]))
        with pytest.raises(ValueError, match="not a DSERT head"):
            check(_compose(["dsert=dsert_dinopca_ir", "name=cmht_dinopca_ir"]))
        with pytest.raises(ValueError, match="native"):
            check(_compose(["dsert=dsert_dinopca_ir", "encoder.policy=stretch"]))
        with pytest.raises(ValueError, match="frame_size"):
            check(_compose(["dsert=dsert_dinopca_ir", "dsert.frame_size=[640,512]"]))
        with pytest.raises(ValueError, match="dsert.fov"):
            check(_compose(["dsert=dsert_dinopca_ir", "dsert.fov=wide"]))
        with pytest.raises(ValueError, match="train_stride"):
            check(_compose(["dsert=dsert_dinopca_ir", "dsert.train_stride=0"]))
        check(_compose(["dsert=dsert_dinopca_ir", "dsert.fov=full", "dsert.train_stride=2"]))

    def test_frozen_names(self, irwm_env):
        from irwm.detection.frozen import DATASETS, FROZEN_DATASET, FROZEN_MODALITY, frozen_dir

        assert FROZEN_DATASET["dsert_dinopca_ir"] == "dsert" and FROZEN_MODALITY["dsert_dinopca_ir"] == "thermal"
        assert FROZEN_DATASET["dsert_dinopca_rgb"] == "dsert" and FROZEN_MODALITY["dsert_dinopca_rgb"] == "rgb"
        assert "dsert" in DATASETS and FROZEN_DATASET["cmht_dinopca_ir"] == "cmht"
        assert frozen_dir("dsert_dinopca_rgb").name == "dsert_dinopca_rgb"
        assert FROZEN_DATASET["dsert_dinopca_aug_ir"] == "dsert" and FROZEN_MODALITY["dsert_dinopca_aug_ir"] == "thermal"
        assert FROZEN_DATASET["dsert_dinopca_aug_rgb"] == "dsert" and FROZEN_MODALITY["dsert_dinopca_aug_rgb"] == "rgb"
        for v in ("aug2", "augpt2", "ft2", "ft2clean"):
            assert FROZEN_DATASET[f"dsert_dinopca_{v}_rgb"] == "dsert" and FROZEN_MODALITY[f"dsert_dinopca_{v}_ir"] == "thermal"


class TestLauncher:
    def test_dry_run(self):
        out = subprocess.run(["bash", "slurm/train_dsert.sh", "ctcomp3", "--dry-run"], cwd=REPO,
                             capture_output=True, text=True, env={**os.environ}, check=True).stdout
        lines = [ln for ln in out.splitlines() if ln.startswith("[dry-run")]
        assert len(lines) == 2
        rgb, ir = lines
        assert "dsert=dsert_dinopca_rgb" in rgb and "IRWM_STAGE_DSERT_MODALITIES=rgb" in rgb
        assert "dsert=dsert_dinopca_ir" in ir and "IRWM_STAGE_DSERT_MODALITIES=thermal" in ir
        for ln in lines:
            assert "IRWM_STAGE_DATA=1" in ln and "IRWM_STAGE_DATASETS=dsert-roll" in ln
            assert "projects/detection/train_dsert.py" in ln and "--time=720" in ln

    @pytest.mark.parametrize("cmd", [["slurm/train_dsert.sh", "ctcomp3", "--dry-run", "--heads", "aug"],
                                     ["slurm/train_dsert_augreg.sh", "ctcomp3", "--dry-run"]])
    def test_dry_run_augreg(self, cmd):
        out = subprocess.run(["bash", *cmd], cwd=REPO, capture_output=True, text=True,
                             env={**os.environ}, check=True).stdout
        lines = [ln for ln in out.splitlines() if ln.startswith("[dry-run")]
        assert len(lines) == 2
        rgb, ir = lines
        assert "dsert=dsert_dinopca_aug_rgb" in rgb and "IRWM_STAGE_DSERT_MODALITIES=rgb" in rgb
        assert "dsert=dsert_dinopca_aug_ir" in ir and "IRWM_STAGE_DSERT_MODALITIES=thermal" in ir
        for ln in lines:
            assert "IRWM_STAGE_DATASETS=dsert-roll" in ln and "--time=720" in ln

    def test_augreg_wrapper_only_and_overrides(self):
        out = subprocess.run(["bash", "slurm/train_dsert_augreg.sh", "ctcomp3", "--dry-run", "--only", "ir",
                              "--", "seed=1"], cwd=REPO, capture_output=True, text=True,
                             env={**os.environ}, check=True).stdout
        lines = [ln for ln in out.splitlines() if ln.startswith("[dry-run")]
        assert len(lines) == 1 and "dsert=dsert_dinopca_aug_ir" in lines[0] and "seed=1" in lines[0]

    @pytest.mark.parametrize("args,want", [
        (["--merged"], ["aug2_rgb", "aug2_ir", "augpt2_rgb", "augpt2_ir", "ft2_rgb", "ft2_ir"]),
        (["--merged", "--init", "finetune"], ["ft2_rgb", "ft2_ir"]),
        (["--merged", "--init", "scratch"], ["aug2_rgb", "aug2_ir"]),
        (["--merged", "--init", "pretrained", "--only", "ir"], ["augpt2_ir"])])
    def test_merged_wrapper(self, tmp_path, args, want):
        env = {**os.environ, "IRWM_CKPT_ROOT": str(tmp_path)}  # no detection/ dir: the head check is skipped
        out = subprocess.run(["bash", "slurm/train_dsert_augreg.sh", "ctcomp3", "--dry-run", *args], cwd=REPO,
                             capture_output=True, text=True, env=env, check=True).stdout
        lines = [ln for ln in out.splitlines() if ln.startswith("[dry-run")]
        assert [ln.split()[1] for ln in lines] == [f"dsert_dinopca_{h}" for h in want]
        for h, ln in zip(want, lines):
            assert f"dsert=dsert_dinopca_{h}" in ln
            assert f"IRWM_STAGE_DSERT_MODALITIES={'rgb' if h.endswith('rgb') else 'thermal'}" in ln

    def test_merged_needs_flir_head(self, tmp_path):
        (tmp_path / "detection" / "frozen" / "det_rgb").mkdir(parents=True)
        (tmp_path / "detection" / "frozen" / "det_rgb" / "head.pt").write_bytes(b"x")
        env = {**os.environ, "IRWM_CKPT_ROOT": str(tmp_path)}
        res = subprocess.run(["bash", "slurm/train_dsert.sh", "ctcomp3", "--dry-run", "--heads", "augpt2"], cwd=REPO,
                             capture_output=True, text=True, env=env)
        assert res.returncode == 1 and "det_ir/head.pt (missing)" in res.stderr
        res = subprocess.run(["bash", "slurm/train_dsert.sh", "ctcomp3", "--dry-run", "--heads", "ft2_ir"], cwd=REPO,
                             capture_output=True, text=True, env=env)
        assert res.returncode == 1 and "det_ir/head.pt (missing)" in res.stderr
        ok = subprocess.run(["bash", "slurm/train_dsert.sh", "ctcomp3", "--dry-run", "--heads", "augpt2_rgb,ft2_rgb"],
                            cwd=REPO, capture_output=True, text=True, env=env)
        assert ok.returncode == 0, ok.stderr

    def test_ft2clean_launcher(self, tmp_path):
        env = {**os.environ, "IRWM_CKPT_ROOT": str(tmp_path)}  # no detection/ dir: the FLIR head check is skipped
        out = subprocess.run(["bash", "slurm/train_dsert_ft2clean.sh", "ctcomp3", "--dry-run"], cwd=REPO,
                             capture_output=True, text=True, env=env, check=True).stdout
        lines = [ln for ln in out.splitlines() if ln.startswith("[dry-run")]
        assert [ln.split()[1] for ln in lines] == ["dsert_dinopca_ft2clean_rgb", "dsert_dinopca_ft2clean_ir"]
        assert "IRWM_STAGE_DSERT_MODALITIES=rgb" in lines[0] and "IRWM_STAGE_DSERT_MODALITIES=thermal" in lines[1]
        assert all("--time=720" in ln for ln in lines)
        out = subprocess.run(["bash", "slurm/train_dsert_ft2clean.sh", "ctcomp3", "--dry-run", "--only", "ir",
                              "--", "seed=1"], cwd=REPO, capture_output=True, text=True, env=env, check=True).stdout
        lines = [ln for ln in out.splitlines() if ln.startswith("[dry-run")]
        assert len(lines) == 1 and "dsert=dsert_dinopca_ft2clean_ir" in lines[0] and "seed=1" in lines[0]

    def test_init_needs_merged(self):
        res = subprocess.run(["bash", "slurm/train_dsert_augreg.sh", "ctcomp3", "--dry-run", "--init", "scratch"],
                             cwd=REPO, capture_output=True, text=True, env={**os.environ})
        assert res.returncode == 2 and "--init needs --merged" in res.stderr

    def test_unknown_head(self):
        res = subprocess.run(["bash", "slurm/train_dsert.sh", "ctcomp3", "--dry-run", "--heads", "dsert_mae_ir"],
                             cwd=REPO, capture_output=True, text=True, env={**os.environ})
        assert res.returncode == 2 and "unknown head" in res.stderr


class TestStaging:
    def _stage(self, tmp_path, modalities):
        (tmp_path / "scratch").mkdir(exist_ok=True)
        env = {**os.environ, "IRWM_DATA_ROOT": str(tmp_path / "data"), "LOCAL_SCRATCH": str(tmp_path / "scratch"),
               "IRWM_STAGE_DATASETS": "dsert-roll", "IRWM_STAGE_DSERT_MODALITIES": modalities}
        return subprocess.run(["bash", "-c", 'source slurm/stage_data.sh && echo "ROOT=${IRWM_DATA_ROOT}"'],
                              cwd=REPO, capture_output=True, text=True, env=env)

    def test_stage_one_modality(self, tmp_path):
        src = make_dsert(tmp_path / "data" / "dsert-roll", n_frames=2)
        lock = src / ".cache" / "huggingface" / "download" / "Clear" / "x" / "rectified_THERMAL_L" / "0000.png.lock"
        lock.parent.mkdir(parents=True)
        lock.write_text("")  # the hf CLI's cache is never copied
        res = self._stage(tmp_path, "thermal")
        assert res.returncode == 0, res.stderr + res.stdout
        dst = tmp_path / "scratch" / "irwm_data" / "dsert-roll"
        files = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file())
        expected = ["split/train.txt", "split/val.txt"] + [
            f"{s}/{x}" for s in SEQS for x in ["label.pkl"] + [f"rectified_THERMAL_L/{k:04d}.png" for k in range(3)]]
        assert files == sorted(expected)

    def test_bad_modality(self, tmp_path):
        make_dsert(tmp_path / "data" / "dsert-roll", n_frames=1)
        res = self._stage(tmp_path, "lwir")
        assert res.returncode != 0 and "bad DSERT modality" in res.stderr


# ------------------------------------------------------------------------------------- committed split


DSERT_V1_SHA256_PINNED = "bb93c0eb2f6ea6a2aa576d4a6a2e28416663da3d02a38a35b848768ed68c2bad"


def test_committed_split_set():
    path = split_set_path()
    if not path.is_file():
        pytest.skip("dsert_v1 not installed")
    data = path.read_bytes()
    doc = json.loads(data)
    assert dump_split_set(doc) == data  # canonical bytes
    assert hashlib.sha256(data).hexdigest() == DSERT_V1_SHA256_PINNED
    sp = doc["splits"]
    assert doc["n_sequences"] == {"train": 112, "val": 20, "test": 58}
    assert doc["n_frames"] == {"train": 13534, "val": 2508, "test": 5637}
    assert not (set(sp["train"]) & set(sp["val"])) and not (set(sp["train"] + sp["val"]) & set(sp["test"]))
    assert sorted(sp["train"] + sp["val"] + sp["test"]) == doc["sequences"]



@pytest.mark.data
def test_real_split_set_matches_data():
    from irwm.data.dsert import build_split_set_from_data, load_split_set

    assert build_split_set_from_data() == load_split_set()


@pytest.mark.data
def test_real_common_fov_crop_matches_calibrations():
    from irwm.data.dsert import dsert_root, list_sequences, sequence_label

    root = dsert_root()
    cals = [sequence_label(root, s)["meta"]["calibration"] for s in list_sequences(root)]
    assert len(cals) == 190
    assert derive_common_fov_crops(cals) == COMMON_FOV_CROP


@pytest.mark.data
def test_real_paired_objects_agree():
    """Inside the common FOV both cameras see the same objects in ≥ 99 % of frames, at the same scale."""
    for split in ("val", "test"):
        rgb, th = DsertSplit.load("rgb", split), DsertSplit.load("thermal", split)
        assert rgb.image_ids().tolist() == th.image_ids().tolist()
        same = sum(set(r.object_ids.tolist()) == set(t.object_ids.tolist()) for r, t in zip(rgb.records, th.records))
        assert same / len(rgb) >= 0.99
        ratios = [t.boxes[list(t.object_ids).index(o), 3] / r.boxes[k, 3]
                  for r, t in zip(rgb.records, th.records) for k, o in enumerate(r.object_ids) if o in t.object_ids]
        assert abs(np.median(ratios) - 1.0) < 0.03


@pytest.mark.data
def test_real_images_decode():
    for m, shape in (("rgb", (448, 560, 3)), ("thermal", (448, 560))):
        sp = DsertSplit.load(m, "val")
        assert sp.image_dataset()[0]["image"].shape == shape


@pytest.mark.parametrize("script", ["train_dsert.py", "train_cmht.py"])
def test_container_accepts_empty_overrides(script):
    """Regression (2026-12-10): the run summary called ``_container(cfg.detector.get("overrides") or {})`` and
    crashed on the plain ``{}`` after a complete fit, before the frozen export."""
    from omegaconf import OmegaConf

    spec = importlib.util.spec_from_file_location(f"entry_{script[:-3]}", PROJECT / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = OmegaConf.create({"detector": {"overrides": None}, "a": {"b": 1}})
    assert mod._container(cfg.detector.get("overrides") or {}) == {}
    assert mod._container(cfg.a) == {"b": 1}


@pytest.mark.parametrize("path", ["lib/irwm/data/dsert_splits/dsert_v1.json", "lib/irwm/data/cmht_splits/cmht_v1.json",
                                  "lib/irwm/data/clip_sets/flir_test_fs5_c4f6_cs10.json"])
def test_committed_json_not_gitignored(path):
    """Regression (2026-12-10): the blanket ``*.json`` rule in .gitignore kept dsert_v1.json out of the commit, so
    both cluster trainings died at setup. Every committed reference file needs its own ``!`` exception."""
    res = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=REPO)
    if res.returncode == 128:
        pytest.skip("not a git checkout")
    assert res.returncode == 1, f"{path} is git-ignored: add a '!' exception to .gitignore"
