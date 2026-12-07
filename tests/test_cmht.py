"""CMHT (2026-12-07): MCAP extraction, label mapping, time-window splits, readers and the data module.

CPU tests write a tiny synthetic MCAP (full-size 1280×720 bgr8 / 640×512 mono8 images, Detection2DArray
labels) with ``mcap_ros2``'s writer, extract it, and read it back. ``data`` tests check the real
extraction against the MCAPs under ``$IRWM_DATA_ROOT`` and the cache under ``$IRWM_CACHE_ROOT``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from irwm.data.cmht import (
    CMHT_CLASS_NAMES,
    DRIVES,
    IMAGE_SIZE,
    SPLIT_GAP_S,
    SPLIT_TRIM_S,
    CmhtSplit,
    build_split_set,
    dump_split_set,
    file_sha256,
    image_id_of,
    load_split_set,
    parse_labels,
    split_of,
    split_set_path,
    split_windows,
    train_eval_ids,
    write_split_set,
)
from irwm.data.detection import CmhtDetectionDataModule, FlirDetectionDataset

S = 1_000_000_000  # ns per second

# ----------------------------------------------------------------------------------------- split windows


def test_split_windows_recipe():
    t0, t1 = 10 * S, 10 * S + 534 * S
    w = split_windows(t0, t1)
    assert list(w) == ["train", "val", "test"]
    assert w["train"][0] == t0 + 15 * S and w["test"][1] == t1 - 15 * S
    assert w["val"][0] - w["train"][1] == 30 * S and w["test"][0] - w["val"][1] == 30 * S
    usable = 534 - 2 * SPLIT_TRIM_S - 2 * SPLIT_GAP_S
    for name, frac in (("train", 0.7), ("val", 0.1), ("test", 0.2)):
        assert (w[name][1] - w[name][0]) / S == pytest.approx(frac * usable, abs=1e-6)


def test_split_windows_train_only_and_too_short():
    assert split_windows(0, 67 * S, train_only=True) == {"train": [15 * S, 52 * S]}
    with pytest.raises(ValueError, match="too short"):
        split_windows(0, 89 * S)
    with pytest.raises(ValueError):
        split_windows(0, 29 * S, train_only=True)


def test_build_split_set_and_write_once(tmp_path):
    spans = {d: (k * 1000 * S, k * 1000 * S + (67 if d == "night_rain_2" else 200) * S) for k, d in enumerate(DRIVES)}
    doc = build_split_set(spans)
    assert set(doc["drives"]["night_rain_2"]["windows"]) == {"train"}
    assert set(doc["drives"]["dusk_clear_0"]["windows"]) == {"train", "val", "test"}
    assert split_of("dusk_clear_0", 16 * S, doc) == "train"
    assert split_of("dusk_clear_0", 1 * S, doc) is None  # trim
    gap_t = doc["drives"]["dusk_clear_0"]["windows"]["train"][1] + 1
    assert split_of("dusk_clear_0", gap_t, doc) is None  # gap
    p = tmp_path / "s.json"
    assert write_split_set(doc, p) is True and write_split_set(doc, p) is False
    doc2 = json.loads(json.dumps(doc))
    doc2["gap_s"] = 1.0
    with pytest.raises(FileExistsError):
        write_split_set(doc2, p)
    with pytest.raises(ValueError):
        build_split_set({"dusk_clear_0": (0, 1)})


# --------------------------------------------------------------------------------------- label mapping


def test_parse_labels_mapping_clip_and_drop():
    dets = [["Car", 1, 100, 100, 20, 10], ["Van", 2, 0, 50, 40, 20], ["LongVehicle", 3, 300, 300, 10, 10],
            ["Truck", 4, 10, 10, 4, 4], ["Bus", 5, 20, 20, 4, 4], ["Pedestrian", 6, 30, 30, 2, 8],
            ["BicycleRider", 7, 40, 40, 2, 8], ["BabyCart", 8, 50, 50, 2, 2], ["FireHydrant", 9, 60, 60, 2, 2],
            ["Car", 10, -50, -50, 10, 10]]  # fully outside: degenerate
    boxes, labels, oids, classes, n_deg, n_drop = parse_labels(dets, 640, 512)
    assert labels.tolist() == [0, 0, 0, 1, 2, 3, 3, 3]
    assert oids.tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert classes[1] == "Van" and n_deg == 1 and n_drop == 1
    np.testing.assert_allclose(boxes[0], [90, 95, 20, 10])
    np.testing.assert_allclose(boxes[1], [0, 40, 20, 20])  # clipped at x = 0
    with pytest.raises(ValueError, match="unknown CMHT class"):
        parse_labels([["Tram", 1, 1, 1, 1, 1]], 640, 512)


def test_label_space():
    assert CMHT_CLASS_NAMES == ("car", "truck", "bus", "pedestrian")
    assert image_id_of("dusk_clear_0", 5) == 1_000_005 and image_id_of("night_rain_2", 0) == 4_000_000


# ------------------------------------------------------------------------------------ synthetic MCAP

_TIME = "MSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec\n"
_HEADER = "MSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id\n"
_SEP = "=" * 80 + "\n"
IMAGE_DEF = ("std_msgs/Header header\nuint32 height\nuint32 width\nstring encoding\nuint8 is_bigendian\n"
             "uint32 step\nuint8[] data\n" + _SEP + _HEADER + _SEP + _TIME)
DET_DEF = ("std_msgs/Header header\nvision_msgs/Detection2D[] detections\n" + _SEP + _HEADER + _SEP + _TIME + _SEP
           + "MSG: vision_msgs/Detection2D\nstd_msgs/Header header\nvision_msgs/ObjectHypothesisWithPose[] results\n"
             "vision_msgs/BoundingBox2D bbox\nstring id\n" + _SEP
           + "MSG: vision_msgs/ObjectHypothesisWithPose\nvision_msgs/ObjectHypothesis hypothesis\n" + _SEP
           + "MSG: vision_msgs/ObjectHypothesis\nstring class_id\nfloat64 score\n" + _SEP
           + "MSG: vision_msgs/BoundingBox2D\ngeometry_msgs/Pose2D center\nfloat64 size_x\nfloat64 size_y\n" + _SEP
           + "MSG: geometry_msgs/Pose2D\nfloat64 x\nfloat64 y\nfloat64 theta\n")

T0 = 1_700_000_000 * S
N_FRAMES = 6  # per camera, at 10 Hz; frames 1, 2, 4 are labelled (2 has no box)


def _image(mod: str, k: int) -> np.ndarray:
    W, H = IMAGE_SIZE[mod]
    rng = np.random.default_rng(k + (100 if mod == "rgb" else 0))
    return rng.integers(0, 256, size=(H, W, 3) if mod == "rgb" else (H, W), dtype=np.uint8)


def _det(cls: str, oid: int, cx: float, cy: float, w: float, h: float) -> dict:
    return {"header": {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": ""},
            "results": [{"hypothesis": {"class_id": cls, "score": 1.0}}],
            "bbox": {"center": {"x": cx, "y": cy, "theta": 0.0}, "size_x": w, "size_y": h}, "id": str(oid)}


LABELS = {  # frame -> detections, per camera
    "rgb": {1: [("Car", 1, 640, 360, 100, 50), ("Pedestrian", 2, 50, 360, 20, 60)], 2: [], 4: [("Truck", 3, 640, 300, 200, 100)]},
    "thermal": {1: [("Van", 1, 320, 256, 60, 30)], 2: [], 4: [("Bus", 3, 300, 250, 120, 60), ("FireHydrant", 9, 10, 10, 4, 4)]},
}


def write_mcap(path, rgb_topic="/Camera", orphan_label=False):
    from mcap.writer import CompressionType
    from mcap_ros2.writer import Writer

    with open(path, "wb") as f:
        w = Writer(f, compression=CompressionType.NONE)
        img_s = w.register_msgdef("sensor_msgs/msg/Image", IMAGE_DEF)
        det_s = w.register_msgdef("vision_msgs/msg/Detection2DArray", DET_DEF)
        hdr = {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": "map"}
        for k in range(N_FRAMES):
            for mod, topic, ltopic, off in (("thermal", "/IR_Image", "/Labels_2D_ir", 0),
                                           ("rgb", rgb_topic, "/Labels_2D_front", 25_000_000)):
                t = T0 + k * 100_000_000 + off
                a = _image(mod, k)
                W, H = IMAGE_SIZE[mod]
                data = a[..., ::-1].tobytes() if mod == "rgb" else a.tobytes()  # stored as bgr8
                w.write_message(topic, img_s, {"header": hdr, "height": H, "width": W,
                                               "encoding": "bgr8" if mod == "rgb" else "mono8", "is_bigendian": 0,
                                               "step": W * (3 if mod == "rgb" else 1), "data": data}, log_time=t, publish_time=t)
                if k in LABELS[mod]:
                    w.write_message(ltopic, det_s, {"header": hdr, "detections": [_det(*d) for d in LABELS[mod][k]]},
                                    log_time=t, publish_time=t)
        t = T0 + 250_000_000  # an empty thermal image between frames 2 and 3 (as on the night drives)
        w.write_message("/IR_Image", img_s, {"header": hdr, "height": 0, "width": 0, "encoding": "mono8",
                                             "is_bigendian": 0, "step": 0, "data": b""}, log_time=t, publish_time=t)
        if orphan_label:
            t = T0 + 50 * S
            w.write_message("/Labels_2D_ir", det_s, {"header": hdr, "detections": []}, log_time=t, publish_time=t)
        w.finish()


@pytest.fixture(scope="module")
def extracted(tmp_path_factory):
    pytest.importorskip("mcap_ros2.writer")
    from irwm.data.cmht_extract import extract_drive

    tmp = tmp_path_factory.mktemp("cmht")
    write_mcap(tmp / "dusk_clear_0.mcap")
    out = tmp / "frames"
    res = extract_drive(tmp / "dusk_clear_0.mcap", out, "dusk_clear_0", workers=2)
    # every frame of the drive in train: window from before t0 to after the last frame
    doc = {"split_set": "test", "drives": {"dusk_clear_0": {"windows": {
        "train": [T0, T0 + 250_000_000], "val": [T0 + 250_000_000, T0 + 450_000_000], "test": [T0 + 450_000_000, T0 + S]}}}}
    return out, res, doc


def test_extract_writes_every_frame_bit_exact(extracted):
    out, res, _ = extracted
    assert res["frames"] == {"rgb": N_FRAMES, "thermal": N_FRAMES} and res["written"] == 2 * N_FRAMES
    assert res["dropped"] == {"rgb": 0, "thermal": 1}  # the empty image takes no frame number
    for mod in ("rgb", "thermal"):
        for k in range(N_FRAMES):
            with Image.open(out / "dusk_clear_0" / mod / f"{k:06d}.png") as im:
                assert im.mode == ("RGB" if mod == "rgb" else "L")
                np.testing.assert_array_equal(np.array(im), _image(mod, k))  # bgr8 -> RGB, lossless


def test_extract_index_and_resume(extracted):
    from irwm.data.cmht_extract import extract_drive

    out, _, _ = extracted
    idx = json.loads((out / "dusk_clear_0" / "index.json").read_text())
    cam = idx["cameras"]["thermal"]
    assert cam["topic"] == "/IR_Image" and len(cam["log_time_ns"]) == N_FRAMES
    assert cam["dropped_log_time_ns"] == [T0 + 250_000_000] and idx["cameras"]["rgb"]["dropped_log_time_ns"] == []
    assert sorted(cam["labels"], key=int) == ["1", "2", "4"] and cam["labels"]["2"] == []
    assert cam["labels"]["1"][0][:2] == ["Van", 1]
    assert idx["cameras"]["rgb"]["log_time_ns"][0] == T0 + 25_000_000
    again = extract_drive(out / "unused.mcap", out, "dusk_clear_0")  # index exists: nothing to do
    assert again["skipped"] == "complete" and again["written"] == 0


def test_extract_rejects_orphan_labels(tmp_path):
    pytest.importorskip("mcap_ros2.writer")
    from irwm.data.cmht_extract import extract_drive

    write_mcap(tmp_path / "x.mcap", rgb_topic="/Cam_Image", orphan_label=True)
    with pytest.raises(ValueError, match="without an image"):
        extract_drive(tmp_path / "x.mcap", tmp_path / "f", "night_rain_0", workers=1)
    assert not (tmp_path / "f" / "night_rain_0" / "index.json").exists()


# ----------------------------------------------------------------------------------------- readers


def test_split_load_labelled_frames_in_window(extracted):
    out, _, doc = extracted
    tr = CmhtSplit.load("thermal", "train", out, drives=("dusk_clear_0",), split_set=doc)
    # train window = frames 0..2 (t < 250 ms); labelled: 1 (box) and 2 (negative)
    assert [r.frame for r in tr] == [1, 2]
    assert tr.records[0].labels.tolist() == [0] and len(tr.records[1].boxes) == 0
    assert tr.records[0].image_id == image_id_of("dusk_clear_0", 1) and tr.records[0].lighting == "dusk"
    te = CmhtSplit.load("thermal", "test", out, drives=("dusk_clear_0",), split_set=doc)
    assert [r.frame for r in te] == [] and te.n_dropped == 0
    va = CmhtSplit.load("thermal", "val", out, drives=("dusk_clear_0",), split_set=doc)
    assert [r.frame for r in va] == [4] and va.records[0].labels.tolist() == [2] and va.n_dropped == 1
    # rgb frames fire 25 ms later: frame 2 at 225 ms is still train
    rgb = CmhtSplit.load("rgb", "train", out, drives=("dusk_clear_0",), split_set=doc)
    assert [r.frame for r in rgb] == [1, 2] and rgb.records[0].labels.tolist() == [0, 3]


def test_coco_gt_and_subset(extracted):
    out, _, doc = extracted
    sp = CmhtSplit.load("rgb", "train", out, drives=("dusk_clear_0",), split_set=doc)
    gt = sp.to_coco_gt()
    assert [c["name"] for c in gt["categories"]] == list(CMHT_CLASS_NAMES)
    assert [a["category_id"] for a in gt["annotations"]] == [1, 4]
    assert all(a["iscrowd"] == 0 for a in gt["annotations"]) and len(gt["images"]) == 2
    a = gt["annotations"][0]
    assert a["area"] == pytest.approx(100 * 50 * (640 * 512) / (1280 * 720))
    assert sp.to_coco_gt("native")["annotations"][0]["area"] == pytest.approx(5000)
    sub = sp.subset([sp.records[1].image_id])
    assert len(sub) == 1 and sub.dataset == "cmht"
    with pytest.raises(KeyError):
        sp.by_image_id(123)
    assert train_eval_ids(sp, 2) == [sp.records[0].image_id]


def test_image_dataset_and_detection_dataset(extracted):
    out, _, doc = extracted
    sp = CmhtSplit.load("rgb", "train", out, drives=("dusk_clear_0",), split_set=doc)
    item = sp.image_dataset()[0]
    assert item["image"].shape == (720, 1280, 3) and item["image_id"] == sp.records[0].image_id
    ds = FlirDetectionDataset(sp, policy="native")
    x = ds[0]
    assert tuple(x["image"].shape) == (3, 448, 560)
    # native = centre 900×720 crop of 1280×720: the pedestrian at x = 40..60 is outside it
    assert x["labels"].tolist() == [0]
    th = CmhtSplit.load("thermal", "train", out, drives=("dusk_clear_0",), split_set=doc)
    assert th.image_dataset()[0]["image"].shape == (512, 640)


def test_data_module(extracted):
    out, _, doc = extracted
    dm = CmhtDetectionDataModule(modality="thermal", root=out, drives=("dusk_clear_0",), split_set=doc,
                                 batch_size=1, empty_ratio="all", train_eval_stride=1)
    dm.setup()
    assert dm.n_positive == 1 and dm.n_empty_pool == 1 and dm.train_epoch_size == 2
    assert len(dm.val_set) == 1 and dm.val_variants == {}
    assert dm.val_subsets["nonempty"]["image_ids"] == [image_id_of("dusk_clear_0", 4)]
    assert dm.class_names == CMHT_CLASS_NAMES and dm.label_to_category_id == {0: 1, 1: 2, 2: 3, 3: 4}
    batch = next(iter(dm.train_dataloader()))
    assert batch["images"].shape == (1, 3, 448, 560)
    with pytest.raises(ValueError, match="unknown CMHT drives"):
        CmhtDetectionDataModule(modality="rgb", drives=("dusk_clear_9",))


# ------------------------------------------------------------------------------------- committed split


CMHT_V1_SHA256 = "f041903ff77477cb9014e1c743b44e1aa03d5aa6d6b2d069b0e5b45ce33cacaa"


def test_committed_split_set():
    path = split_set_path()
    if not path.is_file():
        pytest.skip("split set not installed yet")
    doc = load_split_set()
    assert path.read_bytes() == dump_split_set(doc)
    rebuilt = build_split_set({d: (v["t_start_ns"], v["t_end_ns"]) for d, v in doc["drives"].items()})
    assert rebuilt == doc
    if CMHT_V1_SHA256 is not None:
        assert file_sha256(path) == CMHT_V1_SHA256


# ------------------------------------------------------------------------------------------ real data


@pytest.mark.data
@pytest.mark.parametrize("drive", DRIVES)
def test_real_extraction_matches_mcap(drive):
    """A few frames per camera are bit-exact with the MCAP, and the index covers every image message."""
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    from irwm.data.cmht import IMAGE_TOPICS, cmht_frames_root, cmht_raw_root, frame_times, load_index
    from irwm.data.cmht_extract import _pixels
    from irwm.utils.paths import load_env

    load_env()
    root = cmht_frames_root()
    idx = load_index(drive, root)
    with open(cmht_raw_root() / f"{drive}.mcap", "rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        summ = r.get_summary()
        counts = {ch.topic: summ.statistics.channel_message_counts[cid] for cid, ch in summ.channels.items()}
        for mod in ("rgb", "thermal"):
            topic = idx["cameras"][mod]["topic"]
            n_dropped = len(idx["cameras"][mod]["dropped_log_time_ns"])
            assert topic in IMAGE_TOPICS[mod] and len(frame_times(drive, mod, root)) + n_dropped == counts[topic]
            assert n_dropped == {"night_rain_0": 24, "night_rain_1": 4}.get(drive, 0) * (mod == "thermal")
            times = frame_times(drive, mod, root)
            for k in (0, len(times) // 2, len(times) - 1):
                t = int(times[k])
                _, _, _, msg = next(r.iter_decoded_messages(topics=[topic], starting_at=t, ending_at=t))
                with Image.open(root / drive / mod / f"{k:06d}.png") as im:
                    np.testing.assert_array_equal(np.array(im), _pixels(msg, mod))
            n_label_msgs = counts[idx["cameras"][mod]["label_topic"]]
            assert len(idx["cameras"][mod]["labels"]) == n_label_msgs


@pytest.mark.data
def test_real_splits_disjoint_and_complete():
    from irwm.utils.paths import load_env

    load_env()
    for mod in ("rgb", "thermal"):
        ids = {s: set(CmhtSplit.load(mod, s).image_ids().tolist()) for s in ("train", "val", "test")}
        assert not (ids["train"] & ids["val"]) and not (ids["val"] & ids["test"]) and not (ids["train"] & ids["test"])
        test = CmhtSplit.load(mod, "test")
        assert test.drives() == ["dusk_clear_0", "night_rain_0", "night_rain_1"]
        assert "night_rain_2" in CmhtSplit.load(mod, "train").drives()
