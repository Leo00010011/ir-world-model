"""DSERT LiDAR-range geometry (``irwm.data.dsert_range``) and detection ignoring (``irwm.eval.ignore``). CPU only,
synthetic calibration, no data needed.
"""

from __future__ import annotations

import numpy as np
import pytest

from irwm.data.dsert import COMMON_FOV_CROP, FRAME_SIZE
from irwm.data.dsert_range import cuboid_bottoms, fit_ground_plane, frame_to_native, ground_distance
from irwm.detection.coco_val import coco_map
from irwm.eval.ignore import with_ignored_detections
from irwm.eval.tide import tide_errors

# Livox (x forward, y left, z up) → camera (x right, y down, z forward), camera 0.2 m below the Livox, no rotation
# beyond the axis swap; thermal-like intrinsics.
CAM_FROM_LIVOX = np.array([[0, -1, 0, 0], [0, 0, -1, -0.2], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)
K = np.array([[439.0, 0, 240.0], [0, 439.0, 192.0], [0, 0, 1]])
CAL = {"Thermal_L": {"intrinsic": K.tolist()}, "Livox": {"Thermal_L": CAM_FROM_LIVOX.tolist()}}
PLANE = np.array([0.01, -0.005, -1.6])  # z = a x + b y + c


def project(p_livox: np.ndarray) -> np.ndarray:
    """Livox points [N, 3] → native thermal px [N, 2]."""
    q = (CAM_FROM_LIVOX @ np.c_[p_livox, np.ones(len(p_livox))].T)[:3]
    uv = K @ q
    return (uv[:2] / uv[2]).T


def native_to_frame(uv: np.ndarray) -> np.ndarray:
    left, top, cw, ch = COMMON_FOV_CROP["thermal"]
    return np.c_[(uv[:, 0] - left) * FRAME_SIZE[0] / cw, (uv[:, 1] - top) * FRAME_SIZE[1] / ch]


def test_frame_to_native_inverts_the_crop():
    uv = np.array([[100.0, 50.0], [300.0, 300.0]])
    assert np.allclose(frame_to_native(native_to_frame(uv), "thermal"), uv)


@pytest.mark.parametrize("x, y", [(8.0, 0.0), (30.0, -4.0), (70.0, 6.0), (140.0, 2.0)])
def test_ground_distance_recovers_a_ground_point(x, y):
    p = np.array([[x, y, PLANE[0] * x + PLANE[1] * y + PLANE[2]]])
    bottom = native_to_frame(project(p))[0]
    box = np.array([[bottom[0] - 5, bottom[1] - 20, 10, 20]])  # bottom-centre on the ground point
    d = ground_distance(box, "thermal", CAL, PLANE)
    assert d[0] == pytest.approx(np.hypot(x, y), rel=1e-6)


def test_box_above_the_horizon_is_infinitely_far():
    left, top, cw, ch = COMMON_FOV_CROP["thermal"]
    box = np.array([[200.0, 0.0, 10.0, 5.0]])  # bottom row near the top of the frame: above the horizon
    assert np.isinf(ground_distance(box, "thermal", CAL, PLANE)[0])
    assert ground_distance(np.zeros((0, 4)), "thermal", CAL, PLANE).shape == (0,)


def test_fit_ground_plane_from_cuboids_with_outliers():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(5, 70, 200), rng.uniform(-10, 10, 200)
    h = rng.uniform(1.4, 2.0, 200)
    z_centre = PLANE[0] * x + PLANE[1] * y + PLANE[2] + h / 2 + rng.normal(0, 0.03, 200)
    z_centre[:10] += 3.0  # a few cuboids far off the road (bridge, mislabelled)
    label = {"info": [{"annos": {"location": np.c_[x, y, z_centre], "dimensions": np.c_[np.full(200, 4.5),
                                                                                         np.full(200, 1.9), h]}}]}
    pts = cuboid_bottoms(label)
    assert pts.shape == (200, 3)
    coef = fit_ground_plane(pts)
    assert np.allclose(coef, PLANE, atol=0.02)
    assert fit_ground_plane(pts[:5]) is None


CATS = [{"id": 1, "name": "vehicle"}, {"id": 2, "name": "pedestrian"}]


def test_masked_unmatched_detection_is_ignored_and_a_masked_tp_is_kept():
    gt = {"images": [{"id": 1, "width": 560, "height": 448}], "categories": CATS,
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [100.0, 100.0, 50.0, 40.0],
                           "area": 2000.0, "iscrowd": 0}]}
    dets = [{"image_id": 1, "category_id": 1, "bbox": [100.0, 100.0, 50.0, 40.0], "score": 0.5},  # TP, masked
            {"image_id": 1, "category_id": 1, "bbox": [300.0, 50.0, 12.0, 8.0], "score": 0.9}]  # bkg, masked
    before = tide_errors(gt, dets)["detections"]["type"].tolist()
    g2 = with_ignored_detections(gt, dets, np.array([True, True]))
    assert len(g2["annotations"]) == 3 and len(gt["annotations"]) == 1  # input untouched
    after = tide_errors(g2, dets)
    assert sorted(before) == ["Bkg", "TP"]
    assert sorted(after["detections"]["type"].tolist()) == ["Ignored", "TP"]
    assert int((~after["gt"]["crowd"]).sum()) == 1  # positives unchanged
    assert coco_map(gt, dets, class_names=["vehicle", "pedestrian"])["AP50_vehicle"] < 1.0
    assert coco_map(g2, dets, class_names=["vehicle", "pedestrian"])["AP50_vehicle"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        with_ignored_detections(gt, dets, np.array([True]))


def random_case(seed, n_img=30):
    rng = np.random.default_rng(seed)
    images, anns, dets, aid = [], [], [], 0
    for i in range(1, n_img + 1):
        images.append({"id": i, "width": 560, "height": 448})
        for _ in range(rng.integers(0, 6)):
            aid += 1
            b = [rng.uniform(0, 500), rng.uniform(0, 400), rng.uniform(5, 80), rng.uniform(5, 80)]
            c = int(rng.integers(1, 3))
            anns.append({"id": aid, "image_id": i, "category_id": c, "bbox": b, "area": b[2] * b[3],
                         "iscrowd": int(rng.random() < 0.05)})
            for _ in range(rng.integers(0, 3)):
                j = np.array(b) + rng.normal(0, 0.2, 4) * np.array([b[2], b[3], b[2], b[3]])
                j[2:] = np.abs(j[2:]) + 1
                dets.append({"image_id": i, "category_id": c, "bbox": j.tolist(), "score": round(float(rng.random()), 2)})
        for _ in range(rng.integers(0, 4)):
            b = [rng.uniform(0, 500), rng.uniform(0, 400), rng.uniform(5, 60), rng.uniform(5, 60)]
            dets.append({"image_id": i, "category_id": int(rng.integers(1, 3)), "bbox": b,
                         "score": round(float(rng.random()), 2)})
    return {"images": images, "annotations": anns, "categories": CATS}, dets


@pytest.mark.parametrize("seed", range(4))
def test_match_table_equals_coco_map(seed):
    from irwm.eval.ignore import MatchTable

    gt, dets = random_case(seed)
    ref = coco_map(gt, dets, class_names=["vehicle", "pedestrian"])
    mt = MatchTable(gt, dets)
    got = mt.ap()
    for k in ("AP", "AP50", "AP75"):
        assert got[k] == pytest.approx(ref[k], abs=1e-12), k
    assert got["AP_1"] == pytest.approx(ref["AP_vehicle"], abs=1e-12)
    assert got["AP50_2"] == pytest.approx(ref["AP50_pedestrian"], abs=1e-12)
    # uniform image weights of 2 leave AP unchanged
    assert mt.ap(image_weight={im["id"]: 2.0 for im in gt["images"]})["AP"] == pytest.approx(got["AP"], abs=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_match_table_ignore_equals_crowd_copies_and_dropping_fps(seed):
    from irwm.eval.ignore import MatchTable

    gt, dets = random_case(seed + 10)
    rng = np.random.default_rng(seed)
    mask = rng.random(len(dets)) < 0.3
    mt = MatchTable(gt, dets)
    got = mt.ap(mask)
    # AP50: ignoring the masked detections that are unmatched at IoU 0.5 = dropping them from the list
    fp50 = np.zeros(len(dets), bool)
    fp50[mt.index] = ~mt.tp[0] & ~mt.crowd[0]
    kept = [d for d, drop in zip(dets, mask & fp50) if not drop]
    assert got["AP50"] == pytest.approx(coco_map(gt, kept, class_names=["vehicle", "pedestrian"])["AP50"], abs=1e-12)
    # never lower than no ignoring, and nothing changes with an empty mask
    assert got["AP50"] >= mt.ap()["AP50"] - 1e-12
    assert mt.ap(np.zeros(len(dets), bool)) == mt.ap()


def test_match_table_weights_as_array_and_ap50_only():
    from irwm.eval.ignore import MatchTable

    gt, dets = random_case(3)
    rng = np.random.default_rng(0)
    for d, s in zip(dets, rng.permutation(len(dets))):  # distinct scores: duplicated images then tie-break alike
        d["score"] = (s + 1) / (len(dets) + 1)
    mt = MatchTable(gt, dets)
    w = rng.integers(0, 3, len(mt.image_ids)).astype(float)
    a = mt.ap(image_weight=w)
    b = mt.ap(image_weight={int(i): float(x) for i, x in zip(mt.image_ids, w)})
    assert a == pytest.approx(b, nan_ok=True)
    # weights = image multiplicity: equal to scoring the GT and detections with images duplicated
    gt2 = {"categories": gt["categories"], "images": [], "annotations": []}
    dets2, new_id = [], 0
    for i, x in zip(mt.image_ids, w):
        for _ in range(int(x)):
            new_id += 1
            gt2["images"].append({"id": new_id, "width": 560, "height": 448})
            gt2["annotations"] += [{**g, "id": len(gt2["annotations"]) + 1 + k, "image_id": new_id}
                                   for k, g in enumerate(a_ for a_ in gt["annotations"] if a_["image_id"] == i)]
            dets2 += [{**d, "image_id": new_id} for d in dets if d["image_id"] == i]
    ref = coco_map(gt2, dets2, class_names=["vehicle", "pedestrian"])
    assert a["AP"] == pytest.approx(ref["AP"], abs=1e-9)
    fast = mt.ap(image_weight=w, ap50_only=True)
    assert fast["AP50"] == pytest.approx(a["AP50"], abs=1e-12) and np.isnan(fast["AP"])


def test_match_table_tie_order_follows_image_ids_not_input_order():
    from irwm.eval.ignore import MatchTable

    gt, dets = random_case(5)
    ref = coco_map(gt, dets, class_names=["vehicle", "pedestrian"])
    shuffled = [dets[k] for k in np.random.default_rng(1).permutation(len(dets))]  # many tied scores
    got = MatchTable(gt, shuffled).ap()
    assert got["AP"] == pytest.approx(ref["AP"], abs=1e-12)
    assert got["AP50"] == pytest.approx(coco_map(gt, shuffled, class_names=["vehicle", "pedestrian"])["AP50"], abs=1e-12)


def test_one_track_falls_back_on_the_prior():
    # one object driving straight ahead: x varies, y does not, so the lateral slope is not identifiable
    x = np.linspace(10, 60, 50)
    z = PLANE[0] * x + PLANE[1] * 2.0 + PLANE[2]
    pts = np.c_[x, np.full(50, 2.0), z]
    w = np.full(50, 1 / 50)
    prior = np.array([0.0, 0.0, -1.5])
    coef = fit_ground_plane(pts, w, prior=prior)
    assert abs(coef[1]) < 0.02  # lateral slope stays near the prior's
    # many objects spread laterally: the data win over the prior
    rng = np.random.default_rng(1)
    xs, ys = rng.uniform(5, 70, 400), rng.uniform(-10, 10, 400)
    many = np.c_[xs, ys, PLANE[0] * xs + PLANE[1] * ys + PLANE[2]]
    coef = fit_ground_plane(many, np.full(400, 40 / 400), prior=prior)
    assert np.allclose(coef, PLANE, atol=0.02)
