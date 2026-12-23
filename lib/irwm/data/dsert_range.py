"""DSERT-RoLL: distance of an image box from the LiDAR, and the LiDAR annotation range (2026-12-15).

DSERT boxes are LiDAR cuboids annotated up to ``ANNOTATION_RANGE_M`` = 70 m (horizontal distance of the cuboid
centre in the Livox frame; the test split's farthest box is at 70.0 m). Objects beyond it have no box, so a correct
detection of one counts as a background false positive. These helpers place any 2D box (a detection) at a
distance, so that such detections can be found and ignored.

**Method (flat ground ahead).** The road is a plane ``z = a·x + b·y + c`` in the Livox frame (x forward, y left,
z up), fitted per sequence to the bottoms of its annotated cuboids (``fit_ground_plane``, each object counted
once), pulled towards a prior plane of the same rig calibration (pooled over many sequences), because many
sequences hold only 1–3 objects, which cannot fix a plane on their own. A box's bottom-centre
pixel is cast as a ray from the camera (``calibration.Livox.<cam>`` maps Livox → camera, ``<cam>.intrinsic``) and
intersected with that plane; the distance is the horizontal distance ``hypot(x, y)`` of the hit point, as
``DsertRecord.distances`` is for the cuboid centre. A ray that does not reach the ground ahead (box bottom at or
above the horizon) gets ``inf``. On GT boxes the estimate is ≈ 10 % short for vehicles (the box bottom is the
cuboid's near face) and ≈ 2 % short for pedestrians, with a wider spread beyond 60 m where hills and pitch matter
(``notebooks/dsert/dsert_bkg_range.ipynb`` §2).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from irwm.data.dsert import FRAME_SIZE, FovMode, Modality, fov_crop

ANNOTATION_RANGE_M = 70.0
CAMERA_KEY = {"rgb": "RGB_L", "thermal": "Thermal_L"}


def cuboid_bottoms(label: Mapping, *, track_weights: bool = False):
    """Bottom-centres (Livox frame, ``float64 [N, 3]``) of every annotated cuboid of a ``label.pkl``.

    With ``track_weights``, also returns ``[N]`` weights ``1 / (frames of that track)``, so that each physical
    object counts once in a fit (frames of one track are near-duplicates).
    """
    pts, tracks = [], []
    for f in label["info"]:
        a = f["annos"]
        loc = np.asarray(a["location"], dtype=np.float64).reshape(-1, 3)
        dim = np.asarray(a["dimensions"], dtype=np.float64).reshape(-1, 3)  # (length, width, height)
        pts.append(np.c_[loc[:, :2], loc[:, 2] - dim[:, 2] / 2])
        tracks.append(np.asarray(a.get("obj_ids", np.zeros(len(loc))), dtype=np.int64).reshape(-1))
    p = np.concatenate(pts) if pts else np.zeros((0, 3))
    if not track_weights:
        return p
    t = np.concatenate(tracks) if tracks else np.zeros(0, np.int64)
    _, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
    return p, 1.0 / cnt[inv]


# pseudo-observations that carry a prior plane: a grid over the region the cameras see
_PRIOR_X = np.array([10.0, 25.0, 40.0, 55.0, 70.0])
_PRIOR_Y = np.array([-10.0, 0.0, 10.0])


def fit_ground_plane(points: np.ndarray, weights: np.ndarray | None = None, *, prior: np.ndarray | None = None,
                     prior_strength: float = 3.0, n_trim: int = 3, min_points: int = 10) -> np.ndarray | None:
    """``[a, b, c]`` of ``z = a·x + b·y + c``: weighted least squares with ``n_trim`` rounds of outlier trimming.

    ``points``: ``[N, 3]`` ground contacts (e.g. ``cuboid_bottoms``); ``weights`` per point (default 1; use
    ``track_weights`` so that every object counts once). Each round keeps the points whose residual is below
    max(0.3 m, its 90th percentile). ``prior``: a plane the fit is pulled towards, as ``prior_strength`` units of
    weight (= objects, with track weights) spread over a grid of ground points 10–70 m ahead, ±10 m. A sequence with
    one or two objects, which cannot fix a plane, then falls back on the prior. ``None`` when fewer than
    ``min_points`` points are given and there is no prior.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    w = np.ones(len(p)) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    if prior is None and len(p) < min_points:
        return None
    if prior is not None:
        gx, gy = np.meshgrid(_PRIOR_X, _PRIOR_Y)
        gx, gy = gx.ravel(), gy.ravel()
        pa, pb, pc = np.asarray(prior, dtype=np.float64)
        q = np.c_[gx, gy, pa * gx + pb * gy + pc]
        wq = np.full(len(q), prior_strength / len(q))
    else:
        q, wq = np.zeros((0, 3)), np.zeros(0)

    def solve(keep):
        pts = np.r_[p[keep], q]
        ww = np.sqrt(np.r_[w[keep], wq])
        a = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))] * ww[:, None]
        return np.linalg.lstsq(a, pts[:, 2] * ww, rcond=None)[0]

    keep = np.ones(len(p), bool)
    coef = solve(keep)
    for _ in range(n_trim if len(p) else 0):
        r = np.abs(p[:, 0] * coef[0] + p[:, 1] * coef[1] + coef[2] - p[:, 2])
        keep = r <= max(0.3, float(np.percentile(r, 90)))
        coef = solve(keep)
    return coef


def calibration_key(calibration: Mapping, modality: Modality = "rgb") -> tuple:
    """A hashable key of the Livox → camera transform (rounded): sequences with equal keys share the rig geometry."""
    t = np.asarray(calibration["Livox"][CAMERA_KEY[modality]], dtype=np.float64)
    return tuple(np.round(t[:3], 3).ravel().tolist())


def frame_to_native(xy: np.ndarray, modality: Modality, fov: FovMode = "common",
                    frame_size: tuple[int, int] = FRAME_SIZE) -> np.ndarray:
    """Frame px ``[N, 2]`` (as ``DsertSplit`` and the detections use) → native camera px (inverse of ``map_boxes``)."""
    left, top, cw, ch = fov_crop(modality, fov)
    size = frame_size if fov == "common" else (cw, ch)
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    return np.c_[left + xy[:, 0] * cw / size[0], top + xy[:, 1] * ch / size[1]]


def ground_distance(boxes_xywh: np.ndarray, modality: Modality, calibration: Mapping, plane: np.ndarray, *,
                    fov: FovMode = "common", frame_size: tuple[int, int] = FRAME_SIZE) -> np.ndarray:
    """``float64 [N]``: horizontal distance (m, Livox frame) of the ground under each box's bottom-centre.

    ``boxes_xywh`` in frame px; ``calibration`` = the sequence's ``meta.calibration``; ``plane`` from
    ``fit_ground_plane``. ``inf`` where the ray does not hit the ground in front of the camera.
    """
    b = np.asarray(boxes_xywh, dtype=np.float64).reshape(-1, 4)
    if len(b) == 0:
        return np.zeros(0)
    uv = frame_to_native(np.c_[b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3]], modality, fov, frame_size)
    cam = CAMERA_KEY[modality]
    k = np.asarray(calibration[cam]["intrinsic"], dtype=np.float64)
    cam_from_livox = np.asarray(calibration["Livox"][cam], dtype=np.float64)
    livox_from_cam = np.linalg.inv(cam_from_livox)
    rays = livox_from_cam[:3, :3] @ (np.linalg.inv(k) @ np.c_[uv, np.ones(len(uv))].T)  # [3, N]
    c0 = livox_from_cam[:3, 3]
    a, bb, c = np.asarray(plane, dtype=np.float64)
    denom = rays[2] - a * rays[0] - bb * rays[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (a * c0[0] + bb * c0[1] + c - c0[2]) / denom
    hit = c0[:, None] + t * rays
    dist = np.hypot(hit[0], hit[1])
    dist[~(t > 0) | (hit[0] <= 0)] = np.inf  # parallel, behind the camera, or hitting the ground behind the car
    return dist
