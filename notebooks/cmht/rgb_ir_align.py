"""RGB ↔ IR alignment of CMHT labels: spatial (field of view) and temporal (label time shift).

Helper for ``rgb_ir_alignment.ipynb``. Analysis only: nothing in ``lib/`` or ``projects/`` imports it.

The 2D boxes of both cameras are projections of the same hand-labelled 3D LiDAR boxes, and the object ids
are shared across cameras. So an object seen by both cameras gives one box correspondence RGB → IR, and
many of them fit the RGB → IR image mapping without any calibration file.

- **Spatial:** a similarity transform (scale, rotation, translation) RGB px → IR px, fitted with RANSAC on
  the corners of id-matched boxes. Only *far* objects (small boxes) are used: the cameras sit apart, so
  near objects carry extra parallax (they land up to ≈ 40 px further right in IR). Boxes that touch an
  image border are skipped (they are clipped, so their corners are not the object's corners).
- **Temporal:** RGB and IR labelled frames are paired by log time, optionally after shifting the RGB time
  by a lag ``lag_ms(t)``. At night the IR labels are attached to IR images up to ≈ 1 s too late, so the
  right lag is estimated from the labels themselves (the lag that makes the two label sets agree best).

Boxes go through ``irwm.data.cmht.parse_labels`` (FireHydrant dropped, clipped, degenerate dropped), so
every count here matches what the detection data module trains on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from irwm.data.cmht import DRIVES, cmht_frames_root, load_index, parse_labels, split_of

SIZE = {"rgb": (1280, 720), "thermal": (640, 512)}  # (W, H)
IR_W, IR_H = SIZE["thermal"]


# ------------------------------------------------------------------------------------------------ labels

@dataclass
class Frame:
    """The kept boxes of one labelled frame (xyxy, native px), keyed by object id."""
    frame: int
    t_ns: int
    boxes: dict[int, np.ndarray]  # object id -> xyxy
    classes: dict[int, str]  # object id -> source class


@dataclass
class Camera:
    frames: list[Frame]  # labelled frames, sorted by time
    t_ns: np.ndarray  # [N] their log times
    all_t_ns: np.ndarray  # log time of every extracted frame (labelled or not)


@dataclass
class Drive:
    name: str
    t_start_ns: int
    rgb: Camera
    thermal: Camera
    extra: dict = field(default_factory=dict)


def load_drive(name: str) -> Drive:
    ix = load_index(name)
    cams = {}
    for cam in ("rgb", "thermal"):
        c = ix["cameras"][cam]
        lt = np.asarray(c["log_time_ns"], dtype=np.int64)
        frames = []
        for k in sorted(int(f) for f in c["labels"]):
            p = parse_labels(c["labels"][str(k)], *SIZE[cam])
            xyxy = np.c_[p.boxes[:, :2], p.boxes[:, :2] + p.boxes[:, 2:]].astype(np.float64)
            frames.append(Frame(k, int(lt[k]), {int(o): b for o, b in zip(p.object_ids, xyxy)},
                                {int(o): s for o, s in zip(p.object_ids, p.source_classes)}))
        cams[cam] = Camera(frames, np.array([f.t_ns for f in frames], dtype=np.int64), lt)
    return Drive(name, int(ix["t_start_ns"]), cams["rgb"], cams["thermal"])


def load_all() -> dict[str, Drive]:
    return {d: load_drive(d) for d in DRIVES}


def touches(b: np.ndarray, cam: str, margin: float = 2.0) -> bool:
    W, H = SIZE[cam]
    return b[0] < margin or b[1] < margin or b[2] > W - margin or b[3] > H - margin


def _nearest(sorted_t: np.ndarray, q: np.ndarray) -> np.ndarray:
    j = np.clip(np.searchsorted(sorted_t, q), 1, len(sorted_t) - 1)
    return np.where(np.abs(sorted_t[j - 1] - q) <= np.abs(sorted_t[j] - q), j - 1, j)


def pair_frames(dr: Drive, lag_ms=None, max_dt_ms: float = 50.0) -> list[tuple[Frame, Frame, float]]:
    """One-to-one pairs (RGB labelled frame, IR labelled frame, residual Δt ms).

    The IR partner of an RGB frame at time t is the IR labelled frame nearest to ``t + lag_ms(t)``; pairs
    must be mutual nearest neighbours (in shifted time) and within ``max_dt_ms``. ``lag_ms=None`` is the
    plain nearest-log-time pairing.
    """
    rt = dr.rgb.t_ns.astype(np.float64)
    shift = np.zeros_like(rt) if lag_ms is None else np.asarray(lag_ms(rt), dtype=np.float64) * 1e6
    q = rt + shift
    tt = dr.thermal.t_ns.astype(np.float64)
    jj = _nearest(tt, q)
    order = np.argsort(q)
    back = order[_nearest(q[order], tt)]  # nearest shifted RGB time for every IR frame
    out = []
    for a, b in enumerate(jj):
        dt = (tt[b] - q[a]) / 1e6
        if abs(dt) <= max_dt_ms and back[b] == a:
            out.append((dr.rgb.frames[a], dr.thermal.frames[b], float(dt)))
    return out


# ------------------------------------------------------------------------------------------- geometry

def map_xyxy(b: np.ndarray, A: np.ndarray, dx: float = 0.0) -> np.ndarray:
    """RGB xyxy → IR xyxy under the 2×3 similarity ``A`` (+ an optional extra x shift, for parallax)."""
    b = np.atleast_2d(b)
    p1 = b[:, :2] @ A[:, :2].T + A[:, 2]
    p2 = b[:, 2:] @ A[:, :2].T + A[:, 2]
    out = np.c_[np.minimum(p1, p2), np.maximum(p1, p2)]
    out[:, [0, 2]] += dx
    return out


def visible_fraction(m: np.ndarray, W: int = IR_W, H: int = IR_H) -> np.ndarray:
    """Fraction of each (mapped) xyxy box's area that lies inside the W×H frame."""
    m = np.atleast_2d(m)
    area = np.maximum((m[:, 2] - m[:, 0]) * (m[:, 3] - m[:, 1]), 1e-9)
    iw = np.clip(np.minimum(m[:, 2], W) - np.maximum(m[:, 0], 0), 0, None)
    ih = np.clip(np.minimum(m[:, 3], H) - np.maximum(m[:, 1], 0), 0, None)
    return iw * ih / area


def matched_boxes(pairs) -> dict[str, np.ndarray]:
    """Id-matched, border-free box pairs: ``rgb`` [N,4], ``ir`` [N,4], ``dt`` [N] ms, ``cls`` [N]."""
    R, T, dts, cls = [], [], [], []
    for fr, ft, dt in pairs:
        for k in fr.boxes.keys() & ft.boxes.keys():
            br, bt = fr.boxes[k], ft.boxes[k]
            if touches(br, "rgb") or touches(bt, "thermal"):
                continue
            R.append(br), T.append(bt), dts.append(dt), cls.append(fr.classes[k])
    return {"rgb": np.array(R).reshape(-1, 4), "ir": np.array(T).reshape(-1, 4), "dt": np.array(dts),
            "cls": np.array(cls)}


def fit_similarity(rgb: np.ndarray, ir: np.ndarray, thr_px: float = 3.0, seed: int = 0):
    """RANSAC similarity RGB → IR on box corners (top-left and bottom-right). Returns ``(A, inlier_mask)``."""
    cv2.setRNGSeed(seed)
    S = np.r_[rgb[:, :2], rgb[:, 2:]].astype(np.float32)
    D = np.r_[ir[:, :2], ir[:, 2:]].astype(np.float32)
    A, inl = cv2.estimateAffinePartial2D(S, D, method=cv2.RANSAC, ransacReprojThreshold=thr_px,
                                         maxIters=10000, confidence=0.999)
    return A.astype(np.float64), inl.ravel().astype(bool)


def describe(A: np.ndarray) -> dict[str, float]:
    return {"scale": float(np.hypot(*A[0, :2])), "rot_deg": float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))),
            "tx": float(A[0, 2]), "ty": float(A[1, 2])}


def ir_footprint_in_rgb(A: np.ndarray) -> np.ndarray:
    """The IR frame's 4 corners in RGB px (closed polygon order)."""
    M = np.r_[A, [[0, 0, 1]]]
    c = np.array([[0, 0, 1], [IR_W, 0, 1], [IR_W, IR_H, 1], [0, IR_H, 1]], dtype=np.float64)
    return (np.linalg.inv(M) @ c.T).T[:, :2]


# ------------------------------------------------------------------------------------------- temporal

def label_cost(fr: Frame, ft: Frame, A: np.ndarray) -> tuple[float, int]:
    """Median over shared border-free objects of the mean |corner error| (px) of mapped RGB vs IR box."""
    errs = [np.abs(map_xyxy(fr.boxes[k], A)[0] - ft.boxes[k]).mean()
            for k in fr.boxes.keys() & ft.boxes.keys()
            if not touches(fr.boxes[k], "rgb") and not touches(ft.boxes[k], "thermal")]
    return (float(np.median(errs)), len(errs)) if errs else (np.nan, 0)


def lag_scan(dr: Drive, A: np.ndarray, lags_ms, sel: np.ndarray | None = None, cap_px: float = 100.0):
    """Mean label cost (capped) of RGB frames ``sel`` vs the IR labelled frame nearest to ``t + lag``."""
    sel = np.arange(len(dr.rgb.frames)) if sel is None else sel
    tt = dr.thermal.t_ns
    out = []
    for lag in lags_ms:
        jj = _nearest(tt, dr.rgb.t_ns[sel] + int(lag * 1e6))
        c = np.array([label_cost(dr.rgb.frames[i], dr.thermal.frames[j], A)[0] for i, j in zip(sel, jj)])
        out.append(np.nanmean(np.minimum(c, cap_px)) if np.isfinite(c).any() else np.nan)
    return np.array(out)


def estimate_lag_track(dr: Drive, A: np.ndarray, win_s: float = 20.0, step_s: float = 10.0,
                       lags_ms=tuple(range(-500, 1601, 50)), min_contrast_px: float = 3.0,
                       min_frames: int = 20):
    """Label lag (ms) in sliding windows. A window is *valid* when its frames have matched objects and the
    cost curve has a clear minimum (max − min ≥ ``min_contrast_px``; a stationary car gives a flat curve).

    Returns ``(centres_s, best_lag_ms, valid, curves)`` with centres in seconds from the drive start.
    """
    rt = dr.rgb.t_ns
    t0, t1 = rt[0], rt[-1]
    centres, best, valid, curves = [], [], [], []
    for ws in np.arange(t0, t1, step_s * 1e9):
        sel = np.where((rt >= ws) & (rt < ws + win_s * 1e9))[0]
        if len(sel) < min_frames:
            continue
        c = lag_scan(dr, A, lags_ms, sel)
        ok = np.isfinite(c).all() and (c.max() - c.min()) >= min_contrast_px
        centres.append((ws + win_s * 0.5e9 - dr.t_start_ns) / 1e9)
        best.append(lags_ms[int(np.nanargmin(c))] if np.isfinite(c).any() else np.nan)
        valid.append(bool(ok))
        curves.append(c)
    return np.array(centres), np.array(best, dtype=np.float64), np.array(valid), np.array(curves)


def lag_function(dr: Drive, centres_s, best_ms, valid, smooth: int = 3):
    """Piecewise-linear lag(t) through the valid windows (running median of ``smooth``), held at the ends."""
    c, b = centres_s[valid], best_ms[valid]
    if len(c) == 0:
        return lambda t_ns: np.zeros_like(np.asarray(t_ns, dtype=np.float64))
    if smooth > 1 and len(b) >= smooth:
        h = smooth // 2
        b = np.array([np.median(b[max(0, i - h):i + h + 1]) for i in range(len(b))])
    t0 = dr.t_start_ns
    return lambda t_ns: np.interp((np.asarray(t_ns, dtype=np.float64) - t0) / 1e9, c, b)


# ------------------------------------------------------------------------------------------ disparity

def object_table(dr: Drive, pairs, A: np.ndarray, dx: float = 0.0) -> dict[str, np.ndarray]:
    """One row per object in a paired frame: RGB objects (with their visible fraction in IR) and IR-only.

    Columns: ``kind`` ('rgb' | 'ir_only'), ``in_ir`` (RGB object also in the IR label), ``vf`` (visible
    fraction of the mapped RGB box in the IR frame; NaN for IR-only), ``cls``, ``split``, ``t_s``.
    """
    rows = []
    for fr, ft, _ in pairs:
        split = split_of(dr.name, fr.t_ns) or "none"
        t_s = (fr.t_ns - dr.t_start_ns) / 1e9
        ks = list(fr.boxes)
        vf = visible_fraction(map_xyxy(np.array([fr.boxes[k] for k in ks]), A, dx)) if ks else []
        for k, v in zip(ks, vf):
            rows.append(("rgb", k in ft.boxes, float(v), fr.classes[k], split, t_s))
        for k in ft.boxes.keys() - fr.boxes.keys():
            rows.append(("ir_only", False, np.nan, ft.classes[k], split, t_s))
    cols = list(zip(*rows)) if rows else [[]] * 6
    names = ("kind", "in_ir", "vf", "cls", "split", "t_s")
    return {n: np.array(c) for n, c in zip(names, cols)}


def frame_table(pairs, A: np.ndarray, vis_thr: float = 0.0, dx: float = 0.0) -> dict[str, np.ndarray]:
    """Per paired frame: ``n_rgb`` (all RGB boxes), ``n_rgb_fov`` (RGB boxes with visible fraction > thr in
    IR), ``n_ir``."""
    n_rgb, n_fov, n_ir = [], [], []
    for fr, ft, _ in pairs:
        b = np.array(list(fr.boxes.values())).reshape(-1, 4)
        vf = visible_fraction(map_xyxy(b, A, dx)) if len(b) else np.zeros(0)
        n_rgb.append(len(b)), n_fov.append(int((vf > vis_thr).sum())), n_ir.append(len(ft.boxes))
    return {"n_rgb": np.array(n_rgb), "n_rgb_fov": np.array(n_fov), "n_ir": np.array(n_ir)}


# ------------------------------------------------------------------------------------------------ images

def read(drive: str, cam: str, frame: int, gray: bool = False) -> np.ndarray:
    p = cmht_frames_root() / drive / cam / f"{frame:06d}.png"
    if gray:
        return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im


def edges(g: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), sigma)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def warp_rgb_to_ir(img: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RGB image (or edge map) resampled onto the IR 640×512 grid, plus the valid-pixel mask."""
    w = cv2.warpAffine(img, A, (IR_W, IR_H), flags=cv2.INTER_LINEAR)
    m = cv2.warpAffine(np.ones(img.shape[:2], np.float32), A, (IR_W, IR_H)) > 0.5
    return w, m


def ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    a, b = a[mask].astype(np.float64), b[mask].astype(np.float64)
    a, b = (a - a.mean()) / (a.std() + 1e-9), (b - b.mean()) / (b.std() + 1e-9)
    return float((a * b).mean())


def shift_A(A: np.ndarray, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    B = A.copy()
    B[:, 2] += [dx, dy]
    return B


def ncc_shift_map(e_rgb: np.ndarray, e_ir: np.ndarray, A: np.ndarray, DX, DY) -> np.ndarray:
    """Edge NCC of warped RGB vs IR for every integer extra shift (dx in DX, dy in DY): [len(DY), len(DX)].

    Same as warping with ``shift_A(A, dx, dy)`` for each shift (a translation added to A is a translation
    of the warped image), but the RGB edge map is warped once and then shifted by slicing.
    """
    w, m = warp_rgb_to_ir(e_rgb, A)
    out = np.full((len(DY), len(DX)), np.nan)
    for a, dy in enumerate(DY):
        for b, dx in enumerate(DX):
            dx, dy = int(dx), int(dy)
            # warped pixel (x, y) moves to (x + dx, y + dy)
            ys, yd = (slice(0, IR_H - dy), slice(dy, IR_H)) if dy >= 0 else (slice(-dy, IR_H), slice(0, IR_H + dy))
            xs, xd = (slice(0, IR_W - dx), slice(dx, IR_W)) if dx >= 0 else (slice(-dx, IR_W), slice(0, IR_W + dx))
            out[a, b] = ncc(w[ys, xs], e_ir[yd, xd], m[ys, xs])
    return out


def box_edge_contrast(e: np.ndarray, b: np.ndarray) -> float:
    """Mean edge energy inside a box ÷ in a ring of half its size around it (≫ 1 when the box sits on an
    object). Used to see which image a label actually describes."""
    H, W = e.shape
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    X1, Y1, X2, Y2 = (int(round(v)) for v in (max(0, x1 - w / 2), max(0, y1 - h / 2),
                                                min(W, x2 + w / 2), min(H, y2 + h / 2)))
    i1, j1, i2, j2 = (int(round(v)) for v in b)
    ai, ao = (i2 - i1) * (j2 - j1), (X2 - X1) * (Y2 - Y1) - (i2 - i1) * (j2 - j1)
    if ai <= 0 or ao <= 0:
        return np.nan
    inner = e[j1:j2, i1:i2].sum()
    outer = e[Y1:Y2, X1:X2].sum() - inner
    return float((inner / ai) / (outer / ao + 1e-9))
