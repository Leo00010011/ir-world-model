"""Scores for propagated boxes (``irwm.features.label_propagation``), from the flat table of ``label_prop_dsert.py``.

GT seeds are single objects with a known answer, so they have no false positives and no AP: read **mean IoU, recall
(IoU > 0.5 / 0.75) and centre error**, next to the ``identity`` baseline (the source box, not moved). Detector seeds
carry scores and false positives, and are scored with AP against the full GT like any detection list.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from irwm.detection.coco_val import coco_map


def paired_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU ``[N]`` of matching rows of two ``[N, 4]`` xyxy arrays; NaN rows stay NaN."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    wh = np.clip(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0, None)
    inter = wh[:, 0] * wh[:, 1]
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def centre_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    return np.linalg.norm((a[:, :2] + a[:, 2:] - b[:, :2] - b[:, 2:]) / 2, axis=1)


def box_columns(table: Mapping[str, np.ndarray]) -> list[str]:
    """``["identity", "<method>/<target>", ...]`` present in the table."""
    return ["identity"] + [k.removeprefix("box/") for k in table if k.startswith("box/")]


def boxes_of(table: Mapping[str, np.ndarray], column: str) -> np.ndarray:
    return table["src_box"] if column == "identity" else table[f"box/{column}"]


def summarise_gt(table: Mapping[str, np.ndarray], class_names: Sequence[str], keep: np.ndarray, search_px: float
                 ) -> list[dict]:
    """One dict per (source, horizon, class, subset, column) over the GT-seeded rows ``keep`` annotated at the target.

    Subset ``moved``: objects whose unmoved box is below IoU 0.5 at the target (``identity`` recall is 0 by
    construction); ``static``: the others. ``out_of_reach``: share displaced further than the search radius per axis,
    which no method can recover.
    """
    gt = table["gt_box"]
    base = keep & (table["seed"] == "gt") & np.isfinite(gt[:, 0])
    idn = paired_iou(table["src_box"], gt)
    c = (table["src_box"][:, :2] + table["src_box"][:, 2:] - gt[:, :2] - gt[:, 2:]) / 2
    far = np.abs(c).max(1, initial=0) > search_px
    out = []
    for source in sorted(set(table["source"][base].tolist())):
        for h in sorted(set(table["horizon"][base].tolist())):
            for k, name in enumerate(class_names):
                sel = base & (table["source"] == source) & (table["horizon"] == h) & (table["label"] == k)
                for subset, m in (("all", sel), ("moved", sel & (idn < 0.5)), ("static", sel & (idn >= 0.5))):
                    for col in box_columns(table):
                        box = boxes_of(table, col)
                        r = m & np.isfinite(box[:, 0])
                        if not r.any():
                            continue
                        iou = paired_iou(box[r], gt[r])
                        out.append({"source": source, "horizon": int(h), "class": name, "subset": subset,
                                    "boxes": col, "n": int(r.sum()), "mean_iou": float(iou.mean()),
                                    "recall50": float((iou > 0.5).mean()), "recall75": float((iou > 0.75).mean()),
                                    "median_centre_err_px": float(np.median(centre_distance(box[r], gt[r]))),
                                    "out_of_reach": float(far[r].mean())})
    return out


def to_detections(table: Mapping[str, np.ndarray], column: str, sel: np.ndarray) -> list[dict]:
    """COCO results (target image id, detector score) of the boxes ``column`` on rows ``sel``."""
    box = boxes_of(table, column)
    sel = sel & np.isfinite(box[:, 0])
    return [{"image_id": int(i), "category_id": int(k) + 1, "score": float(s),
             "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]}
            for i, k, s, b in zip(table["image_id"][sel], table["label"][sel], table["score"][sel], box[sel])]


def score_det(table: Mapping[str, np.ndarray], gt: dict, class_names: Sequence[str], keep: np.ndarray) -> list[dict]:
    """AP of the detector-seeded rows ``keep`` against ``gt`` (images already restricted), per source / horizon /
    box column."""
    base = keep & (table["seed"] == "det")
    out = []
    for source in sorted(set(table["source"][base].tolist())):
        for h in sorted(set(table["horizon"][base].tolist())):
            sel = base & (table["source"] == source) & (table["horizon"] == h)
            for col in box_columns(table):
                if not (sel & np.isfinite(boxes_of(table, col)[:, 0])).any():
                    continue
                out.append({"source": source, "horizon": int(h), "boxes": col,
                            **coco_map(gt, to_detections(table, col, sel), class_names=class_names)})
    return out
