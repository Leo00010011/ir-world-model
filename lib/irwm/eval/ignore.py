"""COCO AP with chosen detections ignored (2026-12-15).

Use: score a region rule, e.g. "ignore unmatched detections beyond the LiDAR annotation range", with the project's
scoring rule. Two equivalent routes:

* ``MatchTable(gt, detections)`` runs pycocotools' matching **once** (``COCOeval`` bbox, area all, ``maxDets`` per
  image and class, the IoU thresholds .50:.95, crowd GT as ignore regions; the matching code of
  ``irwm.eval.tide``) and keeps per-detection flags. ``ap(ignore)`` then gives AP for any boolean ``ignore``
  mask over the input detections, in milliseconds: a masked detection **that is not matched** to a GT box at a
  given IoU threshold is ignored there (neither TP nor FP, as a detection on a crowd region); a masked detection
  that is matched stays a TP. Ignoring an unmatched detection cannot change any other detection's match, so one
  matching serves every mask. ``ap(None)`` equals ``coco_map`` (tested).
* ``with_ignored_detections(gt, detections, mask)`` writes the same rule into the GT (one crowd copy of each
  masked detection), so any COCO scorer applies it. Exact up to a side effect: another unmatched detection lying
  inside a crowd copy is ignored too. pycocotools is slow with many crowd boxes; prefer ``MatchTable`` at scale.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from irwm.eval.tide import box_iou

IOU_THRS = np.linspace(0.5, 0.95, 10)
REC_THRS = np.linspace(0.0, 1.0, 101)


def with_ignored_detections(gt: Mapping, detections: Sequence[Mapping], mask: np.ndarray) -> dict:
    """COCO GT plus a crowd copy of every ``detections[k]`` with ``mask[k]`` (``area`` = box area)."""
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if len(mask) != len(detections):
        raise ValueError(f"mask has {len(mask)} entries for {len(detections)} detections")
    out = {k: v for k, v in gt.items() if k != "annotations"}
    anns = copy.deepcopy(list(gt["annotations"]))
    next_id = max((int(a["id"]) for a in anns), default=0) + 1
    for k in np.flatnonzero(mask):
        d = detections[int(k)]
        b = [float(v) for v in d["bbox"]]
        anns.append({"id": next_id, "image_id": d["image_id"], "category_id": d["category_id"], "bbox": b,
                     "area": b[2] * b[3], "iscrowd": 1})
        next_id += 1
    out["annotations"] = anns
    return out


def _match_ious(ious: np.ndarray, crowd: np.ndarray, thr: float) -> tuple[np.ndarray, np.ndarray]:
    """``COCOeval.evaluateImg`` for one image, class and IoU threshold, GT already sorted crowd-last.

    Same rule as ``irwm.eval.tide._match``; only detections with some IoU ≥ ``thr`` are visited (the others
    cannot match). Returns (matched [D] bool, matched to a crowd region [D] bool).
    """
    n_d, n_g = ious.shape
    hit = np.zeros(n_d, bool)
    on_crowd = np.zeros(n_d, bool)
    if n_g == 0:
        return hit, on_crowd
    taken = np.zeros(n_g, bool)
    for d in np.flatnonzero(ious.max(1) >= thr):
        best, m = min(thr, 1 - 1e-10), -1
        row = ious[d]
        for g in range(n_g):
            if taken[g] and not crowd[g]:
                continue
            if m > -1 and not crowd[m] and crowd[g]:
                break
            if row[g] < best:
                continue
            best, m = row[g], g
        if m == -1:
            continue
        hit[d] = True
        on_crowd[d] = crowd[m]
        taken[m] = True
    return hit, on_crowd


def _accumulate(tp: np.ndarray, ig: np.ndarray, n_gt: float, weight: np.ndarray | None = None) -> np.ndarray:
    """COCOeval.accumulate (101-point) per IoU threshold, detections already sorted by score (descending,
    stable); ``tp`` / ``ig`` ``[T, n]``; NaN without GT."""
    if n_gt <= 0:
        return np.full(tp.shape[0], np.nan)
    ap = np.zeros(tp.shape[0])
    for t in range(tp.shape[0]):
        a, b = tp[t] & ~ig[t], ~tp[t] & ~ig[t]
        tps = np.cumsum(a if weight is None else a * weight, dtype=np.float64)
        fps = np.cumsum(b if weight is None else b * weight, dtype=np.float64)
        if len(tps) == 0:
            continue
        pr = tps / (tps + fps + np.spacing(1))
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        idx = np.searchsorted(tps / n_gt, REC_THRS, side="left")
        ok = idx < len(pr)
        ap[t] = pr[idx[ok]].sum() / len(REC_THRS)
    return ap


class MatchTable:
    """COCO match flags of every evaluated detection at ``iou_thrs``, for AP under any ignore mask.

    Attributes (``n`` = detections kept: top ``max_dets`` per image and class by score, stable):
    ``index [n]`` position in the input list, ``image_id``, ``category_id``, ``score`` ``[n]``,
    ``tp [T, n]`` matched to a non-crowd GT, ``crowd [T, n]`` matched to a crowd region,
    ``gt_image_id`` / ``gt_category_id [G]`` of the non-crowd GT boxes, ``image_ids`` the GT images (sorted);
    image weights given as an array follow that order.
    """

    def __init__(self, gt: Mapping, detections: Sequence[Mapping], *, iou_thrs: np.ndarray = IOU_THRS,
                 max_dets: int = 100):
        self.iou_thrs = np.asarray(iou_thrs, dtype=np.float64)
        self.n_input = len(detections)
        self.cats = sorted(int(c["id"]) for c in gt["categories"])
        known = {int(i["id"]) for i in gt["images"]}
        g = defaultdict(list)
        for a in gt["annotations"]:
            g[(int(a["image_id"]), int(a["category_id"]))].append((a["bbox"], bool(a.get("iscrowd", 0))))
        real = [(i, c) for (i, c), rows in g.items() for _, cr in rows if not cr]
        self.gt_image_id = np.array([r[0] for r in real], np.int64)
        self.gt_category_id = np.array([r[1] for r in real], np.int64)
        d = defaultdict(list)
        for k, det in enumerate(detections):
            i = int(det["image_id"])
            if i not in known:
                raise ValueError(f"detection on image_id {i}, which is not in the GT")
            d[(i, int(det["category_id"]))].append(k)
        T = len(self.iou_thrs)
        idx, tp, crowd = [], [], []
        for (i, c), ks in d.items():
            ks = np.asarray(ks)
            s = np.array([float(detections[k]["score"]) for k in ks])
            o = np.argsort(-s, kind="mergesort")[:max_dets]
            ks, s = ks[o], s[o]
            b = np.array([detections[k]["bbox"] for k in ks], dtype=np.float64).reshape(-1, 4)
            rows = g.get((i, c), [])
            gb = np.array([r[0] for r in rows], dtype=np.float64).reshape(-1, 4)
            gc = np.array([r[1] for r in rows], dtype=bool)
            o_g = np.argsort(gc.astype(int), kind="mergesort")  # COCO: crowd GT last
            ious = box_iou(b, gb[o_g], gc[o_g])
            t_tp = np.zeros((T, len(ks)), bool)
            t_cr = np.zeros((T, len(ks)), bool)
            for t, thr in enumerate(self.iou_thrs):
                hit, on_crowd = _match_ious(ious, gc[o_g], thr)
                t_cr[t] = on_crowd
                t_tp[t] = hit & ~on_crowd
            idx.append(ks)
            tp.append(t_tp)
            crowd.append(t_cr)
        self.index = np.concatenate(idx) if idx else np.zeros(0, np.int64)
        self.tp = np.concatenate(tp, axis=1) if tp else np.zeros((T, 0), bool)
        self.crowd = np.concatenate(crowd, axis=1) if crowd else np.zeros((T, 0), bool)
        self.image_id = np.array([int(detections[k]["image_id"]) for k in self.index], np.int64)
        self.category_id = np.array([int(detections[k]["category_id"]) for k in self.index], np.int64)
        self.score = np.array([float(detections[k]["score"]) for k in self.index], np.float64)
        self.image_ids = np.array(sorted(known), np.int64)
        self._det_pos = np.searchsorted(self.image_ids, self.image_id)
        self._gt_pos = np.searchsorted(self.image_ids, self.gt_image_id)
        # per class: kept detections in COCO accumulate order (score descending, stable over input order)
        self._order = {}
        for c in self.cats:
            k = np.flatnonzero(self.category_id == c)
            # COCOeval concatenates images in id order, each by score (stable over input order), then sorts
            # stably by score: ties fall back to image order
            k = k[np.lexsort((self.index[k], -self.score[k], self.image_id[k]))]
            self._order[c] = k[np.argsort(-self.score[k], kind="mergesort")]

    def ignored(self, ignore: np.ndarray | None = None) -> np.ndarray:
        """``[T, n]``: ignored at each threshold (crowd match, or masked and not a TP)."""
        if ignore is None:
            return self.crowd
        ignore = np.asarray(ignore, dtype=bool).reshape(-1)
        if len(ignore) != self.n_input:
            raise ValueError(f"ignore has {len(ignore)} entries for {self.n_input} detections")
        return self.crowd | (ignore[self.index][None, :] & ~self.tp)

    def ap(self, ignore: np.ndarray | None = None, image_weight: Mapping[int, float] | np.ndarray | None = None,
           *, ap50_only: bool = False) -> dict[str, float]:
        """``AP``, ``AP50``, ``AP75`` (means over classes with GT) and ``AP_<cat id>`` / ``AP50_<cat id>``.

        ``image_weight``: multiplicity of each image (bootstrap resamples), a mapping image id → weight (missing
        images weigh 0) or an array over ``image_ids``. ``ap50_only``: compute IoU 0.5 only (fast; the other keys
        are then NaN).
        """
        ig = self.ignored(ignore)
        if image_weight is None:
            w_img = None
        elif isinstance(image_weight, Mapping):
            w_img = np.array([float(image_weight.get(int(i), 0.0)) for i in self.image_ids])
        else:
            w_img = np.asarray(image_weight, dtype=np.float64).reshape(-1)
            if len(w_img) != len(self.image_ids):
                raise ValueError(f"image_weight has {len(w_img)} entries for {len(self.image_ids)} images")
        rows = slice(0, 1) if ap50_only else slice(None)
        out, per = {}, {}
        for c in self.cats:
            o = self._order[c]
            g = self.gt_category_id == c
            n_gt = float(g.sum()) if w_img is None else float(w_img[self._gt_pos[g]].sum())
            w = None if w_img is None else w_img[self._det_pos[o]]
            per[c] = _accumulate(self.tp[rows][:, o], ig[rows][:, o], n_gt, w)
            out[f"AP_{c}"] = float("nan") if ap50_only else float(np.mean(per[c]))
            out[f"AP50_{c}"] = float(per[c][0])
        have = [c for c in self.cats if not np.isnan(per[c][0])]
        mean = lambda f: float(np.mean([f(per[c]) for c in have])) if have else float("nan")
        t75 = int(np.argmin(np.abs(self.iou_thrs - 0.75)))
        out["AP50"] = mean(lambda a: a[0])
        out["AP"] = float("nan") if ap50_only else mean(np.mean)
        out["AP75"] = float("nan") if ap50_only else mean(lambda a: a[t75])
        return out
