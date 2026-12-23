"""Initialise a trainable ``DINODetector`` from a frozen head of another dataset (2026-11-30, user).

The KAIST heads can start from the FLIR v2 heads (``det_rgb`` / ``det_ir``, same frozen encoder:
DINOv2-Reg + Cityscapes PCA at ``native`` 448×560) instead of from scratch, so the head sees many
more distinct people than KAIST's ~1.5k pedestrian tracks. Only the **initial weights** come from
FLIR: the head is then trained and scored on KAIST alone (no cross-dataset scoring, Mission).

Every target parameter is filled from the source head, by one of these rules:

- **same shape**: copied.
- **class rows** (``class_embed.*`` weight / bias and the denoising ``label_enc``): target class
  ``k`` takes source row ``class_map[k]``. FLIR v2 → KAIST: ``[0, 1]`` = person → person,
  bike → cyclist (``irwm.data.classes.CLASS_NAMES``). The focal-loss prior bias is kept.
- **query embedding** ``transformer.tgt_embed`` (one row per two-stage proposal): the first
  ``num_queries`` rows when the target has fewer queries (900 → 300).

Source parameters with no target (e.g. encoder layers 3-5 when the target encoder has 3 layers)
are dropped and listed. A target parameter that no rule fills raises: the architectures disagree.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from irwm.detection.detector import DINODetector

_CLASS_ROW = re.compile(r"(^|\.)(class_embed\.\d+\.(weight|bias)|label_enc\.weight)$")
_QUERY_ROWS = re.compile(r"(^|\.)transformer\.tgt_embed\.weight$")


def map_head_state(src: dict[str, Tensor], dst: dict[str, Tensor],
                   class_map: Sequence[int]) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """The ``dst``-shaped state dict filled from ``src`` (rules in the module docstring), plus a report.

    Report: ``{"copied", "class_mapped", "query_sliced", "dropped": [keys]}`` (counts, dropped list).
    """
    class_map = [int(c) for c in class_map]
    out: dict[str, Tensor] = {}
    copied = class_mapped = query_sliced = 0
    for k, target in dst.items():
        if k not in src:
            raise KeyError(f"pretrained head has no parameter {k!r}: the architectures differ "
                           "(only fewer encoder layers / queries and other classes are mapped)")
        s = src[k]
        if s.shape == target.shape and not _CLASS_ROW.search(k):
            out[k] = s.clone()
            copied += 1
        elif _CLASS_ROW.search(k):
            if len(class_map) != target.shape[0]:
                raise ValueError(f"class_map has {len(class_map)} entries, {k!r} has {target.shape[0]} classes")
            if s.shape[1:] != target.shape[1:] or max(class_map) >= s.shape[0] or min(class_map) < 0:
                raise ValueError(f"{k!r}: cannot map source {tuple(s.shape)} to {tuple(target.shape)} "
                                 f"with class_map {class_map}")
            out[k] = s[class_map].clone()
            class_mapped += 1
        elif _QUERY_ROWS.search(k) and s.shape[1:] == target.shape[1:] and s.shape[0] >= target.shape[0]:
            out[k] = s[: target.shape[0]].clone()
            query_sliced += 1
        else:
            raise ValueError(f"{k!r}: pretrained shape {tuple(s.shape)} != target {tuple(target.shape)}")
    dropped = sorted(k for k in src if k not in dst)
    return out, {"copied": copied, "class_mapped": class_mapped, "query_sliced": query_sliced, "dropped": dropped}


def init_from_frozen(detector: DINODetector, name: str, class_map: Sequence[int], *,
                     encoder_tag: str | None = None) -> dict[str, Any]:
    """Load the frozen head ``name`` (``irwm.detection.frozen``) into ``detector``; returns a report.

    Checks the head's SHA-256 and that it reads the same features: ``in_channels``, ``in_proj``,
    ``stem_dim`` and, if given, ``encoder_tag`` (e.g. ``dinov2_vitb14reg_448x560_l3-6-9-12_pca1152``).
    ``detector`` stays trainable; the report records the source and what was mapped.
    """
    from irwm.detection.frozen import _sha256, frozen_dir, frozen_meta

    meta = frozen_meta(name)
    if meta["detector"].get("arch") is not None:
        raise ValueError(f"{name!r} is a {meta['detector']['arch']!r} head, not a DINODetector")
    src_det = meta["detector"]
    for key, have in (("in_channels", detector.in_channels), ("in_proj", detector.in_proj),
                      ("stem_dim", detector.detr.backbone.net.proj.out_features)):
        want = src_det.get(key, {"in_proj": None, "stem_dim": 768}.get(key))
        if want != have:
            raise ValueError(f"pretrained {name!r} has {key}={want}, this detector {key}={have}")
    src_tag = meta["encoder"].get("encoder_tag")
    if encoder_tag is not None and src_tag != encoder_tag:
        raise ValueError(f"pretrained {name!r} was trained on {src_tag!r} features, this run uses {encoder_tag!r}")
    head = frozen_dir(name) / "head.pt"
    sha = _sha256(head)
    if sha != meta["head_sha256"]:
        raise ValueError(f"{head}: SHA-256 {sha} != meta.json head_sha256 {meta['head_sha256']}")
    state, report = map_head_state(torch.load(head, map_location="cpu"), detector.state_dict(), class_map)
    detector.load_state_dict(state, strict=True)
    return {"name": name, "path": str(Path(head)), "head_sha256": sha, "dataset": meta.get("dataset"),
            "source_epoch": meta.get("epoch"), "encoder_tag": src_tag, "class_map": [int(c) for c in class_map],
            **report, "n_dropped": len(report["dropped"])}
