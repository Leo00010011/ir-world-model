"""Training-free propagation of boxes from one frame's features to another's (2026-12-30).

Why: the frozen detectors limit every world-model number (an object the head misses, or boxes loosely, on real
features says nothing about the forecast). Here the box is **given** in a source frame and is only *moved* to the
target frame, by matching that object's own features. No head is involved, so what is measured is whether the target
features (real, forecast or stale) still hold the object at the right place.

Methods, simplest first. All take L2-normalised token features ``[H', W', C]`` of a source and a target frame and
``N`` source boxes, and return ``N`` target boxes with a confidence:

- ``mask_knn``: the label propagation used to evaluate self-supervised features on DAVIS (CRW, Jabri et al. 2020;
  DINO, Caron et al. 2021; DINOv3). Every target token takes the softmax-weighted label of its ``topk`` most similar source
  tokens within a spatial radius. The labels are the boxes as soft token masks. The propagated mask becomes a box through its
  moments, relative to the source mask's moments, so the 14 px token grid does not quantise the box.
- ``template``: SiamFC-style matching (Bertinetto et al. 2016). A ``grid × grid`` template of features inside the box
  is compared with the target at every shift and scale, coarse then fine; the best mean cosine wins.
- ``flow``: Median Flow (Kalal et al. 2010) on features. Points inside the box are matched one by one, the half with the worst
  forward-backward error is dropped, and the median displacement and median scale change move the box.

The baseline is the source box itself (no motion); a method that does not beat it has tracked nothing.

Conventions: boxes are ``xyxy`` in encoder-input px, token ``(i, j)`` is centred at ``((j + .5)·patch, (i + .5)·patch)``.
All methods share one search radius ``search_px`` per axis, and never move an object further than about that.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class PropagationConfig:
    patch: int = 14
    search_px: float = 112.0  # max displacement per axis (8 tokens)
    max_scale: float = 2.0  # box size change is clamped to [1 / max_scale, max_scale]
    # mask_knn: DINO's DAVIS evaluation values
    topk: int = 5
    temperature: float = 0.1
    mask_threshold: float = 0.5  # of the mask's maximum
    # template / flow
    grid: int = 7  # points per box side
    min_extent_px: float = 28.0  # smaller boxes are sampled over this extent (2 tokens), centred on the box
    upsample: int = 4  # template: target feature upsampling (3.5 px cells)
    coarse_step_px: float = 7.0
    coarse_scales: tuple[float, ...] = (0.7, 0.85, 1.0, 1.18, 1.4)
    fine_step_px: float = 1.75
    fine_scales: tuple[float, ...] = (0.92, 0.96, 1.0, 1.04, 1.08)  # width and height independently
    match_temperature: float = 0.05  # flow: 3 × 3 soft-argmax
    chunk: int = 32  # boxes per batch (memory only)


def normalise(feats: Tensor) -> Tensor:
    """``[..., C]`` → fp32 with unit L2 norm, so a dot product is a cosine."""
    return F.normalize(feats.float(), dim=-1)


# --------------------------------------------------------------------------- geometry
def token_centres(h: int, w: int, patch: int, device=None) -> Tensor:
    """``[H'·W', 2]`` token centres (x, y) in px, row-major."""
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return (torch.stack([x, y], -1).reshape(-1, 2).float() + 0.5) * patch


def box_token_masks(boxes: Tensor, h: int, w: int, patch: int) -> Tensor:
    """``[N, 4]`` xyxy → ``[N, H', W']``: the share of each token cell covered by the box."""
    def cover(lo: Tensor, hi: Tensor, n: int) -> Tensor:
        e = torch.arange(n, device=boxes.device).float() * patch
        return ((torch.minimum(hi[:, None], e + patch) - torch.maximum(lo[:, None], e)) / patch).clamp(0, 1)

    return cover(boxes[:, 1], boxes[:, 3], h)[:, :, None] * cover(boxes[:, 0], boxes[:, 2], w)[:, None, :]


def move_boxes(boxes: Tensor, shift: Tensor, scale: Tensor, size: tuple[int, int], max_scale: float) -> Tensor:
    """Shift centres by ``shift [N, 2]`` px, scale (w, h) by ``scale [N, 2]`` (clamped), clip to ``size = (H, W)``."""
    centre, wh = (boxes[:, :2] + boxes[:, 2:]) / 2 + shift, boxes[:, 2:] - boxes[:, :2]
    wh = wh * scale.clamp(1 / max_scale, max_scale)
    out = torch.cat([centre - wh / 2, centre + wh / 2], 1)
    lim = torch.tensor([size[1], size[0], size[1], size[0]], device=boxes.device, dtype=out.dtype)
    return torch.minimum(out.clamp(min=0), lim)


def _sample_region(boxes: Tensor, cfg: PropagationConfig) -> tuple[Tensor, Tensor]:
    """Centres ``[N, 2]`` and point offsets ``[N, K, 2]`` of a regular grid inside each box (≥ ``min_extent_px``)."""
    wh = (boxes[:, 2:] - boxes[:, :2]).clamp(min=cfg.min_extent_px)
    t = (torch.arange(cfg.grid, device=boxes.device).float() + 0.5) / cfg.grid - 0.5
    gy, gx = torch.meshgrid(t, t, indexing="ij")
    return (boxes[:, :2] + boxes[:, 2:]) / 2, torch.stack([gx, gy], -1).reshape(1, -1, 2) * wh[:, None]


def _norm_xy(xy: Tensor, size: tuple[int, int]) -> Tensor:
    """px (x, y) → ``grid_sample`` coordinates (``align_corners=False``)."""
    return 2 * xy / torch.tensor([size[1], size[0]], device=xy.device, dtype=xy.dtype) - 1


def _sample_feats(feats: Tensor, xy: Tensor, size: tuple[int, int]) -> Tensor:
    """Bilinear, renormalised features ``[N, K, C]`` of ``feats [H', W', C]`` at px ``xy [N, K, 2]``."""
    out = F.grid_sample(feats.permute(2, 0, 1)[None], _norm_xy(xy, size)[None], padding_mode="border",
                        align_corners=False)
    return F.normalize(out[0].permute(1, 2, 0), dim=-1)


# --------------------------------------------------------------------------- mask_knn
def _peak_component(heat: Tensor, threshold: float) -> Tensor:
    """Zero ``heat [N, H', W']`` outside the 8-connected region above ``threshold · max`` that holds the maximum."""
    n, h, w = heat.shape
    flat = heat.flatten(1)
    keep = heat >= threshold * flat.amax(1).clamp(min=1e-12)[:, None, None]
    reg = F.one_hot(flat.argmax(1), h * w).view(n, 1, h, w).float()
    allow = keep[:, None].float()
    for _ in range(h * w):
        grown = F.max_pool2d(reg, 3, 1, 1) * allow
        if torch.equal(grown, reg):
            break
        reg = grown
    return heat * reg[:, 0]


def _moments(mask: Tensor, centres: Tensor) -> tuple[Tensor, Tensor]:
    """Weighted mean and variance ``[N, 2]`` (x, y) of token positions."""
    m = mask.flatten(1)
    m = m / m.sum(1, keepdim=True).clamp(min=1e-12)
    mean = m @ centres
    return mean, (m @ centres**2 - mean**2).clamp(min=0)


def propagate_mask_knn(src: Tensor, tgt: Tensor, boxes: Tensor, cfg: PropagationConfig) -> tuple[Tensor, Tensor]:
    """Top-k affinity label propagation; confidence = maximum of the propagated soft mask."""
    h, w, c = src.shape
    centres = token_centres(h, w, cfg.patch, src.device)
    far = (centres[:, None] - centres[None]).abs().amax(-1) > cfg.search_px + 1e-3
    aff = (tgt.reshape(-1, c) @ src.reshape(-1, c).T).masked_fill(far, -torch.inf)  # [target, source]
    val, idx = aff.topk(min(cfg.topk, h * w), dim=1)
    weight = (val / cfg.temperature).softmax(1)
    masks = box_token_masks(boxes, h, w, cfg.patch)
    heat = (masks.flatten(1)[:, idx] * weight).sum(-1).view(-1, h, w)  # [N, H', W']
    ms, vs = _moments(_peak_component(masks, cfg.mask_threshold), centres)
    mt, vt = _moments(_peak_component(heat, cfg.mask_threshold), centres)
    cell = cfg.patch**2 / 12  # variance inside one token: keeps one-token masks at scale 1
    scale = ((vt + cell) / (vs + cell)).sqrt()
    conf = heat.flatten(1).amax(1)
    lost = conf <= 1e-6  # no target token matched the object: keep the source box
    shift = torch.where(lost[:, None], 0.0, mt - ms)
    scale = torch.where(lost[:, None], 1.0, scale)
    return move_boxes(boxes, shift, scale, (h * cfg.patch, w * cfg.patch), cfg.max_scale), conf


# --------------------------------------------------------------------------- template
def _score_candidates(corr: Tensor, centre: Tensor, offs: Tensor, shift: Tensor, scale: Tensor,
                      size: tuple[int, int]) -> Tensor:
    """Mean cosine ``[N, M]`` of ``M`` candidates. ``corr [N, K, H', W']``: template point k against every target token;
    ``shift [N, M, 2]``, ``scale [N, M, 2]``. Points outside the frame are ignored; < half inside → −1."""
    n, k = offs.shape[:2]
    pts = centre[:, None, None] + shift[:, None] + offs[:, :, None] * scale[:, None]  # [N, K, M, 2]
    g = _norm_xy(pts, size)
    inside = (g.abs() <= 1).all(-1).float()
    s = F.grid_sample(corr.reshape(n * k, 1, *corr.shape[2:]), g.reshape(n * k, 1, -1, 2), padding_mode="border",
                      align_corners=False).view(n, k, -1)
    cnt = inside.sum(1)
    return torch.where(cnt >= k / 2, (s * inside).sum(1) / cnt.clamp(min=1), -1.0)


def _candidates(radius: float, step: float, sw: tuple[float, ...], sh: tuple[float, ...] | None, device
                ) -> tuple[Tensor, Tensor]:
    """All (shift, scale) pairs ``[M, 2]``; ``sh=None``: one scale for both sides."""
    m = int(radius / step + 1e-6)
    d = torch.arange(-m, m + 1, device=device).float() * step
    sc = [(a, a) for a in sw] if sh is None else [(a, b) for a in sw for b in sh]
    sc_t = torch.tensor(sc, device=device).float()
    dy, dx = torch.meshgrid(d, d, indexing="ij")
    sft = torch.stack([dx, dy], -1).reshape(-1, 2)
    return sft.repeat_interleave(len(sc_t), 0), sc_t.repeat(len(sft), 1)


def propagate_template(src: Tensor, tgt: Tensor, boxes: Tensor, cfg: PropagationConfig) -> tuple[Tensor, Tensor]:
    """Coarse-to-fine search over shift and scale; confidence = mean cosine of the winning candidate."""
    h, w, _ = src.shape
    size = (h * cfg.patch, w * cfg.patch)
    centre, offs = _sample_region(boxes, cfg)
    # Interpolating cosines instead of features favours token centres (a box drifts even on its own frame), so the
    # target is upsampled and renormalised first.
    up = F.interpolate(tgt.permute(2, 0, 1)[None], scale_factor=cfg.upsample, mode="bilinear", align_corners=False)
    corr = torch.einsum("nkc,chw->nkhw", _sample_feats(src, centre[:, None] + offs, size), F.normalize(up[0], dim=0))
    n = len(boxes)
    shift, scale = torch.zeros(n, 2, device=src.device), torch.ones(n, 2, device=src.device)
    conf = torch.zeros(n, device=src.device)
    for radius, step, sw, sh in ((cfg.search_px, cfg.coarse_step_px, cfg.coarse_scales, None),
                                 (cfg.coarse_step_px, cfg.fine_step_px, cfg.fine_scales, cfg.fine_scales)):
        d, s = _candidates(radius, step, sw, sh, src.device)
        ds, ss = shift[:, None] + d, scale[:, None] * s
        score = _score_candidates(corr, centre, offs, ds, ss, size)
        # ties (flat features) go to the smallest change
        best = (score - 1e-5 * (d.norm(dim=-1) / radius + (s.log().abs().sum(-1)))).argmax(1)
        r = torch.arange(n, device=src.device)
        shift, scale, conf = ds[r, best], ss[r, best], score[r, best]
    return move_boxes(boxes, shift, scale, size, cfg.max_scale), conf


# --------------------------------------------------------------------------- flow
def _match_points(q: Tensor, feats: Tensor, around: Tensor, cfg: PropagationConfig) -> tuple[Tensor, Tensor]:
    """Best match of ``q [N, K, C]`` in ``feats [H', W', C]`` within ``search_px`` of ``around [N, K, 2]`` →
    (px position from a 3 × 3 soft-argmax ``[N, K, 2]``, cosine of the best token ``[N, K]``)."""
    h, w, c = feats.shape
    centres = token_centres(h, w, cfg.patch, feats.device)
    dist = (centres - around[:, :, None]).abs().amax(-1)
    reach = dist <= torch.maximum(dist.amin(-1, keepdim=True),  # a point outside the frame keeps its nearest token
                                  torch.tensor(cfg.search_px, device=dist.device))
    corr = (q @ feats.reshape(-1, c).T).masked_fill(~reach, -torch.inf)
    val, idx = corr.max(-1)
    near = (centres[idx][:, :, None] - centres).abs().amax(-1) <= cfg.patch + 1e-3
    p = (corr.masked_fill(~near, -torch.inf) / cfg.match_temperature).softmax(-1)
    return p @ centres, val


def propagate_flow(src: Tensor, tgt: Tensor, boxes: Tensor, cfg: PropagationConfig) -> tuple[Tensor, Tensor]:
    """Median displacement and scale of matched points; confidence = median cosine of the points kept.

    Displacements are measured from each point's match **in the source frame itself**, so the soft-argmax bias cancels
    and a box propagated to its own frame does not move.
    """
    h, w, _ = src.shape
    size = (h * cfg.patch, w * cfg.patch)
    centre, offs = _sample_region(boxes, cfg)
    pts = centre[:, None] + offs
    lim = torch.tensor([size[1], size[0]], device=src.device).float()
    inside = ((pts >= 0) & (pts <= lim)).all(-1)
    q = _sample_feats(src, pts, size)
    p0, _ = _match_points(q, src, pts, cfg)
    p1, cos = _match_points(q, tgt, pts, cfg)
    back, _ = _match_points(_sample_feats(tgt, p1, size), src, p1, cfg)
    err = (back - p0).norm(dim=-1).masked_fill(~inside, torch.nan)
    keep = err <= err.nanquantile(0.5, dim=1, keepdim=True) + 1e-3
    nan = torch.nan
    shift = (p1 - p0).masked_fill(~keep[..., None], nan).nanquantile(0.5, dim=1)
    i, j = torch.triu_indices(pts.shape[1], pts.shape[1], 1, device=src.device)
    d0, d1 = (p0[:, i] - p0[:, j]).norm(dim=-1), (p1[:, i] - p1[:, j]).norm(dim=-1)
    ok = keep[:, i] & keep[:, j] & (d0 > cfg.patch / 2)
    scale = (d1 / d0.clamp(min=1e-6)).masked_fill(~ok, nan).nanquantile(0.5, dim=1).nan_to_num(1.0)
    conf = cos.masked_fill(~keep, nan).nanquantile(0.5, dim=1).nan_to_num(0.0)
    return move_boxes(boxes, shift.nan_to_num(0.0), scale[:, None].expand(-1, 2), size, cfg.max_scale), conf


METHODS: dict[str, Callable[[Tensor, Tensor, Tensor, PropagationConfig], tuple[Tensor, Tensor]]] = {
    "mask_knn": propagate_mask_knn, "template": propagate_template, "flow": propagate_flow}


@torch.no_grad()
def propagate(method: str, src: Tensor, tgt: Tensor, boxes: Tensor, cfg: PropagationConfig = PropagationConfig()
              ) -> tuple[Tensor, Tensor]:
    """Move ``boxes [N, 4]`` (xyxy px) from ``src`` to ``tgt`` (both ``[H', W', C]`` from :func:`normalise`) →
    (boxes ``[N, 4]``, confidence ``[N]``)."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {list(METHODS)}")
    if src.ndim != 3 or src.shape != tgt.shape:
        raise ValueError(f"src and tgt must both be [H', W', C], got {tuple(src.shape)} and {tuple(tgt.shape)}")
    boxes = boxes.float().reshape(-1, 4)
    if len(boxes) == 0:
        return boxes, boxes.new_zeros(0)
    parts = [METHODS[method](src, tgt, b, cfg) for b in boxes.split(cfg.chunk)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
