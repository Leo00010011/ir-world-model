"""Training-time augmentation of the encoder input for the KAIST heads (2026-11-30, user).

The KAIST heads of 2026-11-27 memorised their training frames (train-subset AP 0.82 vs val 0.21-0.24)
with horizontal flip as the only augmentation. ``DetectionAugment`` adds, on the **preprocessed**
image (``float32 [3, H, W]``, ImageNet-normalised, the encoder input) and its xyxy pixel boxes:

1. **Photometric jitter** in ``[0, 1]`` pixel space, per modality:
   - ``rgb``: brightness, contrast, saturation and hue (torchvision's ``ColorJitter`` factors).
   - ``thermal``: brightness, contrast and gamma. The three channels are identical copies of the
     lwir frame, so every op keeps them identical (no saturation / hue).
2. **Scale jitter + random crop / pad**: the image is resized by a factor ``s`` drawn uniformly in
   ``scale_range``. ``s > 1`` zooms in and a random ``H×W`` window is cropped; ``s < 1`` zooms out and
   the image is pasted at a random offset on a neutral canvas: zeros (= the ImageNet mean) for rgb,
   the grey of the mean ImageNet level for thermal, so its three channels stay identical. The output keeps the encoder size, so the token grid (32×40 at ``native``) and
   batching are unchanged. A box survives if at least ``min_visible`` of its (scaled) area stays in
   the frame and its visible part is at least 1 px wide and tall; survivors are clipped to the frame.

Photometric jitter comes first, so the padding stays exactly at the mean. Evaluation never uses
this module: val and train-subset frames go through ``Preprocess`` only, so scores stay comparable
with the 2026-11-27 heads. Randomness comes from torch's global RNG (seeded per DataLoader worker
by Lightning's ``seed_everything(workers=True)``) unless a ``generator`` is passed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch import Tensor

from irwm.worldmodel.reference import IMAGENET_MEAN, IMAGENET_STD

_MODALITIES = ("rgb", "thermal")


def _pair(v: Sequence[float] | float, name: str) -> tuple[float, float]:
    lo, hi = (float(v), float(v)) if isinstance(v, (int, float)) else (float(v[0]), float(v[1]))
    if not 0 < lo <= hi:
        raise ValueError(f"{name} must be a range 0 < lo <= hi, got {v!r}")
    return lo, hi


@dataclass(frozen=True)
class DetectionAugment:
    """Photometric + scale-jitter augmentation of one preprocessed training image and its boxes.

    ``brightness`` / ``contrast`` / ``saturation`` are ColorJitter strengths ``j`` (factor uniform in
    ``[1 - j, 1 + j]``), ``hue`` a shift uniform in ``[-hue, hue]`` (rgb only), ``gamma`` a range
    (thermal only). Picklable, so DataLoader workers can carry it.
    """

    modality: str
    scale_range: tuple[float, float] = (1.0, 1.0)
    min_visible: float = 0.25
    brightness: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    hue: float = 0.0
    gamma: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self) -> None:
        if self.modality not in _MODALITIES:
            raise ValueError(f"Unknown modality {self.modality!r}; expected one of {list(_MODALITIES)}")
        object.__setattr__(self, "scale_range", _pair(self.scale_range, "scale_range"))
        object.__setattr__(self, "gamma", _pair(self.gamma, "gamma"))
        for name in ("brightness", "contrast", "saturation"):
            if not 0.0 <= getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be in [0, 1), got {getattr(self, name)}")
        if not 0.0 <= self.hue <= 0.5:
            raise ValueError(f"hue must be in [0, 0.5], got {self.hue}")
        if not 0.0 <= self.min_visible <= 1.0:
            raise ValueError(f"min_visible must be in [0, 1], got {self.min_visible}")
        if self.modality == "thermal" and (self.saturation or self.hue):
            raise ValueError("saturation / hue would break the identical channels of a thermal frame")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], modality: str) -> DetectionAugment | None:
        """``data.augment`` of ``train_kaist.yaml`` → the augment of ``modality``, or ``None`` if disabled.

        ``cfg`` = ``{enabled, scale_range, min_visible, rgb: {...}, thermal: {...}}``; only the block of
        ``modality`` is read.
        """
        if not cfg.get("enabled", False):
            return None
        if modality not in _MODALITIES:
            raise ValueError(f"Unknown modality {modality!r}; expected one of {list(_MODALITIES)}")
        photometric = dict(cfg.get(modality) or {})
        return cls(modality=modality, scale_range=tuple(cfg.get("scale_range", (1.0, 1.0))),
                   min_visible=float(cfg.get("min_visible", 0.25)), **photometric)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _uniform(lo: float, hi: float, generator: torch.Generator | None) -> float:
        if lo == hi:
            return lo
        return lo + (hi - lo) * float(torch.rand((), generator=generator))

    @staticmethod
    def _randint(n: int, generator: torch.Generator | None) -> int:
        """Uniform integer in ``[0, n]``."""
        return int(torch.randint(0, n + 1, (), generator=generator)) if n > 0 else 0

    def _photometric(self, image: Tensor, g: torch.Generator | None) -> Tensor:
        ops = [("brightness", self.brightness), ("contrast", self.contrast)]
        if self.modality == "rgb":
            ops += [("saturation", self.saturation), ("hue", self.hue)]
        active = [(n, j) for n, j in ops if j > 0]
        if not active and self.gamma == (1.0, 1.0):
            return image
        mean = torch.tensor(IMAGENET_MEAN, dtype=image.dtype).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=image.dtype).view(3, 1, 1)
        x = (image * std + mean).clamp(0.0, 1.0)
        # ColorJitter's random order of the ops
        for k in torch.randperm(len(active), generator=g).tolist():
            name, j = active[k]
            if name == "hue":
                x = TF.adjust_hue(x, self._uniform(-j, j, g))
            else:
                factor = self._uniform(1.0 - j, 1.0 + j, g)
                x = getattr(TF, f"adjust_{name}")(x, factor)
        if self.modality == "thermal" and self.gamma != (1.0, 1.0):
            x = TF.adjust_gamma(x, self._uniform(*self.gamma, g))
        return (x - mean) / std

    def _pad_canvas(self, image: Tensor) -> Tensor:
        if self.modality == "rgb":
            return image.new_zeros(image.shape)
        mean = torch.tensor(IMAGENET_MEAN, dtype=image.dtype).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=image.dtype).view(3, 1, 1)
        grey = mean.mean()
        return ((grey - mean) / std).expand_as(image).clone()

    def _scale(self, image: Tensor, boxes: Tensor, labels: Tensor,
               g: torch.Generator | None) -> tuple[Tensor, Tensor, Tensor]:
        s = self._uniform(*self.scale_range, g)
        if s == 1.0:
            return image, boxes, labels
        _, h, w = image.shape
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        x = F.interpolate(image[None], size=(nh, nw), mode="bilinear", align_corners=False,
                          antialias=s < 1.0)[0]
        b = boxes * torch.tensor([nw / w, nh / h, nw / w, nh / h], dtype=boxes.dtype)
        scaled_area = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
        if s > 1.0:  # zoom in: crop a random h × w window
            ox, oy = self._randint(nw - w, g), self._randint(nh - h, g)
            x = x[:, oy:oy + h, ox:ox + w]
            b = b - torch.tensor([ox, oy, ox, oy], dtype=b.dtype)
        else:  # zoom out: paste at a random offset on a mean-coloured (zero) canvas
            px, py = self._randint(w - nw, g), self._randint(h - nh, g)
            canvas = self._pad_canvas(image)
            canvas[:, py:py + nh, px:px + nw] = x
            x = canvas
            b = b + torch.tensor([px, py, px, py], dtype=b.dtype)
        b = torch.stack([b[:, 0].clamp(0, w), b[:, 1].clamp(0, h), b[:, 2].clamp(0, w), b[:, 3].clamp(0, h)], dim=1)
        bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
        keep = (bw >= 1.0) & (bh >= 1.0) & (bw * bh >= self.min_visible * scaled_area)
        return x.contiguous(), b[keep], labels[keep]

    def __call__(self, image: Tensor, boxes: Tensor, labels: Tensor,
                 generator: torch.Generator | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """``image [3, H, W]`` normalised, ``boxes [N, 4]`` xyxy px, ``labels [N]`` → the same, augmented."""
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(f"expected a [3, H, W] image, got {list(image.shape)}")
        image = self._photometric(image, generator)
        return self._scale(image, boxes, labels, generator)
