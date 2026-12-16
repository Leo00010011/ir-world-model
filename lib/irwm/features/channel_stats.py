"""Per-channel statistics of real encoder features, and feature errors measured in z-score units (2026-12-16).

Why: raw L1 in PCA space is not comparable across cameras (Mission, statistics rules; Roadmap R15): the 1152 PCA
channels have very different scales, and the scales differ by camera. Normalising every channel by the mean and std of
the **real** features of that camera puts each channel on the same footing before the error is averaged.

- :class:`ChannelStats` accumulates, per group (a DSERT sequence, a KAIST video, ...), the token count and the
  per-channel sum and sum of squares of real features ``[B, H', W', C]`` in float64. Pooled mean / std come from the
  sums, so any subset of groups can be re-pooled offline (:func:`pool`) without re-encoding.
- :func:`zscore_metrics` z-scores a candidate (prediction, copy-last) and the oracle with the same ``mean`` / ``std``,
  ``z(x) = (x - mean) / std``, and returns their L1 map, per-clip L1 and per-clip token cosine. The mean cancels in
  the L1 (``|z(x) - z(r)| = |x - r| / std``) but not in the cosine. It also returns the per-channel L1 in raw units
  (mean over tokens), so the z-scored L1 can be recomputed offline under other statistics:
  ``l1_z = mean_c(l1ch[:, c] / std[c])``.

Std is the population std over all tokens of all frames of the pooled groups, clamped at ``STD_EPS``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

STD_EPS = 1e-6


class ChannelStats:
    """Running per-group, per-channel count / sum / sum of squares of ``[B, H', W', C]`` features (float64)."""

    def __init__(self, groups: Sequence[str], channels: int) -> None:
        self.groups = list(groups)
        if len(set(self.groups)) != len(self.groups):
            raise ValueError("duplicate group names")
        self.index = {g: k for k, g in enumerate(self.groups)}
        self.count = np.zeros(len(self.groups), np.int64)  # tokens
        self.frames = np.zeros(len(self.groups), np.int64)
        self.sum = np.zeros((len(self.groups), channels), np.float64)
        self.sumsq = np.zeros((len(self.groups), channels), np.float64)

    def update(self, feats: torch.Tensor, groups: Sequence[str]) -> None:
        """Add ``feats [B, H', W', C]``; ``groups[b]`` names the group of frame ``b``."""
        if feats.ndim != 4 or feats.shape[0] != len(groups) or feats.shape[-1] != self.sum.shape[1]:
            raise ValueError(f"expected [B, H', W', {self.sum.shape[1]}] with B = len(groups), got {tuple(feats.shape)}")
        x = feats.detach().double()
        s = x.sum((1, 2)).cpu().numpy()  # [B, C]
        q = (x * x).sum((1, 2)).cpu().numpy()
        n = feats.shape[1] * feats.shape[2]
        for b, g in enumerate(groups):
            k = self.index[g]
            self.sum[k] += s[b]
            self.sumsq[k] += q[b]
            self.count[k] += n
            self.frames[k] += 1

    def arrays(self) -> dict[str, np.ndarray]:
        """Pooled ``mean`` / ``std`` (float64 [C]) over every group with data, plus the per-group sums."""
        mean, std = pool(self.count, self.sum, self.sumsq)
        return {"mean": mean, "std": std, "n_tokens": np.int64(self.count.sum()), "n_frames": np.int64(self.frames.sum()),
                "groups": np.array(self.groups), "group_tokens": self.count, "group_frames": self.frames,
                "group_sum": self.sum, "group_sumsq": self.sumsq}


def pool(count: np.ndarray, s: np.ndarray, sq: np.ndarray, keep: np.ndarray | None = None
         ) -> tuple[np.ndarray, np.ndarray]:
    """Mean and population std (clamped at ``STD_EPS``) per channel, pooled over the groups selected by ``keep``."""
    keep = np.ones(len(count), bool) if keep is None else np.asarray(keep, bool)
    n = count[keep].sum()
    if n == 0:
        raise ValueError("no tokens in the selected groups")
    mean = s[keep].sum(0) / n
    var = np.maximum(sq[keep].sum(0) / n - mean**2, 0.0)
    return mean, np.maximum(np.sqrt(var), STD_EPS)


def save_stats(path: Path, arrays: dict[str, np.ndarray], **meta) -> None:
    """``np.savez_compressed`` via a temporary file (atomic rename); ``meta`` values are stored as extra arrays."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays, **{k: np.asarray(v) for k, v in meta.items()})
    tmp.replace(path)


def zscore_metrics(x: torch.Tensor, real: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
                   ) -> dict[str, torch.Tensor]:
    """``x, real [B, H', W', C]``, ``mean, std [C]`` → z-scored L1 map ``[B, H', W']``, per-clip ``l1`` and
    ``cos`` ``[B]`` (mean token cosine of the z-scored features), ``l1_mean [B]`` (z-scored L1 of predicting the
    channel mean, i.e. mean ``|z(real)|``) and ``l1ch [B, C]`` (raw per-channel L1, mean over tokens)."""
    zx, zr = (x - mean) / std, (real - mean) / std
    diff = (zx - zr).abs()
    return {"map": diff.mean(-1), "l1": diff.mean((1, 2, 3)),
            "cos": torch.nn.functional.cosine_similarity(zx, zr, dim=-1).mean((1, 2)),
            "l1_mean": zr.abs().mean((1, 2, 3)), "l1ch": (x - real).abs().mean((1, 2))}
