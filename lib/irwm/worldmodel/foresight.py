"""One-step DINO-Foresight forecasts on PCA features from our frozen encoder (minimal adapter, KAIST WM eval).

The model is the unmodified reference ``Dino_f`` (``irwm.worldmodel.reference.load_reference``), loaded zero-shot
from ``dinof_highres.ckpt`` with the released PCA, frozen and in ``eval()``. At a grid other than 32×64 the
positional tables are interpolated (``high_res_adapt``, TechStack §3.3): ``native`` 448×560 → 32×40 tokens.

``predict_next`` is exactly ``reference.one_step`` (F1: equal to ``Dino_f.sample``'s PCA-space prediction):
the window is ``[B, 5, H', W', 1152]`` = 4 real context frames + 1 slot that is **fully masked** (its content is
replaced by the learned ``replace_vector`` before the transformer), so the model never sees the target. Passing the
real target in that slot only makes the returned reference loss (SmoothL1, beta from the checkpoint) meaningful.
Inference runs under CUDA fp16 autocast, as the reference ``16-mixed``; outputs are cast to fp32.

The input features must be the encoder's PCA coefficients (standardise → centre → project, TechStack §3.1), which
is what ``DinoV2RegEncoder.encode_pca`` returns and what ``Dino_f.preprocess`` computes.
"""

from __future__ import annotations

import contextlib
from typing import Any

import torch
from torch import Tensor, nn

from irwm.worldmodel import assets as A

WM_NAME = "dinof_highres"


def wm_tag(img_size: tuple[int, int]) -> str:
    """``dinof_highres_<hf rev[:8]>_<H>x<W>``: names the prediction outputs of one checkpoint at one input size."""
    return f"{WM_NAME}_{A.DINOF_HF_REVISION[:8]}_{img_size[0]}x{img_size[1]}"


def load_foresight(img_size: tuple[int, int], *, device: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Frozen ``Dino_f`` for inputs of ``img_size`` (pixels) and its load info (args diff, missing keys, shas)."""
    from irwm.worldmodel.reference import load_reference

    ckpt_path, pca_path = A.dinof_dir() / A.DINOF_HIGHRES, A.dinof_dir() / A.DINOF_PCA
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for heavy in ("optimizer_states", "lr_schedulers", "callbacks", "loops"):
        ckpt.pop(heavy, None)
    model, info = load_reference(ckpt, pca_ckpt=pca_path, img_size=tuple(img_size), device=device)
    if int(model.sequence_length) != 5:
        raise RuntimeError(f"expected a 4+1 frame checkpoint, got sequence_length={model.sequence_length}")
    manifest = A.read_manifest(A.dinof_dir())
    info.update(wm_tag=wm_tag(img_size), ckpt=str(ckpt_path.relative_to(A.ckpt_root())),
                ckpt_sha256=manifest.get(A.DINOF_HIGHRES, {}).get("sha256"),
                pca_sha256=manifest.get(A.DINOF_PCA, {}).get("sha256"),
                grid=[int(model.shape[1]), int(model.shape[2])], beta_smoothl1=float(model.args.beta_smoothl1))
    return model, info


@torch.no_grad()
def predict_next(model: nn.Module, window: Tensor, *, autocast: bool = True) -> tuple[Tensor, float]:
    """Forecast the last frame of ``window [B, 5, H', W', 1152]`` from its first 4 → ``([B, H', W', 1152] fp32, loss)``.

    ``window[:, 4]`` is masked out before the model sees it; ``loss`` is the reference SmoothL1 against it.
    """
    if window.ndim != 5 or window.shape[1] != model.sequence_length:
        raise ValueError(f"window must be [B, {model.sequence_length}, H', W', C], got {tuple(window.shape)}")
    if tuple(window.shape[2:4]) != (int(model.shape[1]), int(model.shape[2])):
        raise ValueError(f"window grid {tuple(window.shape[2:4])} != model grid {tuple(model.shape[1:])}")
    ctx = (torch.autocast("cuda", dtype=torch.float16) if autocast and window.device.type == "cuda"
           else contextlib.nullcontext())
    with ctx:
        masked, mask = model.get_mask_tokens(window, mode="full_mask", mask_frames=1)
        loss, final = model.forward(window, masked, mask.to(window.device))
    return final[:, -1].float(), float(loss)
