"""DINO-DETR head on frozen DINOv2-Reg features (F7, spec/2026-10-23-dino-detr-head-port).

The frozen heads ``det_rgb``/``det_ir`` (F8, spec/2026-10-26-detector-training-pipeline) load with
``load_frozen_detector``. The training module lives in ``irwm.detection.lightning``, not imported here.

The names below are imported on first use, so ``irwm.detection.coco_val`` (scoring only) works on machines without
detectron2 / detrex, such as the laptop.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from irwm.detection.detector import DINODetector, FeatureDINO, build_dino_config
    from irwm.detection.detrex_adapter import cuda_ops_available
    from irwm.detection.frozen import frozen_meta, load_frozen_detector
    from irwm.detection.stem import FeatureStem

_LAZY = {"DINODetector": "detector", "FeatureDINO": "detector", "build_dino_config": "detector",
         "cuda_ops_available": "detrex_adapter", "frozen_meta": "frozen", "load_frozen_detector": "frozen",
         "FeatureStem": "stem"}

__all__ = ["DINODetector", "FeatureDINO", "FeatureStem", "build_dino_config", "cuda_ops_available",
           "frozen_meta", "load_frozen_detector"]


def __getattr__(name: str) -> Any:
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{_LAZY[name]}"), name)
