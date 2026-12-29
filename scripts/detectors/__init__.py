"""Pluggable object detector adapter package for `litter-edge-ml`."""

from __future__ import annotations

from scripts.detectors import (
    onnx_adapter,  # noqa: F401
    rfdetr_adapter,  # noqa: F401
    ultralytics_adapter,  # noqa: F401
)
from scripts.detectors.base import (
    CLASS_NAMES,
    BaseDetector,
    PredBox,
    TrackedBox,
    TrainConfig,
)
from scripts.detectors.registry import (
    create_detector,
    list_backends,
    register_detector,
    resolve_backend,
)

__all__ = [
    "CLASS_NAMES",
    "BaseDetector",
    "PredBox",
    "TrackedBox",
    "TrainConfig",
    "create_detector",
    "list_backends",
    "register_detector",
    "resolve_backend",
]
