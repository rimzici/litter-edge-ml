"""Pluggable object detector adapter package for `litter-edge-ml`."""

from __future__ import annotations

from scripts.detectors import (
    onnx_adapter,  # noqa: F401
    rfdetr_adapter,  # noqa: F401
    ultralytics_adapter,  # noqa: F401
    yolox_adapter,  # noqa: F401
)
from scripts.detectors.base import (
    CLASS_NAMES,
    BaseDetector,
    PredBox,
    TrackedBox,
    TrainConfig,
)
from scripts.detectors.registry import (
    DEFAULT_MODEL_REGISTRY_PATH,
    create_detector,
    create_detector_from_profile,
    list_backends,
    list_model_profiles,
    load_model_profile,
    load_model_registry,
    register_detector,
    resolve_backend,
)

__all__ = [
    "CLASS_NAMES",
    "DEFAULT_MODEL_REGISTRY_PATH",
    "BaseDetector",
    "PredBox",
    "TrackedBox",
    "TrainConfig",
    "create_detector",
    "create_detector_from_profile",
    "list_backends",
    "list_model_profiles",
    "load_model_profile",
    "load_model_registry",
    "register_detector",
    "resolve_backend",
]
