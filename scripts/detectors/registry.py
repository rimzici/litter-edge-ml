"""Registry and factory for pluggable object detector backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from scripts.detectors.base import BaseDetector

_REGISTRY: dict[str, type[BaseDetector]] = {}


def register_detector(name: str) -> Callable[[type[BaseDetector]], type[BaseDetector]]:
    """Register a ``BaseDetector`` subclass under a lowercase backend name."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Detector backend name cannot be empty.")

    def decorator(cls: type[BaseDetector]) -> type[BaseDetector]:
        if not issubclass(cls, BaseDetector):
            raise TypeError(f"{cls.__name__} must subclass BaseDetector.")
        cls.backend_name = key
        _REGISTRY[key] = cls
        return cls

    return decorator


def list_backends() -> list[str]:
    """Return sorted list of registered detector backend names."""
    return sorted(_REGISTRY.keys())


def resolve_backend(model_ref: str | Path, backend: str = "auto") -> str:
    """Resolve explicit or auto-detected backend name for ``model_ref``."""
    requested = backend.strip().lower()
    if requested != "auto":
        if requested not in _REGISTRY:
            raise ValueError(
                f"Unknown detector backend {backend!r}. Available: {list_backends()}"
            )
        return requested

    ref = str(model_ref).strip().lower()
    if ref.endswith(".onnx"):
        resolved = "onnx"
    elif (
        ref.startswith("rfdetr")
        or ref.startswith("rf-detr")
        or "rf_detr" in ref
        or "rfdetr" in Path(ref).name
    ):
        resolved = "rfdetr"
    else:
        resolved = "ultralytics"

    if resolved not in _REGISTRY:
        raise ValueError(
            f"Resolved backend {resolved!r} is not registered. Available: {list_backends()}"
        )
    return resolved


def create_detector(
    model_ref: str | Path,
    backend: str = "auto",
    device: str = "mps",
    **kwargs: Any,
) -> BaseDetector:
    """Instantiate a registered detector backend for ``model_ref``."""
    resolved = resolve_backend(model_ref, backend=backend)
    cls = _REGISTRY[resolved]
    return cls(model_ref, device=device, **kwargs)
