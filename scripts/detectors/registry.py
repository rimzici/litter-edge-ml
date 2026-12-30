"""Registry, factory, and declarative YAML profile loader for pluggable detector backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import yaml

from scripts.detectors.base import BaseDetector

_REGISTRY: dict[str, type[BaseDetector]] = {}
DEFAULT_MODEL_REGISTRY_PATH: Path = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"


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
    elif "yolox" in ref:
        resolved = "yolox"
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


def load_model_registry(
    registry_path: str | Path = DEFAULT_MODEL_REGISTRY_PATH,
) -> dict[str, Any]:
    """Load the declarative YAML model registry (``configs/models.yaml``)."""
    path = Path(registry_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model registry not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        raise ValueError(f"Invalid model registry schema in {path}: expected 'profiles' mapping.")
    return data


def list_model_profiles(
    *,
    target: str | None = None,
    status: str | None = None,
    registry_path: str | Path = DEFAULT_MODEL_REGISTRY_PATH,
) -> list[str]:
    """Return sorted profile names optionally filtered by hardware target and lifecycle status."""
    profiles = load_model_registry(registry_path)["profiles"]
    names: list[str] = []
    for name, entry in profiles.items():
        if not isinstance(entry, dict):
            continue
        if status is not None and str(entry.get("status", "")).lower() != status.strip().lower():
            continue
        if target is not None:
            targets = [str(t).strip().lower() for t in (entry.get("targets") or [])]
            if target.strip().lower() not in targets:
                continue
        names.append(str(name))
    return sorted(names)


def load_model_profile(
    profile_name: str,
    registry_path: str | Path = DEFAULT_MODEL_REGISTRY_PATH,
) -> dict[str, Any]:
    """Return a single model profile dict by name from ``configs/models.yaml``."""
    profiles = load_model_registry(registry_path)["profiles"]
    if profile_name not in profiles or not isinstance(profiles[profile_name], dict):
        raise KeyError(
            f"Unknown model profile {profile_name!r}. Available: {sorted(profiles.keys())}"
        )
    return dict(profiles[profile_name])


def create_detector_from_profile(
    profile_name: str,
    *,
    use_onnx: bool = False,
    prefer_fp16: bool = True,
    device: str = "mps",
    registry_path: str | Path = DEFAULT_MODEL_REGISTRY_PATH,
    **kwargs: Any,
) -> BaseDetector:
    """Instantiate a detector from a named entry in ``configs/models.yaml``."""
    profile = load_model_profile(profile_name, registry_path=registry_path)
    repo_root = Path(registry_path).resolve().parents[1]

    if use_onnx:
        candidates = (
            [profile.get("onnx_fp16"), profile.get("onnx_fp32")]
            if prefer_fp16
            else [profile.get("onnx_fp32"), profile.get("onnx_fp16")]
        )
        rel_ref = next((c for c in candidates if c), None)
        if not rel_ref:
            raise ValueError(f"Profile {profile_name!r} has no ONNX artifact configured.")
        backend = "onnx"
    else:
        rel_ref = profile.get("weights")
        if not rel_ref:
            raise ValueError(f"Profile {profile_name!r} has no weights path configured.")
        backend = str(profile.get("backend", "auto"))

    model_path = Path(str(rel_ref))
    if not model_path.is_absolute():
        model_path = repo_root / model_path
    return create_detector(model_path, backend=backend, device=device, **kwargs)
