"""Model-agnostic detector interface and shared types for `litter-edge-ml`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

CLASS_NAMES: dict[int, str] = {
    0: "person",
    1: "vehicle",
    2: "litter",
}

# (cls_id, x1, y1, x2, y2, conf) in absolute pixel coordinates
PredBox = tuple[int, float, float, float, float, float]

# (track_id, cls_id, x1, y1, x2, y2, conf) in absolute pixel coordinates
TrackedBox = tuple[int, int, float, float, float, float, float]


@dataclass
class TrainConfig:
    """Backend-agnostic training configuration for 3-class edge detectors."""

    model: str
    data: str
    project: str
    name: str
    epochs: int = 25
    patience: int = 10
    imgsz: int = 640
    batch: int = 8
    workers: int = 4
    device: str = "mps"
    optimizer: str = "AdamW"
    lr0: float = 0.0003
    lrf: float = 0.01
    cos_lr: bool = True
    warmup_epochs: float = 3.0
    aug_preset: str = "edge_robust"
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)


def to_rgb_pil(image: Any) -> Image.Image:
    """Convert a PIL Image or HWC RGB numpy array into an RGB PIL Image."""
    if isinstance(image, Image.Image):
        return image if image.mode == "RGB" else image.convert("RGB")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    raise TypeError(f"Unsupported image type: {type(image).__name__}")


def to_rgb_array(image: Any) -> np.ndarray:
    """Convert a PIL Image or HWC RGB numpy array into a uint8 HWC RGB ndarray."""
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)
    if isinstance(image, Image.Image):
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    raise TypeError(f"Unsupported image type: {type(image).__name__}")


class BaseDetector(ABC):
    """Abstract adapter interface implemented by every object detector backend."""

    backend_name: str = "base"

    def __init__(
        self,
        model_ref: str | Path,
        device: str = "mps",
        **kwargs: Any,
    ) -> None:
        self.model_ref = str(model_ref)
        self.device = str(device)
        self.options = dict(kwargs)

    @abstractmethod
    def predict_batch(
        self,
        images: list[Any],
        *,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float | None = 0.45,
        augment: bool = False,
    ) -> list[list[PredBox]]:
        """Run detection on a batch of RGB PIL Images or RGB HWC numpy arrays."""

    def predict_one(
        self,
        image: Any,
        *,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float | None = 0.45,
        augment: bool = False,
    ) -> list[PredBox]:
        """Run detection on a single RGB PIL Image or RGB HWC numpy array."""
        return self.predict_batch(
            [image],
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            augment=augment,
        )[0]

    def track_frame(
        self,
        frame_bgr: Any,
        *,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> list[TrackedBox] | None:
        """Optional integrated multi-object tracker operating on a BGR frame.

        Returning ``None`` signals callers (e.g. ``live_litter_detector.py``) to fall
        back to ``predict_one()`` + external tracking (``SimpleIoUTracker``).
        """
        return None

    def train(self, config: TrainConfig) -> Path:
        """Train or fine-tune the backend and return the path to the best checkpoint."""
        raise NotImplementedError(
            f"Backend {self.backend_name!r} does not implement training."
        )

    def export_onnx(
        self,
        out_path: Path,
        imgsz: int = 640,
        opset: int = 17,
    ) -> Path:
        """Export the backend model to a static ONNX file at ``out_path``."""
        raise NotImplementedError(
            f"Backend {self.backend_name!r} does not implement ONNX export."
        )
