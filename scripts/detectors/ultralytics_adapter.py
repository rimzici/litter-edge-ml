"""Ultralytics YOLO adapter registered as backend ``ultralytics``."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from scripts.detectors.base import BaseDetector, PredBox, TrackedBox, TrainConfig
from scripts.detectors.registry import register_detector


def _to_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if hasattr(val, "detach"):
        val = val.detach()
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "tolist"):
        return list(val.tolist())
    return list(val)


def _extract_preds_from_result(result: Any) -> list[PredBox]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    xyxy_list = _to_list(getattr(boxes, "xyxy", None))
    if not xyxy_list:
        return []
    cls_list = _to_list(getattr(boxes, "cls", None))
    conf_list = _to_list(getattr(boxes, "conf", None))
    preds: list[PredBox] = []
    for coords, cls_v, conf_v in zip(xyxy_list, cls_list, conf_list):
        x1, y1, x2, y2 = (
            float(coords[0]),
            float(coords[1]),
            float(coords[2]),
            float(coords[3]),
        )
        if x2 > x1 and y2 > y1:
            preds.append((int(cls_v), x1, y1, x2, y2, float(conf_v)))
    return preds


@register_detector("ultralytics")
class UltralyticsDetector(BaseDetector):
    """Adapter wrapping Ultralytics YOLO models with lazy import."""

    backend_name = "ultralytics"

    def __init__(
        self,
        model_ref: str | Path,
        device: str = "mps",
        **kwargs: Any,
    ) -> None:
        super().__init__(model_ref, device=device, **kwargs)
        self._model: Any | None = None

    def _load_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_ref)
        return self._model

    def predict_batch(
        self,
        images: list[Any],
        *,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float | None = 0.45,
        augment: bool = False,
    ) -> list[list[PredBox]]:
        if not images:
            return []
        model = self._load_model()
        kwargs: dict[str, Any] = {
            "imgsz": int(imgsz),
            "conf": float(conf),
            "device": self.device,
            "verbose": False,
        }
        if iou is not None:
            kwargs["iou"] = float(iou)
        if augment:
            kwargs["augment"] = True
        results = model.predict(images, **kwargs)
        return [_extract_preds_from_result(res) for res in results]

    def predict_one(
        self,
        image: Any,
        *,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float | None = 0.45,
        augment: bool = False,
    ) -> list[PredBox]:
        model = self._load_model()
        kwargs: dict[str, Any] = {
            "imgsz": int(imgsz),
            "conf": float(conf),
            "device": self.device,
            "verbose": False,
        }
        if iou is not None:
            kwargs["iou"] = float(iou)
        if augment:
            kwargs["augment"] = True
        results = model.predict(image, **kwargs)
        if not results:
            return []
        return _extract_preds_from_result(results[0])

    def track_frame(
        self,
        frame_bgr: Any,
        *,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> list[TrackedBox] | None:
        model = self._load_model()
        results = model.track(
            frame_bgr,
            persist=True,
            tracker=str(self.options.get("tracker", "bytetrack.yaml")),
            imgsz=int(imgsz),
            conf=float(conf),
            iou=float(iou),
            device=self.device,
            verbose=False,
        )
        if not results:
            return []
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        id_raw = getattr(boxes, "id", None)
        if id_raw is None:
            return None
        id_list = _to_list(id_raw)
        xyxy_list = _to_list(getattr(boxes, "xyxy", None))
        cls_list = _to_list(getattr(boxes, "cls", None))
        conf_list = _to_list(getattr(boxes, "conf", None))
        if len(id_list) != len(xyxy_list):
            return None

        tracked: list[TrackedBox] = []
        for tid, coords, cls_v, conf_v in zip(id_list, xyxy_list, cls_list, conf_list):
            x1, y1, x2, y2 = (
                float(coords[0]),
                float(coords[1]),
                float(coords[2]),
                float(coords[3]),
            )
            if x2 > x1 and y2 > y1:
                tracked.append(
                    (int(tid), int(cls_v), x1, y1, x2, y2, float(conf_v))
                )
        return tracked

    def train(self, config: TrainConfig) -> Path:
        if not Path(config.project).is_absolute():
            raise ValueError(
                f"TrainConfig.project must be an absolute path, got: {config.project!r}"
            )
        from scripts.train_with_quality_aug import build_quality_augmentations

        model = self._load_model()
        aug_list = build_quality_augmentations(config.aug_preset)
        kwargs: dict[str, Any] = {
            "project": str(config.project),
            "name": config.name,
            "exist_ok": True,
            "data": str(config.data),
            "epochs": int(config.epochs),
            "patience": int(config.patience),
            "imgsz": int(config.imgsz),
            "batch": int(config.batch),
            "workers": int(config.workers),
            "device": str(config.device),
            "optimizer": str(config.optimizer),
            "lr0": float(config.lr0),
            "lrf": float(config.lrf),
            "cos_lr": bool(config.cos_lr),
            "warmup_epochs": float(config.warmup_epochs),
            "seed": int(config.seed),
            "deterministic": True,
            "plots": True,
        }
        if aug_list:
            kwargs["augmentations"] = aug_list
        kwargs.update(config.extra)
        model.train(**kwargs)
        return Path(config.project) / config.name / "weights" / "best.pt"

    def export_onnx(
        self,
        out_path: Path,
        imgsz: int = 640,
        opset: int = 17,
    ) -> Path:
        model = self._load_model()
        exported = Path(
            model.export(
                format="onnx",
                imgsz=int(imgsz),
                opset=int(opset),
                simplify=True,
                dynamic=False,
            )
        )
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if exported.resolve() != out_path.resolve():
            shutil.copy2(exported, out_path)
        return out_path
