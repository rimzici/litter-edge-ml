"""Reference Apache-2.0 RF-DETR adapter registered as backend ``rfdetr``."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from scripts.detectors.base import BaseDetector, PredBox, TrainConfig, to_rgb_pil
from scripts.detectors.registry import register_detector
from scripts.export_dataset_coco import export_yolo_to_coco

EDGE_ROBUST_RFDETR_AUG_CONFIG: dict[str, dict[str, Any]] = {
    "HorizontalFlip": {"p": 0.5},
    "ImageCompression": {"compression_type": "jpeg", "quality_range": (20, 85), "p": 0.18},
    "Downscale": {"scale_range": (0.25, 0.75), "p": 0.15},
    "MotionBlur": {"blur_limit": (3, 7), "p": 0.12},
    "Defocus": {"radius": (2, 5), "alias_blur": (0.1, 0.35), "p": 0.10},
    "ISONoise": {"color_shift": (0.01, 0.05), "intensity": (0.1, 0.45), "p": 0.12},
    "RandomBrightnessContrast": {
        "brightness_limit": (-0.25, 0.25),
        "contrast_limit": (-0.25, 0.25),
        "p": 0.18,
    },
    "RandomGamma": {"gamma_limit": (65, 135), "p": 0.12},
    "ToGray": {"num_output_channels": 3, "p": 0.08},
    "RandomShadow": {
        "shadow_roi": (0.0, 0.3, 1.0, 1.0),
        "num_shadows_limit": (1, 2),
        "shadow_dimension": 5,
        "shadow_intensity_range": (0.4, 0.65),
        "p": 0.10,
    },
}


def _to_seq(val: Any) -> list[Any]:
    if val is None:
        return []
    if hasattr(val, "tolist"):
        return list(val.tolist())
    return list(val)


def _read_training_config(model_ref: str | Path) -> dict[str, Any]:
    """Read sibling or parent ``training_config.json`` next to a saved RF-DETR checkpoint."""
    path = Path(model_ref)
    if not path.is_file():
        return {}
    for cand in (path.parent / "training_config.json", path.parent.parent / "training_config.json"):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                return {}
    return {}


@register_detector("rfdetr")
class RFDETRDetector(BaseDetector):
    """Drop-in adapter for Roboflow RF-DETR (Apache-2.0, v1.14+) models."""

    backend_name = "rfdetr"

    def __init__(
        self,
        model_ref: str | Path,
        device: str = "mps",
        **kwargs: Any,
    ) -> None:
        super().__init__(model_ref, device=device, **kwargs)
        self._model: Any | None = None

    def _infer_variant(self) -> str:
        override = self.options.get("variant")
        if override:
            return str(override)
        cfg = _read_training_config(self.model_ref)
        model_cfg = cfg.get("model_config") if isinstance(cfg.get("model_config"), dict) else {}
        model_name = model_cfg.get("model_name")
        if isinstance(model_name, str) and model_name.strip():
            return model_name.strip()
        cfg_type = cfg.get("model_config_type")
        if isinstance(cfg_type, str) and cfg_type.strip():
            cleaned = cfg_type.strip()
            if cleaned.endswith("Config"):
                cleaned = cleaned[:-6]
            if cleaned:
                return cleaned
        ref_low = self.model_ref.strip().lower()
        name_low = Path(ref_low).name
        if "nano" in name_low or "nano" in ref_low:
            return "RFDETRNano"
        if "small" in name_low or "small" in ref_low:
            return "RFDETRSmall"
        if "medium" in name_low or "medium" in ref_low:
            return "RFDETRMedium"
        if "large" in name_low or "large" in ref_low:
            return "RFDETRLarge"
        return "RFDETRBase"

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            import rfdetr  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "rfdetr is not installed. Install with: pip install rfdetr"
            ) from exc

        variant = self._infer_variant()
        cls = getattr(rfdetr, variant, None)
        if cls is None:
            raise ImportError(
                f"Installed rfdetr package does not expose {variant!r}."
            )

        cfg = _read_training_config(self.model_ref)
        init_kwargs: dict[str, Any] = {}
        if self.device:
            init_kwargs["device"] = self.device
        if Path(self.model_ref).is_file():
            init_kwargs["pretrain_weights"] = self.model_ref
        if "resolution" in self.options and self.options["resolution"] is not None:
            init_kwargs["resolution"] = int(self.options["resolution"])
        if "num_classes" in self.options and self.options["num_classes"] is not None:
            init_kwargs["num_classes"] = int(self.options["num_classes"])
        elif cfg.get("num_classes") is not None:
            init_kwargs["num_classes"] = int(cfg["num_classes"])

        self._model = cls(**init_kwargs)
        if self.options.get("optimize_for_inference", False) and hasattr(
            self._model, "optimize_for_inference"
        ):
            import logging

            try:
                self._model.optimize_for_inference()
            except Exception as exc:  # pragma: no cover - backend/MPS fallback
                logging.getLogger(__name__).warning(
                    "RF-DETR optimize_for_inference() failed on device=%s; falling back to eager mode: %s",
                    self.device,
                    exc,
                )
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
        pil_imgs = [to_rgb_pil(img) for img in images]

        all_preds: list[list[PredBox]] = []
        for pil_img in pil_imgs:
            det = model.predict(pil_img, threshold=float(conf))
            xyxy_list = _to_seq(getattr(det, "xyxy", None))
            cls_list = _to_seq(getattr(det, "class_id", None))
            conf_list = _to_seq(getattr(det, "confidence", None))
            preds: list[PredBox] = []
            for coords, cid, cf in zip(xyxy_list, cls_list, conf_list):
                x1, y1, x2, y2 = (
                    float(coords[0]),
                    float(coords[1]),
                    float(coords[2]),
                    float(coords[3]),
                )
                if x2 > x1 and y2 > y1:
                    preds.append((int(cid), x1, y1, x2, y2, float(cf)))
            all_preds.append(preds)
        return all_preds

    def train(self, config: TrainConfig) -> Path:
        data_path = Path(config.data)
        if data_path.suffix.lower() in (".yaml", ".yml"):
            coco_dir = data_path.parent / f"{data_path.stem}_coco_rfdetr"
            if not (coco_dir / "train" / "_annotations.coco.json").is_file():
                export_yolo_to_coco(data_path, coco_dir, layout="roboflow")
            dataset_dir = coco_dir
        else:
            dataset_dir = data_path

        output_dir = Path(config.project) / config.name
        output_dir.mkdir(parents=True, exist_ok=True)
        model = self._load_model()

        accelerator = "mps" if str(config.device).lower() == "mps" else (
            "gpu" if str(config.device).lower().startswith("cuda") else "cpu"
        )
        train_kwargs: dict[str, Any] = {
            "dataset_dir": str(dataset_dir),
            "epochs": int(config.epochs),
            "batch_size": int(config.batch),
            "lr": float(config.lr0),
            "output_dir": str(output_dir),
            "num_workers": int(config.workers),
            "accelerator": accelerator,
            "seed": int(config.seed),
            "early_stopping": True,
            "early_stopping_patience": int(config.patience),
            "use_ema": True,
            "checkpoint_interval": 1,
            "run_test": False,
        }
        train_kwargs.update(config.extra)
        model.train(**train_kwargs)

        for fname in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth"):
            cand = output_dir / fname
            if cand.is_file():
                return cand
        return output_dir / "checkpoint_best_total.pth"

    def export_onnx(
        self,
        out_path: Path,
        imgsz: int = 640,
        opset: int = 17,
    ) -> Path:
        model = self._load_model()
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        exported = model.export(
            output_dir=str(out_path.parent),
            opset_version=int(opset),
            format="onnx",
            shape=(int(imgsz), int(imgsz)),
            output_name=out_path.name,
        )
        if exported is not None:
            exp_path = Path(str(exported))
            if exp_path.is_file() and exp_path.resolve() != out_path.resolve():
                shutil.copy2(exp_path, out_path)
        return out_path
