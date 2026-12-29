"""Model-agnostic ONNX Runtime adapter registered as backend ``onnx``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from scripts.detectors.base import BaseDetector, PredBox, to_rgb_array
from scripts.detectors.registry import register_detector
from scripts.verify_onnx_parity import decode_onnx_yolo_output, letterbox_image


def decode_onnx_e2e_output(
    raw_output: np.ndarray,
    orig_w: int,
    orig_h: int,
    imgsz: int,
    conf_thresh: float = 0.25,
    scale: float = 1.0,
    pad_xy: tuple[float, float] = (0.0, 0.0),
) -> list[PredBox]:
    """Decode end-to-end ``(1, N, 6)`` ``[x1, y1, x2, y2, conf, cls]`` ONNX outputs."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 1 or arr.shape[2] != 6:
        raise ValueError(
            f"Expected E2E ONNX output shape (1, N, 6), got {tuple(arr.shape)}."
        )
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"orig_w and orig_h must be positive, got {(orig_w, orig_h)}.")
    if scale <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}.")

    pad_x, pad_y = pad_xy
    rows = arr[0]
    keep = rows[:, 4] >= float(conf_thresh)
    if not np.any(keep):
        return []

    dets: list[PredBox] = []
    for x1, y1, x2, y2, conf, cls_id in rows[keep]:
        # Handle normalized [0..1] coords cleanly if max coord <= 1.5 and imgsz >= 32
        max_c = float(max(abs(x1), abs(y1), abs(x2), abs(y2)))
        if max_c <= 1.5 and imgsz >= 32:
            x1 *= float(imgsz)
            x2 *= float(imgsz)
            y1 *= float(imgsz)
            y2 *= float(imgsz)
        ox1 = max(0.0, min(float(orig_w), (float(x1) - pad_x) / scale))
        oy1 = max(0.0, min(float(orig_h), (float(y1) - pad_y) / scale))
        ox2 = max(0.0, min(float(orig_w), (float(x2) - pad_x) / scale))
        oy2 = max(0.0, min(float(orig_h), (float(y2) - pad_y) / scale))
        if ox2 > ox1 and oy2 > oy1:
            dets.append((int(round(float(cls_id))), ox1, oy1, ox2, oy2, float(conf)))
    dets.sort(key=lambda d: d[5], reverse=True)
    return dets


def decode_onnx_auto(
    raw_output: np.ndarray,
    orig_w: int,
    orig_h: int,
    imgsz: int,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    scale: float = 1.0,
    pad_xy: tuple[float, float] = (0.0, 0.0),
) -> list[PredBox]:
    """Dispatch ONNX output decoding between E2E ``(1, N, 6)`` and YOLO ``(1, 4+nc, A)``."""
    arr = np.asarray(raw_output)
    if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[2] == 6:
        return decode_onnx_e2e_output(
            arr,
            orig_w=orig_w,
            orig_h=orig_h,
            imgsz=imgsz,
            conf_thresh=conf_thresh,
            scale=scale,
            pad_xy=pad_xy,
        )
    return decode_onnx_yolo_output(
        arr,
        orig_w=orig_w,
        orig_h=orig_h,
        imgsz=imgsz,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        scale=scale,
        pad_xy=pad_xy,
    )


@register_detector("onnx")
class ONNXDetector(BaseDetector):
    """Generic ONNX Runtime inference adapter supporting YOLO & E2E NMS-baked heads."""

    backend_name = "onnx"

    def __init__(
        self,
        model_ref: str | Path,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(model_ref, device=device, **kwargs)
        self._session: Any | None = None
        self._in_name: str = ""
        self._out_name: str = ""
        self._fixed_imgsz: int | None = None

    def _load_session(self) -> Any:
        if self._session is None:
            import onnxruntime as ort

            providers = self.options.get("providers") or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(self.model_ref, providers=list(providers))
            in_meta = self._session.get_inputs()[0]
            out_meta = self._session.get_outputs()[0]
            self._in_name = in_meta.name
            self._out_name = out_meta.name
            shape = in_meta.shape
            if (
                len(shape) == 4
                and isinstance(shape[2], int)
                and isinstance(shape[3], int)
                and shape[2] == shape[3]
                and shape[2] > 0
            ):
                self._fixed_imgsz = int(shape[2])
        return self._session

    def predict_batch(
        self,
        images: list[Any],
        *,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.45,
        augment: bool = False,
    ) -> list[list[PredBox]]:
        if not images:
            return []
        session = self._load_session()
        eff_imgsz = self._fixed_imgsz if self._fixed_imgsz is not None else int(imgsz)

        results: list[list[PredBox]] = []
        for img in images:
            rgb_arr = to_rgb_array(img)
            orig_h, orig_w = rgb_arr.shape[:2]
            blob, scale, pad_xy = letterbox_image(rgb_arr, imgsz=eff_imgsz)
            raw_out = session.run([self._out_name], {self._in_name: blob})[0]
            preds = decode_onnx_auto(
                raw_out,
                orig_w=orig_w,
                orig_h=orig_h,
                imgsz=eff_imgsz,
                conf_thresh=conf,
                iou_thresh=iou,
                scale=scale,
                pad_xy=pad_xy,
            )
            results.append(preds)
        return results
