"""Model-agnostic ONNX Runtime adapter registered as backend ``onnx``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scripts.detectors.base import BaseDetector, PredBox, to_rgb_array
from scripts.detectors.registry import register_detector
from scripts.verify_onnx_parity import decode_onnx_yolo_output, letterbox_image

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def preprocess_detr_image(image_rgb: np.ndarray, imgsz: int) -> np.ndarray:
    """Square-resize an RGB uint8 HWC image to ``[1, 3, imgsz, imgsz]`` with ImageNet norm."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got shape {image_rgb.shape}.")
    if imgsz <= 0:
        raise ValueError(f"imgsz must be > 0, got {imgsz}.")
    resized = cv2.resize(image_rgb, (int(imgsz), int(imgsz)), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    chw = np.transpose(norm, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def decode_onnx_detr_outputs(
    boxes: np.ndarray,
    logits: np.ndarray,
    orig_w: int,
    orig_h: int,
    conf_thresh: float = 0.25,
    max_select: int | None = None,
) -> list[PredBox]:
    """Decode RF-DETR 2-output ONNX tensors ``(dets[1, Q, 4], labels[1, Q, C])``.

    Mirrors ``rfdetr.models.lwdetr.PostProcess``: sigmoid over logits, top-``Q``
    query/class pairs above ``conf_thresh``, and normalized ``cxcywh`` scaled to
    original-image pixel ``xyxy`` clamped to ``[0, orig_w] x [0, orig_h]``.
    """
    b_arr = np.asarray(boxes, dtype=np.float32)
    l_arr = np.asarray(logits, dtype=np.float32)
    if b_arr.ndim != 3 or b_arr.shape[0] != 1 or b_arr.shape[2] != 4:
        raise ValueError(
            f"Expected DETR boxes shape (1, Q, 4), got {tuple(b_arr.shape)}."
        )
    if l_arr.ndim != 3 or l_arr.shape[0] != 1 or l_arr.shape[1] != b_arr.shape[1] or l_arr.shape[2] < 1:
        raise ValueError(
            f"Expected DETR logits shape (1, {b_arr.shape[1]}, C>=1), got {tuple(l_arr.shape)}."
        )
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"orig_w and orig_h must be positive, got {(orig_w, orig_h)}.")

    num_queries = int(b_arr.shape[1])
    num_classes = int(l_arr.shape[2])
    num_select = int(num_queries if max_select is None else max_select)
    if num_select <= 0:
        return []

    flat_logits = np.clip(l_arr[0].reshape(-1), -60.0, 60.0)
    probs = 1.0 / (1.0 + np.exp(-flat_logits))
    cand = np.flatnonzero(probs >= float(conf_thresh))
    if cand.size == 0:
        return []

    # Match stable descending-score, ascending-index ordering
    order = np.argsort(-probs[cand], kind="stable")[:num_select]
    selected = cand[order]

    w_f = float(orig_w)
    h_f = float(orig_h)
    raw_boxes = b_arr[0]
    dets: list[PredBox] = []
    for flat_idx in selected:
        q_idx = int(flat_idx // num_classes)
        cls_id = int(flat_idx % num_classes)
        conf = float(probs[flat_idx])
        cx, cy, bw, bh = raw_boxes[q_idx]
        x1 = max(0.0, min(w_f, (float(cx) - 0.5 * float(bw)) * w_f))
        y1 = max(0.0, min(h_f, (float(cy) - 0.5 * float(bh)) * h_f))
        x2 = max(0.0, min(w_f, (float(cx) + 0.5 * float(bw)) * w_f))
        y2 = max(0.0, min(h_f, (float(cy) + 0.5 * float(bh)) * h_f))
        if x2 > x1 and y2 > y1:
            dets.append((cls_id, x1, y1, x2, y2, conf))
    return dets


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


def decode_onnx_yolox_output(
    raw_output: np.ndarray,
    orig_w: int,
    orig_h: int,
    imgsz: int,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    scale: float = 1.0,
    pad_xy: tuple[float, float] = (0.0, 0.0),
) -> list[PredBox]:
    """Decode decoded YOLOX ONNX output ``(1, A, 5+nc)`` ``[cx, cy, w, h, obj, cls...]``."""
    from scripts.eval_inference_tuning import class_aware_nms_xyxy

    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 1 or arr.shape[2] < 6:
        raise ValueError(
            f"Expected YOLOX output shape (1, A, 5+nc >= 6), got {tuple(arr.shape)}."
        )
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"orig_w and orig_h must be positive, got {(orig_w, orig_h)}.")
    if scale <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}.")

    rows = arr[0]
    obj = rows[:, 4:5]
    cls_scores = rows[:, 5:]
    scores = obj * cls_scores
    best_cls = np.argmax(scores, axis=1)
    best_conf = scores[np.arange(scores.shape[0]), best_cls]

    keep = best_conf >= float(conf_thresh)
    if not np.any(keep):
        return []

    kept_boxes = rows[keep, :4]
    kept_conf = best_conf[keep]
    kept_cls = best_cls[keep]

    pad_x, pad_y = float(pad_xy[0]), float(pad_xy[1])
    w_f = float(orig_w)
    h_f = float(orig_h)

    cx = kept_boxes[:, 0]
    cy = kept_boxes[:, 1]
    bw = kept_boxes[:, 2]
    bh = kept_boxes[:, 3]

    x1 = np.clip((cx - 0.5 * bw - pad_x) / float(scale), 0.0, w_f)
    y1 = np.clip((cy - 0.5 * bh - pad_y) / float(scale), 0.0, h_f)
    x2 = np.clip((cx + 0.5 * bw - pad_x) / float(scale), 0.0, w_f)
    y2 = np.clip((cy + 0.5 * bh - pad_y) / float(scale), 0.0, h_f)

    preds: list[PredBox] = []
    for cid, bx1, by1, bx2, by2, cf in zip(kept_cls, x1, y1, x2, y2, kept_conf):
        if bx2 > bx1 and by2 > by1:
            preds.append((int(cid), float(bx1), float(by1), float(bx2), float(by2), float(cf)))
    if not preds:
        return []
    return class_aware_nms_xyxy(preds, iou_thresh=float(iou_thresh))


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
    """Dispatch ONNX output decoding among E2E ``(1, N, 6)``, YOLOX ``(1, A, 5+nc)``, and YOLO ``(1, 4+nc, A)``."""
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
    if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[1] > arr.shape[2] and arr.shape[2] >= 7:
        return decode_onnx_yolox_output(
            arr,
            orig_w=orig_w,
            orig_h=orig_h,
            imgsz=imgsz,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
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


def _is_detr_two_output(out_metas: list[Any]) -> bool:
    """Return True if ONNX output metadata describes DETR ``(boxes[1, Q, 4], logits[1, Q, C])``."""
    if len(out_metas) != 2:
        return False
    s0, s1 = list(out_metas[0].shape), list(out_metas[1].shape)
    return (
        len(s0) == 3
        and len(s1) == 3
        and s0[0] == 1
        and s1[0] == 1
        and s0[1] == s1[1]
        and s0[2] == 4
        and isinstance(s1[2], int)
        and s1[2] >= 1
    )


@register_detector("onnx")
class ONNXDetector(BaseDetector):
    """Generic ONNX Runtime inference adapter supporting YOLO, E2E, and DETR heads."""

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
        self._out_names: list[str] = []
        self._is_detr: bool = False
        self._fixed_imgsz: int | None = None

    def _load_session(self) -> Any:
        if self._session is None:
            import onnxruntime as ort

            providers = self.options.get("providers") or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(self.model_ref, providers=list(providers))
            in_meta = self._session.get_inputs()[0]
            out_metas = list(self._session.get_outputs())
            self._in_name = in_meta.name
            self._out_names = [m.name for m in out_metas]
            self._is_detr = _is_detr_two_output(out_metas)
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
            if self._is_detr:
                blob = preprocess_detr_image(rgb_arr, imgsz=eff_imgsz)
                raw_boxes, raw_logits = session.run(self._out_names, {self._in_name: blob})
                preds = decode_onnx_detr_outputs(
                    raw_boxes,
                    raw_logits,
                    orig_w=orig_w,
                    orig_h=orig_h,
                    conf_thresh=conf,
                )
            else:
                blob, scale, pad_xy = letterbox_image(rgb_arr, imgsz=eff_imgsz)
                raw_out = session.run([self._out_names[0]], {self._in_name: blob})[0]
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
