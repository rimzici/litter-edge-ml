"""Verify PyTorch (.pt) vs ONNX Runtime (.onnx) inference parity on CPU."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_inference_tuning import (
    IMAGE_EXTENSIONS,
    PredBox,
    class_aware_nms_xyxy,
    compute_iou_xyxy,
)


def validate_onnx_io_shapes(
    input_shape: Sequence[Any],
    output_shape: Sequence[Any],
    imgsz: int,
) -> tuple[int, int]:
    """Validate static ONNX input [1, 3, imgsz, imgsz] and output [1, 4+nc, anchors]; return (nc, anchors)."""
    expected_in = [1, 3, int(imgsz), int(imgsz)]
    if list(input_shape) != expected_in:
        raise ValueError(
            f"ONNX input shape mismatch: expected static {expected_in}, got {list(input_shape)}."
        )

    if len(output_shape) != 3:
        raise ValueError(
            f"ONNX output rank mismatch: expected 3D [1, 4+nc, anchors], got {list(output_shape)}."
        )

    batch_dim, ch_dim, anchor_dim = output_shape
    if batch_dim != 1 or not isinstance(ch_dim, int) or ch_dim < 5 or not isinstance(anchor_dim, int) or anchor_dim <= 0:
        raise ValueError(
            f"ONNX output shape mismatch: expected [1, 4+nc (>=5), anchors (>0)], got {list(output_shape)}."
        )

    return ch_dim - 4, anchor_dim


def letterbox_image(
    image_rgb: np.ndarray,
    imgsz: int,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Letterbox an RGB uint8 HWC image to [1, 3, imgsz, imgsz] float32 in [0, 1]."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got shape {image_rgb.shape}.")
    if imgsz <= 0:
        raise ValueError(f"imgsz must be > 0, got {imgsz}.")

    orig_h, orig_w = image_rgb.shape[:2]
    scale = min(imgsz / float(orig_w), imgsz / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw = (imgsz - new_w) / 2.0
    dh = (imgsz - new_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = imgsz - new_h - top
    left = int(round(dw - 0.1))
    right = imgsz - new_w - left

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )
    chw = np.transpose(padded, (2, 0, 1)).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw[None, ...]), scale, (float(left), float(top))


def decode_onnx_yolo_output(
    raw_output: np.ndarray,
    orig_w: int,
    orig_h: int,
    imgsz: int,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    scale: float | None = None,
    pad_xy: tuple[float, float] | None = None,
) -> list[PredBox]:
    """Decode [1, 4+nc, anchors] YOLO one2many ONNX output into original-space PredBoxes."""
    arr = np.asarray(raw_output)
    if arr.ndim != 3 or arr.shape[0] != 1 or arr.shape[1] < 5 or arr.shape[2] <= 0:
        raise ValueError(
            f"Expected ONNX output shape (1, 4+nc >= 5, anchors > 0), got {arr.shape}."
        )
    if orig_w <= 0 or orig_h <= 0 or imgsz <= 0:
        raise ValueError(f"Invalid image dimensions: orig=({orig_w}, {orig_h}), imgsz={imgsz}.")

    if scale is None or pad_xy is None:
        scale_val = min(imgsz / float(orig_w), imgsz / float(orig_h))
        new_w = max(1, int(round(orig_w * scale_val)))
        new_h = max(1, int(round(orig_h * scale_val)))
        pad_x = float(int(round((imgsz - new_w) / 2.0 - 0.1)))
        pad_y = float(int(round((imgsz - new_h) / 2.0 - 0.1)))
    else:
        scale_val = float(scale)
        pad_x, pad_y = float(pad_xy[0]), float(pad_xy[1])

    # Transpose to (anchors, 4 + nc)
    preds = arr[0].T
    scores = preds[:, 4:]
    cls_ids = np.argmax(scores, axis=1)
    confs = scores[np.arange(len(preds)), cls_ids]

    keep = confs >= conf_thresh
    if not np.any(keep):
        return []

    kept_boxes = preds[keep, :4]
    kept_cls = cls_ids[keep]
    kept_conf = confs[keep]

    cx = kept_boxes[:, 0]
    cy = kept_boxes[:, 1]
    bw = kept_boxes[:, 2]
    bh = kept_boxes[:, 3]

    lx1 = cx - bw * 0.5
    ly1 = cy - bh * 0.5
    lx2 = cx + bw * 0.5
    ly2 = cy + bh * 0.5

    ox1 = np.clip((lx1 - pad_x) / scale_val, 0.0, float(orig_w))
    oy1 = np.clip((ly1 - pad_y) / scale_val, 0.0, float(orig_h))
    ox2 = np.clip((lx2 - pad_x) / scale_val, 0.0, float(orig_w))
    oy2 = np.clip((ly2 - pad_y) / scale_val, 0.0, float(orig_h))

    dets: list[PredBox] = []
    for cid, x1, y1, x2, y2, cf in zip(kept_cls, ox1, oy1, ox2, oy2, kept_conf):
        if x2 > x1 and y2 > y1:
            dets.append((int(cid), float(x1), float(y1), float(x2), float(y2), float(cf)))

    return class_aware_nms_xyxy(dets, iou_thresh=iou_thresh)


def compute_parity_metrics(
    pt_preds_by_img: dict[str, list[PredBox]],
    onnx_preds_by_img: dict[str, list[PredBox]],
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """Compare PyTorch vs ONNX detections per image and compute recall, precision, IoU, conf diff."""
    all_ids = sorted(set(pt_preds_by_img.keys()) | set(onnx_preds_by_img.keys()))
    pt_total = 0
    onnx_total = 0
    matched_ious: list[float] = []
    conf_diffs: list[float] = []
    per_image: dict[str, dict[str, Any]] = {}

    for img_id in all_ids:
        pt_dets = list(pt_preds_by_img.get(img_id, []))
        onnx_dets = sorted(
            onnx_preds_by_img.get(img_id, []),
            key=lambda d: d[5],
            reverse=True,
        )
        pt_total += len(pt_dets)
        onnx_total += len(onnx_dets)

        pt_used = [False] * len(pt_dets)
        img_matched = 0
        img_ious: list[float] = []
        img_cdiffs: list[float] = []

        for o_cls, ox1, oy1, ox2, oy2, o_conf in onnx_dets:
            o_box = (ox1, oy1, ox2, oy2)
            best_iou = 0.0
            best_idx = -1
            for idx, (p_cls, px1, py1, px2, py2, _p_conf) in enumerate(pt_dets):
                if pt_used[idx] or p_cls != o_cls:
                    continue
                iou = compute_iou_xyxy(o_box, (px1, py1, px2, py2))
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx >= 0:
                pt_used[best_idx] = True
                img_matched += 1
                cdiff = abs(o_conf - pt_dets[best_idx][5])
                matched_ious.append(best_iou)
                conf_diffs.append(cdiff)
                img_ious.append(best_iou)
                img_cdiffs.append(cdiff)

        per_image[img_id] = {
            "pt_count": len(pt_dets),
            "onnx_count": len(onnx_dets),
            "matched": img_matched,
            "mean_iou": float(sum(img_ious) / len(img_ious)) if img_ious else 0.0,
            "mean_abs_conf_diff": float(sum(img_cdiffs) / len(img_cdiffs)) if img_cdiffs else 0.0,
        }

    matched = len(matched_ious)
    if pt_total > 0:
        recall = matched / pt_total
    else:
        recall = 1.0 if onnx_total == 0 else 0.0

    if onnx_total > 0:
        precision = matched / onnx_total
    else:
        precision = 1.0 if pt_total == 0 else 0.0

    return {
        "num_images": len(all_ids),
        "pt_total": pt_total,
        "onnx_total": onnx_total,
        "matched": matched,
        "recall": float(recall),
        "precision": float(precision),
        "mean_iou": float(sum(matched_ious) / matched) if matched > 0 else 0.0,
        "mean_abs_conf_diff": float(sum(conf_diffs) / matched) if matched > 0 else 0.0,
        "max_abs_conf_diff": float(max(conf_diffs)) if matched > 0 else 0.0,
        "per_image": per_image,
    }


def _to_list(values: Any) -> list[Any]:
    if values is None:
        return []
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        return list(values.tolist())
    return list(values)


def _extract_pt_preds(result: Any) -> list[PredBox]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy_list = _to_list(getattr(boxes, "xyxy", None))
    conf_list = _to_list(getattr(boxes, "conf", None))
    cls_list = _to_list(getattr(boxes, "cls", None))
    preds: list[PredBox] = []
    for (x1, y1, x2, y2), cf, cid in zip(xyxy_list, conf_list, cls_list):
        if x2 > x1 and y2 > y1:
            preds.append((int(cid), float(x1), float(y1), float(x2), float(y2), float(cf)))
    return preds


def verify_parity(
    pt_model_path: Path,
    onnx_model_path: Path,
    images_dir: Path,
    imgsz: int = 960,
    num_images: int = 10,
    conf: float = 0.25,
    iou: float = 0.45,
    backend: str = "auto",
) -> dict[str, Any]:
    """Run reference detector and ONNX Runtime CPU inference over up to num_images and return parity report."""
    import onnxruntime as ort
    from scripts.detectors import create_detector

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    img_paths = sorted(
        p
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if num_images > 0:
        img_paths = img_paths[:num_images]
    if not img_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    session = ort.InferenceSession(
        str(onnx_model_path),
        providers=["CPUExecutionProvider"],
    )
    in_meta = session.get_inputs()[0]
    out_meta = session.get_outputs()[0]
    nc, anchors = validate_onnx_io_shapes(in_meta.shape, out_meta.shape, imgsz=imgsz)

    ref_detector = create_detector(pt_model_path, backend=backend, device="cpu")

    pt_preds_by_img: dict[str, list[PredBox]] = {}
    onnx_preds_by_img: dict[str, list[PredBox]] = {}
    pt_latencies_ms: list[float] = []
    onnx_latencies_ms: list[float] = []

    for img_path in img_paths:
        with Image.open(img_path) as im:
            rgb_pil = ImageOps.exif_transpose(im).convert("RGB")
        rgb_arr = np.asarray(rgb_pil, dtype=np.uint8)
        orig_h, orig_w = rgb_arr.shape[:2]

        # Reference detector CPU predict
        t0 = time.perf_counter()
        pt_preds_by_img[img_path.stem] = ref_detector.predict_one(
            rgb_pil,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
        )
        pt_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # ONNX Runtime CPU inference
        blob, scale, pad_xy = letterbox_image(rgb_arr, imgsz=imgsz)
        t1 = time.perf_counter()
        ort_out = session.run([out_meta.name], {in_meta.name: blob})[0]
        onnx_latencies_ms.append((time.perf_counter() - t1) * 1000.0)
        onnx_preds_by_img[img_path.stem] = decode_onnx_yolo_output(
            ort_out,
            orig_w=orig_w,
            orig_h=orig_h,
            imgsz=imgsz,
            conf_thresh=conf,
            iou_thresh=iou,
            scale=scale,
            pad_xy=pad_xy,
        )

    parity = compute_parity_metrics(pt_preds_by_img, onnx_preds_by_img, iou_thresh=0.50)
    return {
        "pt_model": str(pt_model_path),
        "onnx_model": str(onnx_model_path),
        "images_dir": str(images_dir),
        "imgsz": int(imgsz),
        "conf": float(conf),
        "iou": float(iou),
        "onnx_input_shape": list(in_meta.shape),
        "onnx_output_shape": list(out_meta.shape),
        "num_classes": nc,
        "num_anchors": anchors,
        "pt_mean_latency_ms": round(sum(pt_latencies_ms) / len(pt_latencies_ms), 2),
        "onnx_mean_latency_ms": round(sum(onnx_latencies_ms) / len(onnx_latencies_ms), 2),
        "parity": parity,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for PyTorch vs ONNX parity verification."""
    parser = argparse.ArgumentParser(
        description="Verify PyTorch (.pt) vs ONNX (.onnx) detection parity and CPU latency."
    )
    parser.add_argument("--pt-model", required=True, type=Path, help="Path to reference model weights.")
    parser.add_argument(
        "--backend",
        default="auto",
        help="Reference detector backend (auto, ultralytics, rfdetr, or custom registered).",
    )
    parser.add_argument("--onnx-model", required=True, type=Path, help="Path to exported .onnx model.")
    parser.add_argument("--images-dir", required=True, type=Path, help="Directory of test images.")
    parser.add_argument("--imgsz", type=int, default=960, help="Static model input size (default: 960).")
    parser.add_argument("--num-images", type=int, default=10, help="Number of images to evaluate (default: 10).")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25).")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    report = verify_parity(
        pt_model_path=args.pt_model,
        onnx_model_path=args.onnx_model,
        images_dir=args.images_dir,
        imgsz=args.imgsz,
        num_images=args.num_images,
        conf=args.conf,
        iou=args.iou,
        backend=args.backend,
    )

    print(json.dumps(report, indent=2))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
