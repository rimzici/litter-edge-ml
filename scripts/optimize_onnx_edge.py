"""Simplify (onnxslim) and convert ONNX models to FP16 with CPU parity verification."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageOps

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.detectors import create_detector
from scripts.eval_inference_tuning import compute_iou_xyxy
from scripts.eval_quality_stress import load_yolo_test_split, sample_stratified_by_source

DEFAULT_FP16_OP_BLOCK_LIST: tuple[str, ...] = (
    "LayerNormalization",
    "Softmax",
    "Resize",
    "TopK",
    "NonMaxSuppression",
    "Range",
    "ConstantOfShape",
)


def compute_box_parity(
    ref_batches: Sequence[Sequence[tuple[int, float, float, float, float, float]]],
    cand_batches: Sequence[Sequence[tuple[int, float, float, float, float, float]]],
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """Compute class-aware detection parity metrics between reference and candidate batches."""
    if len(ref_batches) != len(cand_batches):
        raise ValueError(
            f"Batch length mismatch: ref={len(ref_batches)}, cand={len(cand_batches)}."
        )
    tp = fp = fn = 0
    ious: list[float] = []
    for ref_boxes, cand_boxes in zip(ref_batches, cand_batches):
        matched_ref: set[int] = set()
        for c in cand_boxes:
            best_iou = 0.0
            best_j = -1
            for j, r in enumerate(ref_boxes):
                if j in matched_ref or r[0] != c[0]:
                    continue
                iou = compute_iou_xyxy(c[1:5], r[1:5])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0 and best_iou >= iou_thresh:
                matched_ref.add(best_j)
                tp += 1
                ious.append(best_iou)
            else:
                fp += 1
        fn += len(ref_boxes) - len(matched_ref)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_iou = (sum(ious) / len(ious)) if ious else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_iou": round(mean_iou, 4),
    }


def slim_and_convert_fp16(
    in_onnx: Path,
    out_onnx: Path,
    *,
    keep_io_types: bool = True,
    op_block_list: Sequence[str] = DEFAULT_FP16_OP_BLOCK_LIST,
) -> dict[str, Any]:
    """Run ``onnxslim.slim`` followed by FP16 graph conversion and save to ``out_onnx``."""
    import onnx
    import onnxslim
    from onnxruntime.transformers import float16

    in_path = Path(in_onnx)
    out_path = Path(out_onnx)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input ONNX file not found: {in_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fp32_model = onnx.load(str(in_path))
    slim_model = onnxslim.slim(fp32_model)
    fp16_model = float16.convert_float_to_float16(
        slim_model,
        keep_io_types=bool(keep_io_types),
        op_block_list=list(op_block_list),
    )
    onnx.save(fp16_model, str(out_path))
    return {
        "input_onnx": str(in_path),
        "output_onnx": str(out_path),
        "fp32_mb": round(in_path.stat().st_size / (1024.0 * 1024.0), 2),
        "fp16_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 2),
        "compression_ratio": round(
            in_path.stat().st_size / max(1, out_path.stat().st_size), 2
        ),
        "op_block_list": list(op_block_list),
    }


def verify_onnx_fp16_parity(
    fp32_onnx: Path,
    fp16_onnx: Path,
    data_yaml: Path,
    *,
    split: str = "test",
    imgsz: int = 384,
    num_images: int = 10,
    conf: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare FP16 ONNX against FP32 ONNX on stratified dataset samples on CPU."""
    all_samples = load_yolo_test_split(data_yaml, split=split)
    chosen = sample_stratified_by_source(all_samples, max_images=num_images, seed=seed)
    pil_imgs: list[Image.Image] = []
    for _img_id, img_path, _gt, _w, _h in chosen:
        with Image.open(img_path) as im:
            pil_imgs.append(ImageOps.exif_transpose(im).convert("RGB"))

    det32 = create_detector(fp32_onnx, backend="onnx", device="cpu")
    det16 = create_detector(fp16_onnx, backend="onnx", device="cpu")

    # Warmup
    det32.predict_batch([pil_imgs[0]], imgsz=imgsz, conf=conf)
    det16.predict_batch([pil_imgs[0]], imgsz=imgsz, conf=conf)

    t0 = time.perf_counter()
    preds32 = det32.predict_batch(pil_imgs, imgsz=imgsz, conf=conf)
    ms32 = (time.perf_counter() - t0) * 1000.0 / len(pil_imgs)

    t0 = time.perf_counter()
    preds16 = det16.predict_batch(pil_imgs, imgsz=imgsz, conf=conf)
    ms16 = (time.perf_counter() - t0) * 1000.0 / len(pil_imgs)

    parity = compute_box_parity(preds32, preds16, iou_thresh=0.50)
    return {
        "num_images": len(pil_imgs),
        "imgsz": int(imgsz),
        "conf": float(conf),
        "fp32_cpu_ms_per_img": round(ms32, 2),
        "fp16_cpu_ms_per_img": round(ms16, 2),
        **parity,
        "images": [s[1].name for s in chosen],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Slim and convert an ONNX detector to FP16 and verify CPU parity."
    )
    parser.add_argument("--in-onnx", required=True, type=Path, help="Input FP32 ONNX model path.")
    parser.add_argument("--out-onnx", required=True, type=Path, help="Output FP16 ONNX model path.")
    parser.add_argument("--data", type=Path, default=None, help="Optional YOLO YAML for parity check.")
    parser.add_argument("--split", default="test", help="Split name for parity check.")
    parser.add_argument("--imgsz", type=int, default=384, help="Input size.")
    parser.add_argument("--num-images", type=int, default=10, help="Stratified parity sample count.")
    parser.add_argument("--conf", type=float, default=0.25, help="Parity conf threshold.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for stratified sampling.")
    parser.add_argument("--parity-json", type=Path, default=None, help="Optional JSON report path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    meta = slim_and_convert_fp16(args.in_onnx, args.out_onnx)
    report: dict[str, Any] = dict(meta)
    if args.data is not None:
        parity = verify_onnx_fp16_parity(
            args.in_onnx,
            args.out_onnx,
            args.data,
            split=args.split,
            imgsz=args.imgsz,
            num_images=args.num_images,
            conf=args.conf,
            seed=args.seed,
        )
        report["parity"] = parity
    if args.parity_json is not None:
        args.parity_json.parent.mkdir(parents=True, exist_ok=True)
        args.parity_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
