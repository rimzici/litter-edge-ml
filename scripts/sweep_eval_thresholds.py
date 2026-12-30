"""Single-pass confidence threshold sweep for any registered BaseDetector plugin."""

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
from scripts.eval_inference_tuning import (
    CLASS_NAMES,
    GTBox,
    PredBox,
    evaluate_size_breakdown_for_class,
    match_detections_for_ap,
)
from scripts.eval_quality_stress import (
    SampleRecord,
    compute_hard_negative_fppi,
    load_yolo_test_split,
)

DEFAULT_THRESHOLDS: tuple[float, ...] = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55)


def parse_thresholds(raw: str) -> list[float]:
    """Parse a comma-separated list of strictly increasing or unique confidence thresholds."""
    vals: list[float] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        t = float(tok)
        if not (0.0 < t < 1.0):
            raise ValueError(f"Threshold must be in (0, 1), got {t}.")
        vals.append(t)
    if not vals:
        raise ValueError("At least one threshold must be provided.")
    return sorted(set(vals))


def evaluate_thresholds_on_predictions(
    gt_by_img: dict[str, list[GTBox]],
    preds_by_img: dict[str, list[PredBox]],
    img_sizes: dict[str, tuple[int, int]],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    target_fppi: float = 0.25,
) -> dict[str, Any]:
    """Evaluate per-class P/R/F1, small-litter recall, and hard-neg FPPI across thresholds."""
    if not thresholds:
        raise ValueError("thresholds must be non-empty.")

    rows: list[dict[str, Any]] = []
    for thresh in sorted(set(float(t) for t in thresholds)):
        if not (0.0 < thresh < 1.0):
            raise ValueError(f"Threshold must be in (0, 1), got {thresh}.")

        op_metrics = match_detections_for_ap(
            gt_by_img, preds_by_img, iou_thresh=0.50, conf_thresh=thresh
        )
        per_class: dict[str, dict[str, float]] = {}
        for cid in sorted(CLASS_NAMES):
            cname = CLASS_NAMES[cid]
            per_class[cname] = {
                "precision": float(op_metrics[cid]["precision"]),
                "recall": float(op_metrics[cid]["recall"]),
                "f1": float(op_metrics[cid]["f1"]),
                "tp": float(op_metrics[cid]["tp"]),
                "fp": float(op_metrics[cid]["fp"]),
                "fn": float(op_metrics[cid]["fn"]),
            }

        size_breakdown = evaluate_size_breakdown_for_class(
            gt_by_img,
            preds_by_img,
            target_cls=2,
            ref_dim=640,
            img_sizes=img_sizes,
            conf_thresh=thresh,
            iou_thresh=0.50,
        )
        hn = compute_hard_negative_fppi(
            gt_by_img, preds_by_img, target_cls=2, conf_thresh=thresh
        )
        rows.append(
            {
                "threshold": round(thresh, 4),
                "per_class": per_class,
                "litter_small_recall": float(size_breakdown["small"]["recall"]),
                "hard_neg_fppi": float(hn["fppi"]),
                "hard_neg_total_fp": int(hn["total_fp"]),
                "hard_neg_images": int(hn["zero_gt_images"]),
            }
        )

    best_f1_row = max(
        rows,
        key=lambda r: (r["per_class"]["litter"]["f1"], -r["hard_neg_fppi"], r["threshold"]),
    )
    under_fppi = [r for r in rows if r["hard_neg_fppi"] <= float(target_fppi)]
    if under_fppi:
        low_fppi_row = max(
            under_fppi,
            key=lambda r: (r["per_class"]["litter"]["f1"], -r["hard_neg_fppi"], r["threshold"]),
        )
    else:
        low_fppi_row = min(
            rows,
            key=lambda r: (r["hard_neg_fppi"], -r["per_class"]["litter"]["f1"], -r["threshold"]),
        )

    return {
        "target_fppi": float(target_fppi),
        "best_f1_threshold": float(best_f1_row["threshold"]),
        "low_fppi_threshold": float(low_fppi_row["threshold"]),
        "rows": rows,
    }


def collect_raw_predictions(
    model: Any,
    samples: list[SampleRecord],
    *,
    imgsz: int = 384,
    conf: float = 0.001,
    batch_size: int = 8,
) -> tuple[dict[str, list[GTBox]], dict[str, list[PredBox]], dict[str, tuple[int, int]], float]:
    """Run one inference pass over ``samples`` and return GT, raw predictions, sizes, and ms."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    gt_by_img: dict[str, list[GTBox]] = {}
    img_sizes: dict[str, tuple[int, int]] = {}
    preds_by_img: dict[str, list[PredBox]] = {}

    for img_id, _img_path, gt_boxes, w, h in samples:
        gt_by_img[img_id] = gt_boxes
        img_sizes[img_id] = (w, h)

    t0 = time.perf_counter()
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        batch_imgs: list[Image.Image] = []
        for _img_id, img_path, _gt, _w, _h in batch:
            with Image.open(img_path) as im:
                batch_imgs.append(ImageOps.exif_transpose(im).convert("RGB"))
        batch_preds = model.predict_batch(batch_imgs, imgsz=imgsz, conf=conf, iou=None)
        for (img_id, _p, _gt, _w, _h), preds in zip(batch, batch_preds):
            preds_by_img[img_id] = preds

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return gt_by_img, preds_by_img, img_sizes, elapsed_ms


def format_sweep_markdown(report: dict[str, Any]) -> str:
    """Format threshold sweep results as a Markdown table."""
    lines: list[str] = ["# Confidence Threshold Sweep Report", ""]
    if "model" in report:
        lines.append(f"- **Model:** `{report['model']}`")
    if "data" in report:
        lines.append(
            f"- **Dataset:** `{report['data']}` (split: `{report.get('split', 'test')}`, "
            f"`images={report.get('num_images', 0)}`, `imgsz={report.get('imgsz', 384)}`)"
        )
    lines.append(
        f"- **Best Litter F1 threshold:** `{report['best_f1_threshold']:.2f}`"
    )
    lines.append(
        f"- **Low-FPPI threshold (target <= {report.get('target_fppi', 0.25):.2f}):** "
        f"`{report['low_fppi_threshold']:.2f}`"
    )
    if "elapsed_ms" in report:
        lines.append(f"- **Single-pass inference time:** `{report['elapsed_ms']:.1f} ms`")
    lines.extend(
        [
            "",
            "| Conf | Person P / R / F1 | Vehicle P / R / F1 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI |",
            "|---:|:---:|:---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["rows"]:
        pc = row["per_class"]
        p, v, lt = pc["person"], pc["vehicle"], pc["litter"]
        lines.append(
            f"| {row['threshold']:.2f} "
            f"| {p['precision']:.3f} / {p['recall']:.3f} / {p['f1']:.3f} "
            f"| {v['precision']:.3f} / {v['recall']:.3f} / {v['f1']:.3f} "
            f"| {lt['precision']:.3f} | {lt['recall']:.3f} | {lt['f1']:.3f} "
            f"| {row['litter_small_recall']:.3f} | {row['hard_neg_fppi']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep evaluation confidence thresholds in a single inference pass."
    )
    parser.add_argument("--model", required=True, help="Detector weights or model identifier.")
    parser.add_argument("--backend", default="auto", help="Registered detector backend.")
    parser.add_argument("--data", required=True, type=Path, help="YOLO dataset YAML path.")
    parser.add_argument("--split", default="test", help="Split name (default: test).")
    parser.add_argument("--imgsz", type=int, default=384, help="Inference image size.")
    parser.add_argument("--conf", type=float, default=0.001, help="Base raw prediction conf.")
    parser.add_argument(
        "--thresholds",
        default=",".join(f"{t:.2f}" for t in DEFAULT_THRESHOLDS),
        help="Comma-separated thresholds to evaluate.",
    )
    parser.add_argument(
        "--target-fppi",
        type=float,
        default=0.25,
        help="Max Hard-Neg FPPI for selecting low_fppi_threshold.",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for inference.")
    parser.add_argument("--device", default="mps", help="Device string.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional Markdown output path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    thresholds = parse_thresholds(args.thresholds)
    samples = load_yolo_test_split(args.data, split=args.split)
    model = create_detector(args.model, backend=args.backend, device=args.device)
    gt_by_img, preds_by_img, img_sizes, elapsed_ms = collect_raw_predictions(
        model,
        samples,
        imgsz=args.imgsz,
        conf=args.conf,
        batch_size=args.batch_size,
    )
    ap_metrics = match_detections_for_ap(
        gt_by_img, preds_by_img, iou_thresh=0.50, conf_thresh=args.conf
    )
    sweep = evaluate_thresholds_on_predictions(
        gt_by_img,
        preds_by_img,
        img_sizes,
        thresholds=thresholds,
        target_fppi=args.target_fppi,
    )
    report: dict[str, Any] = {
        "model": str(args.model),
        "backend": str(args.backend),
        "data": str(args.data),
        "split": str(args.split),
        "imgsz": int(args.imgsz),
        "num_images": len(samples),
        "elapsed_ms": round(elapsed_ms, 2),
        "ap50": {CLASS_NAMES[cid]: round(float(ap_metrics[cid]["ap50"]), 4) for cid in sorted(CLASS_NAMES)},
        **sweep,
    }
    md = format_sweep_markdown(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
