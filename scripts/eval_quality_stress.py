"""Evaluate detector robustness across deterministic CCTV/edge image degradation profiles."""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_inference_tuning import (
    CLASS_NAMES,
    IMAGE_EXTENSIONS,
    GTBox,
    PredBox,
    classify_box_size,
    evaluate_size_breakdown_for_class,
    extract_source_from_stem,
    match_detections_for_ap,
)

DEGRADATION_PROFILES: tuple[str, ...] = (
    "clean",
    "compressed_480p",
    "motion_blur",
    "low_light_ir",
    "combined_worst",
)

SampleRecord = tuple[str, Path, list[GTBox], int, int]


def _downscale_upscale_480p(image: Image.Image) -> Image.Image:
    """Downscale so min(W, H) <= 480 using bilinear, then upscale back to original size."""
    w, h = image.size
    min_dim = min(w, h)
    target_min = min(480, min_dim)
    if target_min < min_dim and min_dim > 0:
        scale = target_min / float(min_dim)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        downscaled = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        return downscaled.resize((w, h), Image.Resampling.BILINEAR)
    return image


def _jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    """Encode and decode image in-memory as JPEG at the specified quality."""
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def _build_motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Create a normalized 2D directional linear motion-blur kernel."""
    size = max(1, int(length))
    if size == 1:
        return np.ones((1, 1), dtype=np.float32)

    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[size // 2, :] = 1.0
    center = (size / 2.0 - 0.5, size / 2.0 - 0.5)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(kernel, rot_mat, (size, size))
    total = float(rotated.sum())
    if total <= 0.0:
        rotated[size // 2, size // 2] = 1.0
        total = 1.0
    return (rotated / total).astype(np.float32)


def _apply_motion_blur(arr: np.ndarray, length: int, angle_deg: float = 20.0) -> np.ndarray:
    """Apply deterministic directional motion blur to an RGB uint8 ndarray."""
    kernel = _build_motion_kernel(length=length, angle_deg=angle_deg)
    return cv2.filter2D(arr, -1, kernel)


def _apply_gamma_and_noise(
    arr: np.ndarray,
    gamma: float,
    sigma: float,
    seed: int,
) -> np.ndarray:
    """Darken via gamma curve and add deterministic Gaussian sensor noise."""
    norm = np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
    darkened = np.power(norm, gamma) * 255.0
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=darkened.shape).astype(np.float32)
    return np.clip(darkened + noise, 0.0, 255.0).astype(np.uint8)


def apply_degradation_profile(
    image: Image.Image,
    profile: str,
    seed: int = 42,
) -> Image.Image:
    """Apply a named deterministic degradation profile without mutating the input image."""
    if profile not in DEGRADATION_PROFILES:
        raise ValueError(
            f"Unknown degradation profile {profile!r}. Expected one of {DEGRADATION_PROFILES}."
        )

    rgb = image.convert("RGB").copy()

    if profile == "clean":
        return rgb

    if profile == "compressed_480p":
        resized = _downscale_upscale_480p(rgb)
        return _jpeg_roundtrip(resized, quality=25)

    if profile == "motion_blur":
        blurred = _apply_motion_blur(np.asarray(rgb), length=9, angle_deg=20.0)
        return Image.fromarray(blurred, mode="RGB")

    if profile == "low_light_ir":
        degraded = _apply_gamma_and_noise(
            np.asarray(rgb),
            gamma=1.9,
            sigma=9.0,
            seed=seed,
        )
        return Image.fromarray(degraded, mode="RGB").convert("L").convert("RGB")

    # combined_worst
    resized = _downscale_upscale_480p(rgb)
    blurred = _apply_motion_blur(np.asarray(resized), length=5, angle_deg=20.0)
    degraded = _apply_gamma_and_noise(blurred, gamma=1.45, sigma=5.0, seed=seed)
    return _jpeg_roundtrip(Image.fromarray(degraded, mode="RGB"), quality=30)


def _derive_labels_dir(images_dir: Path, base_dir: Path, split: str) -> Path:
    """Map an images directory path to its corresponding YOLO labels directory."""
    parts = list(images_dir.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            parts[idx] = "labels"
            return Path(*parts)
    return base_dir / "labels" / split


def _parse_yolo_label_file(label_path: Path, width: int, height: int) -> list[GTBox]:
    """Read normalized YOLO labels and convert to pixel-space GTBox tuples."""
    if not label_path.is_file():
        return []

    boxes: list[GTBox] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx = float(parts[1]) * width
        cy = float(parts[2]) * height
        bw = float(parts[3]) * width
        bh = float(parts[4]) * height
        x1 = max(0.0, cx - bw / 2.0)
        y1 = max(0.0, cy - bh / 2.0)
        x2 = min(float(width), cx + bw / 2.0)
        y2 = min(float(height), cy + bh / 2.0)
        if x2 > x1 and y2 > y1:
            boxes.append((cls_id, x1, y1, x2, y2))
    return boxes


def load_yolo_test_split(
    data_yaml_or_dir: Path,
    split: str = "test",
) -> list[SampleRecord]:
    """Load image paths, GT boxes, and EXIF-corrected dimensions from a YOLO YAML or directory."""
    target = Path(data_yaml_or_dir)
    if not target.exists():
        raise FileNotFoundError(f"Dataset path not found: {target}")

    image_label_pairs: list[tuple[Path, Path]] = []

    if target.is_file():
        cfg = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        raw_base = cfg.get("path")
        if raw_base is not None:
            base_candidate = Path(str(raw_base))
            base_dir = (
                base_candidate
                if base_candidate.is_absolute()
                else (target.parent / base_candidate).resolve()
            )
        else:
            base_dir = target.parent.resolve()

        split_entry = cfg.get(split)
        if split_entry is not None:
            split_path = Path(str(split_entry))
            resolved_split = (
                split_path if split_path.is_absolute() else (base_dir / split_path)
            )
        else:
            resolved_split = base_dir / "images" / split

        if resolved_split.is_file() and resolved_split.suffix.lower() == ".txt":
            for line in resolved_split.read_text(encoding="utf-8").splitlines():
                line_s = line.strip()
                if not line_s:
                    continue
                img_p = Path(line_s)
                if not img_p.is_absolute():
                    img_p = base_dir / img_p
                if img_p.is_file() and img_p.suffix.lower() in IMAGE_EXTENSIONS:
                    parts = list(img_p.parts)
                    lbl_p = None
                    for idx in range(len(parts) - 1, -1, -1):
                        if parts[idx] == "images":
                            parts[idx] = "labels"
                            lbl_p = Path(*parts).with_suffix(".txt")
                            break
                    if lbl_p is None:
                        lbl_p = base_dir / "labels" / split / f"{img_p.stem}.txt"
                    image_label_pairs.append((img_p, lbl_p))
        else:
            if not resolved_split.is_dir():
                raise FileNotFoundError(
                    f"Split '{split}' directory not found: {resolved_split}"
                )
            labels_dir = _derive_labels_dir(resolved_split, base_dir, split)
            for img_p in sorted(resolved_split.iterdir()):
                if img_p.is_file() and img_p.suffix.lower() in IMAGE_EXTENSIONS:
                    image_label_pairs.append((img_p, labels_dir / f"{img_p.stem}.txt"))
    else:
        images_dir = target / "images" / split
        labels_dir = target / "labels" / split
        if not images_dir.is_dir():
            raise FileNotFoundError(
                f"Split '{split}' images directory not found: {images_dir}"
            )
        for img_p in sorted(images_dir.iterdir()):
            if img_p.is_file() and img_p.suffix.lower() in IMAGE_EXTENSIONS:
                image_label_pairs.append((img_p, labels_dir / f"{img_p.stem}.txt"))

    samples: list[SampleRecord] = []
    for img_p, lbl_p in sorted(image_label_pairs, key=lambda pair: pair[0].name):
        with Image.open(img_p) as im:
            transposed = ImageOps.exif_transpose(im)
            w, h = transposed.size
        gt_boxes = _parse_yolo_label_file(lbl_p, width=w, height=h)
        samples.append((img_p.stem, img_p, gt_boxes, w, h))

    return samples


_EXTRA_SOURCE_PREFIXES: tuple[str, ...] = (
    "bdd100k_hf",
    "plastopol",
)


def _resolve_source_prefix(img_id: str, img_path: Path) -> str:
    """Resolve canonical source prefix from img_id, falling back to filename stem prefix."""
    for candidate in (img_id, img_path.stem):
        if not candidate:
            continue
        src = extract_source_from_stem(candidate)
        if src != "other":
            return src
        for prefix in _EXTRA_SOURCE_PREFIXES:
            if candidate == prefix or candidate.startswith(prefix + "_"):
                return prefix

    stem = img_id or img_path.stem
    if not stem:
        return "other"
    head = re.split(r"__|_[0-9]", stem, maxsplit=1)[0]
    if head and head != stem:
        return head
    if "_" in stem:
        return stem.rsplit("_", 1)[0]
    return stem


def sample_stratified_by_source(
    samples: list[SampleRecord],
    max_images: int,
    seed: int = 42,
) -> list[SampleRecord]:
    """Deterministically select up to max_images samples round-robin across sorted source prefixes."""
    if max_images <= 0:
        return []
    if max_images >= len(samples):
        return list(samples)

    grouped: dict[str, list[SampleRecord]] = {}
    for sample in samples:
        src = _resolve_source_prefix(sample[0], sample[1])
        grouped.setdefault(src, []).append(sample)

    rng = random.Random(seed)
    sorted_keys = sorted(grouped.keys())
    for key in sorted_keys:
        rng.shuffle(grouped[key])

    selected: list[SampleRecord] = []
    idx = 0
    while len(selected) < max_images:
        added_this_round = False
        for key in sorted_keys:
            bucket = grouped[key]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added_this_round = True
                if len(selected) >= max_images:
                    break
        if not added_this_round:
            break
        idx += 1
    return selected


def compute_hard_negative_fppi(
    gt_by_img: dict[str, list[GTBox]],
    preds_by_img: dict[str, list[PredBox]],
    target_cls: int = 2,
    conf_thresh: float = 0.25,
) -> dict[str, Any]:
    """Compute false positives per image (FPPI) across images with zero GT of target_cls."""
    all_img_ids = sorted(set(gt_by_img.keys()) | set(preds_by_img.keys()))
    zero_gt_ids = [
        img_id
        for img_id in all_img_ids
        if not any(box[0] == target_cls for box in gt_by_img.get(img_id, []))
    ]
    total_fp = sum(
        1
        for img_id in zero_gt_ids
        for det in preds_by_img.get(img_id, [])
        if det[0] == target_cls and det[5] >= conf_thresh
    )
    zero_gt_images = len(zero_gt_ids)
    fppi = total_fp / zero_gt_images if zero_gt_images > 0 else 0.0
    return {
        "zero_gt_images": zero_gt_images,
        "total_fp": total_fp,
        "fppi": fppi,
    }


def _to_python_list(values: Any) -> list[Any]:
    """Convert torch tensors, numpy arrays, or sequences to plain Python lists."""
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        return list(values.tolist())
    return list(values)


def _extract_predictions(result: Any) -> list[PredBox]:
    """Extract PredBox tuples from a YOLO Results object or compatible mock."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxy_list = _to_python_list(boxes.xyxy)
    conf_list = _to_python_list(boxes.conf)
    cls_list = _to_python_list(boxes.cls)

    preds: list[PredBox] = []
    for (x1, y1, x2, y2), conf_val, cls_val in zip(xyxy_list, conf_list, cls_list):
        if x2 > x1 and y2 > y1:
            preds.append(
                (int(cls_val), float(x1), float(y1), float(x2), float(y2), float(conf_val))
            )
    return preds


def _predict_batch_compat(
    model: Any,
    batch_imgs: list[Image.Image],
    *,
    imgsz: int,
    conf: float,
    device: str,
) -> list[list[PredBox]]:
    from scripts.detectors.base import BaseDetector

    if isinstance(model, BaseDetector):
        return model.predict_batch(batch_imgs, imgsz=imgsz, conf=conf, iou=None)
    batch_results = model.predict(
        batch_imgs,
        imgsz=imgsz,
        conf=conf,
        device=device,
        verbose=False,
    )
    return [_extract_predictions(res) for res in batch_results]


def evaluate_profile(
    model: Any,
    samples: list[SampleRecord],
    profile: str,
    imgsz: int = 640,
    conf: float = 0.001,
    eval_conf: float = 0.25,
    device: str = "mps",
    seed: int = 42,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Run model evaluation over samples under one degradation profile and summarize metrics."""
    if profile not in DEGRADATION_PROFILES:
        raise ValueError(
            f"Unknown degradation profile {profile!r}. Expected one of {DEGRADATION_PROFILES}."
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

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
        for offset, (_img_id, img_path, _gt, _w, _h) in enumerate(batch):
            with Image.open(img_path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            degraded = apply_degradation_profile(
                rgb,
                profile=profile,
                seed=seed + start + offset,
            )
            batch_imgs.append(degraded)

        batch_preds = _predict_batch_compat(
            model=model,
            batch_imgs=batch_imgs,
            imgsz=imgsz,
            conf=conf,
            device=device,
        )
        for (img_id, _p, _gt, _w, _h), preds in zip(batch, batch_preds):
            preds_by_img[img_id] = preds

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ap_metrics = match_detections_for_ap(
        gt_by_img, preds_by_img, iou_thresh=0.50, conf_thresh=conf
    )
    op_metrics = match_detections_for_ap(
        gt_by_img, preds_by_img, iou_thresh=0.50, conf_thresh=eval_conf
    )

    per_class: dict[str, dict[str, float]] = {}
    for cid in sorted(CLASS_NAMES):
        cname = CLASS_NAMES[cid]
        per_class[cname] = {
            "AP50": float(ap_metrics[cid]["ap50"]),
            "precision": float(op_metrics[cid]["precision"]),
            "recall": float(op_metrics[cid]["recall"]),
            "f1": float(op_metrics[cid]["f1"]),
            "tp": float(op_metrics[cid]["tp"]),
            "fp": float(op_metrics[cid]["fp"]),
            "fn": float(op_metrics[cid]["fn"]),
        }

    mAP50_all = sum(per_class[CLASS_NAMES[cid]]["AP50"] for cid in sorted(CLASS_NAMES)) / len(
        CLASS_NAMES
    )
    size_breakdown = evaluate_size_breakdown_for_class(
        gt_by_img,
        preds_by_img,
        target_cls=2,
        ref_dim=640,
        img_sizes=img_sizes,
        conf_thresh=eval_conf,
        iou_thresh=0.50,
    )
    hard_neg_stats = compute_hard_negative_fppi(
        gt_by_img,
        preds_by_img,
        target_cls=2,
        conf_thresh=eval_conf,
    )

    return {
        "profile": profile,
        "num_images": len(samples),
        "per_class": per_class,
        "mAP50_all": float(mAP50_all),
        "litter_small_recall": float(size_breakdown["small"]["recall"]),
        "hard_neg_fppi": float(hard_neg_stats["fppi"]),
        "hard_neg_stats": hard_neg_stats,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def format_markdown_report(results: dict[str, Any]) -> str:
    """Format multi-profile stress evaluation results into a Markdown scorecard table."""
    profiles_map = results.get("profiles", results)
    lines: list[str] = ["# Quality Stress Evaluation Report", ""]

    if "model" in results:
        lines.append(f"- **Model:** `{results['model']}`")
    if "data" in results:
        lines.append(f"- **Dataset:** `{results['data']}` (split: `{results.get('split', 'test')}`)")
    if "eval_conf" in results:
        lines.append(
            f"- **Config:** `imgsz={results.get('imgsz', 640)}`, "
            f"`conf={results.get('conf', 0.001)}`, `eval_conf={results['eval_conf']}`"
        )
    if len(lines) > 2:
        lines.append("")

    lines.extend(
        [
            "| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for profile, entry in profiles_map.items():
        if not isinstance(entry, dict) or "per_class" not in entry:
            continue
        pc = entry["per_class"]
        p_ap = pc.get("person", {}).get("AP50", 0.0)
        v_ap = pc.get("vehicle", {}).get("AP50", 0.0)
        l_cls = pc.get("litter", {})
        lines.append(
            f"| {profile} | {int(entry.get('num_images', 0))} | "
            f"{entry.get('mAP50_all', 0.0):.3f} | {p_ap:.3f} | {v_ap:.3f} | "
            f"{l_cls.get('AP50', 0.0):.3f} | {l_cls.get('precision', 0.0):.3f} | "
            f"{l_cls.get('recall', 0.0):.3f} | {l_cls.get('f1', 0.0):.3f} | "
            f"{entry.get('litter_small_recall', 0.0):.3f} | "
            f"{entry.get('hard_neg_fppi', 0.0):.3f} | {entry.get('elapsed_ms', 0.0):.1f} |"
        )

    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for quality stress evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a YOLO detector across deterministic quality-degradation profiles."
    )
    parser.add_argument("--model", required=True, help="Path to trained weights or model variant.")
    parser.add_argument(
        "--backend",
        default="auto",
        help="Detector backend (auto, ultralytics, onnx, rfdetr, or custom registered).",
    )
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="YOLO dataset YAML path or dataset root directory.",
    )
    parser.add_argument("--split", default="test", help="Dataset split name (default: test).")
    parser.add_argument(
        "--profiles",
        default=",".join(DEGRADATION_PROFILES),
        help="Comma-separated degradation profiles.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--conf", type=float, default=0.001, help="Predict confidence threshold.")
    parser.add_argument(
        "--eval-conf",
        type=float,
        default=0.25,
        help="Operating point confidence threshold for P/R/F1/small-recall/FPPI.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional deterministic cap on number of images evaluated.",
    )
    parser.add_argument("--device", default="mps", help="Inference device (default: mps).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for predict.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional Markdown output path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    for p in profiles:
        if p not in DEGRADATION_PROFILES:
            raise ValueError(
                f"Unknown profile {p!r}. Expected one of {DEGRADATION_PROFILES}."
            )

    samples = load_yolo_test_split(args.data, split=args.split)
    if args.max_images is not None:
        samples = sample_stratified_by_source(
            samples,
            max_images=args.max_images,
            seed=args.seed,
        )

    from scripts.detectors import create_detector

    model = create_detector(args.model, backend=args.backend, device=args.device)

    profile_results: dict[str, Any] = {}
    for profile in profiles:
        profile_results[profile] = evaluate_profile(
            model=model,
            samples=samples,
            profile=profile,
            imgsz=args.imgsz,
            conf=args.conf,
            eval_conf=args.eval_conf,
            device=args.device,
            seed=args.seed,
            batch_size=args.batch_size,
        )

    report: dict[str, Any] = {
        "model": str(args.model),
        "data": str(args.data),
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "eval_conf": args.eval_conf,
        "device": args.device,
        "seed": args.seed,
        "num_images": len(samples),
        "profiles": profile_results,
    }

    md_text = format_markdown_report(report)
    print(md_text)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
