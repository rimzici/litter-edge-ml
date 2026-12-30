"""Prepare source-stratified, degradation-augmented INT8 calibration set and edge compile scripts."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import random
import stat
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_inference_tuning import IMAGE_EXTENSIONS
from scripts.eval_quality_stress import (
    _resolve_source_prefix,
    apply_degradation_profile,
)

DEFAULT_DATASET_DIR = Path("/Volumes/T7/hobbies/litter-edge-ml/data/datasets/v4")
DEFAULT_OUTPUT_DIR = Path("/Volumes/T7/hobbies/litter-edge-ml/exports/int8_calib_v6_600")
DEGRADED_PROFILES: tuple[str, ...] = (
    "compressed_480p",
    "motion_blur",
    "low_light_ir",
    "combined_worst",
)


def _list_split_images(dataset_dir: Path, split: str) -> list[Path]:
    """Return sorted image paths under <dataset_dir>/images/<split> if present."""
    split_dir = dataset_dir / "images" / split
    if not split_dir.is_dir():
        return []
    return sorted(
        p
        for p in split_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _stratify_paths(
    paths: list[Path],
    target_count: int,
    seed: int,
) -> list[Path]:
    """Select up to target_count paths round-robin across sorted source prefixes."""
    if target_count <= 0 or not paths:
        return []
    if target_count >= len(paths):
        return list(paths)

    grouped: dict[str, list[Path]] = {}
    for p in paths:
        src = _resolve_source_prefix(p.stem, p)
        grouped.setdefault(src, []).append(p)

    rng = random.Random(seed)
    sorted_keys = sorted(grouped.keys())
    for key in sorted_keys:
        rng.shuffle(grouped[key])

    selected: list[Path] = []
    idx = 0
    while len(selected) < target_count:
        added = False
        for key in sorted_keys:
            bucket = grouped[key]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added = True
                if len(selected) >= target_count:
                    break
        if not added:
            break
        idx += 1
    return selected


def select_calibration_images(
    dataset_dir: Path,
    num_images: int,
    seed: int = 42,
) -> list[tuple[str, Path]]:
    """Select source-stratified (split, path) pairs, preferring 'val' then 'train'."""
    if num_images <= 0:
        return []

    val_paths = _list_split_images(dataset_dir, "val")
    train_paths = _list_split_images(dataset_dir, "train")
    if not val_paths and not train_paths:
        raise FileNotFoundError(
            f"No images found under {dataset_dir / 'images' / 'val'} or 'train'."
        )

    chosen: list[tuple[str, Path]] = []
    if val_paths:
        picked_val = _stratify_paths(val_paths, min(num_images, len(val_paths)), seed=seed)
        chosen.extend(("val", p) for p in picked_val)

    remaining = num_images - len(chosen)
    if remaining > 0 and train_paths:
        picked_train = _stratify_paths(
            train_paths,
            min(remaining, len(train_paths)),
            seed=seed + 1,
        )
        chosen.extend(("train", p) for p in picked_train)

    return chosen


def _write_executable_script(path: Path, content: str) -> None:
    """Write shell script and mark it executable (0755)."""
    path.write_text(content, encoding="utf-8")
    mode = os.stat(path).st_mode
    os.chmod(path, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def generate_compile_scripts(
    exports_dir: Path,
    calib_dir: Path,
    imgsz: int,
) -> tuple[Path, Path]:
    """Generate executable Jetson TensorRT and Hailo DFC compilation template scripts."""
    exports_dir.mkdir(parents=True, exist_ok=True)
    jetson_sh = exports_dir / "compile_jetson_trt.sh"
    hailo_sh = exports_dir / "compile_hailo_hef.sh"

    jetson_content = f"""#!/usr/bin/env bash
set -euo pipefail

# Jetson Orin Nano TensorRT FP16 + INT8 compilation template
ONNX_PATH="${{1:-{exports_dir}/best.onnx}}"
IMGSZ="${{IMGSZ:-{imgsz}}}"
CALIB_DIR="${{CALIB_DIR:-{calib_dir}}}"
OUT_DIR="${{OUT_DIR:-{exports_dir}}}"
MODEL_NAME="${{MODEL_NAME:-$(basename "$ONNX_PATH" .onnx)_${{IMGSZ}}}}"

echo "[1/2] Building FP16 TensorRT engine ($MODEL_NAME)..."
trtexec \\
  --onnx="$ONNX_PATH" \\
  --saveEngine="$OUT_DIR/${{MODEL_NAME}}_fp16.engine" \\
  --fp16 \\
  --shapes="images:1x3x${{IMGSZ}}x${{IMGSZ}}" \\
  --memPoolSize=workspace:2048MiB

echo "[2/2] Building INT8 TensorRT engine (with FP16 fallback)..."
# Note: Generate/supply an INT8 calibration cache via TensorRT IInt8EntropyCalibrator2
# pointing to the JPEG calibration images in: $CALIB_DIR
trtexec \\
  --onnx="$ONNX_PATH" \\
  --saveEngine="$OUT_DIR/${{MODEL_NAME}}_int8.engine" \\
  --int8 \\
  --fp16 \\
  --calib="$OUT_DIR/int8_calib_${{IMGSZ}}.cache" \\
  --shapes="images:1x3x${{IMGSZ}}x${{IMGSZ}}" \\
  --memPoolSize=workspace:2048MiB
"""

    hailo_content = f"""#!/usr/bin/env bash
set -euo pipefail

# Raspberry Pi 5 + Hailo AI HAT+ (Hailo-8 / Hailo-8L) DFC compilation template
ONNX_PATH="${{1:-{exports_dir}/best.onnx}}"
HW_ARCH="${{HW_ARCH:-hailo8l}}"   # Use 'hailo8' for 26 TOPS AI HAT+ or 'hailo8l' for 13 TOPS
IMGSZ="${{IMGSZ:-{imgsz}}}"
CALIB_DIR="${{CALIB_DIR:-{calib_dir}}}"
OUT_DIR="${{OUT_DIR:-{exports_dir}}}"
MODEL_NAME="${{MODEL_NAME:-$(basename "$ONNX_PATH" .onnx)_${{IMGSZ}}}}"

echo "[1/3] Parsing ONNX to Hailo HAR ($HW_ARCH)..."
hailo parser onnx "$ONNX_PATH" \\
  --hw-arch "$HW_ARCH" \\
  --net-name "$MODEL_NAME" \\
  --tensor-shapes "images=[1,3,${{IMGSZ}},${{IMGSZ}}]" \\
  --output-har-path "$OUT_DIR/${{MODEL_NAME}}.har"

echo "[2/3] Optimizing & quantizing INT8 model with calibration set ($CALIB_DIR)..."
hailo optimize "$OUT_DIR/${{MODEL_NAME}}.har" \\
  --hw-arch "$HW_ARCH" \\
  --calib-set-path "$CALIB_DIR" \\
  --output-har-path "$OUT_DIR/${{MODEL_NAME}}_quantized.har"

echo "[3/3] Compiling HEF binary..."
hailo compiler "$OUT_DIR/${{MODEL_NAME}}_quantized.har" \\
  --hw-arch "$HW_ARCH" \\
  --output-dir "$OUT_DIR"
"""

    _write_executable_script(jetson_sh, jetson_content)
    _write_executable_script(hailo_sh, hailo_content)
    return jetson_sh, hailo_sh


def prepare_calibration_dataset(
    dataset_dir: Path,
    output_dir: Path,
    num_images: int = 600,
    degraded_frac: float = 0.20,
    imgsz: int = 960,
    seed: int = 42,
) -> dict[str, Any]:
    """Create clean + degraded RGB JPEG calibration dataset, manifest JSON, and compile scripts."""
    if not 0.0 <= degraded_frac <= 1.0:
        raise ValueError(f"degraded_frac must be in [0.0, 1.0], got {degraded_frac}")

    selected = select_calibration_images(dataset_dir, num_images=num_images, seed=seed)
    n_total = len(selected)
    n_degraded = min(n_total, max(0, int(round(n_total * degraded_frac))))

    rng = random.Random(seed)
    indices = list(range(n_total))
    rng.shuffle(indices)
    degraded_indices = indices[:n_degraded]

    profile_by_idx: dict[int, str] = {i: "clean" for i in range(n_total)}
    for rank, idx in enumerate(degraded_indices):
        profile_by_idx[idx] = DEGRADED_PROFILES[rank % len(DEGRADED_PROFILES)]

    output_dir.mkdir(parents=True, exist_ok=True)

    source_counts: Counter[str] = Counter()
    profile_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    items: list[dict[str, Any]] = []

    for idx, (split_name, img_path) in enumerate(selected):
        profile = profile_by_idx[idx]
        source = _resolve_source_prefix(img_path.stem, img_path)

        with Image.open(img_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        processed = apply_degradation_profile(rgb, profile=profile, seed=seed + idx)

        out_name = f"{idx:04d}_{split_name}_{img_path.stem}.jpg"
        out_path = output_dir / out_name
        processed.save(out_path, format="JPEG", quality=92)

        source_counts[source] += 1
        profile_counts[profile] += 1
        split_counts[split_name] += 1
        items.append(
            {
                "filename": out_name,
                "source": source,
                "split": split_name,
                "profile": profile,
                "original_path": str(img_path),
            }
        )

    jetson_sh, hailo_sh = generate_compile_scripts(
        exports_dir=output_dir.parent,
        calib_dir=output_dir,
        imgsz=imgsz,
    )

    manifest: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "total_images": n_total,
        "clean_count": int(profile_counts.get("clean", 0)),
        "degraded_count": n_total - int(profile_counts.get("clean", 0)),
        "degraded_frac": float(degraded_frac),
        "imgsz": int(imgsz),
        "seed": int(seed),
        "source_counts": dict(sorted(source_counts.items())),
        "profile_counts": dict(sorted(profile_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "compile_scripts": {
            "jetson_trt": str(jetson_sh),
            "hailo_hef": str(hailo_sh),
        },
        "items": items,
    }

    manifest_path = output_dir / "calibration_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for edge INT8 calibration preparation."""
    parser = argparse.ArgumentParser(
        description="Prepare source-stratified INT8 calibration images and Jetson/Hailo scripts."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="YOLO dataset root directory containing images/val and images/train.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for calibration JPEGs and calibration_manifest.json.",
    )
    parser.add_argument("--num-images", type=int, default=600, help="Target calibration image count.")
    parser.add_argument(
        "--degraded-frac",
        type=float,
        default=0.20,
        help="Fraction of calibration images to degrade (default: 0.20).",
    )
    parser.add_argument("--imgsz", type=int, default=960, help="Target model input size.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    manifest = prepare_calibration_dataset(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        num_images=args.num_images,
        degraded_frac=args.degraded_frac,
        imgsz=args.imgsz,
        seed=args.seed,
    )
    summary = {
        k: v
        for k, v in manifest.items()
        if k != "items"
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
