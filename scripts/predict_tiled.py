"""Tiled + global-context YOLO inference CLI for small-object edge detection."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    from scripts.eval_inference_tuning import (
        CLASS_NAMES,
        BoxXYXY,
        PredBox,
        compute_iou_xyxy,
        generate_tiles,
        map_tile_boxes_to_global,
    )
except ModuleNotFoundError:
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from scripts.eval_inference_tuning import (
        CLASS_NAMES,
        BoxXYXY,
        PredBox,
        compute_iou_xyxy,
        generate_tiles,
        map_tile_boxes_to_global,
    )

_GRID_RE = re.compile(r"^\s*([+-]?\d+)\s*[xX]\s*([+-]?\d+)\s*$")
_PREDICT_CHUNK_SIZE = 8
_TILE_INTERNAL_IOU = 0.70

CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (34, 197, 94),   # person - green
    1: (59, 130, 246),  # vehicle - blue
    2: (239, 68, 68),   # litter - red
}
DEFAULT_CLASS_COLOR: tuple[int, int, int] = (234, 179, 8)


def parse_grid(grid_str: str) -> tuple[int, int]:
    """Parse a '<cols>x<rows>' string (case-insensitive) into (cols, rows) >= (1, 1)."""
    if not isinstance(grid_str, str):
        raise ValueError(f"Invalid grid specification: {grid_str!r}")
    match = _GRID_RE.match(grid_str)
    if match is None:
        raise ValueError(f"Invalid grid format {grid_str!r}; expected '<cols>x<rows>' (e.g. '3x3').")
    cols = int(match.group(1))
    rows = int(match.group(2))
    if cols < 1 or rows < 1:
        raise ValueError(f"Grid dimensions must be >= 1, got {cols}x{rows}.")
    return cols, rows


def compute_ios_xyxy(box_a: BoxXYXY, box_b: BoxXYXY) -> float:
    """Compute intersection-over-smaller-area (IoS) for two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    aw = ax2 - ax1
    ah = ay2 - ay1
    bw = bx2 - bx1
    bh = by2 - by1
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0

    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0.0 or ih <= 0.0:
        return 0.0

    min_area = min(aw * ah, bw * bh)
    if min_area <= 0.0:
        return 0.0
    return (iw * ih) / min_area


def merge_tile_detections(
    dets: list[PredBox],
    iou_thresh: float = 0.45,
    ios_thresh: float = 0.75,
) -> list[PredBox]:
    """Per-class greedy suppression dropping lower-conf same-class overlaps via IoU or IoS."""
    if not dets:
        return []

    by_class: dict[int, list[PredBox]] = {}
    for det in dets:
        cls_id, x1, y1, x2, y2, _conf = det
        if x2 <= x1 or y2 <= y1:
            continue
        by_class.setdefault(cls_id, []).append(det)

    kept_all: list[PredBox] = []
    for cls_id in sorted(by_class):
        candidates = sorted(by_class[cls_id], key=lambda d: d[5], reverse=True)
        kept_cls: list[PredBox] = []
        for cand in candidates:
            c_box: BoxXYXY = (cand[1], cand[2], cand[3], cand[4])
            suppressed = False
            for kept in kept_cls:
                k_box: BoxXYXY = (kept[1], kept[2], kept[3], kept[4])
                if (
                    compute_iou_xyxy(k_box, c_box) >= iou_thresh
                    or compute_ios_xyxy(k_box, c_box) >= ios_thresh
                ):
                    suppressed = True
                    break
            if not suppressed:
                kept_cls.append(cand)
        kept_all.extend(kept_cls)

    kept_all.sort(key=lambda d: d[5], reverse=True)
    return kept_all


def build_tile_list(
    width: int,
    height: int,
    grid: tuple[int, int] = (3, 3),
    overlap: float = 0.20,
    include_global: bool = True,
) -> list[tuple[int, int, int, int]]:
    """Build the ordered list of (x1, y1, x2, y2) crop boxes for tiled + optional global inference."""
    if width <= 0 or height <= 0:
        return []
    cols, rows = grid
    if cols < 1 or rows < 1:
        raise ValueError(f"Grid dimensions must be >= 1, got {grid!r}.")

    tiles: list[tuple[int, int, int, int]] = []
    if grid != (1, 1) or not include_global:
        tiles.extend(generate_tiles(width, height, grid=grid, overlap=overlap))
    if include_global:
        # When grid == (1, 1), only run a single global pass (never duplicate it).
        tiles.append((0, 0, width, height))
    return tiles


def _tensor_or_seq_to_list(values: Any) -> list[Any]:
    """Convert a PyTorch tensor, NumPy array, or sequence into a Python list."""
    if values is None:
        return []
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        return list(values.tolist())
    return list(values)


def _extract_result_boxes(result: Any) -> list[PredBox]:
    """Safely extract (cls_id, x1, y1, x2, y2, conf) tuples from a model prediction result."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    xyxy_list = _tensor_or_seq_to_list(getattr(boxes, "xyxy", None))
    cls_list = _tensor_or_seq_to_list(getattr(boxes, "cls", None))
    conf_list = _tensor_or_seq_to_list(getattr(boxes, "conf", None))
    if not xyxy_list or not cls_list or not conf_list:
        return []

    preds: list[PredBox] = []
    for box_coords, cls_val, conf_val in zip(xyxy_list, cls_list, conf_list):
        x1, y1, x2, y2 = (float(box_coords[0]), float(box_coords[1]), float(box_coords[2]), float(box_coords[3]))
        if x2 <= x1 or y2 <= y1:
            continue
        preds.append((int(cls_val), x1, y1, x2, y2, float(conf_val)))
    return preds


def _predict_tiles_compat(
    model: Any,
    chunk_crops: list[Image.Image],
    *,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
) -> list[list[PredBox]]:
    from scripts.detectors.base import BaseDetector

    if isinstance(model, BaseDetector):
        return model.predict_batch(chunk_crops, imgsz=imgsz, conf=conf, iou=iou)
    results = model.predict(
        chunk_crops,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        verbose=False,
    )
    return [_extract_result_boxes(res) for res in results]


def run_tiled_predict(
    model: Any,
    image: Image.Image,
    grid: tuple[int, int] = (3, 3),
    overlap: float = 0.20,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.45,
    ios_thresh: float = 0.75,
    include_global: bool = True,
    device: str = "mps",
) -> list[PredBox]:
    """Run batched tiled (+ optional global) YOLO inference and merge overlapping detections."""
    width, height = image.size
    tiles = build_tile_list(
        width,
        height,
        grid=grid,
        overlap=overlap,
        include_global=include_global,
    )
    if not tiles:
        return []

    rgb_image = image if image.mode == "RGB" else image.convert("RGB")
    crops = [rgb_image.crop(tile) for tile in tiles]

    all_dets: list[PredBox] = []
    for start in range(0, len(crops), _PREDICT_CHUNK_SIZE):
        chunk_crops = crops[start : start + _PREDICT_CHUNK_SIZE]
        chunk_tiles = tiles[start : start + _PREDICT_CHUNK_SIZE]
        batch_preds = _predict_tiles_compat(
            model=model,
            chunk_crops=chunk_crops,
            imgsz=imgsz,
            conf=conf,
            iou=_TILE_INTERNAL_IOU,
            device=device,
        )
        for tile, local_preds in zip(chunk_tiles, batch_preds):
            if local_preds:
                all_dets.extend(map_tile_boxes_to_global(local_preds, tile, width, height))

    return merge_tile_detections(all_dets, iou_thresh=iou, ios_thresh=ios_thresh)


def _load_compact_font(font_size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a compact Pillow default font with fallback for older Pillow versions."""
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def draw_detections(
    image: Image.Image,
    dets: list[PredBox],
    class_names: dict[int, str] = CLASS_NAMES,
) -> Image.Image:
    """Return an annotated RGB copy of `image` with crisp boxes and compact label tags."""
    canvas = image.convert("RGB").copy()
    width, height = canvas.size
    if width <= 0 or height <= 0 or not dets:
        return canvas

    min_dim = min(width, height)
    line_width = max(2, int(round(min_dim / 450)))
    font_size = max(10, min(18, int(round(min_dim / 70))))
    font = _load_compact_font(font_size)
    draw = ImageDraw.Draw(canvas)

    pad_x = 3
    pad_y = 2

    for cls_id, x1, y1, x2, y2, conf in dets:
        bx1 = max(0.0, min(float(width), x1))
        by1 = max(0.0, min(float(height), y1))
        bx2 = max(0.0, min(float(width), x2))
        by2 = max(0.0, min(float(height), y2))
        if bx2 <= bx1 or by2 <= by1:
            continue

        color = CLASS_COLORS.get(cls_id, DEFAULT_CLASS_COLOR)
        draw.rectangle([bx1, by1, bx2, by2], outline=color, width=line_width)

        cls_name = class_names.get(cls_id, f"class_{cls_id}")
        label = f"{cls_name} {conf:.2f}"
        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_w = max(1, text_bbox[2] - text_bbox[0])
        text_h = max(1, text_bbox[3] - text_bbox[1])
        tag_w = text_w + 2 * pad_x
        tag_h = text_h + 2 * pad_y

        tag_x1 = max(0, min(int(round(bx1)), max(0, width - tag_w)))
        tag_x2 = min(width, tag_x1 + tag_w)

        top_edge = int(round(by1))
        if top_edge >= tag_h:
            tag_y2 = top_edge
            tag_y1 = tag_y2 - tag_h
        else:
            tag_y1 = max(0, min(top_edge, max(0, height - tag_h)))
            tag_y2 = min(height, tag_y1 + tag_h)

        draw.rectangle([tag_x1, tag_y1, tag_x2, tag_y2], fill=color)
        # Keep dark text on the bright yellow fallback for contrast, white on primary colors.
        text_color = (0, 0, 0) if color == DEFAULT_CLASS_COLOR else (255, 255, 255)
        draw.text(
            (tag_x1 + pad_x - text_bbox[0], tag_y1 + pad_y - text_bbox[1]),
            label,
            fill=text_color,
            font=font,
        )

    return canvas


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for tiled inference."""
    parser = argparse.ArgumentParser(
        description="Run tiled + global-context YOLO inference on an image."
    )
    parser.add_argument("--model", required=True, help="Path to model weights or variant identifier.")
    parser.add_argument(
        "--backend",
        default="auto",
        help="Detector backend (auto, ultralytics, onnx, rfdetr, or custom registered).",
    )
    parser.add_argument("--source", required=True, help="Path to input image.")
    parser.add_argument("--output", default=None, help="Optional path for annotated output image.")
    parser.add_argument("--json-out", default=None, help="Optional path for JSON detections report.")
    parser.add_argument("--grid", default="3x3", help="Tile grid '<cols>x<rows>' (default: 3x3).")
    parser.add_argument("--overlap", type=float, default=0.20, help="Tile overlap fraction (default: 0.20).")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size per tile (default: 640).")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25).")
    parser.add_argument("--iou", type=float, default=0.45, help="Merge IoU threshold (default: 0.45).")
    parser.add_argument("--ios-thresh", type=float, default=0.75, help="Merge IoS threshold (default: 0.75).")
    parser.add_argument("--device", default="mps", help="Ultralytics inference device (default: mps).")
    parser.add_argument(
        "--no-global",
        action="store_true",
        help="Disable the full-frame global pass when running tiled inference.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for tiled YOLO prediction."""
    args = _build_arg_parser().parse_args(argv)
    grid = parse_grid(args.grid)
    include_global = not args.no_global

    source_path = Path(args.source)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source image not found: {source_path}")

    with Image.open(source_path) as raw_img:
        image = ImageOps.exif_transpose(raw_img).convert("RGB")

    width, height = image.size
    tile_count = len(
        build_tile_list(
            width,
            height,
            grid=grid,
            overlap=args.overlap,
            include_global=include_global,
        )
    )

    from scripts.detectors import create_detector  # Lazy import keeps pure helper tests light.

    model = create_detector(args.model, backend=args.backend, device=args.device)
    t0 = time.perf_counter()
    dets = run_tiled_predict(
        model=model,
        image=image,
        grid=grid,
        overlap=args.overlap,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        ios_thresh=args.ios_thresh,
        include_global=include_global,
        device=args.device,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    counts_counter = Counter(CLASS_NAMES.get(d[0], f"class_{d[0]}") for d in dets)
    counts_by_class: dict[str, int] = {name: counts_counter.get(name, 0) for name in CLASS_NAMES.values()}
    for name, count in sorted(counts_counter.items()):
        if name not in counts_by_class:
            counts_by_class[name] = count

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        annotated = draw_detections(image, dets)
        annotated.save(out_path)

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source": str(source_path),
            "model": str(args.model),
            "image_size": {"width": width, "height": height},
            "config": {
                "grid": f"{grid[0]}x{grid[1]}",
                "overlap": args.overlap,
                "imgsz": args.imgsz,
                "conf": args.conf,
                "iou": args.iou,
                "ios_thresh": args.ios_thresh,
                "include_global": include_global,
                "device": args.device,
            },
            "tile_count": tile_count,
            "elapsed_ms": round(elapsed_ms, 2),
            "counts_by_class": counts_by_class,
            "detections": [
                {
                    "class_id": cls_id,
                    "class_name": CLASS_NAMES.get(cls_id, f"class_{cls_id}"),
                    "conf": round(conf, 4),
                    "xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "width": round(x2 - x1, 2),
                    "height": round(y2 - y1, 2),
                }
                for cls_id, x1, y1, x2, y2, conf in dets
            ],
        }
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    counts_summary = ", ".join(f"{k}={v}" for k, v in counts_by_class.items())
    print(
        f"Image: {width}x{height} | grid={grid[0]}x{grid[1]} overlap={args.overlap:.2f} "
        f"imgsz={args.imgsz} conf={args.conf:.2f} | passes={tile_count} | "
        f"time={elapsed_ms:.1f}ms | detections={len(dets)} ({counts_summary})"
    )
    for idx, (cls_id, x1, y1, x2, y2, conf) in enumerate(dets, start=1):
        cls_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
        bw = x2 - x1
        bh = y2 - y1
        print(
            f"  [{idx}] {cls_name} conf={conf:.3f} "
            f"xyxy=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}) size={bw:.1f}x{bh:.1f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
