"""Zero-copy YOLO-to-COCO dataset bridge supporting standard COCO and Roboflow/RF-DETR layouts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
VALID_LAYOUTS: tuple[str, ...] = ("coco", "roboflow")


def load_dataset_yaml(yaml_path: Path) -> tuple[Path, dict[str, Path], dict[int, str]]:
    """Parse a YOLO dataset YAML into ``(root_dir, split_image_dirs, class_names)``."""
    yaml_path = Path(yaml_path)
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping in dataset YAML: {yaml_path}")

    raw_root = payload.get("path")
    root_dir = Path(str(raw_root)) if raw_root else yaml_path.parent
    if not root_dir.is_absolute():
        root_dir = (yaml_path.parent / root_dir).resolve()

    split_dirs: dict[str, Path] = {}
    for split in ("train", "val", "test"):
        rel = payload.get(split)
        if not rel:
            continue
        sp = Path(str(rel))
        split_dirs[split] = sp if sp.is_absolute() else (root_dir / sp)

    raw_names = payload.get("names", {})
    class_names: dict[int, str] = {}
    if isinstance(raw_names, list):
        class_names = {idx: str(name) for idx, name in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        class_names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        raise ValueError(f"Unsupported 'names' field in {yaml_path}: {type(raw_names).__name__}")

    return root_dir, split_dirs, class_names


def yolo_box_to_coco_xywh(
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float] | None:
    """Convert normalized YOLO ``(cx, cy, w, h)`` to clipped COCO ``(x, y, w, h)`` pixels."""
    if img_w <= 0 or img_h <= 0 or bw <= 0.0 or bh <= 0.0:
        return None
    x1 = (cx - bw * 0.5) * img_w
    y1 = (cy - bh * 0.5) * img_h
    x2 = (cx + bw * 0.5) * img_w
    y2 = (cy + bh * 0.5) * img_h

    cx1 = max(0.0, min(float(img_w), x1))
    cy1 = max(0.0, min(float(img_h), y1))
    cx2 = max(0.0, min(float(img_w), x2))
    cy2 = max(0.0, min(float(img_h), y2))
    cw = cx2 - cx1
    ch = cy2 - cy1
    if cw <= 0.0 or ch <= 0.0:
        return None
    return (round(cx1, 3), round(cy1, 3), round(cw, 3), round(ch, 3))


def _resolve_labels_dir(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        return Path(*parts)
    return images_dir.parent / "labels" / images_dir.name


def _ensure_symlink(src: Path, dst: Path) -> None:
    src_resolved = src.resolve()
    if dst.is_symlink():
        if dst.resolve() == src_resolved:
            return
        dst.unlink()
    elif dst.exists():
        return
    os.symlink(src_resolved, dst)


def export_split_to_coco(
    images_dir: Path,
    labels_dir: Path,
    class_names: dict[int, str],
    out_json: Path,
    *,
    symlink_images_dir: Path | None = None,
    start_img_id: int = 1,
    start_ann_id: int = 1,
) -> dict[str, Any]:
    """Export one YOLO split directory into a COCO JSON file with optional zero-copy symlinks."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    if symlink_images_dir is not None:
        symlink_images_dir.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    categories = [
        {"id": int(cid), "name": cname, "supercategory": "object"}
        for cid, cname in sorted(class_names.items())
    ]

    img_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    class_counts: dict[str, int] = {cname: 0 for cname in class_names.values()}
    empty_images = 0
    skipped_boxes = 0

    img_id = int(start_img_id)
    ann_id = int(start_ann_id)

    for img_path in img_paths:
        with Image.open(img_path) as im:
            im_oriented = ImageOps.exif_transpose(im)
            w, h = im_oriented.size

        if symlink_images_dir is not None:
            _ensure_symlink(img_path, symlink_images_dir / img_path.name)

        images.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": int(w),
                "height": int(h),
            }
        )

        label_path = labels_dir / f"{img_path.stem}.txt"
        img_ann_count = 0
        if label_path.is_file():
            for raw_line in label_path.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) != 5:
                    skipped_boxes += 1
                    continue
                try:
                    cid = int(parts[0])
                    cx, cy, bw, bh = (float(x) for x in parts[1:5])
                except ValueError:
                    skipped_boxes += 1
                    continue
                if cid not in class_names:
                    skipped_boxes += 1
                    continue
                coco_box = yolo_box_to_coco_xywh(cx, cy, bw, bh, w, h)
                if coco_box is None:
                    skipped_boxes += 1
                    continue
                bx, by, box_w, box_h = coco_box
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cid,
                        "bbox": [bx, by, box_w, box_h],
                        "area": round(box_w * box_h, 3),
                        "iscrowd": 0,
                        "segmentation": [],
                    }
                )
                class_counts[class_names[cid]] = class_counts.get(class_names[cid], 0) + 1
                ann_id += 1
                img_ann_count += 1

        if img_ann_count == 0:
            empty_images += 1
        img_id += 1

    coco_payload = {
        "info": {"description": "litter-edge-ml zero-copy COCO export"},
        "licenses": [],
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }
    out_json.write_text(json.dumps(coco_payload, indent=2), encoding="utf-8")

    return {
        "json_path": str(out_json),
        "images": len(images),
        "annotations": len(annotations),
        "empty_images": empty_images,
        "skipped_boxes": skipped_boxes,
        "class_counts": class_counts,
        "next_img_id": img_id,
        "next_ann_id": ann_id,
    }


def export_yolo_to_coco(
    data_yaml: Path,
    out_dir: Path,
    *,
    layout: str = "coco",
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, Any]:
    """Export YOLO dataset splits to zero-copy COCO or Roboflow/RF-DETR layout."""
    if layout not in VALID_LAYOUTS:
        raise ValueError(f"Unknown layout {layout!r}. Expected one of {VALID_LAYOUTS}.")

    _root_dir, split_dirs, class_names = load_dataset_yaml(data_yaml)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "data_yaml": str(data_yaml),
        "out_dir": str(out_dir),
        "layout": layout,
        "splits": {},
    }

    next_img_id = 1
    next_ann_id = 1
    for split in splits:
        if split not in split_dirs:
            continue
        img_dir = split_dirs[split]
        lbl_dir = _resolve_labels_dir(img_dir)

        if layout == "coco":
            out_json = out_dir / "annotations" / f"instances_{split}.json"
            sym_dir = out_dir / split
        else:
            rf_split = "valid" if split == "val" else split
            sym_dir = out_dir / rf_split
            out_json = sym_dir / "_annotations.coco.json"

        stats = export_split_to_coco(
            images_dir=img_dir,
            labels_dir=lbl_dir,
            class_names=class_names,
            out_json=out_json,
            symlink_images_dir=sym_dir,
            start_img_id=next_img_id,
            start_ann_id=next_ann_id,
        )
        next_img_id = int(stats.pop("next_img_id"))
        next_ann_id = int(stats.pop("next_ann_id"))
        summary["splits"][split] = stats

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-copy YOLO-to-COCO dataset bridge (standard COCO or Roboflow/RF-DETR)."
    )
    parser.add_argument("--data", required=True, type=Path, help="Path to YOLO dataset YAML.")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory.")
    parser.add_argument(
        "--layout",
        default="coco",
        choices=VALID_LAYOUTS,
        help="Output layout: 'coco' or 'roboflow' (default: coco).",
    )
    parser.add_argument(
        "--splits",
        default="train,val,test",
        help="Comma-separated splits to export (default: train,val,test).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    summary = export_yolo_to_coco(args.data, args.out_dir, layout=args.layout, splits=splits)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
