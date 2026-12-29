"""Download permissive-license (CC BY / Public Domain / CC0) Open Images validation person/vehicle/BG frames."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import logging
from pathlib import Path
import random
import time
from typing import Any

from PIL import Image, ImageOps
import requests

logger = logging.getLogger(__name__)

META_URLS: dict[str, str] = {
    "class-descriptions-boxable.csv": (
        "https://storage.googleapis.com/openimages/2018_04/class-descriptions-boxable.csv"
    ),
    "validation-annotations-bbox.csv": (
        "https://storage.googleapis.com/openimages/2018_04/validation/validation-annotations-bbox.csv"
    ),
    "validation-images-with-rotation.csv": (
        "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv"
    ),
}
IMAGE_S3_URL = "https://s3.amazonaws.com/open-images-dataset/validation/{image_id}.jpg"

PERSON_CLASSES: frozenset[str] = frozenset({"person"})
VEHICLE_CLASSES: frozenset[str] = frozenset(
    {"car", "bus", "truck", "motorcycle", "bicycle", "van", "taxi", "ambulance"}
)
EXCLUDED_LITTER_CLASSES: frozenset[str] = frozenset(
    {
        "bottle",
        "tin can",
        "plastic bag",
        "paper towel",
        "waste container",
        "drink",
        "coffee cup",
        "mug",
        "food",
        "fast food",
        "snack",
        "box",
        "carton",
        "bowl",
        "plate",
        "cup",
        "beer",
        "wine",
        "soda",
        "coffee",
        "trash",
    }
)


def is_permissive_license(license_url: str) -> bool:
    """Return True only for CC BY (excluding NC/SA/ND), Public Domain, or CC0 license URLs."""
    u = (license_url or "").strip().lower()
    if not u:
        return False
    if "by-nc" in u or "by-sa" in u or "by-nd" in u:
        return False
    return (
        "creativecommons.org/licenses/by/" in u
        or "creativecommons.org/publicdomain/" in u
        or "creativecommons.org/choose/zero/" in u
    )


def _compute_iou_xyxy(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def greedy_nms_xyxy(
    boxes: list[tuple[int, float, float, float, float]],
    iou_thresh: float = 0.65,
) -> list[tuple[int, float, float, float, float]]:
    """Per-class greedy NMS over ``(cls_id, x1, y1, x2, y2)`` keeping larger boxes first."""
    by_cls: dict[int, list[tuple[int, float, float, float, float]]] = {}
    for item in boxes:
        by_cls.setdefault(item[0], []).append(item)

    kept: list[tuple[int, float, float, float, float]] = []
    for cid in sorted(by_cls):
        ordered = sorted(
            by_cls[cid],
            key=lambda b: (b[3] - b[1]) * (b[4] - b[2]),
            reverse=True,
        )
        cls_kept: list[tuple[int, float, float, float, float]] = []
        for cand in ordered:
            c_xyxy = (cand[1], cand[2], cand[3], cand[4])
            if any(_compute_iou_xyxy(c_xyxy, (k[1], k[2], k[3], k[4])) >= iou_thresh for k in cls_kept):
                continue
            cls_kept.append(cand)
        kept.extend(cls_kept)
    return kept


def load_class_map(csv_path: Path) -> dict[str, str]:
    """Load MID -> lowercase class name mapping from class-descriptions-boxable.csv."""
    mapping: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                mapping[row[0].strip()] = row[1].strip().lower()
    return mapping


def load_permissive_image_meta(images_csv: Path) -> dict[str, dict[str, str]]:
    """Return image_id -> metadata dict for permissive-license images only."""
    allowed: dict[str, dict[str, str]] = {}
    with images_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lic = row.get("License", "")
            if not is_permissive_license(lic):
                continue
            img_id = (row.get("ImageID") or "").strip()
            if not img_id:
                continue
            allowed[img_id] = {
                "license": lic.strip(),
                "original_url": (row.get("OriginalURL") or "").strip(),
                "author": (row.get("Author") or "").strip(),
                "rotation": (row.get("Rotation") or "0").strip(),
            }
    return allowed


def select_openimages_records(
    allowed_images: dict[str, dict[str, str]],
    class_map: dict[str, str],
    annotations_csv: Path,
    *,
    max_images: int = 2000,
    target_vehicle: int = 1000,
    target_person: int = 800,
    target_bg: int = 200,
    nms_iou: float = 0.65,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select balanced, uncontaminated permissive-license Open Images records with YOLO boxes."""
    excluded_ids: set[str] = set()
    raw_boxes_by_img: dict[str, list[tuple[int, float, float, float, float]]] = {}
    all_seen_annotated_ids: set[str] = set()

    with annotations_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = (row.get("ImageID") or "").strip()
            if img_id not in allowed_images:
                continue
            all_seen_annotated_ids.add(img_id)
            mid = (row.get("LabelName") or "").strip()
            cname = class_map.get(mid, "")
            if cname in EXCLUDED_LITTER_CLASSES:
                excluded_ids.add(img_id)
                continue

            if cname in PERSON_CLASSES:
                target_cls = 0
            elif cname in VEHICLE_CLASSES:
                target_cls = 1
            else:
                continue

            # Skip group/depiction annotations to keep clean single-object detector targets
            if str(row.get("IsGroupOf", "0")).strip() == "1":
                continue
            if str(row.get("IsDepiction", "0")).strip() == "1":
                continue

            try:
                x1 = max(0.0, min(1.0, float(row["XMin"])))
                x2 = max(0.0, min(1.0, float(row["XMax"])))
                y1 = max(0.0, min(1.0, float(row["YMin"])))
                y2 = max(0.0, min(1.0, float(row["YMax"])))
            except (KeyError, TypeError, ValueError):
                continue

            if x2 <= x1 or y2 <= y1:
                continue
            if (x2 - x1) * (y2 - y1) < 1e-4:
                continue
            raw_boxes_by_img.setdefault(img_id, []).append((target_cls, x1, y1, x2, y2))

    vehicle_pool: list[str] = []
    person_only_pool: list[str] = []
    bg_pool: list[str] = []
    dedup_boxes_by_img: dict[str, list[tuple[int, float, float, float, float]]] = {}

    for img_id in sorted(allowed_images):
        if img_id in excluded_ids:
            continue
        boxes = raw_boxes_by_img.get(img_id, [])
        if boxes:
            clean_boxes = greedy_nms_xyxy(boxes, iou_thresh=nms_iou)
            dedup_boxes_by_img[img_id] = clean_boxes
            classes = {b[0] for b in clean_boxes}
            if 1 in classes:
                vehicle_pool.append(img_id)
            else:
                person_only_pool.append(img_id)
        else:
            # Clean image with zero excluded litter/food/container and zero PV boxes
            bg_pool.append(img_id)

    rng = random.Random(seed)
    rng.shuffle(vehicle_pool)
    rng.shuffle(person_only_pool)
    rng.shuffle(bg_pool)

    picked_vehicle = vehicle_pool[:target_vehicle]
    picked_person = person_only_pool[:target_person]
    picked_bg = bg_pool[:target_bg]

    picked_ids = picked_vehicle + picked_person + picked_bg
    # Top up from remaining pools if one bucket was smaller than target
    if len(picked_ids) < max_images:
        used = set(picked_ids)
        overflow = [
            iid
            for iid in (vehicle_pool[target_vehicle:] + person_only_pool[target_person:] + bg_pool[target_bg:])
            if iid not in used
        ]
        picked_ids.extend(overflow[: max_images - len(picked_ids)])
    picked_ids = picked_ids[:max_images]

    records: list[dict[str, Any]] = []
    class_box_counts: Counter[int] = Counter()
    for img_id in picked_ids:
        boxes = dedup_boxes_by_img.get(img_id, [])
        yolo_boxes: list[tuple[int, float, float, float, float]] = []
        for cid, x1, y1, x2, y2 in boxes:
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            bw = x2 - x1
            bh = y2 - y1
            yolo_boxes.append((cid, cx, cy, bw, bh))
            class_box_counts[cid] += 1
        meta = allowed_images[img_id]
        records.append(
            {
                "image_id": img_id,
                "license": meta["license"],
                "original_url": meta["original_url"],
                "author": meta["author"],
                "boxes_yolo": yolo_boxes,
                "bucket": (
                    "vehicle_or_pv"
                    if any(b[0] == 1 for b in yolo_boxes)
                    else ("person_only" if yolo_boxes else "background")
                ),
            }
        )

    stats = {
        "total_permissive_allowed": len(allowed_images),
        "excluded_litter_contaminated": len(excluded_ids),
        "pool_vehicle_or_pv": len(vehicle_pool),
        "pool_person_only": len(person_only_pool),
        "pool_background": len(bg_pool),
        "selected_total": len(records),
        "selected_buckets": dict(Counter(r["bucket"] for r in records)),
        "selected_boxes": {
            "person": int(class_box_counts.get(0, 0)),
            "vehicle": int(class_box_counts.get(1, 0)),
        },
        "annotated_images_seen": len(all_seen_annotated_ids),
    }
    return records, stats


def _download_file(url: str, dest: Path, timeout: int = 30, retries: int = 3) -> bool:
    if dest.is_file() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=timeout) as resp:
                if resp.status_code != 200:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
            tmp.replace(dest)
            return True
        except requests.RequestException:
            tmp.unlink(missing_ok=True)
            time.sleep(0.5 * (attempt + 1))
    return False


def _fetch_and_validate_image(
    rec: dict[str, Any],
    images_dir: Path,
    labels_dir: Path,
    min_side: int = 160,
) -> tuple[bool, str, dict[str, Any]]:
    img_id = rec["image_id"]
    img_path = images_dir / f"{img_id}.jpg"
    lbl_path = labels_dir / f"{img_id}.txt"
    url = IMAGE_S3_URL.format(image_id=img_id)

    ok = _download_file(url, img_path, timeout=20, retries=3)
    if not ok:
        return False, "download_failed", rec

    try:
        with Image.open(img_path) as im:
            im_t = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im_t.size
            if min(w, h) < min_side:
                img_path.unlink(missing_ok=True)
                return False, "too_small", rec
    except Exception:
        img_path.unlink(missing_ok=True)
        return False, "corrupt_image", rec

    lines = [
        f"{int(cid)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        for cid, cx, cy, bw, bh in rec["boxes_yolo"]
    ]
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return True, "ok", {**rec, "width": w, "height": h}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download permissive-license Open Images validation PV/background frames."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/data/raw_datasets/openimages_ccby"),
        help="Destination directory for meta, images, labels, and manifest.",
    )
    parser.add_argument("--max-images", type=int, default=2000)
    parser.add_argument("--target-vehicle", type=int, default=1000)
    parser.add_argument("--target-person", type=int, default=800)
    parser.add_argument("--target-bg", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--min-side", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    out_dir: Path = args.out_dir
    meta_dir = out_dir / "meta"
    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    meta_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for fname, url in META_URLS.items():
        dest = meta_dir / fname
        logger.info("Fetching metadata %s ...", fname)
        if not _download_file(url, dest, timeout=120, retries=4):
            raise RuntimeError(f"Failed to download metadata CSV: {url}")

    class_map = load_class_map(meta_dir / "class-descriptions-boxable.csv")
    allowed = load_permissive_image_meta(meta_dir / "validation-images-with-rotation.csv")
    logger.info("Permissive-license validation images: %d", len(allowed))

    # Over-select slightly so download failures still hit max_images
    oversample_factor = 1.15
    records, select_stats = select_openimages_records(
        allowed_images=allowed,
        class_map=class_map,
        annotations_csv=meta_dir / "validation-annotations-bbox.csv",
        max_images=int(round(args.max_images * oversample_factor)),
        target_vehicle=int(round(args.target_vehicle * oversample_factor)),
        target_person=int(round(args.target_person * oversample_factor)),
        target_bg=int(round(args.target_bg * oversample_factor)),
        seed=args.seed,
    )
    logger.info("Candidate pool selected: %s", json.dumps(select_stats))

    saved_records: list[dict[str, Any]] = []
    fail_counts: Counter[str] = Counter()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(_fetch_and_validate_image, rec, images_dir, labels_dir, args.min_side)
            for rec in records
        ]
        for idx, fut in enumerate(as_completed(futures), start=1):
            ok, reason, payload = fut.result()
            if ok:
                saved_records.append(payload)
            else:
                fail_counts[reason] += 1
            if idx % 200 == 0 or idx == len(futures):
                logger.info(
                    "Progress %d/%d | saved=%d | fails=%s",
                    idx,
                    len(futures),
                    len(saved_records),
                    dict(fail_counts),
                )

    # Trim strictly to max_images deterministically
    saved_records.sort(key=lambda r: r["image_id"])
    if len(saved_records) > args.max_images:
        rng = random.Random(args.seed)
        keep_ids = {r["image_id"] for r in rng.sample(saved_records, args.max_images)}
        trimmed: list[dict[str, Any]] = []
        for r in saved_records:
            if r["image_id"] in keep_ids:
                trimmed.append(r)
            else:
                (images_dir / f"{r['image_id']}.jpg").unlink(missing_ok=True)
                (labels_dir / f"{r['image_id']}.txt").unlink(missing_ok=True)
        saved_records = trimmed

    box_counts: Counter[int] = Counter()
    for r in saved_records:
        for b in r["boxes_yolo"]:
            box_counts[int(b[0])] += 1

    manifest = {
        "source": "openimages_v7_validation_ccby",
        "license_policy": "CC BY / Public Domain / CC0 only (NC/SA/ND excluded)",
        "select_stats": select_stats,
        "fail_counts": dict(fail_counts),
        "saved_images": len(saved_records),
        "bucket_counts": dict(Counter(r["bucket"] for r in saved_records)),
        "box_counts": {
            "person": int(box_counts.get(0, 0)),
            "vehicle": int(box_counts.get(1, 0)),
        },
        "license_counts": dict(Counter(r["license"] for r in saved_records)),
        "records": [
            {
                "image_id": r["image_id"],
                "license": r["license"],
                "author": r["author"],
                "original_url": r["original_url"],
                "bucket": r["bucket"],
                "width": r.get("width", 0),
                "height": r.get("height", 0),
                "num_boxes": len(r["boxes_yolo"]),
            }
            for r in saved_records
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "Done. Saved %d permissive-license Open Images frames (%s).",
        len(saved_records),
        manifest["bucket_counts"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
