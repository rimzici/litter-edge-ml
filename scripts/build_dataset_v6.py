"""Build Permissive-License Dataset v6 using ONLY allowlisted CC BY / Apache-2.0 / PD sources
and an Apache-2.0 RF-DETR teacher auto-labeler (permissive-license sources).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
import math
from pathlib import Path
import random
import sys
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_dataset_v1 import (  # noqa: E402
    BBox5,
    CLASS_NAMES,
    _is_valid_box_coords,
    _load_transposed_rgb,
    _write_dataset_yaml,
)
from scripts.build_dataset_v2 import (  # noqa: E402
    V2Record,
    _build_record_from_image,
    _compute_litter_size_buckets,
    _export_splits_v2,
    _load_coco_or_yolo_source,
    _load_yolo_source,
    parse_yolo_or_polygon_label,
    stratified_group_split_v2,
)
from scripts.build_dataset_v3 import (  # noqa: E402
    _extract_train_cutouts,
    _load_uavvaste_hf,
)
from scripts.build_dataset_v4 import (  # noqa: E402
    PredictorFn,
    _scan_exported_split_stats_v4,
    generate_native_train_crops,
    global_dedup_and_cluster_v4,
    load_plastopol_source,
    load_plitterstreet_capped,
    run_cached_teacher_autolabel,
    verify_no_leakage_v4,
)
from scripts.generate_synthetic_litter import generate_synthetic_train_split  # noqa: E402

logger = logging.getLogger(__name__)

# Hard-enforced permissive-license allowlist for Dataset v6 (AGENTS.md guideline).
ALLOWLISTED_V6_SOURCES: tuple[str, ...] = (
    "uavvaste_hf",             # Apache-2.0 / CC BY 4.0
    "plitterstreet",           # CC BY 4.0 (Zenodo 8288500)
    "plastopol",               # CC BY 4.0 (Zenodo 5829155)
    "taco_kaggle",             # CC BY 4.0
    "garbage_detection_6cls",  # CC BY 4.0
    "openimages_ccby",         # CC BY 4.0 anns / CC BY 2.0 + PD imgs
    "coco_val2017_comm",       # CC BY 4.0 anns / license in {4: CC BY 2.0, 7: PD, 8: US Gov}
)
ALLOWLISTED_V6_SET: frozenset[str] = frozenset(ALLOWLISTED_V6_SOURCES)

# COCO val2017 permissive license IDs (strictly NO NC/SA/ND)
PERMISSIVE_COCO_LICENSE_IDS: frozenset[int] = frozenset({4, 7, 8})
COCO_LITTER_EXCLUDE_CATS: frozenset[str] = frozenset(
    {
        "bottle",
        "cup",
        "wine glass",
        "bowl",
        "fork",
        "knife",
        "spoon",
        "banana",
        "apple",
        "sandwich",
        "orange",
        "broccoli",
        "carrot",
        "hot dog",
        "pizza",
        "donut",
        "cake",
    }
)
COCO_PV_CAT_MAP: dict[str, int] = {
    "person": 0,
    "bicycle": 1,
    "car": 1,
    "motorcycle": 1,
    "bus": 1,
    "truck": 1,
}

# Verified RF-DETR 1.14.2 pretrained COCO 91-class category IDs (from rfdetr.assets.coco_classes)
RFDETR_COCO_PERSON_IDS: frozenset[int] = frozenset({1})
RFDETR_COCO_VEHICLE_IDS: frozenset[int] = frozenset({2, 3, 4, 6, 8})

DEFAULT_RFDETR_TEACHER_CACHE = (
    "/Volumes/T7/hobbies/litter-edge-ml/data/cache/teacher_rfdetr"
)


def assert_all_sources_allowlisted(records: list[V2Record]) -> None:
    """Fail immediately if any record comes from a non-allowlisted source."""
    disallowed: set[str] = set()
    for rec in records:
        base_src = rec.source
        if base_src.startswith(("crop_", "syn_ctx", "syn_env")):
            continue
        if base_src not in ALLOWLISTED_V6_SET:
            disallowed.add(base_src)
    if disallowed:
        raise AssertionError(
            f"Disallowed restrictive/unverified source(s) detected in v6: {sorted(disallowed)}"
        )


def load_coco_val2017_permissive(
    raw_root: Path,
    cap: int | None = None,
    seed: int = 42,
) -> tuple[list[V2Record], dict[str, int]]:
    """Load strictly permissive-license (license in {4, 7, 8}) COCO val2017 PV & BG frames."""
    stats: dict[str, int] = {
        "total_images": 0,
        "dropped_restricted_license": 0,
        "dropped_litter_contaminated": 0,
        "missing_file": 0,
        "kept_pv": 0,
        "kept_bg": 0,
    }
    coco_dir = raw_root / "coco_val2017"
    ann_path = coco_dir / "annotations" / "instances_val2017.json"
    img_dir = coco_dir / "val2017"
    if not ann_path.is_file() or not img_dir.is_dir():
        stats["missing_dataset"] = 1
        return [], stats

    data = json.loads(ann_path.read_text(encoding="utf-8"))
    cat_name = {int(c["id"]): str(c["name"]).strip().lower() for c in data.get("categories", [])}

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in data.get("annotations", []):
        if int(ann.get("iscrowd", 0)) == 1:
            continue
        anns_by_img[int(ann["image_id"])].append(ann)

    pv_records: list[V2Record] = []
    bg_records: list[V2Record] = []

    for img_meta in data.get("images", []):
        stats["total_images"] += 1
        lic_id = img_meta.get("license")
        if lic_id not in PERMISSIVE_COCO_LICENSE_IDS:
            stats["dropped_restricted_license"] += 1
            continue

        img_id = int(img_meta["id"])
        anns = anns_by_img.get(img_id, [])
        cat_set = {cat_name.get(int(a["category_id"]), "") for a in anns}
        if cat_set & COCO_LITTER_EXCLUDE_CATS:
            stats["dropped_litter_contaminated"] += 1
            continue

        img_path = img_dir / str(img_meta["file_name"])
        if not img_path.is_file():
            stats["missing_file"] += 1
            continue

        w = int(img_meta.get("width", 0))
        h = int(img_meta.get("height", 0))
        if w <= 0 or h <= 0:
            continue

        boxes: list[BBox5] = []
        for ann in anns:
            cname = cat_name.get(int(ann["category_id"]), "")
            u_cls = COCO_PV_CAT_MAP.get(cname)
            if u_cls is None:
                continue
            bx, by, bw, bh = (float(v) for v in ann["bbox"])
            x1 = max(0.0, min(float(w), bx))
            y1 = max(0.0, min(float(h), by))
            x2 = max(0.0, min(float(w), bx + bw))
            y2 = max(0.0, min(float(h), by + bh))
            if x2 <= x1 or y2 <= y1:
                continue
            cx = ((x1 + x2) * 0.5) / w
            cy = ((y1 + y2) * 0.5) / h
            nw = (x2 - x1) / w
            nh = (y2 - y1) / h
            if _is_valid_box_coords(cx, cy, nw, nh):
                boxes.append((u_cls, cx, cy, nw, nh))

        rec = _build_record_from_image(
            img_path=img_path,
            source="coco_val2017_comm",
            record_id=f"cococ_{img_path.stem}",
            boxes=boxes,
        )
        if rec is None:
            continue
        setattr(rec, "needs_autolabel", False)
        if boxes:
            rec.has_pv = True
            pv_records.append(rec)
        else:
            bg_records.append(rec)

    all_recs = pv_records + bg_records
    if cap is not None and len(all_recs) > cap:
        rng = random.Random(seed)
        pv_sorted = sorted(pv_records, key=lambda r: r.record_id)
        bg_sorted = sorted(bg_records, key=lambda r: r.record_id)
        rng.shuffle(pv_sorted)
        rng.shuffle(bg_sorted)
        pv_keep = pv_sorted[: min(len(pv_sorted), int(round(cap * 0.7)))]
        bg_keep = bg_sorted[: max(0, cap - len(pv_keep))]
        all_recs = pv_keep + bg_keep
        stats["kept_pv"] = len(pv_keep)
        stats["kept_bg"] = len(bg_keep)
    else:
        stats["kept_pv"] = len(pv_records)
        stats["kept_bg"] = len(bg_records)

    return all_recs, stats


def load_openimages_ccby(
    oi_root: Path,
    cap: int | None = None,
    seed: int = 42,
) -> tuple[list[V2Record], dict[str, int]]:
    """Load downloaded permissive-license Open Images validation images & YOLO labels."""
    stats: dict[str, int] = {"loaded_pv": 0, "loaded_bg": 0, "missing_dir": 0}
    img_dir = oi_root / "images"
    lbl_dir = oi_root / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        stats["missing_dir"] = 1
        return [], stats

    img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    recs: list[V2Record] = []
    for img_path in img_paths:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        boxes: list[BBox5] = []
        if lbl_path.is_file():
            raw_boxes, _poly_cnt, _inv_cnt = parse_yolo_or_polygon_label(
                lbl_path.read_text(encoding="utf-8")
            )
            for cid, cx, cy, bw, bh in raw_boxes:
                if cid in (0, 1) and _is_valid_box_coords(cx, cy, bw, bh):
                    boxes.append((int(cid), float(cx), float(cy), float(bw), float(bh)))
        rec = _build_record_from_image(
            img_path=img_path,
            source="openimages_ccby",
            record_id=f"oi_{img_path.stem}",
            boxes=boxes,
        )
        if rec is None:
            continue
        setattr(rec, "needs_autolabel", False)
        if boxes:
            rec.has_pv = True
            stats["loaded_pv"] += 1
        else:
            stats["loaded_bg"] += 1
        recs.append(rec)

    if cap is not None and len(recs) > cap:
        rng = random.Random(seed)
        recs.sort(key=lambda r: r.record_id)
        rng.shuffle(recs)
        recs = recs[:cap]
    return recs, stats


def _make_rfdetr_pv_predictor(variant: str = "RFDETRBase") -> PredictorFn:
    """Build an Apache-2.0 RF-DETR teacher predictor using verified 91-class COCO IDs."""
    import rfdetr  # type: ignore[import-not-found]

    cls = getattr(rfdetr, variant, None)
    if cls is None:
        raise ValueError(f"Unknown RF-DETR teacher variant: {variant!r}")

    _model_cache: dict[str, Any] = {}

    def _get_model(device: str) -> Any:
        if device not in _model_cache:
            _model_cache[device] = cls(device=device)
        return _model_cache[device]

    def _predict(paths: list[Path], imgsz: int, conf: float, device: str) -> list[list[BBox5]]:
        model = _get_model(device)
        out: list[list[BBox5]] = []
        for p in paths:
            with _load_transposed_rgb(p) as im:
                w, h = im.size
                det = model.predict(im, threshold=float(conf))
            xyxy = det.xyxy.tolist() if hasattr(det.xyxy, "tolist") else list(det.xyxy)
            cids = det.class_id.tolist() if hasattr(det.class_id, "tolist") else list(det.class_id)
            confs = det.confidence.tolist() if hasattr(det.confidence, "tolist") else list(det.confidence)

            pv_scored: list[tuple[float, BBox5]] = []
            for coords, cid, cf in zip(xyxy, cids, confs):
                score = float(cf)
                if not math.isfinite(score) or score < conf:
                    continue
                c_int = int(cid)
                if c_int in RFDETR_COCO_PERSON_IDS:
                    u_cls = 0
                elif c_int in RFDETR_COCO_VEHICLE_IDS:
                    u_cls = 1
                else:
                    continue
                x1 = max(0.0, min(float(w), float(coords[0])))
                y1 = max(0.0, min(float(h), float(coords[1])))
                x2 = max(0.0, min(float(w), float(coords[2])))
                y2 = max(0.0, min(float(h), float(coords[3])))
                if x2 <= x1 or y2 <= y1 or w <= 0 or h <= 0:
                    continue
                cx = ((x1 + x2) * 0.5) / w
                cy = ((y1 + y2) * 0.5) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                if _is_valid_box_coords(cx, cy, bw, bh):
                    pv_scored.append((score, (u_cls, cx, cy, bw, bh)))
            pv_scored.sort(key=lambda item: item[0], reverse=True)
            out.append([box for _, box in pv_scored])
        return out

    return _predict


def _format_report_v6(manifest: dict[str, Any]) -> str:
    lines = [
        "# Dataset `v6` Report — Permissive-License Build",
        "",
        "- **License Policy:** Strict allowlist (`CC BY 4.0`, `CC BY 2.0`, `Apache-2.0`, `Public Domain`, `CC0` only).",
        f"- **Teacher Auto-Labeler:** `{manifest['teacher_model']}` (Apache-2.0, cached at `{manifest['teacher_cache_dir']}`).",
        f"- **Leakage Check:** `{manifest['leakage_check']}` (`groups={manifest['group_count']}`).",
        f"- **Val/Test Purity:** `val_test_crop_count={manifest['val_test_crop_count']}`, `val_test_synthetic_count={manifest['val_test_synthetic_count']}`.",
        "",
        "## Split Summary",
        "",
        "| Split | Total Imgs | Real Imgs | `person` Boxes | `vehicle` Boxes | `litter` Boxes | Empty BG |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sp in ("train", "val", "test"):
        bc = manifest["split_class_box_counts"][sp]
        lines.append(
            f"| `{sp}` | {manifest['split_image_counts'][sp]} | {manifest['real_split_image_counts'][sp]} | "
            f"{bc['person']} | {bc['vehicle']} | {bc['litter']} | {manifest['split_empty_bg_counts'][sp]} |"
        )
    lines.extend(["", "## Surviving Real Sources", ""])
    for src, cnt in sorted(manifest["sources_final_real_counts"].items()):
        lines.append(f"- `{src}`: **{cnt}**")
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build permissive-license Dataset v6 with Apache-2.0 RF-DETR teacher."
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/data/raw_datasets"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/data/datasets/v6"),
    )
    parser.add_argument(
        "--yaml-out",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/configs/dataset_v6.yaml"),
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/docs/benchmarks/dataset_v6_report.md"),
    )
    parser.add_argument("--plitter-max", type=int, default=5000)
    parser.add_argument("--cap-garbage6", type=int, default=1000)
    parser.add_argument("--openimages-max", type=int, default=2000)
    parser.add_argument("--coco-comm-max", type=int, default=700)
    parser.add_argument("--teacher-variant", default="RFDETRBase")
    parser.add_argument("--teacher-cache-dir", type=Path, default=Path(DEFAULT_RFDETR_TEACHER_CACHE))
    parser.add_argument("--teacher-conf", type=float, default=0.40)
    parser.add_argument("--crop-size", type=int, default=960)
    parser.add_argument("--max-crops-per-img", type=int, default=2)
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--syn-ctx-count", type=int, default=2000)
    parser.add_argument("--syn-env-count", type=int, default=800)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-teacher", action="store_true")
    parser.add_argument("--skip-crops", action="store_true")
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "allowlisted_sources": list(ALLOWLISTED_V6_SOURCES),
                    "teacher_variant": args.teacher_variant,
                    "out_dir": str(args.out_dir),
                    "yaml_out": str(args.yaml_out),
                    "plitter_max": args.plitter_max,
                    "openimages_max": args.openimages_max,
                    "cap_garbage6": args.cap_garbage6,
                    "coco_comm_max": args.coco_comm_max,
                    "syn_ctx_count": args.syn_ctx_count,
                    "syn_env_count": args.syn_env_count,
                },
                indent=2,
            )
        )
        return 0

    raw_root: Path = args.raw_root
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    source_load_stats: dict[str, dict[str, int]] = {}
    all_candidates: list[V2Record] = []

    # 1. Allowlisted permissive litter datasets
    uav_recs, uav_stats, uav_coco_jsons = _load_uavvaste_hf(raw_root)
    source_load_stats["uavvaste_hf"] = uav_stats
    all_candidates.extend(uav_recs)

    pl_recs = load_plitterstreet_capped(raw_root, max_images=args.plitter_max, seed=args.seed)
    source_load_stats["plitterstreet"] = {"after_cap": len(pl_recs)}
    all_candidates.extend(pl_recs)

    plastopol_recs = load_plastopol_source(raw_root / "plastopol")
    source_load_stats["plastopol"] = {"loaded_raw": len(plastopol_recs)}
    all_candidates.extend(plastopol_recs)

    taco_recs, taco_stats = _load_coco_or_yolo_source(raw_root / "taco_kaggle", "taco_kaggle", "taco")
    source_load_stats["taco_kaggle"] = taco_stats
    all_candidates.extend(taco_recs)

    g6_recs, g6_stats = _load_yolo_source(
        raw_root / "garbage_detection_6cls" / "GARBAGE CLASSIFICATION",
        "garbage_detection_6cls",
        "g6",
        skip_empty_labels=True,
        dedup_rf=True,
        cap=args.cap_garbage6,
        seed=args.seed,
    )
    source_load_stats["garbage_detection_6cls"] = g6_stats
    all_candidates.extend(g6_recs)

    # 2. Allowlisted permissive person/vehicle + background datasets
    oi_recs, oi_stats = load_openimages_ccby(
        raw_root / "openimages_ccby", cap=args.openimages_max, seed=args.seed
    )
    source_load_stats["openimages_ccby"] = oi_stats
    all_candidates.extend(oi_recs)

    coco_recs, coco_stats = load_coco_val2017_permissive(
        raw_root, cap=args.coco_comm_max, seed=args.seed
    )
    source_load_stats["coco_val2017_comm"] = coco_stats
    all_candidates.extend(coco_recs)

    assert_all_sources_allowlisted(all_candidates)
    logger.info("Loaded %d total allowlisted v6 candidate records.", len(all_candidates))

    # 3. Global SHA-256 + dhash dedup & grouping
    surviving_records, dedup_stats = global_dedup_and_cluster_v4(all_candidates, max_hamming=5)
    assert_all_sources_allowlisted(surviving_records)
    logger.info("After dedup: %d surviving records (%s)", len(surviving_records), dedup_stats)

    # 4. Apache-2.0 RF-DETR teacher auto-labeling for missing person/vehicle on litter sources
    if args.skip_teacher:
        autolabel_stats: dict[str, int] = {"skipped": 1}
    else:
        logger.info("Running Apache-2.0 %s teacher auto-labeling...", args.teacher_variant)
        teacher_fn = _make_rfdetr_pv_predictor(args.teacher_variant)
        autolabel_stats = run_cached_teacher_autolabel(
            surviving_records,
            model_path=Path(args.teacher_variant),
            cache_dir=args.teacher_cache_dir,
            imgsz=560,
            conf=args.teacher_conf,
            device=args.device,
            batch_size=args.batch_size,
            predictor_fn=teacher_fn,
        )
        logger.info("Teacher auto-label stats: %s", autolabel_stats)

    # 5. Leakage-proof 80/10/10 split
    splits = stratified_group_split_v2(surviving_records, ratios=(0.8, 0.1, 0.1), seed=args.seed)
    verify_no_leakage_v4(splits)

    # 6. Export real train/val/test images & labels
    _export_splits_v2(splits, out_dir, max_side=args.max_side)

    # 7. Native 960x960 train-only crops
    if args.skip_crops:
        crop_records: list[V2Record] = []
        crop_stats: dict[str, int] = {"skipped": 1, "crops_generated": 0}
    else:
        crop_records, crop_stats = generate_native_train_crops(
            splits["train"],
            out_img_dir=out_dir / "images" / "train",
            out_lbl_dir=out_dir / "labels" / "train",
            crop_size=args.crop_size,
            max_crops_per_img=args.max_crops_per_img,
            seed=args.seed,
        )
        logger.info("Native crops stats: %s", crop_stats)

    # 8. Train-only synthetics
    if args.skip_synthetic:
        synthetic_stats: dict[str, Any] = {"skipped": True}
    else:
        cutouts = _extract_train_cutouts(raw_root, splits["train"], uav_coco_jsons)
        syn_stats = generate_synthetic_train_split(
            train_img_dir=out_dir / "images" / "train",
            train_lbl_dir=out_dir / "labels" / "train",
            cutouts=cutouts,
            pv_bg_sources={"openimages_ccby", "coco_val2017_comm"},
            real_litter_sources={"taco_kaggle", "uavvaste_hf", "plitterstreet", "plastopol"},
            num_contextual=args.syn_ctx_count,
            num_env_aug=args.syn_env_count,
            seed=args.seed,
        )
        synthetic_stats = {"skipped": False, "cutouts_extracted": len(cutouts), **syn_stats}
        logger.info("Synthetic stats: %s", synthetic_stats)

    # 9. Final leakage + allowlist assertions
    verify_no_leakage_v4(
        {
            "train": splits["train"] + crop_records,
            "val": splits["val"],
            "test": splits["test"],
        }
    )
    assert_all_sources_allowlisted(splits["train"] + splits["val"] + splits["test"])

    real_source_counts: dict[str, int] = defaultdict(int)
    real_split_image_counts: dict[str, int] = {}
    all_groups: set[str] = set()
    for sp in ("train", "val", "test"):
        real_split_image_counts[sp] = len(splits[sp])
        for rec in splits[sp]:
            all_groups.add(rec.group_id)
            real_source_counts[rec.source] += 1

    (
        split_image_counts,
        split_class_box_counts,
        split_image_with_class_counts,
        split_empty_bg_counts,
        split_litter_size_buckets,
        total_litter_boxes,
        val_test_crop_count,
        val_test_synthetic_count,
    ) = _scan_exported_split_stats_v4(out_dir)

    manifest: dict[str, Any] = {
        "dataset_version": "v6",
        "license_policy": "permissive_allowlist_only",
        "allowlisted_sources": list(ALLOWLISTED_V6_SOURCES),
        "seed": args.seed,
        "teacher_model": f"rfdetr:{args.teacher_variant}",
        "teacher_cache_dir": str(args.teacher_cache_dir),
        "teacher_conf": args.teacher_conf,
        "max_side": args.max_side,
        "sources_final_real_counts": dict(sorted(real_source_counts.items())),
        "real_split_image_counts": real_split_image_counts,
        "source_load_stats": source_load_stats,
        "dedup_stats": dedup_stats,
        "autolabel_stats": autolabel_stats,
        "native_crop_stats": crop_stats,
        "synthetic_stats": synthetic_stats,
        "val_test_crop_count": val_test_crop_count,
        "val_test_synthetic_count": val_test_synthetic_count,
        "split_image_counts": split_image_counts,
        "split_class_box_counts": split_class_box_counts,
        "split_image_with_class_counts": split_image_with_class_counts,
        "split_empty_bg_counts": split_empty_bg_counts,
        "litter_size_buckets_640px": {
            "total": _compute_litter_size_buckets(total_litter_boxes),
            "by_split": split_litter_size_buckets,
        },
        "group_count": len(all_groups),
        "leakage_check": "PASSED",
    }

    (out_dir / "manifest_v6.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _write_dataset_yaml(args.yaml_out, out_dir)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(_format_report_v6(manifest), encoding="utf-8")

    print(
        f"Dataset v6 built at {out_dir}: "
        f"train={split_image_counts['train']} (real={real_split_image_counts['train']}), "
        f"val={split_image_counts['val']}, test={split_image_counts['test']}, "
        f"groups={len(all_groups)}, leakage_check=PASSED"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
