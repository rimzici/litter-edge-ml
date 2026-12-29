"""Synthetic litter data generation via contextual paste & environment transforms.

Pure PIL + NumPy pipeline for:
- Extracting polygon-segmented litter cutouts from allowed (train-split) COCO JSONs.
- Luminance/color matching and contextual ground-plane placement near person/vehicle boxes.
- Realistic CCTV / outdoor environmental degradations (night lowlight, rain, fog/haze,
  shadow bands, blur + JPEG compression).
- Augmenting a YOLO train split directory without ever accessing val/test splits.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import random
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

ALLOWED_IMAGE_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

ENV_EFFECT_WEIGHTS: dict[str, float] = {
    "night_lowlight": 0.40,
    "shadow_band": 0.25,
    "rain": 0.15,
    "fog_haze": 0.10,
    "cctv_blur_jpeg": 0.10,
}

YoloBox = tuple[int, float, float, float, float]


@dataclass
class Cutout:
    """RGBA cutout extracted from a polygon-annotated litter instance."""

    image: Image.Image
    source: str
    category: str
    orig_w: int
    orig_h: int


def _is_path_allowed(
    file_name: str,
    image_root: Path,
    allowed_norm: set[str],
) -> Path | None:
    """Return existing image path if allowed by exact path or explicit basename."""
    if not file_name:
        return None
    raw_path = image_root / file_name
    raw_posix = raw_path.as_posix()
    resolved_posix = raw_path.resolve().as_posix()
    basename = Path(file_name).name

    if resolved_posix in allowed_norm or raw_posix in allowed_norm:
        return raw_path if raw_path.is_file() else None
    if basename in allowed_norm:
        return raw_path if raw_path.is_file() else None
    return None


def _valid_polygon_points(poly: object) -> list[tuple[float, float]] | None:
    """Validate and convert a flat COCO polygon list into (x, y) tuples."""
    if not isinstance(poly, (list, tuple)) or len(poly) < 6 or len(poly) % 2 != 0:
        return None
    pts: list[tuple[float, float]] = []
    for i in range(0, len(poly), 2):
        x, y = poly[i], poly[i + 1]
        if isinstance(x, bool) or isinstance(y, bool):
            return None
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return None
        fx, fy = float(x), float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return None
        pts.append((fx, fy))
    return pts


def extract_coco_polygon_cutouts(
    coco_json_path: Path,
    image_root: Path,
    allowed_image_paths: set[str],
    min_px: int = 16,
    max_px: int = 512,
    max_cutouts: int | None = None,
    feather_radius: float = 1.0,
) -> list[Cutout]:
    """Extract RGBA cutouts from COCO polygon annotations on allowed images only."""
    if max_cutouts is not None and max_cutouts <= 0:
        return []
    if not allowed_image_paths or not coco_json_path.is_file():
        return []

    with coco_json_path.open("r", encoding="utf-8") as fh:
        coco = json.load(fh)

    allowed_norm = {p.replace("\\", "/") for p in allowed_image_paths}
    categories: dict[int, str] = {}
    for cat in coco.get("categories", []):
        if isinstance(cat, dict) and "id" in cat:
            categories[int(cat["id"])] = str(cat.get("name", cat["id"]))

    anns_by_img: dict[int, list[dict[str, object]]] = {}
    for ann in coco.get("annotations", []):
        if not isinstance(ann, dict) or "image_id" not in ann:
            continue
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    source_name = image_root.name or coco_json_path.parent.name or "coco"
    cutouts: list[Cutout] = []

    for img_entry in coco.get("images", []):
        if max_cutouts is not None and len(cutouts) >= max_cutouts:
            break
        if not isinstance(img_entry, dict) or "id" not in img_entry:
            continue

        img_id = int(img_entry["id"])
        img_anns = anns_by_img.get(img_id)
        if not img_anns:
            continue

        img_path = _is_path_allowed(
            str(img_entry.get("file_name", "")),
            image_root=image_root,
            allowed_norm=allowed_norm,
        )
        if img_path is None:
            continue

        try:
            with Image.open(img_path) as raw_img:
                transposed = ImageOps.exif_transpose(raw_img)
                rgb = transposed.convert("RGB")
        except (OSError, ValueError):
            continue

        try:
            img_w, img_h = rgb.size
            for ann in img_anns:
                if max_cutouts is not None and len(cutouts) >= max_cutouts:
                    break
                if ann.get("iscrowd", 0) == 1:
                    continue
                seg = ann.get("segmentation")
                if not isinstance(seg, list) or not seg:
                    continue

                mask = Image.new("L", (img_w, img_h), 0)
                draw = ImageDraw.Draw(mask)
                drew_any = False
                for poly in seg:
                    pts = _valid_polygon_points(poly)
                    if pts is not None:
                        draw.polygon(pts, fill=255)
                        drew_any = True

                if not drew_any:
                    continue

                bbox = mask.getbbox()
                if bbox is None:
                    continue
                x1, y1, x2, y2 = bbox
                w, h = x2 - x1, y2 - y1
                if w < min_px or h < min_px:
                    continue

                rgb_crop = rgb.crop((x1, y1, x2, y2))
                mask_crop = mask.crop((x1, y1, x2, y2))

                if max(w, h) > max_px:
                    scale = max_px / float(max(w, h))
                    new_w = max(1, int(round(w * scale)))
                    new_h = max(1, int(round(h * scale)))
                    rgb_crop = rgb_crop.resize(
                        (new_w, new_h), Image.Resampling.LANCZOS
                    )
                    mask_crop = mask_crop.resize(
                        (new_w, new_h), Image.Resampling.LANCZOS
                    )

                if feather_radius > 0.0:
                    mask_crop = mask_crop.filter(
                        ImageFilter.GaussianBlur(radius=feather_radius)
                    )

                rgba = rgb_crop.convert("RGBA")
                rgba.putalpha(mask_crop)
                cat_id = ann.get("category_id")
                cat_name = (
                    categories.get(int(cat_id), str(cat_id))
                    if cat_id is not None
                    else "litter"
                )
                cutouts.append(
                    Cutout(
                        image=rgba,
                        source=source_name,
                        category=cat_name,
                        orig_w=w,
                        orig_h=h,
                    )
                )
        finally:
            rgb.close()

    return cutouts


def match_luminance_and_color(
    cutout_rgba: Image.Image,
    bg_patch_rgb: Image.Image,
    blend: float = 0.65,
) -> Image.Image:
    """Shift cutout RGB mean toward background patch RGB mean, preserving alpha."""
    rgba = cutout_rgba.convert("RGBA")
    if (
        rgba.width == 0
        or rgba.height == 0
        or bg_patch_rgb.width == 0
        or bg_patch_rgb.height == 0
    ):
        return rgba.copy()

    cut_arr = np.asarray(rgba, dtype=np.float32)
    opaque_mask = cut_arr[..., 3] > 128
    if not np.any(opaque_mask):
        return rgba.copy()

    bg_arr = np.asarray(bg_patch_rgb.convert("RGB"), dtype=np.float32)
    cut_mean = cut_arr[..., :3][opaque_mask].mean(axis=0)
    bg_mean = bg_arr.reshape(-1, 3).mean(axis=0)
    shift = float(blend) * (bg_mean - cut_mean)

    out_arr = cut_arr.copy()
    out_arr[..., :3] = np.clip(out_arr[..., :3] + shift, 0.0, 255.0)
    return Image.fromarray(out_arr.astype(np.uint8), mode="RGBA")


def _bbox_iou_xywh(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Compute IoU between two normalized (cx, cy, w, h) bounding boxes."""
    ax1, ay1 = a[0] - a[2] / 2.0, a[1] - a[3] / 2.0
    ax2, ay2 = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bx1, by1 = b[0] - b[2] / 2.0, b[1] - b[3] / 2.0
    bx2, by2 = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0.0 else 0.0


def _prepare_cutout_instance(
    cutout_rgba: Image.Image,
    bg_w: int,
    bg_h: int,
    rng: random.Random,
    target_scale_range: tuple[float, float],
    anchor_h_px: float | None = None,
) -> Image.Image | None:
    """Scale, randomly flip, rotate, and tightly crop an RGBA cutout."""
    if cutout_rgba.width <= 0 or cutout_rgba.height <= 0:
        return None
    half_min = max(1, min(bg_w, bg_h) // 3)
    min_dim = min(10, half_min)
    if anchor_h_px is not None:
        raw_dim = int(round(rng.uniform(0.12, 0.32) * max(12.0, anchor_h_px)))
        abs_cap = max(min_dim, int(round(0.065 * max(bg_w, bg_h))))
        max_dim = max(min_dim, min(half_min, abs_cap, raw_dim))
    else:
        raw_dim = int(round(rng.uniform(*target_scale_range) * max(bg_w, bg_h)))
        max_dim = max(min_dim, min(half_min, raw_dim))

    cw, ch = cutout_rgba.size
    scale = max_dim / float(max(cw, ch))
    scaled_w = max(1, int(round(cw * scale)))
    scaled_h = max(1, int(round(ch * scale)))

    inst = cutout_rgba.convert("RGBA").resize(
        (scaled_w, scaled_h), Image.Resampling.LANCZOS
    )
    if rng.random() < 0.5:
        inst = ImageOps.mirror(inst)

    angle = rng.uniform(-180.0, 180.0)
    inst = inst.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    alpha_bbox = inst.getchannel("A").getbbox()
    if alpha_bbox is None:
        return None
    inst = inst.crop(alpha_bbox)
    if inst.width < 2 or inst.height < 2:
        return None
    return inst


def _composite_with_shadow(
    bg_copy: Image.Image,
    cutout_inst: Image.Image,
    px1: int,
    py1: int,
    rng: random.Random,
) -> None:
    """Color-match, render soft directional shadow, and composite cutout onto bg_copy."""
    bg_w, bg_h = bg_copy.size
    cw, ch = cutout_inst.size
    px2, py2 = px1 + cw, py1 + ch

    bg_patch = bg_copy.crop((px1, py1, px2, py2))
    matched = match_luminance_and_color(cutout_inst, bg_patch, blend=0.65)

    dx = rng.randint(2, 5)
    dy = rng.randint(2, 5)
    pad = 6
    rx1 = max(0, px1 - pad)
    ry1 = max(0, py1 - pad)
    rx2 = min(bg_w, px2 + dx + pad)
    ry2 = min(bg_h, py2 + dy + pad)

    roi_w, roi_h = rx2 - rx1, ry2 - ry1
    roi_rgba = bg_copy.crop((rx1, ry1, rx2, ry2)).convert("RGBA")

    shadow_alpha_src = matched.getchannel("A").point(
        lambda a: int(round(a * 0.35))
    )
    shadow_mask = Image.new("L", (roi_w, roi_h), 0)
    shadow_mask.paste(shadow_alpha_src, (px1 - rx1 + dx, py1 - ry1 + dy))
    shadow_mask = shadow_mask.filter(ImageFilter.GaussianBlur(radius=2.0))

    shadow_rgba = Image.new("RGBA", (roi_w, roi_h), (0, 0, 0, 0))
    shadow_rgba.putalpha(shadow_mask)
    roi_rgba.alpha_composite(shadow_rgba)
    roi_rgba.alpha_composite(matched, dest=(px1 - rx1, py1 - ry1))

    bg_copy.paste(roi_rgba.convert("RGB"), (rx1, ry1))


def place_cutout_contextual(
    bg_img: Image.Image,
    existing_boxes: list[YoloBox],
    cutout: Cutout,
    rng: random.Random,
    target_scale_range: tuple[float, float] = (0.015, 0.055),
    contextual_prob: float = 0.70,
    max_tries: int = 12,
    pv_iou_thresh: float = 0.35,
    litter_iou_thresh: float = 0.25,
) -> tuple[Image.Image, YoloBox | None]:
    """Place a cutout near person/vehicle ground edges or lower ground without mutation."""
    bg_copy = bg_img.convert("RGB").copy()
    bg_w, bg_h = bg_copy.size
    if bg_w < 10 or bg_h < 10:
        return bg_copy, None

    pv_boxes = [b for b in existing_boxes if b[0] in (0, 1)]
    litter_boxes = [b for b in existing_boxes if b[0] == 2]

    anchor = rng.choice(pv_boxes) if (pv_boxes and rng.random() < contextual_prob) else None
    anchor_h_px = (anchor[4] * bg_h) if anchor is not None else None

    inst = _prepare_cutout_instance(
        cutout.image,
        bg_w=bg_w,
        bg_h=bg_h,
        rng=rng,
        target_scale_range=target_scale_range,
        anchor_h_px=anchor_h_px,
    )
    if inst is None:
        return bg_copy, None

    cw, ch = inst.size
    if cw > bg_w or ch > bg_h:
        return bg_copy, None

    for _ in range(max_tries):
        if anchor is not None:
            _, p_cx, p_cy, p_w, p_h = anchor
            x1 = p_cx - p_w / 2.0
            x2 = p_cx + p_w / 2.0
            y2 = p_cy + p_h / 2.0
            cx = rng.uniform(x1 - 0.05, x2 + 0.05)
            cy = rng.uniform(y2 - 0.02, y2 + 0.06)
        else:
            cx = rng.uniform(0.05, 0.95)
            cy = rng.uniform(0.62, 0.96)

        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            continue

        px1 = int(round(cx * bg_w - cw / 2.0))
        py1 = int(round(cy * bg_h - ch / 2.0))
        px1 = max(0, min(bg_w - cw, px1))
        py1 = max(0, min(bg_h - ch, py1))

        cand_cx = (px1 + cw / 2.0) / bg_w
        cand_cy = (py1 + ch / 2.0) / bg_h
        cand_w = cw / bg_w
        cand_h = ch / bg_h
        cand_geom = (cand_cx, cand_cy, cand_w, cand_h)

        if any(_bbox_iou_xywh(cand_geom, b[1:]) >= pv_iou_thresh for b in pv_boxes):
            continue
        if any(
            _bbox_iou_xywh(cand_geom, b[1:]) >= litter_iou_thresh
            for b in litter_boxes
        ):
            continue

        _composite_with_shadow(bg_copy, inst, px1=px1, py1=py1, rng=rng)
        return bg_copy, (2, cand_cx, cand_cy, cand_w, cand_h)

    return bg_copy, None


def apply_environment_transform(
    pil_img: Image.Image,
    effect: str,
    rng: random.Random,
) -> Image.Image:
    """Apply a deterministic environmental degradation to an image, returning RGB."""
    rgb = pil_img.convert("RGB").copy()
    w, h = rgb.size

    if effect == "night_lowlight":
        gamma = rng.uniform(1.8, 2.7)
        tint = rng.choice([(1.08, 0.95, 0.80), (0.88, 0.95, 1.08)])
        sigma = rng.uniform(5.0, 14.0)
        np_rng = np.random.default_rng(rng.randint(0, 2**32 - 1))

        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = np.power(np.clip(arr, 0.0, 1.0), gamma) * 255.0
        arr *= np.asarray(tint, dtype=np.float32).reshape(1, 1, 3)
        noise = np_rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0.0, 255.0)
        return Image.fromarray(arr.astype(np.uint8), mode="RGB")

    if effect == "rain":
        b_factor = rng.uniform(0.82, 0.92)
        c_factor = rng.uniform(0.82, 0.92)
        darkened = ImageEnhance.Brightness(rgb).enhance(b_factor)
        darkened = ImageEnhance.Contrast(darkened).enhance(c_factor).convert("RGBA")

        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        num_streaks = rng.randint(80, 180)
        slant = rng.uniform(-0.32, 0.32)
        for _ in range(num_streaks):
            x0 = rng.uniform(0.0, float(w))
            y0 = rng.uniform(0.0, float(h))
            length = rng.uniform(max(8.0, 0.02 * h), max(16.0, 0.07 * h))
            x1 = x0 + slant * length
            y1 = y0 + length
            alpha = rng.randint(45, 110)
            draw.line((x0, y0, x1, y1), fill=(220, 230, 240, alpha), width=1)
        return Image.alpha_composite(darkened, overlay).convert("RGB")

    if effect == "fog_haze":
        veil_color = (
            rng.randint(205, 230),
            rng.randint(210, 232),
            rng.randint(215, 238),
        )
        alpha = rng.uniform(0.15, 0.32)
        veil = Image.new("RGB", (w, h), veil_color)
        return Image.blend(rgb, veil, alpha)

    if effect == "shadow_band":
        mask = Image.new("L", (w, h), 255)
        draw = ImageDraw.Draw(mask)
        shadow_level = int(round(255.0 * rng.uniform(0.35, 0.60)))
        if rng.random() < 0.5:
            x_a = rng.uniform(-0.2 * w, 0.8 * w)
            x_b = rng.uniform(0.2 * w, 1.2 * w)
            band_w = rng.uniform(0.28 * w, 0.65 * w)
            poly = [
                (x_a, -10.0),
                (x_a + band_w, -10.0),
                (x_b + band_w, float(h) + 10.0),
                (x_b, float(h) + 10.0),
            ]
        else:
            y_a = rng.uniform(0.0, 0.75 * h)
            y_b = rng.uniform(0.0, 0.75 * h)
            band_h = rng.uniform(0.28 * h, 0.65 * h)
            poly = [
                (-10.0, y_a),
                (float(w) + 10.0, y_b),
                (float(w) + 10.0, y_b + band_h),
                (-10.0, y_a + band_h),
            ]
        draw.polygon(poly, fill=shadow_level)
        blur_r = max(4.0, min(w, h) * rng.uniform(0.03, 0.08))
        mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_r))

        arr = np.asarray(rgb, dtype=np.float32)
        scale = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
        out = np.clip(arr * scale, 0.0, 255.0)
        return Image.fromarray(out.astype(np.uint8), mode="RGB")

    if effect == "cctv_blur_jpeg":
        radius = rng.uniform(0.6, 1.3)
        quality = rng.randint(35, 62)
        blurred = rgb.filter(ImageFilter.GaussianBlur(radius=radius))
        buf = io.BytesIO()
        blurred.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return decoded.convert("RGB").copy()

    raise ValueError(f"Unknown environmental effect: {effect!r}")


def _parse_yolo_label_file(lbl_path: Path) -> list[YoloBox]:
    """Parse YOLO label file into list of (cls_id, cx, cy, w, h)."""
    if not lbl_path.is_file():
        return []
    boxes: list[YoloBox] = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cls_id = int(parts[0])
            cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            continue
        boxes.append((cls_id, cx, cy, w, h))
    return boxes


def _format_yolo_boxes(boxes: Iterable[YoloBox]) -> str:
    """Serialize YOLO boxes to standard normalized text lines."""
    lines = [
        f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
        for cls_id, cx, cy, w, h in boxes
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def _matches_source(stem: str, sources: set[str]) -> bool:
    """Check whether an image stem belongs to one of the given source prefixes."""
    return any(stem == src or stem.startswith(f"{src}_") for src in sources)


def generate_synthetic_train_split(
    train_img_dir: Path,
    train_lbl_dir: Path,
    cutouts: list[Cutout],
    pv_bg_sources: set[str],
    real_litter_sources: set[str],
    num_contextual: int = 2000,
    num_env_aug: int = 600,
    seed: int = 42,
    env_apply_prob: float = 0.55,
) -> dict[str, object]:
    """Generate contextual paste + environment-augmented images inside train dirs only."""
    rng = random.Random(seed)
    train_img_dir.mkdir(parents=True, exist_ok=True)
    train_lbl_dir.mkdir(parents=True, exist_ok=True)

    effects = list(ENV_EFFECT_WEIGHTS.keys())
    weights = [ENV_EFFECT_WEIGHTS[e] for e in effects]
    effect_counts: dict[str, int] = {e: 0 for e in effects}

    all_train_images = sorted(
        p
        for p in train_img_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in ALLOWED_IMAGE_EXTS
        and not p.stem.startswith(("syn_ctx_", "syn_env_"))
    )

    pv_bg_pool = [
        p for p in all_train_images if _matches_source(p.stem, pv_bg_sources)
    ]
    real_litter_pool: list[tuple[Path, list[YoloBox]]] = []
    for img_path in all_train_images:
        if not _matches_source(img_path.stem, real_litter_sources):
            continue
        boxes = _parse_yolo_label_file(train_lbl_dir / f"{img_path.stem}.txt")
        if any(b[0] == 2 for b in boxes):
            real_litter_pool.append((img_path, boxes))

    contextual_generated = 0
    total_pasted_boxes = 0

    if cutouts and pv_bg_pool and num_contextual > 0:
        for idx in range(num_contextual):
            saved = False
            for _ in range(5):
                bg_path = rng.choice(pv_bg_pool)
                boxes = _parse_yolo_label_file(
                    train_lbl_dir / f"{bg_path.stem}.txt"
                )
                try:
                    with Image.open(bg_path) as raw_bg:
                        canvas = ImageOps.exif_transpose(raw_bg).convert("RGB")
                except (OSError, ValueError):
                    continue

                n_paste = rng.randint(1, 4)
                pasted_here = 0
                for _ in range(n_paste):
                    cutout = rng.choice(cutouts)
                    canvas, new_box = place_cutout_contextual(
                        canvas, boxes, cutout, rng=rng
                    )
                    if new_box is not None:
                        boxes.append(new_box)
                        pasted_here += 1

                if pasted_here == 0:
                    continue

                if rng.random() < env_apply_prob:
                    effect = rng.choices(effects, weights=weights, k=1)[0]
                    canvas = apply_environment_transform(canvas, effect, rng)
                    effect_counts[effect] += 1

                out_stem = f"syn_ctx_{idx:05d}"
                canvas.save(
                    train_img_dir / f"{out_stem}.jpg",
                    format="JPEG",
                    quality=92,
                )
                (train_lbl_dir / f"{out_stem}.txt").write_text(
                    _format_yolo_boxes(boxes), encoding="utf-8"
                )
                contextual_generated += 1
                total_pasted_boxes += pasted_here
                saved = True
                break
            if not saved:
                continue

    env_aug_generated = 0
    if real_litter_pool and num_env_aug > 0:
        for idx in range(num_env_aug):
            src_img_path, src_boxes = rng.choice(real_litter_pool)
            try:
                with Image.open(src_img_path) as raw_img:
                    rgb = ImageOps.exif_transpose(raw_img).convert("RGB")
            except (OSError, ValueError):
                continue

            effect = rng.choices(effects, weights=weights, k=1)[0]
            aug_img = apply_environment_transform(rgb, effect, rng)
            effect_counts[effect] += 1

            out_stem = f"syn_env_{idx:05d}"
            aug_img.save(
                train_img_dir / f"{out_stem}.jpg",
                format="JPEG",
                quality=92,
            )
            (train_lbl_dir / f"{out_stem}.txt").write_text(
                _format_yolo_boxes(src_boxes), encoding="utf-8"
            )
            env_aug_generated += 1

    return {
        "contextual_generated": contextual_generated,
        "env_aug_generated": env_aug_generated,
        "total_pasted_boxes": total_pasted_boxes,
        "effect_counts": effect_counts,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate contextual & degraded synthetic litter training data."
    )
    parser.add_argument("--train-img-dir", type=Path, required=True)
    parser.add_argument("--train-lbl-dir", type=Path, required=True)
    parser.add_argument("--coco-json", type=Path, required=True)
    parser.add_argument("--coco-image-root", type=Path, required=True)
    parser.add_argument("--allowed-paths-file", type=Path, required=True)
    parser.add_argument(
        "--pv-bg-sources",
        nargs="+",
        default=["uci_no_garbage"],
    )
    parser.add_argument(
        "--real-litter-sources",
        nargs="+",
        default=[
            "uavvaste_zenodo",
            "plitterstreet",
            "taco_kaggle",
            "domestic_trash",
            "waste_detection_yolo",
            "garbage_dataset_plusyaml",
            "garbage_detection_6cls",
        ],
    )
    parser.add_argument("--num-contextual", type=int, default=2000)
    parser.add_argument("--num-env-aug", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-apply-prob", type=float, default=0.55)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    allowed_paths = {
        line.strip()
        for line in args.allowed_paths_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    cutouts = extract_coco_polygon_cutouts(
        coco_json_path=args.coco_json,
        image_root=args.coco_image_root,
        allowed_image_paths=allowed_paths,
    )
    stats = generate_synthetic_train_split(
        train_img_dir=args.train_img_dir,
        train_lbl_dir=args.train_lbl_dir,
        cutouts=cutouts,
        pv_bg_sources=set(args.pv_bg_sources),
        real_litter_sources=set(args.real_litter_sources),
        num_contextual=args.num_contextual,
        num_env_aug=args.num_env_aug,
        seed=args.seed,
        env_apply_prob=args.env_apply_prob,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
