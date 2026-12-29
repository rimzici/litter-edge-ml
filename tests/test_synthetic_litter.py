"""Unit tests for scripts/generate_synthetic_litter.py."""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageDraw
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_synthetic_litter import (  # noqa: E402
    Cutout,
    apply_environment_transform,
    extract_coco_polygon_cutouts,
    generate_synthetic_train_split,
    match_luminance_and_color,
    place_cutout_contextual,
)


def _make_solid_cutout(
    w: int = 48,
    h: int = 48,
    color: tuple[int, int, int, int] = (200, 60, 40, 255),
    source: str = "test_src",
    category: str = "can",
) -> Cutout:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle((4, 4, w - 5, h - 5), fill=color)
    return Cutout(image=img, source=source, category=category, orig_w=w, orig_h=h)


def _parse_labels(lbl_path: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        assert len(parts) == 5
        rows.append(
            (
                int(parts[0]),
                float(parts[1]),
                float(parts[2]),
                float(parts[3]),
                float(parts[4]),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# extract_coco_polygon_cutouts
# ---------------------------------------------------------------------------


def test_extract_coco_polygon_cutouts_enforces_allowed_paths_and_filters(
    tmp_path: Path,
) -> None:
    img_root = tmp_path / "coco_imgs"
    train_dir = img_root / "train_batch"
    val_dir = img_root / "val_batch"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    train_img = train_dir / "item.jpg"
    val_img = val_dir / "item.jpg"  # Same basename as train_img!
    Image.new("RGB", (600, 600), (120, 140, 160)).save(train_img)
    Image.new("RGB", (600, 600), (80, 90, 100)).save(val_img)

    coco = {
        "categories": [{"id": 1, "name": "plastic_bottle"}],
        "images": [
            {"id": 1, "file_name": "train_batch/item.jpg", "width": 600, "height": 600},
            {"id": 2, "file_name": "val_batch/item.jpg", "width": 600, "height": 600},
            {"id": 3, "file_name": "train_batch/missing.jpg", "width": 600, "height": 600},
        ],
        "annotations": [
            # Valid polygon (40x40) on allowed train image
            {
                "id": 10,
                "image_id": 1,
                "category_id": 1,
                "iscrowd": 0,
                "segmentation": [[50, 50, 90, 50, 90, 90, 50, 90]],
            },
            # Oversized polygon (560x300) -> should downscale to max_px=256
            {
                "id": 11,
                "image_id": 1,
                "category_id": 1,
                "iscrowd": 0,
                "segmentation": [[10, 100, 570, 100, 570, 400, 10, 400]],
            },
            # Tiny polygon (8x8 < min_px=16) -> skip
            {
                "id": 12,
                "image_id": 1,
                "category_id": 1,
                "iscrowd": 0,
                "segmentation": [[2, 2, 10, 2, 10, 10, 2, 10]],
            },
            # Crowd annotation -> skip
            {
                "id": 13,
                "image_id": 1,
                "category_id": 1,
                "iscrowd": 1,
                "segmentation": [[100, 100, 160, 100, 160, 160, 100, 160]],
            },
            # RLE dict -> skip
            {
                "id": 14,
                "image_id": 1,
                "category_id": 1,
                "iscrowd": 0,
                "segmentation": {"counts": [1, 2, 3], "size": [600, 600]},
            },
            # Corrupt polygon (too few points) -> skip
            {
                "id": 15,
                "image_id": 1,
                "category_id": 1,
                "iscrowd": 0,
                "segmentation": [[10, 10, 40, 40]],
            },
            # Valid polygon on disallowed VAL image (same basename!) -> MUST skip
            {
                "id": 16,
                "image_id": 2,
                "category_id": 1,
                "iscrowd": 0,
                "segmentation": [[50, 50, 150, 50, 150, 150, 50, 150]],
            },
            # Missing image file -> skip
            {
                "id": 17,
                "image_id": 3,
                "category_id": 1,
                "iscrowd": 0,
                "segmentation": [[50, 50, 150, 50, 150, 150, 50, 150]],
            },
        ],
    }
    coco_json = tmp_path / "annotations.json"
    coco_json.write_text(json.dumps(coco), encoding="utf-8")

    allowed = {train_img.resolve().as_posix()}
    cutouts = extract_coco_polygon_cutouts(
        coco_json_path=coco_json,
        image_root=img_root,
        allowed_image_paths=allowed,
        min_px=16,
        max_px=256,
        feather_radius=1.0,
    )

    assert len(cutouts) == 2
    assert all(c.image.mode == "RGBA" for c in cutouts)
    assert all(c.category == "plastic_bottle" for c in cutouts)
    assert cutouts[0].orig_w < 256 and cutouts[0].orig_h < 256
    assert max(cutouts[1].image.size) == 256
    assert cutouts[1].orig_w > 500

    # max_cutouts cap respected
    capped = extract_coco_polygon_cutouts(
        coco_json_path=coco_json,
        image_root=img_root,
        allowed_image_paths=allowed,
        max_cutouts=1,
    )
    assert len(capped) == 1


def test_extract_coco_polygon_cutouts_empty_allowed_returns_empty(
    tmp_path: Path,
) -> None:
    coco_json = tmp_path / "empty.json"
    coco_json.write_text(
        json.dumps({"categories": [], "images": [], "annotations": []}),
        encoding="utf-8",
    )
    assert extract_coco_polygon_cutouts(coco_json, tmp_path, set()) == []


# ---------------------------------------------------------------------------
# match_luminance_and_color
# ---------------------------------------------------------------------------


def test_match_luminance_and_color_shifts_opaque_rgb_and_preserves_alpha() -> None:
    cut = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
    arr = np.zeros((20, 20, 4), dtype=np.uint8)
    arr[5:15, 5:15] = [40, 40, 40, 255]
    arr[0:5, 0:5] = [10, 20, 30, 64]
    cut = Image.fromarray(arr, mode="RGBA")

    bg = Image.new("RGB", (20, 20), (140, 180, 220))
    matched = match_luminance_and_color(cut, bg, blend=0.5)

    out = np.asarray(matched)
    # Alpha preserved exactly
    assert np.array_equal(out[..., 3], arr[..., 3])
    # Opaque RGB shifted halfway from 40 toward (140, 180, 220) -> (90, 110, 130)
    assert np.allclose(out[10, 10, :3], [90, 110, 130], atol=1)


def test_match_luminance_and_color_handles_empty_alpha_and_zero_size() -> None:
    transparent = Image.new("RGBA", (10, 10), (100, 100, 100, 0))
    bg = Image.new("RGB", (10, 10), (200, 200, 200))
    res = match_luminance_and_color(transparent, bg, blend=0.5)
    assert res.size == (10, 10)
    assert np.array_equal(np.asarray(res), np.asarray(transparent))

    zero_bg = Image.new("RGB", (0, 0))
    solid = Image.new("RGBA", (10, 10), (50, 60, 70, 255))
    res_zero = match_luminance_and_color(solid, zero_bg, blend=0.5)
    assert np.array_equal(np.asarray(res_zero), np.asarray(solid))


# ---------------------------------------------------------------------------
# place_cutout_contextual
# ---------------------------------------------------------------------------


def test_place_cutout_contextual_near_pv_ground_edge_and_no_mutation() -> None:
    bg = Image.new("RGB", (640, 480), (110, 115, 110))
    bg_orig_bytes = bg.tobytes()
    pv_box = (0, 0.50, 0.45, 0.16, 0.40)  # y2 = 0.65, x1=0.42, x2=0.58
    boxes = [pv_box]
    cutout = _make_solid_cutout(60, 60)

    out_a, new_box_a = place_cutout_contextual(
        bg,
        boxes,
        cutout,
        rng=random.Random(123),
        contextual_prob=1.0,
        pv_iou_thresh=0.35,
    )
    out_b, new_box_b = place_cutout_contextual(
        bg,
        boxes,
        cutout,
        rng=random.Random(123),
        contextual_prob=1.0,
        pv_iou_thresh=0.35,
    )

    # Caller image not mutated
    assert bg.tobytes() == bg_orig_bytes
    assert len(boxes) == 1

    # Deterministic
    assert new_box_a is not None
    assert new_box_a == new_box_b
    assert out_a.tobytes() == out_b.tobytes()

    cls_id, cx, cy, w, h = new_box_a
    assert cls_id == 2
    assert 0.0 < cx < 1.0 and 0.0 < cy < 1.0
    assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0
    # Ground-edge region around y2=0.65 (allow small clamping shift from box height)
    assert 0.55 <= cy <= 0.80


def test_place_cutout_contextual_rejects_high_iou_overlap() -> None:
    bg = Image.new("RGB", (320, 320), (100, 100, 100))
    # Full-frame existing litter box guarantees IoU > 0 with any placed cutout
    existing = [(2, 0.5, 0.5, 1.0, 1.0)]
    cutout = _make_solid_cutout(40, 40)

    out, box = place_cutout_contextual(
        bg,
        existing,
        cutout,
        rng=random.Random(7),
        max_tries=6,
        litter_iou_thresh=0.0001,
    )
    assert box is None
    assert out.size == bg.size


# ---------------------------------------------------------------------------
# apply_environment_transform
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "effect",
    ["night_lowlight", "rain", "fog_haze", "shadow_band", "cctv_blur_jpeg"],
)
def test_apply_environment_transform_preserves_size_and_is_deterministic(
    effect: str,
) -> None:
    img = Image.new("RGB", (320, 240), (180, 170, 160))
    orig_bytes = img.tobytes()

    res1 = apply_environment_transform(img, effect, random.Random(99))
    res2 = apply_environment_transform(img, effect, random.Random(99))

    assert img.tobytes() == orig_bytes
    assert res1.mode == "RGB"
    assert res1.size == (320, 240)
    assert res1.tobytes() == res2.tobytes()
    assert res1.tobytes() != orig_bytes


def test_apply_environment_transform_physical_sanity_and_invalid_effect() -> None:
    bright = Image.new("RGB", (128, 128), (220, 220, 220))
    night = apply_environment_transform(bright, "night_lowlight", random.Random(1))
    assert np.asarray(night).mean() < np.asarray(bright).mean()

    dark = Image.new("RGB", (128, 128), (20, 20, 20))
    fog = apply_environment_transform(dark, "fog_haze", random.Random(1))
    assert np.asarray(fog).mean() > np.asarray(dark).mean()

    with pytest.raises(ValueError, match="Unknown environmental effect"):
        apply_environment_transform(bright, "snowstorm", random.Random(1))


# ---------------------------------------------------------------------------
# generate_synthetic_train_split
# ---------------------------------------------------------------------------


def test_generate_synthetic_train_split_isolated_from_val_test(
    tmp_path: Path,
) -> None:
    train_img = tmp_path / "images" / "train"
    train_lbl = tmp_path / "labels" / "train"
    val_img = tmp_path / "images" / "val"
    val_lbl = tmp_path / "labels" / "val"
    test_img = tmp_path / "images" / "test"
    test_lbl = tmp_path / "labels" / "test"
    for d in (train_img, train_lbl, val_img, val_lbl, test_img, test_lbl):
        d.mkdir(parents=True)

    # Train PV/BG images
    Image.new("RGB", (400, 300), (130, 130, 130)).save(
        train_img / "uci_no_garbage_001.jpg"
    )
    (train_lbl / "uci_no_garbage_001.txt").write_text(
        "0 0.500000 0.450000 0.150000 0.400000\n", encoding="utf-8"
    )

    # Train real litter image
    Image.new("RGB", (400, 300), (90, 100, 80)).save(
        train_img / "taco_kaggle_001.jpg"
    )
    (train_lbl / "taco_kaggle_001.txt").write_text(
        "2 0.300000 0.700000 0.080000 0.080000\n", encoding="utf-8"
    )

    # Corrupt sentinel files in val/test: would raise if ever opened!
    (val_img / "uci_no_garbage_val.jpg").write_bytes(b"NOT_AN_IMAGE")
    (val_lbl / "uci_no_garbage_val.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (test_img / "taco_kaggle_test.jpg").write_bytes(b"NOT_AN_IMAGE")
    (test_lbl / "taco_kaggle_test.txt").write_text("2 0.5 0.5 0.1 0.1\n")

    cutouts = [_make_solid_cutout(50, 50), _make_solid_cutout(40, 30)]

    stats = generate_synthetic_train_split(
        train_img_dir=train_img,
        train_lbl_dir=train_lbl,
        cutouts=cutouts,
        pv_bg_sources={"uci_no_garbage"},
        real_litter_sources={"taco_kaggle"},
        num_contextual=3,
        num_env_aug=4,
        seed=42,
        env_apply_prob=0.6,
    )

    assert stats["contextual_generated"] == 3
    assert stats["env_aug_generated"] == 4
    assert isinstance(stats["total_pasted_boxes"], int)
    assert stats["total_pasted_boxes"] >= 3
    effect_counts = stats["effect_counts"]
    assert isinstance(effect_counts, dict)
    assert sum(effect_counts.values()) >= 4

    ctx_imgs = sorted(train_img.glob("syn_ctx_*.jpg"))
    env_imgs = sorted(train_img.glob("syn_env_*.jpg"))
    assert len(ctx_imgs) == 3
    assert len(env_imgs) == 4

    for img_p in ctx_imgs:
        lbl_p = train_lbl / f"{img_p.stem}.txt"
        assert lbl_p.is_file()
        boxes = _parse_labels(lbl_p)
        # Original PV box + at least 1 pasted litter box
        assert any(b[0] == 0 for b in boxes)
        assert any(b[0] == 2 for b in boxes)
        for cls_id, cx, cy, w, h in boxes:
            assert cls_id in (0, 1, 2)
            assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
            assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0

    for img_p in env_imgs:
        lbl_p = train_lbl / f"{img_p.stem}.txt"
        assert lbl_p.is_file()
        boxes = _parse_labels(lbl_p)
        assert boxes == [(2, 0.3, 0.7, 0.08, 0.08)]

    # Val and test remain completely untouched
    assert (val_img / "uci_no_garbage_val.jpg").read_bytes() == b"NOT_AN_IMAGE"
    assert (test_img / "taco_kaggle_test.jpg").read_bytes() == b"NOT_AN_IMAGE"
    assert len(list(val_img.iterdir())) == 1
    assert len(list(test_img.iterdir())) == 1
