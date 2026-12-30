"""Unit tests for shadow-filtered MOG2 static-background diff catcher."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.static_diff_catcher import (
    StaticDiffCatcher,
    StaticDiffConfig,
    compute_frame_luma,
    passes_shadow_chroma_or_grad_filter,
)


def _make_road_frame(h: int = 240, w: int = 320, base_bgr: tuple[int, int, int] = (100, 100, 100)) -> np.ndarray:
    frame = np.full((h, w, 3), base_bgr, dtype=np.uint8)
    # Subtle road speckles so gradients aren't degenerate
    rng = np.random.default_rng(42)
    noise = rng.integers(-3, 4, size=(h, w, 3), dtype=np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def test_compute_frame_luma_returns_median_gray() -> None:
    dark = np.full((64, 64, 3), 20, dtype=np.uint8)
    bright = np.full((64, 64, 3), 200, dtype=np.uint8)
    assert abs(compute_frame_luma(dark) - 20.0) < 1.0
    assert abs(compute_frame_luma(bright) - 200.0) < 1.0


def test_shadow_filter_rejects_pure_darkening_shadow() -> None:
    bg = np.full((120, 160, 3), (120, 120, 120), dtype=np.uint8)
    cur = bg.copy()
    # Uniform darkened shadow patch — luminance drops, zero hue/saturation shift, minimal edge
    cur[40:70, 50:90] = (90, 90, 90)
    # Interior crop avoids outer boundary edge of synthetic box
    assert passes_shadow_chroma_or_grad_filter(
        cur, bg, (53.0, 43.0, 87.0, 67.0), min_chroma_delta=8.0, min_grad_delta=10.0
    ) is False


def test_shadow_filter_accepts_colored_wrapper_and_textured_object() -> None:
    bg = np.full((120, 160, 3), (110, 110, 110), dtype=np.uint8)
    # Colored wrapper (chroma shift)
    cur_color = bg.copy()
    cur_color[40:70, 50:85] = (20, 40, 220)
    assert passes_shadow_chroma_or_grad_filter(
        cur_color, bg, (50.0, 40.0, 85.0, 70.0), min_chroma_delta=8.0, min_grad_delta=10.0
    ) is True

    # Grayscale crumpled paper with internal texture/edges (gradient shift)
    cur_tex = bg.copy()
    for y in range(40, 70, 4):
        cv2.line(cur_tex, (50, y), (85, y + 2), (240, 240, 240), 2)
    assert passes_shadow_chroma_or_grad_filter(
        cur_tex, bg, (50.0, 40.0, 85.0, 70.0), min_chroma_delta=8.0, min_grad_delta=10.0
    ) is True


def test_static_diff_catcher_detects_new_colored_object_and_pauses_on_luma_jump() -> None:
    cfg = StaticDiffConfig(
        history=100,
        var_threshold=20.0,
        min_area_px=100,
        max_area_frac=0.1,
        min_chroma_delta=8.0,
        min_grad_delta=10.0,
        init_frames=5,
        luma_freeze_delta=15.0,
        aec_settle_sec=0.5,
    )
    catcher = StaticDiffCatcher(cfg)
    base = _make_road_frame()

    # Warm up background
    for i in range(15):
        boxes, paused, _luma = catcher.update(base, timestamp_s=i * 0.1)
        assert not paused
        assert boxes == []

    # Drop a bright red wrapper
    dropped = base.copy()
    dropped[100:125, 140:170] = (15, 25, 230)
    boxes, paused, _luma = catcher.update(dropped, timestamp_s=2.0)
    assert not paused
    assert len(boxes) >= 1
    assert any(135 <= b[0] <= 150 and 95 <= b[1] <= 110 for b in boxes)

    # Sudden illumination step (simulating Night LED turning on) triggers 0.5s pause
    bright = np.clip(dropped.astype(np.int16) + 60, 0, 255).astype(np.uint8)
    boxes_j, paused_j, _ = catcher.update(bright, timestamp_s=2.1)
    assert paused_j is True
    assert boxes_j == []

    # Still paused at 2.4s (< 2.1 + 0.5)
    boxes_p, paused_p, _ = catcher.update(bright, timestamp_s=2.4)
    assert paused_p is True
    assert boxes_p == []

    # Resumes after settle window at 2.7s
    _boxes_r, paused_r, _ = catcher.update(bright, timestamp_s=2.7)
    assert paused_r is False
