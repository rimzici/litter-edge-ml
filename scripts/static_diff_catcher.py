"""Shadow-filtered static-camera MOG2 background difference catcher."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

BoxXYXY = tuple[float, float, float, float]


@dataclass(frozen=True)
class StaticDiffConfig:
    """Configuration for shadow-filtered static background diff detection."""

    history: int = 300
    var_threshold: float = 25.0
    min_area_px: int = 120
    max_area_frac: float = 0.08
    min_chroma_delta: float = 8.0
    min_grad_delta: float = 10.0
    morph_kernel: int = 3
    luma_freeze_delta: float = 15.0
    aec_settle_sec: float = 0.5
    bg_ema_alpha: float = 0.01
    init_frames: int = 5


def compute_frame_luma(frame_bgr: np.ndarray) -> float:
    """Return median grayscale luminance in [0, 255]."""
    if frame_bgr is None or frame_bgr.size == 0:
        return 0.0
    gray = (
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if frame_bgr.ndim == 3 and frame_bgr.shape[2] >= 3
        else frame_bgr
    )
    return float(np.median(gray))


def passes_shadow_chroma_or_grad_filter(
    frame_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    box_xyxy: BoxXYXY,
    min_chroma_delta: float = 8.0,
    min_grad_delta: float = 10.0,
) -> bool:
    """Accept a foreground blob iff HSV chroma delta OR Sobel gradient delta clears threshold.

    Pure darkening shadows and flat illumination washes change luminance without shifting
    hue/saturation or introducing new edge gradients, so both checks reject them.
    """
    if frame_bgr.shape[:2] != bg_bgr.shape[:2]:
        raise ValueError("frame_bgr and bg_bgr must share spatial dimensions.")
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(math.floor(box_xyxy[0]))))
    y1 = max(0, min(h - 1, int(math.floor(box_xyxy[1]))))
    x2 = max(x1 + 1, min(w, int(math.ceil(box_xyxy[2]))))
    y2 = max(y1 + 1, min(h, int(math.ceil(box_xyxy[3]))))

    crop_cur = frame_bgr[y1:y2, x1:x2]
    crop_bg = bg_bgr[y1:y2, x1:x2]
    if crop_cur.size == 0 or crop_bg.size == 0:
        return False

    # 1. Chroma delta on HSV Hue (circular) and Saturation
    hsv_cur = cv2.cvtColor(crop_cur, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv_bg = cv2.cvtColor(crop_bg, cv2.COLOR_BGR2HSV).astype(np.float32)
    dh = np.abs(hsv_cur[:, :, 0] - hsv_bg[:, :, 0])
    dh = np.minimum(dh, 180.0 - dh)
    ds = np.abs(hsv_cur[:, :, 1] - hsv_bg[:, :, 1])
    # Weight saturation shift and circular hue delta (only reliable where either side has color)
    sat_mask = np.maximum(hsv_cur[:, :, 1], hsv_bg[:, :, 1]) > 25.0
    mean_dh = float(np.mean(dh[sat_mask])) if np.any(sat_mask) else 0.0
    mean_ds = float(np.mean(ds))
    chroma_delta = max(mean_dh, mean_ds)

    if chroma_delta >= float(min_chroma_delta):
        return True

    # 2. Gradient magnitude delta (texture / edge introduction)
    gray_cur = cv2.cvtColor(crop_cur, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_bg = cv2.cvtColor(crop_bg, cv2.COLOR_BGR2GRAY).astype(np.float32)

    cur_gx = cv2.Sobel(gray_cur, cv2.CV_32F, 1, 0, ksize=3)
    cur_gy = cv2.Sobel(gray_cur, cv2.CV_32F, 0, 1, ksize=3)
    bg_gx = cv2.Sobel(gray_bg, cv2.CV_32F, 1, 0, ksize=3)
    bg_gy = cv2.Sobel(gray_bg, cv2.CV_32F, 0, 1, ksize=3)

    mag_cur = cv2.magnitude(cur_gx, cur_gy)
    mag_bg = cv2.magnitude(bg_gx, bg_gy)
    grad_delta = float(np.mean(np.abs(mag_cur - mag_bg)))
    return grad_delta >= float(min_grad_delta)


class StaticDiffCatcher:
    """Class-agnostic MOG2 foreground detector with shadow, chroma/gradient, and AEC guards."""

    def __init__(self, config: StaticDiffConfig | None = None) -> None:
        self.config = config or StaticDiffConfig()
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=int(self.config.history),
            varThreshold=float(self.config.var_threshold),
            detectShadows=True,
        )
        ksize = max(1, int(self.config.morph_kernel))
        if ksize % 2 == 0:
            ksize += 1
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        self._bg_ema: np.ndarray | None = None
        self._prev_luma: float | None = None
        self._pause_until_s: float = -float("inf")
        self._frame_count: int = 0

    def reset(self) -> None:
        """Reset MOG2 model, EMA background image, and AEC pause state."""
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=int(self.config.history),
            varThreshold=float(self.config.var_threshold),
            detectShadows=True,
        )
        self._bg_ema = None
        self._prev_luma = None
        self._pause_until_s = -float("inf")
        self._frame_count = 0

    def notify_exposure_change(self, timestamp_s: float) -> None:
        """Pause background adaptation and diff emission while camera AEC settles."""
        self._pause_until_s = max(
            self._pause_until_s, float(timestamp_s) + float(self.config.aec_settle_sec)
        )

    def get_background_bgr(self) -> np.ndarray | None:
        """Return uint8 copy of current EMA background image, if initialized."""
        if self._bg_ema is None:
            return None
        return np.clip(self._bg_ema, 0, 255).astype(np.uint8)

    def update(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: float,
        external_pause_until_s: float | None = None,
    ) -> tuple[list[BoxXYXY], bool, float]:
        """Process one BGR frame and return ``(filtered_boxes, is_paused, frame_luma)``."""
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Expected HWC BGR uint8 frame.")

        h, w = frame_bgr.shape[:2]
        frame_area = float(h * w)
        max_area = float(self.config.max_area_frac) * frame_area
        min_area = float(self.config.min_area_px)

        luma = compute_frame_luma(frame_bgr)
        if (
            self._prev_luma is not None
            and abs(luma - self._prev_luma) >= float(self.config.luma_freeze_delta)
        ):
            self.notify_exposure_change(timestamp_s)
        self._prev_luma = luma

        effective_pause_until = max(
            self._pause_until_s,
            float(external_pause_until_s) if external_pause_until_s is not None else -float("inf"),
        )
        is_paused = float(timestamp_s) < effective_pause_until

        frame_f32 = frame_bgr.astype(np.float32)
        if self._bg_ema is None or self._bg_ema.shape != frame_f32.shape:
            self._bg_ema = frame_f32.copy()

        fg_mask = self._mog2.apply(frame_bgr, learningRate=0.0 if is_paused else -1.0)
        self._frame_count += 1

        # Snapshot background before updating EMA so new blobs compare against prior scene
        bg_snapshot = np.clip(self._bg_ema, 0, 255).astype(np.uint8)

        if is_paused or self._frame_count <= int(self.config.init_frames):
            if not is_paused:
                cv2.accumulateWeighted(frame_f32, self._bg_ema, alpha=0.25)
            return ([], is_paused, luma)

        # Keep only strict foreground (255); discard MOG2 shadows (127)
        binary = np.where(fg_mask == 255, 255, 0).astype(np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self._kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self._kernel)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[BoxXYXY] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw <= 1 or bh <= 1:
                continue
            box: BoxXYXY = (float(x), float(y), float(x + bw), float(y + bh))
            if passes_shadow_chroma_or_grad_filter(
                frame_bgr=frame_bgr,
                bg_bgr=bg_snapshot,
                box_xyxy=box,
                min_chroma_delta=self.config.min_chroma_delta,
                min_grad_delta=self.config.min_grad_delta,
            ):
                boxes.append(box)

        cv2.accumulateWeighted(frame_f32, self._bg_ema, alpha=float(self.config.bg_ema_alpha))
        return (boxes, False, luma)
