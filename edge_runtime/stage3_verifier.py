"""Async Stage-3 VLM crop verifier with 336x336 dual-crop and 4x zoom-panel builders."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass
import json
import logging
import os
import queue
import re
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

logger = logging.getLogger(__name__)

BoxXYXY = tuple[float, float, float, float]

STAGE3_SYSTEM_PROMPT = (
    "You are an edge littering verification judge. Inspect the provided before/after images "
    "centered on a suspected dropped object on the ground. Decide whether a real piece of "
    "trash/litter (wrapper, bottle, cup, paper, bag, can, debris) newly appeared and stayed. "
    "Reject shadows, reflections, blowing leaves, carried items, and headlight glare. "
    'Respond with STRICT JSON only: {"is_litter_drop": bool, "confidence": float, '
    '"item_type": str, "reason": str}.'
)


@dataclass(frozen=True)
class Stage3Verdict:
    """Structured Stage-3 verification result."""

    is_litter_drop: bool
    confidence: float
    item_type: str
    reason: str
    backend: str
    latency_ms: float
    parse_ok: bool


@dataclass(frozen=True)
class Stage3Job:
    """Verification job dispatched to the async Stage-3 worker queue."""

    event_id: str
    layout: str  # "dual_crop" | "zoom_panel"
    images_bgr: list[np.ndarray]
    metadata: dict[str, Any]


def _clamp_square_crop(
    frame_bgr: np.ndarray,
    box_xyxy: BoxXYXY,
    context_scale: float,
    min_side: int = 64,
    out_size: int = 336,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    cx = 0.5 * (float(box_xyxy[0]) + float(box_xyxy[2]))
    cy = 0.5 * (float(box_xyxy[1]) + float(box_xyxy[3]))
    bw = max(4.0, float(box_xyxy[2]) - float(box_xyxy[0]))
    bh = max(4.0, float(box_xyxy[3]) - float(box_xyxy[1]))
    side = int(round(max(float(min_side), max(bw, bh) * float(context_scale))))
    side = max(1, min(side, min(w, h)))
    x1 = max(0, min(int(round(cx - 0.5 * side)), w - side))
    y1 = max(0, min(int(round(cy - 0.5 * side)), h - side))
    crop = frame_bgr[y1 : y1 + side, x1 : x1 + side]
    return cv2.resize(crop, (int(out_size), int(out_size)), interpolation=cv2.INTER_LINEAR)


def build_dual_crop_pair(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    box_xyxy: BoxXYXY,
    size: int = 336,
    context_scale: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return two separate tight ``size x size`` crops (T_before, T_after) centered on the drop zone."""
    c_before = _clamp_square_crop(
        before_bgr, box_xyxy, context_scale=context_scale, min_side=96, out_size=size
    )
    c_after = _clamp_square_crop(
        after_bgr, box_xyxy, context_scale=context_scale, min_side=96, out_size=size
    )
    return c_before, c_after


def build_zoom_panel_grid(
    before_bgr: np.ndarray,
    drop_bgr: np.ndarray,
    after_bgr: np.ndarray,
    box_xyxy: BoxXYXY,
    size: int = 336,
    zoom_factor: float = 4.0,
) -> np.ndarray:
    """Build a ``size x size`` panel: TL=T_before, TR=T_drop, BL=T_after, BR=tight 4x litter zoom."""
    half = int(size // 2)
    rem = int(size - half)
    tl = _clamp_square_crop(before_bgr, box_xyxy, context_scale=4.5, min_side=128, out_size=half)
    tr = _clamp_square_crop(drop_bgr, box_xyxy, context_scale=4.5, min_side=128, out_size=rem)
    bl = _clamp_square_crop(after_bgr, box_xyxy, context_scale=4.5, min_side=128, out_size=half)
    # Dedicated tight zoom on the dropped object (~1.4x box width instead of 4.5x context)
    tight_scale = max(1.2, 5.6 / max(1.0, float(zoom_factor)))
    br = _clamp_square_crop(after_bgr, box_xyxy, context_scale=tight_scale, min_side=32, out_size=rem)

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[0:half, 0:half] = tl
    canvas[0:half, half:size] = tr
    canvas[half:size, 0:half] = bl
    canvas[half:size, half:size] = br
    # Crisp thin labels so VLMs know panel order
    for text, org in (("BEFORE", (4, 14)), ("DROP", (half + 4, 14)), ("AFTER", (4, half + 14)), ("ZOOM", (half + 4, half + 14))):
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1, cv2.LINE_AA)
    return canvas


def _encode_jpeg_b64(img_bgr: np.ndarray, quality: int = 90) -> str:
    ok, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode Stage-3 crop to JPEG.")
    return base64.b64encode(enc.tobytes()).decode("ascii")


def parse_vlm_verdict(raw_text: str, backend: str, latency_ms: float) -> Stage3Verdict:
    """Safely extract structured Stage3Verdict JSON from raw VLM response text."""
    text = (raw_text or "").strip()
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if match:
        try:
            payload = json.loads(match.group(0))
            if isinstance(payload, dict) and "is_litter_drop" in payload:
                conf = float(payload.get("confidence", 0.5))
                conf = max(0.0, min(1.0, conf))
                return Stage3Verdict(
                    is_litter_drop=bool(payload["is_litter_drop"]),
                    confidence=round(conf, 4),
                    item_type=str(payload.get("item_type", "unknown"))[:64],
                    reason=str(payload.get("reason", ""))[:240],
                    backend=backend,
                    latency_ms=round(float(latency_ms), 2),
                    parse_ok=True,
                )
        except (ValueError, TypeError):
            pass
    return Stage3Verdict(
        is_litter_drop=False,
        confidence=0.0,
        item_type="parse_error",
        reason=f"Unparseable VLM response: {text[:120]}",
        backend=backend,
        latency_ms=round(float(latency_ms), 2),
        parse_ok=False,
    )


class BaseStage3Client(ABC):
    """Abstract Stage-3 verification client."""

    backend_name: str = "base"

    @abstractmethod
    def verify(self, job: Stage3Job) -> Stage3Verdict:
        """Verify a Stage-3 job and return a structured verdict."""


class MockStage3Client(BaseStage3Client):
    """Deterministic offline pixel-diff verifier for Mac simulation & unit tests."""

    backend_name = "mock"

    def __init__(self, diff_thresh: float = 8.0) -> None:
        self.diff_thresh = float(diff_thresh)

    def verify(self, job: Stage3Job) -> Stage3Verdict:
        t0 = time.perf_counter()
        if len(job.images_bgr) >= 2:
            a = job.images_bgr[0].astype(np.float32)
            b = job.images_bgr[-1].astype(np.float32)
            if a.shape != b.shape:
                b = cv2.resize(b, (a.shape[1], a.shape[0]))
            diff = float(np.mean(np.abs(b - a)))
            is_drop = diff >= self.diff_thresh
            conf = max(0.05, min(0.99, diff / max(1.0, self.diff_thresh * 3.0)))
            reason = f"mock_mean_abs_diff={diff:.2f} (thresh={self.diff_thresh:.1f})"
        else:
            is_drop = True
            conf = 0.60
            reason = "mock_single_panel_accept"
        latency = (time.perf_counter() - t0) * 1000.0
        return Stage3Verdict(
            is_litter_drop=is_drop,
            confidence=round(conf, 4),
            item_type="litter" if is_drop else "none",
            reason=reason,
            backend=self.backend_name,
            latency_ms=round(latency, 2),
            parse_ok=True,
        )


class LocalVLMClient(BaseStage3Client):
    """Local Ollama or OpenAI-compatible VLM client (e.g. Qwen2-VL-2B / Qwen2.5-VL-3B)."""

    backend_name = "local_vlm"

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:11434/api/chat",
        model: str = "qwen2.5vl:3b",
        timeout_sec: float = 15.0,
    ) -> None:
        self.endpoint = str(endpoint)
        self.model = str(model)
        self.timeout_sec = float(timeout_sec)

    def verify(self, job: Stage3Job) -> Stage3Verdict:
        import httpx

        t0 = time.perf_counter()
        b64_imgs = [_encode_jpeg_b64(img) for img in job.images_bgr]
        try:
            if "/v1/chat/completions" in self.endpoint:
                content: list[dict[str, Any]] = [{"type": "text", "text": STAGE3_SYSTEM_PROMPT}]
                for b64 in b64_imgs:
                    content.append(
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                    )
                payload = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": content}],
                    "temperature": 0.0,
                }
                resp = httpx.post(self.endpoint, json=payload, timeout=self.timeout_sec)
                resp.raise_for_status()
                raw_text = resp.json()["choices"][0]["message"]["content"]
            else:
                payload = {
                    "model": self.model,
                    "stream": False,
                    "messages": [
                        {
                            "role": "user",
                            "content": STAGE3_SYSTEM_PROMPT,
                            "images": b64_imgs,
                        }
                    ],
                }
                resp = httpx.post(self.endpoint, json=payload, timeout=self.timeout_sec)
                resp.raise_for_status()
                raw_text = resp.json().get("message", {}).get("content", "")
            latency = (time.perf_counter() - t0) * 1000.0
            return parse_vlm_verdict(raw_text, backend=self.backend_name, latency_ms=latency)
        except Exception as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            return Stage3Verdict(
                is_litter_drop=False,
                confidence=0.0,
                item_type="error",
                reason=f"local_vlm error: {exc}"[:240],
                backend=self.backend_name,
                latency_ms=round(latency, 2),
                parse_ok=False,
            )


class CloudVLMClient(BaseStage3Client):
    """Cloud VLM client (Gemini generateContent or OpenAI-compatible endpoint via env API key)."""

    backend_name = "cloud_vlm"

    def __init__(
        self,
        endpoint: str = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent",
        model: str = "gemini-2.0-flash",
        api_key_env: str = "GEMINI_API_KEY",
        timeout_sec: float = 15.0,
    ) -> None:
        self.endpoint = str(endpoint)
        self.model = str(model)
        self.api_key_env = str(api_key_env)
        self.timeout_sec = float(timeout_sec)

    def verify(self, job: Stage3Job) -> Stage3Verdict:
        import httpx

        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            return Stage3Verdict(
                is_litter_drop=False,
                confidence=0.0,
                item_type="missing_key",
                reason=f"Environment variable {self.api_key_env} is not set.",
                backend=self.backend_name,
                latency_ms=0.0,
                parse_ok=False,
            )
        t0 = time.perf_counter()
        b64_imgs = [_encode_jpeg_b64(img) for img in job.images_bgr]
        try:
            if "generativelanguage.googleapis.com" in self.endpoint:
                parts: list[dict[str, Any]] = [{"text": STAGE3_SYSTEM_PROMPT}]
                for b64 in b64_imgs:
                    parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
                url = f"{self.endpoint}?key={api_key}"
                resp = httpx.post(url, json={"contents": [{"parts": parts}]}, timeout=self.timeout_sec)
                resp.raise_for_status()
                raw_text = (
                    resp.json()["candidates"][0]["content"]["parts"][0].get("text", "")
                )
            else:
                content: list[dict[str, Any]] = [{"type": "text", "text": STAGE3_SYSTEM_PROMPT}]
                for b64 in b64_imgs:
                    content.append(
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                    )
                resp = httpx.post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": self.model, "messages": [{"role": "user", "content": content}]},
                    timeout=self.timeout_sec,
                )
                resp.raise_for_status()
                raw_text = resp.json()["choices"][0]["message"]["content"]
            latency = (time.perf_counter() - t0) * 1000.0
            return parse_vlm_verdict(raw_text, backend=self.backend_name, latency_ms=latency)
        except Exception as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            return Stage3Verdict(
                is_litter_drop=False,
                confidence=0.0,
                item_type="error",
                reason=f"cloud_vlm error: {exc}"[:240],
                backend=self.backend_name,
                latency_ms=round(latency, 2),
                parse_ok=False,
            )


def create_stage3_client(
    backend: str = "mock",
    endpoint: str = "http://127.0.0.1:11434/api/chat",
    model: str = "qwen2.5vl:3b",
    api_key_env: str = "GEMINI_API_KEY",
    timeout_sec: float = 15.0,
) -> BaseStage3Client:
    key = backend.strip().lower()
    if key == "mock":
        return MockStage3Client()
    if key == "local_vlm":
        return LocalVLMClient(endpoint=endpoint, model=model, timeout_sec=timeout_sec)
    if key == "cloud_vlm":
        return CloudVLMClient(
            endpoint=endpoint, model=model, api_key_env=api_key_env, timeout_sec=timeout_sec
        )
    raise ValueError(f"Unknown Stage-3 backend {backend!r}. Expected mock, local_vlm, or cloud_vlm.")


class AsyncStage3Queue:
    """Non-blocking background worker queue for Stage-3 verification jobs."""

    def __init__(
        self,
        client: BaseStage3Client,
        on_result: Callable[[Stage3Job, Stage3Verdict], None],
        maxsize: int = 16,
    ) -> None:
        self.client = client
        self.on_result = on_result
        self._queue: queue.Queue[Stage3Job | None] = queue.Queue(maxsize=max(1, int(maxsize)))
        self._thread: threading.Thread | None = None
        self.dropped_jobs: int = 0
        self.processed_jobs: int = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._worker, name="Stage3Worker", daemon=True)
        self._thread.start()

    def stop(self, timeout_sec: float = 5.0) -> None:
        if self._thread is None:
            return
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        self._thread.join(timeout=timeout_sec)
        self._thread = None

    def submit(self, job: Stage3Job) -> bool:
        """Enqueue a job without stalling Stage 2; returns False if queue is full."""
        try:
            self._queue.put_nowait(job)
            return True
        except queue.Full:
            self.dropped_jobs += 1
            logger.warning("Stage-3 queue full; dropped job %s", job.event_id)
            return False

    def wait_idle(self, timeout_sec: float = 5.0) -> None:
        """Wait until queued items finish processing (useful in tests/shutdown)."""
        deadline = time.monotonic() + float(timeout_sec)
        while not self._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.02)
        self._queue.join()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                verdict = self.client.verify(item)
                self.processed_jobs += 1
                self.on_result(item, verdict)
            except Exception as exc:
                logger.exception("Stage-3 worker error: %s", exc)
            finally:
                self._queue.task_done()
