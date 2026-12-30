"""In-memory JPEG frame ring buffer (zero SD wear) with .mp4 clip export."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np


class FrameRingBuffer:
    """Thread-safe bounded RAM ring buffer storing JPEG-compressed BGR frames."""

    def __init__(
        self,
        max_seconds: float = 10.0,
        max_frames: int = 150,
        jpeg_quality: int = 85,
    ) -> None:
        self.max_seconds = float(max_seconds)
        self.max_frames = int(max(1, max_frames))
        self.jpeg_quality = int(max(30, min(100, jpeg_quality)))
        self._lock = threading.Lock()
        self._buf: deque[tuple[float, bytes, tuple[int, int]]] = deque()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def push(self, frame_bgr: np.ndarray, timestamp_s: float) -> None:
        """Compress and append a BGR frame while pruning expired entries."""
        ok, enc = cv2.imencode(
            ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        )
        if not ok:
            return
        h, w = frame_bgr.shape[:2]
        ts = float(timestamp_s)
        with self._lock:
            self._buf.append((ts, enc.tobytes(), (w, h)))
            cutoff = ts - self.max_seconds
            while len(self._buf) > self.max_frames or (self._buf and self._buf[0][0] < cutoff):
                self._buf.popleft()

    def _decode(self, raw_bytes: bytes) -> np.ndarray | None:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def get_frame_near(self, target_ts: float) -> np.ndarray | None:
        """Return decoded BGR frame whose timestamp is closest to ``target_ts``."""
        with self._lock:
            if not self._buf:
                return None
            _ts, raw, _wh = min(self._buf, key=lambda item: abs(item[0] - float(target_ts)))
        return self._decode(raw)

    def export_clip(
        self,
        start_ts: float,
        end_ts: float,
        out_mp4_path: str | Path,
        fps: float = 10.0,
    ) -> Path | None:
        """Write buffered frames in ``[start_ts, end_ts]`` to an ``.mp4`` file."""
        with self._lock:
            selected = [
                (ts, raw, wh)
                for ts, raw, wh in self._buf
                if float(start_ts) <= ts <= float(end_ts)
            ]
        if not selected:
            return None

        out_path = Path(out_mp4_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        w, h = selected[0][2]
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            max(1.0, float(fps)),
            (w, h),
        )
        if not writer.isOpened():
            return None
        try:
            for _ts, raw, _wh in selected:
                frame = self._decode(raw)
                if frame is None:
                    continue
                if frame.shape[1] != w or frame.shape[0] != h:
                    frame = cv2.resize(frame, (w, h))
                writer.write(frame)
        finally:
            writer.release()
        return out_path
