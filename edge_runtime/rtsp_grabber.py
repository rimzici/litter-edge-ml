"""Zero-lag threaded RTSP / camera / video frame grabber with freeze watchdog."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class ZeroLagFrameGrabber:
    """Keeps only the newest frame in a 1-slot buffer and reconnects on stream freeze."""

    def __init__(
        self,
        source: str | int,
        freeze_timeout_sec: float = 5.0,
        loop_file: bool = False,
        target_fps: float | None = None,
    ) -> None:
        self.source = source
        self.freeze_timeout_sec = float(freeze_timeout_sec)
        self.loop_file = bool(loop_file)
        self.target_fps = float(target_fps) if target_fps is not None and target_fps > 0 else None

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: tuple[np.ndarray, float, int] | None = None
        self._last_frame_mono: float = 0.0
        self._frame_idx: int = 0
        self._eof: bool = False
        self.reconnect_count: int = 0
        self.video_fps: float = 15.0

    def _open_capture(self) -> Any:
        import cv2

        src_str = str(self.source)
        if src_str.lower().startswith("rtsp://"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            cap = cv2.VideoCapture(src_str, cv2.CAP_FFMPEG)
        elif src_str.isdigit():
            cap = cv2.VideoCapture(int(src_str))
        else:
            cap = cv2.VideoCapture(src_str)
        if cap is not None and cap.isOpened():
            fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if 1.0 <= fps_raw <= 120.0:
                self.video_fps = fps_raw
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
        return cap

    def start(self) -> None:
        """Start the background capture thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._eof = False
        self._last_frame_mono = time.monotonic()
        self._thread = threading.Thread(target=self._run_loop, name="ZeroLagGrabber", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the background capture thread cleanly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def is_eof(self) -> bool:
        return self._eof

    def seconds_since_last_frame(self) -> float:
        if self._last_frame_mono <= 0.0:
            return 0.0
        return max(0.0, time.monotonic() - self._last_frame_mono)

    def read_latest(self, last_seen_idx: int = -1) -> tuple[np.ndarray, float, int] | None:
        """Return newest frame tuple ``(frame_bgr, timestamp_s, frame_idx)`` if newer than ``last_seen_idx``."""
        with self._lock:
            if self._latest is None:
                return None
            frame, ts, idx = self._latest
            if idx <= last_seen_idx:
                return None
            return frame.copy(), ts, idx

    def _run_loop(self) -> None:
        import cv2

        cap = self._open_capture()
        is_stream = isinstance(self.source, int) or str(self.source).isdigit() or str(self.source).lower().startswith(("rtsp://", "http://", "https://"))
        min_interval = (1.0 / self.target_fps) if self.target_fps is not None else 0.0
        last_push = 0.0

        try:
            while not self._stop_event.is_set():
                now_mono = time.monotonic()
                if cap is None or not cap.isOpened():
                    if not is_stream:
                        self._eof = True
                        break
                    self.reconnect_count += 1
                    time.sleep(0.5)
                    cap = self._open_capture()
                    continue

                if is_stream and (now_mono - self._last_frame_mono) >= self.freeze_timeout_sec:
                    logger.warning(
                        "Stream freeze detected (%.1fs >= %.1fs); reconnecting %s",
                        now_mono - self._last_frame_mono,
                        self.freeze_timeout_sec,
                        self.source,
                    )
                    self.reconnect_count += 1
                    cap.release()
                    cap = self._open_capture()
                    self._last_frame_mono = time.monotonic()
                    continue

                ok, frame = cap.read()
                if not ok or frame is None:
                    if not is_stream:
                        if self.loop_file:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        self._eof = True
                        break
                    time.sleep(0.05)
                    continue

                cur_mono = time.monotonic()
                if min_interval > 0.0 and (cur_mono - last_push) < min_interval:
                    continue
                last_push = cur_mono
                self._last_frame_mono = cur_mono

                with self._lock:
                    self._frame_idx += 1
                    ts = cur_mono if is_stream else (self._frame_idx / max(1.0, self.video_fps))
                    self._latest = (frame, ts, self._frame_idx)
        finally:
            if cap is not None:
                cap.release()
