"""Main composable edge runtime pipeline uniting Stage 2, Night LED, Stage 3, and EventStore."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import logging
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from edge_runtime.config import ConfigStore, RuntimeConfig
from edge_runtime.event_store import EventStore
from edge_runtime.led_controller import BaseLEDController, MockLEDController, PiGPIOLEDController
from edge_runtime.ring_buffer import FrameRingBuffer
from edge_runtime.rtsp_grabber import ZeroLagFrameGrabber
from edge_runtime.stage3_verifier import (
    AsyncStage3Queue,
    Stage3Job,
    Stage3Verdict,
    build_dual_crop_pair,
    build_zoom_panel_grid,
    create_stage3_client,
)
from scripts.detectors import create_detector_from_profile, load_model_profile
from scripts.eval_inference_tuning import PredBox, class_aware_nms_xyxy, compute_iou_xyxy, map_tile_boxes_to_global
from scripts.live_litter_detector import (
    AlertEvent,
    LitterEventEngine,
    SimpleIoUTracker,
    TrackObs,
    extract_actor_ground_crops,
    parse_actor_classes,
    render_hud,
)
from scripts.static_diff_catcher import StaticDiffCatcher

logger = logging.getLogger(__name__)


class EdgeRuntimePipeline:
    """Runs continuous Stage-2 detection + Night LED + async Stage-3 verification + MJPEG output."""

    def __init__(
        self,
        source: str | int,
        config_store: ConfigStore,
        event_store: EventStore,
        *,
        use_pi_gpio: bool = False,
        loop_file: bool = False,
        max_frames: int | None = None,
    ) -> None:
        self.source = source
        self.config_store = config_store
        self.event_store = event_store
        self.use_pi_gpio = bool(use_pi_gpio)
        self.loop_file = bool(loop_file)
        self.max_frames = max_frames

        cfg = config_store.config
        self.grabber = ZeroLagFrameGrabber(source=source, loop_file=loop_file)
        self.ring_buffer = FrameRingBuffer(max_seconds=10.0, max_frames=150, jpeg_quality=82)
        self.led: BaseLEDController = (
            PiGPIOLEDController(
                pin=cfg.led.gpio_pin,
                hold_sec=cfg.led.hold_sec,
                night_start_hour=cfg.led.night_start_hour,
                night_end_hour=cfg.led.night_end_hour,
                override_mode=cfg.led.override_mode,
            )
            if use_pi_gpio
            else MockLEDController(
                hold_sec=cfg.led.hold_sec,
                night_start_hour=cfg.led.night_start_hour,
                night_end_hour=cfg.led.night_end_hour,
                override_mode=cfg.led.override_mode,
                simulate_brighten_gain=cfg.led.simulate_brighten_gain,
                apply_visual_sim=cfg.led.simulate_night,
            )
        )
        self.diff_catcher = StaticDiffCatcher()
        self.engine = LitterEventEngine(
            warmup_sec=cfg.warmup_sec,
            tier1_sec=cfg.tier1_sec,
            tier2_sec=cfg.tier2_sec,
            vehicle_wake_sec=cfg.vehicle_wake_sec,
            roi_polygon=[(float(p[0]), float(p[1])) for p in cfg.roi_polygon] if cfg.roi_polygon else None,
            litter_conf_thresh=cfg.litter_conf,
            actor_conf_thresh=cfg.conf,
            actor_classes=parse_actor_classes(cfg.actor_classes),
        )
        self.fallback_tracker = SimpleIoUTracker()
        self.zoom_tracker = SimpleIoUTracker(start_id=100_000)

        s3_client = create_stage3_client(
            backend=cfg.stage3.backend,
            endpoint=cfg.stage3.endpoint,
            model=cfg.stage3.model,
            api_key_env=cfg.stage3.api_key_env,
            timeout_sec=cfg.stage3.timeout_sec,
        )
        self.stage3_queue = AsyncStage3Queue(client=s3_client, on_result=self._handle_stage3_verdict)

        self._active_profile: str = cfg.profile
        self._active_use_onnx: bool = bool(cfg.use_onnx)
        prof = load_model_profile(cfg.profile)
        self._imgsz: int = int(prof.get("imgsz", 640))
        self._detector = create_detector_from_profile(
            cfg.profile,
            use_onnx=cfg.use_onnx,
            device="cpu" if cfg.use_onnx else cfg.device,
        )

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._frame_count: int = 0
        self._fps_ema: float = 0.0
        self._active_alerts: list[AlertEvent] = []
        self._pending_count: int = 0
        self._confirmed_count: int = 0
        self._rejected_count: int = 0

    def get_status(self) -> dict[str, Any]:
        return {
            "profile": self._active_profile,
            "use_onnx": self._active_use_onnx,
            "frames": self._frame_count,
            "fps": round(self._fps_ema, 2),
            "led_on": self.led.is_on,
            "led_override": self.led.override_mode,
            "led_transitions": len(self.led.transitions),
            "reconnect_count": self.grabber.reconnect_count,
            "ring_buffer_frames": len(self.ring_buffer),
            "stage3_pending": self._pending_count,
            "stage3_processed": self.stage3_queue.processed_jobs,
            "confirmed_events": self._confirmed_count,
            "rejected_events": self._rejected_count,
        }

    def get_latest_jpeg(self) -> bytes | None:
        with self._frame_lock:
            return self._latest_jpeg

    def _apply_hot_config(self, cfg: RuntimeConfig, frame_w: int, frame_h: int) -> None:
        self.engine.litter_conf_thresh = float(cfg.litter_conf)
        self.engine.actor_conf_thresh = float(cfg.conf)
        self.engine.actor_classes = parse_actor_classes(cfg.actor_classes)
        self.engine.vehicle_wake_sec = float(cfg.vehicle_wake_sec)
        self.led.hold_sec = float(cfg.led.hold_sec)
        self.led.set_override(cfg.led.override_mode)
        if isinstance(self.led, MockLEDController):
            self.led.apply_visual_sim = bool(cfg.led.simulate_night)
        if cfg.roi_polygon and len(cfg.roi_polygon) >= 3:
            pts = [(float(p[0]), float(p[1])) for p in cfg.roi_polygon if len(p) >= 2]
            is_norm = all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in pts)
            self.engine.roi_polygon = (
                [(x * frame_w, y * frame_h) for x, y in pts] if is_norm else pts
            )
        else:
            self.engine.roi_polygon = None

    def _handle_stage3_verdict(self, job: Stage3Job, verdict: Stage3Verdict) -> None:
        record = {
            **job.metadata,
            "stage3_verdict": asdict(verdict),
        }
        self._pending_count = max(0, self._pending_count - 1)
        if verdict.is_litter_drop:
            self._confirmed_count += 1
            self.event_store.add_confirmed_event(record)
        else:
            # NEVER auto-ingest into hard_negatives — strictly stage in review_queue for human click
            self._rejected_count += 1
            self.event_store.add_review_item(record)

    def _dispatch_event(
        self,
        ev: AlertEvent,
        frame_bgr: np.ndarray,
        cfg: RuntimeConfig,
    ) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        event_id = f"ev_{stamp}_{ev.litter_track_id}"
        before_frame = self.ring_buffer.get_frame_near(ev.timestamp_s - 3.5)
        if before_frame is None:
            before_frame = frame_bgr
        drop_frame = self.ring_buffer.get_frame_near(ev.timestamp_s - 1.0) or frame_bgr

        clip_rel = f"media/{event_id}.mp4"
        self.ring_buffer.export_clip(
            start_ts=ev.timestamp_s - 4.0,
            end_ts=ev.timestamp_s + 1.0,
            out_mp4_path=self.event_store.root_dir / clip_rel,
            fps=min(15.0, max(5.0, self.grabber.video_fps)),
        )

        metadata: dict[str, Any] = {
            "event_id": event_id,
            **asdict(ev),
            "clip_path": clip_rel,
        }

        layout = cfg.stage3.layout
        images_bgr: list[np.ndarray] = []
        if layout == "zoom_panel":
            panel = build_zoom_panel_grid(
                before_frame, drop_frame, frame_bgr, ev.xyxy, size=cfg.stage3.crop_size
            )
            panel_rel = f"media/{event_id}_panel.jpg"
            cv2.imwrite(str(self.event_store.root_dir / panel_rel), panel)
            metadata["panel_path"] = panel_rel
            images_bgr = [panel]
        else:
            c_before, c_after = build_dual_crop_pair(
                before_frame, frame_bgr, ev.xyxy, size=cfg.stage3.crop_size
            )
            b_rel = f"media/{event_id}_before.jpg"
            a_rel = f"media/{event_id}_after.jpg"
            cv2.imwrite(str(self.event_store.root_dir / b_rel), c_before)
            cv2.imwrite(str(self.event_store.root_dir / a_rel), c_after)
            metadata["crop_before_path"] = b_rel
            metadata["crop_after_path"] = a_rel
            images_bgr = [c_before, c_after]

        should_verify = cfg.stage3.enabled and (
            ev.requires_stage3 or not cfg.stage3.only_for_flagged
        )
        if should_verify:
            self._pending_count += 1
            self.stage3_queue.submit(
                Stage3Job(
                    event_id=event_id,
                    layout=layout,
                    images_bgr=images_bgr,
                    metadata=metadata,
                )
            )
        else:
            self._confirmed_count += 1
            self.event_store.add_confirmed_event(metadata)

    def run_blocking(self) -> int:
        """Run the pipeline loop on the current thread until EOF, max_frames, or stop()."""
        self._stop_event.clear()
        self.grabber.start()
        self.stage3_queue.start()
        last_seen_idx = -1
        prev_wall = time.perf_counter()

        try:
            while not self._stop_event.is_set():
                if self.max_frames is not None and self._frame_count >= int(self.max_frames):
                    break

                item = self.grabber.read_latest(last_seen_idx=last_seen_idx)
                if item is None:
                    if self.grabber.is_eof():
                        break
                    time.sleep(0.01)
                    continue

                raw_frame_bgr, ts, frame_idx = item
                last_seen_idx = frame_idx

                self.config_store.reload_if_changed()
                cfg = self.config_store.config
                fh, fw = raw_frame_bgr.shape[:2]
                self._apply_hot_config(cfg, fw, fh)

                # Apply simulated night dimming/LED brightening on Mac if enabled
                frame_bgr = self.led.simulate_frame(raw_frame_bgr)
                self.ring_buffer.push(frame_bgr, ts)

                actor_classes = self.engine.actor_classes
                base_conf = min(cfg.conf, cfg.litter_conf)
                tracked = self._detector.track_frame(frame_bgr, imgsz=self._imgsz, conf=base_conf)
                if tracked is not None:
                    observations = [
                        TrackObs(track_id=int(tid), cls_id=int(cid), xyxy=(x1, y1, x2, y2), conf=float(cf))
                        for tid, cid, x1, y1, x2, y2, cf in tracked
                        if (cid not in (0, 1) or cid in actor_classes)
                        and cf >= (cfg.litter_conf if cid == 2 else cfg.conf)
                        and x2 > x1
                        and y2 > y1
                    ]
                else:
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    preds = self._detector.predict_one(rgb, imgsz=self._imgsz, conf=base_conf)
                    filtered: list[PredBox] = [
                        (int(cid), x1, y1, x2, y2, float(cf))
                        for cid, x1, y1, x2, y2, cf in preds
                        if (cid not in (0, 1) or cid in actor_classes)
                        and cf >= (cfg.litter_conf if cid == 2 else cfg.conf)
                        and x2 > x1
                        and y2 > y1
                    ]
                    observations = self.fallback_tracker.update(filtered)

                if cfg.zoom_cascade:
                    actor_boxes = [obs.xyxy for obs in observations if obs.cls_id in actor_classes]
                    crops_coords = extract_actor_ground_crops(fw, fh, actor_boxes) if actor_boxes else []
                    if crops_coords:
                        crop_rgbs = [
                            cv2.cvtColor(frame_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
                            for cx1, cy1, cx2, cy2 in crops_coords
                        ]
                        crop_preds = self._detector.predict_batch(
                            crop_rgbs, imgsz=min(self._imgsz, 640), conf=cfg.litter_conf
                        )
                        base_litter = [obs.xyxy for obs in observations if obs.cls_id == 2]
                        extra: list[PredBox] = []
                        for tile, tpreds in zip(crops_coords, crop_preds):
                            local_litter = [d for d in tpreds if d[0] == 2 and d[5] >= cfg.litter_conf]
                            for det in map_tile_boxes_to_global(local_litter, tile, fw, fh):
                                if not any(compute_iou_xyxy(det[1:5], b) >= 0.45 for b in base_litter):
                                    extra.append(det)
                        if extra:
                            observations.extend(
                                self.zoom_tracker.update(class_aware_nms_xyxy(extra, iou_thresh=0.45))
                            )
                        else:
                            self.zoom_tracker.update([])
                    else:
                        self.zoom_tracker.update([])

                has_actor = any(obs.cls_id in actor_classes for obs in observations)
                led_changed = self.led.update(
                    has_actor=has_actor,
                    timestamp_s=ts,
                    is_night_override=True if cfg.led.simulate_night else None,
                )
                if led_changed:
                    self.engine.notify_led_transition(ts)
                    self.diff_catcher.notify_exposure_change(ts)

                diff_boxes = None
                frame_luma = None
                if cfg.enable_static_diff:
                    diff_boxes, _paused, frame_luma = self.diff_catcher.update(frame_bgr, timestamp_s=ts)

                new_events = self.engine.update(
                    observations,
                    timestamp_s=ts,
                    frame_h=fh,
                    frame_luma=frame_luma,
                    diff_boxes=diff_boxes,
                )
                for ev in new_events:
                    self._active_alerts.append(ev)
                    if ev.tier == "TIER1_LITTER_DROPPED":
                        self._dispatch_event(ev, frame_bgr, cfg)

                now_wall = time.perf_counter()
                dt = max(1e-4, now_wall - prev_wall)
                prev_wall = now_wall
                self._fps_ema = (1.0 / dt) if self._frame_count == 0 else (0.9 * self._fps_ema + 0.1 * (1.0 / dt))
                self._frame_count += 1

                hud = render_hud(
                    frame_bgr=frame_bgr,
                    observations=observations,
                    track_states=self.engine.get_track_states(),
                    fps=self._fps_ema,
                    warmup_remaining_s=self.engine.warmup_remaining(ts),
                    active_alerts=self._active_alerts[-3:],
                    roi_polygon=self.engine.roi_polygon,
                )
                ok, enc = cv2.imencode(".jpg", hud, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    with self._frame_lock:
                        self._latest_jpeg = enc.tobytes()
        finally:
            self.grabber.stop()
            self.stage3_queue.wait_idle(timeout_sec=5.0)
            self.stage3_queue.stop(timeout_sec=2.0)

        return self._frame_count

    def start_background(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self.run_blocking, name="EdgePipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
