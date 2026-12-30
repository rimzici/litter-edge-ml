"""Unit tests for edge_runtime config, ring buffer, LED, Stage-3 verifier, EventStore, and FastAPI UI."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from edge_runtime.config import ConfigStore, RuntimeConfig
from edge_runtime.event_store import EventStore
from edge_runtime.led_controller import MockLEDController
from edge_runtime.ring_buffer import FrameRingBuffer
from edge_runtime.stage3_verifier import (
    AsyncStage3Queue,
    MockStage3Client,
    Stage3Job,
    build_dual_crop_pair,
    build_zoom_panel_grid,
    parse_vlm_verdict,
)
from edge_runtime.web_ui.app import create_app


def test_config_store_atomic_save_and_hot_reload(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    store = ConfigStore(cfg_path)
    assert cfg_path.is_file()
    store.update({"conf": 0.42, "led": {"hold_sec": 60.0}})
    assert store.config.conf == 0.42
    assert store.config.led.hold_sec == 60.0

    # External edit triggers hot reload
    time.sleep(0.02)
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw["litter_conf"] = 0.29
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    assert store.reload_if_changed() is True
    assert store.config.litter_conf == 0.29


def test_ring_buffer_bounds_nearest_lookup_and_clip_export(tmp_path: Path) -> None:
    rb = FrameRingBuffer(max_seconds=3.0, max_frames=5, jpeg_quality=80)
    for i in range(8):
        frame = np.full((64, 96, 3), i * 30, dtype=np.uint8)
        rb.push(frame, timestamp_s=float(i))
    assert len(rb) <= 4  # retention window [4.0, 7.0]

    nearest = rb.get_frame_near(5.9)
    assert nearest is not None
    assert abs(float(np.mean(nearest)) - 180.0) < 10.0

    out_mp4 = tmp_path / "clip.mp4"
    saved = rb.export_clip(4.5, 7.5, out_mp4, fps=5.0)
    assert saved is not None and saved.is_file() and saved.stat().st_size > 0


def test_mock_led_controller_hold_timer_and_visual_sim() -> None:
    led = MockLEDController(hold_sec=30.0, apply_visual_sim=True, dark_dim_factor=0.5, simulate_brighten_gain=1.6)
    base = np.full((32, 32, 3), 100, dtype=np.uint8)

    # Off during day
    assert led.update(has_actor=True, timestamp_s=1.0, is_night_override=False) is False
    assert led.is_on is False
    assert abs(float(np.mean(led.simulate_frame(base))) - 50.0) < 2.0

    # Night + actor -> ON
    assert led.update(has_actor=True, timestamp_s=10.0, is_night_override=True) is True
    assert led.is_on is True
    assert abs(float(np.mean(led.simulate_frame(base))) - 80.0) < 2.0

    # Stays ON during hold window
    assert led.update(has_actor=False, timestamp_s=35.0, is_night_override=True) is False
    assert led.is_on is True

    # Turns OFF after hold expires
    assert led.update(has_actor=False, timestamp_s=41.0, is_night_override=True) is True
    assert led.is_on is False
    assert len(led.transitions) == 2


def test_stage3_crop_builders_parse_and_async_queue() -> None:
    before = np.full((480, 640, 3), 90, dtype=np.uint8)
    after = before.copy()
    after[440:470, 600:630] = (20, 30, 230)  # corner edge-clamping test

    cb, ca = build_dual_crop_pair(before, after, (600.0, 440.0, 630.0, 470.0), size=336)
    assert cb.shape == (336, 336, 3) and ca.shape == (336, 336, 3)

    panel = build_zoom_panel_grid(before, after, after, (600.0, 440.0, 630.0, 470.0), size=336)
    assert panel.shape == (336, 336, 3)

    ok_v = parse_vlm_verdict(
        'Result: {"is_litter_drop": true, "confidence": 0.91, "item_type": "wrapper", "reason": "new red wrapper"}',
        backend="local_vlm",
        latency_ms=120.5,
    )
    assert ok_v.parse_ok is True and ok_v.is_litter_drop is True and ok_v.item_type == "wrapper"

    bad_v = parse_vlm_verdict("not json at all", backend="local_vlm", latency_ms=10.0)
    assert bad_v.parse_ok is False and bad_v.is_litter_drop is False

    seen: list[tuple[str, bool]] = []
    q = AsyncStage3Queue(MockStage3Client(diff_thresh=1.0), on_result=lambda j, v: seen.append((j.event_id, v.is_litter_drop)))
    q.start()
    try:
        assert q.submit(Stage3Job(event_id="j1", layout="dual_crop", images_bgr=[cb, ca], metadata={})) is True
        q.wait_idle(timeout_sec=3.0)
    finally:
        q.stop()
    assert seen == [("j1", True)]


def test_event_store_no_auto_poison_and_fastapi_ui(tmp_path: Path) -> None:
    data_dir = tmp_path / "edge_data"
    hn_dir = tmp_path / "hard_negatives"
    store = EventStore(root_dir=data_dir, hard_neg_dir=hn_dir)

    crop_path = data_dir / "media" / "ev1_after.jpg"
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(crop_path), np.full((64, 64, 3), 120, dtype=np.uint8))

    store.add_review_item(
        {"event_id": "ev1", "source": "mog2_diff", "crop_after_path": "media/ev1_after.jpg"}
    )
    # Rejection stays strictly in review_queue; hard_negatives/ must NOT exist yet
    assert not hn_dir.exists()

    cfg_store = ConfigStore(tmp_path / "config.json", RuntimeConfig())
    app = create_app(pipeline=None, config_store=cfg_store, event_store=store)
    client = TestClient(app)

    assert client.get("/api/health").json()["ok"] is True
    assert "rfdetr_small_512" in client.get("/api/profiles").json()["profiles"]
    assert client.post("/api/config", json={"litter_conf": 0.41}).json()["litter_conf"] == 0.41
    assert len(client.get("/api/review_queue").json()["items"]) == 1

    # Human clicks "Mark False Positive" -> only NOW does hard_negatives/ receive the file
    resp = client.post("/api/review_queue/ev1/approve_fp")
    assert resp.status_code == 200
    assert resp.json()["status"] == "approved_fp"
    assert (hn_dir / "ev1.json").is_file()
    assert len(client.get("/api/review_queue").json()["items"]) == 0
