"""Unit and smoke tests for scripts/live_litter_detector.py."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.live_litter_detector import (
    AlertEvent,
    LitterEventEngine,
    SimpleIoUTracker,
    TrackObs,
    extract_actor_ground_crops,
    main as live_main,
    parse_actor_classes,
    point_in_polygon,
)


def _step_engine(
    engine: LitterEventEngine,
    start_s: float,
    end_s: float,
    dt: float,
    obs_fn: Any,
) -> list[AlertEvent]:
    """Advance engine from start_s to end_s (inclusive) in dt steps and collect all events."""
    events: list[AlertEvent] = []
    t = start_s
    while t <= end_s + 1e-6:
        events.extend(engine.update(obs_fn(t), timestamp_s=round(t, 4)))
        t += dt
    return events


class TestPointInPolygon:
    def test_empty_or_degenerate_returns_true(self) -> None:
        assert point_in_polygon(10.0, 10.0, []) is True
        assert point_in_polygon(10.0, 10.0, [(0.0, 0.0), (100.0, 100.0)]) is True

    def test_inside_and_outside_square(self) -> None:
        poly = [(100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0)]
        assert point_in_polygon(200.0, 200.0, poly) is True
        assert point_in_polygon(50.0, 200.0, poly) is False
        assert point_in_polygon(350.0, 200.0, poly) is False


class TestLitterEventEngine:
    def test_1_walking_and_preexisting_bottle_during_warmup_zero_alerts(self) -> None:
        engine = LitterEventEngine(warmup_sec=3.0, tier1_sec=1.5, tier2_sec=5.0)
        static_bottle = (300.0, 400.0, 330.0, 430.0)

        def obs_fn(t: float) -> list[TrackObs]:
            x = 100.0 + (t * 40.0) % 400.0
            return [
                TrackObs(track_id=1, cls_id=0, xyxy=(x, 200.0, x + 80.0, 450.0), conf=0.90),
                TrackObs(track_id=99, cls_id=2, xyxy=static_bottle, conf=0.80),
            ]

        events = _step_engine(engine, 0.0, 12.0, 0.25, obs_fn)
        assert events == []
        states = engine.get_track_states()
        assert states[99]["status"] == "PRE_EXISTING"

    def test_2_person_carrying_bottle_moving_across_room_zero_alerts(self) -> None:
        engine = LitterEventEngine(warmup_sec=2.0, tier1_sec=1.5, tier2_sec=5.0)
        # Warmup with empty room
        _step_engine(engine, 0.0, 2.0, 0.25, lambda _t: [])

        # Person walks briskly across frame carrying bottle (moving >25px every 0.5s)
        def walk_carrying(t: float) -> list[TrackObs]:
            x = 50.0 + (t - 2.0) * 90.0
            return [
                TrackObs(track_id=10, cls_id=0, xyxy=(x, 180.0, x + 90.0, 440.0), conf=0.92),
                TrackObs(track_id=20, cls_id=2, xyxy=(x + 30.0, 300.0, x + 55.0, 340.0), conf=0.85),
            ]

        events = _step_engine(engine, 2.25, 8.0, 0.25, walk_carrying)
        assert events == []

    def test_3_person_drops_bottle_and_walks_away_tier1_then_tier2a(self) -> None:
        engine = LitterEventEngine(warmup_sec=2.0, tier1_sec=1.5, tier2_sec=5.0, min_confirm_hits=4)
        _step_engine(engine, 0.0, 2.0, 0.25, lambda _t: [])

        bottle_box = (240.0, 400.0, 270.0, 435.0)

        def drop_and_leave(t: float) -> list[TrackObs]:
            # Person is near drop location until t=3.0, then walks far away
            if t <= 3.0:
                px = 210.0
            else:
                px = 210.0 + (t - 3.0) * 160.0
            return [
                TrackObs(track_id=1, cls_id=0, xyxy=(px, 180.0, px + 90.0, 440.0), conf=0.91),
                TrackObs(track_id=2, cls_id=2, xyxy=bottle_box, conf=0.82),
            ]

        events = _step_engine(engine, 2.25, 10.0, 0.25, drop_and_leave)
        assert [e.tier for e in events] == [
            "TIER1_LITTER_DROPPED",
            "TIER2A_CONFIRMED_ABANDONED",
        ]
        t1, t2a = events
        assert t1.litter_track_id == 2
        assert t1.actor_track_id == 1
        assert t1.actor_cls == 0
        assert t1.timestamp_s == pytest.approx(3.75, abs=0.05)
        assert t2a.timestamp_s == pytest.approx(8.75, abs=0.05)

    def test_4_person_drops_bottle_tier1_fires_returns_and_picks_up_tier2b(self) -> None:
        engine = LitterEventEngine(
            warmup_sec=2.0,
            tier1_sec=1.5,
            tier2_sec=5.0,
            pickup_clear_sec=1.5,
            min_confirm_hits=4,
        )
        _step_engine(engine, 0.0, 2.0, 0.25, lambda _t: [])

        bottle_box = (240.0, 400.0, 270.0, 435.0)

        def drop_then_pickup(t: float) -> list[TrackObs]:
            obs: list[TrackObs] = []
            # Person present near bottle at drop (2.25..2.75), walks away (3.0..4.25), returns (4.5..7.5)
            if t <= 2.75:
                px = 215.0
            elif t <= 4.25:
                px = 600.0
            else:
                px = 220.0
            obs.append(TrackObs(track_id=1, cls_id=0, xyxy=(px, 180.0, px + 90.0, 440.0), conf=0.90))
            # Bottle visible from 2.25 until picked up at t=4.75
            if t < 4.75:
                obs.append(TrackObs(track_id=2, cls_id=2, xyxy=bottle_box, conf=0.80))
            return obs

        events = _step_engine(engine, 2.25, 7.5, 0.25, drop_then_pickup)
        assert [e.tier for e in events] == [
            "TIER1_LITTER_DROPPED",
            "TIER2B_CANCELLED_PICKED_UP",
        ]
        assert events[1].timestamp_s == pytest.approx(6.25, abs=0.05)

    def test_5_drop_outside_roi_polygon_zero_alerts(self) -> None:
        roi = [(0.0, 0.0), (200.0, 0.0), (200.0, 200.0), (0.0, 200.0)]
        engine = LitterEventEngine(warmup_sec=1.0, tier1_sec=1.5, roi_polygon=roi)
        _step_engine(engine, 0.0, 1.0, 0.25, lambda _t: [])

        def outside_drop(_t: float) -> list[TrackObs]:
            return [
                TrackObs(track_id=1, cls_id=0, xyxy=(380.0, 200.0, 460.0, 440.0), conf=0.90),
                TrackObs(track_id=2, cls_id=2, xyxy=(400.0, 400.0, 430.0, 430.0), conf=0.88),
            ]

        events = _step_engine(engine, 1.25, 5.0, 0.25, outside_drop)
        assert events == []

    def test_6_brief_occlusion_preserves_timer_and_fires_tier1(self) -> None:
        engine = LitterEventEngine(
            warmup_sec=1.0,
            tier1_sec=1.5,
            max_miss_sec=1.0,
            min_confirm_hits=4,
        )
        _step_engine(engine, 0.0, 1.0, 0.25, lambda _t: [])

        bottle_box = (240.0, 400.0, 270.0, 430.0)

        def occluded_drop(t: float) -> list[TrackObs]:
            obs = [TrackObs(track_id=1, cls_id=0, xyxy=(210.0, 180.0, 290.0, 440.0), conf=0.90)]
            # Occluded for 0.5s window: (1.75, 2.00) missing; reappears at 2.25
            if not (1.60 < t < 2.20):
                obs.append(TrackObs(track_id=2, cls_id=2, xyxy=bottle_box, conf=0.84))
            return obs

        events = _step_engine(engine, 1.25, 3.0, 0.25, occluded_drop)
        assert len(events) == 1
        assert events[0].tier == "TIER1_LITTER_DROPPED"
        # First seen at 1.25 -> 1.5s elapsed by 2.75 (preserved across 0.5s occlusion!)
        assert events[0].timestamp_s == pytest.approx(2.75, abs=0.05)

    def test_7_recalibrate_background_clears_alerts_and_static_baseline(self) -> None:
        engine = LitterEventEngine(warmup_sec=1.0, tier1_sec=1.5, min_confirm_hits=3)
        static_box = (100.0, 100.0, 130.0, 130.0)

        # Warmup sees static_box -> becomes PRE_EXISTING
        _step_engine(
            engine,
            0.0,
            1.0,
            0.25,
            lambda _t: [TrackObs(track_id=5, cls_id=2, xyxy=static_box, conf=0.8)],
        )
        # Drop another bottle to fire Tier 1
        events = _step_engine(
            engine,
            1.25,
            3.0,
            0.25,
            lambda _t: [
                TrackObs(track_id=1, cls_id=0, xyxy=(210.0, 180.0, 290.0, 440.0), conf=0.9),
                TrackObs(track_id=6, cls_id=2, xyxy=(240.0, 400.0, 270.0, 430.0), conf=0.85),
                TrackObs(track_id=5, cls_id=2, xyxy=static_box, conf=0.8),
            ],
        )
        assert [e.tier for e in events] == ["TIER1_LITTER_DROPPED"]

        # Recalibrate clears static baseline, active tracks, and restarts warmup
        engine.recalibrate_background(now_s=4.0)
        assert engine.in_warmup(4.5) is True
        assert engine.get_track_states() == {}

        # During new warmup, no alerts even if litter seen
        warmup_events = engine.update(
            [TrackObs(track_id=6, cls_id=2, xyxy=(240.0, 400.0, 270.0, 430.0), conf=0.85)],
            timestamp_s=4.5,
        )
        assert warmup_events == []

        # After new warmup, old static_box (not seen during new warmup) is no longer pre-existing
        after_events = _step_engine(
            engine,
            5.1,
            7.0,
            0.25,
            lambda _t: [
                TrackObs(track_id=1, cls_id=0, xyxy=(135.0, 10.0, 205.0, 140.0), conf=0.9),
                TrackObs(track_id=5, cls_id=2, xyxy=static_box, conf=0.85),
            ],
        )
        assert any(e.tier == "TIER1_LITTER_DROPPED" and e.litter_track_id == 5 for e in after_events)

    def test_10_held_in_hand_stationary_suppressed_then_alerts_when_dropped(self) -> None:
        engine = LitterEventEngine(
            warmup_sec=1.0,
            tier1_sec=1.5,
            tier2_sec=4.0,
            min_confirm_hits=4,
            carried_body_ratio=0.78,
        )
        _step_engine(engine, 0.0, 1.0, 0.25, lambda _t: [])

        # Person box: height 400 (y=100..500), upper 78% ends at y=412
        person_obs = TrackObs(track_id=7, cls_id=0, xyxy=(200.0, 100.0, 360.0, 500.0), conf=0.92)
        held_box = (260.0, 330.0, 300.0, 380.0)  # center y=355 (63.75% height) -> CARRIED
        floor_box = (260.0, 445.0, 300.0, 495.0)  # center y=470 (92.5% height) -> floor drop

        # Held completely still in hand for 3.0s -> 0 alerts and status CARRIED
        held_events = _step_engine(
            engine,
            1.25,
            4.25,
            0.25,
            lambda _t: [person_obs, TrackObs(track_id=30, cls_id=2, xyxy=held_box, conf=0.80)],
        )
        assert held_events == []
        assert engine.get_track_states()[30]["status"] == "CARRIED"

        # Dropped onto floor at t=4.50 -> fires Tier 1 at ~6.00 and Tier 2a at ~10.00
        drop_events = _step_engine(
            engine,
            4.50,
            10.50,
            0.25,
            lambda _t: [person_obs, TrackObs(track_id=30, cls_id=2, xyxy=floor_box, conf=0.82)],
        )
        assert [e.tier for e in drop_events] == [
            "TIER1_LITTER_DROPPED",
            "TIER2A_CONFIRMED_ABANDONED",
        ]
        assert drop_events[0].timestamp_s == pytest.approx(6.0, abs=0.05)
        assert drop_events[0].actor_track_id == 7
        assert drop_events[0].actor_cls == 0

    def test_11_spatial_track_id_continuity_preserves_timer_and_prevents_double_alert(self) -> None:
        engine = LitterEventEngine(
            warmup_sec=1.0,
            tier1_sec=1.5,
            tier2_sec=4.0,
            min_confirm_hits=4,
            max_miss_sec=1.5,
            reassoc_window_sec=1.5,
        )
        _step_engine(engine, 0.0, 1.0, 0.25, lambda _t: [])

        person_obs = TrackObs(track_id=1, cls_id=0, xyxy=(180.0, 120.0, 280.0, 420.0), conf=0.90)
        box_a = (300.0, 390.0, 340.0, 430.0)
        box_b = (304.0, 392.0, 344.0, 432.0)

        def switched_drop(t: float) -> list[TrackObs]:
            if t < 2.0:
                return [person_obs, TrackObs(track_id=40, cls_id=2, xyxy=box_a, conf=0.70)]
            if t < 4.0:
                return [person_obs, TrackObs(track_id=45, cls_id=2, xyxy=box_b, conf=0.72)]
            return [person_obs, TrackObs(track_id=52, cls_id=2, xyxy=box_a, conf=0.75)]

        events = _step_engine(engine, 1.25, 7.25, 0.25, switched_drop)
        assert [e.tier for e in events] == [
            "TIER1_LITTER_DROPPED",
            "TIER2A_CONFIRMED_ABANDONED",
        ]
        # Timer carried from track #40 (t=1.25) across switch to #45 (t=2.0) -> fires at t=2.75
        assert events[0].timestamp_s == pytest.approx(2.75, abs=0.05)
        assert events[0].litter_track_id == 45
        # Track #52 after Tier 1 does NOT double-fire Tier 1, and completes Tier 2a at t=6.75
        assert events[1].litter_track_id == 52
        assert events[1].timestamp_s == pytest.approx(6.75, abs=0.05)

    def test_12_static_warmup_vehicle_ignored_and_person_preferred(self) -> None:
        engine = LitterEventEngine(warmup_sec=1.0, tier1_sec=1.5, min_confirm_hits=4)
        chair_vehicle = TrackObs(track_id=9, cls_id=1, xyxy=(100.0, 200.0, 220.0, 450.0), conf=0.80)

        # Warmup absorbs stationary vehicle-like object (e.g. wheeled office chair)
        _step_engine(engine, 0.0, 1.0, 0.25, lambda _t: [chair_vehicle])

        # New litter appears next to static warmup vehicle with no moving actor -> 0 alerts
        static_events = _step_engine(
            engine,
            1.25,
            4.0,
            0.25,
            lambda _t: [chair_vehicle, TrackObs(track_id=20, cls_id=2, xyxy=(200.0, 410.0, 235.0, 445.0), conf=0.80)],
        )
        assert static_events == []

        # When both a non-warmup vehicle (closer) and a person are near a new drop, person wins
        moving_veh = TrackObs(track_id=15, cls_id=1, xyxy=(420.0, 300.0, 540.0, 450.0), conf=0.85)
        person = TrackObs(track_id=16, cls_id=0, xyxy=(520.0, 180.0, 620.0, 450.0), conf=0.90)
        new_litter = TrackObs(track_id=21, cls_id=2, xyxy=(480.0, 415.0, 515.0, 448.0), conf=0.82)
        pref_events = _step_engine(engine, 4.25, 6.25, 0.25, lambda _t: [moving_veh, person, new_litter])
        assert len(pref_events) == 1
        assert pref_events[0].actor_track_id == 16
        assert pref_events[0].actor_cls == 0

    def test_13_actor_classes_parsing_and_person_only_mode(self) -> None:
        assert parse_actor_classes("all") == (0, 1)
        assert parse_actor_classes("person") == (0,)
        assert parse_actor_classes("vehicle") == (1,)
        assert parse_actor_classes("0") == (0,)
        assert parse_actor_classes("person,vehicle") == (0, 1)
        with pytest.raises(ValueError):
            parse_actor_classes("cat")
        with pytest.raises(ValueError):
            parse_actor_classes("   ")

        engine = LitterEventEngine(warmup_sec=1.0, tier1_sec=1.5, min_confirm_hits=4, actor_classes=(0,))
        _step_engine(engine, 0.0, 1.0, 0.25, lambda _t: [])

        # Vehicle alone near litter -> ignored completely
        veh_events = _step_engine(
            engine,
            1.25,
            3.5,
            0.25,
            lambda _t: [
                TrackObs(track_id=10, cls_id=1, xyxy=(100.0, 200.0, 240.0, 440.0), conf=0.90),
                TrackObs(track_id=20, cls_id=2, xyxy=(220.0, 410.0, 255.0, 445.0), conf=0.85),
            ],
        )
        assert veh_events == []

        # Person near new litter -> fires Tier 1 attributed to person
        person_events = _step_engine(
            engine,
            3.75,
            5.75,
            0.25,
            lambda _t: [
                TrackObs(track_id=11, cls_id=0, xyxy=(380.0, 180.0, 460.0, 440.0), conf=0.92),
                TrackObs(track_id=21, cls_id=2, xyxy=(440.0, 410.0, 475.0, 445.0), conf=0.85),
            ],
        )
        assert len(person_events) == 1
        assert person_events[0].tier == "TIER1_LITTER_DROPPED"
        assert person_events[0].actor_track_id == 11
        assert person_events[0].actor_cls == 0

    def test_14_cropped_bottom_person_suppresses_lap_hands_as_carried(self) -> None:
        engine = LitterEventEngine(
            warmup_sec=1.0,
            tier1_sec=1.5,
            min_confirm_hits=4,
            carried_body_ratio=0.78,
        )
        _step_engine(engine, 0.0, 1.0, 0.25, lambda _t: [])

        # 1) Seated / bottom-cropped person (py2=1078 >= 0.98*1080) with shuttlecock on lap (87% height)
        cropped_person = TrackObs(track_id=1, cls_id=0, xyxy=(300.0, 50.0, 1400.0, 1078.0), conf=0.95)
        lap_box = (900.0, 880.0, 1020.0, 1000.0)
        lap_events: list[AlertEvent] = []
        t = 1.25
        while t <= 4.0 + 1e-6:
            lap_events.extend(
                engine.update(
                    [cropped_person, TrackObs(track_id=40, cls_id=2, xyxy=lap_box, conf=0.80)],
                    timestamp_s=round(t, 4),
                    frame_h=1080,
                )
            )
            t += 0.25
        assert lap_events == []
        assert engine.get_track_states()[40]["status"] == "CARRIED"

        # 2) Same cropped person, litter placed outside person box on armrest -> fires Tier 1
        armrest_box = (1450.0, 720.0, 1545.0, 845.0)
        armrest_events: list[AlertEvent] = []
        t = 4.25
        while t <= 6.25 + 1e-6:
            armrest_events.extend(
                engine.update(
                    [cropped_person, TrackObs(track_id=41, cls_id=2, xyxy=armrest_box, conf=0.80)],
                    timestamp_s=round(t, 4),
                    frame_h=1080,
                )
            )
            t += 0.25
        assert len(armrest_events) == 1
        assert armrest_events[0].tier == "TIER1_LITTER_DROPPED"
        assert armrest_events[0].litter_track_id == 41

        # 3) Full-body standing person (py2=900 < 0.98*1080), floor litter at 93.75% height -> fires Tier 1
        engine.reset_alerts()
        standing_person = TrackObs(track_id=2, cls_id=0, xyxy=(200.0, 100.0, 360.0, 900.0), conf=0.95)
        floor_box = (260.0, 820.0, 300.0, 880.0)
        floor_events: list[AlertEvent] = []
        t = 6.50
        while t <= 8.50 + 1e-6:
            floor_events.extend(
                engine.update(
                    [standing_person, TrackObs(track_id=42, cls_id=2, xyxy=floor_box, conf=0.85)],
                    timestamp_s=round(t, 4),
                    frame_h=1080,
                )
            )
            t += 0.25
        assert len(floor_events) == 1
        assert floor_events[0].tier == "TIER1_LITTER_DROPPED"
        assert floor_events[0].litter_track_id == 42
        assert floor_events[0].actor_track_id == 2


class TestHelpers:
    def test_8_extract_actor_ground_crops_clamping_and_cap(self) -> None:
        # Empty / invalid
        assert extract_actor_ground_crops(640, 480, []) == []
        assert extract_actor_ground_crops(0, 480, [(10, 10, 50, 50)]) == []

        # 3 actors -> capped at 2 largest, square, clamped to frame [0, 640] x [0, 480]
        actors = [
            (5.0, 5.0, 45.0, 85.0),        # small
            (540.0, 320.0, 635.0, 475.0),  # near bottom-right corner
            (100.0, 100.0, 240.0, 400.0),  # largest
        ]
        crops = extract_actor_ground_crops(640, 480, actors, max_crops=2, min_crop_size=256)
        assert len(crops) == 2
        for x1, y1, x2, y2 in crops:
            assert 0 <= x1 < x2 <= 640
            assert 0 <= y1 < y2 <= 480
            assert (x2 - x1) == (y2 - y1)  # square

    def test_8_simple_iou_tracker_id_stability_and_expiry(self) -> None:
        tracker = SimpleIoUTracker(iou_thresh=0.30, max_age_frames=2)

        obs1 = tracker.update([(0, 10.0, 10.0, 110.0, 210.0, 0.9), (2, 300.0, 300.0, 340.0, 340.0, 0.8)])
        id_map_1 = {o.cls_id: o.track_id for o in obs1}

        # Slightly shifted boxes keep exact same track IDs
        obs2 = tracker.update([(0, 15.0, 12.0, 115.0, 212.0, 0.9), (2, 303.0, 302.0, 343.0, 342.0, 0.8)])
        id_map_2 = {o.cls_id: o.track_id for o in obs2}
        assert id_map_2 == id_map_1

        # Miss for 3 frames -> track expires -> new ID assigned on reappearance
        for _ in range(3):
            tracker.update([])
        obs3 = tracker.update([(2, 303.0, 302.0, 343.0, 342.0, 0.8)])
        assert obs3[0].track_id != id_map_1[2]


class TestHeadlessSmoke:
    def test_9_headless_no_display_smoke_writes_events_and_snapshot(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        video_path = tmp_path / "sample.mp4"
        w, h, fps = 320, 240, 10.0
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        assert writer.isOpened()
        for idx in range(35):  # 3.5 seconds at 10 fps
            frame = np.full((h, w, 3), 40 + (idx % 20), dtype=np.uint8)
            writer.write(frame)
        writer.release()

        class _FakeBoxes:
            def __init__(self, rows: list[tuple[int, int, float, float, float, float, float]]) -> None:
                self._n = len(rows)
                self.id = np.array([r[0] for r in rows], dtype=np.float32)
                self.cls = np.array([r[1] for r in rows], dtype=np.float32)
                self.xyxy = np.array([[r[2], r[3], r[4], r[5]] for r in rows], dtype=np.float32)
                self.conf = np.array([r[6] for r in rows], dtype=np.float32)

            def __len__(self) -> int:
                return self._n

        class _FakeResult:
            def __init__(self, rows: list[tuple[int, int, float, float, float, float, float]]) -> None:
                self.boxes = _FakeBoxes(rows)

        class _MockYOLO:
            def __init__(self, _weights: str) -> None:
                self._frame = 0

            def track(self, _img: Any, **_kwargs: Any) -> list[_FakeResult]:
                t = self._frame / fps
                self._frame += 1
                if t < 1.0:
                    # Warmup: empty scene
                    return [_FakeResult([])]
                # After 1.0s: person drops bottle and stays visible until 3.5s
                return [
                    _FakeResult(
                        [
                            (1, 0, 80.0, 40.0, 150.0, 210.0, 0.92),
                            (2, 2, 120.0, 190.0, 145.0, 215.0, 0.85),
                        ]
                    )
                ]

        fake_ultralytics = types.ModuleType("ultralytics")
        fake_ultralytics.YOLO = _MockYOLO  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

        record_root = tmp_path / "recordings"
        rc = live_main(
            [
                "--model",
                "mock.pt",
                "--source",
                str(video_path),
                "--warmup-sec",
                "1.0",
                "--tier1-sec",
                "1.5",
                "--tier2-sec",
                "5.0",
                "--device",
                "cpu",
                "--record-dir",
                str(record_root),
                "--no-display",
            ]
        )
        assert rc == 0

        sessions = list(record_root.glob("session_*"))
        assert len(sessions) == 1
        session_dir = sessions[0]
        events_path = session_dir / "events.jsonl"
        assert events_path.is_file()
        lines = [json.loads(ln) for ln in events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        assert lines[0]["tier"] == "TIER1_LITTER_DROPPED"
        assert (session_dir / "alert_1_TIER1_LITTER_DROPPED.jpg").is_file()
        assert (session_dir / "recording.mp4").is_file()


class TestV21RuntimeUpgrades:
    def test_10_vehicle_wake_corridor_associates_post_exit_drop_and_expires(self) -> None:
        engine = LitterEventEngine(
            warmup_sec=1.0,
            tier1_sec=1.0,
            actor_window_sec=1.0,
            vehicle_wake_sec=5.0,
            vehicle_wake_min_disp_px=12.0,
            min_confirm_hits=3,
        )
        # Warmup empty
        for t in (0.0, 0.5, 1.0):
            assert engine.update([], timestamp_s=t) == []

        # Moving vehicle passes across road (x=100 -> x=420) between t=2.0 and t=3.5
        for idx, vx in enumerate((100.0, 180.0, 260.0, 340.0, 420.0)):
            ts = 2.0 + idx * 0.25
            car = TrackObs(track_id=10, cls_id=1, xyxy=(vx, 200.0, vx + 120.0, 320.0), conf=0.92)
            assert engine.update([car], timestamp_s=ts) == []

        # Car exited completely at t=3.5; tossed wrapper settles at t=5.5 (2.5s after car passed x=260)
        wrapper = TrackObs(track_id=50, cls_id=2, xyxy=(295.0, 290.0, 325.0, 315.0), conf=0.75)
        events: list[AlertEvent] = []
        for t in (5.5, 5.75, 6.0, 6.25, 6.5, 6.75):
            events.extend(engine.update([wrapper], timestamp_s=t))
        assert len(events) == 1
        assert events[0].tier == "TIER1_LITTER_DROPPED"
        assert events[0].actor_track_id == 10
        assert events[0].actor_cls == 1

        # Outside 5s wake window (t=12.0) -> new litter #51 has NO wake association -> no alert
        # (#50 properly upgrades to TIER2A_CONFIRMED_ABANDONED at t=12.0)
        late_wrapper = TrackObs(track_id=51, cls_id=2, xyxy=(140.0, 290.0, 170.0, 315.0), conf=0.75)
        late_events: list[AlertEvent] = []
        for t in (12.0, 12.5, 13.0, 13.5, 14.0):
            late_events.extend(engine.update([late_wrapper], timestamp_s=t))
        assert [e for e in late_events if e.litter_track_id == 51] == []
        assert any(e.litter_track_id == 50 and e.tier == "TIER2A_CONFIRMED_ABANDONED" for e in late_events)

    def test_11_static_vehicle_does_not_create_wake_corridor(self) -> None:
        engine = LitterEventEngine(
            warmup_sec=1.0,
            tier1_sec=1.0,
            actor_window_sec=1.0,
            vehicle_wake_sec=5.0,
            min_confirm_hits=2,
        )
        parked = TrackObs(track_id=9, cls_id=1, xyxy=(200.0, 200.0, 360.0, 320.0), conf=0.9)
        for t in (0.0, 0.5, 1.0):
            engine.update([parked], timestamp_s=t)
        assert engine._vehicle_wake_history == []

    def test_12_occlusion_grace_preserves_candidate_timer(self) -> None:
        engine = LitterEventEngine(
            warmup_sec=0.0,
            tier1_sec=1.5,
            max_miss_sec=0.4,
            occlusion_grace_sec=1.5,
            min_confirm_hits=3,
        )
        person = TrackObs(track_id=1, cls_id=0, xyxy=(100.0, 100.0, 220.0, 400.0), conf=0.9)
        bottle = TrackObs(track_id=20, cls_id=2, xyxy=(250.0, 360.0, 280.0, 395.0), conf=0.8)
        # Establish candidate
        assert engine.update([person, bottle], timestamp_s=1.0) == []
        assert engine.update([person, bottle], timestamp_s=1.25) == []

        # Passing pedestrian occludes bottle for 1.0s (> max_miss_sec=0.4, < occlusion_grace_sec=1.5)
        occluder = TrackObs(track_id=2, cls_id=0, xyxy=(220.0, 120.0, 320.0, 420.0), conf=0.9)
        for t in (1.5, 1.75, 2.0, 2.25):
            assert engine.update([occluder], timestamp_s=t) == []
        assert 20 in engine._tracks

        # Bottle reappears at t=2.5 (elapsed since 1.0s == 1.5s, hits now 3) -> immediately fires Tier 1
        evs = engine.update([person, bottle], timestamp_s=2.5)
        assert len(evs) == 1
        assert evs[0].tier == "TIER1_LITTER_DROPPED"
        assert evs[0].litter_track_id == 20

    def test_13_luma_delta_pauses_new_spawns_without_dropping_active_track(self) -> None:
        engine = LitterEventEngine(
            warmup_sec=0.0,
            tier1_sec=1.0,
            aec_settle_sec=0.5,
            luma_delta_thresh=15.0,
            min_confirm_hits=3,
        )
        person = TrackObs(track_id=1, cls_id=0, xyxy=(100.0, 100.0, 220.0, 400.0), conf=0.9)
        active = TrackObs(track_id=30, cls_id=2, xyxy=(240.0, 360.0, 270.0, 395.0), conf=0.8)
        new_glare_fp = TrackObs(track_id=31, cls_id=2, xyxy=(280.0, 360.0, 310.0, 395.0), conf=0.6)

        engine.update([person, active], timestamp_s=1.0, frame_luma=40.0)
        engine.update([person, active], timestamp_s=1.3, frame_luma=42.0)

        # Sudden +50 luma jump (Night LED turns ON) pauses new spawns for 0.5s
        evs = engine.update([person, active, new_glare_fp], timestamp_s=1.5, frame_luma=92.0)
        assert evs == []
        assert 30 in engine._tracks
        assert 31 not in engine._tracks

        # Active track #30 progresses and fires Tier 1 at t=2.0 while #31 stayed blocked at 1.5
        evs2 = engine.update([person, active], timestamp_s=2.0, frame_luma=93.0)
        assert len(evs2) == 1
        assert evs2[0].litter_track_id == 30

    def test_14_mog2_diff_blob_requires_actor_and_flags_stage3(self) -> None:
        engine = LitterEventEngine(
            warmup_sec=0.0,
            tier1_sec=0.5,
            min_confirm_hits=2,
        )
        # Unassociated diff blob -> ignored (never spawns)
        assert engine.update([], timestamp_s=1.0, diff_boxes=[(400.0, 300.0, 430.0, 330.0)]) == []
        assert engine._tracks == {}

        # Diff blob inside active person's zone -> spawns and fires with requires_stage3=True
        person = TrackObs(track_id=5, cls_id=0, xyxy=(100.0, 100.0, 220.0, 380.0), conf=0.92)
        blob = (180.0, 350.0, 210.0, 375.0)
        evs: list[AlertEvent] = []
        for t in (2.0, 2.25, 2.5, 2.75):
            evs.extend(engine.update([person], timestamp_s=t, diff_boxes=[blob]))
        assert len(evs) == 1
        assert evs[0].tier == "TIER1_LITTER_DROPPED"
        assert evs[0].source == "mog2_diff"
        assert evs[0].requires_stage3 is True
