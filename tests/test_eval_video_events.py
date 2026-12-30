"""Unit tests for deterministic event-level video evaluator."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_video_events import evaluate_video_events, format_video_eval_markdown


def test_evaluate_video_events_exact_match_and_latency() -> None:
    gt = [
        {"id": "d1", "event_type": "drop", "start_s": 10.0, "end_s": 12.0, "actor_type": "person"},
        {"id": "d2", "event_type": "drop", "start_s": 30.0, "end_s": 32.0, "actor_type": "vehicle"},
        {"id": "hn1", "event_type": "hard_negative", "start_s": 20.0, "end_s": 25.0, "actor_type": "person"},
    ]
    preds = [
        {"tier": "TIER1_LITTER_DROPPED", "timestamp_s": 11.8},
        {"tier": "TIER2A_CONFIRMED_ABANDONED", "timestamp_s": 16.8},  # ignored for Tier-1 count
        {"tier": "TIER1_LITTER_DROPPED", "timestamp_s": 32.5},
    ]
    res = evaluate_video_events(gt, preds, duration_s=60.0, match_tolerance_s=3.0)
    assert res["tp"] == 2
    assert res["fp"] == 0
    assert res["fn"] == 0
    assert res["precision"] == 1.0
    assert res["recall"] == 1.0
    assert res["f1"] == 1.0
    assert res["hard_neg_clean"] == 1
    assert res["hard_neg_total"] == 1
    assert abs(res["mean_tier1_latency_s"] - 2.15) < 1e-3

    md = format_video_eval_markdown({**res, "label": "test", "video": "clip.mp4", "frames": 600, "fps": 10.0})
    assert "Drops (`TP / GT`) | 2 / 2" in md


def test_evaluate_video_events_counts_missed_drops_and_hard_neg_fp() -> None:
    gt = [
        {"id": "d1", "event_type": "drop", "start_s": 10.0, "end_s": 11.0, "actor_type": "person"},
        {"id": "hn1", "event_type": "hard_negative", "start_s": 40.0, "end_s": 45.0, "actor_type": "vehicle"},
    ]
    preds = [
        {"tier": "TIER1_LITTER_DROPPED", "timestamp_s": 42.0},
    ]
    res = evaluate_video_events(gt, preds, duration_s=360.0, match_tolerance_s=3.0)
    assert res["tp"] == 0
    assert res["fp"] == 1
    assert res["fn"] == 1
    assert res["precision"] == 0.0
    assert res["recall"] == 0.0
    assert res["hard_neg_clean"] == 0
    assert res["hard_neg_pass_rate"] == 0.0
    assert res["false_alerts_per_hour"] == 10.0
