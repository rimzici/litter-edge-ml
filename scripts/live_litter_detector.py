"""Live camera / video ByteTrack two-tier littering detection pipeline."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_inference_tuning import (
    CLASS_NAMES,
    BoxXYXY,
    PredBox,
    class_aware_nms_xyxy,
    compute_iou_xyxy,
    map_tile_boxes_to_global,
)

DEFAULT_RECORD_DIR = Path(
    "/Volumes/T7/hobbies/litter-edge-ml/experiments/live_recordings"
)

# BGR colors for OpenCV HUD rendering
_BGR_PERSON = (94, 197, 34)
_BGR_VEHICLE = (246, 130, 59)
_BGR_PRE_EXISTING = (160, 160, 160)
_BGR_CARRIED = (255, 200, 0)
_BGR_CANDIDATE = (0, 191, 255)
_BGR_DROPPED = (0, 0, 255)
_BGR_LITTER_DEFAULT = (0, 115, 255)
_BGR_ROI = (255, 215, 0)


@dataclass(frozen=True)
class TrackObs:
    """Single tracked detection observation on one frame."""

    track_id: int
    cls_id: int
    xyxy: tuple[float, float, float, float]
    conf: float


@dataclass(frozen=True)
class AlertEvent:
    """Emitted littering lifecycle event."""

    tier: str
    timestamp_s: float
    litter_track_id: int
    actor_track_id: int | None
    actor_cls: int | None
    xyxy: tuple[float, float, float, float]
    conf: float
    message: str
    source: str = "detector"
    requires_stage3: bool = False


@dataclass
class _LitterTrackState:
    """Mutable lifecycle state for a candidate or alerted litter track."""

    track_id: int
    first_seen_s: float
    last_seen_s: float
    hits: int
    anchor_center: tuple[float, float]
    stationary_since_s: float
    associated_actor_id: int | None
    associated_actor_cls: int | None
    tier1_fired: bool
    tier1_time_s: float | None
    tier2_fired: bool
    last_xyxy: tuple[float, float, float, float]
    last_conf: float
    missing_since_s: float | None = None
    last_occluded_s: float | None = None
    status: str = "CANDIDATE"
    source: str = "detector"
    requires_stage3: bool = False


def _box_center(xyxy: BoxXYXY) -> tuple[float, float]:
    """Return (cx, cy) of an xyxy bounding box."""
    return ((xyxy[0] + xyxy[2]) * 0.5, (xyxy[1] + xyxy[3]) * 0.5)


def _box_wh(xyxy: BoxXYXY) -> tuple[float, float]:
    """Return non-negative (width, height) of an xyxy bounding box."""
    return (max(0.0, xyxy[2] - xyxy[0]), max(0.0, xyxy[3] - xyxy[1]))


def _matches_static_box(
    box: BoxXYXY,
    static_box: BoxXYXY,
    static_iou_thresh: float,
) -> bool:
    """Return True if `box` matches an established static background litter box."""
    if compute_iou_xyxy(box, static_box) >= static_iou_thresh:
        return True
    cx, cy = _box_center(box)
    scx, scy = _box_center(static_box)
    sw, sh = _box_wh(static_box)
    return math.hypot(cx - scx, cy - scy) <= 0.6 * max(sw, sh)


def parse_actor_classes(spec: str) -> tuple[int, ...]:
    """Parse actor class selector into sorted unique class IDs from {0, 1}."""
    raw = spec.strip().lower()
    if not raw:
        raise ValueError("actor_classes specification cannot be empty")
    if raw == "all":
        return (0, 1)
    if raw == "person":
        return (0,)
    if raw == "vehicle":
        return (1,)

    mapping = {"person": 0, "0": 0, "vehicle": 1, "1": 1}
    ids: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if tok not in mapping:
            raise ValueError(
                f"Invalid actor class token {tok!r}; expected all, person, vehicle, 0, or 1"
            )
        ids.add(mapping[tok])
    return tuple(sorted(ids))


def _is_carried_by_person(
    litter_xyxy: BoxXYXY,
    person_xyxy: BoxXYXY,
    body_upper_frac: float = 0.78,
    frame_h: int | None = None,
    bottom_crop_frac: float = 0.98,
) -> bool:
    """Return True if litter center lies within upper body/hand zone of a person box.

    When a person box reaches the bottom edge of the frame (`py2 >= bottom_crop_frac * frame_h`),
    the legs are cropped off (e.g. seated close to webcam), so the entire visible box is treated
    as body/lap/hand zone (`effective_frac = 1.0`).
    """
    if body_upper_frac <= 0.0:
        return False
    lcx, lcy = _box_center(litter_xyxy)
    px1, py1, px2, py2 = person_xyxy
    ph = max(0.0, py2 - py1)
    effective_frac = (
        1.0
        if (frame_h is not None and frame_h > 0 and py2 >= bottom_crop_frac * frame_h)
        else body_upper_frac
    )
    return ph > 0.0 and (px1 <= lcx <= px2) and (py1 <= lcy <= py1 + effective_frac * ph)


def _matches_candidate_box(
    box: BoxXYXY,
    prev_box: BoxXYXY,
    iou_thresh: float = 0.25,
) -> bool:
    """Return True if `box` spatially matches a recently tracked candidate/alert box."""
    if compute_iou_xyxy(box, prev_box) >= iou_thresh:
        return True
    cx, cy = _box_center(box)
    px, py = _box_center(prev_box)
    bw, bh = _box_wh(box)
    pw, ph = _box_wh(prev_box)
    return math.hypot(cx - px, cy - py) <= max(35.0, 0.75 * max(bw, bh, pw, ph))


def _is_actor_near_litter(
    litter_xyxy: BoxXYXY,
    actor_xyxy: BoxXYXY,
    expand_x: float,
    expand_y: float,
) -> tuple[bool, float]:
    """Check proximity between litter center and actor box; return (is_near, center_dist)."""
    lcx, lcy = _box_center(litter_xyxy)
    acx, acy = _box_center(actor_xyxy)
    aw, ah = _box_wh(actor_xyxy)

    ex1 = actor_xyxy[0] - expand_x * aw
    ex2 = actor_xyxy[2] + expand_x * aw
    ey1 = actor_xyxy[1] - expand_y * ah
    ey2 = actor_xyxy[3] + expand_y * ah
    inside_expanded = (ex1 <= lcx <= ex2) and (ey1 <= lcy <= ey2)

    dist = math.hypot(lcx - acx, lcy - acy)
    near_dist = dist <= max(180.0, 1.2 * ah)
    return (inside_expanded or near_dist), dist


def point_in_polygon(
    x: float,
    y: float,
    polygon: list[tuple[float, float]],
) -> bool:
    """Ray-casting point-in-polygon check; returns True if polygon has < 3 points."""
    if not polygon or len(polygon) < 3:
        return True

    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            denom = yj - yi
            x_intersect = (xj - xi) * (y - yi) / (denom if denom != 0.0 else 1e-12) + xi
            if x < x_intersect:
                inside = not inside
        j = i
    return inside


class LitterEventEngine:
    """Stateful two-tier temporal drop-detection engine over tracked objects."""

    def __init__(
        self,
        warmup_sec: float = 3.0,
        tier1_sec: float = 1.5,
        tier2_sec: float = 5.0,
        pickup_clear_sec: float = 1.5,
        max_miss_sec: float = 1.5,
        min_confirm_hits: int = 4,
        actor_window_sec: float = 4.0,
        static_iou_thresh: float = 0.35,
        actor_expand_x: float = 0.45,
        actor_expand_y: float = 0.35,
        roi_polygon: list[tuple[float, float]] | None = None,
        litter_conf_thresh: float = 0.28,
        actor_conf_thresh: float = 0.30,
        carried_body_ratio: float = 0.78,
        reassoc_window_sec: float = 1.5,
        reassoc_iou_thresh: float = 0.25,
        actor_classes: tuple[int, ...] = (0, 1),
        vehicle_wake_sec: float = 5.0,
        vehicle_wake_min_disp_px: float = 12.0,
        occlusion_grace_sec: float = 1.5,
        aec_settle_sec: float = 0.5,
        luma_delta_thresh: float = 15.0,
    ) -> None:
        self.warmup_sec = float(warmup_sec)
        self.tier1_sec = float(tier1_sec)
        self.tier2_sec = float(tier2_sec)
        self.pickup_clear_sec = float(pickup_clear_sec)
        self.max_miss_sec = float(max_miss_sec)
        self.min_confirm_hits = int(min_confirm_hits)
        self.actor_window_sec = float(actor_window_sec)
        self.static_iou_thresh = float(static_iou_thresh)
        self.actor_expand_x = float(actor_expand_x)
        self.actor_expand_y = float(actor_expand_y)
        self.roi_polygon = list(roi_polygon) if roi_polygon else None
        self.litter_conf_thresh = float(litter_conf_thresh)
        self.actor_conf_thresh = float(actor_conf_thresh)
        self.carried_body_ratio = float(carried_body_ratio)
        self.reassoc_window_sec = float(reassoc_window_sec)
        self.reassoc_iou_thresh = float(reassoc_iou_thresh)
        self.actor_classes = tuple(sorted(set(actor_classes)))
        self.vehicle_wake_sec = float(vehicle_wake_sec)
        self.vehicle_wake_min_disp_px = float(vehicle_wake_min_disp_px)
        self.occlusion_grace_sec = float(occlusion_grace_sec)
        self.aec_settle_sec = float(aec_settle_sec)
        self.luma_delta_thresh = float(luma_delta_thresh)

        self._start_s: float | None = None
        self._last_timestamp_s: float | None = None
        self._static_litter_boxes: list[BoxXYXY] = []
        self._static_vehicle_boxes: list[BoxXYXY] = []
        self._actor_history: list[tuple[float, int, int, BoxXYXY]] = []
        self._vehicle_last_center: dict[int, tuple[float, tuple[float, float], bool]] = {}
        self._vehicle_wake_history: list[tuple[float, int, BoxXYXY]] = []
        self._tracks: dict[int, _LitterTrackState] = {}
        self._frame_pre_existing: dict[int, BoxXYXY] = {}
        self._prev_luma: float | None = None
        self._spawn_pause_until_s: float = -float("inf")
        self._diff_tracker = SimpleIoUTracker(iou_thresh=0.25, max_age_frames=10, start_id=200_000)

    def notify_led_transition(self, timestamp_s: float) -> None:
        """Pause new track spawns while camera AEC settles after an illumination step."""
        self._spawn_pause_until_s = max(
            self._spawn_pause_until_s, float(timestamp_s) + self.aec_settle_sec
        )

    def is_spawn_paused(self, timestamp_s: float) -> bool:
        """Return True if new track spawns are currently paused for AEC settle."""
        return float(timestamp_s) < self._spawn_pause_until_s

    def recalibrate_background(self, now_s: float | None = None) -> None:
        """Clear static baselines, active candidates/alerts, and restart warmup."""
        self._static_litter_boxes.clear()
        self._static_vehicle_boxes.clear()
        self._actor_history.clear()
        self._vehicle_last_center.clear()
        self._vehicle_wake_history.clear()
        self._tracks.clear()
        self._frame_pre_existing.clear()
        self._diff_tracker.reset()
        self._prev_luma = None
        self._spawn_pause_until_s = -float("inf")
        self._start_s = float(now_s) if now_s is not None else None
        self._last_timestamp_s = float(now_s) if now_s is not None else None

    def reset_alerts(self) -> None:
        """Clear active candidates and alerts while preserving static baseline."""
        self._tracks.clear()

    def in_warmup(self, timestamp_s: float) -> bool:
        """Return True if timestamp_s falls within the initial warmup window."""
        if self.warmup_sec <= 0.0:
            return False
        if self._start_s is None:
            return True
        return (timestamp_s - self._start_s) < self.warmup_sec

    def warmup_remaining(self, timestamp_s: float) -> float:
        """Return remaining warmup seconds (>= 0.0)."""
        if self.warmup_sec <= 0.0:
            return 0.0
        if self._start_s is None:
            return self.warmup_sec
        return max(0.0, self.warmup_sec - (timestamp_s - self._start_s))

    def get_track_states(self) -> dict[int, dict[str, Any]]:
        """Return snapshot of active and pre-existing litter track states for HUD rendering."""
        snapshot: dict[int, dict[str, Any]] = {}
        for tid, box in self._frame_pre_existing.items():
            snapshot[tid] = {
                "track_id": tid,
                "status": "PRE_EXISTING",
                "xyxy": box,
                "hits": 0,
                "tier1_fired": False,
                "tier2_fired": False,
                "actor_id": None,
                "stationary_elapsed_s": 0.0,
            }
        now_s = self._last_timestamp_s or 0.0
        for tid, st in self._tracks.items():
            snapshot[tid] = {
                "track_id": tid,
                "status": st.status,
                "xyxy": st.last_xyxy,
                "conf": st.last_conf,
                "hits": st.hits,
                "tier1_fired": st.tier1_fired,
                "tier2_fired": st.tier2_fired,
                "actor_id": st.associated_actor_id,
                "actor_cls": st.associated_actor_cls,
                "stationary_elapsed_s": max(0.0, now_s - st.stationary_since_s),
                "source": st.source,
                "requires_stage3": st.requires_stage3,
            }
        return snapshot

    def _merge_static_litter(self, box: BoxXYXY) -> None:
        """Add or update a litter box in the static background baseline."""
        for idx, existing in enumerate(self._static_litter_boxes):
            if _matches_static_box(box, existing, self.static_iou_thresh):
                self._static_litter_boxes[idx] = (
                    0.5 * (existing[0] + box[0]),
                    0.5 * (existing[1] + box[1]),
                    0.5 * (existing[2] + box[2]),
                    0.5 * (existing[3] + box[3]),
                )
                return
        self._static_litter_boxes.append(box)

    def _merge_static_vehicle(self, box: BoxXYXY) -> None:
        """Add or update a stationary vehicle box observed during warmup."""
        for idx, existing in enumerate(self._static_vehicle_boxes):
            if _matches_static_box(box, existing, self.static_iou_thresh):
                self._static_vehicle_boxes[idx] = (
                    0.5 * (existing[0] + box[0]),
                    0.5 * (existing[1] + box[1]),
                    0.5 * (existing[2] + box[2]),
                    0.5 * (existing[3] + box[3]),
                )
                return
        self._static_vehicle_boxes.append(box)

    def _associate_actor(
        self,
        litter_xyxy: BoxXYXY,
        timestamp_s: float,
    ) -> tuple[int | None, int | None]:
        """Find closest recent actor near litter_xyxy, preferring person over vehicle."""
        min_ts = timestamp_s - self.actor_window_sec
        best_person_dist = float("inf")
        best_person_ts = -float("inf")
        best_person: tuple[int | None, int | None] = (None, None)

        best_vehicle_dist = float("inf")
        best_vehicle_ts = -float("inf")
        best_vehicle: tuple[int | None, int | None] = (None, None)

        for ats, aid, acls, axyxy in self._actor_history:
            if acls not in self.actor_classes:
                continue
            if ats < min_ts or ats > timestamp_s:
                continue
            is_near, dist = _is_actor_near_litter(
                litter_xyxy=litter_xyxy,
                actor_xyxy=axyxy,
                expand_x=self.actor_expand_x,
                expand_y=self.actor_expand_y,
            )
            if not is_near:
                continue
            if acls == 0:
                if dist < best_person_dist - 1e-6 or (
                    abs(dist - best_person_dist) <= 1e-6 and ats > best_person_ts
                ):
                    best_person_dist = dist
                    best_person_ts = ats
                    best_person = (aid, acls)
            else:
                if dist < best_vehicle_dist - 1e-6 or (
                    abs(dist - best_vehicle_dist) <= 1e-6 and ats > best_vehicle_ts
                ):
                    best_vehicle_dist = dist
                    best_vehicle_ts = ats
                    best_vehicle = (aid, acls)

        if best_person[0] is not None:
            return best_person
        if best_vehicle[0] is not None:
            return best_vehicle

        # Fallback: 5-second moving-vehicle wake corridor for tossed items settling post-exit
        if 1 in self.actor_classes and self.vehicle_wake_sec > 0.0:
            wake_min_ts = timestamp_s - self.vehicle_wake_sec
            wake_exp_x = max(self.actor_expand_x, 0.75)
            wake_exp_y = max(self.actor_expand_y, 0.65)
            best_wake_dist = float("inf")
            best_wake_ts = -float("inf")
            best_wake: tuple[int | None, int | None] = (None, None)
            for wts, vid, vxyxy in self._vehicle_wake_history:
                if wts < wake_min_ts or wts > timestamp_s:
                    continue
                is_near, dist = _is_actor_near_litter(
                    litter_xyxy=litter_xyxy,
                    actor_xyxy=vxyxy,
                    expand_x=wake_exp_x,
                    expand_y=wake_exp_y,
                )
                if not is_near:
                    continue
                if dist < best_wake_dist - 1e-6 or (
                    abs(dist - best_wake_dist) <= 1e-6 and wts > best_wake_ts
                ):
                    best_wake_dist = dist
                    best_wake_ts = wts
                    best_wake = (vid, 1)
            return best_wake

        return (None, None)

    def _person_near_between(
        self,
        litter_xyxy: BoxXYXY,
        start_ts: float,
        end_ts: float,
    ) -> bool:
        """Return True if any person (cls_id == 0) was near litter_xyxy in [start_ts, end_ts]."""
        for ats, _aid, acls, axyxy in self._actor_history:
            if acls != 0:
                continue
            if ats < start_ts or ats > end_ts:
                continue
            is_near, _dist = _is_actor_near_litter(
                litter_xyxy=litter_xyxy,
                actor_xyxy=axyxy,
                expand_x=self.actor_expand_x,
                expand_y=self.actor_expand_y,
            )
            if is_near:
                return True
        return False

    def update(
        self,
        observations: list[TrackObs],
        timestamp_s: float,
        frame_h: int | None = None,
        frame_luma: float | None = None,
        diff_boxes: list[BoxXYXY] | None = None,
    ) -> list[AlertEvent]:
        """Process one frame of tracked observations and return any newly emitted AlertEvents."""
        if self._start_s is None:
            self._start_s = float(timestamp_s)
        self._last_timestamp_s = float(timestamp_s)
        self._frame_pre_existing.clear()

        # AEC settle / sudden illumination jump spawn-pause guard (never drops active tracks)
        if frame_luma is not None:
            luma_val = float(frame_luma)
            if (
                self._prev_luma is not None
                and abs(luma_val - self._prev_luma) >= self.luma_delta_thresh
            ):
                self.notify_led_transition(timestamp_s)
            self._prev_luma = luma_val
        spawn_paused = self.is_spawn_paused(timestamp_s)

        # 0. During warmup, absorb static background vehicles before recording actor history
        in_warmup_now = self.in_warmup(timestamp_s)
        if in_warmup_now:
            for obs in observations:
                if obs.cls_id == 1 and obs.conf >= self.actor_conf_thresh:
                    self._merge_static_vehicle(obs.xyxy)

        # 1. Record recent allowed person (0) and non-static vehicle (1) boxes + wake corridor
        keep_after = timestamp_s - max(self.actor_window_sec, self.pickup_clear_sec + 2.5)
        self._actor_history = [
            entry for entry in self._actor_history if entry[0] >= keep_after
        ]
        wake_keep_after = timestamp_s - max(self.vehicle_wake_sec, 0.0)
        self._vehicle_wake_history = [
            entry for entry in self._vehicle_wake_history if entry[0] >= wake_keep_after
        ]
        stale_vids = [
            vid
            for vid, (last_ts, _c, _mv) in self._vehicle_last_center.items()
            if last_ts < wake_keep_after
        ]
        for vid in stale_vids:
            del self._vehicle_last_center[vid]

        current_persons: list[TrackObs] = []
        current_actors: list[TrackObs] = []
        for obs in observations:
            if obs.cls_id == 0 and obs.conf >= self.actor_conf_thresh:
                current_persons.append(obs)
            if obs.cls_id in self.actor_classes and obs.conf >= self.actor_conf_thresh:
                if obs.cls_id == 1 and any(
                    _matches_static_box(obs.xyxy, static_vbox, self.static_iou_thresh)
                    for static_vbox in self._static_vehicle_boxes
                ):
                    continue
                current_actors.append(obs)
                self._actor_history.append(
                    (timestamp_s, obs.track_id, obs.cls_id, obs.xyxy)
                )
                if obs.cls_id == 1:
                    vcx, vcy = _box_center(obs.xyxy)
                    prev_v = self._vehicle_last_center.get(obs.track_id)
                    is_moving = False
                    if prev_v is not None:
                        _pts, (pcx, pcy), was_moving = prev_v
                        disp = math.hypot(vcx - pcx, vcy - pcy)
                        is_moving = was_moving or (disp >= self.vehicle_wake_min_disp_px)
                    self._vehicle_last_center[obs.track_id] = (timestamp_s, (vcx, vcy), is_moving)
                    if is_moving:
                        self._vehicle_wake_history.append(
                            (timestamp_s, obs.track_id, obs.xyxy)
                        )

        # 2. Filter litter (2) observations by confidence and optional ROI polygon
        litter_obs: list[tuple[TrackObs, str, bool]] = []
        detector_litter_boxes: list[BoxXYXY] = []
        for obs in observations:
            if obs.cls_id != 2 or obs.conf < self.litter_conf_thresh:
                continue
            cx, cy = _box_center(obs.xyxy)
            if self.roi_polygon and not point_in_polygon(cx, cy, self.roi_polygon):
                continue
            litter_obs.append((obs, "detector", False))
            detector_litter_boxes.append(obs.xyxy)

        # 2b. Optional gated class-agnostic MOG2 static-diff blobs (mandatory Stage-3 flag)
        if diff_boxes and not in_warmup_now and not spawn_paused:
            diff_preds: list[PredBox] = []
            for dbox in diff_boxes:
                dx1, dy1, dx2, dy2 = dbox
                if dx2 <= dx1 or dy2 <= dy1:
                    continue
                dcx, dcy = _box_center(dbox)
                if self.roi_polygon and not point_in_polygon(dcx, dcy, self.roi_polygon):
                    continue
                if any(
                    _matches_static_box(dbox, sb, self.static_iou_thresh)
                    for sb in self._static_litter_boxes
                ):
                    continue
                if any(compute_iou_xyxy(dbox, db) >= 0.25 for db in detector_litter_boxes):
                    continue
                diff_preds.append((2, float(dx1), float(dy1), float(dx2), float(dy2), 1.0))
            tracked_diffs = self._diff_tracker.update(diff_preds)
            for dobs in tracked_diffs:
                # Promote diff blobs only if overlapping a recent actor or 5s vehicle wake
                if dobs.track_id in self._tracks:
                    litter_obs.append((dobs, "mog2_diff", True))
                else:
                    aid, _acls = self._associate_actor(dobs.xyxy, timestamp_s)
                    if aid is not None:
                        litter_obs.append((dobs, "mog2_diff", True))
        elif diff_boxes is not None and not in_warmup_now and not spawn_paused:
            self._diff_tracker.update([])

        # 3. Warmup phase: absorb static background litter, never alert
        if in_warmup_now:
            for obs, _src, _req in litter_obs:
                self._merge_static_litter(obs.xyxy)
                self._frame_pre_existing[obs.track_id] = obs.xyxy
            return []

        events: list[AlertEvent] = []
        seen_ids: set[int] = set()
        current_litter_ids = {obs.track_id for obs, _src, _req in litter_obs}

        # 4. Update active non-static litter tracks
        for obs, obs_source, obs_requires_stage3 in litter_obs:
            if any(
                _matches_static_box(obs.xyxy, static_box, self.static_iou_thresh)
                for static_box in self._static_litter_boxes
            ):
                self._frame_pre_existing[obs.track_id] = obs.xyxy
                continue

            seen_ids.add(obs.track_id)
            cx, cy = _box_center(obs.xyxy)
            bw, bh = _box_wh(obs.xyxy)
            box_diag = math.hypot(bw, bh)
            move_thresh = max(25.0, 0.35 * box_diag)

            state = self._tracks.get(obs.track_id)
            # Spatial track-ID continuity for stationary candidates/alerts when ByteTrack resets ID
            if state is None:
                best_old_tid: int | None = None
                best_old_dist = float("inf")
                reassoc_max_gap = min(self.reassoc_window_sec, max(self.max_miss_sec, self.occlusion_grace_sec))
                for old_tid, old_st in self._tracks.items():
                    if old_tid in current_litter_ids or old_tid in seen_ids:
                        continue
                    if (not old_st.tier1_fired) and (
                        (timestamp_s - old_st.last_seen_s) > reassoc_max_gap
                    ):
                        continue
                    if not _matches_candidate_box(
                        obs.xyxy, old_st.last_xyxy, iou_thresh=self.reassoc_iou_thresh
                    ):
                        continue
                    ocx, ocy = _box_center(old_st.last_xyxy)
                    odist = math.hypot(cx - ocx, cy - ocy)
                    if odist < best_old_dist:
                        best_old_dist = odist
                        best_old_tid = old_tid
                if best_old_tid is not None:
                    old_st = self._tracks.pop(best_old_tid)
                    old_st.track_id = obs.track_id
                    if obs_source == "detector" and old_st.source == "mog2_diff":
                        old_st.source = "detector"
                        old_st.requires_stage3 = False
                    self._tracks[obs.track_id] = old_st
                    state = old_st

            carried_person: TrackObs | None = None
            for p_obs in current_persons:
                if _is_carried_by_person(
                    obs.xyxy,
                    p_obs.xyxy,
                    body_upper_frac=self.carried_body_ratio,
                    frame_h=frame_h,
                ):
                    carried_person = p_obs
                    break

            if state is None:
                if spawn_paused:
                    seen_ids.discard(obs.track_id)
                    continue
                actor_id, actor_cls = self._associate_actor(obs.xyxy, timestamp_s)
                if carried_person is not None and 0 in self.actor_classes:
                    actor_id, actor_cls = carried_person.track_id, 0
                state = _LitterTrackState(
                    track_id=obs.track_id,
                    first_seen_s=timestamp_s,
                    last_seen_s=timestamp_s,
                    hits=0 if carried_person is not None else 1,
                    anchor_center=(cx, cy),
                    stationary_since_s=timestamp_s,
                    associated_actor_id=actor_id,
                    associated_actor_cls=actor_cls,
                    tier1_fired=False,
                    tier1_time_s=None,
                    tier2_fired=False,
                    last_xyxy=obs.xyxy,
                    last_conf=obs.conf,
                    missing_since_s=None,
                    last_occluded_s=None,
                    status="CARRIED" if carried_person is not None else "CANDIDATE",
                    source=obs_source,
                    requires_stage3=obs_requires_stage3,
                )
                self._tracks[obs.track_id] = state
                if carried_person is not None:
                    continue
            else:
                state.last_seen_s = timestamp_s
                state.missing_since_s = None
                state.last_xyxy = obs.xyxy
                state.last_conf = obs.conf
                if obs_source == "detector" and state.source == "mog2_diff":
                    state.source = "detector"
                    state.requires_stage3 = False

                if carried_person is not None and not state.tier1_fired:
                    state.status = "CARRIED"
                    state.stationary_since_s = timestamp_s
                    state.hits = 0
                    state.anchor_center = (cx, cy)
                    if 0 in self.actor_classes:
                        state.associated_actor_id = carried_person.track_id
                        state.associated_actor_cls = 0
                    continue

                if not state.tier1_fired and state.status == "CARRIED":
                    state.status = "CANDIDATE"
                    state.stationary_since_s = timestamp_s
                    state.hits = 1
                    state.anchor_center = (cx, cy)
                else:
                    ax, ay = state.anchor_center
                    move_dist = math.hypot(cx - ax, cy - ay)
                    if move_dist > move_thresh:
                        # Moving object (e.g. carried bottle) resets stationary timer
                        state.stationary_since_s = timestamp_s
                        state.hits = 1
                        state.anchor_center = (cx, cy)
                        actor_id, actor_cls = self._associate_actor(obs.xyxy, timestamp_s)
                        state.associated_actor_id = actor_id
                        state.associated_actor_cls = actor_cls
                    else:
                        state.anchor_center = (0.85 * ax + 0.15 * cx, 0.85 * ay + 0.15 * cy)
                        state.hits += 1
                        if state.associated_actor_id is None:
                            actor_id, actor_cls = self._associate_actor(obs.xyxy, timestamp_s)
                            if actor_id is not None:
                                state.associated_actor_id = actor_id
                                state.associated_actor_cls = actor_cls

            # Tier 1 check
            if (
                not state.tier1_fired
                and state.associated_actor_id is not None
                and state.hits >= self.min_confirm_hits
                and (timestamp_s - state.stationary_since_s) >= self.tier1_sec
            ):
                state.tier1_fired = True
                state.tier1_time_s = timestamp_s
                state.status = "DROPPED"
                actor_label = CLASS_NAMES.get(
                    state.associated_actor_cls if state.associated_actor_cls is not None else -1,
                    "actor",
                )
                src_suffix = " [MOG2-DIFF]" if state.source == "mog2_diff" else ""
                events.append(
                    AlertEvent(
                        tier="TIER1_LITTER_DROPPED",
                        timestamp_s=timestamp_s,
                        litter_track_id=state.track_id,
                        actor_track_id=state.associated_actor_id,
                        actor_cls=state.associated_actor_cls,
                        xyxy=state.last_xyxy,
                        conf=state.last_conf,
                        message=(
                            f"Litter #{state.track_id} dropped near "
                            f"{actor_label} #{state.associated_actor_id}{src_suffix}"
                        ),
                        source=state.source,
                        requires_stage3=state.requires_stage3,
                    )
                )

            # Tier 2a check (present this frame)
            if (
                state.tier1_fired
                and not state.tier2_fired
                and state.tier1_time_s is not None
                and (timestamp_s - state.tier1_time_s) >= self.tier2_sec
            ):
                state.tier2_fired = True
                state.status = "ABANDONED"
                events.append(
                    AlertEvent(
                        tier="TIER2A_CONFIRMED_ABANDONED",
                        timestamp_s=timestamp_s,
                        litter_track_id=state.track_id,
                        actor_track_id=state.associated_actor_id,
                        actor_cls=state.associated_actor_cls,
                        xyxy=state.last_xyxy,
                        conf=state.last_conf,
                        message=(
                            f"Litter #{state.track_id} confirmed abandoned after "
                            f"{timestamp_s - state.tier1_time_s:.1f}s"
                        ),
                        source=state.source,
                        requires_stage3=state.requires_stage3,
                    )
                )

        # 5. Handle tracks missing in current frame (with 1.5s actor-occlusion grace buffer)
        to_prune: list[int] = []
        for tid, state in self._tracks.items():
            if tid in seen_ids:
                continue

            if state.tier1_fired and not state.tier2_fired:
                if state.missing_since_s is None:
                    state.missing_since_s = timestamp_s

                missed_dur = timestamp_s - state.missing_since_s
                if missed_dur >= self.pickup_clear_sec:
                    if self._person_near_between(
                        state.last_xyxy,
                        start_ts=state.missing_since_s - 2.0,
                        end_ts=timestamp_s,
                    ):
                        state.tier2_fired = True
                        state.status = "CANCELLED"
                        events.append(
                            AlertEvent(
                                tier="TIER2B_CANCELLED_PICKED_UP",
                                timestamp_s=timestamp_s,
                                litter_track_id=state.track_id,
                                actor_track_id=state.associated_actor_id,
                                actor_cls=state.associated_actor_cls,
                                xyxy=state.last_xyxy,
                                conf=state.last_conf,
                                message=(
                                    f"Litter #{state.track_id} picked up by person; "
                                    "alert cancelled"
                                ),
                                source=state.source,
                                requires_stage3=state.requires_stage3,
                            )
                        )
                elif (
                    state.tier1_time_s is not None
                    and (timestamp_s - state.tier1_time_s) >= self.tier2_sec
                ):
                    state.tier2_fired = True
                    state.status = "ABANDONED"
                    events.append(
                        AlertEvent(
                            tier="TIER2A_CONFIRMED_ABANDONED",
                            timestamp_s=timestamp_s,
                            litter_track_id=state.track_id,
                            actor_track_id=state.associated_actor_id,
                            actor_cls=state.associated_actor_cls,
                            xyxy=state.last_xyxy,
                            conf=state.last_conf,
                            message=(
                                f"Litter #{state.track_id} confirmed abandoned after "
                                f"{timestamp_s - state.tier1_time_s:.1f}s"
                            ),
                            source=state.source,
                            requires_stage3=state.requires_stage3,
                        )
                    )
            elif not state.tier1_fired:
                lcx, lcy = _box_center(state.last_xyxy)
                is_occluded = any(
                    compute_iou_xyxy(state.last_xyxy, aobs.xyxy) >= 0.05
                    or (
                        aobs.xyxy[0] <= lcx <= aobs.xyxy[2]
                        and aobs.xyxy[1] <= lcy <= aobs.xyxy[3]
                    )
                    for aobs in current_actors
                )
                if is_occluded:
                    state.last_occluded_s = timestamp_s
                grace_limit = (
                    max(self.max_miss_sec, self.occlusion_grace_sec)
                    if state.last_occluded_s is not None
                    and (timestamp_s - state.last_occluded_s) <= self.occlusion_grace_sec
                    else self.max_miss_sec
                )
                if (timestamp_s - state.last_seen_s) > grace_limit:
                    to_prune.append(tid)

        for tid in to_prune:
            del self._tracks[tid]

        return events


class SimpleIoUTracker:
    """Lightweight class-aware greedy IoU fallback tracker when boxes.id is None."""

    def __init__(
        self,
        iou_thresh: float = 0.30,
        max_age_frames: int = 15,
        start_id: int = 1,
    ) -> None:
        self.iou_thresh = float(iou_thresh)
        self.max_age_frames = int(max_age_frames)
        self._next_id = int(start_id)
        # track_id -> (cls_id, xyxy, age)
        self._active: dict[int, tuple[int, BoxXYXY, int]] = {}

    def reset(self) -> None:
        """Clear active tracks."""
        self._active.clear()

    def update(self, detections: list[PredBox]) -> list[TrackObs]:
        """Assign persistent track IDs to (cls_id, x1, y1, x2, y2, conf) detections."""
        if not detections:
            to_del = [
                tid for tid, (_c, _b, age) in self._active.items() if age + 1 > self.max_age_frames
            ]
            for tid in to_del:
                del self._active[tid]
            for tid, (c, b, age) in list(self._active.items()):
                self._active[tid] = (c, b, age + 1)
            return []

        matched_tids: set[int] = set()
        results: list[TrackObs] = []

        # Sort detections descending by confidence for deterministic greedy assignment
        ordered = sorted(detections, key=lambda d: d[5], reverse=True)
        for cls_id, x1, y1, x2, y2, conf in ordered:
            if x2 <= x1 or y2 <= y1:
                continue
            box: BoxXYXY = (float(x1), float(y1), float(x2), float(y2))

            best_iou = 0.0
            best_tid: int | None = None
            for tid, (t_cls, t_box, _age) in self._active.items():
                if tid in matched_tids or t_cls != cls_id:
                    continue
                iou = compute_iou_xyxy(box, t_box)
                if iou >= self.iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1

            matched_tids.add(best_tid)
            self._active[best_tid] = (cls_id, box, 0)
            results.append(TrackObs(track_id=best_tid, cls_id=cls_id, xyxy=box, conf=float(conf)))

        # Age unmatched tracks and prune expired ones
        for tid in list(self._active.keys()):
            if tid in matched_tids:
                continue
            t_cls, t_box, age = self._active[tid]
            if age + 1 > self.max_age_frames:
                del self._active[tid]
            else:
                self._active[tid] = (t_cls, t_box, age + 1)

        return results


def extract_actor_ground_crops(
    frame_w: int,
    frame_h: int,
    actor_boxes: list[BoxXYXY],
    max_crops: int = 2,
    crop_scale: float = 1.6,
    min_crop_size: int = 256,
) -> list[tuple[int, int, int, int]]:
    """Return up to `max_crops` clamped square lower-body/ground crops around active actors."""
    if frame_w <= 0 or frame_h <= 0 or max_crops <= 0 or not actor_boxes:
        return []

    valid_boxes = [b for b in actor_boxes if b[2] > b[0] and b[3] > b[1]]
    if not valid_boxes:
        return []

    # Prioritize largest (closest) actors
    valid_boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)

    max_square = min(frame_w, frame_h)
    crops: list[tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in valid_boxes[:max_crops]:
        w = x2 - x1
        h = y2 - y1
        cx = (x1 + x2) * 0.5
        cy = y1 + 0.85 * h  # focus on lower-body / ground plane around feet/tires

        side = int(round(max(float(min_crop_size), max(w, h) * crop_scale)))
        side = max(1, min(side, max_square))

        half = side * 0.5
        cx1 = int(round(cx - half))
        cy1 = int(round(cy - half))

        cx1 = max(0, min(cx1, frame_w - side))
        cy1 = max(0, min(cy1, frame_h - side))
        cx2 = cx1 + side
        cy2 = cy1 + side
        crops.append((cx1, cy1, cx2, cy2))

    return crops


def render_hud(
    frame_bgr: Any,
    observations: list[TrackObs],
    track_states: dict[int, dict[str, Any]],
    fps: float,
    warmup_remaining_s: float,
    active_alerts: list[AlertEvent],
    roi_polygon: list[tuple[float, float]] | None = None,
) -> Any:
    """Draw ROI, tracked bounding boxes, status labels, alert banner, and key hints onto a copy."""
    import cv2
    import numpy as np

    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    if roi_polygon and len(roi_polygon) >= 3:
        pts = np.array([[int(round(px)), int(round(py))] for px, py in roi_polygon], dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=True, color=_BGR_ROI, thickness=2)

    for obs in observations:
        x1, y1, x2, y2 = [int(round(v)) for v in obs.xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        if obs.cls_id == 0:
            color = _BGR_PERSON
            label = f"person #{obs.track_id} {obs.conf:.2f}"
        elif obs.cls_id == 1:
            color = _BGR_VEHICLE
            label = f"vehicle #{obs.track_id} {obs.conf:.2f}"
        else:
            st = track_states.get(obs.track_id, {})
            status = st.get("status", "LITTER")
            if status == "PRE_EXISTING":
                color = _BGR_PRE_EXISTING
                label = f"PRE-EXISTING #{obs.track_id}"
            elif status == "CARRIED":
                color = _BGR_CARRIED
                label = f"CARRIED #{obs.track_id}"
            elif status == "CANDIDATE":
                color = _BGR_CANDIDATE
                elapsed = float(st.get("stationary_elapsed_s", 0.0))
                label = f"CANDIDATE #{obs.track_id} {elapsed:.1f}s"
            elif status in ("DROPPED", "ABANDONED"):
                color = _BGR_DROPPED
                label = f"DROPPED! #{obs.track_id}"
            else:
                color = _BGR_LITTER_DEFAULT
                label = f"litter #{obs.track_id} {obs.conf:.2f}"

        thickness = 3 if (obs.cls_id == 2 and color == _BGR_DROPPED) else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        ty = max(16, y1 - 6)
        cv2.putText(
            canvas,
            label,
            (x1, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )

    # Top status bar
    cv2.rectangle(canvas, (0, 0), (w, 34), (20, 20, 20), -1)
    status_txt = (
        f"WARMUP: {warmup_remaining_s:.1f}s"
        if warmup_remaining_s > 0.0
        else "ACTIVE MONITORING"
    )
    header = f"FPS: {fps:.1f} | {status_txt} | Keys: [q]uit [b]recalib [r]eset [s]nap"
    cv2.putText(
        canvas,
        header,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    if active_alerts:
        latest = active_alerts[-1]
        banner_color = (0, 0, 200) if "TIER1" in latest.tier or "TIER2A" in latest.tier else (0, 140, 0)
        cv2.rectangle(canvas, (0, 36), (w, 68), banner_color, -1)
        cv2.putText(
            canvas,
            f"{latest.tier}: {latest.message}",
            (10, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return canvas


def load_roi_polygon(
    roi_json: Path,
    frame_w: int,
    frame_h: int,
) -> list[tuple[float, float]]:
    """Load ROI polygon points from JSON; scales normalized [0..1] coords to pixel space."""
    payload = json.loads(roi_json.read_text(encoding="utf-8"))
    raw_points = payload.get("points", [])
    pts = [(float(p[0]), float(p[1])) for p in raw_points if len(p) >= 2]
    if not pts:
        return []

    is_normalized = all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in pts)
    if is_normalized:
        return [(x * frame_w, y * frame_h) for x, y in pts]
    return pts


def list_cameras(max_index: int = 8) -> list[int]:
    """Probe OpenCV camera indices 0..max_index-1 and return indices that open."""
    import cv2

    available: list[int] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        try:
            if cap is not None and cap.isOpened():
                available.append(idx)
        finally:
            if cap is not None:
                cap.release()
    return available


def _play_alert_chime() -> None:
    """Trigger a non-blocking macOS alert chime."""
    try:
        subprocess.Popen(
            ["afplay", "/System/Library/Sounds/Glass.aiff"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        pass


def _to_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if hasattr(val, "detach"):
        val = val.detach()
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "tolist"):
        return list(val.tolist())
    return list(val)


def _extract_tracked_or_raw(
    result: Any,
    fallback_tracker: SimpleIoUTracker,
    actor_conf: float,
    litter_conf: float,
    actor_classes: tuple[int, ...] = (0, 1),
) -> list[TrackObs]:
    """Extract TrackObs from Ultralytics track/predict Result, falling back to SimpleIoUTracker."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        fallback_tracker.update([])
        return []

    xyxy_list = _to_list(getattr(boxes, "xyxy", None))
    cls_list = _to_list(getattr(boxes, "cls", None))
    conf_list = _to_list(getattr(boxes, "conf", None))
    id_raw = getattr(boxes, "id", None)
    id_list = _to_list(id_raw) if id_raw is not None else []

    if len(id_list) == len(xyxy_list) and len(xyxy_list) > 0:
        obs_list: list[TrackObs] = []
        for tid, coords, cls_v, conf_v in zip(id_list, xyxy_list, cls_list, conf_list):
            cid = int(cls_v)
            if cid in (0, 1) and cid not in actor_classes:
                continue
            cf = float(conf_v)
            min_c = litter_conf if cid == 2 else actor_conf
            if cf < min_c:
                continue
            x1, y1, x2, y2 = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
            if x2 > x1 and y2 > y1:
                obs_list.append(TrackObs(track_id=int(tid), cls_id=cid, xyxy=(x1, y1, x2, y2), conf=cf))
        return obs_list

    raw_preds: list[PredBox] = []
    for coords, cls_v, conf_v in zip(xyxy_list, cls_list, conf_list):
        cid = int(cls_v)
        if cid in (0, 1) and cid not in actor_classes:
            continue
        cf = float(conf_v)
        min_c = litter_conf if cid == 2 else actor_conf
        if cf < min_c:
            continue
        x1, y1, x2, y2 = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
        if x2 > x1 and y2 > y1:
            raw_preds.append((cid, x1, y1, x2, y2, cf))
    return fallback_tracker.update(raw_preds)


def _extract_raw_preds(result: Any) -> list[PredBox]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy_list = _to_list(getattr(boxes, "xyxy", None))
    cls_list = _to_list(getattr(boxes, "cls", None))
    conf_list = _to_list(getattr(boxes, "conf", None))
    preds: list[PredBox] = []
    for coords, cls_v, conf_v in zip(xyxy_list, cls_list, conf_list):
        x1, y1, x2, y2 = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
        if x2 > x1 and y2 > y1:
            preds.append((int(cls_v), x1, y1, x2, y2, float(conf_v)))
    return preds


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for live litter detection."""
    parser = argparse.ArgumentParser(
        description="Live camera / video ByteTrack two-tier littering detection pipeline."
    )
    parser.add_argument("--profile", default=None, help="Named model profile from configs/models.yaml.")
    parser.add_argument("--use-onnx", action="store_true", help="Use ONNX artifact when --profile is set.")
    parser.add_argument("--model", default=None, help="Path to model weights, ONNX file, or variant.")
    parser.add_argument(
        "--backend",
        default="auto",
        help="Detector backend (auto, ultralytics, onnx, rfdetr, yolox, or custom registered).",
    )
    parser.add_argument("--source", default="0", help="Camera index or video file path (default: 0).")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference image size (default: profile or 640).")
    parser.add_argument("--conf", type=float, default=None, help="Person/vehicle confidence threshold.")
    parser.add_argument("--litter-conf", type=float, default=None, help="Litter confidence threshold.")
    parser.add_argument("--device", default="mps", help="Inference device (default: mps).")
    parser.add_argument("--warmup-sec", type=float, default=3.0, help="Background warmup seconds.")
    parser.add_argument("--tier1-sec", type=float, default=1.5, help="Tier 1 stationary drop seconds.")
    parser.add_argument("--tier2-sec", type=float, default=5.0, help="Tier 2 confirmed abandoned seconds.")
    parser.add_argument(
        "--vehicle-wake-sec",
        type=float,
        default=5.0,
        help="Rolling wake corridor seconds behind moving vehicles.",
    )
    parser.add_argument(
        "--enable-static-diff",
        action="store_true",
        help="Enable shadow-filtered MOG2 static-background diff catcher (requires Stage 3).",
    )
    parser.add_argument("--roi-json", type=Path, default=None, help="Optional ROI polygon JSON path.")
    parser.add_argument(
        "--actor-classes",
        default="all",
        help="Actor classes to track: all, person, vehicle, or comma-separated IDs/names.",
    )
    parser.add_argument(
        "--zoom-cascade",
        action="store_true",
        help="Run secondary high-res crops around active actors for tiny litter.",
    )
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=DEFAULT_RECORD_DIR,
        help="Root directory for session recordings, events.jsonl, and alert snapshots.",
    )
    parser.add_argument("--no-record", action="store_true", help="Disable video/event recording.")
    parser.add_argument("--no-display", action="store_true", help="Run headless without GUI window.")
    parser.add_argument("--sound", action="store_true", help="Play macOS chime on Tier 1 alerts.")
    parser.add_argument("--list-cameras", action="store_true", help="List available camera indices and exit.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for batch/smoke runs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for live littering detector."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_cameras:
        cams = list_cameras()
        print(f"Available cameras: {cams}")
        return 0

    if not args.model and not args.profile:
        parser.error("Specify --profile or --model unless --list-cameras is specified.")

    import cv2
    from scripts.detectors import create_detector, create_detector_from_profile, load_model_profile
    from scripts.static_diff_catcher import StaticDiffCatcher

    if args.profile:
        profile_data = load_model_profile(args.profile)
        eff_imgsz = int(args.imgsz if args.imgsz is not None else profile_data.get("imgsz", 640))
        eff_conf = float(args.conf if args.conf is not None else profile_data.get("conf", 0.30))
        eff_litter_conf = float(
            args.litter_conf if args.litter_conf is not None else profile_data.get("litter_conf", 0.28)
        )
        detector = create_detector_from_profile(
            args.profile,
            use_onnx=bool(args.use_onnx),
            device="cpu" if args.use_onnx else str(args.device),
        )
    else:
        eff_imgsz = int(args.imgsz if args.imgsz is not None else 640)
        eff_conf = float(args.conf if args.conf is not None else 0.30)
        eff_litter_conf = float(args.litter_conf if args.litter_conf is not None else 0.28)
        detector = create_detector(args.model, backend=args.backend, device=args.device)

    is_camera = str(args.source).isdigit()
    src_val: int | str = int(args.source) if is_camera else str(args.source)
    cap = cv2.VideoCapture(src_val)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {args.source!r}")

    fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    video_fps = fps_raw if 1.0 <= fps_raw <= 120.0 else 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    roi_polygon: list[tuple[float, float]] | None = None
    if args.roi_json is not None and frame_w > 0 and frame_h > 0:
        roi_polygon = load_roi_polygon(args.roi_json, frame_w, frame_h)

    actor_classes = parse_actor_classes(args.actor_classes)
    engine = LitterEventEngine(
        warmup_sec=args.warmup_sec,
        tier1_sec=args.tier1_sec,
        tier2_sec=args.tier2_sec,
        roi_polygon=roi_polygon,
        litter_conf_thresh=eff_litter_conf,
        actor_conf_thresh=eff_conf,
        actor_classes=actor_classes,
        vehicle_wake_sec=args.vehicle_wake_sec,
    )
    diff_catcher = StaticDiffCatcher() if args.enable_static_diff else None
    fallback_tracker = SimpleIoUTracker()
    zoom_tracker = SimpleIoUTracker(start_id=100_000)

    session_dir: Path | None = None
    writer: Any = None
    events_file: Any = None
    if not args.no_record:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = Path(args.record_dir) / f"session_{stamp}"
        session_dir.mkdir(parents=True, exist_ok=True)
        events_file = (session_dir / "events.jsonl").open("a", encoding="utf-8")

    active_alerts: list[AlertEvent] = []
    alert_idx = 0
    manual_snap_idx = 0
    frame_idx = 0
    prev_wall = time.perf_counter()
    fps_ema = video_fps
    base_conf = min(eff_conf, eff_litter_conf)

    try:
        while True:
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break

            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break

            fh, fw = frame_bgr.shape[:2]
            if args.roi_json is not None and roi_polygon is None:
                roi_polygon = load_roi_polygon(args.roi_json, fw, fh)
                engine.roi_polygon = roi_polygon

            if writer is None and session_dir is not None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(session_dir / "recording.mp4"),
                    fourcc,
                    video_fps,
                    (fw, fh),
                )

            now_wall = time.perf_counter()
            dt = max(1e-4, now_wall - prev_wall)
            prev_wall = now_wall
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            timestamp_s = time.monotonic() if is_camera else (frame_idx / video_fps)

            tracked = detector.track_frame(
                frame_bgr,
                imgsz=eff_imgsz,
                conf=base_conf,
            )
            if tracked is not None:
                observations = []
                for tid, cid, x1, y1, x2, y2, cf in tracked:
                    if cid in (0, 1) and cid not in actor_classes:
                        continue
                    min_c = eff_litter_conf if cid == 2 else eff_conf
                    if cf < min_c:
                        continue
                    if x2 > x1 and y2 > y1:
                        observations.append(
                            TrackObs(track_id=int(tid), cls_id=int(cid), xyxy=(x1, y1, x2, y2), conf=float(cf))
                        )
            else:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                raw_dets = detector.predict_one(
                    frame_rgb,
                    imgsz=eff_imgsz,
                    conf=base_conf,
                )
                filtered_preds: list[PredBox] = []
                for cid, x1, y1, x2, y2, cf in raw_dets:
                    if cid in (0, 1) and cid not in actor_classes:
                        continue
                    min_c = eff_litter_conf if cid == 2 else eff_conf
                    if cf < min_c:
                        continue
                    if x2 > x1 and y2 > y1:
                        filtered_preds.append((int(cid), x1, y1, x2, y2, float(cf)))
                observations = fallback_tracker.update(filtered_preds)

            # Optional zoom-cascade on actor lower-body/ground crops for tiny litter
            if args.zoom_cascade:
                actor_boxes = [obs.xyxy for obs in observations if obs.cls_id in actor_classes]
                if actor_boxes:
                    crops_coords = extract_actor_ground_crops(fw, fh, actor_boxes)
                    if crops_coords:
                        crop_rgbs = [
                            cv2.cvtColor(frame_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
                            for cx1, cy1, cx2, cy2 in crops_coords
                        ]
                        crop_preds = detector.predict_batch(
                            crop_rgbs,
                            imgsz=min(eff_imgsz, 640),
                            conf=eff_litter_conf,
                        )
                        base_litter_boxes = [obs.xyxy for obs in observations if obs.cls_id == 2]
                        extra_litter: list[PredBox] = []
                        for tile, tile_preds in zip(crops_coords, crop_preds):
                            local_litter = [
                                d for d in tile_preds
                                if d[0] == 2 and d[5] >= eff_litter_conf
                            ]
                            mapped = map_tile_boxes_to_global(local_litter, tile, fw, fh)
                            for det in mapped:
                                d_box = (det[1], det[2], det[3], det[4])
                                if not any(compute_iou_xyxy(d_box, b) >= 0.45 for b in base_litter_boxes):
                                    extra_litter.append(det)
                        if extra_litter:
                            extra_nms = class_aware_nms_xyxy(extra_litter, iou_thresh=0.45)
                            observations.extend(zoom_tracker.update(extra_nms))
                        else:
                            zoom_tracker.update([])
                    else:
                        zoom_tracker.update([])
                else:
                    zoom_tracker.update([])

            diff_boxes = None
            frame_luma = None
            if diff_catcher is not None:
                diff_boxes, _paused, frame_luma = diff_catcher.update(
                    frame_bgr, timestamp_s=timestamp_s
                )
            new_events = engine.update(
                observations,
                timestamp_s=timestamp_s,
                frame_h=fh,
                frame_luma=frame_luma,
                diff_boxes=diff_boxes,
            )
            annotated = render_hud(
                frame_bgr=frame_bgr,
                observations=observations,
                track_states=engine.get_track_states(),
                fps=fps_ema,
                warmup_remaining_s=engine.warmup_remaining(timestamp_s),
                active_alerts=active_alerts + new_events,
                roi_polygon=roi_polygon,
            )

            for ev in new_events:
                alert_idx += 1
                active_alerts.append(ev)
                if events_file is not None:
                    events_file.write(json.dumps(asdict(ev)) + "\n")
                    events_file.flush()
                if session_dir is not None:
                    snap_path = session_dir / f"alert_{alert_idx}_{ev.tier}.jpg"
                    cv2.imwrite(str(snap_path), annotated)
                if args.sound and ev.tier == "TIER1_LITTER_DROPPED":
                    _play_alert_chime()

            if writer is not None:
                writer.write(annotated)

            if not args.no_display:
                cv2.imshow("Litter Edge Detector", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("b"):
                    engine.recalibrate_background(now_s=timestamp_s)
                    active_alerts.clear()
                elif key == ord("r"):
                    engine.reset_alerts()
                    active_alerts.clear()
                elif key == ord("s") and session_dir is not None:
                    manual_snap_idx += 1
                    cv2.imwrite(str(session_dir / f"snapshot_{manual_snap_idx}.jpg"), annotated)

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if events_file is not None:
            events_file.close()
        if not args.no_display:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
