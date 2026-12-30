"""Deterministic event-level video evaluator for front-gate drop/hard-negative clips."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.detectors import create_detector, create_detector_from_profile, load_model_profile
from scripts.eval_inference_tuning import PredBox, class_aware_nms_xyxy, compute_iou_xyxy, map_tile_boxes_to_global
from scripts.live_litter_detector import (
    LitterEventEngine,
    SimpleIoUTracker,
    TrackObs,
    extract_actor_ground_crops,
    load_roi_polygon,
    parse_actor_classes,
)
from scripts.static_diff_catcher import StaticDiffCatcher


def _event_tier(ev: Any) -> str:
    return str(ev["tier"] if isinstance(ev, dict) else getattr(ev, "tier", ""))


def _event_ts(ev: Any) -> float:
    return float(ev["timestamp_s"] if isinstance(ev, dict) else getattr(ev, "timestamp_s", 0.0))


def evaluate_video_events(
    gt_events: Sequence[dict[str, Any]],
    pred_events: Sequence[Any],
    duration_s: float,
    match_tolerance_s: float = 3.0,
) -> dict[str, Any]:
    """Evaluate Tier-1 predicted drop events against ground-truth drop and hard-negative windows."""
    if duration_s < 0.0:
        raise ValueError(f"duration_s must be >= 0, got {duration_s}")
    if match_tolerance_s < 0.0:
        raise ValueError(f"match_tolerance_s must be >= 0, got {match_tolerance_s}")

    tier1_preds = sorted(
        [ev for ev in pred_events if _event_tier(ev) == "TIER1_LITTER_DROPPED"],
        key=_event_ts,
    )
    gt_drops = sorted(
        [g for g in gt_events if str(g.get("event_type", "")).lower() == "drop"],
        key=lambda g: float(g["start_s"]),
    )
    gt_hard_negs = sorted(
        [g for g in gt_events if str(g.get("event_type", "")).lower() == "hard_negative"],
        key=lambda g: float(g["start_s"]),
    )

    matched_pred_idx: set[int] = set()
    latencies: list[float] = []
    drop_details: list[dict[str, Any]] = []

    tp = 0
    fn = 0
    for gt in gt_drops:
        win_start = float(gt["start_s"]) - 0.5
        win_end = float(gt["end_s"]) + float(match_tolerance_s)
        found_idx: int | None = None
        for idx, pred in enumerate(tier1_preds):
            if idx in matched_pred_idx:
                continue
            pts = _event_ts(pred)
            if win_start <= pts <= win_end:
                found_idx = idx
                break
        if found_idx is not None:
            matched_pred_idx.add(found_idx)
            pts = _event_ts(tier1_preds[found_idx])
            lat = pts - float(gt["start_s"])
            latencies.append(lat)
            tp += 1
            drop_details.append(
                {
                    "id": gt.get("id", ""),
                    "matched": True,
                    "pred_ts": round(pts, 3),
                    "latency_s": round(lat, 3),
                }
            )
        else:
            fn += 1
            drop_details.append(
                {
                    "id": gt.get("id", ""),
                    "matched": False,
                    "pred_ts": None,
                    "latency_s": None,
                }
            )

    unmatched_preds = [
        pred for idx, pred in enumerate(tier1_preds) if idx not in matched_pred_idx
    ]
    fp = len(unmatched_preds)

    hard_neg_clean = 0
    for hn in gt_hard_negs:
        h_start = float(hn["start_s"]) - 0.5
        h_end = float(hn["end_s"]) + float(match_tolerance_s)
        triggered = any(h_start <= _event_ts(p) <= h_end for p in unmatched_preds)
        if not triggered:
            hard_neg_clean += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    hours = duration_s / 3600.0 if duration_s > 0 else 0.0
    false_alerts_per_hour = (fp / hours) if hours > 0 else 0.0
    hard_neg_total = len(gt_hard_negs)
    hard_neg_pass_rate = (
        hard_neg_clean / hard_neg_total if hard_neg_total > 0 else 1.0
    )

    return {
        "duration_s": round(duration_s, 3),
        "match_tolerance_s": round(match_tolerance_s, 3),
        "gt_drops": len(gt_drops),
        "pred_tier1_total": len(tier1_preds),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_alerts_per_hour": round(false_alerts_per_hour, 2),
        "mean_tier1_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "hard_neg_total": hard_neg_total,
        "hard_neg_clean": hard_neg_clean,
        "hard_neg_pass_rate": round(hard_neg_pass_rate, 4),
        "drop_details": drop_details,
    }


def format_video_eval_markdown(summary: dict[str, Any]) -> str:
    """Format event-level video evaluation results as a concise Markdown report."""
    lines = [
        f"# Video Event Evaluation — `{summary.get('label', 'run')}`",
        "",
        f"- **Video:** `{summary.get('video', '')}` (`{summary.get('duration_s', 0.0):.1f}s`, `{summary.get('frames', 0)}` frames, `{summary.get('fps', 0.0):.2f} FPS`)",
        f"- **Zoom Cascade:** `{summary.get('zoom_cascade', False)}` | **Static Diff:** `{summary.get('enable_static_diff', False)}`",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Drops (`TP / GT`) | {summary['tp']} / {summary['gt_drops']} |",
        f"| False Positives (`FP`) | {summary['fp']} |",
        f"| Missed (`FN`) | {summary['fn']} |",
        f"| Precision | {summary['precision']:.4f} |",
        f"| Recall | {summary['recall']:.4f} |",
        f"| F1 | {summary['f1']:.4f} |",
        f"| False Alerts / hr | {summary['false_alerts_per_hour']:.2f} |",
        f"| Mean Tier-1 Latency | {summary['mean_tier1_latency_s']} s |",
        f"| Hard-Neg Pass Rate | {summary['hard_neg_clean']} / {summary['hard_neg_total']} ({summary['hard_neg_pass_rate']:.2%}) |",
        "",
    ]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate any registered detector profile on a labeled video clip."
    )
    parser.add_argument("--video", type=Path, required=True, help="Path to input video clip.")
    parser.add_argument("--gt-json", type=Path, required=True, help="Path to GT events JSON.")
    parser.add_argument("--profile", default=None, help="Model profile name in configs/models.yaml.")
    parser.add_argument("--model", default=None, help="Explicit model path (when --profile is omitted).")
    parser.add_argument("--backend", default="auto", help="Backend override when using --model.")
    parser.add_argument("--use-onnx", action="store_true", help="Use ONNX artifact for --profile.")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference image size override.")
    parser.add_argument("--conf", type=float, default=None, help="Actor confidence override.")
    parser.add_argument("--litter-conf", type=float, default=None, help="Litter confidence override.")
    parser.add_argument("--actor-classes", default="all", help="all, person, or vehicle.")
    parser.add_argument("--roi-json", type=Path, default=None, help="Optional ROI polygon JSON.")
    parser.add_argument("--zoom-cascade", action="store_true", help="Enable actor-anchored zoom cascade.")
    parser.add_argument("--enable-static-diff", action="store_true", help="Enable gated MOG2 diff catcher.")
    parser.add_argument("--warmup-sec", type=float, default=3.0)
    parser.add_argument("--tier1-sec", type=float, default=1.5)
    parser.add_argument("--vehicle-wake-sec", type=float, default=5.0)
    parser.add_argument("--match-tolerance-s", type=float, default=3.0)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    import cv2

    args = build_arg_parser().parse_args(argv)
    if not args.profile and not args.model:
        raise ValueError("Specify either --profile or --model.")

    if args.profile:
        prof = load_model_profile(args.profile)
        imgsz = int(args.imgsz if args.imgsz is not None else prof.get("imgsz", 640))
        actor_conf = float(args.conf if args.conf is not None else prof.get("conf", 0.30))
        litter_conf = float(
            args.litter_conf if args.litter_conf is not None else prof.get("litter_conf", 0.28)
        )
        detector = create_detector_from_profile(
            args.profile,
            use_onnx=bool(args.use_onnx),
            device="cpu" if args.use_onnx else str(args.device),
        )
        label = f"{args.profile}{'_onnx' if args.use_onnx else ''}"
    else:
        imgsz = int(args.imgsz if args.imgsz is not None else 640)
        actor_conf = float(args.conf if args.conf is not None else 0.30)
        litter_conf = float(args.litter_conf if args.litter_conf is not None else 0.28)
        detector = create_detector(args.model, backend=args.backend, device=str(args.device))
        label = Path(str(args.model)).stem

    gt_payload = json.loads(args.gt_json.read_text(encoding="utf-8"))
    gt_events = list(gt_payload.get("events", []))

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    video_fps = fps_raw if 1.0 <= fps_raw <= 120.0 else 30.0
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    roi_polygon = load_roi_polygon(args.roi_json, fw, fh) if (args.roi_json and fw > 0 and fh > 0) else None
    actor_classes = parse_actor_classes(args.actor_classes)

    engine = LitterEventEngine(
        warmup_sec=args.warmup_sec,
        tier1_sec=args.tier1_sec,
        vehicle_wake_sec=args.vehicle_wake_sec,
        roi_polygon=roi_polygon,
        litter_conf_thresh=litter_conf,
        actor_conf_thresh=actor_conf,
        actor_classes=actor_classes,
    )
    diff_catcher = StaticDiffCatcher() if args.enable_static_diff else None
    fallback_tracker = SimpleIoUTracker()
    zoom_tracker = SimpleIoUTracker(start_id=100_000)

    emitted_events: list[dict[str, Any]] = []
    frame_idx = 0
    base_conf = min(actor_conf, litter_conf)
    t0 = time.perf_counter()

    try:
        while True:
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            cur_h, cur_w = frame_bgr.shape[:2]
            ts = frame_idx / video_fps

            tracked = detector.track_frame(frame_bgr, imgsz=imgsz, conf=base_conf)
            if tracked is not None:
                observations = [
                    TrackObs(track_id=int(tid), cls_id=int(cid), xyxy=(x1, y1, x2, y2), conf=float(cf))
                    for tid, cid, x1, y1, x2, y2, cf in tracked
                    if (cid not in (0, 1) or cid in actor_classes)
                    and cf >= (litter_conf if cid == 2 else actor_conf)
                    and x2 > x1
                    and y2 > y1
                ]
            else:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                preds = detector.predict_one(rgb, imgsz=imgsz, conf=base_conf)
                filtered: list[PredBox] = [
                    (int(cid), x1, y1, x2, y2, float(cf))
                    for cid, x1, y1, x2, y2, cf in preds
                    if (cid not in (0, 1) or cid in actor_classes)
                    and cf >= (litter_conf if cid == 2 else actor_conf)
                    and x2 > x1
                    and y2 > y1
                ]
                observations = fallback_tracker.update(filtered)

            if args.zoom_cascade:
                actor_boxes = [obs.xyxy for obs in observations if obs.cls_id in actor_classes]
                crops_coords = extract_actor_ground_crops(cur_w, cur_h, actor_boxes) if actor_boxes else []
                if crops_coords:
                    crop_rgbs = [
                        cv2.cvtColor(frame_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
                        for cx1, cy1, cx2, cy2 in crops_coords
                    ]
                    crop_preds = detector.predict_batch(
                        crop_rgbs, imgsz=min(imgsz, 640), conf=litter_conf
                    )
                    base_litter = [obs.xyxy for obs in observations if obs.cls_id == 2]
                    extra: list[PredBox] = []
                    for tile, tpreds in zip(crops_coords, crop_preds):
                        local_litter = [d for d in tpreds if d[0] == 2 and d[5] >= litter_conf]
                        for det in map_tile_boxes_to_global(local_litter, tile, cur_w, cur_h):
                            if not any(compute_iou_xyxy(det[1:5], b) >= 0.45 for b in base_litter):
                                extra.append(det)
                    if extra:
                        observations.extend(zoom_tracker.update(class_aware_nms_xyxy(extra, iou_thresh=0.45)))
                    else:
                        zoom_tracker.update([])
                else:
                    zoom_tracker.update([])

            diff_boxes = None
            frame_luma = None
            if diff_catcher is not None:
                diff_boxes, _paused, frame_luma = diff_catcher.update(frame_bgr, timestamp_s=ts)

            new_evs = engine.update(
                observations,
                timestamp_s=ts,
                frame_h=cur_h,
                frame_luma=frame_luma,
                diff_boxes=diff_boxes,
            )
            emitted_events.extend(asdict(e) for e in new_evs)
            frame_idx += 1
    finally:
        cap.release()

    elapsed = max(1e-6, time.perf_counter() - t0)
    duration_s = frame_idx / video_fps
    metrics = evaluate_video_events(
        gt_events=gt_events,
        pred_events=emitted_events,
        duration_s=duration_s,
        match_tolerance_s=args.match_tolerance_s,
    )
    summary = {
        "label": label,
        "video": str(args.video),
        "frames": frame_idx,
        "fps": round(frame_idx / elapsed, 2),
        "zoom_cascade": bool(args.zoom_cascade),
        "enable_static_diff": bool(args.enable_static_diff),
        **metrics,
        "events": emitted_events,
    }

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(format_video_eval_markdown(summary), encoding="utf-8")

    print(
        f"[{label}] TP={summary['tp']}/{summary['gt_drops']} FP={summary['fp']} "
        f"P={summary['precision']:.3f} R={summary['recall']:.3f} F1={summary['f1']:.3f} "
        f"HN={summary['hard_neg_clean']}/{summary['hard_neg_total']} FPS={summary['fps']:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
