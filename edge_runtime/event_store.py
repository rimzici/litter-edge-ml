"""Incident store with human-in-the-loop review queue (zero auto-poisoning)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import threading
from typing import Any

DEFAULT_EDGE_DATA_DIR = Path("/Volumes/T7/hobbies/litter-edge-ml/experiments/edge_runtime_data")
DEFAULT_HARD_NEG_DIR = Path("/Volumes/T7/hobbies/litter-edge-ml/data/hard_negatives")


class EventStore:
    """Stores confirmed alerts and review-queue candidates strictly separated from hard_negatives."""

    def __init__(
        self,
        root_dir: str | Path = DEFAULT_EDGE_DATA_DIR,
        hard_neg_dir: str | Path = DEFAULT_HARD_NEG_DIR,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.media_dir = self.root_dir / "media"
        self.review_dir = self.root_dir / "review_queue"
        self.hard_neg_dir = Path(hard_neg_dir)
        self.events_path = self.root_dir / "events.jsonl"
        self._lock = threading.Lock()

        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.review_dir.mkdir(parents=True, exist_ok=True)
        self._events: dict[str, dict[str, Any]] = {}
        self._review_items: dict[str, dict[str, Any]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if self.events_path.is_file():
            for line in self.events_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if isinstance(rec, dict) and rec.get("event_id"):
                        self._events[str(rec["event_id"])] = rec
                except ValueError:
                    continue
        for jf in sorted(self.review_dir.glob("*.json")):
            try:
                rec = json.loads(jf.read_text(encoding="utf-8"))
                if isinstance(rec, dict) and rec.get("event_id"):
                    self._review_items[str(rec["event_id"])] = rec
            except ValueError:
                continue

    def _flush_events(self) -> None:
        lines = [json.dumps(rec) for rec in self._events.values()]
        self.events_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def add_confirmed_event(self, record: dict[str, Any]) -> dict[str, Any]:
        eid = str(record["event_id"])
        rec = {**record, "status": "confirmed"}
        with self._lock:
            self._events[eid] = rec
            self._flush_events()
        return rec

    def add_review_item(self, record: dict[str, Any]) -> dict[str, Any]:
        """Queue a Stage-3 rejection or uncertain event for human review (NOT hard_negatives)."""
        eid = str(record["event_id"])
        rec = {**record, "review_status": "pending"}
        with self._lock:
            self._review_items[eid] = rec
            (self.review_dir / f"{eid}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        return rec

    def list_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._events.values())
        return list(reversed(items[-limit:]))

    def list_review_queue(self, status: str | None = "pending") -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._review_items.values())
        if status is not None:
            items = [i for i in items if i.get("review_status") == status]
        return list(reversed(items))

    def promote_to_hard_negative(self, event_id: str) -> dict[str, Any]:
        """Human-approved action: copy crop & metadata to hard_negatives/ and mark approved_fp."""
        with self._lock:
            rec = self._review_items.get(event_id) or self._events.get(event_id)
            if rec is None:
                raise KeyError(f"Unknown event_id: {event_id!r}")
            self.hard_neg_dir.mkdir(parents=True, exist_ok=True)
            copied_files: list[str] = []
            for key in ("crop_after_path", "crop_before_path", "panel_path"):
                src_raw = rec.get(key)
                if not src_raw:
                    continue
                src = Path(str(src_raw))
                if not src.is_absolute():
                    src = self.root_dir / src
                if src.is_file():
                    dst = self.hard_neg_dir / f"{event_id}_{src.name}"
                    shutil.copy2(src, dst)
                    copied_files.append(str(dst))
            meta_out = self.hard_neg_dir / f"{event_id}.json"
            meta_out.write_text(
                json.dumps({**rec, "promoted_files": copied_files}, indent=2),
                encoding="utf-8",
            )
            if event_id in self._review_items:
                self._review_items[event_id]["review_status"] = "approved_fp"
                (self.review_dir / f"{event_id}.json").write_text(
                    json.dumps(self._review_items[event_id], indent=2), encoding="utf-8"
                )
            if event_id in self._events:
                self._events[event_id]["status"] = "marked_fp"
                self._flush_events()
        return {"event_id": event_id, "status": "approved_fp", "copied_files": copied_files}

    def dismiss_review_item(self, event_id: str) -> dict[str, Any]:
        with self._lock:
            rec = self._review_items.get(event_id)
            if rec is None:
                raise KeyError(f"Unknown review event_id: {event_id!r}")
            rec["review_status"] = "dismissed"
            (self.review_dir / f"{event_id}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        return {"event_id": event_id, "review_status": "dismissed"}
