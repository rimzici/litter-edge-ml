"""FastAPI local control panel (:8000) for edge_runtime."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from edge_runtime.config import ConfigStore
from edge_runtime.event_store import EventStore
from scripts.detectors import list_model_profiles

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    pipeline: Any | None,
    config_store: ConfigStore,
    event_store: EventStore,
) -> FastAPI:
    """Create FastAPI app wired to ConfigStore, EventStore, and optional live pipeline."""
    app = FastAPI(title="litter-edge-ml Runtime Control", version="2.1")

    media_dir = event_store.media_dir
    media_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/media", StaticFiles(directory=str(media_dir)), name="media")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        html_path = STATIC_DIR / "index.html"
        return html_path.read_text(encoding="utf-8")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        status = pipeline.get_status() if pipeline is not None else {"mode": "ui_only"}
        return {"ok": True, **status}

    @app.get("/api/profiles")
    def profiles() -> dict[str, Any]:
        return {"profiles": list_model_profiles()}

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return config_store.config.to_dict()

    @app.post("/api/config")
    def update_config(patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise HTTPException(status_code=400, detail="Config patch must be a JSON object.")
        updated = config_store.update(patch)
        return updated.to_dict()

    @app.post("/api/led/override")
    def led_override(payload: dict[str, Any]) -> dict[str, Any]:
        mode = str(payload.get("mode", "auto")).strip().lower()
        if mode not in ("auto", "force_on", "force_off"):
            raise HTTPException(status_code=400, detail=f"Invalid LED mode: {mode!r}")
        updated = config_store.update({"led": {"override_mode": mode}})
        if pipeline is not None:
            pipeline.led.set_override(mode)
        return {"override_mode": updated.led.override_mode}

    @app.get("/api/events")
    def list_events(limit: int = 100) -> dict[str, Any]:
        return {"events": event_store.list_events(limit=limit)}

    @app.get("/api/review_queue")
    def list_review_queue() -> dict[str, Any]:
        return {"items": event_store.list_review_queue(status="pending")}

    @app.post("/api/review_queue/{event_id}/approve_fp")
    def approve_fp(event_id: str) -> dict[str, Any]:
        try:
            return event_store.promote_to_hard_negative(event_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/review_queue/{event_id}/dismiss")
    def dismiss_review(event_id: str) -> dict[str, Any]:
        try:
            return event_store.dismiss_review_item(event_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/stream.mjpeg")
    async def stream_mjpeg() -> StreamingResponse:
        async def _gen():
            boundary = b"--frame\r\n"
            while True:
                jpeg = pipeline.get_latest_jpeg() if pipeline is not None else None
                if jpeg is not None:
                    yield (
                        boundary
                        + b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                        + jpeg
                        + b"\r\n"
                    )
                await asyncio.sleep(0.08)

        return StreamingResponse(
            _gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    return app
