"""CLI entrypoint for the litter-edge-ml v2.1 edge runtime daemon and Mac simulator."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from edge_runtime.config import ConfigStore
from edge_runtime.event_store import DEFAULT_EDGE_DATA_DIR, EventStore
from edge_runtime.pipeline import EdgeRuntimePipeline

DEFAULT_CONFIG_PATH = ROOT_DIR / "experiments" / "edge_runtime_data" / "config.json"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run composable Stage 2 + Night LED + async Stage 3 + FastAPI Web UI."
    )
    parser.add_argument("--profile", default=None, help="Model profile from configs/models.yaml.")
    parser.add_argument("--use-onnx", action="store_true", help="Use ONNX model artifact for profile.")
    parser.add_argument("--source", default="0", help="Camera index, video path, or rtsp:// URL.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Hot-reload config JSON.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_EDGE_DATA_DIR, help="Event & media dir.")
    parser.add_argument("--port", type=int, default=8000, help="FastAPI Web UI port (default: 8000).")
    parser.add_argument("--host", default="127.0.0.1", help="Web UI bind host (default: 127.0.0.1).")
    parser.add_argument("--device", default="mps", help="Inference device (default: mps).")
    parser.add_argument("--simulate-night", action="store_true", help="Simulate night dimming + LED gain on Mac.")
    parser.add_argument("--use-pi-gpio", action="store_true", help="Use physical Raspberry Pi GPIO 17 LED.")
    parser.add_argument(
        "--stage3-backend",
        default="mock",
        choices=("mock", "local_vlm", "cloud_vlm"),
        help="Stage-3 verifier backend.",
    )
    parser.add_argument(
        "--stage3-layout",
        default="dual_crop",
        choices=("dual_crop", "zoom_panel"),
        help="Stage-3 336x336 crop layout.",
    )
    parser.add_argument("--loop-file", action="store_true", help="Loop video file input.")
    parser.add_argument("--no-web", action="store_true", help="Run headless without FastAPI server.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for smoke tests.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    store = ConfigStore(args.config)
    patch: dict = {
        "device": str(args.device),
        "use_onnx": bool(args.use_onnx),
        "led": {"simulate_night": bool(args.simulate_night)},
        "stage3": {"backend": str(args.stage3_backend), "layout": str(args.stage3_layout)},
    }
    if args.profile:
        patch["profile"] = str(args.profile)
    store.update(patch)

    event_store = EventStore(root_dir=args.data_dir)
    pipeline = EdgeRuntimePipeline(
        source=args.source,
        config_store=store,
        event_store=event_store,
        use_pi_gpio=bool(args.use_pi_gpio),
        loop_file=bool(args.loop_file),
        max_frames=args.max_frames,
    )

    if args.no_web:
        frames = pipeline.run_blocking()
        print(f"[edge_runtime] Processed {frames} frames. Status: {pipeline.get_status()}")
        return 0

    import uvicorn
    from edge_runtime.web_ui.app import create_app

    app = create_app(pipeline=pipeline, config_store=store, event_store=event_store)
    pipeline.start_background()
    try:
        uvicorn.run(app, host=str(args.host), port=int(args.port), log_level="info")
    finally:
        pipeline.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
