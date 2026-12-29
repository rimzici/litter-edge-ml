"""Unified model-agnostic detector training CLI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.detectors import TrainConfig, create_detector, resolve_backend
from scripts.train_with_quality_aug import DEFAULT_PROJECT_DIR, VALID_AUG_PRESETS


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or fine-tune any registered detector backend."
    )
    parser.add_argument(
        "--backend",
        default="auto",
        help="Detector backend (auto, ultralytics, rfdetr, onnx, or custom registered).",
    )
    parser.add_argument("--model", required=True, help="Model weights path or variant identifier.")
    parser.add_argument("--data", required=True, help="Dataset YAML or COCO directory path.")
    parser.add_argument("--name", required=True, help="Experiment run name.")
    parser.add_argument(
        "--project",
        default=DEFAULT_PROJECT_DIR,
        help=f"Absolute output project directory (default: {DEFAULT_PROJECT_DIR}).",
    )
    parser.add_argument(
        "--aug-preset",
        default="edge_robust",
        choices=VALID_AUG_PRESETS,
        help="Quality augmentation preset (default: edge_robust).",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs.")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers.")
    parser.add_argument("--device", default="mps", help="Training device (default: mps).")
    parser.add_argument("--optimizer", default="AdamW", help="Optimizer (default: AdamW).")
    parser.add_argument("--lr0", type=float, default=0.0003, help="Initial learning rate.")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final LR ratio.")
    parser.add_argument(
        "--cos-lr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use cosine LR schedule (default: True).",
    )
    parser.add_argument("--warmup-epochs", type=float, default=3.0, help="Warmup epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print resolved backend without launching training.",
    )
    return parser


def validate_train_config(config: TrainConfig) -> None:
    if not Path(config.project).is_absolute():
        raise ValueError(f"--project must be an absolute path, got: {config.project!r}")
    if config.epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got: {config.epochs}")
    if config.imgsz < 32:
        raise ValueError(f"--imgsz must be >= 32, got: {config.imgsz}")
    if config.batch < 1:
        raise ValueError(f"--batch must be >= 1, got: {config.batch}")
    if config.aug_preset not in VALID_AUG_PRESETS:
        raise ValueError(
            f"--aug-preset must be one of {VALID_AUG_PRESETS}, got: {config.aug_preset!r}"
        )


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    resolved_backend = resolve_backend(args.model, backend=args.backend)
    config = TrainConfig(
        model=str(args.model),
        data=str(args.data),
        project=str(args.project),
        name=str(args.name),
        epochs=int(args.epochs),
        patience=int(args.patience),
        imgsz=int(args.imgsz),
        batch=int(args.batch),
        workers=int(args.workers),
        device=str(args.device),
        optimizer=str(args.optimizer),
        lr0=float(args.lr0),
        lrf=float(args.lrf),
        cos_lr=bool(args.cos_lr),
        warmup_epochs=float(args.warmup_epochs),
        aug_preset=str(args.aug_preset),
        seed=int(args.seed),
    )
    validate_train_config(config)

    if args.dry_run:
        print(
            f"[DRY-RUN] backend={resolved_backend} model={config.model} "
            f"data={config.data} project={config.project} name={config.name} "
            f"imgsz={config.imgsz} epochs={config.epochs} batch={config.batch} "
            f"device={config.device} aug_preset={config.aug_preset}"
        )
        return 0

    detector = create_detector(
        args.model,
        backend=resolved_backend,
        device=args.device,
    )
    best_path = detector.train(config)
    print(f"Training complete. Best checkpoint: {best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
