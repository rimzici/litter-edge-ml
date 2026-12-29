"""Train a YOLO26 detector with realistic edge/CCTV quality-degradation augmentations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import albumentations as A

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_PROJECT_DIR = "/Volumes/T7/hobbies/litter-edge-ml/experiments"
VALID_AUG_PRESETS: tuple[str, ...] = ("edge_robust", "light", "none")


def build_quality_augmentations(preset: str = "edge_robust") -> list[Any]:
    """Build pixel-only Albumentations transforms simulating edge camera degradations."""
    if preset not in VALID_AUG_PRESETS:
        raise ValueError(
            f"Unknown aug_preset {preset!r}. Expected one of {VALID_AUG_PRESETS}."
        )

    if preset == "none":
        return []

    if preset == "light":
        return [
            A.ImageCompression(quality_range=(35, 90), p=0.12),
            A.Downscale(scale_range=(0.4, 0.8), p=0.10),
            A.MotionBlur(blur_limit=(3, 5), p=0.08),
            A.RandomBrightnessContrast(
                brightness_limit=(-0.2, 0.2),
                contrast_limit=(-0.2, 0.2),
                p=0.12,
            ),
            A.ToGray(num_output_channels=3, p=0.04),
        ]

    return [
        A.ImageCompression(compression_type="jpeg", quality_range=(20, 85), p=0.18),
        A.Downscale(scale_range=(0.25, 0.75), p=0.15),
        A.MotionBlur(blur_limit=(3, 7), p=0.12),
        A.Defocus(radius=(2, 5), alias_blur=(0.1, 0.35), p=0.10),
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.45), p=0.12),
        A.RandomBrightnessContrast(
            brightness_limit=(-0.25, 0.25),
            contrast_limit=(-0.25, 0.25),
            p=0.18,
        ),
        A.RandomGamma(gamma_limit=(65, 135), p=0.12),
        A.ToGray(num_output_channels=3, p=0.05),
        A.RandomShadow(
            shadow_roi=(0.0, 0.3, 1.0, 1.0),
            num_shadows_limit=(1, 2),
            shadow_dimension=5,
            shadow_intensity_range=(0.4, 0.65),
            p=0.10,
        ),
        A.RandomRain(
            slant_range=(-12, 12),
            drop_width=1,
            blur_value=5,
            brightness_coefficient=0.8,
            rain_type="drizzle",
            p=0.05,
        ),
    ]


def build_train_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Validate training arguments and assemble the Ultralytics YOLO.train(**kwargs) dict."""
    if not Path(args.project).is_absolute():
        raise ValueError(f"--project must be an absolute path, got: {args.project!r}")
    if args.imgsz < 32:
        raise ValueError(f"--imgsz must be >= 32, got: {args.imgsz}")
    if args.epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got: {args.epochs}")
    if args.batch < 1:
        raise ValueError(f"--batch must be >= 1, got: {args.batch}")
    if not (0.0 <= args.multi_scale <= 0.9):
        raise ValueError(
            f"--multi-scale must be in [0.0, 0.9], got: {args.multi_scale}"
        )
    if args.aug_preset not in VALID_AUG_PRESETS:
        raise ValueError(
            f"--aug-preset must be one of {VALID_AUG_PRESETS}, got: {args.aug_preset!r}"
        )

    aug_list = build_quality_augmentations(args.aug_preset)
    kwargs: dict[str, Any] = {
        "project": str(args.project),
        "name": args.name,
        "exist_ok": True,
        "data": str(args.data),
        "epochs": int(args.epochs),
        "patience": int(args.patience),
        "imgsz": int(args.imgsz),
        "batch": int(args.batch),
        "workers": int(args.workers),
        "device": str(args.device),
        "optimizer": str(args.optimizer),
        "lr0": float(args.lr0),
        "lrf": float(args.lrf),
        "cos_lr": bool(args.cos_lr),
        "warmup_epochs": float(args.warmup_epochs),
        "weight_decay": float(args.weight_decay),
        "multi_scale": float(args.multi_scale),
        "mosaic": float(args.mosaic),
        "close_mosaic": int(args.close_mosaic),
        "mixup": float(args.mixup),
        "erasing": float(args.erasing),
        "hsv_h": float(args.hsv_h),
        "hsv_s": float(args.hsv_s),
        "hsv_v": float(args.hsv_v),
        "scale": float(args.scale),
        "translate": float(args.translate),
        "fliplr": float(args.fliplr),
        "seed": int(args.seed),
        "deterministic": True,
        "plots": True,
    }
    if aug_list:
        kwargs["augmentations"] = aug_list
    return kwargs


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for quality-augmented training."""
    parser = argparse.ArgumentParser(
        description="Train YOLO26 with pixel-only quality-degradation augmentations."
    )
    parser.add_argument("--model", required=True, help="Base model weights or YAML path.")
    parser.add_argument("--data", required=True, help="Ultralytics dataset YAML path.")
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
    parser.add_argument("--workers", type=int, default=4, help="Dataloader worker count.")
    parser.add_argument("--device", default="mps", help="Training device (default: mps).")
    parser.add_argument("--optimizer", default="AdamW", help="Optimizer (default: AdamW).")
    parser.add_argument("--lr0", type=float, default=0.0003, help="Initial learning rate.")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate ratio.")
    parser.add_argument(
        "--cos-lr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use cosine LR scheduler (default: True).",
    )
    parser.add_argument("--warmup-epochs", type=float, default=3.0, help="Warmup epochs.")
    parser.add_argument("--weight-decay", type=float, default=0.0005, help="Weight decay.")
    parser.add_argument("--multi-scale", type=float, default=0.0, help="Multi-scale jitter.")
    parser.add_argument("--mosaic", type=float, default=0.8, help="Mosaic probability.")
    parser.add_argument("--close-mosaic", type=int, default=4, help="Close mosaic epochs.")
    parser.add_argument("--mixup", type=float, default=0.0, help="MixUp probability.")
    parser.add_argument("--erasing", type=float, default=0.15, help="Random erasing prob.")
    parser.add_argument("--hsv-h", type=float, default=0.015, help="HSV hue jitter.")
    parser.add_argument("--hsv-s", type=float, default=0.7, help="HSV saturation jitter.")
    parser.add_argument("--hsv-v", type=float, default=0.5, help="HSV value jitter.")
    parser.add_argument("--scale", type=float, default=0.5, help="Random scale gain.")
    parser.add_argument("--translate", type=float, default=0.1, help="Random translate gain.")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip prob.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print train kwargs without launching YOLO.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    train_kwargs = build_train_kwargs(args)

    if args.dry_run:
        aug_count = len(train_kwargs.get("augmentations", []))
        print(
            f"[DRY-RUN] model={args.model} preset={args.aug_preset} "
            f"augmentations={aug_count} project={train_kwargs['project']} "
            f"name={train_kwargs['name']} imgsz={train_kwargs['imgsz']} "
            f"epochs={train_kwargs['epochs']} device={train_kwargs['device']}"
        )
        return 0

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(**train_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
