"""Apache-2.0 YOLOX-S / YOLOX-Tiny detector plugin registered as backend ``yolox``."""

from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from scripts.detectors.base import BaseDetector, PredBox, TrainConfig, to_rgb_array
from scripts.detectors.onnx_adapter import decode_onnx_yolox_output
from scripts.detectors.registry import register_detector
from scripts.detectors.yolox_model import (
    YOLOX,
    YOLOXLoss,
    YOLOX_VARIANTS,
    load_megvii_pretrained,
)
from scripts.eval_inference_tuning import IMAGE_EXTENSIONS, match_detections_for_ap
from scripts.train_with_quality_aug import build_quality_augmentations
from scripts.verify_onnx_parity import letterbox_image

DEFAULT_YOLOX_CACHE_DIR = Path("/Volumes/T7/hobbies/.ml_cache/yolox")


def _load_yolo_items(data_yaml: Path, split: str) -> list[tuple[Path, Path]]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    root = Path(str(cfg["path"]))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    img_dir = root / str(cfg.get(split, f"images/{split}"))
    lbl_dir = root / "labels" / Path(str(cfg.get(split, f"images/{split}"))).name
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Split image dir not found: {img_dir}")
    items: list[tuple[Path, Path]] = []
    for p in sorted(img_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            items.append((p, lbl_dir / f"{p.stem}.txt"))
    return items


def _read_yolo_labels_xyxy(lbl_path: Path, img_w: int, img_h: int) -> tuple[list[list[float]], list[int]]:
    boxes: list[list[float]] = []
    cls_ids: list[int] = []
    if not lbl_path.is_file():
        return boxes, cls_ids
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        x1 = max(0.0, min(float(img_w), (cx - 0.5 * bw) * img_w))
        y1 = max(0.0, min(float(img_h), (cy - 0.5 * bh) * img_h))
        x2 = max(0.0, min(float(img_w), (cx + 0.5 * bw) * img_w))
        y2 = max(0.0, min(float(img_h), (cy + 0.5 * bh) * img_h))
        if x2 - x1 >= 1.0 and y2 - y1 >= 1.0:
            boxes.append([x1, y1, x2, y2])
            cls_ids.append(cid)
    return boxes, cls_ids


def _letterbox_with_boxes(
    img_rgb: np.ndarray,
    boxes_xyxy: list[list[float]],
    cls_ids: list[int],
    imgsz: int,
    pad_value: int = 114,
) -> tuple[np.ndarray, torch.Tensor]:
    h, w = img_rgb.shape[:2]
    scale = min(imgsz / float(w), imgsz / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)

    dw = (imgsz - nw) / 2.0
    dh = (imgsz - nh) / 2.0
    top = int(round(dh - 0.1))
    bottom = imgsz - nh - top
    left = int(round(dw - 0.1))
    right = imgsz - nw - left
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value)
    )

    rows: list[list[float]] = []
    for (x1, y1, x2, y2), cid in zip(boxes_xyxy, cls_ids):
        px1 = max(0.0, min(float(imgsz), x1 * scale + left))
        py1 = max(0.0, min(float(imgsz), y1 * scale + top))
        px2 = max(0.0, min(float(imgsz), x2 * scale + left))
        py2 = max(0.0, min(float(imgsz), y2 * scale + top))
        bw = px2 - px1
        bh = py2 - py1
        if bw >= 1.0 and bh >= 1.0:
            rows.append([float(cid), px1 + 0.5 * bw, py1 + 0.5 * bh, bw, bh])

    chw = np.transpose(padded, (2, 0, 1)).astype(np.float32) / 255.0
    tgt = torch.tensor(rows, dtype=torch.float32) if rows else torch.zeros((0, 5), dtype=torch.float32)
    return chw, tgt


class _YOLOXLitterDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Fast YOLO-format dataset with Albumentations quality preset + optional Mosaic."""

    def __init__(
        self,
        items: list[tuple[Path, Path]],
        imgsz: int,
        aug_preset: str = "edge_robust",
        is_train: bool = True,
        mosaic_prob: float = 0.5,
    ) -> None:
        self.items = list(items)
        self.imgsz = int(imgsz)
        self.is_train = bool(is_train)
        self.mosaic_prob = float(mosaic_prob)
        self.enable_mosaic = bool(is_train and mosaic_prob > 0.0)
        pixel_augs = build_quality_augmentations(aug_preset) if is_train else []
        self.pixel_pipe = A.Compose(pixel_augs) if pixel_augs else None

    def __len__(self) -> int:
        return len(self.items)

    def _load_one(self, idx: int) -> tuple[np.ndarray, list[list[float]], list[int]]:
        img_path, lbl_path = self.items[idx]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            return np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8), [], []
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        boxes, cls_ids = _read_yolo_labels_xyxy(lbl_path, w, h)
        return rgb, boxes, cls_ids

    def _load_mosaic(self, idx: int) -> tuple[np.ndarray, list[list[float]], list[int]]:
        s = self.imgsz
        yc = int(random.uniform(0.5 * s, 1.5 * s))
        xc = int(random.uniform(0.5 * s, 1.5 * s))
        canvas = np.full((s * 2, s * 2, 3), 114, dtype=np.uint8)
        indices = [idx] + [random.randint(0, len(self.items) - 1) for _ in range(3)]

        all_boxes: list[list[float]] = []
        all_cls: list[int] = []
        for pos, i in enumerate(indices):
            img, boxes, cids = self._load_one(i)
            h, w = img.shape[:2]
            scale = min(s / max(h, 1), s / max(w, 1))
            nh = max(1, int(round(h * scale)))
            nw = max(1, int(round(w * scale)))
            img_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

            if pos == 0:  # top-left
                x1a, y1a, x2a, y2a = max(xc - nw, 0), max(yc - nh, 0), xc, yc
                x1b, y1b, x2b, y2b = nw - (x2a - x1a), nh - (y2a - y1a), nw, nh
            elif pos == 1:  # top-right
                x1a, y1a, x2a, y2a = xc, max(yc - nh, 0), min(xc + nw, s * 2), yc
                x1b, y1b, x2b, y2b = 0, nh - (y2a - y1a), min(nw, x2a - x1a), nh
            elif pos == 2:  # bottom-left
                x1a, y1a, x2a, y2a = max(xc - nw, 0), yc, xc, min(s * 2, yc + nh)
                x1b, y1b, x2b, y2b = nw - (x2a - x1a), 0, nw, min(y2a - y1a, nh)
            else:  # bottom-right
                x1a, y1a, x2a, y2a = xc, yc, min(xc + nw, s * 2), min(s * 2, yc + nh)
                x1b, y1b, x2b, y2b = 0, 0, min(nw, x2a - x1a), min(nh, y2a - y1a)

            canvas[y1a:y2a, x1a:x2a] = img_r[y1b:y2b, x1b:x2b]
            padw = x1a - x1b
            padh = y1a - y1b
            for (bx1, by1, bx2, by2), cid in zip(boxes, cids):
                nx1 = max(0.0, min(float(2 * s), bx1 * scale + padw))
                ny1 = max(0.0, min(float(2 * s), by1 * scale + padh))
                nx2 = max(0.0, min(float(2 * s), bx2 * scale + padw))
                ny2 = max(0.0, min(float(2 * s), by2 * scale + padh))
                if nx2 - nx1 >= 2.0 and ny2 - ny1 >= 2.0:
                    all_boxes.append([nx1, ny1, nx2, ny2])
                    all_cls.append(cid)

        # Center crop to [s, s]
        ox = s // 2
        oy = s // 2
        crop = canvas[oy : oy + s, ox : ox + s].copy()
        out_boxes: list[list[float]] = []
        out_cls: list[int] = []
        for (bx1, by1, bx2, by2), cid in zip(all_boxes, all_cls):
            cx1 = max(0.0, min(float(s), bx1 - ox))
            cy1 = max(0.0, min(float(s), by1 - oy))
            cx2 = max(0.0, min(float(s), bx2 - ox))
            cy2 = max(0.0, min(float(s), by2 - oy))
            if cx2 - cx1 >= 2.0 and cy2 - cy1 >= 2.0:
                out_boxes.append([cx1, cy1, cx2, cy2])
                out_cls.append(cid)
        return crop, out_boxes, out_cls

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.enable_mosaic and random.random() < self.mosaic_prob:
            rgb, boxes, cls_ids = self._load_mosaic(idx)
        else:
            rgb, boxes, cls_ids = self._load_one(idx)

        if self.is_train and random.random() < 0.5:
            w = rgb.shape[1]
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            boxes = [[w - x2, y1, w - x1, y2] for x1, y1, x2, y2 in boxes]

        if self.pixel_pipe is not None:
            rgb = self.pixel_pipe(image=rgb)["image"]

        chw, tgt = _letterbox_with_boxes(rgb, boxes, cls_ids, imgsz=self.imgsz)
        return torch.from_numpy(chw), tgt


def _yolox_collate(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, list[torch.Tensor]]:
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return imgs, targets


class _ModelEMA:
    """Simple exponential moving average of model weights."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 2000.0))
        with torch.no_grad():
            msd = model.state_dict()
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
                else:
                    v.copy_(msd[k])


def _evaluate_val_map50(
    model: YOLOX,
    val_items: list[tuple[Path, Path]],
    imgsz: int,
    device: torch.device,
    conf_thresh: float = 0.10,
    max_val_images: int | None = None,
    batch_size: int = 8,
) -> dict[str, float]:
    """Batched class-aware mAP50 evaluation over YOLO val split."""
    model.eval()
    subset = val_items[:max_val_images] if max_val_images else val_items
    gt_by_img: dict[str, list[tuple[int, float, float, float, float]]] = {}
    preds_by_img: dict[str, list[PredBox]] = {}
    bs = max(1, int(batch_size))

    with torch.no_grad():
        for start in range(0, len(subset), bs):
            chunk = subset[start : start + bs]
            blobs: list[np.ndarray] = []
            metas: list[tuple[str, int, int, float, tuple[float, float]]] = []
            for img_path, lbl_path in chunk:
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                boxes, cids = _read_yolo_labels_xyxy(lbl_path, w, h)
                key = img_path.stem
                gt_by_img[key] = [
                    (cid, b[0], b[1], b[2], b[3]) for cid, b in zip(cids, boxes)
                ]
                blob, scale, pad_xy = letterbox_image(rgb, imgsz=imgsz)
                blobs.append(blob)
                metas.append((key, w, h, scale, pad_xy))

            if not blobs:
                continue
            inp = torch.from_numpy(np.concatenate(blobs, axis=0)).to(device)
            outs = model(inp).detach().cpu().numpy()
            for i, (key, w, h, scale, pad_xy) in enumerate(metas):
                preds_by_img[key] = decode_onnx_yolox_output(
                    outs[i : i + 1],
                    orig_w=w,
                    orig_h=h,
                    imgsz=imgsz,
                    conf_thresh=conf_thresh,
                    iou_thresh=0.45,
                    scale=scale,
                    pad_xy=pad_xy,
                )

    metrics = match_detections_for_ap(gt_by_img, preds_by_img, iou_thresh=0.50, conf_thresh=0.25)
    ap_vals = [float(metrics[c]["ap50"]) for c in (0, 1, 2)]
    return {
        "map50_all": sum(ap_vals) / 3.0,
        "person_ap50": ap_vals[0],
        "vehicle_ap50": ap_vals[1],
        "litter_ap50": ap_vals[2],
    }


@register_detector("yolox")
class YOLOXDetector(BaseDetector):
    """Drop-in Apache-2.0 YOLOX-S / YOLOX-Tiny detector plugin (P3-P5, RGB [0, 1])."""

    backend_name = "yolox"

    def __init__(
        self,
        model_ref: str | Path,
        device: str = "mps",
        **kwargs: Any,
    ) -> None:
        super().__init__(model_ref, device=device, **kwargs)
        self._model: YOLOX | None = None
        self._imgsz: int = int(kwargs.get("imgsz", 640))
        self._variant: str = str(kwargs.get("variant", "yolox_s"))
        self._num_classes: int = int(kwargs.get("num_classes", 3))

    def _infer_variant_from_ref(self) -> str:
        ref = self.model_ref.strip().lower()
        if "tiny" in ref:
            return "yolox_tiny"
        return "yolox_s"

    def _load_model(self) -> YOLOX:
        if self._model is not None:
            return self._model

        dev = torch.device(self.device)
        ref_path = Path(self.model_ref)
        if ref_path.is_file():
            ckpt = torch.load(str(ref_path), map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and ckpt.get("input_format") == "rgb01":
                self._variant = str(ckpt.get("variant", self._infer_variant_from_ref()))
                self._num_classes = int(ckpt.get("num_classes", 3))
                self._imgsz = int(ckpt.get("imgsz", self._imgsz))
                model = YOLOX(
                    num_classes=self._num_classes,
                    variant=self._variant,
                    default_imgsz=self._imgsz,
                )
                model.load_state_dict(ckpt["model"], strict=True)
            else:
                self._variant = self._infer_variant_from_ref()
                model = YOLOX(
                    num_classes=self._num_classes,
                    variant=self._variant,
                    default_imgsz=self._imgsz,
                )
                load_megvii_pretrained(model, ref_path, fold_input=True)
        else:
            key = self.model_ref.strip().lower()
            self._variant = key if key in YOLOX_VARIANTS else self._infer_variant_from_ref()
            model = YOLOX(
                num_classes=self._num_classes,
                variant=self._variant,
                default_imgsz=self._imgsz,
            )
            cached_ckpt = DEFAULT_YOLOX_CACHE_DIR / f"{self._variant}.pth"
            if cached_ckpt.is_file():
                load_megvii_pretrained(model, cached_ckpt, fold_input=True)

        self._model = model.to(dev).eval()
        return self._model

    def predict_batch(
        self,
        images: list[Any],
        *,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float | None = 0.45,
        augment: bool = False,
    ) -> list[list[PredBox]]:
        if not images:
            return []
        model = self._load_model()
        dev = torch.device(self.device)
        eff_imgsz = int(imgsz)
        iou_t = 0.45 if iou is None else float(iou)

        blobs: list[np.ndarray] = []
        metas: list[tuple[int, int, float, tuple[float, float]]] = []
        for img in images:
            rgb = to_rgb_array(img)
            h, w = rgb.shape[:2]
            blob, scale, pad_xy = letterbox_image(rgb, imgsz=eff_imgsz)
            blobs.append(blob)
            metas.append((w, h, scale, pad_xy))

        batch_t = torch.from_numpy(np.concatenate(blobs, axis=0)).to(dev)
        with torch.no_grad():
            outs = model(batch_t).detach().cpu().numpy()

        results: list[list[PredBox]] = []
        for i, (w, h, scale, pad_xy) in enumerate(metas):
            results.append(
                decode_onnx_yolox_output(
                    outs[i : i + 1],
                    orig_w=w,
                    orig_h=h,
                    imgsz=eff_imgsz,
                    conf_thresh=float(conf),
                    iou_thresh=iou_t,
                    scale=scale,
                    pad_xy=pad_xy,
                )
            )
        return results

    def train(self, config: TrainConfig) -> Path:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)

        dev = torch.device(config.device)
        imgsz = int(config.imgsz)
        self._imgsz = imgsz
        out_dir = Path(config.project) / config.name
        weights_dir = out_dir / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)

        data_yaml = Path(config.data)
        train_items = _load_yolo_items(data_yaml, "train")
        val_items = _load_yolo_items(data_yaml, "val")

        max_train_batches = config.extra.get("max_train_batches")
        max_val_images = config.extra.get("max_val_images")

        # Initialize fresh model from pretrained COCO weights if available
        ref_path = Path(self.model_ref)
        variant = self._infer_variant_from_ref()
        model = YOLOX(num_classes=3, variant=variant, default_imgsz=imgsz)
        if ref_path.is_file():
            ckpt = torch.load(str(ref_path), map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and ckpt.get("input_format") == "rgb01":
                model.load_state_dict(ckpt["model"], strict=True)
            else:
                loaded, skipped = load_megvii_pretrained(model, ref_path, fold_input=True)
                print(f"[YOLOX] Loaded {len(loaded)} pretrained tensors from {ref_path} (skipped {len(skipped)}).")
        else:
            cached_ckpt = DEFAULT_YOLOX_CACHE_DIR / f"{variant}.pth"
            if cached_ckpt.is_file():
                loaded, skipped = load_megvii_pretrained(model, cached_ckpt, fold_input=True)
                print(f"[YOLOX] Loaded {len(loaded)} pretrained tensors from {cached_ckpt} (skipped {len(skipped)}).")
            else:
                model.head.init_prior_biases(prior_prob=0.01)
                print(f"[YOLOX] Warning: no pretrained weights found at {cached_ckpt}; training from scratch.")

        model = model.to(dev)
        ema = _ModelEMA(model, decay=0.999)
        criterion = YOLOXLoss(num_classes=3)

        mosaic_prob = float(config.extra.get("mosaic_prob", 0.25))
        train_ds = _YOLOXLitterDataset(
            train_items,
            imgsz=imgsz,
            aug_preset=config.aug_preset,
            is_train=True,
            mosaic_prob=mosaic_prob,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=int(config.batch),
            shuffle=True,
            num_workers=int(config.workers),
            pin_memory=False,
            drop_last=False,
            collate_fn=_yolox_collate,
            persistent_workers=int(config.workers) > 0,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config.lr0),
            weight_decay=5e-4,
        )
        steps_per_epoch = min(len(train_loader), int(max_train_batches)) if max_train_batches else len(train_loader)
        total_steps = max(1, steps_per_epoch * int(config.epochs))
        warmup_steps = max(1, int(round(steps_per_epoch * float(config.warmup_epochs))))
        min_lr_ratio = float(config.lrf)

        def _lr_for_step(step: int) -> float:
            if step < warmup_steps:
                return float(config.lr0) * float(step + 1) / float(warmup_steps)
            progress = min(1.0, (step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return float(config.lr0) * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)

        close_mosaic_ep = max(1, int(round(config.epochs * 0.7)))
        best_map50 = -1.0
        best_epoch = -1
        bad_epochs = 0
        history: list[dict[str, Any]] = []
        global_step = 0
        best_path = weights_dir / "best.pth"

        for epoch in range(1, int(config.epochs) + 1):
            if epoch > close_mosaic_ep:
                train_ds.enable_mosaic = False

            model.train()
            t_ep = time.perf_counter()
            loss_sum = 0.0
            n_batches = 0

            for batch_idx, (imgs, targets) in enumerate(train_loader):
                if max_train_batches and batch_idx >= int(max_train_batches):
                    break
                cur_lr = _lr_for_step(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                imgs = imgs.to(dev)
                reg_raw, obj_logits, cls_logits, hw_list = model.forward_train(imgs)
                grid_xy, strides = model.head.build_grids(hw_list, dev, torch.float32)
                loss_dict = criterion(reg_raw, obj_logits, cls_logits, grid_xy, strides, targets)
                loss = loss_dict["loss"]

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()
                ema.update(model)

                loss_sum += float(loss.detach().item())
                n_batches += 1
                global_step += 1

            ep_sec = time.perf_counter() - t_ep
            avg_loss = loss_sum / max(1, n_batches)

            val_metrics = _evaluate_val_map50(
                ema.ema.to(dev),
                val_items,
                imgsz=imgsz,
                device=dev,
                max_val_images=max_val_images,
                batch_size=max(1, int(config.batch)),
            )
            cur_map50 = float(val_metrics["map50_all"])
            row = {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "lr": round(optimizer.param_groups[0]["lr"], 7),
                "epoch_sec": round(ep_sec, 1),
                **{k: round(v, 4) for k, v in val_metrics.items()},
            }
            history.append(row)
            print(
                f"[YOLOX][Ep {epoch}/{config.epochs}] loss={avg_loss:.4f} "
                f"val_mAP50={cur_map50:.4f} (P={val_metrics['person_ap50']:.3f} "
                f"V={val_metrics['vehicle_ap50']:.3f} L={val_metrics['litter_ap50']:.3f}) "
                f"lr={row['lr']:.6f} time={ep_sec:.1f}s",
                flush=True,
            )

            if cur_map50 > best_map50:
                best_map50 = cur_map50
                best_epoch = epoch
                bad_epochs = 0
                torch.save(
                    {
                        "model": ema.ema.state_dict(),
                        "variant": variant,
                        "num_classes": 3,
                        "imgsz": imgsz,
                        "input_format": "rgb01",
                        "best_epoch": best_epoch,
                        "best_val_map50": best_map50,
                    },
                    best_path,
                )
            else:
                bad_epochs += 1

            (out_dir / "training_history.json").write_text(
                json.dumps(history, indent=2), encoding="utf-8"
            )
            if bad_epochs >= int(config.patience):
                print(f"[YOLOX] Early stopping triggered at epoch {epoch} (best epoch {best_epoch}, mAP50={best_map50:.4f}).")
                break

        meta = {
            "backend": "yolox",
            "variant": variant,
            "num_classes": 3,
            "imgsz": imgsz,
            "input_format": "rgb01",
            "aug_preset": config.aug_preset,
            "epochs_requested": int(config.epochs),
            "best_epoch": best_epoch,
            "best_val_map50": round(best_map50, 4),
            "data": str(config.data),
            "seed": int(config.seed),
        }
        (out_dir / "training_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        # Reload best weights onto this adapter
        best_ckpt = torch.load(str(best_path), map_location="cpu", weights_only=False)
        model.load_state_dict(best_ckpt["model"], strict=True)
        self._model = model.to(dev).eval()
        return best_path

    def export_onnx(
        self,
        out_path: Path,
        imgsz: int = 640,
        opset: int = 17,
    ) -> Path:
        model = self._load_model()
        eff_imgsz = int(imgsz)
        cpu_model = copy.deepcopy(model).to("cpu").eval()
        if cpu_model.default_imgsz != eff_imgsz:
            cpu_model.default_imgsz = eff_imgsz
            cpu_model.head.default_imgsz = eff_imgsz
            grid_xy_parts: list[torch.Tensor] = []
            stride_parts: list[torch.Tensor] = []
            for s in cpu_model.head.strides:
                gh = max(1, eff_imgsz // s)
                gw = max(1, eff_imgsz // s)
                yv, xv = torch.meshgrid(
                    torch.arange(gh, dtype=torch.float32),
                    torch.arange(gw, dtype=torch.float32),
                    indexing="ij",
                )
                grid_xy_parts.append(torch.stack((xv, yv), dim=-1).reshape(-1, 2))
                stride_parts.append(torch.full((gh * gw, 1), float(s), dtype=torch.float32))
            cpu_model.head.register_buffer("_static_grid_xy", torch.cat(grid_xy_parts, dim=0), persistent=False)
            cpu_model.head.register_buffer("_static_strides", torch.cat(stride_parts, dim=0), persistent=False)

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        dummy = torch.zeros((1, 3, eff_imgsz, eff_imgsz), dtype=torch.float32)
        torch.onnx.export(
            cpu_model,
            dummy,
            str(out_path),
            input_names=["images"],
            output_names=["output"],
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
        )
        return out_path
