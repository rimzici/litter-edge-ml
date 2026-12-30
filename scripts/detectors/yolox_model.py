"""Pure-PyTorch Apache-2.0 YOLOX-S / YOLOX-Tiny architecture, SimOTA loss, and weight loader.

Layer names match official Megvii YOLOX (Apache-2.0) checkpoints 1-to-1 so pretrained
COCO weights transfer directly without external ``yolox`` package dependencies.
Strictly uses standard P3-P5 heads (strides 8, 16, 32) for clean Hailo INT8 .hef compilation.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

YOLOX_VARIANTS: dict[str, tuple[float, float]] = {
    "yolox_s": (0.33, 0.50),
    "yolox_tiny": (0.33, 0.375),
}


class BaseConv(nn.Module):
    """Conv2d + BatchNorm2d(eps=1e-3, momentum=0.03) + SiLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ksize: int,
        stride: int,
        groups: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        pad = (ksize - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=ksize,
            stride=stride,
            padding=pad,
            groups=groups,
            bias=bias,
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DWConv(nn.Module):
    """Depthwise separable convolution."""

    def __init__(self, in_channels: int, out_channels: int, ksize: int, stride: int = 1) -> None:
        super().__init__()
        self.dconv = BaseConv(in_channels, in_channels, ksize=ksize, stride=stride, groups=in_channels)
        self.pconv = BaseConv(in_channels, out_channels, ksize=1, stride=1, groups=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pconv(self.dconv(x))


class Focus(nn.Module):
    """Focus space-to-depth stem matching Megvii YOLOX."""

    def __init__(self, in_channels: int, out_channels: int, ksize: int = 1, stride: int = 1) -> None:
        super().__init__()
        self.conv = BaseConv(in_channels * 4, out_channels, ksize, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patch_top_left = x[..., ::2, ::2]
        patch_top_right = x[..., ::2, 1::2]
        patch_bot_left = x[..., 1::2, ::2]
        patch_bot_right = x[..., 1::2, 1::2]
        x = torch.cat(
            (patch_top_left, patch_bot_left, patch_top_right, patch_bot_right),
            dim=1,
        )
        return self.conv(x)


class Bottleneck(nn.Module):
    """Standard CSP bottleneck block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        shortcut: bool = True,
        expansion: float = 0.5,
        depthwise: bool = False,
    ) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        conv_cls = DWConv if depthwise else BaseConv
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1)
        self.conv2 = conv_cls(hidden_channels, out_channels, 3, stride=1)
        self.use_add = shortcut and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(self.conv1(x))
        return x + y if self.use_add else y


class SPPBottleneck(nn.Module):
    """Spatial pyramid pooling bottleneck."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: tuple[int, ...] = (5, 9, 13),
    ) -> None:
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1)
        self.m = nn.ModuleList(
            [nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2) for ks in kernel_sizes]
        )
        self.conv2 = BaseConv(hidden_channels * (len(kernel_sizes) + 1), out_channels, 1, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = torch.cat([x] + [pool(x) for pool in self.m], dim=1)
        return self.conv2(x)


class CSPLayer(nn.Module):
    """CSP bottleneck with 3 convolutions."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n: int = 1,
        shortcut: bool = True,
        expansion: float = 0.5,
        depthwise: bool = False,
    ) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1)
        self.conv2 = BaseConv(in_channels, hidden_channels, 1, stride=1)
        self.conv3 = BaseConv(2 * hidden_channels, out_channels, 1, stride=1)
        self.m = nn.Sequential(
            *[
                Bottleneck(hidden_channels, hidden_channels, shortcut, 1.0, depthwise=depthwise)
                for _ in range(n)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_1 = self.m(self.conv1(x))
        x_2 = self.conv2(x)
        return self.conv3(torch.cat((x_1, x_2), dim=1))


class CSPDarknet(nn.Module):
    """Megvii YOLOX CSPDarknet backbone."""

    def __init__(
        self,
        dep_mul: float,
        wid_mul: float,
        out_features: tuple[str, ...] = ("dark3", "dark4", "dark5"),
        depthwise: bool = False,
    ) -> None:
        super().__init__()
        self.out_features = out_features
        conv_cls = DWConv if depthwise else BaseConv
        base_channels = int(wid_mul * 64)
        base_depth = max(round(dep_mul * 3), 1)

        self.stem = Focus(3, base_channels, ksize=3)
        self.dark2 = nn.Sequential(
            conv_cls(base_channels, base_channels * 2, 3, 2),
            CSPLayer(base_channels * 2, base_channels * 2, n=base_depth, depthwise=depthwise),
        )
        self.dark3 = nn.Sequential(
            conv_cls(base_channels * 2, base_channels * 4, 3, 2),
            CSPLayer(base_channels * 4, base_channels * 4, n=base_depth * 3, depthwise=depthwise),
        )
        self.dark4 = nn.Sequential(
            conv_cls(base_channels * 4, base_channels * 8, 3, 2),
            CSPLayer(base_channels * 8, base_channels * 8, n=base_depth * 3, depthwise=depthwise),
        )
        self.dark5 = nn.Sequential(
            conv_cls(base_channels * 8, base_channels * 16, 3, 2),
            SPPBottleneck(base_channels * 16, base_channels * 16),
            CSPLayer(base_channels * 16, base_channels * 16, n=base_depth, shortcut=False, depthwise=depthwise),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs: dict[str, torch.Tensor] = {}
        x = self.stem(x)
        outputs["stem"] = x
        x = self.dark2(x)
        outputs["dark2"] = x
        x = self.dark3(x)
        outputs["dark3"] = x
        x = self.dark4(x)
        outputs["dark4"] = x
        x = self.dark5(x)
        outputs["dark5"] = x
        return {k: v for k, v in outputs.items() if k in self.out_features}


class YOLOPAFPN(nn.Module):
    """Megvii YOLOX PAFPN neck outputting P3, P4, P5 features."""

    def __init__(
        self,
        depth: float = 0.33,
        width: float = 0.50,
        in_features: tuple[str, ...] = ("dark3", "dark4", "dark5"),
        in_channels: tuple[int, ...] = (256, 512, 1024),
        depthwise: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = CSPDarknet(depth, width, out_features=in_features, depthwise=depthwise)
        self.in_features = in_features
        conv_cls = DWConv if depthwise else BaseConv

        c3, c4, c5 = (int(c * width) for c in in_channels)
        n = max(round(3 * depth), 1)

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.lateral_conv0 = BaseConv(c5, c4, 1, 1)
        self.C3_p4 = CSPLayer(2 * c4, c4, n, shortcut=False, depthwise=depthwise)

        self.reduce_conv1 = BaseConv(c4, c3, 1, 1)
        self.C3_p3 = CSPLayer(2 * c3, c3, n, shortcut=False, depthwise=depthwise)

        self.bu_conv2 = conv_cls(c3, c3, 3, 2)
        self.C3_n3 = CSPLayer(2 * c3, c4, n, shortcut=False, depthwise=depthwise)

        self.bu_conv1 = conv_cls(c4, c4, 3, 2)
        self.C3_n4 = CSPLayer(2 * c4, c5, n, shortcut=False, depthwise=depthwise)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_features = self.backbone(x)
        x2, x1, x0 = [out_features[f] for f in self.in_features]

        fpn_out0 = self.lateral_conv0(x0)
        f_out0 = self.upsample(fpn_out0)
        f_out0 = torch.cat([f_out0, x1], dim=1)
        f_out0 = self.C3_p4(f_out0)

        fpn_out1 = self.reduce_conv1(f_out0)
        f_out1 = self.upsample(fpn_out1)
        f_out1 = torch.cat([f_out1, x2], dim=1)
        pan_out2 = self.C3_p3(f_out1)

        p_out1 = self.bu_conv2(pan_out2)
        p_out1 = torch.cat([p_out1, fpn_out1], dim=1)
        pan_out1 = self.C3_n3(p_out1)

        p_out0 = self.bu_conv1(pan_out1)
        p_out0 = torch.cat([p_out0, fpn_out0], dim=1)
        pan_out0 = self.C3_n4(p_out0)

        return (pan_out2, pan_out1, pan_out0)


class YOLOXHead(nn.Module):
    """Decoupled anchor-free P3-P5 YOLOX detection head."""

    def __init__(
        self,
        num_classes: int = 3,
        width: float = 0.50,
        strides: tuple[int, ...] = (8, 16, 32),
        in_channels: tuple[int, ...] = (256, 512, 1024),
        depthwise: bool = False,
        default_imgsz: int = 640,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.strides = tuple(int(s) for s in strides)
        self.default_imgsz = int(default_imgsz)
        conv_cls = DWConv if depthwise else BaseConv
        hid = int(256 * width)

        self.stems = nn.ModuleList()
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()

        for c in in_channels:
            in_c = int(c * width)
            self.stems.append(BaseConv(in_c, hid, ksize=1, stride=1))
            self.cls_convs.append(
                nn.Sequential(conv_cls(hid, hid, 3, 1), conv_cls(hid, hid, 3, 1))
            )
            self.reg_convs.append(
                nn.Sequential(conv_cls(hid, hid, 3, 1), conv_cls(hid, hid, 3, 1))
            )
            self.cls_preds.append(nn.Conv2d(hid, self.num_classes, kernel_size=1, stride=1))
            self.reg_preds.append(nn.Conv2d(hid, 4, kernel_size=1, stride=1))
            self.obj_preds.append(nn.Conv2d(hid, 1, kernel_size=1, stride=1))

        # Precomputed static grid buffers for default_imgsz (clean static opset-17 ONNX export)
        grid_xy_parts: list[torch.Tensor] = []
        stride_parts: list[torch.Tensor] = []
        for s in self.strides:
            gh = max(1, self.default_imgsz // s)
            gw = max(1, self.default_imgsz // s)
            yv, xv = torch.meshgrid(
                torch.arange(gh, dtype=torch.float32),
                torch.arange(gw, dtype=torch.float32),
                indexing="ij",
            )
            grid_xy_parts.append(torch.stack((xv, yv), dim=-1).reshape(-1, 2))
            stride_parts.append(torch.full((gh * gw, 1), float(s), dtype=torch.float32))
        self.register_buffer("_static_grid_xy", torch.cat(grid_xy_parts, dim=0), persistent=False)
        self.register_buffer("_static_strides", torch.cat(stride_parts, dim=0), persistent=False)

    def init_prior_biases(self, prior_prob: float = 0.01) -> None:
        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        for conv in self.cls_preds:
            if conv.bias is not None:
                conv.bias.data.fill_(bias_val)
        for conv in self.obj_preds:
            if conv.bias is not None:
                conv.bias.data.fill_(bias_val)

    def forward_raw(
        self, feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
        """Return raw concatenated (reg[B, A, 4], obj_logits[B, A, 1], cls_logits[B, A, C], hw_list)."""
        reg_outs: list[torch.Tensor] = []
        obj_outs: list[torch.Tensor] = []
        cls_outs: list[torch.Tensor] = []
        hw_list: list[tuple[int, int]] = []

        for k, x in enumerate(feats):
            stem = self.stems[k](x)
            cls_feat = self.cls_convs[k](stem)
            reg_feat = self.reg_convs[k](stem)

            cls_pred = self.cls_preds[k](cls_feat)
            reg_pred = self.reg_preds[k](reg_feat)
            obj_pred = self.obj_preds[k](reg_feat)

            b, _, h, w = reg_pred.shape
            hw_list.append((h, w))
            reg_outs.append(reg_pred.flatten(2).transpose(1, 2))
            obj_outs.append(obj_pred.flatten(2).transpose(1, 2))
            cls_outs.append(cls_pred.flatten(2).transpose(1, 2))

        return (
            torch.cat(reg_outs, dim=1),
            torch.cat(obj_outs, dim=1),
            torch.cat(cls_outs, dim=1),
            hw_list,
        )

    def build_grids(
        self,
        hw_list: list[tuple[int, int]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (grid_xy[A, 2], strides[A, 1]), reusing static buffers whenever shapes match."""
        expected_hw = [(self.default_imgsz // s, self.default_imgsz // s) for s in self.strides]
        if hw_list == expected_hw:
            return (
                self._static_grid_xy.to(device=device, dtype=dtype),
                self._static_strides.to(device=device, dtype=dtype),
            )
        grid_xy_parts: list[torch.Tensor] = []
        stride_parts: list[torch.Tensor] = []
        for (gh, gw), s in zip(hw_list, self.strides):
            yv, xv = torch.meshgrid(
                torch.arange(gh, device=device, dtype=dtype),
                torch.arange(gw, device=device, dtype=dtype),
                indexing="ij",
            )
            grid_xy_parts.append(torch.stack((xv, yv), dim=-1).reshape(-1, 2))
            stride_parts.append(torch.full((gh * gw, 1), float(s), device=device, dtype=dtype))
        return torch.cat(grid_xy_parts, dim=0), torch.cat(stride_parts, dim=0)

    def forward(self, feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Decoded inference forward -> [B, A, 5 + num_classes] (cx, cy, w, h, obj, cls...)."""
        reg_raw, obj_logits, cls_logits, hw_list = self.forward_raw(feats)
        grid_xy, strides = self.build_grids(hw_list, reg_raw.device, reg_raw.dtype)
        grid_xy = grid_xy.unsqueeze(0)
        strides = strides.unsqueeze(0)

        xy = (reg_raw[..., :2] + grid_xy) * strides
        wh = torch.exp(torch.clamp(reg_raw[..., 2:4], min=-10.0, max=10.0)) * strides
        obj = torch.sigmoid(obj_logits)
        cls_p = torch.sigmoid(cls_logits)
        return torch.cat([xy, wh, obj, cls_p], dim=-1)


class YOLOX(nn.Module):
    """YOLOX detector with clean RGB [0, 1] input and static P3-P5 decoded output."""

    def __init__(
        self,
        num_classes: int = 3,
        variant: str = "yolox_s",
        default_imgsz: int = 640,
    ) -> None:
        super().__init__()
        key = variant.strip().lower()
        if key not in YOLOX_VARIANTS:
            raise ValueError(f"Unknown YOLOX variant {variant!r}. Available: {sorted(YOLOX_VARIANTS)}")
        depth, width = YOLOX_VARIANTS[key]
        self.variant = key
        self.num_classes = int(num_classes)
        self.default_imgsz = int(default_imgsz)
        self.backbone = YOLOPAFPN(depth=depth, width=width)
        self.head = YOLOXHead(num_classes=num_classes, width=width, default_imgsz=default_imgsz)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)

    def forward_train(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
        feats = self.backbone(x)
        return self.head.forward_raw(feats)


def fold_bgr255_to_rgb01_stem(model: YOLOX) -> None:
    """Fold BGR [0, 255] Megvii pretrained stem weights into RGB [0, 1] in-place.

    Focus packs 4 spatial patches each ordered (B, G, R) -> 12 channels.
    Permuting by [2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9] swaps BGR->RGB per patch,
    and multiplying by 255.0 absorbs the [0, 1] -> [0, 255] input scale with zero extra ops.
    """
    conv = model.backbone.backbone.stem.conv.conv
    perm = torch.tensor([2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9], dtype=torch.long, device=conv.weight.device)
    with torch.no_grad():
        conv.weight.copy_(conv.weight.index_select(1, perm) * 255.0)


def load_megvii_pretrained(
    model: YOLOX,
    ckpt_path: str | Path,
    fold_input: bool = True,
) -> tuple[list[str], list[str]]:
    """Load official Megvii COCO ``yolox_*.pth`` checkpoint into ``model``.

    Returns ``(loaded_keys, skipped_keys)``.
    """
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    raw_sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model_sd = model.state_dict()

    filtered: dict[str, torch.Tensor] = {}
    loaded: list[str] = []
    skipped: list[str] = []
    for k, v in raw_sd.items():
        if k in model_sd and model_sd[k].shape == v.shape:
            filtered[k] = v
            loaded.append(k)
        else:
            skipped.append(k)

    model.load_state_dict(filtered, strict=False)
    if any(k.startswith("head.cls_preds.") for k in skipped):
        model.head.init_prior_biases(prior_prob=0.01)
    if fold_input:
        fold_bgr255_to_rgb01_stem(model)
    return loaded, skipped


def _bboxes_iou_cxcywh(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between boxes_a [N, 4] and boxes_b [M, 4] in cxcywh format."""
    ax1 = boxes_a[:, 0:1] - 0.5 * boxes_a[:, 2:3]
    ay1 = boxes_a[:, 1:2] - 0.5 * boxes_a[:, 3:4]
    ax2 = boxes_a[:, 0:1] + 0.5 * boxes_a[:, 2:3]
    ay2 = boxes_a[:, 1:2] + 0.5 * boxes_a[:, 3:4]

    bx1 = boxes_b[:, 0:1].T - 0.5 * boxes_b[:, 2:3].T
    by1 = boxes_b[:, 1:2].T - 0.5 * boxes_b[:, 3:4].T
    bx2 = boxes_b[:, 0:1].T + 0.5 * boxes_b[:, 2:3].T
    by2 = boxes_b[:, 1:2].T + 0.5 * boxes_b[:, 3:4].T

    ix1 = torch.maximum(ax1, bx1)
    iy1 = torch.maximum(ay1, by1)
    ix2 = torch.minimum(ax2, bx2)
    iy2 = torch.minimum(ay2, by2)
    iw = torch.clamp(ix2 - ix1, min=0.0)
    ih = torch.clamp(iy2 - iy1, min=0.0)
    inter = iw * ih

    area_a = torch.clamp(ax2 - ax1, min=0.0) * torch.clamp(ay2 - ay1, min=0.0)
    area_b = torch.clamp(bx2 - bx1, min=0.0) * torch.clamp(by2 - by1, min=0.0)
    return inter / torch.clamp(area_a + area_b - inter, min=1e-6)


def _iou_loss_cxcywh(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Element-wise (1 - IoU^2) loss matching Megvii YOLOX IOUloss."""
    px1 = pred[:, 0] - 0.5 * pred[:, 2]
    py1 = pred[:, 1] - 0.5 * pred[:, 3]
    px2 = pred[:, 0] + 0.5 * pred[:, 2]
    py2 = pred[:, 1] + 0.5 * pred[:, 3]

    tx1 = target[:, 0] - 0.5 * target[:, 2]
    ty1 = target[:, 1] - 0.5 * target[:, 3]
    tx2 = target[:, 0] + 0.5 * target[:, 2]
    ty2 = target[:, 1] + 0.5 * target[:, 3]

    ix1 = torch.maximum(px1, tx1)
    iy1 = torch.maximum(py1, ty1)
    ix2 = torch.minimum(px2, tx2)
    iy2 = torch.minimum(py2, ty2)
    inter = torch.clamp(ix2 - ix1, min=0.0) * torch.clamp(iy2 - iy1, min=0.0)

    area_p = torch.clamp(px2 - px1, min=0.0) * torch.clamp(py2 - py1, min=0.0)
    area_t = torch.clamp(tx2 - tx1, min=0.0) * torch.clamp(ty2 - ty1, min=0.0)
    iou = inter / torch.clamp(area_p + area_t - inter, min=1e-6)
    return 1.0 - iou * iou


class YOLOXLoss(nn.Module):
    """Vectorized SimOTA + IoU + BCE loss for YOLOX training (float32-safe on MPS)."""

    def __init__(self, num_classes: int = 3, center_radius: float = 2.5, reg_weight: float = 5.0) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.center_radius = float(center_radius)
        self.reg_weight = float(reg_weight)

    def forward(
        self,
        reg_raw: torch.Tensor,
        obj_logits: torch.Tensor,
        cls_logits: torch.Tensor,
        grid_xy: torch.Tensor,
        strides: torch.Tensor,
        targets: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute YOLOX loss.

        ``targets`` is a list of length ``B``, each tensor shaped ``[M_i, 5]`` containing
        ``(cls_id, cx, cy, w, h)`` in input pixel coordinates.
        """
        device = reg_raw.device
        reg_raw = reg_raw.float()
        obj_logits = obj_logits.float()
        cls_logits = cls_logits.float()
        grid_xy = grid_xy.float()
        strides = strides.float()

        bsz, num_anchors, _ = reg_raw.shape
        x_centers = (grid_xy[:, 0] + 0.5) * strides[:, 0]
        y_centers = (grid_xy[:, 1] + 0.5) * strides[:, 0]

        pred_xy = (reg_raw[..., :2] + grid_xy.unsqueeze(0)) * strides.unsqueeze(0)
        pred_wh = torch.exp(torch.clamp(reg_raw[..., 2:4], min=-10.0, max=10.0)) * strides.unsqueeze(0)
        pred_boxes = torch.cat([pred_xy, pred_wh], dim=-1)

        total_obj_targets: list[torch.Tensor] = []
        pos_reg_preds: list[torch.Tensor] = []
        pos_reg_targets: list[torch.Tensor] = []
        pos_cls_preds: list[torch.Tensor] = []
        pos_cls_targets: list[torch.Tensor] = []
        num_fg = 0

        for b in range(bsz):
            tgt = targets[b]
            obj_tgt = torch.zeros((num_anchors, 1), device=device, dtype=torch.float32)
            if tgt.numel() == 0:
                total_obj_targets.append(obj_tgt)
                continue

            tgt = tgt.to(device=device, dtype=torch.float32)
            gt_cls = tgt[:, 0].long()
            gt_boxes = tgt[:, 1:5]
            num_gt = gt_boxes.shape[0]

            # Candidate selection: inside GT box OR within center_radius * stride of center
            gt_x1 = (gt_boxes[:, 0] - 0.5 * gt_boxes[:, 2]).unsqueeze(1)
            gt_y1 = (gt_boxes[:, 1] - 0.5 * gt_boxes[:, 3]).unsqueeze(1)
            gt_x2 = (gt_boxes[:, 0] + 0.5 * gt_boxes[:, 2]).unsqueeze(1)
            gt_y2 = (gt_boxes[:, 1] + 0.5 * gt_boxes[:, 3]).unsqueeze(1)

            xc = x_centers.unsqueeze(0)
            yc = y_centers.unsqueeze(0)
            st = strides[:, 0].unsqueeze(0)
            is_in_box = (xc > gt_x1) & (xc < gt_x2) & (yc > gt_y1) & (yc < gt_y2)

            cx_min = gt_boxes[:, 0:1] - self.center_radius * st
            cx_max = gt_boxes[:, 0:1] + self.center_radius * st
            cy_min = gt_boxes[:, 1:2] - self.center_radius * st
            cy_max = gt_boxes[:, 1:2] + self.center_radius * st
            is_in_center = (xc > cx_min) & (xc < cx_max) & (yc > cy_min) & (yc < cy_max)

            fg_mask = (is_in_box | is_in_center).any(dim=0)
            if not bool(fg_mask.any()):
                total_obj_targets.append(obj_tgt)
                continue

            fg_idx = torch.nonzero(fg_mask, as_tuple=False).squeeze(1)
            is_in_both = is_in_box[:, fg_idx] & is_in_center[:, fg_idx]

            with torch.no_grad():
                pair_iou = _bboxes_iou_cxcywh(gt_boxes, pred_boxes[b, fg_idx])
                pair_iou_loss = -torch.log(torch.clamp(pair_iou, min=1e-6))

                n_cand = fg_idx.shape[0]
                cls_p = torch.sigmoid(cls_logits[b, fg_idx]) * torch.sigmoid(obj_logits[b, fg_idx])
                cls_p = cls_p.unsqueeze(0).expand(num_gt, n_cand, self.num_classes)
                gt_one_hot = (
                    F.one_hot(gt_cls.clamp(0, self.num_classes - 1), self.num_classes)
                    .float()
                    .unsqueeze(1)
                    .expand(num_gt, n_cand, self.num_classes)
                )
                sqrt_cls = torch.sqrt(torch.clamp(cls_p, min=1e-6))
                pair_cls_loss = F.binary_cross_entropy(sqrt_cls, gt_one_hot, reduction="none").sum(-1)

                cost = pair_cls_loss + 3.0 * pair_iou_loss + 100000.0 * (~is_in_both).float()

                # Dynamic-K assignment
                k_cand = min(10, n_cand)
                topk_ious, _ = torch.topk(pair_iou, k=k_cand, dim=1)
                dynamic_ks = torch.clamp(topk_ious.sum(1).int(), min=1)

                matching = torch.zeros((num_gt, n_cand), device=device, dtype=torch.bool)
                for g_i in range(num_gt):
                    k_i = int(dynamic_ks[g_i].item())
                    _, top_pos = torch.topk(cost[g_i], k=k_i, largest=False)
                    matching[g_i, top_pos] = True

                # Resolve anchors matched to multiple GTs by lowest cost
                anchor_match_counts = matching.sum(dim=0)
                if bool((anchor_match_counts > 1).any()):
                    multi = torch.nonzero(anchor_match_counts > 1, as_tuple=False).squeeze(1)
                    best_gt = torch.argmin(cost[:, multi], dim=0)
                    matching[:, multi] = False
                    matching[best_gt, multi] = True

                fg_matched_mask = matching.any(dim=0)
                matched_local = torch.nonzero(fg_matched_mask, as_tuple=False).squeeze(1)
                if matched_local.numel() == 0:
                    total_obj_targets.append(obj_tgt)
                    continue

                matched_gt = torch.argmax(matching[:, matched_local].float(), dim=0)
                matched_iou = pair_iou[matched_gt, matched_local]
                global_pos_idx = fg_idx[matched_local]

                obj_tgt[global_pos_idx, 0] = 1.0
                cls_tgt = (
                    F.one_hot(gt_cls[matched_gt].clamp(0, self.num_classes - 1), self.num_classes)
                    .float()
                    * matched_iou.unsqueeze(1)
                )

            total_obj_targets.append(obj_tgt)
            pos_reg_preds.append(pred_boxes[b, global_pos_idx])
            pos_reg_targets.append(gt_boxes[matched_gt])
            pos_cls_preds.append(cls_logits[b, global_pos_idx])
            pos_cls_targets.append(cls_tgt)
            num_fg += int(global_pos_idx.numel())

        norm = max(float(num_fg), 1.0)
        obj_targets_all = torch.stack(total_obj_targets, dim=0)
        loss_obj = F.binary_cross_entropy_with_logits(obj_logits, obj_targets_all, reduction="sum") / norm

        if num_fg > 0:
            reg_p = torch.cat(pos_reg_preds, dim=0)
            reg_t = torch.cat(pos_reg_targets, dim=0)
            cls_p = torch.cat(pos_cls_preds, dim=0)
            cls_t = torch.cat(pos_cls_targets, dim=0)
            loss_iou = _iou_loss_cxcywh(reg_p, reg_t).sum() / norm
            loss_cls = F.binary_cross_entropy_with_logits(cls_p, cls_t, reduction="sum") / norm
        else:
            loss_iou = reg_raw.sum() * 0.0
            loss_cls = cls_logits.sum() * 0.0

        total = self.reg_weight * loss_iou + loss_obj + loss_cls
        return {
            "loss": total,
            "loss_iou": loss_iou.detach(),
            "loss_obj": loss_obj.detach(),
            "loss_cls": loss_cls.detach(),
            "num_fg": torch.tensor(float(num_fg), device=device),
        }
