"""Uniform 1-channel 64x64 stem-adapted model builders for fair comparison."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torchvision.models as tvm
from ultralytics import YOLO


def _adapt_conv2d(conv: nn.Conv2d, in_channels: int = 1, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels=in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=(stride, stride),
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
    )


def build_model(name: str, num_classes: int = 250, in_channels: int = 1, pretrained: bool = False) -> nn.Module:
    """Build a stem-adapted 64x64 classifier from scratch (or pretrained for ablation)."""
    if name == "resnet18":
        weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
        model = tvm.resnet18(weights=weights)
        # Adapt 7x7 stride-2 stem -> 3x3 stride-1 while keeping maxpool so 64x64 -> 4x4 (matching other models)
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "mobilenetv3_large":
        model = timm.create_model(
            "mobilenetv3_large_100",
            pretrained=pretrained,
            in_chans=in_channels,
            num_classes=num_classes,
        )
        # Stem conv_stem is stride 2 -> stride 1 so 64x64 -> 4x4 instead of 2x2
        model.conv_stem = _adapt_conv2d(model.conv_stem, in_channels=in_channels, stride=1)
        return model

    if name == "efficientnet_b0":
        model = timm.create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            in_chans=in_channels,
            num_classes=num_classes,
        )
        model.conv_stem = _adapt_conv2d(model.conv_stem, in_channels=in_channels, stride=1)
        return model

    if name == "yolov8n_cls":
        yolo = YOLO("yolov8n-cls.yaml")
        net = yolo.model
        # Replace first Conv layer (c1=3, s=2) -> (c1=in_channels, s=1)
        first_conv = net.model[0].conv
        net.model[0].conv = _adapt_conv2d(first_conv, in_channels=in_channels, stride=1)
        # Replace final Classify head linear layer for num_classes
        head = net.model[-1]
        head.linear = nn.Linear(head.linear.in_features, num_classes)
        head.nc = num_classes

        class YoloClsWrapper(nn.Module):
            def __init__(self, inner: nn.Module):
                super().__init__()
                self.inner = inner

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = self.inner(x)
                # In eval mode ultralytics Classify returns (probs, logits) or logits depending on version
                if isinstance(out, tuple):
                    return out[1] if out[1].ndim == 2 else out[0]
                return out

        return YoloClsWrapper(net)

    raise ValueError(f"Unknown model name: {name}")
