from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn


@dataclass(frozen=True)
class BackboneSpec:
    num_classes: int
    in_channels: int = 1
    base_channels: int = 32


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )


class BaselineCNN(nn.Module):
    def __init__(self, spec: BackboneSpec) -> None:
        super().__init__()
        width = spec.base_channels
        self.features = nn.Sequential(
            ConvBlock(spec.in_channels, width),
            ConvBlock(width, width * 2),
            ConvBlock(width * 2, width * 4),
            nn.Conv2d(width * 4, width * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.dropout = nn.Dropout(p=0.2)
        self.head = nn.Linear(width * 4, spec.num_classes)
        self.spec = spec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [batch, channels, mel, time] input, got {tuple(x.shape)}")
        features = self.features(x)
        logits = self.head(self.dropout(features.flatten(1)))
        return logits


def build_baseline_model(class_order: Sequence[str], *, in_channels: int = 1, base_channels: int = 32) -> BaselineCNN:
    spec = BackboneSpec(num_classes=len(tuple(class_order)), in_channels=in_channels, base_channels=base_channels)
    return BaselineCNN(spec)
