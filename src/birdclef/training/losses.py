from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def compute_pos_weight(targets: torch.Tensor, *, imbalance_ceiling: float = 5.0) -> torch.Tensor:
    if targets.ndim != 2:
        raise ValueError("targets must be a 2D tensor")
    positives = targets.sum(dim=0)
    total = targets.shape[0]
    negatives = total - positives
    safe_positives = torch.clamp(positives, min=1.0)
    weights = negatives / safe_positives
    weights = torch.clamp(weights, max=float(imbalance_ceiling))
    weights = torch.where(positives > 0, weights, torch.ones_like(weights))
    return weights


class BaselineLoss(nn.Module):
    def __init__(self, pos_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None, persistent=False)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape != targets.shape:
            raise ValueError(f"logits and targets must match, got {tuple(logits.shape)} vs {tuple(targets.shape)}")
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)
