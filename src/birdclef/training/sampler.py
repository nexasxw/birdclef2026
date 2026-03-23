from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler


def compute_source_sampling_weights(
    manifest: pd.DataFrame | Sequence[Mapping[str, Any]],
    source_weights: Mapping[str, float],
) -> torch.Tensor:
    frame = pd.DataFrame(manifest).copy()
    if "source_kind" not in frame.columns:
        raise ValueError("manifest must include a source_kind column")
    weights = [float(source_weights.get(str(source), 1.0)) for source in frame["source_kind"]]
    return torch.as_tensor(weights, dtype=torch.double)


class BaselineSourceSampler(WeightedRandomSampler):
    def __init__(
        self,
        manifest: pd.DataFrame | Sequence[Mapping[str, Any]],
        source_weights: Mapping[str, float],
        *,
        num_samples: int | None = None,
        replacement: bool = True,
        generator: torch.Generator | None = None,
    ) -> None:
        weights = compute_source_sampling_weights(manifest, source_weights)
        super().__init__(weights, num_samples or len(weights), replacement=replacement, generator=generator)
        self.sample_weights = weights
