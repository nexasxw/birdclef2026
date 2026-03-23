from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from birdclef.features.audio import AudioWindow, load_audio_window
from birdclef.features.spectrogram import LogMelSpecConfig, build_log_mel_spectrogram
from birdclef.training.config import BaselineRunConfig


def _parse_label_tokens(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    text = text.strip("[]")
    tokens = []
    for token in text.replace(",", ";").split(";"):
        token = token.strip().strip("'\"")
        if token:
            tokens.append(token)
    return tokens


def _build_target(row: Mapping[str, Any], class_index: Mapping[str, int]) -> torch.Tensor:
    target = torch.zeros(len(class_index), dtype=torch.float32)
    labels: set[str] = set()
    labels.update(_parse_label_tokens(row.get("primary_label")))
    labels.update(_parse_label_tokens(row.get("secondary_labels")))
    for label in labels:
        index = class_index.get(str(label))
        if index is not None:
            target[index] = 1.0
    return target


def default_audio_loader(row: Mapping[str, Any], *, sample_rate: int, window_length_seconds: float) -> AudioWindow:
    path = row.get("audio_path") or row.get("path") or row.get("filename")
    if path is None:
        raise ValueError("row must include audio_path, path, or filename")
    return load_audio_window(
        path,
        sample_rate=sample_rate,
        window_length_seconds=window_length_seconds,
        start_seconds=row.get("start_seconds"),
    )


@dataclass(frozen=True)
class BaselineBatch:
    row_id: list[str]
    source_kind: list[str]
    spectrogram: torch.Tensor
    target: torch.Tensor
    sample_weight: torch.Tensor


class BaselineTrainingDataset(Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame | Sequence[Mapping[str, Any]],
        class_order: Sequence[str],
        *,
        config: BaselineRunConfig | None = None,
        audio_loader: Callable[[Mapping[str, Any]], AudioWindow] | None = None,
    ) -> None:
        self.config = config or BaselineRunConfig.build_default()
        self.manifest = pd.DataFrame(manifest).copy().reset_index(drop=True)
        self.class_order = tuple(str(label) for label in class_order)
        self.class_index = {label: index for index, label in enumerate(self.class_order)}
        self.audio_loader = audio_loader
        self.frontend = LogMelSpecConfig(
            sample_rate=self.config.sample_rate,
            n_mels=self.config.mel_bins,
        )
        if "source_kind" not in self.manifest.columns:
            self.manifest["source_kind"] = np.where(
                self.manifest.get("start").notna() & self.manifest.get("end").notna(),
                "soundscape",
                "clip",
            )
        if "row_id" not in self.manifest.columns:
            self.manifest["row_id"] = [f"row-{idx}" for idx in range(len(self.manifest))]

    def __len__(self) -> int:
        return len(self.manifest)

    def _load_window(self, row: Mapping[str, Any]) -> AudioWindow:
        loader = self.audio_loader
        if loader is not None:
            window = loader(row)
            if not isinstance(window, AudioWindow):
                raise TypeError("audio_loader must return an AudioWindow")
            return window
        return default_audio_loader(
            row,
            sample_rate=self.config.sample_rate,
            window_length_seconds=self.config.window_length_seconds,
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.manifest.iloc[int(index)].to_dict()
        window = self._load_window(row)
        spectrogram = build_log_mel_spectrogram(window.waveform, self.frontend)
        target = _build_target(row, self.class_index)
        sample_weight = torch.tensor(
            float(self.config.source_weights.get(str(row.get("source_kind")), 1.0)),
            dtype=torch.float32,
        )
        return {
            "row_id": str(row.get("row_id")),
            "source_kind": str(row.get("source_kind", "clip")),
            "filename": row.get("filename"),
            "start": row.get("start"),
            "end": row.get("end"),
            "waveform": torch.as_tensor(window.waveform, dtype=torch.float32),
            "spectrogram": spectrogram,
            "target": target,
            "sample_weight": sample_weight,
        }


def collate_baseline_batch(batch: Sequence[Mapping[str, Any]]) -> BaselineBatch:
    return BaselineBatch(
        row_id=[str(item["row_id"]) for item in batch],
        source_kind=[str(item["source_kind"]) for item in batch],
        spectrogram=torch.stack([item["spectrogram"] for item in batch], dim=0).unsqueeze(1),
        target=torch.stack([item["target"] for item in batch], dim=0),
        sample_weight=torch.stack([item["sample_weight"] for item in batch], dim=0),
    )
