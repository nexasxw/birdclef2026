from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from birdclef.features.audio import AudioWindow
from birdclef.models import build_baseline_model
from birdclef.training.config import BaselineRunConfig
from birdclef.training.dataset import BaselineTrainingDataset, collate_baseline_batch
from birdclef.training.losses import BaselineLoss, compute_pos_weight
from birdclef.training.sampler import BaselineSourceSampler, compute_source_sampling_weights


def _synthetic_manifest(class_order: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "row_id": "clip-1",
                "source_kind": "clip",
                "filename": "clip-1.ogg",
                "primary_label": class_order[0],
            },
            {
                "row_id": "clip-2",
                "source_kind": "clip",
                "filename": "clip-2.ogg",
                "primary_label": class_order[1],
            },
            {
                "row_id": "soundscape-1",
                "source_kind": "soundscape",
                "filename": "soundscape-1.ogg",
                "start": "00:00:00",
                "end": "00:00:05",
                "primary_label": f"{class_order[0]};{class_order[2]}",
            },
            {
                "row_id": "soundscape-2",
                "source_kind": "soundscape",
                "filename": "soundscape-2.ogg",
                "start": "00:00:05",
                "end": "00:00:10",
                "primary_label": f"{class_order[2]};{class_order[3]}",
            },
        ]
    )


def _synthetic_loader(row: dict[str, object]) -> AudioWindow:
    seed = sum(ord(char) for char in str(row["row_id"]))
    rng = np.random.default_rng(seed)
    waveform = rng.standard_normal(32_000 * 5).astype(np.float32) * 0.01
    return AudioWindow(
        waveform=waveform,
        sample_rate=32_000,
        start_seconds=0.0,
        window_length_seconds=5.0,
    )


def test_training_surface_handles_mixed_source_batch(canonical_class_order):
    class_order = canonical_class_order[:8]
    config = BaselineRunConfig.build_default()
    manifest = _synthetic_manifest(class_order)
    dataset = BaselineTrainingDataset(manifest, class_order, config=config, audio_loader=_synthetic_loader)

    batch = collate_baseline_batch([dataset[0], dataset[2], dataset[3]])
    model = build_baseline_model(class_order)
    logits = model(batch.spectrogram)
    pos_weight = compute_pos_weight(batch.target, imbalance_ceiling=config.imbalance_ceiling)
    loss = BaselineLoss(pos_weight=pos_weight)(logits, batch.target)

    assert batch.spectrogram.shape[1:] == (1, config.mel_bins, batch.spectrogram.shape[-1])
    assert batch.target.shape == (3, len(class_order))
    assert logits.shape == (3, len(class_order))
    assert torch.isfinite(loss)


def test_source_sampler_weights_soundscapes_higher_than_clips(canonical_class_order):
    class_order = canonical_class_order[:8]
    manifest = _synthetic_manifest(class_order)
    weights = compute_source_sampling_weights(manifest, {"clip": 1.0, "soundscape": 1.5})

    assert weights.shape[0] == len(manifest)
    assert weights[2] > weights[0]
    sampler = BaselineSourceSampler(manifest, {"clip": 1.0, "soundscape": 1.5})
    assert len(list(iter(sampler))) == len(manifest)

