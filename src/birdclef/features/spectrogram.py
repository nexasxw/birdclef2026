from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

try:  # pragma: no cover - import availability is environment-dependent.
    import torchaudio
except Exception:  # pragma: no cover
    torchaudio = None


@dataclass(frozen=True)
class LogMelSpecConfig:
    sample_rate: int = 32_000
    n_fft: int = 2_048
    hop_length: int = 320
    win_length: int = 1_024
    n_mels: int = 128
    f_min: float = 20.0
    f_max: float = 16_000.0
    top_db: float = 80.0


def _to_tensor(audio: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(audio, torch.Tensor):
        return audio.float()
    return torch.as_tensor(np.asarray(audio, dtype=np.float32))


def build_log_mel_spectrogram(
    audio: np.ndarray | torch.Tensor,
    config: LogMelSpecConfig | None = None,
) -> torch.Tensor:
    config = config or LogMelSpecConfig()
    waveform = _to_tensor(audio)
    if waveform.ndim != 1:
        raise ValueError("build_log_mel_spectrogram expects a mono waveform")
    waveform = waveform.unsqueeze(0)

    if torchaudio is None:
        raise ImportError("torchaudio is required for log-mel feature extraction")

    mel_spec = torchaudio.transforms.MelSpectrogram(
        sample_rate=config.sample_rate,
        n_fft=config.n_fft,
        win_length=config.win_length,
        hop_length=config.hop_length,
        f_min=config.f_min,
        f_max=config.f_max,
        n_mels=config.n_mels,
        power=2.0,
        normalized=False,
        center=True,
        pad_mode="reflect",
    )(waveform)
    mel_spec = torch.clamp(mel_spec, min=1e-10)
    log_mel = 10.0 * torch.log10(mel_spec)
    log_mel = log_mel - log_mel.amax(dim=(-2, -1), keepdim=True)
    log_mel = torch.clamp(log_mel, min=-float(config.top_db))
    return log_mel.squeeze(0)
