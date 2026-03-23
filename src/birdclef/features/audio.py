from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:  # pragma: no cover - import availability is environment-dependent.
    import soundfile as sf
except Exception:  # pragma: no cover
    sf = None

try:  # pragma: no cover - import availability is environment-dependent.
    from scipy.signal import resample_poly
except Exception:  # pragma: no cover
    resample_poly = None


@dataclass(frozen=True)
class AudioWindow:
    waveform: np.ndarray
    sample_rate: int
    start_seconds: float
    window_length_seconds: float


def mono_audio(audio: np.ndarray) -> np.ndarray:
    frame = np.asarray(audio, dtype=np.float32)
    if frame.ndim == 1:
        return frame
    if frame.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, received shape {frame.shape}")
    if frame.shape[0] < frame.shape[1]:
        return frame.mean(axis=0).astype(np.float32, copy=False)
    return frame.mean(axis=1).astype(np.float32, copy=False)


def resample_audio(audio: np.ndarray, source_sample_rate: int, target_sample_rate: int) -> np.ndarray:
    frame = np.asarray(audio, dtype=np.float32)
    if source_sample_rate == target_sample_rate:
        return frame
    if resample_poly is None:
        raise ImportError("scipy is required for audio resampling in this environment")
    if frame.ndim != 1:
        raise ValueError("resample_audio expects mono audio")
    from math import gcd

    factor = gcd(source_sample_rate, target_sample_rate)
    up = target_sample_rate // factor
    down = source_sample_rate // factor
    return resample_poly(frame, up, down).astype(np.float32, copy=False)


def fix_audio_length(audio: np.ndarray, num_samples: int) -> np.ndarray:
    frame = np.asarray(audio, dtype=np.float32)
    if frame.ndim != 1:
        raise ValueError("fix_audio_length expects mono audio")
    if len(frame) == num_samples:
        return frame
    if len(frame) > num_samples:
        return frame[:num_samples].astype(np.float32, copy=False)
    padded = np.zeros(num_samples, dtype=np.float32)
    padded[: len(frame)] = frame
    return padded


def decode_audio_file(path: str | Path, *, dtype: str = "float32") -> tuple[np.ndarray, int]:
    if sf is None:
        raise ImportError("soundfile is required to decode BirdCLEF audio")
    waveform, sample_rate = sf.read(Path(path), dtype=dtype, always_2d=False)
    return np.asarray(waveform, dtype=np.float32), int(sample_rate)


def _ensure_window_offset(start_seconds: float | None, window_length_seconds: float) -> float:
    if start_seconds is None:
        return 0.0
    return max(0.0, float(start_seconds))


def load_audio_window(
    path: str | Path | np.ndarray,
    *,
    sample_rate: int,
    window_length_seconds: float = 5.0,
    start_seconds: float | None = None,
) -> AudioWindow:
    if isinstance(path, (str, Path)):
        waveform, source_sample_rate = decode_audio_file(path)
    else:
        waveform = np.asarray(path, dtype=np.float32)
        source_sample_rate = sample_rate

    waveform = mono_audio(waveform)
    waveform = resample_audio(waveform, source_sample_rate, sample_rate)

    start_seconds = _ensure_window_offset(start_seconds, window_length_seconds)
    start_sample = int(round(start_seconds * sample_rate))
    window_samples = int(round(window_length_seconds * sample_rate))
    end_sample = start_sample + window_samples
    if end_sample > len(waveform):
        frame = np.zeros(window_samples, dtype=np.float32)
        available = max(0, len(waveform) - start_sample)
        if available > 0:
            frame[:available] = waveform[start_sample : start_sample + available]
    else:
        frame = waveform[start_sample:end_sample].astype(np.float32, copy=False)
    return AudioWindow(
        waveform=fix_audio_length(frame, window_samples),
        sample_rate=sample_rate,
        start_seconds=start_seconds,
        window_length_seconds=window_length_seconds,
    )

