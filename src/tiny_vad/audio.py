from __future__ import annotations

import contextlib
import math
import warnings
import wave
from pathlib import Path

import numpy as np


def read_wav_mono(path: str | Path, target_sample_rate: int | None = None) -> tuple[np.ndarray, int]:
    """Read PCM WAV with stdlib only. Training should prefer torchaudio for FLAC/MP3."""
    path = Path(path)
    with contextlib.closing(wave.open(str(path), "rb")) as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if sample_width == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sample_width == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if target_sample_rate and sample_rate != target_sample_rate:
        audio = resample_linear(audio, sample_rate, target_sample_rate)
        sample_rate = target_sample_rate

    return audio.astype(np.float32), sample_rate


def load_audio(path: str | Path, target_sample_rate: int = 16000):
    """Load audio as a 1D torch tensor.

    torchaudio is used when available so FLAC/MP3/Common Voice files work. The stdlib WAV fallback
    keeps tests and simple smoke fixtures dependency-light.
    """
    try:
        import torch
        import torchaudio
    except ModuleNotFoundError:
        audio, _ = read_wav_mono(path, target_sample_rate)
        return audio

    try:
        with _suppress_torchaudio_warnings():
            wav, sample_rate = torchaudio.load(str(path))
    except (ImportError, OSError, RuntimeError):
        if Path(path).suffix.lower() != ".wav":
            raise
        audio, sample_rate = read_wav_mono(path, target_sample_rate)
        return torch.from_numpy(audio)
    if wav.ndim == 2 and wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    elif wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if sample_rate != target_sample_rate:
        wav = torchaudio.functional.resample(wav, sample_rate, target_sample_rate)
    return wav.squeeze(0).to(torch.float32)


@contextlib.contextmanager
def _suppress_torchaudio_warnings():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*torchaudio.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=".*TorchAudio.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=".*torio.*", category=UserWarning)
        yield


def suppress_torchaudio_warnings():
    return _suppress_torchaudio_warnings()


def _apply_torchaudio_warning_filters() -> None:
    warnings.filterwarnings("ignore", message=".*torchaudio.*", category=UserWarning)
    warnings.filterwarnings("ignore", message=".*TorchAudio.*", category=UserWarning)
    warnings.filterwarnings("ignore", message=".*torio.*", category=UserWarning)


def resample_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return audio.astype(np.float32, copy=False)
    if len(audio) == 0:
        return audio.astype(np.float32)
    target_len = max(1, int(round(len(audio) * target_rate / source_rate)))
    source_x = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    target_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(target_x, source_x, audio).astype(np.float32)


def peak_normalize(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
    current = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if current <= 1e-8:
        return audio.astype(np.float32, copy=False)
    return (audio * (peak / current)).astype(np.float32)


def db_to_gain(db: float) -> float:
    return float(math.pow(10.0, db / 20.0))


def rms_np(audio: np.ndarray) -> float:
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
