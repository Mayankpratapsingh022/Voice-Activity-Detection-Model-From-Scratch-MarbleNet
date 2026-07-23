from __future__ import annotations

from typing import Iterable

import numpy as np

from tiny_vad.postprocess import Segment


def summarize_session(
    *,
    probabilities: Iterable[float],
    segments: Iterable[Segment],
    hop_ms: int = 10,
    model_version: str = "unknown",
    threshold_version: str = "unknown",
    sample_rate: int = 16000,
    device_class: str = "unknown",
    audio_rms: float | None = None,
    clipping_ratio: float | None = None,
) -> dict[str, float | int | str]:
    probs = np.asarray(list(probabilities), dtype=np.float32)
    segs = list(segments)
    duration_s = len(probs) * hop_ms / 1000.0
    speech_s = sum(max(0.0, seg.end - seg.start) for seg in segs)
    durations = np.asarray([max(0.0, seg.end - seg.start) for seg in segs], dtype=np.float32)

    return {
        "model_version": model_version,
        "threshold_version": threshold_version,
        "sample_rate": sample_rate,
        "device_class": device_class,
        "duration_seconds": float(duration_s),
        "speech_seconds": float(speech_s),
        "speech_ratio": _safe_div(speech_s, duration_s),
        "segments_per_minute": _safe_div(len(segs), duration_s / 60.0),
        "segment_duration_p50": _percentile(durations, 50),
        "segment_duration_p95": _percentile(durations, 95),
        "score_p50": _percentile(probs, 50),
        "score_p95": _percentile(probs, 95),
        "audio_rms": float(audio_rms) if audio_rms is not None else -1.0,
        "clipping_ratio": float(clipping_ratio) if clipping_ratio is not None else -1.0,
    }


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _percentile(values: np.ndarray, percentile: int) -> float:
    if values.size == 0:
        return 0.0
    return float(np.percentile(values, percentile))

