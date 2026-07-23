from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Segment:
    start: float
    end: float

    def to_dict(self) -> dict[str, float]:
        return {"start": self.start, "end": self.end}


@dataclass(frozen=True)
class VADPostProcessor:
    start_threshold: float = 0.55
    end_threshold: float = 0.35
    min_speech_ms: int = 120
    min_silence_ms: int = 200
    speech_pad_ms: int = 50
    max_segment_seconds: float = 30.0
    hop_ms: int = 10

    def _frames(self, ms: int) -> int:
        return max(1, int(round(ms / self.hop_ms)))

    def probabilities_to_segments(self, probabilities: Iterable[float]) -> list[Segment]:
        probs = np.asarray(list(probabilities), dtype=np.float32)
        if probs.size == 0:
            return []

        min_speech = self._frames(self.min_speech_ms)
        min_silence = self._frames(self.min_silence_ms)
        pad = int(round(self.speech_pad_ms / self.hop_ms))
        max_segment = max(1, int(round(self.max_segment_seconds * 1000 / self.hop_ms)))

        segments: list[tuple[int, int]] = []
        triggered = False
        start = 0
        silence_start: int | None = None

        for idx, prob in enumerate(probs):
            if not triggered:
                if prob >= self.start_threshold:
                    triggered = True
                    start = max(0, idx - pad)
                    silence_start = None
                continue

            if idx - start >= max_segment:
                end = idx
                if end - start >= min_speech:
                    segments.append((start, end))
                triggered = False
                silence_start = None
                continue

            if prob < self.end_threshold:
                if silence_start is None:
                    silence_start = idx
                if idx - silence_start + 1 >= min_silence:
                    end = min(len(probs), silence_start + pad)
                    if end - start >= min_speech:
                        segments.append((start, end))
                    triggered = False
                    silence_start = None
            else:
                silence_start = None

        if triggered:
            end = len(probs)
            if end - start >= min_speech:
                segments.append((start, end))

        return [Segment(start=s * self.hop_ms / 1000.0, end=e * self.hop_ms / 1000.0) for s, e in segments]


class StreamingVAD:
    def __init__(self, postprocessor: VADPostProcessor):
        self.config = postprocessor
        self.reset()

    def reset(self) -> None:
        self.triggered = False
        self.start_frame = 0
        self.silence_start: int | None = None
        self.current_frame = 0

    def update(self, probability: float) -> dict[str, float | str] | None:
        frame = self.current_frame
        self.current_frame += 1

        min_silence = self.config._frames(self.config.min_silence_ms)
        pad = int(round(self.config.speech_pad_ms / self.config.hop_ms))

        if not self.triggered:
            if probability >= self.config.start_threshold:
                self.triggered = True
                self.start_frame = max(0, frame - pad)
                self.silence_start = None
                return {"event": "start", "time": self.start_frame * self.config.hop_ms / 1000.0}
            return None

        if probability < self.config.end_threshold:
            if self.silence_start is None:
                self.silence_start = frame
            if frame - self.silence_start + 1 >= min_silence:
                end_frame = max(self.start_frame, self.silence_start + pad)
                self.triggered = False
                self.silence_start = None
                return {"event": "end", "time": end_frame * self.config.hop_ms / 1000.0}
        else:
            self.silence_start = None
        return None


def segments_to_frame_labels(
    segments: Iterable[Segment],
    num_frames: int,
    hop_ms: int = 10,
) -> np.ndarray:
    labels = np.zeros(num_frames, dtype=np.int64)
    for segment in segments:
        start = max(0, int(np.floor(segment.start * 1000 / hop_ms)))
        end = min(num_frames, int(np.ceil(segment.end * 1000 / hop_ms)))
        if end > start:
            labels[start:end] = 1
    return labels


def binary_frames_to_segments(labels: Iterable[int], hop_ms: int = 10) -> list[Segment]:
    arr = np.asarray(list(labels), dtype=np.int64)
    segments: list[Segment] = []
    start: int | None = None
    for idx, value in enumerate(arr):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            segments.append(Segment(start=start * hop_ms / 1000.0, end=idx * hop_ms / 1000.0))
            start = None
    if start is not None:
        segments.append(Segment(start=start * hop_ms / 1000.0, end=len(arr) * hop_ms / 1000.0))
    return segments

