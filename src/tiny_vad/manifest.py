from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class AudioSegment:
    start: float
    end: float
    label: str = "speech"

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "AudioSegment":
        start = float(value["start"])
        end = float(value["end"])
        if end < start:
            raise ValueError(f"Segment end before start: {value}")
        return cls(start=start, end=end, label=str(value.get("label", "speech")))

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start, "end": self.end, "label": self.label}


@dataclass(frozen=True)
class ManifestItem:
    audio: str
    duration: float | None = None
    sample_rate: int | None = None
    segments: tuple[AudioSegment, ...] = ()
    split: str | None = None
    domain: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ManifestItem":
        known = {"audio", "duration", "sample_rate", "segments", "split", "domain"}
        segments = tuple(AudioSegment.from_dict(seg) for seg in value.get("segments", []))
        metadata = {k: v for k, v in value.items() if k not in known}
        return cls(
            audio=str(value["audio"]),
            duration=float(value["duration"]) if value.get("duration") is not None else None,
            sample_rate=int(value["sample_rate"]) if value.get("sample_rate") is not None else None,
            segments=segments,
            split=str(value["split"]) if value.get("split") is not None else None,
            domain=str(value["domain"]) if value.get("domain") is not None else None,
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        output: dict[str, Any] = {"audio": self.audio}
        if self.duration is not None:
            output["duration"] = self.duration
        if self.sample_rate is not None:
            output["sample_rate"] = self.sample_rate
        if self.segments:
            output["segments"] = [segment.to_dict() for segment in self.segments]
        if self.split is not None:
            output["split"] = self.split
        if self.domain is not None:
            output["domain"] = self.domain
        output.update(self.metadata)
        return output


def read_jsonl(path: str | Path) -> list[ManifestItem]:
    items: list[ManifestItem] = []
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                items.append(ManifestItem.from_dict(json.loads(stripped)))
            except Exception as exc:
                raise ValueError(f"Invalid manifest line {path}:{line_number}: {exc}") from exc
    return items


def read_many(paths: Iterable[str | Path]) -> list[ManifestItem]:
    items: list[ManifestItem] = []
    for path in paths:
        items.extend(read_jsonl(path))
    return items


def write_jsonl(path: str | Path, items: Iterable[ManifestItem]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item.to_dict(), sort_keys=True) + "\n")


def filter_manifest(
    items: Iterable[ManifestItem],
    *,
    split: str | None = None,
    domain: str | None = None,
) -> list[ManifestItem]:
    output: list[ManifestItem] = []
    for item in items:
        if split is not None and item.split != split:
            continue
        if domain is not None and item.domain != domain:
            continue
        output.append(item)
    return output

