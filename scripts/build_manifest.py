from __future__ import annotations

import argparse
from pathlib import Path

from tiny_vad.audio import read_wav_mono
from tiny_vad.manifest import AudioSegment, ManifestItem, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", choices=["speech", "nonspeech", "music", "noise"], required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--domain", default=None)
    parser.add_argument("--glob", default="**/*.wav")
    args = parser.parse_args()

    items = []
    for path in sorted(Path(args.root).glob(args.glob)):
        audio, sample_rate = read_wav_mono(path)
        duration = len(audio) / sample_rate
        segments = ()
        if args.label == "speech":
            segments = (AudioSegment(start=0.0, end=duration, label="speech"),)
        items.append(
            ManifestItem(
                audio=str(path.resolve()),
                duration=duration,
                sample_rate=sample_rate,
                segments=segments,
                split=args.split,
                domain=args.domain or args.label,
            )
        )
    write_jsonl(args.output, items)
    print(f"Wrote {len(items)} items to {args.output}")


if __name__ == "__main__":
    main()

