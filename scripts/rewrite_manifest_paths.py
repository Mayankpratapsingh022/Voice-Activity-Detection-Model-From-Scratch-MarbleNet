from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--from-prefix", required=True)
    parser.add_argument("--to-prefix", required=True)
    args = parser.parse_args()
    rewrite_manifest_paths(
        input_path=Path(args.input),
        output_path=Path(args.output),
        from_prefix=args.from_prefix,
        to_prefix=args.to_prefix,
    )


def rewrite_manifest_paths(
    *,
    input_path: Path,
    output_path: Path,
    from_prefix: str,
    to_prefix: str,
) -> int:
    from_prefix = from_prefix.rstrip("/")
    to_prefix = to_prefix.rstrip("/")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with input_path.open("r", encoding="utf-8") as source, output_path.open("w", encoding="utf-8") as target:
        for line in source:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            audio = str(row["audio"])
            if audio == from_prefix:
                row["audio"] = to_prefix
            elif audio.startswith(from_prefix + "/"):
                row["audio"] = to_prefix + audio[len(from_prefix) :]
            target.write(json.dumps(row, sort_keys=True) + "\n")
            count += 1
    return count


if __name__ == "__main__":
    main()

