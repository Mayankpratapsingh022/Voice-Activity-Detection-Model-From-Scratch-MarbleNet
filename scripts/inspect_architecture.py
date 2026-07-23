from __future__ import annotations

import argparse
import json

from tiny_vad.model_spec import estimate_parameters, estimate_receptive_field_ms
from tiny_vad.utils import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    model_config = config["model"]
    train = config.get("train", {})
    dataset = config.get("dataset", {})
    max_steps = int(train.get("max_steps", 0))
    batch_size = int(train.get("batch_size", 1))
    window_seconds = float(dataset.get("window_seconds", 1.0))
    result = {
        "config": args.config,
        "estimated_parameters": estimate_parameters(model_config),
        "estimated_fp32_size_mb": estimate_parameters(model_config) * 4 / 1024 / 1024,
        "estimated_receptive_field_ms": estimate_receptive_field_ms(model_config, hop_ms=int(config.get("hop_ms", 10))),
        "max_steps": max_steps,
        "max_train_hours": float(train.get("max_train_hours", 0.0)),
        "batch_size": batch_size,
        "window_seconds": window_seconds,
        "synthetic_audio_hours_at_max_steps": max_steps * batch_size * window_seconds / 3600.0,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
