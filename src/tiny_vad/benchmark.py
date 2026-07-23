from __future__ import annotations

import argparse
import json
import time

import torch

from tiny_vad.features import OnlineMfcc
from tiny_vad.model import build_model, count_parameters
from tiny_vad.utils import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    result = benchmark(load_yaml(args.config), args.checkpoint, args.seconds, args.iterations)
    print(json.dumps(result, indent=2, sort_keys=True))


@torch.no_grad()
def benchmark(config: dict, checkpoint: str | None, seconds: float, iterations: int) -> dict:
    device = torch.device("cpu")
    model_config = config["model"]
    state = None
    if checkpoint:
        payload = torch.load(checkpoint, map_location=device)
        model_config = {**payload.get("model_config", model_config), "dropout": 0.0}
        state = payload["model_state"]
    model = build_model(model_config).to(device).eval()
    if state:
        model.load_state_dict(state)
    features = OnlineMfcc(
        sample_rate=int(config.get("sample_rate", 16000)),
        n_mfcc=int(model_config.get("n_mfcc", 64)),
        frame_ms=int(config.get("frame_ms", 25)),
        hop_ms=int(config.get("hop_ms", 10)),
        normalization=str(config.get("features", {}).get("normalization", "none")),
    ).to(device)
    wav = torch.randn(int(config.get("sample_rate", 16000) * seconds))

    for _ in range(10):
        _ = model(features(wav))

    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        _ = model(features(wav))
        times.append(time.perf_counter() - start)
    times_t = torch.tensor(times)
    return {
        "model_parameters": count_parameters(model),
        "audio_seconds": seconds,
        "iterations": iterations,
        "latency_ms_p50": float(times_t.median().item() * 1000.0),
        "latency_ms_p95": float(torch.quantile(times_t, 0.95).item() * 1000.0),
        "realtime_factor_p95": float(torch.quantile(times_t, 0.95).item() / seconds),
    }


if __name__ == "__main__":
    main()
