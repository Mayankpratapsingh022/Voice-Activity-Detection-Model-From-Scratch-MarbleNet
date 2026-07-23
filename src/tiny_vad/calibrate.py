from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tiny_vad.audio import load_audio
from tiny_vad.features import OnlineMfcc
from tiny_vad.manifest import read_jsonl
from tiny_vad.metrics import frame_metrics, product_quality_metrics
from tiny_vad.model import build_model
from tiny_vad.postprocess import Segment, segments_to_frame_labels
from tiny_vad.utils import load_yaml, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--objective", choices=["f1", "missed_utterance_rate"], default="f1")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    result = calibrate(load_yaml(args.config), args.checkpoint, args.manifest, args.objective)
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")


@torch.no_grad()
def calibrate(config: dict, checkpoint_path: str, manifest_path: str, objective: str) -> dict:
    device = resolve_device(prefer_cuda=False)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = {**checkpoint.get("model_config", config["model"]), "dropout": 0.0}
    model = build_model(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    features = OnlineMfcc(
        sample_rate=int(config.get("sample_rate", 16000)),
        n_mfcc=int(model_config.get("n_mfcc", 64)),
        frame_ms=int(config.get("frame_ms", 25)),
        hop_ms=int(config.get("hop_ms", 10)),
        normalization=str(config.get("features", {}).get("normalization", "none")),
    ).to(device)

    all_scores: list[float] = []
    all_labels: list[int] = []
    hop_ms = int(config.get("hop_ms", 10))
    for item in read_jsonl(manifest_path):
        wav = load_audio(item.audio, target_sample_rate=int(config.get("sample_rate", 16000)))
        if not isinstance(wav, torch.Tensor):
            wav = torch.from_numpy(wav)
        wav = wav.to(device)
        scores = torch.sigmoid(model(features(wav))).squeeze(0).cpu().numpy()
        speech = [Segment(seg.start, seg.end) for seg in item.segments if seg.label == "speech"]
        labels = segments_to_frame_labels(speech, len(scores), hop_ms=hop_ms)
        all_scores.extend(scores.tolist())
        all_labels.extend(labels.tolist())

    candidates = [round(x / 100.0, 2) for x in range(5, 96)]
    rows = []
    for threshold in candidates:
        frame = frame_metrics(all_labels, all_scores, threshold)
        product = product_quality_metrics(all_labels, all_scores, threshold=threshold, hop_ms=hop_ms)
        rows.append({"threshold": threshold, "frame": frame.to_dict(), "product": product})

    if objective == "f1":
        best = max(rows, key=lambda row: row["frame"]["f1"])
    else:
        best = min(rows, key=lambda row: row["product"]["missed_utterance_rate"])
    return {"objective": objective, "best": best, "candidates": rows}


if __name__ == "__main__":
    main()
