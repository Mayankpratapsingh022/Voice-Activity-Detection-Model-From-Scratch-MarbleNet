from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from tiny_vad.audio import load_audio
from tiny_vad.features import OnlineMfcc
from tiny_vad.manifest import read_jsonl
from tiny_vad.metrics import (
    equal_error_rate,
    frame_metrics,
    pr_auc,
    product_quality_metrics,
    roc_auc,
    tpr_at_fpr,
)
from tiny_vad.model import build_model
from tiny_vad.postprocess import Segment, VADPostProcessor, segments_to_frame_labels
from tiny_vad.utils import load_yaml, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    result = evaluate(load_yaml(args.config), args.checkpoint, args.manifest)
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")


@torch.no_grad()
def evaluate(config: dict, checkpoint_path: str | Path, manifest_path: str | Path) -> dict:
    device = resolve_device(prefer_cuda=False)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint.get("model_config", config["model"])
    model_config = {**model_config, "dropout": 0.0}
    model = build_model(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    feature_extractor = OnlineMfcc(
        sample_rate=int(config.get("sample_rate", 16000)),
        n_mfcc=int(model_config.get("n_mfcc", 64)),
        frame_ms=int(config.get("frame_ms", 25)),
        hop_ms=int(config.get("hop_ms", 10)),
        normalization=str(config.get("features", {}).get("normalization", "none")),
    ).to(device)

    all_scores: list[float] = []
    all_labels: list[int] = []
    item_results = []
    hop_ms = int(config.get("hop_ms", 10))
    post_cfg = config.get("postprocess", {})
    postprocessor = VADPostProcessor(hop_ms=hop_ms, **post_cfg)

    for item in tqdm(read_jsonl(manifest_path), desc="eval", dynamic_ncols=True):
        wav = load_audio(item.audio, target_sample_rate=int(config.get("sample_rate", 16000)))
        if not isinstance(wav, torch.Tensor):
            wav = torch.from_numpy(wav)
        wav = wav.to(device)
        features = feature_extractor(wav)
        logits = model(features)
        scores = torch.sigmoid(logits).squeeze(0).detach().cpu().numpy()
        segments = [Segment(seg.start, seg.end) for seg in item.segments if seg.label == "speech"]
        labels = segments_to_frame_labels(segments, num_frames=len(scores), hop_ms=hop_ms)

        all_scores.extend(scores.tolist())
        all_labels.extend(labels.tolist())
        pred_segments = postprocessor.probabilities_to_segments(scores)
        item_results.append(
            {
                "audio": item.audio,
                "segments": [segment.to_dict() for segment in pred_segments],
            }
        )

    threshold = float(config.get("metrics", {}).get("threshold", post_cfg.get("start_threshold", 0.55)))
    fixed_fpr = config.get("metrics", {}).get("fixed_fpr_points", [0.01, 0.05, 0.1, 0.315])
    metrics = frame_metrics(all_labels, all_scores, threshold).to_dict()
    result = {
        "frame": metrics,
        "roc_auc": roc_auc(all_labels, all_scores),
        "pr_auc": pr_auc(all_labels, all_scores),
        "eer": equal_error_rate(all_labels, all_scores),
        "tpr_at_fpr": {str(point): tpr_at_fpr(all_labels, all_scores, float(point)) for point in fixed_fpr},
        "product": product_quality_metrics(all_labels, all_scores, threshold=threshold, hop_ms=hop_ms),
        "score_distribution": {
            "p01": float(np.percentile(all_scores, 1)) if all_scores else 0.0,
            "p50": float(np.percentile(all_scores, 50)) if all_scores else 0.0,
            "p99": float(np.percentile(all_scores, 99)) if all_scores else 0.0,
        },
        "items": item_results,
    }
    return result


if __name__ == "__main__":
    main()
