#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_REPO_ID = "Mayank022/voice-activity-detection-marblenet"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a trained VAD checkpoint on one local audio file.")
    parser.add_argument("--audio", required=True, help="Path to a WAV/FLAC/MP3 audio file.")
    parser.add_argument("--checkpoint", default="", help="Local checkpoint path. If omitted, downloads from HF.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="HF repo id used when --checkpoint is omitted.")
    parser.add_argument("--filename", default="best.pt", help="HF checkpoint filename to download.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--start-threshold", type=float, default=None)
    parser.add_argument("--end-threshold", type=float, default=None)
    parser.add_argument("--output-json", default="", help="Optional path for the JSON result.")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else download_checkpoint(args.repo_id, args.filename)
    result = run_vad(
        audio_path=Path(args.audio),
        checkpoint_path=checkpoint_path,
        device_name=args.device,
        start_threshold=args.start_threshold,
        end_threshold=args.end_threshold,
    )
    payload = json.dumps(result, indent=2, sort_keys=True)
    print(payload)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload + "\n", encoding="utf-8")


def download_checkpoint(repo_id: str, filename: str) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "huggingface_hub is not installed. Run: python3 -m pip install -e '.[runpod]'"
        ) from exc
    return Path(hf_hub_download(repo_id=repo_id, filename=filename))


def run_vad(
    *,
    audio_path: Path,
    checkpoint_path: Path,
    device_name: str,
    start_threshold: float | None,
    end_threshold: float | None,
) -> dict:
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise SystemExit("torch is not installed. Run: python3 -m pip install -e '.[runpod]'") from exc
    from tiny_vad.audio import load_audio
    from tiny_vad.features import OnlineMfcc
    from tiny_vad.model import build_model
    from tiny_vad.postprocess import VADPostProcessor

    device = torch.device(device_name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS was requested, but torch.backends.mps is not available.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested, but torch.cuda.is_available() is false.")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["train_config"]
    model_config = {**checkpoint["model_config"], "dropout": 0.0}
    sample_rate = int(config.get("sample_rate", 16000))
    hop_ms = int(config.get("hop_ms", 10))

    model = build_model(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    feature_extractor = OnlineMfcc(
        sample_rate=sample_rate,
        n_mfcc=int(model_config.get("n_mfcc", 64)),
        frame_ms=int(config.get("frame_ms", 25)),
        hop_ms=hop_ms,
        normalization=str(config.get("features", {}).get("normalization", "none")),
    ).to(device)

    wav = load_audio(audio_path, target_sample_rate=sample_rate).to(device)
    with torch.no_grad():
        features = feature_extractor(wav)
        logits = model(features)
        probabilities = torch.sigmoid(logits).squeeze(0).detach().cpu()

    postprocess_config = dict(config.get("postprocess", {}))
    if start_threshold is not None:
        postprocess_config["start_threshold"] = start_threshold
    if end_threshold is not None:
        postprocess_config["end_threshold"] = end_threshold
    postprocessor = VADPostProcessor(hop_ms=hop_ms, **postprocess_config)
    segments = postprocessor.probabilities_to_segments(probabilities.numpy())

    duration_seconds = float(wav.numel() / sample_rate)
    active_seconds = float(sum(segment.end - segment.start for segment in segments))
    return {
        "audio": str(audio_path),
        "checkpoint": str(checkpoint_path),
        "duration_seconds": duration_seconds,
        "num_frames": int(probabilities.numel()),
        "mean_speech_probability": float(probabilities.mean()) if probabilities.numel() else 0.0,
        "max_speech_probability": float(probabilities.max()) if probabilities.numel() else 0.0,
        "speech_ratio": active_seconds / duration_seconds if duration_seconds > 0 else 0.0,
        "speech_segments": [segment.to_dict() for segment in segments],
    }


if __name__ == "__main__":
    main()
