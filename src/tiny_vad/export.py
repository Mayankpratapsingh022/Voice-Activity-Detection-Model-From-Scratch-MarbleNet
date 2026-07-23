from __future__ import annotations

import argparse

import torch

from tiny_vad.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames", type=int, default=160)
    args = parser.parse_args()
    export_onnx(args.checkpoint, args.output, args.frames)


def export_onnx(checkpoint_path: str, output_path: str, frames: int) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_config = {**checkpoint["model_config"], "dropout": 0.0}
    model = build_model(model_config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    dummy = torch.randn(1, int(model_config.get("n_mfcc", 64)), frames)
    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["mfcc"],
        output_names=["logits"],
        dynamic_axes={"mfcc": {2: "frames"}, "logits": {1: "frames"}},
        opset_version=17,
    )


if __name__ == "__main__":
    main()

