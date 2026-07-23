from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    n_mfcc: int = 64
    stem_channels: int = 128
    block_channels: int = 128
    blocks: tuple[dict[str, int], ...] = (
        {"kernel": 11, "repeats": 2, "dilation": 1},
        {"kernel": 13, "repeats": 2, "dilation": 1},
        {"kernel": 15, "repeats": 2, "dilation": 1},
        {"kernel": 17, "repeats": 2, "dilation": 1},
        {"kernel": 21, "repeats": 2, "dilation": 1},
    )
    head_channels: int = 128
    head_kernel: int = 29
    head_dilation: int = 2
    dropout: float = 0.1


def normalize_model_config(config: dict[str, Any]) -> dict[str, Any]:
    """Accept old small-model configs and normalize to the explicit architecture shape."""
    n_mfcc = int(config.get("n_mfcc", 64))
    legacy_channels = int(config.get("channels", config.get("block_channels", 128)))
    stem_channels = int(config.get("stem_channels", 128))
    block_channels = int(config.get("block_channels", legacy_channels))
    head_channels = int(config.get("head_channels", max(128, block_channels)))
    blocks = config.get("blocks")
    if not blocks:
        blocks = [
            {"kernel": 13, "repeats": 2, "dilation": 1},
            {"kernel": 15, "repeats": 2, "dilation": 1},
            {"kernel": 17, "repeats": 2, "dilation": 1},
        ]
    normalized_blocks = []
    for block in blocks:
        normalized_blocks.append(
            {
                "kernel": int(block.get("kernel", 13)),
                "repeats": int(block.get("repeats", 2)),
                "dilation": int(block.get("dilation", 1)),
            }
        )
    return {
        "n_mfcc": n_mfcc,
        "stem_channels": stem_channels,
        "block_channels": block_channels,
        "blocks": normalized_blocks,
        "head_channels": head_channels,
        "head_kernel": int(config.get("head_kernel", 29)),
        "head_dilation": int(config.get("head_dilation", 2)),
        "dropout": float(config.get("dropout", 0.1)),
    }


def estimate_parameters(config: dict[str, Any]) -> int:
    spec = normalize_model_config(config)
    total = 0
    total += _separable_conv_params(spec["n_mfcc"], spec["stem_channels"], 11)
    current = spec["stem_channels"]
    for block in spec["blocks"]:
        repeats = block["repeats"]
        kernel = block["kernel"]
        for repeat in range(repeats):
            in_channels = current if repeat == 0 else spec["block_channels"]
            total += _separable_conv_params(in_channels, spec["block_channels"], kernel)
        if current != spec["block_channels"]:
            total += current * spec["block_channels"]
        current = spec["block_channels"]
    total += _separable_conv_params(current, spec["head_channels"], spec["head_kernel"])
    total += _separable_conv_params(spec["head_channels"], spec["head_channels"], 1)
    total += spec["head_channels"] + 1
    return int(total)


def estimate_receptive_field_ms(config: dict[str, Any], hop_ms: int = 10) -> int:
    spec = normalize_model_config(config)
    frames = 1
    frames += 11 - 1
    for block in spec["blocks"]:
        frames += block["repeats"] * block["dilation"] * (block["kernel"] - 1)
    frames += spec["head_dilation"] * (spec["head_kernel"] - 1)
    return int(frames * hop_ms)


def _separable_conv_params(in_channels: int, out_channels: int, kernel_size: int) -> int:
    depthwise = in_channels * kernel_size
    pointwise = in_channels * out_channels
    batch_norm = 2 * out_channels
    return depthwise + pointwise + batch_norm

