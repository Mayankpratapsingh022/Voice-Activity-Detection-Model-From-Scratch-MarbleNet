from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from tiny_vad.model_spec import normalize_model_config


class CausalDepthwiseSeparableConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ):
        super().__init__()
        self.left_padding = dilation * (kernel_size - 1)
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.left_padding, 0))
        x = self.depthwise(x)
        return self.pointwise(x)


class ConvSubBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            CausalDepthwiseSeparableConv1d(in_channels, out_channels, kernel_size, dilation),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        channels: int,
        kernel_size: int,
        dilation: int = 1,
        repeats: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        layers = []
        current = in_channels
        for _ in range(repeats):
            layers.append(ConvSubBlock(current, channels, kernel_size, dilation=dilation, dropout=dropout))
            current = channels
        self.layers = nn.Sequential(*layers)
        self.projection = (
            nn.Identity() if in_channels == channels else nn.Conv1d(in_channels, channels, 1, bias=False)
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.layers(x) + self.projection(x))


class CausalMarbleNetLite(nn.Module):
    """Small realtime VAD inspired by MarbleNet.

    Input shape: [batch, n_mfcc, frames]
    Output shape: [batch, frames] logits
    """

    def __init__(
        self,
        n_mfcc: int = 64,
        stem_channels: int = 128,
        block_channels: int = 128,
        blocks: list[dict[str, int]] | None = None,
        head_channels: int = 128,
        head_kernel: int = 29,
        head_dilation: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_mfcc = n_mfcc
        self.stem_channels = stem_channels
        self.block_channels = block_channels
        self.blocks_config = blocks or [
            {"kernel": 13, "repeats": 2, "dilation": 1},
            {"kernel": 15, "repeats": 2, "dilation": 1},
            {"kernel": 17, "repeats": 2, "dilation": 1},
        ]
        self.head_channels = head_channels
        self.head_kernel = head_kernel
        self.head_dilation = head_dilation
        self.dropout = dropout
        self.stem = ConvSubBlock(n_mfcc, stem_channels, kernel_size=11, dropout=dropout)
        layers = []
        current = stem_channels
        for block in self.blocks_config:
            layers.append(
                ResidualBlock(
                    current,
                    block_channels,
                    kernel_size=int(block.get("kernel", 13)),
                    dilation=int(block.get("dilation", 1)),
                    repeats=int(block.get("repeats", 2)),
                    dropout=dropout,
                )
            )
            current = block_channels
        self.blocks = nn.Sequential(*layers)
        self.head = nn.Sequential(
            ConvSubBlock(current, head_channels, kernel_size=head_kernel, dilation=head_dilation, dropout=dropout),
            ConvSubBlock(head_channels, head_channels, kernel_size=1, dropout=dropout),
            nn.Conv1d(head_channels, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        logits = self.head(x)
        return logits.squeeze(1)

    def export_config(self) -> dict[str, int | float]:
        return {
            "n_mfcc": self.n_mfcc,
            "stem_channels": self.stem_channels,
            "block_channels": self.block_channels,
            "blocks": self.blocks_config,
            "head_channels": self.head_channels,
            "head_kernel": self.head_kernel,
            "head_dilation": self.head_dilation,
            "dropout": self.dropout,
        }


def build_model(config: dict) -> CausalMarbleNetLite:
    spec = normalize_model_config(config)
    return CausalMarbleNetLite(
        n_mfcc=spec["n_mfcc"],
        stem_channels=spec["stem_channels"],
        block_channels=spec["block_channels"],
        blocks=spec["blocks"],
        head_channels=spec["head_channels"],
        head_kernel=spec["head_kernel"],
        head_dilation=spec["head_dilation"],
        dropout=spec["dropout"],
    )


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)
