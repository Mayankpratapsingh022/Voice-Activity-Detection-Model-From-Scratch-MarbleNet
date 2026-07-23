from __future__ import annotations

import torch


class OnlineMfcc(torch.nn.Module):
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 64,
        frame_ms: int = 25,
        hop_ms: int = 10,
        normalization: str = "none",
    ):
        super().__init__()
        import torchaudio

        if normalization not in {"none", "utterance"}:
            raise ValueError("normalization must be 'none' or 'utterance'")
        n_fft = int(sample_rate * frame_ms / 1000)
        hop_length = int(sample_rate * hop_ms / 1000)
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.frame_ms = frame_ms
        self.hop_ms = hop_ms
        self.normalization = normalization
        self.transform = torchaudio.transforms.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            log_mels=True,
            melkwargs={
                "n_fft": n_fft,
                "hop_length": hop_length,
                "n_mels": max(64, n_mfcc),
                "center": False,
                "power": 2.0,
            },
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        features = self.transform(wav)
        if self.normalization == "none":
            return features
        mean = features.mean(dim=-1, keepdim=True)
        std = features.std(dim=-1, keepdim=True).clamp_min(1e-5)
        return (features - mean) / std
