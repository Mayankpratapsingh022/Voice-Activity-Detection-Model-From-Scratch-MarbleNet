from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from tiny_vad.audio import db_to_gain, load_audio
from tiny_vad.manifest import ManifestItem


@dataclass(frozen=True)
class MixConfig:
    sample_rate: int = 16000
    window_seconds: float = 1.6
    hop_ms: int = 10
    samples_per_epoch: int = 200000
    speech_probability: float = 0.72
    music_probability: float = 0.18
    noise_probability: float = 0.75
    reverb_probability: float = 0.25
    cache_audio_items: int = 512
    snr_db_min: float = -10.0
    snr_db_max: float = 20.0
    gain_db_min: float = -12.0
    gain_db_max: float = 6.0


class ManifestMixtureDataset(Dataset):
    def __init__(
        self,
        speech: list[ManifestItem],
        noise: list[ManifestItem],
        music: list[ManifestItem] | None = None,
        rir: list[ManifestItem] | None = None,
        config: MixConfig | None = None,
    ):
        if not speech:
            raise ValueError("At least one speech manifest item is required")
        self.speech = speech
        self.noise = noise
        self.music = music or []
        self.rir = rir or []
        self.config = config or MixConfig()
        self._audio_cache: dict[str, torch.Tensor] = {}
        self._calls = 0
        self.num_samples = int(round(self.config.sample_rate * self.config.window_seconds))
        self.hop_samples = int(round(self.config.sample_rate * self.config.hop_ms / 1000))
        self.num_frames = max(1, self.num_samples // self.hop_samples)

    def __len__(self) -> int:
        return self.config.samples_per_epoch

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        self._calls += 1
        seed = int(torch.initial_seed()) + (index + 1) * 1000003 + self._calls * 9176
        rng = random.Random(seed)
        audio = torch.zeros(self.num_samples, dtype=torch.float32)
        labels = torch.zeros(self.num_frames, dtype=torch.float32)

        has_speech = rng.random() < self.config.speech_probability
        if has_speech:
            speech = self._load_random(self.speech, rng)
            speech = _crop_or_loop(speech, rng.randint(self.num_samples // 4, self.num_samples), rng)
            start = rng.randint(0, max(0, self.num_samples - speech.numel()))
            audio[start : start + speech.numel()] += speech
            frame_start = start // self.hop_samples
            frame_end = min(self.num_frames, (start + speech.numel() + self.hop_samples - 1) // self.hop_samples)
            labels[frame_start:frame_end] = 1.0

        if self.noise and rng.random() < self.config.noise_probability:
            noise = _crop_or_loop(self._load_random(self.noise, rng), self.num_samples, rng)
            audio = _mix_noise(audio, noise, rng, self.config)

        if self.music and rng.random() < self.config.music_probability:
            music = _crop_or_loop(self._load_random(self.music, rng), self.num_samples, rng)
            audio = _mix_noise(audio, music, rng, self.config)

        if self.rir and rng.random() < self.config.reverb_probability:
            rir = self._load_random(self.rir, rng)
            audio = _apply_rir(audio, rir)

        gain = db_to_gain(rng.uniform(self.config.gain_db_min, self.config.gain_db_max))
        audio = torch.clamp(audio * gain, -1.0, 1.0)
        return {"audio": audio, "labels": labels}

    def _load_random(self, items: list[ManifestItem], rng: random.Random) -> torch.Tensor:
        item = rng.choice(items)
        return self._load_item_audio(item)

    def _load_item_audio(self, item: ManifestItem) -> torch.Tensor:
        cached = self._audio_cache.get(item.audio)
        if cached is not None:
            return cached
        wav = load_audio(item.audio, target_sample_rate=self.config.sample_rate)
        if not isinstance(wav, torch.Tensor):
            wav = torch.from_numpy(wav)
        wav = wav.to(torch.float32)
        if wav.numel() == 0:
            return torch.zeros(self.num_samples, dtype=torch.float32)
        if self.config.cache_audio_items > 0 and len(self._audio_cache) < self.config.cache_audio_items:
            self._audio_cache[item.audio] = wav
        return wav


def _crop_or_loop(wav: torch.Tensor, target_samples: int, rng: random.Random) -> torch.Tensor:
    if wav.numel() >= target_samples:
        start = rng.randint(0, wav.numel() - target_samples)
        return wav[start : start + target_samples]
    repeats = (target_samples + wav.numel() - 1) // wav.numel()
    return wav.repeat(repeats)[:target_samples]


def _mix_noise(audio: torch.Tensor, noise: torch.Tensor, rng: random.Random, config: MixConfig) -> torch.Tensor:
    snr_db = rng.uniform(config.snr_db_min, config.snr_db_max)
    speech_rms = audio.square().mean().sqrt()
    noise_rms = noise.square().mean().sqrt().clamp_min(1e-4)
    if float(speech_rms) < 1e-4:
        target_noise_rms = torch.tensor(
            db_to_gain(rng.uniform(-35.0, -15.0)),
            dtype=noise.dtype,
            device=noise.device,
        )
    else:
        target_noise_rms = speech_rms / db_to_gain(snr_db)
    return audio + noise * (target_noise_rms / noise_rms)


def _apply_rir(audio: torch.Tensor, rir: torch.Tensor) -> torch.Tensor:
    if audio.numel() == 0 or rir.numel() == 0:
        return audio
    max_rir = min(rir.numel(), 4096)
    rir = rir[:max_rir]
    peak = rir.abs().max().clamp_min(1e-4)
    rir = rir / peak
    before = audio.square().mean().sqrt().clamp_min(1e-4)
    wet = F.conv1d(audio.view(1, 1, -1), rir.flip(0).view(1, 1, -1), padding=rir.numel() - 1)
    wet = wet.view(-1)[: audio.numel()]
    after = wet.square().mean().sqrt().clamp_min(1e-4)
    return wet * (before / after)
