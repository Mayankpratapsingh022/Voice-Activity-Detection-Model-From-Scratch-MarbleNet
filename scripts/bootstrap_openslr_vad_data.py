from __future__ import annotations

import argparse
import json
import tarfile
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Iterable


OPENSLR_BASE = "https://www.openslr.org/resources"
LIBRISPEECH_ARCHIVES = {
    "train-clean-100": f"{OPENSLR_BASE}/12/train-clean-100.tar.gz",
    "train-clean-360": f"{OPENSLR_BASE}/12/train-clean-360.tar.gz",
    "train-other-500": f"{OPENSLR_BASE}/12/train-other-500.tar.gz",
    "dev-clean": f"{OPENSLR_BASE}/12/dev-clean.tar.gz",
    "dev-other": f"{OPENSLR_BASE}/12/dev-other.tar.gz",
}
MUSAN_URL = f"{OPENSLR_BASE}/17/musan.tar.gz"
RIRS_URL = f"{OPENSLR_BASE}/28/rirs_noises.zip"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/data")
    parser.add_argument(
        "--profile",
        choices=["starter", "full"],
        default="starter",
        help="starter downloads LibriSpeech train-clean-100 + dev-clean. full adds train-clean-360, train-other-500, dev-other.",
    )
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    bootstrap_openslr_vad_data(Path(args.data_dir), profile=args.profile, skip_download=args.skip_download)


def bootstrap_openslr_vad_data(data_dir: Path, *, profile: str = "starter", skip_download: bool = False) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_dir = data_dir / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)

    librispeech_root = data_dir / "librispeech"
    musan_root = data_dir / "musan"
    rirs_root = data_dir / "rirs"
    manifest_dir = data_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    libri_splits = ["train-clean-100", "dev-clean"]
    if profile == "full":
        libri_splits.extend(["train-clean-360", "train-other-500", "dev-other"])

    if not skip_download:
        for split in libri_splits:
            archive = archive_dir / f"{split}.tar.gz"
            _download(LIBRISPEECH_ARCHIVES[split], archive)
            _extract_tar(archive, librispeech_root)

        musan_archive = archive_dir / "musan.tar.gz"
        _download(MUSAN_URL, musan_archive)
        _extract_tar(musan_archive, musan_root)

        rirs_archive = archive_dir / "rirs_noises.zip"
        _download(RIRS_URL, rirs_archive)
        _extract_zip(rirs_archive, rirs_root)

    report = {}
    train_speech_splits = [split for split in libri_splits if split.startswith("train-")]
    dev_splits = [split for split in libri_splits if split.startswith("dev-")]
    report["librispeech_train"] = _write_manifest(
        manifest_dir / "librispeech_train.jsonl",
        _iter_librispeech_audio(librispeech_root, train_speech_splits),
        label="speech",
        domain="librispeech",
        include_duration=False,
    )
    report["product_gold_dev"] = _write_manifest(
        manifest_dir / "product_gold_dev.jsonl",
        _iter_librispeech_audio(librispeech_root, dev_splits),
        label="speech",
        domain="librispeech-dev-surrogate",
        include_duration=True,
    )
    report["musan_noise"] = _write_manifest(
        manifest_dir / "musan_noise_train.jsonl",
        _iter_audio_files(musan_root, ["musan/noise/**/*.wav"]),
        label="noise",
        domain="musan-noise",
        include_duration=False,
    )
    report["musan_music"] = _write_manifest(
        manifest_dir / "musan_music_train.jsonl",
        _iter_audio_files(musan_root, ["musan/music/**/*.wav"]),
        label="music",
        domain="musan-music",
        include_duration=False,
    )
    report["rirs"] = _write_manifest(
        manifest_dir / "rirs_train.jsonl",
        _iter_audio_files(rirs_root, ["RIRS_NOISES/simulated_rirs/**/*.wav"]),
        label="rir",
        domain="rirs-noises",
        include_duration=False,
    )
    _write_empty_manifest(manifest_dir / "fsd50k_nonspeech_train.jsonl")
    return report


def _download(url: str, output: Path) -> None:
    if output.exists() and output.stat().st_size > 0:
        print(f"Already downloaded: {output}")
        return
    print(f"Downloading {url} -> {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, output)


def _extract_tar(archive: Path, output_dir: Path) -> None:
    marker = output_dir / f".extracted_{archive.name}"
    if marker.exists():
        print(f"Already extracted: {archive}")
        return
    print(f"Extracting {archive} -> {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tar:
        _safe_extract_tar(tar, output_dir)
    marker.write_text("ok\n", encoding="utf-8")


def _extract_zip(archive: Path, output_dir: Path) -> None:
    marker = output_dir / f".extracted_{archive.name}"
    if marker.exists():
        print(f"Already extracted: {archive}")
        return
    print(f"Extracting {archive} -> {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        _safe_extract_zip(zf, output_dir)
    marker.write_text("ok\n", encoding="utf-8")


def _safe_extract_tar(tar: tarfile.TarFile, output_dir: Path) -> None:
    root = output_dir.resolve()
    for member in tar.getmembers():
        target = (output_dir / member.name).resolve()
        if root not in target.parents and target != root:
            raise ValueError(f"Unsafe tar member path: {member.name}")
    tar.extractall(output_dir)


def _safe_extract_zip(zf: zipfile.ZipFile, output_dir: Path) -> None:
    root = output_dir.resolve()
    for member in zf.namelist():
        target = (output_dir / member).resolve()
        if root not in target.parents and target != root:
            raise ValueError(f"Unsafe zip member path: {member}")
    zf.extractall(output_dir)


def _iter_librispeech_audio(root: Path, splits: Iterable[str]) -> Iterable[Path]:
    for split in splits:
        split_root = root / "LibriSpeech" / split
        yield from sorted(split_root.glob("**/*.flac"))
        yield from sorted(split_root.glob("**/*.wav"))


def _iter_audio_files(root: Path, patterns: Iterable[str]) -> Iterable[Path]:
    for pattern in patterns:
        yield from sorted(root.glob(pattern))


def _write_manifest(
    path: Path,
    files: Iterable[Path],
    *,
    label: str,
    domain: str,
    include_duration: bool,
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for audio_path in files:
            segments = []
            row = {
                "audio": str(audio_path),
                "split": "train",
                "domain": domain,
            }
            if include_duration:
                duration, sample_rate = _audio_info(audio_path)
                row["duration"] = duration
                row["sample_rate"] = sample_rate
            if label == "speech" and include_duration:
                segments.append({"start": 0.0, "end": duration, "label": "speech"})
            if segments:
                row["segments"] = segments
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            count += 1
    print(f"Wrote {count} rows: {path}")
    return count


def _write_empty_manifest(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def _audio_info(path: Path) -> tuple[float, int]:
    try:
        import torchaudio

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*torchaudio.*", category=UserWarning)
            warnings.filterwarnings("ignore", message=".*TorchAudio.*", category=UserWarning)
            warnings.filterwarnings("ignore", message=".*torio.*", category=UserWarning)
            info = torchaudio.info(str(path))
        return float(info.num_frames / info.sample_rate), int(info.sample_rate)
    except ModuleNotFoundError:
        if path.suffix.lower() != ".wav":
            raise RuntimeError("torchaudio is required to inspect non-WAV audio") from None
        import wave

        with wave.open(str(path), "rb") as wav:
            sample_rate = wav.getframerate()
            frames = wav.getnframes()
        return float(frames / sample_rate), int(sample_rate)


if __name__ == "__main__":
    main()
