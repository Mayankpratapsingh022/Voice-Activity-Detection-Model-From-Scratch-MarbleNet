import tempfile
import unittest
import wave
from pathlib import Path

from scripts.bootstrap_openslr_vad_data import bootstrap_openslr_vad_data


class BootstrapOpenSlrVadDataTest(unittest.TestCase):
    def test_builds_manifests_from_existing_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_wav(root / "librispeech/LibriSpeech/train-clean-100/1/2/a.wav")
            _write_wav(root / "librispeech/LibriSpeech/dev-clean/1/2/b.wav")
            _write_wav(root / "musan/musan/noise/free-sound/c.wav")
            _write_wav(root / "musan/musan/music/jamendo/d.wav")
            _write_wav(root / "rirs/RIRS_NOISES/simulated_rirs/smallroom/e.wav")

            report = bootstrap_openslr_vad_data(root, profile="starter", skip_download=True)

            self.assertEqual(report["librispeech_train"], 1)
            self.assertEqual(report["product_gold_dev"], 1)
            self.assertEqual(report["musan_noise"], 1)
            self.assertEqual(report["musan_music"], 1)
            self.assertEqual(report["rirs"], 1)
            self.assertTrue((root / "manifests/librispeech_train.jsonl").exists())


def _write_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)


if __name__ == "__main__":
    unittest.main()

