import tempfile
import unittest
from pathlib import Path

from tiny_vad.manifest import AudioSegment, ManifestItem, read_jsonl, write_jsonl


class ManifestTest(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.jsonl"
            item = ManifestItem(
                audio="/tmp/a.wav",
                duration=1.0,
                sample_rate=16000,
                segments=(AudioSegment(0.1, 0.5, "speech"),),
                split="train",
                domain="unit",
            )
            write_jsonl(path, [item])
            loaded = read_jsonl(path)
            self.assertEqual(loaded[0].audio, item.audio)
            self.assertEqual(loaded[0].segments[0].start, 0.1)


if __name__ == "__main__":
    unittest.main()

