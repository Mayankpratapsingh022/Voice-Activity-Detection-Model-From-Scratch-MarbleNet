import json
import tempfile
import unittest
from pathlib import Path

from scripts.rewrite_manifest_paths import rewrite_manifest_paths


class RewriteManifestPathsTest(unittest.TestCase):
    def test_rewrites_audio_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "in.jsonl"
            target = root / "out.jsonl"
            source.write_text(
                json.dumps({"audio": "/local/librispeech/a.wav", "duration": 1.0}) + "\n",
                encoding="utf-8",
            )
            count = rewrite_manifest_paths(
                input_path=source,
                output_path=target,
                from_prefix="/local/librispeech",
                to_prefix="/data/librispeech",
            )
            row = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(count, 1)
            self.assertEqual(row["audio"], "/data/librispeech/a.wav")


if __name__ == "__main__":
    unittest.main()

