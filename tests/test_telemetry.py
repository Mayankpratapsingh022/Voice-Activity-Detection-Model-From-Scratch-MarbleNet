import unittest

from tiny_vad.postprocess import Segment
from tiny_vad.telemetry import summarize_session


class TelemetryTest(unittest.TestCase):
    def test_summarize_session(self):
        row = summarize_session(
            probabilities=[0.1, 0.9, 0.8, 0.2],
            segments=[Segment(0.01, 0.03)],
            hop_ms=10,
            model_version="m1",
            threshold_version="t1",
        )
        self.assertEqual(row["model_version"], "m1")
        self.assertAlmostEqual(row["speech_seconds"], 0.02)
        self.assertGreater(row["segments_per_minute"], 0.0)


if __name__ == "__main__":
    unittest.main()

