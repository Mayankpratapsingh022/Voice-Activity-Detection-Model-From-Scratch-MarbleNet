import unittest

from tiny_vad.metrics import frame_metrics, product_quality_metrics, roc_auc


class MetricsTest(unittest.TestCase):
    def test_frame_metrics(self):
        metrics = frame_metrics([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.8], threshold=0.5)
        self.assertEqual(metrics.tp, 1)
        self.assertEqual(metrics.fp, 1)
        self.assertAlmostEqual(metrics.f1, 0.5)

    def test_roc_auc_perfect(self):
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)

    def test_product_metrics(self):
        result = product_quality_metrics(
            [0, 1, 1, 1, 0, 0],
            [0.0, 0.9, 0.8, 0.7, 0.1, 0.1],
            threshold=0.5,
            hop_ms=10,
        )
        self.assertEqual(result["missed_utterance_rate"], 0.0)
        self.assertEqual(result["false_active_seconds"], 0.0)


if __name__ == "__main__":
    unittest.main()

