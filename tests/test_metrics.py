import unittest
from unittest.mock import patch

from tiny_vad.metrics import (
    equal_error_rate,
    frame_metrics,
    pr_auc,
    product_quality_metrics,
    roc_auc,
    tpr_at_fpr,
)


class MetricsTest(unittest.TestCase):
    def test_frame_metrics(self):
        metrics = frame_metrics([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.8], threshold=0.5)
        self.assertEqual(metrics.tp, 1)
        self.assertEqual(metrics.fp, 1)
        self.assertAlmostEqual(metrics.f1, 0.5)

    def test_roc_auc_perfect(self):
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)

    def test_auc_falls_back_for_old_numpy(self):
        with patch("tiny_vad.metrics.np.trapezoid", None, create=True):
            self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)

    def test_ranking_metrics_accept_generators(self):
        labels = [0, 1, 0, 1, 1, 0]
        scores = [0.05, 0.9, 0.2, 0.8, 0.7, 0.1]

        self.assertAlmostEqual(roc_auc((x for x in labels), (x for x in scores)), 1.0)
        self.assertGreater(pr_auc((x for x in labels), (x for x in scores)), 0.8)
        self.assertLess(equal_error_rate((x for x in labels), (x for x in scores)), 0.1)
        self.assertAlmostEqual(tpr_at_fpr((x for x in labels), (x for x in scores), 0.01), 1.0)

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
