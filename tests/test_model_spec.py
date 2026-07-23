import unittest

from tiny_vad.model_spec import estimate_parameters, estimate_receptive_field_ms, normalize_model_config


class ModelSpecTest(unittest.TestCase):
    def test_a100_10_20h_model_is_efficient(self):
        config = {
            "n_mfcc": 64,
            "stem_channels": 128,
            "block_channels": 96,
            "blocks": [
                {"kernel": 11, "repeats": 2, "dilation": 1},
                {"kernel": 13, "repeats": 2, "dilation": 1},
                {"kernel": 15, "repeats": 2, "dilation": 1},
                {"kernel": 17, "repeats": 2, "dilation": 1},
            ],
            "head_channels": 128,
            "head_kernel": 29,
            "head_dilation": 2,
        }
        self.assertLess(estimate_parameters(config), 180_000)
        self.assertGreaterEqual(estimate_receptive_field_ms(config), 1700)

    def test_budget_model_is_still_small(self):
        config = {
            "n_mfcc": 64,
            "stem_channels": 128,
            "block_channels": 128,
            "blocks": [
                {"kernel": 11, "repeats": 2, "dilation": 1},
                {"kernel": 13, "repeats": 2, "dilation": 1},
                {"kernel": 15, "repeats": 2, "dilation": 1},
                {"kernel": 17, "repeats": 2, "dilation": 1},
                {"kernel": 21, "repeats": 2, "dilation": 1},
            ],
            "head_channels": 128,
            "head_kernel": 29,
            "head_dilation": 2,
        }
        self.assertLess(estimate_parameters(config), 300_000)
        self.assertGreater(estimate_receptive_field_ms(config), 1500)

    def test_legacy_channels_config_normalizes(self):
        config = normalize_model_config({"n_mfcc": 64, "channels": 64})
        self.assertEqual(config["block_channels"], 64)
        self.assertEqual(len(config["blocks"]), 3)


if __name__ == "__main__":
    unittest.main()
