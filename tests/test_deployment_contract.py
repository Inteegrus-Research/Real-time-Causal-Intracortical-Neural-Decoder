import unittest
from pathlib import Path

import numpy as np

from neural_decoder.deployment.contract import (
    N_CHANNELS,
    WINDOW_BINS,
    denormalize_velocity,
    load_stats,
    normalize_scaled_counts,
    reconstruct_scaled_counts,
    verify_golden,
)

ROOT = Path(__file__).resolve().parents[1]


class TestDeploymentContract(unittest.TestCase):
    def test_stats_shapes(self):
        stats = load_stats(ROOT / "deployment" / "normalization")
        self.assertEqual(stats["neural_mu"].shape, (N_CHANNELS,))
        self.assertEqual(stats["neural_sigma"].shape, (N_CHANNELS,))
        self.assertEqual(stats["velocity_mu"].shape, (2,))
        self.assertEqual(stats["velocity_sigma"].shape, (2,))
        self.assertTrue(np.all(stats["neural_sigma"] > 0))
        self.assertTrue(np.all(stats["velocity_sigma"] > 0))

    def test_golden_normalization_and_denormalization(self):
        result = verify_golden(
            ROOT / "deployment" / "golden",
            ROOT / "deployment" / "normalization",
        )
        self.assertLess(result["input_normalization_max_abs_error"], 1e-5)
        self.assertLess(result["output_denormalization_max_abs_error"], 1e-5)
        self.assertEqual(result["golden_shapes"]["input_counts"], [64, 21])
        self.assertEqual(result["golden_shapes"]["output_physical"], [1, 2])
        # Historical golden inputs are scaled counts, not raw integer counts.
        self.assertLess(result["input_scaled_count_max"], 1.0)
        self.assertGreater(result["input_scaled_count_max"], 0.0)

    def test_round_trip_numeric(self):
        stats = load_stats(ROOT / "deployment" / "normalization")
        x = np.linspace(0.0, 0.01, 64 * 21, dtype=np.float32).reshape(64, 21)
        norm = normalize_scaled_counts(x, stats["neural_mu"], stats["neural_sigma"])
        back = reconstruct_scaled_counts(norm, stats["neural_mu"], stats["neural_sigma"])
        np.testing.assert_allclose(back, x, rtol=1e-5, atol=1e-7)

    def test_denormalize_velocity_shape(self):
        stats = load_stats(ROOT / "deployment" / "normalization")
        pred = np.zeros((1, 2), dtype=np.float32)
        out = denormalize_velocity(pred, stats["velocity_mu"], stats["velocity_sigma"])
        np.testing.assert_allclose(out, stats["velocity_mu"].reshape(1, 2))


if __name__ == "__main__":
    unittest.main()
