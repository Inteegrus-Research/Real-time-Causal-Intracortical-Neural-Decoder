import unittest

import numpy as np
import pandas as pd

from neural_decoder.evaluation.metrics import (
    PredictionIntegrityError,
    corr_safe,
    inv_y,
    metrics,
    physical_metrics,
    prediction_integrity,
    safe_r,
    temporal_metrics,
    validate_xy,
)


class TestMetrics(unittest.TestCase):
    def test_safe_r_constant_prediction_returns_zero(self):
        y = np.arange(10, dtype=float)
        p = np.zeros(10)
        self.assertEqual(safe_r(y, p), 0.0)
        self.assertTrue(np.isnan(corr_safe(y, p)))

    def test_prediction_integrity_detects_exact_copy(self):
        y = np.arange(12, dtype=float).reshape(6, 2)
        res = prediction_integrity(y, y.copy())
        self.assertTrue(res["prediction_exact_match"])
        res2 = prediction_integrity(y, y + 1.0)
        self.assertFalse(res2["prediction_exact_match"])
        self.assertAlmostEqual(res2["prediction_max_abs_diff"], 1.0)

    def test_validate_xy_rejects_bad_shape_and_nonfinite(self):
        with self.assertRaises(PredictionIntegrityError):
            validate_xy(np.zeros((3, 2)), np.zeros((3, 3)))
        y = np.zeros((3, 2))
        y[0, 0] = np.nan
        with self.assertRaises(PredictionIntegrityError):
            validate_xy(y, np.zeros((3, 2)))

    def test_metrics_keys_and_inverse(self):
        rng = np.random.default_rng(0)
        y = rng.normal(size=(20, 2))
        p = y + 0.1 * rng.normal(size=(20, 2))
        m = metrics(y, p, "norm")
        self.assertIn("norm_r_mean", m)
        self.assertIn("norm_vector_rmse", m)
        self.assertGreater(m["norm_r_mean"], 0.8)
        mu = np.array([1.0, -1.0])
        sigma = np.array([2.0, 0.5])
        norm = (y - mu) / sigma
        np.testing.assert_allclose(inv_y(norm, mu, sigma), y)

    def test_physical_metrics(self):
        rng = np.random.default_rng(1)
        y = rng.normal(size=(30, 2))
        p = y * 0.5
        out = physical_metrics(y, p)
        self.assertEqual(out["n_test"], 30)
        self.assertIn("r_mean", out)
        self.assertIn("direction_cosine_mean", out)
        self.assertFalse(out["prediction_target_exact_match"])

    def test_temporal_metrics_no_cross_trial(self):
        y = np.zeros((8, 2), dtype=float)
        p = np.zeros((8, 2), dtype=float)
        y[:, 0] = np.arange(8)
        p[:, 0] = np.arange(8)
        meta = pd.DataFrame(
            {"trial_id": [0, 0, 0, 0, 1, 1, 1, 1], "sample_index": list(range(8))}
        )
        out = temporal_metrics(y, p, meta)
        self.assertEqual(out["temporal_trial_groups"], 2)
        # Cross-trial jump from 3 to 4 must not appear in within-trial diffs.
        self.assertAlmostEqual(out["true_tv_per_step"], 1.0)


if __name__ == "__main__":
    unittest.main()
