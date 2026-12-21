import unittest

import numpy as np
import pandas as pd

from neural_decoder.preprocessing.signals import (
    calculate_session_stats,
    create_trial_windows,
    map_trials_to_grid,
    normalize_session,
    position_to_velocity,
    rebin_spike_counts,
    split_trials,
)


class TestPreprocessing(unittest.TestCase):
    def test_rebin_historical_and_corrected_scaling(self):
        rate = 100.0
        n_native = 100
        native_t = np.arange(n_native, dtype=np.float64) / rate
        counts = np.ones((n_native, 2), dtype=np.float32)
        target_t = np.arange(0, 0.9, 0.02, dtype=np.float64)
        hist = rebin_spike_counts(counts, native_t, rate, target_t, 0.02, True)
        corr = rebin_spike_counts(counts, native_t, rate, target_t, 0.02, False)
        self.assertEqual(hist.shape, (len(target_t), 2))
        self.assertTrue(np.all(hist >= 0))
        # One target bin of 0.02 s contains two native bins of 0.01 s.
        self.assertAlmostEqual(float(hist[1, 0]), 0.02, places=4)
        self.assertAlmostEqual(float(corr[1, 0]), 2.0, places=2)
        self.assertAlmostEqual(float(corr[1, 0] / hist[1, 0]), rate, places=1)

    def test_position_to_velocity(self):
        pos = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 6.0]], dtype=np.float32)
        vel = position_to_velocity(pos, dt=0.5)
        np.testing.assert_allclose(vel[1], [2.0, 4.0], rtol=1e-5)
        np.testing.assert_allclose(vel[2], [4.0, 8.0], rtol=1e-5)
        np.testing.assert_allclose(vel[0], vel[1])

    def test_trial_split_is_disjoint_and_deterministic(self):
        trial_map = pd.DataFrame({"trial_id": np.arange(20)})
        a = split_trials(trial_map, seed=42)
        b = split_trials(trial_map, seed=42)
        self.assertEqual(a, b)
        train, val, test = a
        self.assertFalse(train & val)
        self.assertFalse(train & test)
        self.assertFalse(val & test)
        self.assertEqual(len(train) + len(val) + len(test), 20)

    def test_map_trials_drops_short_trials(self):
        timestamps = np.arange(0, 10, 1.0)
        trials = pd.DataFrame(
            {
                "start_time": [0.0, 0.0],
                "stop_time": [1.0, 8.0],
            }
        )
        mapped = map_trials_to_grid(timestamps, trials, window_bins=4)
        self.assertEqual(len(mapped), 1)
        self.assertEqual(int(mapped.iloc[0]["trial_id"]), 1)
        self.assertEqual(int(mapped.iloc[0]["n_samples"]), 9)

    def test_windows_are_causal_and_trial_safe(self):
        session = {
            "subject": "s",
            "session": "x",
            "timestamps": np.arange(100, dtype=float) * 0.02,
            "neural_normalized": np.arange(100 * 2, dtype=np.float32).reshape(100, 2),
            "velocity_normalized": np.arange(100 * 2, dtype=np.float32).reshape(100, 2),
            "trial_map": pd.DataFrame(
                [{"trial_id": 0, "start_idx": 10, "stop_idx": 35}]
            ),
        }
        X, Y, meta = create_trial_windows(session, {0}, window_bins=4)
        self.assertEqual(X.shape, (35 - 10 - 4 + 1 + 1, 4, 2))
        self.assertEqual(Y.shape, (X.shape[0], 2))
        self.assertEqual(len(meta), X.shape[0])
        # First window covers samples 10..13 and target is sample 13.
        np.testing.assert_allclose(X[0], session["neural_normalized"][10:14])
        np.testing.assert_allclose(Y[0], session["velocity_normalized"][13])
        # No window contains data outside the trial range.
        self.assertTrue(np.all(meta["sample_index"] >= 13))
        self.assertTrue(np.all(meta["sample_index"] <= 35))

    def test_train_only_stats_and_normalization(self):
        session = {
            "trial_map": pd.DataFrame(
                [{"trial_id": 0, "start_idx": 0, "stop_idx": 3}, {"trial_id": 1, "start_idx": 4, "stop_idx": 7}]
            ),
            "spike_sqrt": np.arange(16, dtype=np.float32).reshape(8, 2),
            "velocity": np.arange(16, dtype=np.float32).reshape(8, 2),
        }
        stats = calculate_session_stats(session, {0})
        mu, sigma, vmu, vsigma = stats
        np.testing.assert_allclose(mu, session["spike_sqrt"][:4].mean(axis=0))
        np.testing.assert_allclose(sigma, session["spike_sqrt"][:4].std(axis=0))
        normalize_session(session, stats)
        self.assertIn("neural_normalized", session)
        self.assertIn("velocity_normalized", session)
        self.assertTrue(np.all(np.isfinite(session["neural_normalized"])))


if __name__ == "__main__":
    unittest.main()
