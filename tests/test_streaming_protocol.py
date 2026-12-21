import unittest

import numpy as np

from neural_decoder.streaming import protocol as p


class TestStreamingProtocol(unittest.TestCase):
    def test_neural_round_trip(self):
        counts = np.arange(21, dtype=np.float32)
        data = p.pack_neural(7, 123, 999, counts)
        seq, src, send_ns, out = p.unpack_neural(data)
        self.assertEqual((seq, src, send_ns), (7, 123, 999))
        np.testing.assert_allclose(out, counts)

    def test_seed_round_trip(self):
        window = np.arange(64 * 21, dtype=np.float32).reshape(64, 21)
        data = p.pack_seed(1, 2, 3, window)
        seq, src, send_ns, out = p.unpack_seed(data)
        self.assertEqual((seq, src, send_ns), (1, 2, 3))
        self.assertEqual(out.shape, (64, 21))
        np.testing.assert_allclose(out, window)

    def test_truth_pred_reset_done(self):
        truth = p.unpack_truth(p.pack_truth(1, 2, 3, 0.5, -0.5))
        self.assertEqual(truth[:3], (1, 2, 3))
        self.assertAlmostEqual(truth[3], 0.5)
        pred = p.unpack_pred(p.pack_pred(1, 2, 3, 4, 500.0, 900.0, 0.25, -0.25))
        self.assertEqual(pred[:4], (1, 2, 3, 4))
        self.assertAlmostEqual(pred[4], 500.0)
        self.assertAlmostEqual(pred[5], 900.0)
        self.assertTrue(p.is_reset(p.pack_reset()))
        self.assertTrue(p.is_done(p.pack_done()))

    def test_invalid_packet_raises(self):
        with self.assertRaises(ValueError):
            p.unpack_neural(b"BAD!" + b"\x00" * 30)
        with self.assertRaises(ValueError):
            p.unpack_seed(b"BAD!" + b"\x00" * 40)


if __name__ == "__main__":
    unittest.main()
