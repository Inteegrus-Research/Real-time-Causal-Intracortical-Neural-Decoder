import unittest

try:
    import torch  # noqa: F401

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TestModels(unittest.TestCase):
    def test_tcn_v1_shape_and_parameter_count(self):
        import torch

        from neural_decoder.models import TCNDecoder, count_params, receptive_field

        model = TCNDecoder(21).eval()
        x = torch.randn(2, 64, 21)
        with torch.inference_mode():
            y = model(x)
        self.assertEqual(tuple(y.shape), (2, 2))
        self.assertEqual(count_params(model), 76066)
        self.assertEqual(receptive_field((32, 64, 64, 64)), 61)

    def test_all_neural_models_produce_batch_output(self):
        import torch

        from neural_decoder.models import build_model

        x = torch.randn(2, 64, 21)
        for name in ["MLP", "GRU", "LSTM", "TCN-Small", "TCN-V1", "Causal Transformer", "TCN-Attention"]:
            model = build_model(name, 21).eval()
            with torch.inference_mode():
                y = model(x)
            self.assertEqual(tuple(y.shape), (2, 2), name)

    def test_tcn_is_causal(self):
        import torch

        from neural_decoder.models import TCNDecoder

        torch.manual_seed(0)
        model = TCNDecoder(4).eval()
        x1 = torch.randn(1, 16, 4)
        x2 = x1.clone()
        # Change only future bins after index 7.
        x2[:, 8:, :] = x2[:, 8:, :] + 100.0
        with torch.inference_mode():
            z1 = model.tcn(x1.transpose(1, 2))
            z2 = model.tcn(x2.transpose(1, 2))
        # Outputs up to index 7 must not depend on future bins.
        self.assertTrue(torch.allclose(z1[:, :, :8], z2[:, :, :8]))


if __name__ == "__main__":
    unittest.main()
