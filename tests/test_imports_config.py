import json
import tempfile
import unittest
from pathlib import Path

from neural_decoder.config import DEFAULT_CONFIG_PATH, load_config, resolve_path


class TestImportsAndConfig(unittest.TestCase):
    def test_core_modules_import_without_torch(self):
        import neural_decoder  # noqa: F401
        import neural_decoder.analysis.statistics  # noqa: F401
        import neural_decoder.data.nwb  # noqa: F401
        import neural_decoder.datasets.phase2  # noqa: F401
        import neural_decoder.deployment.contract  # noqa: F401
        import neural_decoder.evaluation.metrics  # noqa: F401
        import neural_decoder.preprocessing.signals  # noqa: F401
        import neural_decoder.streaming.protocol  # noqa: F401
        import neural_decoder.utils.manifest  # noqa: F401

    def test_defaults_load(self):
        cfg = load_config()
        self.assertEqual(cfg["dataset"]["dandiset_id"], "000404")
        self.assertEqual(cfg["phase2"]["window_bins"], 64)
        self.assertEqual(cfg["phase3_4"]["evaluation_protocol"], "phase3_4_final_v3_integrity_controls")
        self.assertEqual(cfg["phase5"]["context_bins"], [16, 32, 64])

    def test_merge_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "override.json"
            p.write_text(json.dumps({"phase2": {"window_bins": 32}}))
            cfg = load_config(p)
            self.assertEqual(cfg["phase2"]["window_bins"], 32)
            self.assertEqual(cfg["phase2"]["target_rate_hz"], 50.0)

    def test_resolve_path(self):
        self.assertEqual(resolve_path("a/b", "/tmp/base"), Path("/tmp/base/a/b"))
        self.assertEqual(resolve_path("/abs/path"), Path("/abs/path"))

    def test_default_config_exists(self):
        self.assertTrue(DEFAULT_CONFIG_PATH.is_file())


if __name__ == "__main__":
    unittest.main()
