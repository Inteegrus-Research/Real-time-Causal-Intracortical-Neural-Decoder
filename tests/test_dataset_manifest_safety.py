import json
import tempfile
import unittest
from pathlib import Path

from neural_decoder.config import load_config
from neural_decoder.datasets.phase2 import (
    REQUIRED_ARTIFACTS,
    artifact_set_complete,
    discover_sessions,
)
from neural_decoder.utils.io import sha256_file
from neural_decoder.utils.manifest import build_manifest, verify_manifest

ROOT = Path(__file__).resolve().parents[1]


class TestDatasetAndManifest(unittest.TestCase):
    def test_artifact_set_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "monk_j" / "ses-test"
            session.mkdir(parents=True)
            self.assertFalse(artifact_set_complete(session))
            for name in REQUIRED_ARTIFACTS:
                (session / name).write_bytes(b"x")
            self.assertTrue(artifact_set_complete(session))

    def test_discover_sessions_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "artifacts"
            for subject, sess in [("monk_j", "s2"), ("monk_g", "s1")]:
                d = root / subject / sess
                d.mkdir(parents=True)
                for name in REQUIRED_ARTIFACTS:
                    (d / name).write_bytes(b"x")
            found = discover_sessions(root)
            self.assertEqual([(r["subject"], r["session"]) for r in found], [("monk_g", "s1"), ("monk_j", "s2")])

    def test_manifest_build_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("hello")
            manifest = build_manifest(root)
            self.assertEqual(len(manifest["files"]), 1)
            self.assertEqual(manifest["files"][0]["sha256"], sha256_file(root / "a.txt"))
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(verify_manifest(path, root), [])
            (root / "a.txt").write_text("changed")
            self.assertTrue(verify_manifest(path, root))

    def test_tracked_manifest_exists_without_errors(self):
        manifest = ROOT / "results" / "manifests" / "artifacts.json"
        if not manifest.exists():
            self.skipTest("artifact manifest not yet built")
        errors = verify_manifest(manifest, ROOT)
        self.assertEqual(errors, [])

    def test_config_paths_are_relative(self):
        cfg = load_config()
        for key in ["raw_root", "processed_root", "artifact_root", "report_root"]:
            p = Path(cfg["dataset"][key])
            self.assertFalse(p.is_absolute(), (key, p))


class TestRepositorySafety(unittest.TestCase):
    def test_core_files_present(self):
        for rel in [
            "README.md",
            "LICENSE",
            "CITATION.cff",
            "pyproject.toml",
            "configs/project_defaults.json",
            "docs/limitations.md",
            "audit/INITIAL_PROJECT_AUDIT.md",
            "notebooks/README.md",
            "results/manifests/README.md",
        ]:
            self.assertTrue((ROOT / rel).is_file(), rel)

    def test_no_personal_or_kaggle_paths_in_package(self):
        forbidden = ["/kaggle/", "/home/", "keerthikumar", "C:\\Users\\"]
        for p in (ROOT / "src").rglob("*.py"):
            text = p.read_text()
            for token in forbidden:
                self.assertNotIn(token, text, f"{token} in {p}")
        for p in (ROOT / "scripts").glob("*.py"):
            # Copied historical scripts may mention relative names, but should
            # not hard-code personal or Kaggle roots.
            text = p.read_text()
            for token in forbidden:
                self.assertNotIn(token, text, f"{token} in {p}")

    def test_historical_cmake_defect_preserved_and_correction_separate(self):
        bad = ROOT / "experiments" / "phase8" / "historical_cpp_CMakeLists.txt"
        good = ROOT / "deployment" / "cpp" / "CMakeLists.txt"
        self.assertIn("chmod +x", bad.read_text())
        self.assertNotIn("chmod +x", good.read_text())
        self.assertIn("onnxruntime::onnxruntime", good.read_text())

    def test_no_credentials_in_repository(self):
        tokens = ["BEGIN PRIVATE KEY", "ghp_", "AKIA"]
        for p in ROOT.rglob("*"):
            if not p.is_file():
                continue
            if "tests" in p.parts or ".git" in p.parts:
                continue
            if p.suffix.lower() in {".bin", ".npy", ".pt", ".onnx", ".pdf", ".png", ".ipynb"}:
                continue
            try:
                text = p.read_text()
            except Exception:
                continue
            for token in tokens:
                self.assertNotIn(token, text, f"{token} in {p}")


if __name__ == "__main__":
    unittest.main()
