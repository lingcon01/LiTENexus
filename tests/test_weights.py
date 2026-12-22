"""Network-free regression tests for checkpoint selection and integrity checks."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from litenexus import weights


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.files = json.loads((ROOT / "checkpoints/manifest.json").read_text())["files"]

    def test_manifest(self):
        names = weights.select_files("all", [], self.files)
        self.assertEqual(len(names), 19)
        self.assertEqual(len(set(Path(n).name for n in names)), len(names))
        for name in names:
            self.assertRegex(self.files[name]["sha256"], "^[0-9a-f]{64}$")
            self.assertGreater(self.files[name]["size"], 0)

    def test_task_subsets(self):
        def choose(task, *args):
            return weights.select_files(task, list(args), self.files)
        self.assertEqual(choose("lamgen"), ["lamgen/dual_target_ckpt"])
        self.assertEqual(choose("lamgen", "--mode=single"), ["lamgen/single_target_ckpt"])
        self.assertEqual(choose("lamgen", "--mode", "triple"), ["lamgen/triple_target_ckpt"])
        self.assertEqual(len(weights.select_files("lamgen", [], self.files, prefetch=True)), 3)
        groups = json.loads((ROOT / "configs/admet/tasks.json").read_text())
        self.assertEqual(set(choose("admet")), {f"admet/{g}.pt" for g in groups})
        self.assertEqual(choose("admet", "--task_class=pcp_reg"), ["admet/pcp_reg.pt"])
        self.assertEqual(len(choose("clip")), 6)
        self.assertEqual(choose("clip", "--encoder", "my-encoder"), ["clip/checkpoint_avg_31_40.pt"])
        with patch.dict(os.environ, {"ADMET_CKPT_DIR": ""}):
            self.assertEqual(choose("molcraft"), ["admet/absorption_cla.pt", "admet/absorption_reg.pt"])
            self.assertEqual(choose("molcraft", "--config", str(ROOT / "configs/molcraft/PCNA.json")),
                             ["admet/metabolism_cla.pt"])
            self.assertEqual(choose("molcraft", "rerank"), [])

    def test_custom_weights_do_not_fetch_defaults(self):
        for task, options in [
            ("micro", ["--ckpt_path", "local.pt"]), ("admet", ["--ckpt_dir=local"]),
            ("lamgen", ["--checkpoint", "local.pt"]), ("molcraft", ["--ckpt-dir", "local"]),
            ("clip", ["--checkpoint=local.pt", "--encoder", "local"]),
        ]:
            with self.subTest(task=task):
                self.assertEqual(weights.select_files(task, options, self.files), [])


class FetchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dest = self.root / "micro/LiTEN_DIPOLE.pt"
        spec = {"size": 4, "sha256": hashlib.sha256(b"test").hexdigest()}
        manifest = {"release": "weights-v1", "files": {"micro/LiTEN_DIPOLE.pt": spec}}
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        for mock in (patch.object(weights, "CHECKPOINTS", self.root),
                     patch.dict(os.environ, {"LITENEXUS_OFFLINE": "0"}),
                     patch.object(weights.time, "sleep")):
            mock.start()
            self.addCleanup(mock.stop)

    def test_fetch_once_then_offline(self):
        with patch.object(weights, "urlopen", return_value=io.BytesIO(b"test")) as fetch:
            weights.prepare("micro")
            os.environ["LITENEXUS_OFFLINE"] = "1"
            weights.prepare("micro")
            fetch.assert_called_once()
            self.assertEqual(self.dest.read_bytes(), b"test")

    def test_truncated_and_invalid_bytes_never_published(self):
        with patch.object(weights, "urlopen", side_effect=[io.BytesIO(b"x"), io.BytesIO(b"oops"),
                                                         io.BytesIO(b"oops")]):
            with self.assertRaises(RuntimeError):
                weights.prepare("micro")
        self.assertEqual(list(self.dest.parent.iterdir()), [])

    def test_preserve_local_file_and_honor_offline(self):
        with patch.object(weights, "urlopen") as fetch:
            os.environ["LITENEXUS_OFFLINE"] = "1"
            with self.assertRaises(FileNotFoundError):
                weights.prepare("micro")
            self.dest.parent.mkdir()
            self.dest.write_bytes(b"mine")
            os.environ["LITENEXUS_OFFLINE"] = "0"
            with self.assertRaises(ValueError):
                weights.prepare("micro")
            self.assertEqual(self.dest.read_bytes(), b"mine")
            fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
