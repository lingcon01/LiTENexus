"""Check repository entry points without loading model weights."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "run_litenexus.py"


class CommandLineTests(unittest.TestCase):
    def test_list_from_another_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run([sys.executable, CLI, "list"], cwd=temp, capture_output=True,
                                    text=True, check=True)
            self.assertEqual([s.split()[0] for s in result.stdout.splitlines()[1:]],
                             ["micro", "admet", "clip", "molcraft", "lamgen"])
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_module_help_and_interpreter_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            fake = Path(temp) / "python"
            fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            fake.chmod(0o755)
            for task in ("admet", "lamgen"):
                with self.subTest(task=task):
                    env = {**os.environ, "PYTHON_BIN": str(fake) if task == "admet" else "/missing",
                           "LAMGEN_PYTHON_BIN": str(fake) if task == "lamgen" else "/missing",
                           "OUTPUT_ROOT": str(Path(temp) / "output")}
                    result = subprocess.run([sys.executable, CLI, "run", task, "--help"],
                                            env=env, cwd=temp, capture_output=True, text=True, check=True)
                    self.assertEqual(result.stdout.splitlines(), ["-u", str(ROOT / f"scripts/infer_{task}.py"), "--help"])
                    self.assertFalse((Path(temp) / "output").exists())

    def test_check_fails_without_selected_interpreter(self):
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run([sys.executable, CLI, "check", "micro"], cwd=temp,
                                    env={**os.environ, "PYTHON_BIN": "/missing"},
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("PYTHON_BIN", result.stderr)


if __name__ == "__main__":
    unittest.main()
