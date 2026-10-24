"""Unit checks for the bundled OpenMP runtime preload."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qwen_research.openmp import ensure_openmp_runtime


class OpenMpPreloadTests(unittest.TestCase):
    def test_windows_is_noop_success(self):
        with patch.object(sys, "platform", "win32"):
            self.assertTrue(ensure_openmp_runtime())

    def test_missing_everywhere_reports_false(self):
        with patch.object(sys, "platform", "linux"):
            with patch("ctypes.CDLL", side_effect=OSError("no libgomp")):
                with tempfile.TemporaryDirectory() as d:
                    self.assertFalse(ensure_openmp_runtime(Path(d)))

    def test_bundled_file_is_loaded_from_given_directory(self):
        loaded = {}
        with patch.object(sys, "platform", "linux"):
            def fake_cdll(path, mode=None):
                loaded["path"] = str(path)
                loaded["global"] = mode is not None
                return object()
            real_cdll = None
            import ctypes
            calls = {"n": 0}
            def cdll_wrapper(path, mode=None):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise OSError("system libgomp missing")
                return fake_cdll(path, mode)
            with patch.object(ctypes, "CDLL", side_effect=cdll_wrapper):
                with tempfile.TemporaryDirectory() as d:
                    Path(d, "libgomp.so.1").write_bytes(b"fake")
                    self.assertTrue(ensure_openmp_runtime(Path(d)))
        self.assertIn("libgomp.so.1", loaded["path"])
        self.assertTrue(loaded["global"])


if __name__ == "__main__":
    unittest.main()
