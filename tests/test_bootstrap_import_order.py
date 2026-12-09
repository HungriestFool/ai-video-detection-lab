"""Regression for the observed pip -> Triton -> setuptools import conflict."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ProbeImportOrderTest(unittest.TestCase):
    def test_stdlib_fallback_requires_the_observed_python311_error(self):
        script = Path(__file__).resolve().parents[1] / "scripts/bootstrap_expanded_resume.py"
        spec = importlib.util.spec_from_file_location("cold_bootstrap_fallback", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        attempt = {"probe": {"python_version": "3.11.13", "error_type": "AssertionError"},
                   "diagnostic_tail": "_distutils_hack AssertionError: /base/lib/python3.11/distutils/core.py"}
        self.assertTrue(module.known_python311_distutils_failure(attempt))
        attempt["probe"]["error_type"] = "RuntimeError"
        self.assertFalse(module.known_python311_distutils_failure(attempt))
        attempt["probe"].update(error_type="AssertionError", python_version="3.12.0")
        self.assertFalse(module.known_python311_distutils_failure(attempt))

    def test_pip_is_discovered_without_import_before_torch(self):
        script = Path(__file__).resolve().parents[1] / "scripts/bootstrap_expanded_resume.py"
        spec = importlib.util.spec_from_file_location("cold_bootstrap", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pip.py").write_text("raise AssertionError('pip API must not be imported in GPU probe')\n")
            (root / "torch.py").write_text('''
import sys
assert 'pip' not in sys.modules, 'pip imported before Torch'
__version__ = '2.6.0+cu124'
bfloat16 = object()
class Tensor:
    def __matmul__(self, other): return self
    def __eq__(self, other): return self
    def all(self): return True
def ones(*args, **kwargs): return Tensor()
class cuda:
    @staticmethod
    def is_available(): return True
    @staticmethod
    def is_bf16_supported(): return True
    @staticmethod
    def get_device_name(i): return 'regression fixture, not a GPU result'
class version:
    cuda = '12.4'
''')
            (root / "torchvision.py").write_text("__version__ = '0.21.0+cu124'\n")
            result = subprocess.run([sys.executable, "-c", module.IMAGE_PYTHON_PROBE],
                                    env={**os.environ, "PYTHONPATH": str(root)},
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            record = json.loads(result.stdout)
            self.assertTrue(record["pip_available_without_import"])
            self.assertEqual(record["state"], "passed")


if __name__ == "__main__":
    unittest.main()
