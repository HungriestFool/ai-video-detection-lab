"""Regression checks for provider entrypoint retries and durable failure records."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
import zipfile


LAUNCHER = Path(__file__).resolve().parents[1] / "scripts/launch_bundle.sh"


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="aiv-launch-test-")
        self.root = Path(self.temporary.name)
        # The local test runner cannot write /mnt. Change only the allowed
        # filesystem prefix in a private copy; reservation, extraction, traps,
        # real shell execution and persisted outcomes remain the deployed code.
        source = LAUNCHER.read_text()
        self.assertEqual(source.count('"${project_storage}" != /mnt/*'), 1)
        self.launcher = self.root / "launcher.sh"
        self.launcher.write_text(source.replace('"${project_storage}" != /mnt/*',
                                  '"${project_storage}" != ' + shlex.quote(str(self.root)) + '/*'))
        self.storage = self.root / "persistent"
        self.storage.mkdir()
        self.bundle = self.root / "source.zip"
        with zipfile.ZipFile(self.bundle, "w") as archive:
            archive.writestr("scripts/cloud_job.sh", "#!/bin/bash\n"
                             'mkdir -p "$AIV_PERSIST_ROOT"\n'
                             'printf x >> "$AIV_PERSIST_ROOT/executions"\nexit 7\n')
        self.digest = hashlib.sha256(self.bundle.read_bytes()).hexdigest()

    def tearDown(self):
        self.temporary.cleanup()

    def run_launcher(self, identity, digest=None):
        environment = dict(os.environ, AIV_SUBMISSION_ID=identity)
        return subprocess.run(["bash", str(self.launcher), str(self.bundle),
                               digest or self.digest, str(self.storage)],
                              env=environment, capture_output=True, text=True, timeout=15)

    def test_provider_retry_does_not_repeat_failed_job(self):
        first = self.run_launcher("same-submission")
        self.assertEqual(first.returncode, 7, first.stdout + first.stderr)
        receipt = json.loads((self.storage / "bootstrap-result.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["exit_code"], 7)
        repeated = self.run_launcher("same-submission")
        self.assertEqual(repeated.returncode, 0, repeated.stdout + repeated.stderr)
        self.assertIn("skipping duplicate execution", repeated.stdout)
        self.assertEqual((self.storage / "artifacts/executions").read_text(), "x")
        self.assertEqual(json.loads((self.storage / "bootstrap-result.json").read_text()), receipt)

    def test_bundle_failure_replaces_stale_top_level_outcome(self):
        (self.storage / "bootstrap-result.json").write_text('{"status":"complete","exit_code":0}')
        result = self.run_launcher("bad-bundle", "0" * 64)
        self.assertNotEqual(result.returncode, 0)
        receipt = json.loads((self.storage / "bootstrap-result.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["submission_id"], "bad-bundle")
        self.assertFalse((self.storage / "artifacts/executions").exists())


if __name__ == "__main__":
    unittest.main()
