import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile


SPEC = importlib.util.spec_from_file_location("collect_run_evidence", Path(__file__).resolve().parents[1] / "scripts/collect_run_evidence.py")
collector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collector)


class EvidenceCollectionTests(unittest.TestCase):
    def test_output_cannot_create_a_false_source_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            folder = root / "resume-bootstrap-r4"
            folder.mkdir(parents=True)
            output = folder / "status.json"
            with self.assertRaisesRegex(ValueError, "outside the source root"):
                collector.collect(root, output, "20261209-ms-03", "r4")
            self.assertFalse(output.exists())

    def test_preserves_raw_bytes_excludes_private_inputs_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            folder = root / "expanded-20261209-ms-03-r4/defaker300"
            folder.mkdir(parents=True)
            original = b'{"sample_id":"fixture", "score_fake":0.25}\r\n'
            path = folder / "defakerone2.jsonl"
            path.write_bytes(original)
            (root / "film-tail-library.ready.json").write_text('{"private_transfer":"must-never-be-collected"}')
            (root / "unlisted-video.mp4").write_bytes(b"not evidence")
            output = Path(temporary) / "evidence.zip"
            record = collector.collect(root, output, "20261209-ms-03", "r4")
            self.assertEqual(record["n_included"], 1)
            self.assertEqual(path.read_bytes(), original)
            with zipfile.ZipFile(output) as archive:
                self.assertEqual(archive.read("expanded-20261209-ms-03-r4/defaker300/defakerone2.jsonl"), original)
                self.assertEqual(len(archive.namelist()), 2)
                self.assertTrue(json.loads(archive.read("COLLECTION.json"))["snapshot_only"])
            before = output.read_bytes()
            with self.assertRaises(FileExistsError):
                collector.collect(root, output, "20261209-ms-03", "r4")
            self.assertEqual(output.read_bytes(), before)

    def test_rejects_linked_files_and_sensitive_content_in_allowlisted_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            folder = root / "resume-bootstrap-r4"
            folder.mkdir(parents=True)
            outside = Path(temporary) / "outside.json"
            outside.write_text('{"unrelated":"data"}')
            (folder / "status.json").symlink_to(outside)
            (folder / "events.jsonl").write_text('{"url":"https://example.invalid/file?sig=private"}\n')
            (root / "expanded-20261209-ms-03-r4").symlink_to(Path(temporary), target_is_directory=True)
            output = Path(temporary) / "evidence.zip"
            result = collector.collect(root, output, "20261209-ms-03", "r4")
            self.assertEqual(result["n_included"], 0)
            self.assertGreaterEqual(result["n_excluded"], 3)
            with zipfile.ZipFile(output) as archive:
                self.assertEqual(archive.namelist(), ["COLLECTION.json"])
                self.assertNotIn(b"sig=private", archive.read("COLLECTION.json"))


if __name__ == "__main__":
    unittest.main()
