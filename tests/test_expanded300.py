"""Integrity and actual locked-selection checks; no network or GPU needed."""
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
import prepare_expanded300 as expanded


class Expanded300Tests(unittest.TestCase):
    def setUp(self):
        self.catalog, self.digest = expanded.load_catalog(PROJECT / "configs/expanded300.catalog.json")

    def test_real_catalog_balance_anchor_coverage_and_pairs(self):
        rows = self.catalog["rows"]
        self.assertEqual(len(rows), 300)
        self.assertEqual(len({r["sample_id"] for r in rows}), 300)
        self.assertEqual(len(self.catalog["anchor_sample_ids"]), 30)
        self.assertEqual(sum(bool(r.get("preserved_from_smoke30")) for r in rows), 30)
        for name in ("genbuster-mini", "vif-cot"):
            selected = [r for r in rows if r["dataset"] == name]
            self.assertEqual(sum(r["label"] == 0 for r in selected), 50)
            self.assertEqual(sum(r["label"] == 1 for r in selected), 50)
        vif = [r for r in rows if r["dataset"] == "vif-cot"]
        self.assertEqual(len({r["source_group"] for r in vif}), 50)
        film = [r for r in rows if r["dataset"] == "filmbench"]
        self.assertEqual({r["label"] for r in film}, {1})
        self.assertEqual(len({r["prompt_group"] for r in film}), 50)
        self.assertEqual(len({r["source_group"] for r in film}), 50)
        self.assertEqual(sum(r["generator"] == "Seedance 2.0" for r in film), 50)
        self.assertEqual(sum(r["generator"] == "Kling V3" for r in film), 50)
        self.assertEqual(len({r["sha256"] for r in film}), 100)
        expanded.validate_selection(rows, self.catalog["anchor_sample_ids"])

    def test_group_label_and_catalog_mutations_are_rejected(self):
        changed = copy.deepcopy(self.catalog["rows"])
        vif = [r for r in changed if r["dataset"] == "vif-cot"]
        vif[1]["source_group"] = vif[2]["source_group"]
        with self.assertRaisesRegex(ValueError, "ViF"):
            expanded.validate_selection(changed, self.catalog["anchor_sample_ids"])
        changed = copy.deepcopy(self.catalog["rows"])
        changed[0]["label"] = 1 - changed[0]["label"]
        with self.assertRaisesRegex(ValueError, "balance"):
            expanded.validate_selection(changed, self.catalog["anchor_sample_ids"])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "catalog.json"
            path.write_text(json.dumps(self.catalog) + " ")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                expanded.load_catalog(path, self.digest)

    def test_range_extraction_checks_full_member_crc_and_sha(self):
        content = b"actual full member content\x00" * 10000
        member = "train/real/test.mp4"
        for method in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", compression=method) as archive:
                archive.writestr(member, content)
            raw = buffer.getvalue()
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                info = archive.getinfo(member)
                row = {"sample_id": "integrity-test", "dataset": "genbuster-mini", "archive_member": member, "size_bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(), "zip_crc32": f"{info.CRC:08x}", "zip_info": {key: getattr(info, key) for key in ("header_offset", "compress_size", "compress_type", "flag_bits")}}
            with tempfile.TemporaryDirectory() as td, patch.object(expanded.d, "HTTPRangeFile", side_effect=lambda *_: io.BytesIO(raw)):
                target = Path(td) / "valid.mp4"
                expanded.extract_range(row, target, "https://hf-mirror.com")
                self.assertEqual(target.read_bytes(), content)
                bad_crc = copy.deepcopy(row)
                bad_crc.update(sha256=None, zip_crc32=f"{info.CRC ^ 1:08x}")
                with self.assertRaisesRegex(ValueError, "CRC32"):
                    expanded.extract_range(bad_crc, Path(td) / "bad-crc.mp4", "https://hf-mirror.com")
                self.assertFalse((Path(td) / "bad-crc.mp4").exists())
                bad_sha = copy.deepcopy(row)
                bad_sha["sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    expanded.extract_range(bad_sha, Path(td) / "bad-sha.mp4", "https://hf-mirror.com")


if __name__ == "__main__":
    unittest.main()
