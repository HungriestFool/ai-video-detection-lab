import hashlib
import io
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage_selected_data_fast as fast


def fixture():
    content = b"verified-video-bytes\x00" * 8192
    member = "train/real/fixture.mp4"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(member, content)
    raw = buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        i = z.getinfo(member)
        row = {"sample_id": "fixture", "dataset": "genbuster-mini", "archive_member": member,
               "size_bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(), "zip_crc32": f"{i.CRC:08x}",
               "zip_info": {k: getattr(i, k) for k in ("header_offset", "compress_size", "compress_type", "flag_bits")}}
    return row, raw, content


class FastStageTests(unittest.TestCase):
    def test_single_exact_range_and_integrity(self):
        row, raw, content = fixture()
        start, end = fast.combined_range(row)
        body = raw + b"\0" * (end - start + 1 - len(raw))
        class Response:
            status = 206
            headers = {"Content-Range": f"bytes {start}-{end}/{fast.expanded.d.SPECS[row['dataset']]['size']}"}
            def __enter__(self): return self
            def __exit__(self, *_): return False
            def read(self, limit): return body[:limit]
        with patch.object(fast.urllib.request, "urlopen", return_value=Response()) as opened:
            data, sha, nbytes, attempts = fast.fetch_member(row, "https://huggingface.co", 5, time.monotonic() + 10)
        self.assertEqual(opened.call_count, 1)
        self.assertEqual(opened.call_args.args[0].get_header("Range"), f"bytes={start}-{end}")
        self.assertEqual(data, content)
        self.assertEqual(sha, row["sha256"])
        self.assertEqual(nbytes, len(body))
        self.assertEqual(attempts, 1)

    def test_ignored_range_never_reads_full_archive(self):
        row, _, _ = fixture()
        class Response:
            status = 200
            headers = {}
            def __enter__(self): return self
            def __exit__(self, *_): return False
            def read(self, _): raise AssertionError("Must not read a server-ignored full ZIP")
        with patch.object(fast.urllib.request, "urlopen", return_value=Response()):
            with self.assertRaisesRegex(ValueError, "exact combined Range"):
                fast.fetch_member(row, "https://huggingface.co", 5, time.monotonic() + 10)

    def test_safe_publish_reuse_and_existing_partial_untouched(self):
        row, _, content = fixture()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "nas"; scratch = Path(td) / "ssd"; scratch.mkdir()
            final = root / "datasets" / row["dataset"] / row["archive_member"]
            final.parent.mkdir(parents=True)
            running_partial = final.with_name(final.name + ".expanded.part")
            running_partial.write_bytes(b"active-original-downloader")
            with patch.object(fast, "fetch_member", return_value=(content, row["sha256"], len(content), 1)):
                result = fast.stage_one(row, root, scratch, "https://huggingface.co", 5, time.monotonic() + 10)
            self.assertEqual(result["state"], "published_atomically")
            self.assertEqual(final.read_bytes(), content)
            self.assertEqual(running_partial.read_bytes(), b"active-original-downloader")
            self.assertFalse(list(final.parent.glob("*.fast-stage-*.part")))
            with patch.object(fast, "fetch_member", side_effect=AssertionError("Existing verified file must not redownload")):
                reused = fast.stage_one(row, root, scratch, "https://huggingface.co", 5, time.monotonic() + 10)
            self.assertEqual(reused["state"], "existing_verified")
            final.unlink()
            wrong = Path(td) / "wrong.mp4"; wrong.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                fast.publish_verified(wrong, final, row, row["sha256"])
            self.assertFalse(final.exists())


if __name__ == "__main__":
    unittest.main()
