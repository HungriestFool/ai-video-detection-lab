"""Checks for dataset errors that could invalidate results or write unsafe paths."""
import importlib.util
import hashlib
import io
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock
import zipfile

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_datasets.py"
SPEC = importlib.util.spec_from_file_location("prepare_datasets", SCRIPT)
data = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(data)


class DatasetManifestTests(unittest.TestCase):
    def test_download_resume_and_ignored_range_never_append_wrong_bytes(self):
        class Response(io.BytesIO):
            def __init__(self, body, status, headers):
                super().__init__(body)
                self.status, self.headers = status, headers

        payload = b"verified video bytes"
        digest = hashlib.sha256(payload).hexdigest()
        for status in (200, 206):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as folder:
                destination = Path(folder) / "video.mp4"
                partial = destination.with_name("video.mp4.part")
                partial.write_bytes(payload[:4])
                headers = {"Content-Range": f"bytes 4-{len(payload)-1}/{len(payload)}"} if status == 206 else {}
                response = Response(payload[4:] if status == 206 else payload, status, headers)
                with mock.patch.object(data.urllib.request, "urlopen", return_value=response) as opener:
                    data.download_file("https://example.invalid/video.mp4", destination, size=len(payload), sha256=digest)
                self.assertEqual(opener.call_args.args[0].get_header("Range"), "bytes=4-")
                self.assertEqual(destination.read_bytes(), payload)
                self.assertFalse(partial.exists())

    def test_archive_cannot_escape_or_write_through_symlinks(self):
        for name in ("../escaped.mp4", "/tmp/escaped", "dir/../../escaped", "C:/escaped", "dir\\escaped"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                data.safe_member(name)
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as elsewhere:
            Path(root, "link").symlink_to(elsewhere, target_is_directory=True)
            with self.assertRaises(ValueError):
                data.safe_target(root, "link/a.mp4")
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, "w") as archive:
                entry = zipfile.ZipInfo("target.mp4")
                entry.create_system = 3
                entry.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(entry, "../outside")
            with zipfile.ZipFile(io.BytesIO(stream.getvalue())) as archive:
                with self.assertRaises(ValueError):
                    data.extract_member(archive, archive.getinfo("target.mp4"), root)

    def test_vif_pairing_keeps_all_cuts_of_a_source_together(self):
        meta, names = [], []
        # Real shapes of Kinetics and Panda-70M video IDs from normalized.json.
        ids = ["JG-5pOqYrRI_000275_000285", "JG-5pOqYrRI_000285_000295",
               "A1jp7eau9Ww-0", "A1jp7eau9Ww-1"]
        for i in range(8):
            ids.append(f"src{i:08d}-0")
        for i, video_id in enumerate(ids):
            real = f"source_videos/Panda-70M/real/Wan2.1-T2V-1.3B/{video_id}.mp4"
            fake = real.replace("/real/", "/fake/")
            names.extend((real, fake))
            meta.append({"video_id": video_id, "video_path": real,
                         "aigc_model": "Wan2.1-T2V-1.3B", "aigc_video_path": fake})
        rows = data.index_vif(meta, names, Path("/tmp/data"))
        smoke = data.balanced_smoke(rows)
        self.assertEqual([r["label"] for r in smoke].count(0), 5)
        self.assertEqual([r["label"] for r in smoke].count(1), 5)
        self.assertEqual(len({r["source_group"] for r in smoke}), 5)
        data.assign_splits(rows, smoke)
        data.assert_group_disjoint(rows)
        for group in {r["source_group"] for r in smoke}:
            self.assertEqual({r["split"] for r in rows if r["source_group"] == group}, {"test"})
        self.assertEqual(rows[0]["source_group"], rows[2]["source_group"])
        self.assertEqual(rows[4]["source_group"], rows[6]["source_group"])

    def test_missing_vif_member_is_not_silently_labelled(self):
        meta = [{"video_id": "A1jp7eau9Ww-0", "video_path": "real.mp4",
                 "aigc_video_path": "missing.mp4", "aigc_model": "test"}]
        with self.assertRaises(ValueError):
            data.index_vif(meta, ["real.mp4"], Path("/tmp/data"))

    def test_genbuster_is_balanced_deterministic_and_labels_provenance_uncertainty(self):
        names = [f"train/real/r{i}.mp4" for i in range(15)]
        names += [f"train/fake/{g}/f{i}.mp4" for g in ("cogvideox", "easyanimate", "hunyuanvideo", "ltxvideo") for i in range(10)]
        first = data.index_genbuster(names, Path("/tmp/data"))
        second = data.index_genbuster(list(reversed(names)), Path("/tmp/data"))
        a = data.balanced_smoke(first)
        b = data.balanced_smoke(second)
        self.assertEqual([r["sample_id"] for r in a], [r["sample_id"] for r in b])
        self.assertEqual(sum(r["label"] for r in a), 5)
        self.assertEqual(len({r["generator"] for r in a if r["label"]}), 4)
        self.assertTrue(all("opaque" in r["source_group_basis"] for r in a))

    def test_exact_duplicate_content_cannot_cross_splits(self):
        rows = [dict(source_group="a", sha256="same", label=0),
                dict(source_group="b", sha256="same", label=0),
                dict(source_group="b", sha256="different", label=1)]
        data.coalesce_identical_content(rows)
        self.assertEqual(len({r["source_group"] for r in rows}), 1)
        data.assign_splits(rows, rows[:1])
        data.assert_group_disjoint(rows)
        rows[1]["label"] = 1
        with self.assertRaises(ValueError):
            data.coalesce_identical_content(rows)

    def test_filmbench_selects_five_movies_and_two_models(self):
        records = []
        for i in range(8):
            for model in (*data.DEFAULT_FILM_MODELS, "Veo 3.1"):
                records.append(dict(movie_type="华语剧情", task="t2v", generator=model,
                                    reference_movie=f"电影{i}", prompt_zh="两名演员在房间中对话。",
                                    prompt_group=f"filmbench-prompt:t2v-{i}", source_group=f"movie-{i}",
                                    sample_id=f"{model}-{i}", label=1))
        # A mislabeled animation description should never enter the sample.
        for model in data.DEFAULT_FILM_MODELS:
            records.append(dict(movie_type="华语剧情", task="t2v", generator=model,
                                reference_movie="动画", prompt_zh="卡通人物对话。",
                                prompt_group="animation", source_group="animation", sample_id=model, label=1))
        chosen = data.select_film_smoke(records)
        self.assertEqual(len(chosen), 10)
        self.assertEqual(len({r["prompt_group"] for r in chosen}), 5)
        self.assertEqual(len({r["source_group"] for r in chosen}), 5)
        self.assertEqual({r["generator"] for r in chosen}, set(data.DEFAULT_FILM_MODELS))
        self.assertNotIn("animation", {r["source_group"] for r in chosen})


if __name__ == "__main__":
    unittest.main()
