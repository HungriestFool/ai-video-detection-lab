"""Regression checks for rolling window display and the actual CPU face path."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from annotate_target_video import RollingScore

HAS_MEDIA_DEPS = all(importlib.util.find_spec(module) is not None for module in ("cv2", "numpy"))


class InstrumentedScore:
    settings = SimpleNamespace(threshold=0.5, model_id="timing-test-double")
    device = SimpleNamespace(type="cpu")

    def __init__(self):
        self.calls = []

    def predict_frames(self, video, metadata, *, source_path, frame_indices, timestamps_s):
        self.calls.append((video.copy(), metadata, frame_indices, timestamps_s))
        return {"score_fake": 0.83, "latency_s": 0.01, "error": None}


@unittest.skipUnless(HAS_MEDIA_DEPS, "Install the demo dependencies to check RGB windows")
class RollingScoreTests(unittest.TestCase):
    def test_first_update_stride_tail_and_rgb_input(self):
        import cv2
        import numpy as np

        model = InstrumentedScore()
        scorer = RollingScore(model, Path("video.mp4"), 4.0, cv2, np, dict)
        bgr = np.full((4, 4, 3), [10, 20, 30], dtype=np.uint8)
        rows = [scorer.observe(i, bgr, i == 23) for i in range(24)]
        rows = [row for row in rows if row is not None]
        self.assertEqual([row["timestamp_s"] for row in rows], [3.5, 5.5, 5.75])
        self.assertEqual(rows[0]["frame_indices"], list(range(0, 16, 2)))
        self.assertEqual(rows[-1]["frame_indices"][-1], 23)
        self.assertEqual(rows[-1]["score_fake"], 0.83)
        self.assertEqual(rows[-1]["pred_label"], 1)
        video, metadata, _, _ = model.calls[-1]
        self.assertEqual(video.shape, (8, 4, 4, 3))
        self.assertEqual(video[0, 0, 0].tolist(), [30, 20, 10])
        self.assertEqual(metadata["frames_indices"][0], 0)

    def test_short_video_scores_only_after_last_frame(self):
        import cv2
        import numpy as np

        frame = np.zeros((3, 3, 3), dtype=np.uint8)
        scorer = RollingScore(InstrumentedScore(), Path("short.mp4"), 4.0, cv2, np, dict)
        self.assertIsNone(scorer.observe(0, frame, False))
        self.assertIsNone(scorer.observe(1, frame, False))
        row = scorer.observe(2, frame, True)
        self.assertEqual(row["frame_indices"], [0, 2])
        self.assertEqual(row["timestamp_s"], 0.5)


@unittest.skipUnless(
    HAS_MEDIA_DEPS and os.getenv("TARGET_DEMO_TEST_ASSETS") and os.getenv("TARGET_DEMO_TEST_PHOTO"),
    "This CPU integration check needs the pinned weights and a reference fixture",
)
class UploadPlaybackTests(unittest.TestCase):
    def test_reference_is_detected_drawn_and_reacquired_and_windows_are_served(self):
        import cv2
        from fastapi.testclient import TestClient
        import numpy as np
        from target_video_web import create_app

        assets = Path(os.environ["TARGET_DEMO_TEST_ASSETS"])
        photo = Path(os.environ["TARGET_DEMO_TEST_PHOTO"])
        reference = cv2.imread(str(photo))
        self.assertIsNotNone(reference)
        height, width = reference.shape[:2]
        absent = np.zeros_like(reference)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_video = root / "fixture.mp4"
            writer = cv2.VideoWriter(str(input_video), cv2.VideoWriter_fourcc(*"mp4v"), 4, (width, height))
            self.assertTrue(writer.isOpened())
            for i in range(24):
                writer.write(absent if 8 <= i < 16 else reference)
            writer.release()
            options = SimpleNamespace(
                outdir=root / "runs", faces_only=False, threshold=0.45, margin=0.05,
                yunet=assets / "face_detection_yunet_2023mar.onnx",
                sface=assets / "face_recognition_sface_2021dec.onnx",
            )
            scorer = InstrumentedScore()
            app = create_app(options, model_provider=lambda: (scorer, dict))
            with TestClient(app, base_url="http://localhost") as client:
                self.assertIn("AI 视频检测分数", client.get("/").text)
                pending = client.post("/api/jobs", files={
                    "video": ("fixture.mp4", input_video.read_bytes(), "video/mp4"),
                    "reference": ("reference.png", photo.read_bytes(), "image/png"),
                })
                self.assertEqual(pending.status_code, 202, pending.text)
                job_id = pending.json()["job_id"]
                base = f"/api/jobs/{job_id}"
                status = client.get(base).json()
                self.assertEqual(status["state"], "complete", status)
                self.assertEqual(status["summary"]["matched_frames"], 16)
                records = client.get(f"{base}/files/scores.jsonl")
                self.assertEqual(records.status_code, 200, records.text)
                values = [json.loads(line) for line in records.text.splitlines()]
                self.assertEqual([row["timestamp_s"] for row in values], [3.5, 5.5, 5.75])
                video = client.get(f"{base}/files/preview.mp4", headers={"Range": "bytes=0-31"})
                self.assertEqual(video.status_code, 206)
                self.assertIn(b"ftyp", video.content)
                results = options.outdir / job_id / "result"
                faces = [json.loads(row) for row in (results / "faces.jsonl").read_text().splitlines()]
                self.assertTrue(all(row["target"] is None for row in faces[8:16]))
                self.assertIsNotNone(faces[0]["target"])
                self.assertIsNotNone(faces[-1]["target"])
                # Verify the exported media actually contains the green box on a match.
                capture = cv2.VideoCapture(str(results / "preview.mp4"))
                ok, annotated = capture.read()
                capture.release()
                self.assertTrue(ok)
                b, g, r = cv2.split(annotated)
                self.assertGreater(int(((g > 180) & (g > r.astype(int) + 45) & (g > b.astype(int) + 60)).sum()), 40)
