#!/usr/bin/env python3
"""Render a reference-face overlay and causal AI-video scores for a local MP4."""

import argparse
import json
import math
from collections import deque
from pathlib import Path
import shutil
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_INTERVAL_S = 0.5
WINDOW_FRAMES = 8
UPDATE_SAMPLES = 4


class FaceMatcher:
    def __init__(self, cv2, yunet, sface, reference):
        self.cv = cv2
        self.detector = cv2.FaceDetectorYN.create(str(yunet), "", (320, 320), 0.75, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(sface), "")
        faces = self.detect(reference)
        if len(faces) != 1:
            raise ValueError(f"Reference image must contain exactly one detected face (found {len(faces)})")
        self.reference = self.feature(reference, faces[0])

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, 640 / max(width, height))
        small_width, small_height = max(1, round(width * scale)), max(1, round(height * scale))
        small = frame
        if (small_width, small_height) != (width, height):
            small = self.cv.resize(frame, (small_width, small_height), interpolation=self.cv.INTER_AREA)
        self.detector.setInputSize((small_width, small_height))
        _, faces = self.detector.detect(small)
        if faces is None:
            return []
        faces[:, :14:2] *= width / small_width
        faces[:, 1:14:2] *= height / small_height
        return faces

    def feature(self, frame, face):
        aligned = self.recognizer.alignCrop(frame, face)
        return self.recognizer.feature(aligned).copy()

    def match(self, frame, threshold, margin):
        candidates = []
        for face in self.detect(frame):
            score = float(self.recognizer.match(
                self.reference, self.feature(frame, face), self.cv.FaceRecognizerSF_FR_COSINE,
            ))
            if math.isfinite(score):
                candidates.append((score, face))
        if not candidates:
            return None
        candidates.sort(key=lambda candidate: candidate[0], reverse=True)
        score, face = candidates[0]
        if score < threshold or (len(candidates) > 1 and score - candidates[1][0] < margin):
            return None
        height, width = frame.shape[:2]
        x1, y1 = max(0, round(float(face[0]))), max(0, round(float(face[1])))
        x2 = min(width, round(float(face[0] + face[2])))
        y2 = min(height, round(float(face[1] + face[3])))
        if x2 <= x1 or y2 <= y1:
            return None
        return {
            "bbox_xywh": [x1, y1, x2 - x1, y2 - y1],
            "identity_similarity": score,
            "face_detection_score": float(face[14]),
        }


class RollingScore:
    def __init__(self, model, source, fps, total_frames, cv2, image_type):
        self.model = model
        self.item = {"sample_id": "target-demo", "dataset": "demo", "path": str(source), "label": None}
        self.fps = fps
        self.total_frames = total_frames
        self.cv = cv2
        self.image_type = image_type
        self.samples = deque(maxlen=WINDOW_FRAMES)
        self.next_sample_at = 0.0
        self.new_samples = 0
        self.windows = 0

    def observe(self, index, frame, is_last):
        timestamp = index / self.fps
        if timestamp + 1e-9 >= self.next_sample_at or is_last:
            rgb = self.cv.cvtColor(frame, self.cv.COLOR_BGR2RGB)
            self.samples.append((index, self.image_type.fromarray(rgb)))
            self.next_sample_at = (math.floor((timestamp + 1e-9) / SAMPLE_INTERVAL_S) + 1) * SAMPLE_INTERVAL_S
            self.new_samples += 1
        ready = len(self.samples) == WINDOW_FRAMES and (
            self.windows == 0 or self.new_samples >= UPDATE_SAMPLES
        )
        if not ready and not (is_last and self.new_samples):
            return None

        indices, images = zip(*self.samples)
        timestamps = [i / self.fps for i in indices]
        metadata = {
            "total_frames": self.total_frames,
            "source_fps": self.fps,
            "selected_frame_indices": list(indices),
            "selected_timestamps_s": timestamps,
            "frames_used": len(images),
            "sampling_mode": "causal_rolling_window_demo",
        }
        result = self.model.predict_frames(
            dict(self.item, sample_id=f"target-demo:{self.windows:06d}"), list(images), metadata,
        )
        self.windows += 1
        self.new_samples = 0
        return {
            "frame_index": index,
            "timestamp_s": timestamp,
            "window_start_s": timestamps[0],
            "window_end_s": timestamps[-1],
            "frame_indices": list(indices),
            "score_fake": result["score_fake"],
            "latency_s": result["latency_s"],
            "error": result["error"],
        }


def draw_overlay(cv2, frame, target, score, scoring_enabled):
    if target is not None:
        x, y, width, height = target["bbox_xywh"]
        cv2.rectangle(frame, (x, y), (x + width - 1, y + height - 1), (56, 235, 138), 2)
        cv2.putText(frame, "Target match", (x, max(18, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (56, 235, 138), 2, cv2.LINE_AA)
    if not scoring_enabled:
        return
    if score is None:
        label = "AI video score: collecting frames"
    elif score["error"]:
        label = "AI video score unavailable"
    else:
        label = f"AI video score: {score['score_fake']:.1%}"
    scale = min(0.8, max(0.35, frame.shape[1] / 1000))
    (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(frame, (8, 8), (width + 24, height + baseline + 22), (16, 16, 16), -1)
    cv2.putText(frame, label, (16, height + 14), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 1, cv2.LINE_AA)


def write_jsonl(stream, record):
    stream.write(json.dumps(record, allow_nan=False) + "\n")


def render(args):
    import cv2
    import numpy as np

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg with libx264 must be on PATH")
    for path in (args.video, args.reference, args.yunet, args.sface):
        if not path.is_file():
            raise FileNotFoundError(path)
    reference = cv2.imdecode(np.fromfile(args.reference, dtype=np.uint8), cv2.IMREAD_COLOR)
    if reference is None:
        raise ValueError("Cannot decode reference image")
    matcher = FaceMatcher(cv2, args.yunet, args.sface, reference)

    cap = cv2.VideoCapture(str(args.video))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open the input video")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video needs decodable frames and a valid FPS")
        scorer = None
        if args.native_config is not None:
            from PIL import Image
            import yaml

            sys.path.insert(0, str(PROJECT_ROOT / "src"))
            from aidetect.models.native_scale import NativeScaleDetector

            config = yaml.safe_load(args.native_config.read_text(encoding="utf-8"))
            model = NativeScaleDetector(config, args.project_root.resolve())
            scorer = RollingScore(model, args.video.resolve(), fps, total, cv2, Image)

        args.outdir.mkdir(parents=True, exist_ok=False)
        partial = args.outdir / "preview.partial.mp4"
        height, width = frame.shape[:2]
        command = [
            ffmpeg, "-nostdin", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-video_size", f"{width}x{height}",
            "-r", str(fps), "-i", "pipe:0", "-i", str(args.video),
            "-map", "0:v:0", "-map", "1:a:0?", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-movflags", "+faststart", str(partial),
        ]
        current_score = None
        index = matched = successful_windows = failed_windows = 0
        with (args.outdir / "faces.jsonl").open("x", encoding="utf-8") as faces, \
             (args.outdir / "scores.jsonl").open("x", encoding="utf-8") as scores, \
             subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                while True:
                    has_next, following = cap.read()
                    if not has_next and total > 0 and index + 1 != total:
                        raise ValueError(f"Decoded {index + 1} of {total} declared frames")
                    if frame.shape[:2] != (height, width):
                        raise ValueError("Frame dimensions changed in the input")
                    match = matcher.match(frame, args.threshold, args.margin)
                    matched += int(match is not None)
                    write_jsonl(faces, {"frame_index": index, "timestamp_s": index / fps, "target": match})
                    if scorer is not None:
                        score = scorer.observe(index, frame, is_last=not has_next)
                        if score is not None:
                            current_score = score
                            write_jsonl(scores, score)
                            successful_windows += int(score["error"] is None)
                            failed_windows += int(score["error"] is not None)
                    draw_overlay(cv2, frame, match, current_score, scorer is not None)
                    encoder.stdin.write(frame.tobytes())
                    index += 1
                    if not has_next:
                        break
                    frame = following
            except BaseException:
                encoder.terminate()
                raise
            finally:
                try:
                    encoder.stdin.close()
                except BrokenPipeError:
                    pass
            if encoder.wait():
                raise RuntimeError("FFmpeg could not finish the annotated video")

        partial.rename(args.outdir / "preview.mp4")
        summary = {
            "frames": index,
            "matched_frames": matched,
            "source_fps": fps,
            "identity_threshold": args.threshold,
            "identity_margin": args.margin,
            "scoring_enabled": scorer is not None,
            "successful_score_windows": successful_windows,
            "failed_score_windows": failed_windows,
            "last_window": current_score,
        }
        (args.outdir / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        return int(failed_windows > 0)
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "reference", "yunet", "sface", "outdir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--native-config", type=Path, help="Use the existing Native-Scale CUDA adapter")
    mode.add_argument("--faces-only", action="store_true", help="Render the CPU identity baseline only")
    parser.add_argument("--threshold", type=float, default=0.45, help="Demo cosine threshold")
    parser.add_argument("--margin", type=float, default=0.05, help="Minimum gap over a second candidate")
    args = parser.parse_args()
    if not -1 <= args.threshold <= 1 or not 0 <= args.margin <= 2:
        parser.error("Expected threshold in [-1, 1] and margin in [0, 2]")
    try:
        return render(args)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Demo failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
