#!/usr/bin/env python3
"""Render target-face boxes and a rolling DefakerOne2 score for an MP4."""

import argparse
import json
import math
from collections import deque
from pathlib import Path
import shutil
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/models/defakerone2_16gb.yaml"
DEFAULT_FACE_MODELS = PROJECT_ROOT / "artifacts/models/target-face"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
SAMPLE_INTERVAL_S = 0.5
WINDOW_FRAMES = 8
UPDATE_SAMPLES = 4


class FaceMatcher:
    def __init__(self, cv2, yunet, sface, reference, *, max_side=640, detection_threshold=0.75):
        self.cv = cv2
        self.max_side = max_side
        from aidetect._vendor.opencv_zoo.sface.sface import SFace
        from aidetect._vendor.opencv_zoo.yunet.yunet import YuNet

        self.detector = YuNet(str(yunet), confThreshold=detection_threshold)
        self.recognizer = SFace(str(sface))
        faces = self.detect(reference)
        if len(faces) != 1:
            raise ValueError(f"Reference image must contain exactly one detected face (found {len(faces)})")
        self.reference = self.feature(reference, faces[0])

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, self.max_side / max(width, height))
        small_width, small_height = max(1, round(width * scale)), max(1, round(height * scale))
        small = frame
        if (small_width, small_height) != (width, height):
            small = self.cv.resize(frame, (small_width, small_height), interpolation=self.cv.INTER_AREA)
        self.detector.setInputSize((small_width, small_height))
        faces = self.detector.infer(small)
        if not len(faces):
            return []
        faces[:, :14:2] *= width / small_width
        faces[:, 1:14:2] *= height / small_height
        return faces

    def feature(self, frame, face):
        return self.recognizer.infer(frame, face).copy()

    def match(self, frame, threshold, margin):
        candidates = []
        for face in self.detect(frame):
            score = float(self.recognizer.compare_cosine(self.reference, self.feature(frame, face)))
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


def load_defaker(args):
    from aidetect.models.defakerone2 import DefakerOne2, load_settings
    from transformers.video_utils import VideoMetadata

    settings = load_settings(args.defaker_config, {"device": args.device, "dtype": args.dtype})
    if settings.max_frames < WINDOW_FRAMES:
        raise ValueError(f"The demo requires a model max_frames of at least {WINDOW_FRAMES}")
    return DefakerOne2(settings, args.defaker_model), VideoMetadata


class RollingScore:
    def __init__(self, model, source, fps, cv2, numpy, metadata_factory):
        self.model = model
        self.source = source
        self.fps = fps
        self.cv = cv2
        self.np = numpy
        self.metadata_factory = metadata_factory
        self.samples = deque(maxlen=WINDOW_FRAMES)
        self.next_sample_at = 0.0
        self.new_samples = 0
        self.windows = 0

    def observe(self, index, frame, is_last, match=None):
        timestamp = index / self.fps
        if timestamp + 1e-9 >= self.next_sample_at or is_last:
            self.samples.append((index, self.cv.cvtColor(frame, self.cv.COLOR_BGR2RGB)))
            self.next_sample_at = (math.floor((timestamp + 1e-9) / SAMPLE_INTERVAL_S) + 1) * SAMPLE_INTERVAL_S
            self.new_samples += 1
        ready = len(self.samples) == WINDOW_FRAMES and (
            self.windows == 0 or self.new_samples >= UPDATE_SAMPLES
        )
        if not ready and not (is_last and self.new_samples):
            return None

        indices, frames = zip(*self.samples)
        timestamps = [i / self.fps for i in indices]
        video = self.np.stack(frames)
        # Give the processor timestamps relative to the sampled window. The
        # sidecar keeps original frame indices and original playback time.
        metadata = self.metadata_factory(
            total_num_frames=indices[-1] - indices[0] + 1,
            fps=self.fps, width=video.shape[2], height=video.shape[1],
            duration=(indices[-1] - indices[0] + 1) / self.fps,
            video_backend="target_demo_cfr",
            frames_indices=[i - indices[0] for i in indices],
        )
        self.windows += 1
        self.new_samples = 0
        result = {
            "frame_index": index, "timestamp_s": timestamp,
            "window_start_s": timestamps[0], "window_end_s": timestamps[-1],
            "frame_indices": list(indices), "score_fake": None, "pred_label": None,
            "latency_s": None, "warnings": [], "error": None,
        }
        try:
            prediction = self.model.predict_frames(
                video, metadata, source_path=self.source,
                frame_indices=list(indices), timestamps_s=timestamps,
            )
            score = prediction["score_fake"]
            if prediction.get("error") or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("DefakerOne2 returned an invalid window score")
            result.update(
                score_fake=score, pred_label=int(score >= self.model.settings.threshold),
                latency_s=prediction["latency_s"],
                warnings=prediction.get("diagnostics", {}).get("warnings", []),
            )
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            if self.model.device.type == "cuda":
                self.model.torch.cuda.empty_cache()
        return result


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
        label = f"AI video score  {score['score_fake']:.2f} / 1"
    scale = min(0.8, max(0.35, frame.shape[1] / 1000))
    (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(frame, (8, 8), (width + 24, height + baseline + 22), (16, 16, 16), -1)
    cv2.putText(frame, label, (16, height + 14), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 1, cv2.LINE_AA)


def write_jsonl(stream, record):
    stream.write(json.dumps(record, allow_nan=False) + "\n")


def render(args, *, model_provider=None, on_progress=None, matcher_factory=FaceMatcher,
           overlay=draw_overlay, scorer_factory=RollingScore):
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
    matcher = matcher_factory(cv2, args.yunet, args.sface, reference)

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
        if not args.faces_only:
            model, metadata_factory = model_provider() if model_provider else load_defaker(args)
            scorer = scorer_factory(model, args.video.resolve(), fps, cv2, np, metadata_factory)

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
                        score = scorer.observe(index, frame, is_last=not has_next, match=match)
                        if score is not None:
                            current_score = score
                            write_jsonl(scores, score)
                            successful_windows += int(score["error"] is None)
                            failed_windows += int(score["error"] is not None)
                    overlay(cv2, frame, match, current_score, scorer is not None)
                    encoder.stdin.write(frame.tobytes())
                    index += 1
                    if on_progress is not None and (index == 1 or index % max(1, round(fps)) == 0 or not has_next):
                        on_progress(index, total if total > 0 else None)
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
            "model": scorer.model.settings.model_id if scorer else None,
            "decision_threshold": scorer.model.settings.threshold if scorer else None,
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
    for name in ("video", "reference", "outdir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--yunet", type=Path, default=DEFAULT_FACE_MODELS / "face_detection_yunet_2023mar.onnx")
    parser.add_argument("--sface", type=Path, default=DEFAULT_FACE_MODELS / "face_recognition_sface_2021dec.onnx")
    parser.add_argument("--defaker-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--defaker-model", type=Path, help="DefakerOne2 preview weights directory")
    parser.add_argument("--device", help="Override the model's CUDA device")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--faces-only", action="store_true", help="Render identity boxes without video scoring")
    parser.add_argument("--threshold", type=float, default=0.45, help="Demo cosine threshold")
    parser.add_argument("--margin", type=float, default=0.05, help="Minimum gap over a second candidate")
    args = parser.parse_args()
    if not -1 <= args.threshold <= 1 or not 0 <= args.margin <= 2:
        parser.error("Expected threshold in [-1, 1] and margin in [0, 2]")
    if not args.faces_only and args.defaker_model is None:
        parser.error("--defaker-model is required for AI-video scoring")
    try:
        return render(args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Demo failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
