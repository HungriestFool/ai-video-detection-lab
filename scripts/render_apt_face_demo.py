#!/usr/bin/env python3
"""Annotate Sam and display a DefakerOne2 score for the original whole video."""

import argparse
from collections import deque
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from annotate_target_video import DEFAULT_CONFIG, render
from aidetect.models.defakerone2 import sha256_file
from render_apt_demo import TwoFaces, read_image


CROP_SIZE = 320
SAMPLE_INTERVAL_S = 0.5
UPDATE_INTERVAL_S = 2.0
WINDOW_DURATION_S = 4.0
MATCH_COLOR = (166, 244, 175)
FORGERY_COLOR = (243, 170, 244)


def crop_face(cv, frame, bbox):
    x, y, width, height = bbox
    frame_height, frame_width = frame.shape[:2]
    side = min(frame_height, frame_width, round(1.5 * max(width, height)))
    left = min(max(0, round(x + (width - side) / 2)), frame_width - side)
    top = min(max(0, round(y + (height - side) / 2)), frame_height - side)
    face = frame[top:top + side, left:left + side]
    method = cv.INTER_AREA if side >= CROP_SIZE else cv.INTER_CUBIC
    return cv.cvtColor(cv.resize(face, (CROP_SIZE, CROP_SIZE), interpolation=method), cv.COLOR_BGR2RGB)


class FaceWindowScorer:
    def __init__(self, model, source, fps, cv, numpy, metadata_factory):
        self.model = model
        self.source = source
        self.fps = fps
        self.cv = cv
        self.numpy = numpy
        self.metadata_factory = metadata_factory
        self.samples = deque(maxlen=8)
        self.bucket = 0
        self.best = None
        self.next_update = UPDATE_INTERVAL_S
        self.latest_scored_index = -1

    def observe(self, index, frame, is_last, match=None):
        now = index / self.fps
        bucket = math.floor(now / SAMPLE_INTERVAL_S)
        if bucket != self.bucket:
            if self.best is not None:
                self.samples.append(self.best)
            self.bucket, self.best = bucket, None
        if match is not None:
            similarity = match["identity_similarity"]
            if self.best is None or similarity > self.best[1]:
                self.best = (index, similarity, crop_face(self.cv, frame, match["bbox_xywh"]))
        if now < self.next_update and not is_last:
            return None
        self.next_update = (math.floor(now / UPDATE_INTERVAL_S) + 1) * UPDATE_INTERVAL_S
        available = list(self.samples)
        if self.best is not None:
            available.append(self.best)
        selected = [item for item in available if now - item[0] / self.fps <= WINDOW_DURATION_S][-8:]
        if len(selected) < 4 or now - selected[-1][0] / self.fps > 1.0:
            return None
        if selected[-1][0] <= self.latest_scored_index:
            return None

        indices, _, pixels = zip(*selected)
        self.latest_scored_index = indices[-1]
        timestamps = [frame_index / self.fps for frame_index in indices]
        first, last = indices[0], indices[-1]
        metadata = self.metadata_factory(
            total_num_frames=last - first + 1, fps=self.fps,
            width=CROP_SIZE, height=CROP_SIZE, duration=(last - first + 1) / self.fps,
            video_backend="target_face_crops", frames_indices=[position - first for position in indices],
        )
        result = {
            "identity": "Sam Altman", "scope": "matched_face_crops",
            "frame_index": index, "timestamp_s": now, "frame_indices": list(indices),
            "window_start_s": timestamps[0], "window_end_s": timestamps[-1],
            "score_fake": None, "pred_label": None, "latency_s": None,
            "peak_allocated_gpu_gib": None, "warnings": [], "error": None,
        }
        try:
            prediction = self.model.predict_frames(
                self.numpy.stack(pixels), metadata, source_path=self.source,
                frame_indices=list(indices), timestamps_s=timestamps,
            )
            score = prediction["score_fake"]
            if prediction.get("error") or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid DefakerOne2 score")
            diagnostics = prediction.get("diagnostics", {})
            result.update(
                score_fake=score, pred_label=int(score >= self.model.settings.threshold),
                latency_s=prediction["latency_s"], warnings=diagnostics.get("warnings", []),
                peak_allocated_gpu_gib=diagnostics.get("peak_allocated_gpu_gib"),
            )
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            if self.model.device.type == "cuda":
                self.model.torch.cuda.empty_cache()
        return result


class WholeVideoScorer:
    """Score the original video once and display the result from frame zero."""

    def __init__(self, model, source, _fps, _cv, _numpy, _metadata_factory):
        self.model = model
        prediction = model.predict(source)
        score = prediction.get("score_fake")
        if prediction.get("error") or score is None or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid whole-video DefakerOne2 score")
        diagnostics = prediction["diagnostics"]
        self.result = {
            **prediction,
            "scope": "whole_video",
            "frame_index": 0,
            "timestamp_s": 0.0,
            "source_sha256": sha256_file(source),
            "frame_indices": diagnostics["sampled_frame_indices"],
            "peak_allocated_gpu_gib": diagnostics.get("peak_allocated_gpu_gib"),
            "warnings": diagnostics.get("warnings", []),
        }

    def observe(self, index, _frame, is_last, match=None):
        return self.result if index == 0 else None


class SamMatcher(TwoFaces):
    def match(self, frame, threshold, margin):
        matches = super().match(frame, threshold, margin) or ()
        return next((match for match in matches if match["identity"] == "Sam Altman"), None)


class DemoPanel:
    def __init__(self, reference_chip, font_path):
        self.font = {size: ImageFont.truetype(str(font_path), size) for size in (12, 14, 18, 24)}
        template = Image.new("RGB", (302, 174), (39, 26, 46))
        surface = ImageDraw.Draw(template)
        surface.rounded_rectangle((0, 0, 301, 173), radius=14, fill=(39, 26, 46),
                                  outline=(113, 78, 117), width=1)
        template.paste(Image.fromarray(reference_chip).resize((43, 43), Image.Resampling.LANCZOS), (13, 13))
        surface.text((67, 10), "Sam Altman", font=self.font[24], fill=(252, 243, 251))
        surface.text((68, 39), "参考照 · 单目标检测", font=self.font[12], fill=(214, 182, 217))
        surface.line((13, 65, 289, 65), fill=(80, 58, 87))
        surface.text((14, 76), "整段视频 · AI 检测分数", font=self.font[14], fill=(247, 216, 246))
        surface.text((14, 118), "人脸相似度 · Sam", font=self.font[14], fill=(214, 246, 225))
        self.template = template

    def __call__(self, cv, frame, match, score, scoring_enabled):
        if match is not None:
            self.draw_box(cv, frame, match["bbox_xywh"])
        panel = self.template.copy()
        surface = ImageDraw.Draw(panel)
        self.draw_score(surface, 76, score["score_fake"] if score else None, FORGERY_COLOR, 3)
        self.draw_score(surface, 118, match["identity_similarity"] if match else None, MATCH_COLOR, 2)
        note = "等待清晰人脸" if match is None else "已匹配 Sam"
        surface.text((14, 154), note, font=self.font[12], fill=(214, 182, 217))
        pixels = cv.cvtColor(np.asarray(panel), cv.COLOR_RGB2BGR)
        roi = frame[18:192, 18:320]
        cv.addWeighted(pixels, .96, roi, .04, 0, dst=roi)

    def draw_score(self, surface, top, value, color, digits):
        number = "—" if value is None else f"{value:.{digits}f} / 1"
        surface.text((278, top - 2), number, font=self.font[18], fill=color, anchor="rt")
        surface.rounded_rectangle((14, top + 25, 288, top + 29), radius=2, fill=(82, 62, 89))
        if value is not None and value > 0:
            length = max(1, round(274 * value))
            surface.rounded_rectangle((14, top + 25, 14 + length, top + 29), radius=2, fill=color)

    @staticmethod
    def draw_box(cv, frame, bbox):
        x, y, width, height = bbox
        pad = max(4, round(min(width, height) * .06))
        left, top = max(1, x - pad), max(1, y - pad)
        right = min(frame.shape[1] - 2, x + width + pad)
        bottom = min(frame.shape[0] - 2, y + height + pad)
        length = max(5, min(23, (right - left) // 4, (bottom - top) // 4))
        for px, py, dx, dy in ((left, top, 1, 1), (right, top, -1, 1),
                               (left, bottom, 1, -1), (right, bottom, -1, -1)):
            for size, color in ((5, (36, 28, 41)), (2, MATCH_COLOR[::-1])):
                cv.line(frame, (px, py), (px + dx * length, py), color, size, cv.LINE_AA)
                cv.line(frame, (px, py), (px, py + dy * length), color, size, cv.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "sam", "dario", "assets", "font", "outdir", "defaker-model"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--defaker-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.reference = args.sam
    args.yunet = args.assets / "face_detection_yunet_2023mar.onnx"
    args.sface = args.assets / "face_recognition_sface_2021dec.onnx"
    args.threshold, args.margin = .29, .065
    args.faces_only, args.dtype = False, "bfloat16"
    cv2.setNumThreads(2)
    sam, dario = read_image(args.sam), read_image(args.dario)
    matcher = SamMatcher(cv2, args.yunet, args.sface, sam, dario)
    reference_chip = crop_face(cv2, sam, [round(float(v)) for v in matcher.detect(sam)[0][:4]])
    panel = DemoPanel(reference_chip, args.font)
    status = render(
        args, matcher_factory=lambda *_: matcher, overlay=panel, scorer_factory=WholeVideoScorer,
        on_progress=lambda done, total: print(f"Rendered {done}/{total} frames", flush=True),
    )
    summary_path = args.outdir / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update(identity="Sam Altman", source_for_forgery="whole_video", device=args.device)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("APT_FACE_DEMO_RESULT", json.dumps(summary), flush=True)
    if status or summary["successful_score_windows"] != 1:
        raise RuntimeError("Exactly one valid whole-video score is required")


if __name__ == "__main__":
    main()
