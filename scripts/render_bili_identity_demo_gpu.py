#!/usr/bin/env python3
"""Render a two-person YuNet/SFace CUDA demo using existing whole-video scores."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import onnxruntime as ort
import torch

TARGETS = (
    ("Jensen Huang", "jensen.jpg", (188, 224, 44)),
    ("Elon Musk", "musk.jpg", (45, 166, 252)),
)
CLIPS = {
    "BV13bnE6ZEg2": "Goodnight_Ojosama",
    "BV1ThpK6dEhU": "Uptown_Funk",
}
FACE_SIZE = 640
FACE_SCORE_MIN = 0.75
MATCH_MIN = 0.45
MATCH_MARGIN = 0.05
MATCH_HZ = 10.0

# YuNet output decoding follows the pinned OpenCV Zoo detector's OpenCV implementation.
# https://github.com/opencv/opencv/blob/4.12.0/modules/objdetect/src/face_detect.cpp


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cuda_session(path, profile_dir):
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(profile_dir / path.stem)
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options,
        providers=[("CUDAExecutionProvider", {"device_id": 0})],
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDA unavailable for {path.name}")
    return session


def verify_forward_provider(session):
    path = Path(session.end_profiling())
    records = json.loads(path.read_text())
    compute = Counter()
    for event in records:
        detail = event.get("args", {})
        provider = detail.get("provider")
        operator = detail.get("op_name", "")
        if provider and any(name in operator for name in ("Conv", "Gemm", "MatMul")):
            compute[provider] += 1
    if not compute["CUDAExecutionProvider"] or compute["CPUExecutionProvider"]:
        raise RuntimeError(f"Model compute did not stay on CUDA: {dict(compute)}")
    return dict(compute)


class FaceMatcher:
    def __init__(self, assets, profile_dir):
        detector_path = assets / "face_detection_yunet_2023mar.onnx"
        recognizer_path = assets / "face_recognition_sface_2021dec.onnx"
        self.detector = cuda_session(detector_path, profile_dir)
        self.recognizer = cuda_session(recognizer_path, profile_dir)
        # alignCrop uses five landmarks only. Its CPU network is not used for inference.
        self.aligner = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        self.detector_input = self.detector.get_inputs()[0].name
        self.recognizer_input = self.recognizer.get_inputs()[0].name
        self.detector_outputs = [output.name for output in self.detector.get_outputs()]
        features = []
        references = {}
        for name, filename, _ in TARGETS:
            image_path = assets / filename
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Unreadable reference: {filename}")
            faces = self.detect(image)
            if len(faces) != 1:
                raise ValueError(f"{filename} must have one detectable face, found {len(faces)}")
            features.append(self.feature(image, faces[0]))
            references[name] = {
                "file": filename,
                "sha256": fingerprint(image_path),
                "detection_score": float(faces[0, 14]),
            }
        self.references = np.stack(features)
        self.evidence = {
            "face_profiles": {
                "YuNet": verify_forward_provider(self.detector),
                "SFace": verify_forward_provider(self.recognizer),
            },
            "references": references,
            "reference_cosine": float(np.dot(self.references[0], self.references[1])),
        }

    def detect(self, image):
        height, width = image.shape[:2]
        factor = min(FACE_SIZE / max(height, width), 1.0)
        scaled_w = max(1, round(width * factor))
        scaled_h = max(1, round(height * factor))
        scaled = cv2.resize(image, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
        padded = np.zeros((FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
        padded[:scaled_h, :scaled_w] = scaled
        blob = cv2.dnn.blobFromImage(padded)
        outputs = dict(zip(self.detector_outputs,
                           self.detector.run(None, {self.detector_input: blob})))
        candidates = []
        for stride in (8, 16, 32):
            cls = outputs[f"cls_{stride}"].reshape(-1).clip(0, 1)
            obj = outputs[f"obj_{stride}"].reshape(-1).clip(0, 1)
            scores = np.sqrt(cls * obj)
            selected = np.flatnonzero(scores >= FACE_SCORE_MIN)
            if not selected.size:
                continue
            row, col = np.divmod(selected, FACE_SIZE // stride)
            grid = np.column_stack((col, row)).astype(np.float32)
            box = outputs[f"bbox_{stride}"].reshape(-1, 4)[selected]
            center = (box[:, :2] + grid) * stride
            dimensions = np.exp(box[:, 2:]) * stride
            landmarks = outputs[f"kps_{stride}"].reshape(-1, 5, 2)[selected]
            landmarks = (landmarks + grid[:, None, :]) * stride
            found = np.column_stack(
                (center - dimensions / 2, dimensions, landmarks.reshape(-1, 10), scores[selected])
            )
            candidates.append(found[(center[:, 0] < scaled_w) & (center[:, 1] < scaled_h)])
        if not candidates:
            return np.empty((0, 15), dtype=np.float32)
        faces = np.concatenate(candidates)
        indices = cv2.dnn.NMSBoxes(
            faces[:, :4].tolist(), faces[:, 14].tolist(), FACE_SCORE_MIN, 0.3, top_k=5000
        )
        faces = faces[np.asarray(indices, dtype=np.int64).reshape(-1)]
        faces[:, :14] /= factor
        return faces

    def feature(self, frame, face):
        chip = self.aligner.alignCrop(frame, np.ascontiguousarray(face[None, :], dtype=np.float32))
        blob = cv2.dnn.blobFromImage(chip, 1, (112, 112), swapRB=True)
        embedding = self.recognizer.run(None, {self.recognizer_input: blob})[0].reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid SFace embedding")
        return embedding / norm

    def match(self, frame):
        faces = self.detect(frame)
        if not len(faces):
            return [], 0
        normalized = np.stack([self.feature(frame, face) for face in faces])
        scores = (normalized @ self.references.T).clip(-1, 1)
        matches = []
        for i, (name, _, _) in enumerate(TARGETS):
            rank = np.argsort(scores[:, i])[::-1]
            best = int(rank[0])
            score = float(scores[best, i])
            others = np.delete(scores[best], i)
            if score < MATCH_MIN or score - float(others.max()) < MATCH_MARGIN:
                continue
            if len(rank) > 1 and score - float(scores[rank[1], i]) < MATCH_MARGIN:
                continue
            matches.append({
                "name": name, "face_xywh": faces[best, :4].tolist(),
                "cosine_similarity": score, "detection_score": float(faces[best, 14]),
            })
        return matches, len(faces)


def panel(frame, bounds, alpha=0.83):
    x0, y0, x1, y1 = bounds
    area = frame[y0:y1, x0:x1]
    if area.size:
        backdrop = np.full_like(area, (24, 17, 13))
        cv2.addWeighted(backdrop, alpha, area, 1 - alpha, 0, dst=area)


def text(frame, label, origin, scale, color, thickness=1):
    cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_DUPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_overlay(frame, matches, score):
    height, width = frame.shape[:2]
    pad = max(12, round(width * 0.018))
    palette = {name: color for name, _, color in TARGETS}
    pale = (240, 245, 247)
    for match in matches:
        name = match["name"]
        color = palette[name]
        x, y, w, h = [round(v) for v in match["face_xywh"]]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width - 1, x + w), min(height - 1, y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
        label = f"{name}  {match['cosine_similarity']:.2f}"
        label_w = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.56, 1)[0][0] + 21
        start_x = min(x0, width - label_w)
        start_y = y1 + 4 if y0 < 115 else y0 - 30
        start_y = min(start_y, height - 27)
        panel(frame, (start_x, start_y, start_x + label_w, start_y + 27), 0.93)
        cv2.rectangle(frame, (start_x, start_y), (start_x + 3, start_y + 26), color, -1)
        text(frame, label, (start_x + 10, start_y + 18), 0.56, pale)
    panel(frame, (pad, pad, pad + 332, pad + 67))
    text(frame, "DEFAKERONE2  /  WHOLE VIDEO", (pad + 13, pad + 22), 0.49, (191, 205, 210))
    text(frame, f"AI video score  {score * 100:.1f}%", (pad + 14, pad + 52), 0.78, pale, 2)


def decode_meta(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path.name}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(fps) or fps <= 0 or frames <= 0 or min(width, height) <= 0:
        cap.release()
        raise ValueError(f"Invalid video metadata: {path.name}")
    return cap, fps, frames, width, height


def write_line(handle, item):
    handle.write(json.dumps(item, allow_nan=False) + "\n")


def render(matcher, path, metadata, out, ffmpeg, score):
    start = time.monotonic()
    clip = CLIPS[metadata["sample_id"]]
    cap, fps, declared_frames, width, height = decode_meta(path)
    mp4 = out / f"{clip}_Jensen_Musk_720p.mp4"
    temporary = out / f"{clip}.partial.mp4"
    command = [
        ffmpeg, "-nostdin", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
        "-framerate", f"{fps:.12g}", "-i", "pipe:0", "-i", str(path),
        "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy", "-c:v", "libx264",
        "-threads", "4", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(temporary),
    ]
    step = max(1, round(fps / MATCH_HZ))
    detections = Counter()
    hits = Counter()
    scores = {name: [] for name, _, _ in TARGETS}
    index = 0
    prior_gray = None
    matches = []
    matched = 0
    with (out / f"{clip}.faces.jsonl").open("x", encoding="utf-8") as evidence, (
        out / f"{clip}.ffmpeg.log"
    ).open("x", encoding="utf-8") as err:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=err)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                tiny = cv2.resize(frame, (40, 24), interpolation=cv2.INTER_AREA)
                scene_change = prior_gray is not None and cv2.absdiff(tiny, prior_gray).mean() > 23
                prior_gray = tiny
                if index % step == 0 or scene_change:
                    matches, count = matcher.match(frame)
                    matched += 1
                    detections[count] += 1
                    for match in matches:
                        hits[match["name"]] += 1
                        scores[match["name"]].append(match["cosine_similarity"])
                    write_line(evidence, {
                        "frame_index": index, "time_s": index / fps,
                        "scene_change": bool(scene_change), "faces_detected": count, "matches": matches,
                    })
                draw_overlay(frame, matches, score)
                encoder.stdin.write(frame.tobytes())
                index += 1
            encoder.stdin.close()
            if encoder.wait(timeout=120) != 0:
                raise RuntimeError(f"FFmpeg failed to encode {clip}")
        finally:
            cap.release()
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()
    if index != declared_frames:
        raise ValueError(f"Read {index} of {declared_frames} declared frames for {clip}")
    check, out_fps, out_count, out_w, out_h = decode_meta(temporary)
    try:
        head, _ = check.read()
        check.set(cv2.CAP_PROP_POS_FRAMES, index - 1)
        tail, _ = check.read()
    finally:
        check.release()
    if not head or not tail or (out_w, out_h, out_count) != (width, height, index):
        raise RuntimeError(f"Rendered video failed decode verification: {clip}")
    if abs(out_fps - fps) > 0.05:
        raise RuntimeError(f"Rendered video fps changed unexpectedly: {clip}")
    temporary.replace(mp4)
    return {
        "sample_id": metadata["sample_id"],
        "input_sha256": metadata["sha256"],
        "input_source_url": metadata["media_source_url"],
        "video_file": mp4.name, "size_bytes": mp4.stat().st_size,
        "sha256": fingerprint(mp4), "resolution": [width, height],
        "fps": fps, "frame_count": index, "duration_s": index / fps,
        "detection_step_frames": step, "face_inference_calls": matched,
        "detected_face_counts": dict(detections),
        "matches": {name: {"checked_frames_matched": hits[name],
                           "median_cosine": float(np.median(scores[name])) if scores[name] else None,
                           "max_cosine": max(scores[name], default=None)} for name, _, _ in TARGETS},
        "whole_video_score_fake": score, "elapsed_s": time.monotonic() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--verified-inputs", required=True, type=Path)
    parser.add_argument("--verified-predictions", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--ffmpeg", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    torch.zeros(1, device="cuda")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime GPU support is required")
    args.outdir.mkdir(exist_ok=False, parents=True)
    args.workdir.mkdir(exist_ok=True, parents=True)
    receipt = json.loads((args.assets / "receipt.json").read_text())
    for name, record in receipt["files"].items():
        path = args.assets / name
        if path.stat().st_size != record["size_bytes"] or fingerprint(path) != record["sha256"]:
            raise ValueError(f"Face asset integrity check failed: {name}")
    matcher = FaceMatcher(args.assets, args.workdir)
    write_json(args.outdir / "cuda-and-references.json", {
        **matcher.evidence, "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "ort": ort.__version__, "opencv": cv2.__version__,
        "reference_sources": receipt["portrait_sources"],
        "minimum_cosine": MATCH_MIN, "minimum_margin": MATCH_MARGIN,
    })
    verified = {}
    with args.verified_predictions.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record["source"]["sample_id"] in CLIPS:
                if not record["valid"] or record["row_count"] != 1:
                    raise ValueError("Video score was not verified")
                verified[record["source"]["sample_id"]] = record
    summaries = []
    failures = []
    for sample_id in CLIPS:
        try:
            result = verified[sample_id]
            metadata = result["source"]
            source = args.verified_inputs / f"{sample_id}.mp4"
            if fingerprint(source) != metadata["sha256"]:
                raise ValueError(f"Input does not match GPU scoring receipt: {sample_id}")
            score = float(result["prediction"]["score_fake"])
            print(f"Rendering {sample_id} on {torch.cuda.get_device_name(0)}", flush=True)
            summary = render(matcher, source, metadata, args.outdir, args.ffmpeg, score)
            summaries.append(summary)
            write_json(args.outdir / f"{sample_id}.summary.json", summary)
            print(json.dumps(summary), flush=True)
        except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            failures.append({"sample_id": sample_id, "error": str(error)})
            print(f"Failed {sample_id}: {error}", flush=True)
    write_json(args.outdir / "summary.json", {"videos": summaries, "errors": failures})
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
