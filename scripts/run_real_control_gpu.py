#!/usr/bin/env python3
"""Run the same GPU scoring and dual-bar overlay on a sourced real video excerpt."""

import argparse
import json
import math
from pathlib import Path
import subprocess

import av
import imageio_ffmpeg
import numpy as np
from PIL import Image

from aidetect.models.defakerone2 import DefakerOne2, load_settings, sha256_file
from render_bili_dual_bars_gpu import Overlay, render_clip, score_clip, write_json
from render_bili_identity_demo_gpu import FaceMatcher, MATCH_HZ, TARGETS

SLUG = "Jensen_Huang_Real_Control"


def cut_source(ffmpeg, source, start, duration, output):
    command = [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-y"]
    if source.startswith("https://"):
        command += ["-rw_timeout", "20000000"]
    command += [
        "-ss", str(start), "-i", source, "-t", str(duration),
        "-map", "0:v:0", "-map", "0:a:0",
        "-vf", "scale=1280:720:flags=lanczos,setsar=1", "-c:v", "libx264",
        "-threads", "4", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output),
    ]
    subprocess.run(command, check=True, timeout=150)


def input_metadata(path, duration):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps, total = float(stream.average_rate), stream.frames
        width, height = stream.width, stream.height
    if total < 1 or fps <= 0 or abs(total / fps - duration) > 0.15:
        raise ValueError(f"Unexpected trimmed frames or duration: {total} at {fps} FPS")
    with av.open(str(path)) as container:
        blocks = [frame.to_ndarray().astype(np.float64) for frame in container.decode(audio=0)]
    if not blocks:
        raise ValueError("Official excerpt has no decodable audio")
    samples = sum(block.size for block in blocks)
    rms = math.sqrt(sum(float(np.square(block).sum()) for block in blocks) / samples)
    if not math.isfinite(rms) or rms < 0.0001:
        raise ValueError("Official excerpt audio is effectively silent")
    return {
        "sample_id": "nvidia-gtc-dc-jensen-real", "input_sha256": sha256_file(path),
        "frame_count": total, "fps": fps, "resolution": [width, height], "audio_rms": rms,
    }


def detect_faces(matcher, path, metadata, log):
    fps, total = metadata["fps"], metadata["frame_count"]
    step = max(1, round(fps / MATCH_HZ))
    hits = {name: [] for name, _, _ in TARGETS}
    sample_count = 0
    with av.open(str(path)) as video, log.open("x", encoding="utf-8") as writer:
        for index, frame in enumerate(video.decode(video=0)):
            if index % step:
                continue
            if frame.is_corrupt:
                raise ValueError(f"Corrupt video frame {index}")
            matches, count = matcher.match(frame.to_ndarray(format="bgr24"))
            for match in matches:
                hits[match["name"]].append(match["cosine_similarity"])
            writer.write(json.dumps({
                "frame_index": index, "faces_detected": count, "matches": matches,
            }, allow_nan=False) + "\n")
            sample_count += 1
    if sample_count != math.ceil(total / step):
        raise ValueError("Decoded face sample count does not match input metadata")
    metadata["face_inference_calls"] = sample_count
    return {
        name: {"matched_frames": len(scores),
               "median_cosine": float(np.median(scores)) if scores else None}
        for name, scores in hits.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "out", "model", "config", "font", "profiles"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--source-page", required=True)
    parser.add_argument("--staged-excerpt", action="store_true")
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--duration", type=float, required=True)
    args = parser.parse_args()
    if not (math.isfinite(args.start) and args.start >= 0 and 8 <= args.duration <= 90):
        raise ValueError("Use a finite, nonnegative start and a duration between 8 and 90 seconds")
    args.out.mkdir(exist_ok=args.staged_excerpt)
    args.profiles.mkdir(parents=True)
    excerpt = args.out / "official-input.mp4"
    if not args.staged_excerpt:
        cut_source(imageio_ffmpeg.get_ffmpeg_exe(), args.source, args.start, args.duration, excerpt)
    metadata = input_metadata(excerpt, args.duration)
    write_json(args.out / "input-receipt.txt", {
        **metadata, "source_page": args.source_page, "source_is_real": True,
        "excerpt_start_s": args.start, "excerpt_duration_s": args.duration,
    })

    receipt = json.loads((args.assets / "receipt.json").read_text())
    for name, asset in receipt["files"].items():
        path = args.assets / name
        if path.stat().st_size != asset["size_bytes"] or sha256_file(path) != asset["sha256"]:
            raise ValueError(f"Face asset integrity check failed: {name}")
    matcher = FaceMatcher(args.assets, args.profiles)
    face_log = args.out / f"{SLUG}.faces.jsonl"
    faces = detect_faces(matcher, excerpt, metadata, face_log)
    face_evidence = matcher.evidence
    del matcher

    settings = load_settings(args.config, {"device": "cuda:0", "dtype": "bfloat16"})
    detector = DefakerOne2(settings, args.model)
    device = str(next(detector.model.parameters()).device)
    if not device.startswith("cuda"):
        raise ValueError("Model parameters must be on the GPU")
    gpu = {
        "gpu": detector.torch.cuda.get_device_name(detector.device),
        "model_device": device, **face_evidence,
    }
    write_json(args.out / "gpu-proof.txt", gpu)
    whole = detector.predict(excerpt)
    if whole.get("error") or not math.isfinite(whole["score_fake"]):
        raise ValueError("Whole-excerpt scoring failed")
    windows = score_clip(detector, excerpt, metadata, args.out / f"{SLUG}.windows.jsonl")
    video = render_clip(excerpt, SLUG, metadata, face_log, windows, args.out, Overlay(args.font))
    destination = args.out / f"{SLUG}_DualBars_720p.mp4"
    (args.out / video["video_file"]).replace(destination)
    video["video_file"] = destination.name

    with av.open(str(destination)) as container:
        frames = container.decode(video=0)
        for index, frame in enumerate(frames):
            if index == metadata["frame_count"] // 2:
                Image.fromarray(frame.to_ndarray(format="rgb24")).save(
                    args.out / f"{SLUG}.middle.jpg", quality=92)
                break

    report = {
        "source_page": args.source_page, "excerpt_start_s": args.start,
        "excerpt_duration_s": args.duration, "video": video, "gpu": gpu["gpu"],
        "expected_class": "real", "threshold": settings.threshold,
        "whole_excerpt_score": whole,
        "flagged_windows": sum(window["score_fake"] >= settings.threshold for window in windows),
        "face_sample_count": metadata["face_inference_calls"], "face_matches": faces,
        "audio_rms": metadata["audio_rms"],
    }
    write_json(args.out / "real-control-summary.txt", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
