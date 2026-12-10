#!/usr/bin/env python3
"""Score two verified source videos on CUDA and draw the dual-meter face overlays."""

import argparse
from bisect import bisect_right
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess
import time

import av
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from aidetect.models.defakerone2 import DefakerOne2, load_settings, sha256_file

CLIPS = (
    ("BV13bnE6ZEg2", "Goodnight_Ojosama"),
    ("BV1ThpK6dEhU", "Uptown_Funk"),
)
TARGETS = {
    "Jensen Huang": ("黄仁勋", "#72D5FF"),
    "Elon Musk": ("马斯克", "#F5C277"),
}
WINDOW_S = 8
HOP_S = 2
FRAME_HZ = 2
PAD = 16
PANEL_W, PANEL_H = 216, 66
GREEN = "#5BE5B2"
RED = "#FF786F"


def write_json(path, value):
    current = path.with_suffix(path.suffix + ".part")
    current.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                       encoding="utf-8")
    current.replace(path)


def score_clip(detector, path, metadata, destination):
    from transformers.video_utils import VideoMetadata

    total, fps = metadata["frame_count"], metadata["fps"]
    length, hop = min(total, round(WINDOW_S * fps)), round(HOP_S * fps)
    step = max(1, round(fps / FRAME_HZ))
    starts = list(range(0, total - length + 1, hop))
    if starts[-1] != total - length:
        starts.append(total - length)
    plans = [list(range(start, start + length, step)) for start in starts]
    needed = set.union(*(set(indices) for indices in plans))
    samples = {}
    last_needed = max(needed)
    with av.open(str(path)) as source:
        for index, decoded in enumerate(source.decode(video=0)):
            if index in needed:
                if decoded.is_corrupt:
                    raise ValueError(f"Corrupt selected frame {index}: {path.name}")
                samples[index] = decoded.to_ndarray(format="rgb24")
            if index == last_needed:
                break
    if samples.keys() != needed:
        raise ValueError(f"Missing requested frames: {path.name}")
    results = []
    with destination.open("x", encoding="utf-8") as log:
        for number, (start, indices) in enumerate(zip(starts, plans)):
            video = np.stack([samples[index] for index in indices])
            relative = [index - start for index in indices]
            meta = VideoMetadata(total_num_frames=length, fps=fps,
                                 width=video.shape[2], height=video.shape[1],
                                 duration=length / fps, video_backend="pyav", frames_indices=relative)
            pred = detector.predict_frames(
                video, meta, source_path=path,
                frame_indices=indices, timestamps_s=[index / fps for index in indices],
            )
            score = pred["score_fake"]
            if not math.isfinite(score) or not 0 <= score <= 1 or pred.get("error"):
                raise ValueError(f"Invalid DefakerOne2 score for {path.name}, window {number}")
            result = {
                "window_index": number,
                "start_frame": start,
                "end_frame_exclusive": start + length,
                "sampled_frame_indices": indices,
                "score_fake": score,
                "latency_s": pred["latency_s"],
                "peak_allocated_gpu_gib": pred["diagnostics"]["peak_allocated_gpu_gib"],
            }
            results.append(result)
            log.write(json.dumps(result, allow_nan=False) + "\n")
            log.flush()
            if number % 10 == 0 or number + 1 == len(plans):
                print(f"{path.stem}: GPU windows {number + 1}/{len(plans)}", flush=True)
    return results


def overlap_area(left, right):
    return (max(0, min(left[2], right[2]) - max(left[0], right[0]))
            * max(0, min(left[3], right[3]) - max(left[1], right[1])))


def place(preferred, size, face, occupied, width, height):
    x, y = preferred
    w, h = size
    x0, y0, x1, y1 = face
    candidates = [(x, y), (x0 - w - 10, y), (x1 + 10, y), (x, y1 + 8),
                  (x, y0 - h - 8), (x0 - w - 10, y0), (x1 + 10, y0)]
    boxes = []
    for left, top in candidates:
        left = min(max(left, PAD), width - PAD - w)
        top = min(max(top, PAD), height - PAD - h)
        boxes.append((left, top, left + w, top + h))
    return min(boxes, key=lambda box: (sum(overlap_area(box, used) for used in occupied),
                                       abs(x - box[0]) + abs(y - box[1])))


class Overlay:
    def __init__(self, font):
        self.small = ImageFont.truetype(str(font), 16)
        self.name = ImageFont.truetype(str(font), 19)
        self.number = ImageFont.truetype(str(font), 19)
        self.primary = ImageFont.truetype(str(font), 22)
        if len({bytes(self.name.getmask(s)) for s in "黄仁勋马斯克匹配度伪造率片段"}) < 10:
            raise ValueError("Selected font is missing Chinese text glyphs")

    @lru_cache(maxsize=8)
    def name_tag(self, name, color):
        w = math.ceil(self.name.getlength(name)) + 38
        tag = Image.new("RGBA", (w, 31))
        draw = ImageDraw.Draw(tag)
        draw.rounded_rectangle((0, 0, w - 1, 30), 9, fill=(12, 21, 32, 241),
                               outline=(176, 201, 226, 115))
        draw.rectangle((13, 12, 19, 18), fill=color)
        draw.text((27, 15), name, font=self.name, fill="#F5F8FC", anchor="lm")
        return tag

    @lru_cache(maxsize=384)
    def meters(self, match_percent, fake_tenths):
        tile = Image.new("RGBA", (PANEL_W, PANEL_H))
        draw = ImageDraw.Draw(tile)
        draw.rounded_rectangle((0, 0, PANEL_W - 1, PANEL_H - 1), 9,
                               fill=(12, 21, 32, 244), outline=(161, 185, 209, 120))

        draw.rounded_rectangle((11, 9, 24, 22), 3, outline=GREEN, width=1)
        draw.line([(14, 15), (17, 18), (21, 13)], fill=GREEN, width=2)
        draw.text((32, 15), "匹配度", font=self.small, fill="#E8F1FB", anchor="lm")
        draw.text((PANEL_W - 12, 16), f"{match_percent}%", font=self.number,
                  fill=GREEN, anchor="rm")

        draw.polygon([(18, 34), (10, 49), (26, 49)], fill=RED)
        draw.line([(18, 39), (18, 44)], fill="#192331", width=2)
        draw.point((18, 46), fill="#192331")
        draw.text((32, 44), "伪造率 · 片段", font=self.small, fill="#F6F7FB", anchor="lm")
        draw.text((PANEL_W - 12, 45), f"{fake_tenths / 10:.1f}%", font=self.primary,
                  fill=RED, anchor="rm")

        tracks = ((25, 29, match_percent / 100, GREEN), (55, 60, fake_tenths / 1000, RED))
        for y0, y1, score, color in tracks:
            left, right = 12, PANEL_W - 13
            draw.rounded_rectangle((left, y0, right, y1), 3, fill="#394556")
            end = left + round((right - left) * min(1, max(0, score)))
            if end > left:
                draw.rounded_rectangle((left, y0, end, y1), 3, fill=color)
        return tile

    def draw(self, rgb, matches, score):
        image = Image.fromarray(rgb)
        if not matches:
            return image
        draw = ImageDraw.Draw(image)
        width, height = image.size
        visible = []
        for match in matches:
            name, color = TARGETS[match["name"]]
            x, y, w, h = (round(value) for value in match["face_xywh"])
            face = (max(0, x), max(0, y), min(width - 1, x + w), min(height - 1, y + h))
            x0, y0, x1, y1 = face
            if x0 >= x1 or y0 >= y1:
                continue
            line = max(4, min(14, (x1 - x0) // 4, (y1 - y0) // 4))
            draw.rectangle(face, outline="#384858", width=1)
            for cx, cy, dx, dy in ((x0, y0, line, line), (x1, y0, -line, line),
                                   (x0, y1, line, -line), (x1, y1, -line, -line)):
                draw.line([(cx, cy + dy), (cx, cy), (cx + dx, cy)], fill=color, width=2)
            tag = self.name_tag(name, color)
            tile = self.meters(round(100 * match["cosine_similarity"]), round(1000 * score))
            visible.append((face, tag, tile))

        occupied = [face for face, _, _ in visible]
        for layer in (1, 2):
            for face, tag, tile in visible:
                x0, y0, x1, y1 = face
                patch, y = (tag, y0 - tag.height - 6) if layer == 1 else (tile, y1 + 6)
                origin = ((x0 + x1 - patch.width) // 2, y)
                bounds = place(origin, patch.size, face, occupied, width, height)
                image.paste(patch, bounds[:2], patch)
                occupied.append(bounds)
        return image


def audio_details(path):
    with av.open(str(path)) as source:
        if len(source.streams.audio) < 1:
            raise ValueError(f"No audio track in {path.name}")
        stream = source.streams.audio[0]
        video = source.streams.video[0]
        if None in (stream.start_time, stream.duration, video.start_time, video.duration):
            raise ValueError(f"Missing audio or video timing in {path.name}")
        return {
            "start_relative_to_video_s": float(stream.start_time * stream.time_base
                                               - video.start_time * video.time_base),
            "duration_s": float(stream.duration * stream.time_base),
            "video_duration_s": float(video.duration * video.time_base),
            "codec": stream.codec_context.name,
            "sample_rate": stream.codec_context.sample_rate,
        }


def verify_audio(ffmpeg, source, rendered):
    before, after = audio_details(source), audio_details(rendered)
    for key in ("codec", "sample_rate"):
        if before[key] != after[key]:
            raise ValueError(f"Output changed original audio {key}")
    for key in ("start_relative_to_video_s", "duration_s", "video_duration_s"):
        if abs(before[key] - after[key]) > 0.05:
            raise ValueError(f"Output changed {key} by more than 50 ms: {before} vs {after}")

    def digest(path):
        return subprocess.check_output([
            ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
            "-c:a", "copy", "-f", "hash", "-hash", "sha256", "-"], text=True).strip()

    packet_hash = digest(rendered)
    if not packet_hash.startswith("SHA256=") or digest(source) != packet_hash:
        raise ValueError("Rendered audio packets differ from the source")
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(rendered),
                    "-map", "0:a:0", "-f", "null", "-"], check=True)
    return {"source": before, "output": after, "packet_sha256": packet_hash[7:]}


def render_clip(path, clip, metadata, evidence, windows, out, overlay):
    start_time = time.monotonic()
    rows = [json.loads(line) for line in evidence.read_text(encoding="utf-8").splitlines()]
    total, fps = metadata["frame_count"], metadata["fps"]
    indices = [row["frame_index"] for row in rows]
    if (len(rows) != metadata["face_inference_calls"] or not indices or indices[0] != 0
            or max(indices) >= total or sorted(set(indices)) != indices):
        raise ValueError("Previous CUDA face records do not align with source frames")
    for row in rows:
        for match in row["matches"]:
            if match["name"] not in TARGETS or not 0 <= match["cosine_similarity"] <= 1:
                raise ValueError("Invalid previous CUDA face record")
    match_rows = dict(zip(indices, rows))
    centers = [(row["start_frame"] + row["end_frame_exclusive"] - 1) / 2 for row in windows]
    switches = [(left + right) / 2 for left, right in zip(centers, centers[1:])]
    width, height = metadata["resolution"]
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    source_rate = str(round(fps)) if float(fps).is_integer() else f"{fps:.12g}"
    final = out / f"{clip}_Jensen_Musk_DualBars_720p.mp4"
    temporary = out / f"{clip}.partial.mp4"
    command = [
        ffmpeg, "-nostdin", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", source_rate, "-i", "pipe:0", "-i", str(path),
        "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-c:v", "libx264",
        "-threads", "4", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(temporary),
    ]
    matches, used, rendered_count = [], set(), 0
    previews = set()
    with av.open(str(path)) as source, (out / f"{clip}.ffmpeg.log").open("x") as err:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=err)
        try:
            for index, decoded in enumerate(source.decode(video=0)):
                if decoded.is_corrupt or (decoded.width, decoded.height) != (width, height):
                    raise ValueError(f"Source frame could not be used: {index}")
                if index in match_rows:
                    matches = match_rows[index]["matches"]
                window = windows[bisect_right(switches, index)]
                if not window["start_frame"] <= index < window["end_frame_exclusive"]:
                    raise ValueError(f"No Defaker window covers frame {index}")
                image = overlay.draw(decoded.to_ndarray(format="rgb24"), matches, window["score_fake"])
                encoder.stdin.write(image.tobytes())
                if matches:
                    used.add(window["window_index"])
                preview_key = "pair" if len(matches) > 1 else "single"
                if matches and preview_key not in previews:
                    image.save(out / f"{clip}.{preview_key}.jpg", quality=91)
                    previews.add(preview_key)
                rendered_count += 1
            encoder.stdin.close()
            if encoder.wait(timeout=120) != 0:
                raise ValueError(f"FFmpeg rejected the output: {clip}")
        finally:
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()

    with av.open(str(temporary)) as rendered:
        stream = rendered.streams.video[0]
        if (stream.width, stream.height, stream.frames) != (width, height, total):
            raise ValueError("Encoded frame count or dimensions changed")
        if rendered_count != total or abs(float(stream.average_rate) - fps) > 0.001:
            raise ValueError("Encoded frame rate or source decoded frame count changed")
        if next(rendered.decode(video=0), None) is None:
            raise ValueError("Output video could not be decoded")
        rendered.seek(round((total - 2) / fps / float(stream.time_base)), stream=stream)
        tail = None
        for frame in rendered.decode(video=0):
            tail = frame
        if tail is None or abs(float(tail.pts * tail.time_base) - (total - 1) / fps) > 1 / fps:
            raise ValueError("Output tail is missing or out of sync")

    audio = verify_audio(ffmpeg, path, temporary)
    temporary.replace(final)
    scores = [window["score_fake"] for window in windows]
    return {
        "sample_id": metadata["sample_id"], "video_file": final.name,
        "input_sha256": metadata["input_sha256"], "sha256": sha256_file(final),
        "size_bytes": final.stat().st_size, "resolution": [width, height], "fps": fps,
        "frame_count": total, "duration_s": total / fps, "audio": audio,
        "face_evidence_sha256": sha256_file(evidence), "window_count": len(windows),
        "windows_shown_with_matches": len(used), "score_min": min(scores), "score_max": max(scores),
        "max_allocated_gpu_gib": max(window["peak_allocated_gpu_gib"] for window in windows),
        "score_window_s": WINDOW_S, "score_hop_s": HOP_S,
        "elapsed_s": time.monotonic() - start_time,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "previous", "out", "model", "config", "font"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    overlay = Overlay(args.font)
    previous = json.loads((args.previous / "verified-video-summary.txt").read_text())
    if previous["errors"]:
        raise ValueError("Prior face inference had errors")
    records = {video["sample_id"]: video for video in previous["videos"]}
    gpu = json.loads((args.previous / "gpu-proof.txt").read_text())
    for name in ("YuNet", "SFace"):
        providers = gpu["face_profiles"][name]
        if not providers.get("CUDAExecutionProvider") or providers.get("CPUExecutionProvider"):
            raise ValueError(f"Previous {name} CUDA evidence failed")
    settings = load_settings(args.config, {"device": "cuda:0", "dtype": "bfloat16"})
    detector = DefakerOne2(settings, args.model)
    proof = {
        "defaker_device": str(detector.device),
        "defaker_gpu": detector.torch.cuda.get_device_name(detector.device),
        "model_forward_device": str(next(detector.model.parameters()).device),
        "face_cuda_evidence": gpu,
        "face_output_directory": str(args.previous),
    }
    if not proof["model_forward_device"].startswith("cuda"):
        raise ValueError("DefakerOne2 parameters not on GPU")
    write_json(args.out / "gpu-proof.txt", proof)
    done = []
    for sample_id, clip in CLIPS:
        metadata = records[sample_id]
        path = args.inputs / f"{sample_id}.mp4"
        if sha256_file(path) != metadata["input_sha256"]:
            raise ValueError("Source content differs from the prior CUDA face run")
        print(f"Scoring {clip} on {proof['defaker_gpu']}", flush=True)
        windows = score_clip(detector, path, metadata, args.out / f"{clip}.windows.jsonl")
        print(f"Rendering {clip} with original audio", flush=True)
        result = render_clip(path, clip, metadata, args.previous / f"{clip}.faces.jsonl",
                             windows, args.out, overlay)
        done.append(result)
        write_json(args.out / f"{clip}.summary.json", result)
        print(f"Verified {clip}: {result['window_count']} GPU windows, packet-identical audio",
              flush=True)
    write_json(args.out / "verified-video-summary.txt", {"videos": done, "errors": []})


if __name__ == "__main__":
    main()
