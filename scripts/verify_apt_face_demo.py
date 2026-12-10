#!/usr/bin/env python3
"""Verify frame-level face matches, video score provenance, and an MP4 render."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

directory = Path(sys.argv[1])
video_path = str(directory / "preview.mp4")
with (directory / "scores.jsonl").open() as stream:
    scores = [json.loads(line) for line in stream]
with (directory / "faces.jsonl").open() as stream:
    frames = [json.loads(line) for line in stream]
summary = json.loads((directory / "summary.json").read_text())

assert [frame["frame_index"] for frame in frames] == list(range(summary["frames"]))
matches = {frame["frame_index"]: frame["target"] for frame in frames if frame["target"] is not None}
assert len(matches) == summary["matched_frames"]
assert set(Counter(face["identity"] for face in matches.values())) <= {"Sam Altman"}
assert len(scores) == summary["successful_score_windows"] > 0 and summary["failed_score_windows"] == 0
scope = summary["source_for_forgery"]
assert scope in {"whole_video", "matched_face_crops"}
if scope == "whole_video":
    assert len(scores) == 1
    with Path(sys.argv[2]).open("rb") as source_file:
        source_digest = hashlib.file_digest(source_file, "sha256").hexdigest()

for window in scores:
    assert window["error"] is None and window["scope"] == scope
    assert math.isfinite(window["score_fake"]) and 0 <= window["score_fake"] <= 1
    indices = window["frame_indices"]
    assert indices and sorted(set(indices)) == indices
    if scope == "whole_video":
        assert window["source_sha256"] == source_digest and window["frame_index"] == 0
        assert window["diagnostics"]["source_total_frames"] == summary["frames"]
        if len(indices) > 1:
            assert indices[0] == 0 and indices[-1] == summary["frames"] - 1
        assert indices == window["diagnostics"]["sampled_frame_indices"]
    else:
        assert window["identity"] == "Sam Altman"
        assert 4 <= len(indices) <= 8 and set(indices) <= matches.keys()
        assert indices[-1] <= window["frame_index"]
        assert window["timestamp_s"] - window["window_start_s"] <= 4.001
    assert window["pred_label"] == int(window["score_fake"] >= summary["decision_threshold"])
    if summary["device"].startswith("cuda"):
        assert (window["peak_allocated_gpu_gib"] or 0) > 0
assert all(a["frame_index"] < b["frame_index"] for a, b in zip(scores, scores[1:]))

show = [
    "ffprobe", "-v", "error", "-show_entries",
    "stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames:format=duration,size", "-of", "json",
]
source = json.loads(subprocess.check_output([*show, sys.argv[2]]))
target = json.loads(subprocess.check_output([*show, video_path]))
source_streams = {stream["codec_type"]: stream for stream in source["streams"]}
target_streams = {stream["codec_type"]: stream for stream in target["streams"]}
assert int(target_streams["video"]["nb_frames"]) == summary["frames"] == int(source_streams["video"]["nb_frames"])
assert all(target_streams["video"][k] == source_streams["video"][k] for k in ("width", "height"))
assert "audio" in target_streams and target_streams["audio"]["codec_name"] == "aac"
assert abs(float(target["format"]["duration"]) - float(source["format"]["duration"])) < .05
subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", video_path, "-f", "null", "-"], check=True)
validated = {
    "scope": scope, "device": summary["device"], "source_frames": summary["frames"], "matched_frames": len(matches),
    "score_range": [min(row["score_fake"] for row in scores), max(row["score_fake"] for row in scores)],
    "score_windows": len(scores), "windows_at_or_above_0_5": sum(row["pred_label"] for row in scores),
    "median_window_latency_s": statistics.median(row["latency_s"] for row in scores),
    "total_inference_s": sum(row["latency_s"] for row in scores),
    "peak_allocated_gpu_gib": max((row["peak_allocated_gpu_gib"] or 0) for row in scores),
    "duration_s": float(target["format"]["duration"]), "video_stream": target_streams["video"],
    "sound": target_streams["audio"]["codec_name"], "size_bytes": int(target["format"]["size"]),
    "window_readouts": [
        {k: row[k] for k in ("timestamp_s", "frame_indices", "score_fake", "latency_s", "warnings")}
        for row in scores
    ],
}
print(json.dumps(validated, indent=2))
