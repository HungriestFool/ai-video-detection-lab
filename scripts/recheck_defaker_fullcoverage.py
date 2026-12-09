#!/usr/bin/env python3
"""Recheck Defaker false negatives with overlapping windows covering every decoded frame."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aidetect.models.defakerone2 import DefakerOne2, load_settings, read_manifest, sha256_file


PROTOCOL = "defaker_raw_frame_full_coverage_v1"


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def append_json(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def overlapping_windows(records, window_frames=32, stride=16):
    """Bounded-memory windows; a short final window includes any uncovered tail."""
    if not 1 <= stride <= window_frames:
        raise ValueError("Require 1 <= stride <= window_frames")
    buffer, total, last_covered = [], 0, 0
    for record in records:
        buffer.append(record)
        total += 1
        if len(buffer) == window_frames:
            yield tuple(buffer)
            last_covered = total
            del buffer[:stride]
    if buffer and last_covered < total:
        yield tuple(buffer)


class Coverage:
    """Union length for monotonically ordered intervals, without per-frame storage."""

    def __init__(self):
        self.end = 0
        self.count = 0
        self.gaps = []

    def add(self, start, end):
        if start > self.end:
            self.gaps.append([self.end, start])
        self.count += max(0, end - max(start, self.end))
        self.end = max(self.end, end)

    def report(self, total):
        gaps = self.gaps + ([[self.end, total]] if self.end < total else [])
        return {"total_frames": total, "covered_frames": self.count,
                "fraction": self.count / total if total else 0.0,
                "uncovered_intervals_half_open": gaps,
                "complete": total > 0 and self.count == total and not gaps}


def select_samples(rows, predictions_path, controls_per_dataset=0, seed=20261209):
    by_id = {row["sample_id"]: row for row in rows}
    if any(type(row.get("label")) is not int or row["label"] not in (0, 1) for row in rows):
        raise ValueError("Every manifest ground truth must be integer 0=real or 1=AI")
    predictions = {}
    for number, line in enumerate(predictions_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        pred = json.loads(line)
        identity = pred.get("sample_id")
        if identity not in by_id or identity in predictions:
            raise ValueError(f"Unknown or duplicate prediction sample_id at line {number}")
        row = by_id[identity]
        if "true_label" in pred and pred["true_label"] != row["label"]:
            raise ValueError(f"Prediction ground truth disagrees with manifest: {identity}")
        if pred.get("dataset", row["dataset"]) != row["dataset"]:
            raise ValueError(f"Prediction dataset disagrees with manifest: {identity}")
        predictions[identity] = pred
    selected, controls, missing, invalid = [], defaultdict(list), [], []
    for row in rows:
        identity = row["sample_id"]
        pred = predictions.get(identity)
        if pred is None:
            missing.append(identity)
            continue
        score, label = pred.get("score_fake"), pred.get("pred_label", pred.get("label"))
        if (pred.get("error") is not None or type(label) is not int or label not in (0, 1) or
            type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1):
            invalid.append(identity)
            continue
        item = {**row, "original_score_fake": score, "original_pred_label": label,
                "original_model_id": pred.get("model_id"),
                "original_threshold": pred.get("provenance", {}).get("settings", {}).get("threshold")}
        if row["label"] == 1 and label == 0:
            selected.append({**item, "selection_role": "false_negative"})
        elif row["label"] == 0 and label == 0:
            controls[row["dataset"]].append({**item, "selection_role": "true_negative_control"})
    for dataset in sorted(controls):
        ordered = sorted(controls[dataset], key=lambda item: hashlib.sha256(
            f"{seed}:{item['sample_id']}".encode()).hexdigest())
        selected.extend(ordered[:controls_per_dataset])
    return selected, {"manifest_samples": len(rows), "prediction_rows": len(predictions),
                      "missing_baseline_sample_ids": missing, "invalid_baseline_sample_ids": invalid,
                      "selected_roles": dict(Counter(item["selection_role"] for item in selected)),
                      "selected_datasets": dict(Counter(item["dataset"] for item in selected)),
                      "controls_per_dataset_requested": controls_per_dataset, "control_seed": seed}


def probe_video(path):
    """Read metadata; only when frame count is absent, count once without retaining RGB."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("Source has no video stream")
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 0)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Source has no valid FPS metadata")
        reported = int(stream.frames)
        total = reported
        if total <= 0:
            total = 0
            for frame in container.decode(video=0):
                if getattr(frame, "is_corrupt", False):
                    raise ValueError(f"Corrupt frame during count pass: {total}")
                total += 1
        if total <= 0:
            raise ValueError("Source has no decodable frames")
        return {"source_fps": fps, "total_frames": total, "container_reported_frames": reported,
                "count_method": "container" if reported > 0 else "sequential_count_pass"}


def decoded_records(path, info, state):
    """Yield index/RGB/real PTS; never skip decoder errors, corrupt frames or absent PTS."""
    import av

    origin = previous = None
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if getattr(frame, "is_corrupt", False):
                raise ValueError(f"Decoder flagged corrupt source frame {index}")
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"Source frame {index} has no presentation timestamp")
            pts = float(frame.pts * frame.time_base)
            if not math.isfinite(pts) or (previous is not None and pts <= previous):
                raise ValueError(f"Non-increasing or invalid presentation timestamp at frame {index}")
            if origin is None:
                origin = pts
                state["timestamp_origin_s"] = origin
            previous = pts
            rgb = frame.to_ndarray(format="rgb24")
            state["decoded_frames"] = index + 1
            if index >= info["total_frames"]:
                raise ValueError("Decoded frames exceed the source frame count; no complete-coverage claim")
            yield {"index": index, "rgb": rgb, "pts_s": pts, "timestamp_s": pts - origin}
    if state["decoded_frames"] != info["total_frames"]:
        raise ValueError("Decoded frame count disagrees with source frame count; tail may be missing")
    state["decode_complete"] = True


def recheck_one(item, detector, settings, windows_stream, window_frames, stride):
    import numpy as np
    from transformers.video_utils import VideoMetadata

    started = time.perf_counter()
    state = {"decoded_frames": 0, "decode_complete": False, "timestamp_origin_s": None}
    info, attempted, scored = None, Coverage(), Coverage()
    count = errors = 0
    maximum = None
    decode_error = None
    path = Path(item["path"])
    try:
        info = probe_video(path)
        records = decoded_records(path, info, state)
        for count, window in enumerate(overlapping_windows(records, window_frames, stride), 1):
            indices = [frame["index"] for frame in window]
            timestamps = [frame["timestamp_s"] for frame in window]
            pts = [frame["pts_s"] for frame in window]
            start, end = indices[0], indices[-1] + 1
            attempted.add(start, end)
            row = {"sample_id": item["sample_id"], "dataset": item["dataset"],
                   "true_label": item["label"], "selection_role": item["selection_role"],
                   "window_index": count - 1, "frame_indices": indices, "frame_interval_half_open": [start, end],
                   "timestamps_s": timestamps, "source_pts_s": pts,
                   "source_fps": info["source_fps"], "source_total_frames": info["total_frames"],
                   "timestamp_origin_s": state["timestamp_origin_s"],
                   "window_frames": len(window), "stride_frames": stride}
            window_start = time.perf_counter()
            try:
                video = np.stack([frame["rgb"] for frame in window])
                # Qwen3VL calculates timestamps as frame_positions / fps. These
                # positions preserve real decoded PTS, including VFR; the actual
                # integer source indices are recorded separately, never replaced.
                positions = [timestamp * info["source_fps"] for timestamp in timestamps]
                metadata = VideoMetadata(total_num_frames=info["total_frames"], fps=info["source_fps"],
                                         width=video.shape[2], height=video.shape[1],
                                         duration=info["total_frames"] / info["source_fps"],
                                         video_backend="pyav_pts_fullcoverage", frames_indices=positions)
                prediction = detector.predict_frames(video, metadata, source_path=path,
                                                     frame_indices=indices, timestamps_s=timestamps)
                score = prediction["score_fake"]
                if prediction.get("error") is not None or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Window predictor returned a failed or invalid score")
                row.update(prediction)
                scored.add(start, end)
                maximum = score if maximum is None else max(maximum, score)
            except Exception as error:
                errors += 1
                traceback.print_exc(file=sys.stderr)
                row.update(score_fake=None, pred_label=None, label=None,
                           latency_s=time.perf_counter() - window_start,
                           error={"type": type(error).__name__, "message": str(error),
                                  "context": getattr(detector, "failure_context", {})})
                if detector.device.type == "cuda":
                    detector.torch.cuda.empty_cache()
            row["window_elapsed_s"] = time.perf_counter() - window_start
            row["cumulative_scored_coverage"] = scored.report(info["total_frames"])
            append_json(windows_stream, row)
            print(json.dumps({"event": "window_finished", "sample_id": item["sample_id"],
                              "window": count - 1, "frames": [start, end],
                              "score_fake": row["score_fake"], "error": row.get("error")}),
                  file=sys.stderr, flush=True)
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        decode_error = {"type": type(error).__name__, "message": str(error)}
    total = info["total_frames"] if info else state["decoded_frames"]
    actual_coverage = scored.report(total)
    complete = state["decode_complete"] and actual_coverage["complete"] and errors == 0 and decode_error is None
    label = int(maximum >= settings.threshold) if complete and maximum is not None else None
    is_fn = item["selection_role"] == "false_negative"
    return {"sample_id": item["sample_id"], "dataset": item["dataset"], "path": item["path"],
            "true_label": item["label"], "model_id": settings.model_id, "selection_role": item["selection_role"],
            "original_score_fake": item["original_score_fake"], "original_pred_label": item["original_pred_label"],
            "score_fake": maximum if complete else None, "max_score_fake_observed": maximum,
            "pred_label": label, "threshold": settings.threshold, "aggregation": "maximum_over_all_windows",
            "recovered": (label == 1) if complete and is_fn else None,
            "still_missed": (label == 0) if complete and is_fn else None,
            "new_false_positive": (label == 1) if complete and not is_fn else None,
            "latency_s": time.perf_counter() - started, "window_count": count,
            "window_errors": errors, "decode_error": decode_error,
            "error": None if complete else {"type": "IncompleteRecheck", "window_errors": errors,
                                             "decode_error": decode_error},
            "coverage": actual_coverage, "attempted_coverage": attempted.report(total),
            "decode": state, "video_info": info, "coverage_complete": complete}


def make_summary(selected, selection, results, fatal=None):
    returned = {row["sample_id"] for row in results}
    missing = [row["sample_id"] for row in selected if row["sample_id"] not in returned]
    valid = [row for row in results if row["error"] is None and row["coverage_complete"]]
    fns = [row for row in valid if row["selection_role"] == "false_negative"]
    controls = [row for row in valid if row["selection_role"] == "true_negative_control"]
    issues = bool(fatal or missing or any(row["error"] is not None for row in results) or
                  selection["missing_baseline_sample_ids"] or selection["invalid_baseline_sample_ids"])
    return {"protocol": PROTOCOL, "status": "partial_with_errors" if issues else "complete",
            "updated_at_utc": now(), "selected_samples": len(selected), "returned_samples": len(results),
            "valid_full_coverage_samples": len(valid), "sample_errors": len(results) - len(valid),
            "window_errors": sum(row["window_errors"] for row in results),
            "missing_recheck_sample_ids": missing, "fatal_error": fatal, "selection": selection,
            "false_negatives_completed": len(fns), "false_negatives_recovered": sum(row["recovered"] for row in fns),
            "false_negatives_still_missed": sum(row["still_missed"] for row in fns),
            "true_negative_controls_completed": len(controls),
            "controls_new_false_positives": sum(row["new_false_positive"] for row in controls),
            "interpretation": "Targeted FN recheck and optional fixed TN controls; not an overall accuracy estimate. "
                              "Max aggregation can increase false positives. Full coverage uses multiple bounded windows, "
                              "not a single model context containing the whole video."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Original baseline files are read-only. Output must be a new directory.
Frames: consecutive original RGB frames, default 32/window and stride 16; final tail included.
No MP4 re-encoding and no full-video RGB buffer. Model is loaded once for all windows.
Original PTS and relative presentation timestamps are recorded; absent/corrupt frames fail explicitly.
Selection uses manifest ground truth and baseline pred_label; missing/invalid baseline rows are reported.
--real-controls-per-dataset N selects N deterministic prior true negatives per dataset.
Outputs: run.json, selection.json, selected_manifest.jsonl, windows.jsonl, samples.jsonl, summary.json.
score_fake is the maximum window score only for an error-free complete-coverage recheck.
Recovered false negatives are a targeted diagnostic, not a new accuracy claim.
Exit 0: all selected samples fully covered without errors and baseline alignment complete.
Exit 1: missing baseline/results, decode/window errors or interrupted/model-load failure.
""")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True, help="verified local SSD checkpoint")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--window-frames", type=int, default=32)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--real-controls-per-dataset", type=int, default=0)
    parser.add_argument("--control-seed", type=int, default=20261209)
    parser.add_argument("--dry-run", action="store_true", help="selection/validation only; no video decode or GPU imports")
    args = parser.parse_args(argv)
    settings = load_settings(args.config, {"max_video_pixels": 8388608, "dtype": "bfloat16",
                                          "attn_implementation": "sdpa", "device": args.device})
    if not 1 <= args.stride <= args.window_frames <= settings.max_frames or args.real_controls_per_dataset < 0:
        parser.error("Require 1 <= stride <= window-frames <= configured max_frames and nonnegative controls")
    rows = read_manifest(args.manifest, args.data_root)
    selected, selection = select_samples(rows, args.predictions, args.real_controls_per_dataset, args.control_seed)
    for row in selected:
        if row["original_model_id"] not in (None, settings.model_id):
            raise ValueError("Selected predictions are from a different model_id than the recheck config")
        original = row["original_threshold"]
        if original is not None and original != settings.threshold:
            raise ValueError("Recheck threshold must match the baseline threshold; do not relabel recovery by retuning")
    if args.output.exists():
        raise FileExistsError("Recheck output already exists; use a new directory")
    args.output.mkdir(parents=True)
    write_json(args.output / "selection.json", selection)
    with (args.output / "selected_manifest.jsonl").open("w") as stream:
        for row in selected:
            append_json(stream, row)
    run = {"protocol": PROTOCOL, "started_at_utc": now(), "status": "dry_run" if args.dry_run else "running",
           "manifest_sha256": sha256_file(args.manifest), "baseline_predictions_sha256": sha256_file(args.predictions),
           "config_sha256": sha256_file(args.config), "script_sha256": sha256_file(Path(__file__)),
           "adapter_sha256": sha256_file(Path(sys.modules[DefakerOne2.__module__].__file__)),
           "model_path": str(args.model_path.resolve()), "window_frames": args.window_frames, "stride": args.stride,
           "max_video_pixels": settings.max_video_pixels, "dtype": settings.dtype,
           "attn_implementation": settings.attn_implementation, "threshold": settings.threshold,
           "selected_samples": len(selected)}
    write_json(args.output / "run.json", run)
    if args.dry_run:
        print(json.dumps({**run, "selection": selection}, ensure_ascii=False))
        return int(bool(selection["missing_baseline_sample_ids"] or selection["invalid_baseline_sample_ids"]))
    results, fatal = [], None
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        if selected:
            detector = DefakerOne2(settings, args.model_path)
            run["model_provenance"] = {**detector.provenance, "protocol": PROTOCOL}
            write_json(args.output / "run.json", run)
            with (args.output / "windows.jsonl").open("w") as windows, (args.output / "samples.jsonl").open("w") as samples:
                for item in selected:
                    result = recheck_one(item, detector, settings, windows, args.window_frames, args.stride)
                    append_json(samples, result)
                    results.append(result)
                    snapshot = make_summary(selected, selection, results)
                    snapshot["status"] = "running"
                    write_json(args.output / "summary.json", snapshot)
        else:
            (args.output / "windows.jsonl").touch()
            (args.output / "samples.jsonl").touch()
    except BaseException as error:
        traceback.print_exc(file=sys.stderr)
        fatal = {"type": type(error).__name__, "message": str(error)}
    summary = make_summary(selected, selection, results, fatal)
    write_json(args.output / "summary.json", summary)
    run.update(status=summary["status"], finished_at_utc=now())
    write_json(args.output / "run.json", run)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return int(summary["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
