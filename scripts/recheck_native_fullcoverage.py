#!/usr/bin/env python3
"""Recheck Native false negatives with all original frames in sliding windows.

This is multi-window inference, not one full-clip forward. Baseline files are
read-only. The maximum window score is an aggregation statistic, not a calibrated
probability for the full video. Real controls help expose the extra false alarms
that can arise when more windows are tested.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import signal
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from aidetect.models.native_scale import NativeScaleDetector, read_manifest, sha256_file


def frame_windows(total_frames: int, stride: int = 4, window_size: int = 8) -> list[list[int]]:
    """Cover every original frame, aligning the last full window to the tail."""
    if type(total_frames) is not int or total_frames < 1:
        raise ValueError("total_frames must be a positive integer")
    if window_size != 8 or stride not in (4, 8):
        raise ValueError("Use 8-frame windows and stride 4 or 8")
    last_start = max(0, total_frames - window_size)
    starts = list(range(0, last_start + 1, stride))
    if starts[-1] != last_start:
        starts.append(last_start)
    return [list(range(start, min(start + window_size, total_frames))) for start in starts]


def load_baseline(path: Path, manifest: list[dict], model_id: str, threshold: float):
    expected = {row["sample_id"]: row for row in manifest}
    valid, rejected, seen = {}, {}, set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        sid = row.get("sample_id")
        if sid not in expected or sid in seen:
            raise ValueError(f"Unknown/duplicate baseline sample at line {line_number}")
        seen.add(sid)
        if row.get("model_id") != model_id:
            raise ValueError("Baseline must belong to the configured Native model")
        if row.get("true_label", expected[sid]["label"]) != expected[sid]["label"]:
            raise ValueError("Baseline ground truth conflicts with the manifest")
        score = row.get("score_fake")
        if row.get("error") is not None:
            rejected[sid] = "baseline_model_error"
            continue
        if type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 1:
            rejected[sid] = "baseline_invalid_score"
            continue
        prediction = row.get("pred_label", int(score >= threshold))
        if type(prediction) is not int or prediction not in (0, 1):
            rejected[sid] = "baseline_invalid_prediction"
            continue
        if prediction != int(score >= threshold):
            raise ValueError("Baseline class disagrees with the configured threshold")
        valid[sid] = dict(row, pred_label=prediction)
    for sid in expected.keys() - seen:
        rejected[sid] = "baseline_missing"
    return valid, rejected


def select_samples(manifest: list[dict], baseline: dict, seed: int, controls: str = "equal"):
    """Select genuine baseline false negatives, then matched real controls."""
    misses = [row for row in manifest if row["label"] == 1 and
              row["sample_id"] in baseline and baseline[row["sample_id"]]["pred_label"] == 0]
    misses.sort(key=lambda row: row["sample_id"])
    chosen = [dict(row, recheck_group="baseline_false_negative") for row in misses]
    desired = len(misses) if controls == "equal" else 0
    candidates = sorted((row for row in manifest if row["label"] == 0 and row["sample_id"] in baseline),
                        key=lambda row: row["sample_id"])
    random.Random(seed).shuffle(candidates)
    unmatched = []
    # Match datasets first so AI-only FilmBench does not consume the controls
    # available for datasets that actually contain both classes.
    for miss in misses if desired else []:
        index = next((i for i, row in enumerate(candidates) if row["dataset"] == miss["dataset"]), None)
        if index is None:
            unmatched.append(miss)
        else:
            control = candidates.pop(index)
            chosen.append(dict(control, recheck_group="real_control", control_for=miss["sample_id"],
                               control_match="same_dataset"))
    for miss in unmatched:
        if not candidates:
            break
        control = candidates.pop(0)
        chosen.append(dict(control, recheck_group="real_control", control_for=miss["sample_id"],
                           control_match="cross_dataset"))
    actual = sum(row["recheck_group"] == "real_control" for row in chosen)
    return chosen, {"false_negatives_selected": len(misses), "real_controls_requested": desired,
                    "real_controls_selected": actual, "real_control_shortfall": desired - actual,
                    "cross_dataset_controls": sum(row.get("control_match") == "cross_dataset" for row in chosen)}


def aggregate_clip(item: dict, total_frames: int, planned_windows: int,
                   windows: list[dict], threshold: float, clip_error: str | None = None) -> dict:
    valid = [row for row in windows if row.get("error") is None and
             type(row.get("score_fake")) in (float, int) and math.isfinite(row["score_fake"]) and
             0 <= row["score_fake"] <= 1]
    attempted_indices = sorted({index for row in windows for index in row["frame_indices"]})
    scored_indices = sorted({index for row in valid for index in row["frame_indices"]})
    all_frames_scored = total_frames > 0 and scored_indices == list(range(total_frames))
    all_windows_succeeded = planned_windows > 0 and len(valid) == planned_windows
    complete = all_frames_scored and all_windows_succeeded and clip_error is None
    scores = [row["score_fake"] for row in valid]
    maximum = max(scores) if scores else None
    mean = sum(scores) / len(scores) if scores else None
    return {
        "sample_id": item["sample_id"], "dataset": item["dataset"], "path": item["path"],
        "true_label": item["label"], "recheck_group": item["recheck_group"],
        "control_for": item.get("control_for"), "control_match": item.get("control_match"),
        "total_original_frames": total_frames, "planned_windows": planned_windows,
        "attempted_windows": len(windows), "valid_windows": len(valid),
        "failed_windows": len(windows) - len(valid),
        "attempted_frame_indices": attempted_indices, "scored_frame_indices": scored_indices,
        "all_original_frames_scored": all_frames_scored, "all_windows_succeeded": all_windows_succeeded,
        "coverage_complete": complete,
        "max_valid_window_score_fake": maximum, "mean_valid_window_score_fake": mean,
        "fraction_valid_windows_fake": sum(score >= threshold for score in scores) / len(scores) if scores else None,
        "score_fake": maximum if complete else None,
        "pred_label": int(maximum >= threshold) if complete else None,
        "label": int(maximum >= threshold) if complete else None,
        "threshold": threshold,
        "aggregation": "maximum_of_all_window_scores_not_calibrated_full_video_probability",
        "error": None if complete else clip_error or "incomplete_frame_or_window_coverage",
    }


def write_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def write_json(path: Path, row):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def recheck_clip(detector, item: dict, stride: int, stream) -> dict:
    import decord
    from PIL import Image

    started = time.perf_counter()
    windows, total, planned, clip_error = [], 0, 0, None
    try:
        decord.bridge.set_bridge("native")
        reader = decord.VideoReader(item["path"], ctx=decord.cpu(0), num_threads=1)
        total, fps = len(reader), float(reader.get_avg_fps())
        if total < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video frame count or FPS")
        indices_list = frame_windows(total, stride)
        planned = len(indices_list)
        for number, indices in enumerate(indices_list):
            window_start = time.perf_counter()
            row = {"sample_id": f"{item['sample_id']}::window:{number:06d}",
                   "source_sample_id": item["sample_id"], "window_index": number,
                   "dataset": item["dataset"], "true_label": item["label"],
                   "model_id": detector.model_id, "recheck_group": item["recheck_group"],
                   "frame_indices": indices, "score_fake": None, "pred_label": None,
                   "error": None, "total_original_frames": total, "source_fps": fps,
                   "frame_timestamps_s": [index / fps for index in indices]}
            try:
                array = reader.get_batch(indices).asnumpy()
                frames = [Image.fromarray(frame).convert("RGB") for frame in array]
                metadata = {"total_frames": total, "source_fps": fps,
                            "selected_frame_indices": indices,
                            "selected_timestamps_s": row["frame_timestamps_s"],
                            "frames_used": len(frames), "sampling_mode": "all_original_frames_sliding_windows"}
                prediction = detector.predict_frames(dict(item, sample_id=row["sample_id"]), frames, metadata)
                # Immutable model provenance is saved once in run.json; each
                # window retains all source frame indices and actual outputs.
                prediction.pop("provenance", None)
                row.update(prediction)
                row["processing_latency_s"] = prediction.get("latency_s")
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
            row["latency_s"] = time.perf_counter() - window_start
            write_line(stream, row)
            windows.append(row)
            print(json.dumps({key: row.get(key) for key in
                              ("source_sample_id", "window_index", "frame_indices", "score_fake", "error")}), flush=True)
    except Exception as error:
        clip_error = f"{type(error).__name__}: {error}"
    result = aggregate_clip(item, total, planned, windows, detector.threshold, clip_error)
    result["latency_s"] = time.perf_counter() - started
    return result


def summarize(selection: dict, selected: list[dict], results: list[dict], baseline: dict, failure=None):
    complete = [row for row in results if row["coverage_complete"] and row["error"] is None]
    misses = [row for row in complete if row["recheck_group"] == "baseline_false_negative"]
    controls = [row for row in complete if row["recheck_group"] == "real_control"]
    recovered = sum(row["pred_label"] == 1 for row in misses)
    real_baseline_fp = sum(baseline[row["sample_id"]]["pred_label"] == 1 for row in controls)
    real_recheck_fp = sum(row["pred_label"] == 1 for row in controls)
    new_false_alarms = sum(row["pred_label"] == 1 and baseline[row["sample_id"]]["pred_label"] == 0 for row in controls)
    status = "complete" if (len(complete) == len(selected) and failure is None and
                            not selection.get("baseline_missing_or_invalid_count")) else "partial_or_failed"
    return {**selection, "status": status, "selected_clips": len(selected),
            "completed_clips": len(complete), "partial_or_failed_clips": len(results) - len(complete),
            "unprocessed_clips": len(selected) - len(results),
            "fully_rechecked_false_negatives": len(misses), "recovered_false_negatives": recovered,
            "still_missed_false_negatives": len(misses) - recovered,
            "recovery_rate_on_completed_false_negatives": recovered / len(misses) if misses else None,
            "fully_rechecked_real_controls": len(controls),
            "baseline_false_positives_on_paired_controls": real_baseline_fp,
            "recheck_false_positives_on_paired_controls": real_recheck_fp,
            "baseline_fpr_on_paired_controls": real_baseline_fp / len(controls) if controls else None,
            "recheck_fpr_on_paired_controls": real_recheck_fp / len(controls) if controls else None,
            "new_false_alarms_on_paired_controls": new_false_alarms,
            "planned_windows_in_processed_clips": sum(row["planned_windows"] for row in results),
            "valid_windows_in_processed_clips": sum(row["valid_windows"] for row in results),
            "failure": failure,
            "metric_scope": "selected baseline false negatives plus selected real controls; not population accuracy",
            "inference_method": "8-frame sliding windows across all original frames; no full-clip single forward",
            "aggregate_score_warning": "maximum window score is not a calibrated full-video probability"}


def check_same_model(detector, baseline: dict, selected: list[dict]):
    keys = ("checkpoint_sha256", "upstream_revision", "base_config_sha256", "threshold")
    for item in selected:
        reference = baseline[item["sample_id"]].get("provenance", {})
        for key in keys:
            if reference.get(key) != detector.provenance.get(key):
                raise ValueError(f"Baseline/recheck provenance mismatch for {key}; refusing mixed-model comparison")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline-predictions", "--predictions", type=Path, required=True)
    parser.add_argument("--outdir", "--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/models/native_scale.yaml")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--stride", type=int, choices=(4, 8), default=4,
                        help="Advance 4 frames (4-frame overlap), or 8; final window is aligned to the tail")
    parser.add_argument("--real-controls", choices=("equal", "none"), default="equal")
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    import yaml

    config = yaml.safe_load(args.config.read_text())
    if args.device:
        config.setdefault("runtime", {})["device"] = args.device
    threshold = float(config["runtime"].get("threshold", 0.5))
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Configured threshold must be finite and in [0, 1]")
    manifest = read_manifest(args.manifest.resolve(), args.data_root.resolve() if args.data_root else None)
    if any(type(row["label"]) is not int for row in manifest):
        raise ValueError("Manifest labels must be integer ground truth")
    baseline, rejected = load_baseline(args.baseline_predictions, manifest, config["model_id"], threshold)
    selected, selection = select_samples(manifest, baseline, args.seed, args.real_controls)
    selection.update(baseline_manifest_count=len(manifest), baseline_valid_count=len(baseline),
                     baseline_missing_or_invalid_count=len(rejected))
    out = args.outdir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    run = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "model_id": config["model_id"],
           "manifest_sha256": sha256_file(args.manifest), "baseline_predictions_sha256": sha256_file(args.baseline_predictions),
           "config_sha256": sha256_file(args.config), "selection": selection,
           "baseline_eligible": len(baseline), "baseline_rejected_or_missing": rejected,
           "window_size": 8, "stride": args.stride, "all_original_frames_required": True,
           "timestamp_basis": "frame_index_divided_by_average_fps; frame indices, not approximate timestamps, define coverage",
           "tail_policy": "last window aligned to final original frame; short videos use every available frame",
           "processor_temporal_padding": "unchanged processor may repeat final frame for even patch length",
           "spatial_processing": "unchanged Native detector pixel budget; temporal coverage does not imply original spatial resolution",
           "seed": args.seed, "real_controls": args.real_controls, "threshold": threshold}
    write_json(out / "run.json", run)
    with (out / "selected-manifest.jsonl").open("x", encoding="utf-8") as stream:
        for item in selected:
            write_line(stream, item)
    results, failure = [], None
    print(json.dumps({"event": "native_fullcoverage_plan", **selection, "outdir": str(out)}), flush=True)

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    try:
        with (out / "windows.jsonl").open("x", encoding="utf-8") as windows_stream, \
                (out / "clips.jsonl").open("x", encoding="utf-8") as clips_stream:
            if selected:
                detector = NativeScaleDetector(config, args.project_root.resolve())
                check_same_model(detector, baseline, selected)
                run["model_provenance"] = detector.provenance
                write_json(out / "run.json", run)
                for item in selected:
                    result = recheck_clip(detector, item, args.stride, windows_stream)
                    original = baseline[item["sample_id"]]
                    result.update(model_id=detector.model_id, baseline_score_fake=original["score_fake"],
                                  baseline_pred_label=original["pred_label"])
                    write_line(clips_stream, result)
                    results.append(result)
                    write_json(out / "aggregate.json", summarize(selection, selected, results, baseline))
    except (Exception, KeyboardInterrupt) as error:
        failure = f"{type(error).__name__}: {error}"
        print(failure, file=sys.stderr, flush=True)
    summary = summarize(selection, selected, results, baseline, failure)
    summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(out / "aggregate.json", summary)
    (out / "report.md").write_text(
        "# Native 全帧滑窗复检\n\n"
        "逐个 8 帧窗口推理，覆盖所有原始帧；不是整段视频一次前向。原始基线文件未修改。\n\n"
        f"- 已完成复检：{summary['completed_clips']}/{summary['selected_clips']} 条。\n"
        f"- 原基线漏检 AI：选中 {selection['false_negatives_selected']} 条，完整复检 {summary['fully_rechecked_false_negatives']} 条，检出 {summary['recovered_false_negatives']} 条。\n"
        f"- 真实对照：选中 {selection['real_controls_selected']} 条，跨数据集 {selection['cross_dataset_controls']} 条，不足 {selection['real_control_shortfall']} 条。\n"
        f"- 完整复检对照中的误报：基线 {summary['baseline_false_positives_on_paired_controls']}，复检 {summary['recheck_false_positives_on_paired_controls']}；新增误报 {summary['new_false_alarms_on_paired_controls']}。\n\n"
        "最大窗口分数用于聚合判定，未经整段视频概率校准；增加窗口可能增加误报。以上是针对漏检样本及所选真实对照的复检结果，不能作为随机测试集准确率。\n\n"
        "完整的每窗口帧索引、分数及错误见 windows.jsonl；每视频覆盖率和聚合见 clips.jsonl；统计和未完成数量见 aggregate.json。\n",
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
