#!/usr/bin/env python3
"""Offline audit of downloaded expanded baselines and separate frame-coverage rechecks.

No inference, media decoding or networking. Reuses evaluate.py for normalization,
confusion counts and denominators. Adjacent run/selection/sample/window logs are
required for recovery/harm verification. Recorded window inputs and scores are
audited independently of their aggregates; GPU tensors are not inspected.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import evaluate as evaluation


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def stats(values, expected):
    valid = [v for v in values if finite(v) and v >= 0]
    return {"n_expected": expected, "n_recorded": len(valid), "n_missing_or_invalid": expected - len(valid),
            "min": min(valid) if valid else None, "median": statistics.median(valid) if valid else None,
            "mean": statistics.mean(valid) if valid else None, "max": max(valid) if valid else None,
            "sum": sum(valid) if valid else None}


def read_input(path):
    """Keep structural errors visible; never select an arbitrary duplicate row."""
    path = Path(path)
    rows, errors = [], []
    if not path.is_file():
        return rows, [{"kind": "missing_file", "file": str(path)}]
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Expected JSON object")
            rows.append(row)
        except (ValueError, json.JSONDecodeError) as exc:
            errors.append({"kind": "invalid_jsonl", "line": line_number, "error": str(exc)})
    return rows, errors


def grouped_input(rows):
    groups, invalid = defaultdict(list), []
    for i, row in enumerate(rows, 1):
        sid = row.get("sample_id")
        if not isinstance(sid, str) or not sid:
            invalid.append(i)
        else:
            groups[sid].append(row)
    return groups, invalid


def row_threshold(row, fallback):
    provenance = row.get("provenance") or {}
    if not isinstance(provenance, dict) or not isinstance(provenance.get("settings", {}), dict):
        return None
    return provenance.get("settings", {}).get("threshold", provenance.get("threshold", fallback))


def normalization(row, truth, threshold):
    result = evaluation.normalize_prediction(row, truth, threshold)
    if result["status"] == "ok" and result["score_fake"] is not None:
        declared = row_threshold(row, threshold)
        if not finite(declared) or not 0 <= declared <= 1:
            return evaluation.invalid("Invalid declared score threshold")
        if result["pred_label"] != int(result["score_fake"] >= declared):
            return evaluation.invalid("pred_label disagrees with score and declared threshold")
    return result


def telemetry(rows):
    durations, sampled, unique_sampled, fractions, latencies = [], [], [], [], []
    for row in rows:
        latencies.append(row.get("latency_s"))
        meta = row.get("diagnostics") or row.get("video_metadata") or {}
        total = meta.get("source_total_frames", meta.get("total_frames"))
        fps = meta.get("source_fps")
        indices = meta.get("sampled_frame_indices", meta.get("selected_frame_indices"))
        valid_indices = isinstance(indices, list) and all(type(i) is int and i >= 0 for i in indices)
        valid_total = type(total) is int and total > 0
        if valid_indices and valid_total and any(i >= total for i in indices):
            valid_indices = False
        durations.append(total / fps if valid_total and finite(fps) and fps > 0 else None)
        sampled.append(len(indices) if valid_indices else None)
        unique_sampled.append(len(set(indices)) if valid_indices else None)
        fractions.append(len(set(indices)) / total if valid_indices and valid_total else None)
    return {"latency_s": stats(latencies, len(rows)), "estimated_source_duration_s": stats(durations, len(rows)),
            "sampled_frames": stats(sampled, len(rows)), "distinct_sampled_frames": stats(unique_sampled, len(rows)),
            "distinct_original_frame_fraction": stats(fractions, len(rows)),
            "note": "Duration is frames / average FPS, not an independently decoded PTS duration. Latencies are recorded adapter values, not a new benchmark."}


def audit_baseline(manifest, name, path, manifest_sha, threshold):
    truth = evaluation.validate_manifest(manifest)
    rows, parse_errors = read_input(path)
    groups, invalid_id_rows = grouped_input(rows)
    duplicates = {sid: len(rs) for sid, rs in groups.items() if len(rs) > 1}
    unexpected = sorted(set(groups) - set(truth))
    outcomes, original = [], {}
    for sid, item in truth.items():
        matches = groups.get(sid, [])
        if len(matches) > 1:
            result = evaluation.invalid("Duplicate baseline sample ID; all competing rows are quarantined")
        else:
            row = matches[0] if matches else None
            result = normalization(row, item, threshold)
            if row is not None:
                original[sid] = row
                provenance = row.get("provenance") or {}
                recorded_sha = provenance.get("manifest_sha256") if isinstance(provenance, dict) else None
                if recorded_sha is not None and recorded_sha != manifest_sha:
                    result = evaluation.invalid("Prediction manifest SHA256 differs from locked manifest")
        declared = row_threshold(original[sid], threshold) if sid in original else threshold
        outcomes.append({"model": name, "sample_id": sid, "dataset": item["dataset"], "true_label": item["label"],
                         "threshold": declared if finite(declared) and 0 <= declared <= 1 else None, **result})
    datasets = sorted({r["dataset"] for r in manifest})
    metrics = [evaluation.summarize(name, ds, [r for r in outcomes if r["dataset"] == ds]) for ds in datasets]
    extras = {}
    for ds in datasets:
        subset = [r for r in outcomes if r["dataset"] == ds]
        valid_rows = [original[r["sample_id"]] for r in subset if r["status"] == "ok"]
        extras[ds] = {"valid_prediction_telemetry": telemetry(valid_rows),
                      "attempted_unique_row_latency_s": stats([original[r["sample_id"]].get("latency_s") for r in subset if r["sample_id"] in original], len(subset)),
                      "duplicate_sample_ids": [sid for sid in duplicates if sid in truth and truth[sid]["dataset"] == ds],
                      "false_negative_ids": [r["sample_id"] for r in subset if r["status"] == "ok" and (r["true_label"], r["pred_label"]) == (1, 0)],
                      "false_positive_ids": [r["sample_id"] for r in subset if r["status"] == "ok" and (r["true_label"], r["pred_label"]) == (0, 1)]}
    structural = {"parsed_rows": len(rows), "parse_errors": parse_errors, "invalid_sample_id_rows": invalid_id_rows,
                  "duplicate_sample_ids": duplicates, "duplicate_extra_rows": sum(n - 1 for n in duplicates.values()),
                  "unexpected_sample_ids": unexpected, "unexpected_rows": sum(len(groups[sid]) for sid in unexpected)}
    return {"model": name, "input": str(path), "input_sha256": digest(path) if Path(path).is_file() else None,
            "input_audit": structural, "metrics": metrics, "outcomes": outcomes, "telemetry_by_dataset": extras}, original


def full_coverage_valid(row):
    if row.get("coverage_complete") is not True or row.get("error") is not None:
        return False
    if "coverage" in row:  # Defaker compact interval representation.
        coverage, decode = row["coverage"], row.get("decode", {})
        if not isinstance(coverage, dict) or not isinstance(decode, dict):
            return False
        total = coverage.get("total_frames")
        return (type(total) is int and total > 0 and coverage.get("covered_frames") == total and
                coverage.get("complete") is True and coverage.get("uncovered_intervals_half_open") == [] and
                decode.get("decode_complete") is True and decode.get("decoded_frames") == total and row.get("window_errors") == 0)
    total, indices = row.get("total_original_frames"), row.get("scored_frame_indices")
    return (type(total) is int and total > 0 and isinstance(indices, list) and len(indices) == total and
            all(type(v) is int and v == i for i, v in enumerate(indices)) and
            type(row.get("planned_windows")) is int and row["planned_windows"] > 0 and row.get("valid_windows") == row["planned_windows"] and
            row.get("all_original_frames_scored") is True and row.get("all_windows_succeeded") is True)


def recorded_window_plan(total, run, defaker):
    """Reconstruct the frozen runner's ranges; no source video or tensor is read."""
    size = run.get("window_frames" if defaker else "window_size")
    stride = run.get("stride")
    if (type(total) is not int or total < 1 or type(size) is not int or
            type(stride) is not int or not 1 <= stride <= size or
            (not defaker and (size != 8 or stride not in (4, 8)))):
        raise ValueError("Invalid/missing recorded window size, stride or source frame count")
    if defaker:
        starts = list(range(0, max(0, total - size + 1), stride))
        if not starts:
            starts = [0]
        elif starts[-1] + size < total:
            starts.append(starts[-1] + stride)
    else:
        tail = max(0, total - size)
        starts = list(range(0, tail + 1, stride))
        if starts[-1] != tail:
            starts.append(tail)
    return [(start, min(start + size, total)) for start in starts]


def audit_recorded_windows(rows, aggregate, item, run, defaker, threshold):
    """Recompute frame coverage and max score from raw successful window rows.

    This proves consistency of the downloaded logs, not that their claimed input
    tensors were processed by a GPU. Decoder completion remains a logged claim.
    """
    if not finite(threshold) or not 0 <= threshold <= 1:
        return {"status": "invalid_window_evidence", "issues": [{"error": "Invalid run threshold"}],
                "raw_window_rows": len(rows), "coverage_complete": False, "recomputed_max_score_fake": None}
    coverage = aggregate.get("coverage")
    total = (coverage.get("total_frames") if isinstance(coverage, dict) else None) if defaker else aggregate.get("total_original_frames")
    issues, valid_ranges, scores = [], [], []
    try:
        plan = recorded_window_plan(total, run, defaker)
    except ValueError as exc:
        return {"status": "invalid_window_evidence", "issues": [{"error": str(exc)}],
                "raw_window_rows": len(rows), "coverage_complete": False, "recomputed_max_score_fake": None}
    indices = [row.get("window_index") for row in rows]
    if indices != list(range(len(plan))) or any(type(i) is not int for i in indices):
        issues.append({"error": "Missing, duplicate, unordered or extra window indices", "expected_windows": len(plan), "observed_indices": indices})
    for ordinal, row in enumerate(rows):
        reasons = []
        number, frames = row.get("window_index"), row.get("frame_indices")
        valid_number = type(number) is int and 0 <= number < len(plan)
        if not valid_number:
            reasons.append("invalid_window_index")
        valid_frames = (isinstance(frames, list) and bool(frames) and
                        all(type(i) is int and 0 <= i < total for i in frames) and
                        all(b == a + 1 for a, b in zip(frames, frames[1:])))
        if not valid_frames:
            reasons.append("invalid_or_nonconsecutive_frame_indices")
        elif not valid_number or (frames[0], frames[-1] + 1) != plan[number]:
            reasons.append("frame_indices_differ_from_frozen_window_plan")
        raw_total = row.get("source_total_frames" if defaker else "total_original_frames")
        if type(raw_total) is not int or raw_total != total:
            reasons.append("window_source_frame_count_disagrees")
        if row.get("dataset") != item["dataset"] or type(row.get("true_label")) is not int or row["true_label"] != item["label"]:
            reasons.append("window_truth_or_dataset_disagrees")
        score, predicted = row.get("score_fake"), row.get("pred_label")
        if (row.get("error") is not None or not finite(score) or not 0 <= score <= 1 or
                type(predicted) is not int or predicted != int(score >= threshold)):
            reasons.append("failed_or_invalid_window_prediction")
        meta = row.get("diagnostics" if defaker else "video_metadata")
        observed = meta.get("sampled_frame_indices" if defaker else "selected_frame_indices") if isinstance(meta, dict) else None
        if observed != frames or observed is None:
            reasons.append("adapter_recorded_input_indices_disagree_or_missing")
        if defaker and valid_frames and row.get("frame_interval_half_open") != [frames[0], frames[-1] + 1]:
            reasons.append("window_interval_disagrees_with_indices")
        if reasons:
            issues.append({"raw_row": ordinal, "window_index": number, "errors": reasons})
        else:
            valid_ranges.append((frames[0], frames[-1] + 1)); scores.append(score)
    end, covered, gaps = 0, 0, []
    for start, stop in sorted(valid_ranges):
        if start > end:
            gaps.append([end, start])
        covered += max(0, stop - max(start, end)); end = max(end, stop)
    if end < total:
        gaps.append([end, total])
    maximum = max(scores) if scores else None
    if not scores or aggregate.get("score_fake") != maximum:
        issues.append({"error": "Aggregate score differs from maximum raw valid window score", "recomputed": maximum})
    count_fields = {"window_count": len(plan), "window_errors": 0} if defaker else {
        "planned_windows": len(plan), "attempted_windows": len(rows), "valid_windows": len(plan), "failed_windows": 0}
    for key, expected in count_fields.items():
        if type(aggregate.get(key)) is not int or aggregate[key] != expected:
            issues.append({"error": "Aggregate window count disagrees", "field": key, "expected": expected, "recorded": aggregate.get(key)})
    complete = bool(not issues and covered == total and not gaps and len(scores) == len(plan))
    return {"status": "recorded_windows_verified" if complete else "invalid_window_evidence", "issues": issues,
            "source_total_frames": total, "raw_window_rows": len(rows), "expected_windows": len(plan),
            "valid_window_rows": len(scores), "recomputed_covered_frames": covered,
            "recomputed_uncovered_intervals_half_open": gaps, "coverage_complete": complete,
            "recomputed_max_score_fake": maximum}


def audit_recheck(name, summary_path, manifest, baseline, manifest_sha, threshold):
    result = {"model": name, "excluded_from_baseline": True, "scope": "Selected baseline false negatives and real controls only; no population accuracy or calibrated video probability."}
    summary_path = Path(summary_path)
    if not summary_path.is_file():
        return {**result, "status": "missing_summary", "path": str(summary_path)}
    summary = json.loads(summary_path.read_text())
    defaker = "false_negatives_recovered" in summary or summary_path.name == "summary.json"
    selected_path = summary_path.parent / ("selected_manifest.jsonl" if defaker else "selected-manifest.jsonl")
    samples_path = summary_path.parent / ("samples.jsonl" if defaker else "clips.jsonl")
    run_path = summary_path.parent / "run.json"
    windows_path = summary_path.parent / "windows.jsonl"
    result.update(source_summary_sha256=digest(summary_path), source_summary_status=summary.get("status"),
                  source_claims={k: v for k, v in summary.items() if type(v) in (int, float, bool) or v is None})
    missing_files = [p.name for p in (selected_path, samples_path, run_path, windows_path) if not p.is_file()]
    if missing_files:
        return {**result, "status": "summary_only_not_independently_verified", "missing_detail_files": missing_files}
    run = json.loads(run_path.read_text())
    if baseline["input_sha256"] is None or run.get("manifest_sha256") != manifest_sha or run.get("baseline_predictions_sha256") != baseline["input_sha256"]:
        return {**result, "status": "rejected_provenance", "error": "Recheck source manifest/baseline SHA does not match these downloaded inputs"}
    selected, selection_errors = read_input(selected_path)
    returned, parse_errors = read_input(samples_path)
    window_rows, window_parse_errors = read_input(windows_path)
    window_groups, invalid_window_ids = defaultdict(list), []
    for number, row in enumerate(window_rows, 1):
        sid = row.get("sample_id" if defaker else "source_sample_id")
        if not isinstance(sid, str) or not sid:
            invalid_window_ids.append(number)
        else:
            window_groups[sid].append(row)
    selected_groups, selected_invalid_ids = grouped_input(selected)
    returned_groups, returned_invalid_ids = grouped_input(returned)
    truth = evaluation.validate_manifest(manifest)
    original = {r["sample_id"]: r for r in baseline["outcomes"]}
    selection_issues = list(selection_errors)
    if selected_invalid_ids or any(len(rs) != 1 for rs in selected_groups.values()):
        selection_issues.append({"error": "Invalid or duplicate selected IDs"})
    checks = []
    for sid, selected_rows in selected_groups.items():
        item = truth.get(sid)
        before = original.get(sid)
        if item is None or before is None or before["status"] != "ok":
            selection_issues.append({"sample_id": sid, "error": "Selection has no valid matching baseline"})
            continue
        chosen = selected_rows[0]
        if len(selected_rows) != 1 or chosen.get("label") != item["label"] or chosen.get("dataset") != item["dataset"]:
            selection_issues.append({"sample_id": sid, "error": "Selected truth/dataset differs or ID is duplicated"})
            continue
        if item["label"] == 1 and before["pred_label"] != 0:
            selection_issues.append({"sample_id": sid, "error": "Selected AI video was not a baseline false negative"})
            continue
        role = "false_negative" if item["label"] else "true_negative_control" if before["pred_label"] == 0 else "baseline_false_positive_control"
        after = returned_groups.get(sid, [])
        normalized = evaluation.normalize_prediction(after[0], item, threshold) if len(after) == 1 else None
        error = "missing" if not after else "duplicate" if len(after) > 1 else None
        window_audit = audit_recorded_windows(window_groups.get(sid, []), after[0], item, run, defaker, run.get("threshold", threshold)) if len(after) == 1 else None
        valid = (len(after) == 1 and normalized["status"] == "ok" and full_coverage_valid(after[0]) and
                 window_audit["coverage_complete"])
        if len(after) == 1 and valid:
            score, pred = normalized["score_fake"], normalized["pred_label"]
            declared = after[0].get("threshold", run.get("threshold", threshold))
            if not finite(declared) or not 0 <= declared <= 1 or score is None or pred != int(score >= declared):
                valid, error = False, "invalid_score_threshold"
            if declared != before["threshold"]:
                valid, error = False, "threshold_changed_from_baseline"
            expected_before = after[0].get("original_pred_label", after[0].get("baseline_pred_label"))
            if expected_before is not None and expected_before != before["pred_label"]:
                valid, error = False, "original_prediction_disagrees"
        if len(after) == 1 and not valid and error is None:
            error = "invalid_or_incomplete_coverage"
        checks.append({"sample_id": sid, "dataset": item["dataset"], "role": role, "true_label": item["label"],
                       "baseline_pred_label": before["pred_label"], "status": "ok" if valid else error,
                       "recheck_pred_label": normalized["pred_label"] if valid else None,
                       "score_fake": normalized["score_fake"] if valid else None,
                       "latency_s": after[0].get("latency_s") if len(after) == 1 else None,
                       "recorded_window_audit": window_audit})
    unexpected = sorted(set(returned_groups) - set(selected_groups))
    unexpected_window_ids = sorted(set(window_groups) - set(selected_groups))
    metrics = []
    for ds in sorted({r["dataset"] for r in manifest}):
        all_fn = {r["sample_id"] for r in baseline["outcomes"] if r["dataset"] == ds and r["status"] == "ok" and (r["true_label"], r["pred_label"]) == (1, 0)}
        rows = [r for r in checks if r["dataset"] == ds]
        complete = [r for r in rows if r["status"] == "ok"]
        fns = [r for r in complete if r["role"] == "false_negative"]
        tns = [r for r in complete if r["role"] == "true_negative_control"]
        controls = [r for r in complete if r["true_label"] == 0]
        recovered = [r["sample_id"] for r in fns if r["recheck_pred_label"] == 1]
        harmed = [r["sample_id"] for r in tns if r["recheck_pred_label"] == 1]
        metrics.append({"dataset": ds, "n_selected": len(rows), "n_valid_full_coverage": len(complete),
                        "n_missing_or_failed_or_duplicate": len(rows) - len(complete), "n_baseline_false_negatives": len(all_fn),
                        "n_selected_false_negatives": sum(r["role"] == "false_negative" for r in rows),
                        "baseline_false_negative_ids_not_selected": sorted(all_fn - set(selected_groups)),
                        "n_completed_false_negatives": len(fns), "n_recovered_false_negatives": len(recovered),
                        "n_still_missed_false_negatives": len(fns) - len(recovered),
                        "recovery_rate_on_completed_false_negatives": evaluation.divide(len(recovered), len(fns)),
                        "recovery_lower_bound_on_all_baseline_false_negatives": evaluation.divide(len(recovered), len(all_fn)),
                        "recovery_upper_bound_on_all_baseline_false_negatives": evaluation.divide(len(recovered) + len(all_fn) - len(fns), len(all_fn)),
                        "n_selected_real_controls": sum(r["true_label"] == 0 for r in rows),
                        "n_completed_real_controls": len(controls), "n_completed_true_negative_controls": len(tns),
                        "n_harmed_true_negative_controls": len(harmed), "tn_harm_rate_on_completed_tn_controls": evaluation.divide(len(harmed), len(tns)),
                        "n_baseline_fp_among_completed_real_controls": sum(r["baseline_pred_label"] == 1 for r in controls),
                        "n_recheck_fp_among_completed_real_controls": sum(r["recheck_pred_label"] == 1 for r in controls),
                        "recovered_ids": recovered, "harmed_true_negative_ids": harmed,
                        "completed_sample_latency_s": stats([r["latency_s"] for r in complete], len(complete))})
    total = lambda key: sum(r[key] for r in metrics)
    expected_claims = ({"selected_samples": len(selected), "returned_samples": len(returned), "valid_full_coverage_samples": total("n_valid_full_coverage"), "false_negatives_completed": total("n_completed_false_negatives"),
                        "false_negatives_recovered": total("n_recovered_false_negatives"), "true_negative_controls_completed": total("n_completed_true_negative_controls"),
                        "controls_new_false_positives": total("n_harmed_true_negative_controls")} if defaker else
                       {"selected_clips": len(selected), "completed_clips": total("n_valid_full_coverage"), "fully_rechecked_false_negatives": total("n_completed_false_negatives"),
                        "recovered_false_negatives": total("n_recovered_false_negatives"), "fully_rechecked_real_controls": total("n_completed_real_controls"),
                        "new_false_alarms_on_paired_controls": total("n_harmed_true_negative_controls")})
    disagreements = {key: {"source_summary": summary.get(key), "recomputed": value} for key, value in expected_claims.items() if summary.get(key) != value}
    issues = bool(summary.get("status") != "complete" or selection_issues or parse_errors or returned_invalid_ids or unexpected or disagreements or window_parse_errors or invalid_window_ids or unexpected_window_ids or any(r["status"] != "ok" for r in checks) or any(r["baseline_false_negative_ids_not_selected"] for r in metrics))
    result.update(status="partial_or_inconsistent" if issues else "independently_verified", metrics=metrics, sample_audit=checks,
                  selection_errors=selection_issues, parse_errors=parse_errors, invalid_returned_id_rows=returned_invalid_ids,
                  duplicate_returned_sample_ids={sid: len(rs) for sid, rs in returned_groups.items() if len(rs) > 1},
                  unexpected_returned_sample_ids=unexpected, summary_count_disagreements=disagreements,
                  window_input_audit={"parsed_rows": len(window_rows), "parse_errors": window_parse_errors,
                                      "invalid_source_id_rows": invalid_window_ids, "unexpected_source_sample_ids": unexpected_window_ids},
                  detail_evidence=[{"file": p.name, "sha256": digest(p)} for p in (selected_path, samples_path, run_path, windows_path)],
                  note="Frame coverage, frozen window plan and maximum score are recomputed from raw window logs and checked against per-video claims. This audits recorded evidence only: video decoding and actual GPU input tensors are not independently observed or re-executed; max over windows remains exploratory.")
    return result


def retained_check(manifest, prior_manifest_path, baseline, prior_prediction_path, current_rows, threshold, tolerance):
    """Compare matching original videos, keeping repetition separate from sample size."""
    earlier = evaluation.read_jsonl(prior_manifest_path)
    prior, prior_rows = audit_baseline(earlier, baseline["model"], prior_prediction_path, digest(prior_manifest_path), threshold)
    truth = evaluation.validate_manifest(manifest)
    old_truth = evaluation.validate_manifest(earlier)
    old = {r["sample_id"]: r for r in prior["outcomes"]}
    current = {r["sample_id"]: r for r in baseline["outcomes"]}
    comparisons, excluded = [], []
    signature_keys = ("settings", "adapter_version", "adapter_file_sha256", "score_method", "protocol", "requested_revision", "local_config_sha256", "chat_template_sha256", "checkpoint_sha256", "upstream_revision", "base_config_sha256", "threshold")
    for sid, before in old.items():
        if sid not in truth:
            excluded.append({"sample_id": sid, "reason": "Original sample absent from expanded manifest"})
            continue
        for key in ("dataset", "label", "sha256"):
            if truth[sid].get(key) != old_truth[sid].get(key) or (key == "sha256" and not truth[sid].get(key)):
                excluded.append({"sample_id": sid, "reason": "Original video identity changed or lacks hash", "field": key})
                break
        else:
            after = current[sid]
            if before["status"] != "ok" or after["status"] != "ok":
                excluded.append({"sample_id": sid, "reason": "Prior or current prediction unavailable/invalid"})
                continue
            before_score, after_score = before["score_fake"], after["score_fake"]
            delta = after_score - before_score if before_score is not None and after_score is not None else None
            before_prov = prior_rows[sid].get("provenance", {})
            after_prov = current_rows[sid].get("provenance", {})
            config_changes = [key for key in signature_keys if before_prov.get(key) != after_prov.get(key)]
            comparisons.append({"sample_id": sid, "dataset": truth[sid]["dataset"], "video_sha256": truth[sid]["sha256"],
                                "prior_pred_label": before["pred_label"], "current_pred_label": after["pred_label"],
                                "label_equal": before["pred_label"] == after["pred_label"], "prior_score_fake": before_score,
                                "current_score_fake": after_score, "score_delta": delta,
                                "score_exactly_equal": delta == 0 if delta is not None else None,
                                "score_within_tolerance": abs(delta) <= tolerance if delta is not None else None,
                                "configuration_fields_changed": config_changes})
    return {"model": baseline["model"], "n_prior_samples": len(earlier), "n_compared": len(comparisons), "n_unresolved": len(excluded),
            "n_labels_equal": sum(r["label_equal"] for r in comparisons), "label_changed_ids": [r["sample_id"] for r in comparisons if not r["label_equal"]],
            "n_scores_exactly_equal": sum(r["score_exactly_equal"] is True for r in comparisons),
            "score_tolerance": tolerance, "score_changed_beyond_tolerance_ids": [r["sample_id"] for r in comparisons if r["score_within_tolerance"] is False],
            "max_absolute_score_delta": max((abs(r["score_delta"]) for r in comparisons if r["score_delta"] is not None), default=None),
            "configuration_changed_ids": [r["sample_id"] for r in comparisons if r["configuration_fields_changed"]],
            "prior_manifest_sha256": digest(prior_manifest_path), "prior_predictions_sha256": prior["input_sha256"],
            "excluded": excluded, "comparisons": comparisons, "note": "Repeated predictions on retained videos are a consistency check, not new independent test samples. Score changes are reported, not silently relabeled as failures or corrected."}


def percent(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def render(report):
    lines = ["# 扩展样本独立分析", "", f"锁定视频 {report['n_manifest_samples']} 条，模型 {len(report['baselines'])} 个，基线应有预测 {report['n_expected_baseline_predictions']} 条。状态：`{report['status']}`。",
             "", "基线与全帧复检分开统计；复检不改写原始预测、阈值或基线成绩。", "", "## 基线", "",
             "| 模型 | 数据集 | 有效/应有 | 错误或缺失 | TP / FN | TN / FP | AI召回 | 真实误报率 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for baseline in report["baselines"]:
        for row in baseline["metrics"]:
            real = f"{row.get('true_negatives', 0)} / {row.get('false_positives', 0)}" if row["n_expected_real"] else "无真实样本"
            lines.append(f"| {baseline['model']} | {row['dataset']} | {row['n_valid']}/{row['n_expected']} | {row['n_errors']} | {row['true_positives']} / {row['false_negatives']} | {real} | {percent(row['ai_recall'])} | {percent(row.get('false_positive_rate'))} |")
        audit = baseline["input_audit"]
        lines.extend(["", f"{baseline['model']} 输入审计：重复 ID {len(audit['duplicate_sample_ids'])} 个，额外重复行 {audit['duplicate_extra_rows']} 条，清单外 ID {len(audit['unexpected_sample_ids'])} 个，解析错误 {len(audit['parse_errors'])} 项，非法 ID 行 {len(audit['invalid_sample_id_rows'])} 条。"])
    lines.extend(["", "条件指标只使用有效预测，错误和缺失单独列示；JSON 同时提供保留所有应有样本的召回上下界。FilmBench 全为 AI，不报告二分类准确率或真实误报率。", "", "## 采样与延迟", "",
                  "| 模型 | 数据集 | 有记录视频时长 / 有效数 | 时长均值（秒） | 抽帧数均值 | 延迟均值（秒） |",
                  "|---|---|---:|---:|---:|---:|"])
    fmt = lambda value: "—" if value is None else f"{value:.3f}"
    for baseline in report["baselines"]:
        for ds, extra in baseline["telemetry_by_dataset"].items():
            t = extra["valid_prediction_telemetry"]; duration = t["estimated_source_duration_s"]
            lines.append(f"| {baseline['model']} | {ds} | {duration['n_recorded']}/{duration['n_expected']} | {fmt(duration['mean'])} | {fmt(t['sampled_frames']['mean'])} | {fmt(t['latency_s']['mean'])} |")
    lines.extend(["", "时长由总帧数/平均帧率估计；各模型与视频的抽帧、空间处理不同，不能把这些延迟当作同条件性能排名。JSON 另列唯一抽帧数、源帧覆盖比例、缺失字段和延迟分布。", "", "## 独立全帧复检", ""])
    for result in report["rechecks"]:
        lines.extend([f"### {result['model']}", "", f"核验状态：`{result['status']}`。"])
        if "metrics" not in result:
            lines.extend(["", "逐视频复检证据不齐或来源不匹配，不能把来源汇总数当作已独立核验的结果。", ""])
            continue
        lines.extend(["", "| 数据集 | 完整复检 / 选中 | 漏检恢复 / 完整复检FN | 基线FN未选中 | 新误伤 / 完整复检TN对照 |", "|---|---:|---:|---:|---:|"])
        for r in result["metrics"]:
            harm = f"{r['n_harmed_true_negative_controls']} / {r['n_completed_true_negative_controls']}" if r["n_completed_true_negative_controls"] else "无可评估TN对照"
            lines.append(f"| {r['dataset']} | {r['n_valid_full_coverage']}/{r['n_selected']} | {r['n_recovered_false_negatives']}/{r['n_completed_false_negatives']} | {len(r['baseline_false_negative_ids_not_selected'])} | {harm} |")
        lines.append("")
    if report.get("retained_sample_checks"):
        lines.extend(["## 原固定样本的一致性", ""])
        for check in report["retained_sample_checks"]:
            lines.extend([f"- {check['model']}：原 {check['n_prior_samples']} 条中可核对 {check['n_compared']} 条，未解决 {check['n_unresolved']} 条；标签一致 {check['n_labels_equal']} 条，分数完全一致 {check['n_scores_exactly_equal']} 条，超过容差 {check['score_tolerance']} 的变化 {len(check['score_changed_beyond_tolerance_ids'])} 条，模型配置变化 {len(check['configuration_changed_ids'])} 条。"])
        lines.append("")
    lines.extend(["## 解读限制", "", "- 原有 30 条属于扩展 300 条的子集，不能合计为 330 个独立样本。", "- FilmBench 为配对提示词视频，来源组和生成器分布保存在清单中；配对视频不等于独立故事。", "- FN 定向复检与 TN 对照属于事后分析。增加窗口并取最大值可能同时提高检出和误报，不能当作新的整体测试准确率。", "- 本工具只读取下载后的结果、状态和收据；没有重跑推理、解码视频或重新测量耗时。", ""])
    return "\n".join(lines)


def named_paths(items):
    parsed = {}
    for value in items:
        name, path = value.split("=", 1)
        if not name or name in parsed:
            raise ValueError("Model names must be nonempty and unique")
        parsed[name] = Path(path)
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--predictions", nargs="+", required=True, metavar="MODEL=JSONL")
    parser.add_argument("--rechecks", nargs="*", default=[], metavar="MODEL=SUMMARY_JSON")
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--expected-samples", type=int, default=300)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--prior-manifest", type=Path)
    parser.add_argument("--prior-predictions", nargs="*", default=[], metavar="MODEL=JSONL")
    parser.add_argument("--score-tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    if not finite(args.threshold) or not 0 <= args.threshold <= 1:
        parser.error("Threshold must be finite and in [0, 1]")
    manifest = evaluation.read_jsonl(args.manifest)
    evaluation.validate_manifest(manifest)
    if len(manifest) != args.expected_samples:
        parser.error("Locked manifest sample count differs from --expected-samples")
    paths, rechecks = named_paths(args.predictions), named_paths(args.rechecks)
    prior_paths = named_paths(args.prior_predictions)
    if bool(args.prior_manifest) != bool(prior_paths) or set(prior_paths) - set(paths):
        parser.error("Provide --prior-manifest and matching --prior-predictions together")
    if not finite(args.score_tolerance) or args.score_tolerance < 0:
        parser.error("Score tolerance must be finite and nonnegative")
    if set(rechecks) - set(paths):
        parser.error("Recheck model must have a corresponding baseline input")
    manifest_sha = digest(args.manifest)
    baseline_pairs = [audit_baseline(manifest, name, path, manifest_sha, args.threshold) for name, path in paths.items()]
    baselines = [pair[0] for pair in baseline_pairs]
    fullcoverage = [audit_recheck(b['model'], rechecks[b['model']], manifest, b, manifest_sha, args.threshold) if b['model'] in rechecks else {"model": b['model'], "status": "not_provided", "excluded_from_baseline": True} for b in baselines]
    issues = any(any(r["status"] != "ok" for r in b["outcomes"]) or any(b["input_audit"][key] for key in ("parse_errors", "invalid_sample_id_rows", "duplicate_sample_ids", "unexpected_sample_ids")) for b in baselines)
    issues = issues or any(r["status"] != "independently_verified" for r in fullcoverage)
    result = {"schema_version": 1, "status": "partial_or_issues" if issues else "complete", "manifest_sha256": manifest_sha,
              "n_manifest_samples": len(manifest), "n_expected_baseline_predictions": len(manifest) * len(paths),
              "baselines": baselines, "rechecks": fullcoverage,
              "retained_sample_checks": [retained_check(manifest, args.prior_manifest, baseline, prior_paths[baseline['model']], originals, args.threshold, args.score_tolerance) for baseline, originals in baseline_pairs if baseline['model'] in prior_paths],
              "source_group_counts": {ds: len({r.get('source_group') for r in manifest if r['dataset'] == ds}) for ds in sorted({r['dataset'] for r in manifest})},
              "source_group_note": "Opaque GenBuster filenames do not establish semantic source independence.",
              "baseline_metrics_implementation": "evaluate.normalize_prediction and evaluate.summarize; extra audit rejects duplicate and threshold-inconsistent rows", "baseline_metrics_changed_by_rechecks": False}
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (args.outdir / "summary.md").write_text(render(result))
    evaluation.csv_write(args.outdir / "baseline-metrics.csv", [r for b in baselines for r in b["metrics"]],
                         ["model", "dataset", "n_expected", "n_valid", "n_errors", "true_positives", "false_negatives", "true_negatives", "false_positives", "ai_recall", "false_positive_rate", "coverage", "error_counts"])
    print(json.dumps({"status": result["status"], "expected_baseline_predictions": result["n_expected_baseline_predictions"], "summary": str(args.outdir / 'summary.md')}))
    return int(issues)


if __name__ == "__main__":
    raise SystemExit(main())
