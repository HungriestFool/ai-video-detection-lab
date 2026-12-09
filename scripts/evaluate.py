#!/usr/bin/env python3
"""Audit detector JSONL against one authoritative labelled video manifest.

Writes per-dataset metrics and every sample outcome; does not rank models.
Ground truth always comes from the manifest, never from a prediction's label.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: JSON object required")
            rows.append(row)
    return rows


def indexed_rows(rows, *, name):
    indexed = {}
    for row in rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"{name}: nonempty string sample_id required")
        if sample_id in indexed:
            raise ValueError(f"{name}: duplicate sample_id {sample_id}")
        indexed[sample_id] = row
    return indexed


def validate_manifest(rows):
    if not rows:
        raise ValueError("Manifest is empty")
    indexed = indexed_rows(rows, name="manifest")
    for row in rows:
        if type(row.get("label")) is not int or row["label"] not in (0, 1):
            raise ValueError(f"manifest: label must be integer 0/1 for {row['sample_id']}")
        if not isinstance(row.get("dataset"), str) or not row["dataset"]:
            raise ValueError(f"manifest: dataset required for {row['sample_id']}")
    return indexed


def invalid(message):
    return {"status": "invalid_prediction", "error": message, "pred_label": None, "score_fake": None}


def normalize_prediction(prediction, truth, threshold):
    if prediction is None:
        return {"status": "missing", "error": "No prediction row for expected sample", "pred_label": None, "score_fake": None}
    if prediction.get("error") is not None:
        error = prediction["error"]
        return {"status": "model_error", "error": error if isinstance(error, str) else json.dumps(error, ensure_ascii=False),
                "pred_label": None, "score_fake": None}
    if "dataset" in prediction and prediction["dataset"] != truth["dataset"]:
        return invalid("Prediction dataset disagrees with manifest")
    if "true_label" in prediction and prediction["true_label"] is not None:
        actual = prediction["true_label"]
        if type(actual) is not int or actual != truth["label"]:
            return invalid("Prediction true_label disagrees with authoritative manifest")
    score = prediction.get("score_fake", prediction.get("score"))
    if score is not None:
        if type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 1:
            return invalid("AI score must be finite and between 0 and 1")
        score = float(score)
    predicted = prediction.get("pred_label")
    if predicted is not None:
        if type(predicted) is not int or predicted not in (0, 1):
            return invalid("pred_label must be integer 0 or 1")
    elif score is not None:
        predicted = int(score >= threshold)
    else:
        return invalid("Need pred_label or an AI score; legacy label is never ground truth or a fallback prediction")
    return {"status": "ok", "error": None, "pred_label": predicted, "score_fake": score}


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(model, dataset, outcomes):
    expected_labels = collections.Counter(r["true_label"] for r in outcomes)
    valid = [r for r in outcomes if r["status"] == "ok"]
    errors = [r for r in outcomes if r["status"] != "ok"]
    valid_labels = collections.Counter(r["true_label"] for r in valid)
    confusion = collections.Counter((r["true_label"], r["pred_label"]) for r in valid)
    tp, fn, fp, tn = (confusion[key] for key in ((1, 1), (1, 0), (0, 1), (0, 0)))
    error_ai = expected_labels[1] - valid_labels[1]
    result = {
        "model": model, "dataset": dataset,
        "n_expected": len(outcomes), "n_input_rows": sum(r["status"] != "missing" for r in outcomes),
        "n_valid": len(valid), "n_errors": len(errors),
        "n_expected_real": expected_labels[0], "n_expected_ai": expected_labels[1],
        "n_valid_real": valid_labels[0], "n_valid_ai": valid_labels[1],
        "coverage": divide(len(valid), len(outcomes)),
        "error_counts": dict(collections.Counter(r["status"] for r in errors)),
        "metric_denominator": "valid predictions only; missing/error/invalid rows are excluded and reported above",
        "evaluation_scope": "deployment smoke check; too few examples for a reliable model ranking",
        "ai_recall": divide(tp, tp + fn),
        "ai_recall_lower_bound": divide(tp, expected_labels[1]),
        "ai_recall_upper_bound": divide(tp + error_ai, expected_labels[1]),
    }
    # No accuracy, FPR, balanced accuracy or artificial negatives on AI-only data.
    if expected_labels[0] == 0:
        result.update({"task": "ai_only_recall", "true_positives": tp, "false_negatives": fn,
                       "metric_note": "All labels are AI. Only AI recall is identifiable; no specificity, accuracy comparison or AUROC."})
    else:
        result.update({
            "task": "mixed_binary" if expected_labels[1] else "real_only",
            "true_positives": tp, "false_negatives": fn, "false_positives": fp, "true_negatives": tn,
            "accuracy": divide(tp + tn, len(valid)),
            "balanced_accuracy": (divide(tp, tp + fn) + divide(tn, tn + fp)) / 2 if tp + fn and tn + fp else None,
            "false_positive_rate": divide(fp, tn + fp),
            "accuracy_lower_bound": divide(tp + tn, len(outcomes)),
            "accuracy_upper_bound": divide(tp + tn + len(errors), len(outcomes)),
            "metric_note": "Confusion matrix and metrics use valid predictions. Bounds retain all expected rows and cover unresolved errors.",
        })
    return result


def evaluate(manifest, predictions_by_model, *, threshold=0.5):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and between 0 and 1")
    truth = validate_manifest(manifest)
    if not predictions_by_model:
        raise ValueError("At least one model output is required")
    outcomes, metrics = [], []
    for model, rows in predictions_by_model.items():
        indexed = indexed_rows(rows, name=model)
        unexpected = set(indexed) - set(truth)
        if unexpected:
            raise ValueError(f"{model}: unexpected sample IDs: {', '.join(sorted(unexpected)[:10])}")
        by_dataset = collections.defaultdict(list)
        for sample_id, row in truth.items():
            outcome = {"model": model, "sample_id": sample_id, "dataset": row["dataset"], "true_label": row["label"],
                       **normalize_prediction(indexed.get(sample_id), row, threshold)}
            outcomes.append(outcome)
            by_dataset[row["dataset"]].append(outcome)
        metrics.extend(summarize(model, dataset, results) for dataset, results in by_dataset.items())
    report = {
        "schema_version": 1, "threshold_fallback": threshold,
        "n_manifest_samples": len(manifest), "n_models": len(predictions_by_model),
        "n_expected_predictions": len(manifest) * len(predictions_by_model),
        "n_valid_predictions": sum(r["status"] == "ok" for r in outcomes),
        "n_errors": sum(r["status"] != "ok" for r in outcomes),
        "notes": [
            "Ground truth is the manifest label. Prediction label is ignored; pred_label is used, or score_fake/score thresholded when pred_label is absent.",
            "Every expected sample has an outcome. Missing, invalid and failed predictions are reported explicitly; conditional metrics alone do not measure total deployment success.",
            "Lower/upper bounds assume unresolved predictions are all wrong/all correct. They are accounting bounds, not statistical confidence intervals.",
            "These small deployment checks are not a statistically reliable benchmark. No pooled accuracy or overall model ranking is reported.",
        ],
        "metrics": metrics, "outcomes": outcomes,
    }
    report["status"] = "complete" if not report["n_errors"] else "partial_with_errors"
    return report


def csv_write(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def percent(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def markdown_escape(text):
    return str(text).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def render_markdown(report):
    lines = ["# AI video detection smoke report", "",
             f"Expected {report['n_expected_predictions']} predictions from {report['n_models']} models on {report['n_manifest_samples']} videos. "
             f"Valid: {report['n_valid_predictions']}; missing, invalid or failed: {report['n_errors']}.", "",
             "Each dataset contains a small deployment sample. These results do not establish a reliable model ranking. "
             "All metrics below condition on valid predictions; valid/expected coverage remains visible. "
             "FilmBench contains only AI videos, so its accuracy, balanced accuracy and false-positive rate are not reported.", "",
             "| Model | Dataset | Valid / expected | Errors | Accuracy | Balanced accuracy | False positive rate | AI recall | AI recall bounds including errors |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in report["metrics"]:
        values = [row["model"], row["dataset"], f"{row['n_valid']} / {row['n_expected']}", row["n_errors"],
                  percent(row.get("accuracy")), percent(row.get("balanced_accuracy")), percent(row.get("false_positive_rate")),
                  percent(row["ai_recall"]), f"{percent(row['ai_recall_lower_bound'])}–{percent(row['ai_recall_upper_bound'])}"]
        lines.append("| " + " | ".join(markdown_escape(v) for v in values) + " |")
    lines.extend(["", "Bounds describe unresolved predictions, not statistical confidence intervals. See metrics.csv for class denominators and confusion counts.",
                  "", "## Errors", ""])
    errors = [row for row in report["outcomes"] if row["status"] != "ok"]
    if errors:
        lines.extend(["| Model | Sample | Status | Detail |", "| --- | --- | --- | --- |"])
        for row in errors:
            lines.append("| " + " | ".join(markdown_escape(row[k]) for k in ("model", "sample_id", "status", "error")) + " |")
    else:
        lines.append("No missing, invalid or failed predictions.")
    lines.extend(["", "## Interpretation", ""] + ["- " + note for note in report["notes"]] + [""])
    return "\n".join(lines)


def save_report(report, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fields = ["model", "dataset", "task", "n_expected", "n_input_rows", "n_valid", "n_errors", "n_expected_real", "n_expected_ai", "n_valid_real", "n_valid_ai", "coverage",
              "true_positives", "false_negatives", "false_positives", "true_negatives", "accuracy", "balanced_accuracy", "false_positive_rate", "ai_recall",
              "ai_recall_lower_bound", "ai_recall_upper_bound", "accuracy_lower_bound", "accuracy_upper_bound", "error_counts", "metric_denominator", "metric_note"]
    csv_write(outdir / "metrics.csv", report["metrics"], fields)
    csv_write(outdir / "predictions.csv", report["outcomes"], ["model", "dataset", "sample_id", "true_label", "pred_label", "score_fake", "status", "error"])
    (outdir / "report.md").write_text(render_markdown(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", nargs="+", required=True, metavar="MODEL=FILE", help="MODEL=JSONL, or JSONL to use its file stem as model name")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5, help="Used only when pred_label is absent")
    args = parser.parse_args()
    try:
        inputs, provenance = {}, {}
        for item in args.predictions:
            name, filename = item.split("=", 1) if "=" in item else (Path(item).stem, item)
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in inputs:
                raise ValueError(f"Duplicate or invalid model name: {name}")
            path = Path(filename)
            inputs[name] = read_jsonl(path)
            provenance[name] = {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        report = evaluate(read_jsonl(args.manifest), inputs, threshold=args.threshold)
        report["provenance"] = {"manifest": {"path": str(args.manifest.resolve()), "sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()}, "predictions": provenance}
        save_report(report, args.outdir)
    except (ValueError, OSError) as exc:
        print(f"Evaluation rejected: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": report["status"], "n_expected_predictions": report["n_expected_predictions"],
                      "n_valid_predictions": report["n_valid_predictions"], "n_errors": report["n_errors"],
                      "report": str((args.outdir / "report.md").resolve())}, ensure_ascii=False))
    return 1 if report["n_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
