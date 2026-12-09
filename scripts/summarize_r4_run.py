#!/usr/bin/env python3
"""Add ranking and CUDA telemetry to the independently audited r4 results."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path

import evaluate
from collect_run_evidence import allowlist


RUN = "expanded-20261209-ms-03-r4"
MODELS = {
    "defakerone2": ("defaker300/defakerone2.jsonl", "recheck-defaker"),
    "native_scale": ("native300/native_scale.jsonl", "recheck-native"),
}
CATALOG_SHA = "e2b1dd25e4e427cc57e0e70840db96ffdd0d9ee62fa7ec90dd541758459540af"
TAIL_SAMPLE = "filmbench:0d8c9743d43de449d01f"
TAIL_SHA = "d8e466c1de79580c7ecb1f5da146249fa6b73f3ab0dd39e49535ac07442d2a84"
IDENTITY_FIELDS = ("dataset", "label", "source_group", "archive_member",
                   "generator", "sha256", "size_bytes", "source_revision")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path):
    with path.open("rb") as file:
        digest = file_digest(file, sha256).hexdigest()
    return {"bytes": path.stat().st_size, "sha256": digest}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def peak_gib(row, model):
    if model == "defakerone2":
        return row["diagnostics"]["peak_allocated_gpu_gib"]
    return row["peak_gpu_memory_bytes"] / (1 << 30)


def auc(rows, truth):
    positive = [r["score_fake"] for r in rows if truth[r["sample_id"]]["label"] == 1]
    negative = [r["score_fake"] for r in rows if truth[r["sample_id"]]["label"] == 0]
    if not positive or not negative:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def verify_catalog(catalog_path, manifest):
    require(fingerprint(catalog_path)["sha256"] == CATALOG_SHA, "Unexpected catalog hash")
    catalog = read_json(catalog_path)
    expected = {row["sample_id"]: row for row in catalog["rows"]}
    require(len(expected) == len(catalog["rows"]) == len(manifest) == 300
            and expected.keys() == manifest.keys(), "Unexpected manifest sample IDs")
    for sample_id, row in manifest.items():
        require(row["available"] is True and row["metadata_catalog_sha256"] == CATALOG_SHA,
                f"{sample_id}: incomplete or unbound manifest row")
        for field in IDENTITY_FIELDS:
            known = expected[sample_id].get(field)
            require(known is None or known == row.get(field), f"{sample_id}: mismatched {field}")
    require(len({row["sha256"] for row in manifest.values()}) == 300, "Duplicate video hash")
    counts = Counter((row["dataset"], row["label"]) for row in manifest.values())
    require(counts == {("genbuster-mini", 0): 50, ("genbuster-mini", 1): 50,
                       ("vif-cot", 0): 50, ("vif-cot", 1): 50, ("filmbench", 1): 100},
            "Unexpected dataset class counts")
    for dataset, pair in (("vif-cot", [0, 1]), ("filmbench", ["Kling V3", "Seedance 2.0"])):
        groups = defaultdict(list)
        for row in manifest.values():
            if row["dataset"] == dataset:
                groups[row["source_group"]].append(row["label" if dataset == "vif-cot" else "generator"])
        require(len(groups) == 50 and all(sorted(members) == pair for members in groups.values()),
                f"{dataset}: mismatched source pairs")
    require(set(catalog["anchor_sample_ids"]) <= manifest.keys(), "Missing historical anchor")
    require(manifest[TAIL_SAMPLE]["sha256"] == TAIL_SHA, "Unexpected FilmBench tail hash")


def summarize(source, audit_path, catalog_path, tail_video):
    run = source / RUN
    manifest_file = run / "manifest.jsonl"
    manifest_rows = evaluate.read_jsonl(manifest_file)
    evaluate.validate_manifest(manifest_rows)
    manifest = {r["sample_id"]: r for r in manifest_rows}
    verify_catalog(catalog_path, manifest)
    audit = read_json(audit_path)
    manifest_sha = fingerprint(manifest_file)["sha256"]
    receipt = read_json(run / "manifest.receipt.json")
    require(manifest_sha == receipt["manifest_sha256"] == audit["manifest_sha256"],
            "Manifest receipt or audit hash mismatch")
    require(audit["status"] == "complete" and audit["n_expected_baseline_predictions"] == 600,
            "Independent audit did not pass")
    baseline_audits = {row["model"]: row for row in audit["baselines"]}
    recheck_audits = {row["model"]: row for row in audit["rechecks"]}
    by_model = {}
    for model, (baseline_file, recheck_dir) in MODELS.items():
        prediction_file = run / baseline_file
        windows_file = run / recheck_dir / "windows.jsonl"
        baseline = baseline_audits[model]
        recheck = recheck_audits[model]
        require(fingerprint(prediction_file)["sha256"] == baseline["input_sha256"], "Baseline changed after audit")
        require(recheck["status"] == "independently_verified", "Recheck did not pass audit")
        for evidence in recheck["detail_evidence"]:
            require(fingerprint(run / recheck_dir / evidence["file"])["sha256"] == evidence["sha256"],
                    f"{model}: {evidence['file']} changed after audit")
        predictions = evaluate.read_jsonl(prediction_file)
        windows = evaluate.read_jsonl(windows_file)
        for dataset in baseline["telemetry_by_dataset"]:
            group = [row for row in predictions if row["dataset"] == dataset]
            telemetry = baseline["telemetry_by_dataset"][dataset]["valid_prediction_telemetry"]
            metric = next(row for row in baseline["metrics"] if row["dataset"] == dataset)
            cohort = next(row for row in recheck["metrics"] if row["dataset"] == dataset)
            by_model.setdefault(model, {})[dataset] = {
                "baseline": metric,
                "auroc": auc(group, manifest),
                "source_duration_s": telemetry["estimated_source_duration_s"],
                "sampled_frames": telemetry["sampled_frames"],
                "baseline_latency_s": telemetry["latency_s"],
                "baseline_peak_allocated_gib": max(peak_gib(row, model) for row in group),
                "recheck": cohort,
                "recheck_windows": sum(row["dataset"] == dataset for row in windows),
                "recheck_peak_allocated_gib": max(
                    peak_gib(row, model) for row in windows if row["dataset"] == dataset
                ),
            }
    tail = None
    if tail_video:
        tail = fingerprint(tail_video)
        require(tail == {"bytes": 39784132, "sha256": TAIL_SHA}, "FilmBench tail video fingerprint mismatch")
    return {
        "run": RUN,
        "status": audit["status"],
        "catalog_sha256": CATALOG_SHA,
        "manifest_sha256": manifest_sha,
        "manifest_rows": len(manifest),
        "tail_video_readback": tail,
        "metrics": by_model,
        "nas_readback": {
            relative: fingerprint(source / relative)
            for relative in sorted(allowlist("20261209-ms-03", "r4") + [f"{RUN}/evaluation/metrics.csv"])
            if (source / relative).is_file()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--tail-video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.source.resolve() in args.output.resolve().parents:
        parser.error("Write the summary outside the source evidence directory")
    result = summarize(args.source, args.audit, args.catalog, args.tail_video)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

