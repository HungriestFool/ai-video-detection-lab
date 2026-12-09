"""Small synthetic fixtures test accounting only, never reported as model results."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarize_expanded_results as summary


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = [{"sample_id": "real", "dataset": "mixed", "label": 0, "sha256": "a" * 64},
                         {"sample_id": "miss", "dataset": "mixed", "label": 1, "sha256": "b" * 64},
                         {"sample_id": "film", "dataset": "filmbench", "label": 1, "sha256": "c" * 64}]
        self.mp = self.root / "manifest.jsonl"; write_jsonl(self.mp, self.manifest)
        self.predictions = [{"sample_id": "real", "pred_label": 0, "score_fake": 0.1, "latency_s": 1.0},
                            {"sample_id": "miss", "pred_label": 0, "score_fake": 0.2, "latency_s": 2.0},
                            {"sample_id": "film", "pred_label": 1, "score_fake": 0.9, "latency_s": 3.0}]
        self.pp = self.root / "predictions.jsonl"; write_jsonl(self.pp, self.predictions)

    def tearDown(self):
        self.temp.cleanup()

    def audit(self):
        return summary.audit_baseline(self.manifest, "model", self.pp, summary.digest(self.mp), 0.5)

    def test_duplicates_missing_nonfinite_and_unknown_are_explicit(self):
        rows = [self.predictions[0], self.predictions[0], dict(self.predictions[2], score_fake=float("nan")),
                {"sample_id": "outside", "pred_label": 1, "score_fake": 0.9}]
        write_jsonl(self.pp, rows)
        audited, _ = self.audit()
        self.assertEqual(audited["input_audit"]["duplicate_sample_ids"], {"real": 2})
        self.assertEqual(audited["input_audit"]["unexpected_sample_ids"], ["outside"])
        self.assertEqual({r["sample_id"]: r["status"] for r in audited["outcomes"]},
                         {"real": "invalid_prediction", "miss": "missing", "film": "invalid_prediction"})
        film = next(r for r in audited["metrics"] if r["dataset"] == "filmbench")
        self.assertNotIn("accuracy", film)
        self.assertNotIn("false_positive_rate", film)
        json.dumps(audited, allow_nan=False)

    def test_fullcoverage_recovery_harm_and_failed_coverage_stay_separate(self):
        baseline, _ = self.audit()
        original_outcomes = copy.deepcopy(baseline["outcomes"])
        for style in ("defaker", "native"):
            folder = self.root / style; folder.mkdir()
            selected_path = folder / ("selected_manifest.jsonl" if style == "defaker" else "selected-manifest.jsonl")
            sample_path = folder / ("samples.jsonl" if style == "defaker" else "clips.jsonl")
            report_path = folder / ("summary.json" if style == "defaker" else "aggregate.json")
            write_jsonl(selected_path, self.manifest[:2])
            (folder / "run.json").write_text(json.dumps({"manifest_sha256": summary.digest(self.mp), "baseline_predictions_sha256": summary.digest(self.pp), "threshold": 0.5,
                                                       "window_frames": 4, "window_size": 8, "stride": 2 if style == "defaker" else 4}))
            checked, windows = [], []
            for m in self.manifest[:2]:
                row = {"sample_id": m["sample_id"], "dataset": m["dataset"], "true_label": m["label"], "score_fake": 0.9,
                       "pred_label": 1, "threshold": 0.5, "coverage_complete": True, "error": None, "latency_s": 5.0}
                if style == "defaker":
                    row.update(coverage={"total_frames": 4, "covered_frames": 4, "complete": True, "uncovered_intervals_half_open": []},
                               decode={"decode_complete": True, "decoded_frames": 4}, window_count=1, window_errors=0)
                else:
                    row.update(total_original_frames=4, scored_frame_indices=[0, 1, 2, 3], planned_windows=1, valid_windows=1,
                               all_original_frames_scored=True, all_windows_succeeded=True, attempted_windows=1, failed_windows=0)
                checked.append(row)
                windows.append({"sample_id": m["sample_id"], "source_sample_id": m["sample_id"],
                                "dataset": m["dataset"], "true_label": m["label"], "window_index": 0,
                                "frame_indices": [0, 1, 2, 3], "source_total_frames": 4, "total_original_frames": 4,
                                "frame_interval_half_open": [0, 4], "score_fake": 0.9, "pred_label": 1, "error": None,
                                "diagnostics": {"sampled_frame_indices": [0, 1, 2, 3]},
                                "video_metadata": {"selected_frame_indices": [0, 1, 2, 3]}})
            windows_path = folder / "windows.jsonl"; write_jsonl(windows_path, windows)
            write_jsonl(sample_path, checked)
            claim = ({"status": "complete", "selected_samples": 2, "returned_samples": 2, "valid_full_coverage_samples": 2,
                      "false_negatives_completed": 1, "false_negatives_recovered": 1, "true_negative_controls_completed": 1, "controls_new_false_positives": 1}
                     if style == "defaker" else
                     {"status": "complete", "selected_clips": 2, "completed_clips": 2, "fully_rechecked_false_negatives": 1,
                      "recovered_false_negatives": 1, "fully_rechecked_real_controls": 1, "new_false_alarms_on_paired_controls": 1})
            report_path.write_text(json.dumps(claim))
            result = summary.audit_recheck("model", report_path, self.manifest, baseline, summary.digest(self.mp), 0.5)
            self.assertEqual(result["status"], "independently_verified")
            mixed = next(r for r in result["metrics"] if r["dataset"] == "mixed")
            self.assertEqual(mixed["n_recovered_false_negatives"], 1)
            self.assertEqual(mixed["n_harmed_true_negative_controls"], 1)
            self.assertEqual(baseline["outcomes"], original_outcomes)
            # Keep all per-video claims untouched while altering raw evidence.
            for fault in ("missing_file", "missing_tail", "wrong_input", "wrong_max", "window_error", "duplicate"):
                with self.subTest(style=style, fault=fault):
                    mutated = copy.deepcopy(windows)
                    if fault == "missing_file":
                        windows_path.unlink()
                    else:
                        if fault == "missing_tail": mutated[1]["frame_indices"] = [0, 1, 2]
                        if fault == "wrong_input": mutated[1]["diagnostics"]["sampled_frame_indices"] = [0, 1]; mutated[1]["video_metadata"]["selected_frame_indices"] = [0, 1]
                        if fault == "wrong_max": mutated[1]["score_fake"] = 0.6
                        if fault == "window_error": mutated[1]["error"] = "synthetic window failure"
                        if fault == "duplicate": mutated.append(copy.deepcopy(mutated[1]))
                        write_jsonl(windows_path, mutated)
                    rejected = summary.audit_recheck("model", report_path, self.manifest, baseline, summary.digest(self.mp), 0.5)
                    self.assertNotEqual(rejected["status"], "independently_verified")
                    if "metrics" in rejected:
                        mixed_rejected = next(r for r in rejected["metrics"] if r["dataset"] == "mixed")
                        self.assertEqual(mixed_rejected["n_recovered_false_negatives"], 0)
                    write_jsonl(windows_path, windows)
            checked[0]["coverage_complete"] = False; write_jsonl(sample_path, checked)
            partial = summary.audit_recheck("model", report_path, self.manifest, baseline, summary.digest(self.mp), 0.5)
            self.assertEqual(partial["status"], "partial_or_inconsistent")
            mixed = next(r for r in partial["metrics"] if r["dataset"] == "mixed")
            self.assertIsNone(mixed["tn_harm_rate_on_completed_tn_controls"])
            sample_path.unlink()
            only = summary.audit_recheck("model", report_path, self.manifest, baseline, summary.digest(self.mp), 0.5)
            self.assertEqual(only["status"], "summary_only_not_independently_verified")

    def test_missing_overlapping_window_rejected_despite_full_union(self):
        for defaker in (True, False):
            total, size, stride = (8, 4, 2) if defaker else (16, 8, 4)
            run = {"window_frames": size, "window_size": size, "stride": stride}
            item = self.manifest[1]
            rows = []
            for number, (start, end) in enumerate(summary.recorded_window_plan(total, run, defaker)):
                frames = list(range(start, end))
                rows.append({"window_index": number, "frame_indices": frames, "source_total_frames": total,
                             "total_original_frames": total, "dataset": item["dataset"], "true_label": item["label"],
                             "score_fake": 0.9, "pred_label": 1, "error": None, "frame_interval_half_open": [start, end],
                             "diagnostics": {"sampled_frame_indices": frames}, "video_metadata": {"selected_frame_indices": frames}})
            aggregate = {"coverage": {"total_frames": total}, "total_original_frames": total, "score_fake": 0.9,
                         "window_count": 3, "window_errors": 0, "planned_windows": 3, "attempted_windows": 3,
                         "valid_windows": 3, "failed_windows": 0}
            accepted = summary.audit_recorded_windows(rows, aggregate, item, run, defaker, 0.5)
            self.assertTrue(accepted["coverage_complete"])
            rows.pop(1)
            self.assertEqual({i for row in rows for i in row["frame_indices"]}, set(range(total)))
            rejected = summary.audit_recorded_windows(rows, aggregate, item, run, defaker, 0.5)
            self.assertFalse(rejected["coverage_complete"])
            self.assertEqual(rejected["recomputed_covered_frames"], total)

    def test_empty_selection_and_windows_are_legitimate(self):
        rows = copy.deepcopy(self.predictions); rows[1].update(score_fake=0.9, pred_label=1)
        write_jsonl(self.pp, rows)
        baseline, _ = self.audit()
        for style in ("defaker", "native"):
            folder = self.root / ("empty-" + style); folder.mkdir()
            for filename in ("selected_manifest.jsonl" if style == "defaker" else "selected-manifest.jsonl",
                             "samples.jsonl" if style == "defaker" else "clips.jsonl", "windows.jsonl"):
                (folder / filename).touch()
            (folder / "run.json").write_text(json.dumps({"manifest_sha256": summary.digest(self.mp), "baseline_predictions_sha256": summary.digest(self.pp), "threshold": 0.5}))
            names = (["selected_samples", "returned_samples", "valid_full_coverage_samples", "false_negatives_completed",
                      "false_negatives_recovered", "true_negative_controls_completed", "controls_new_false_positives"] if style == "defaker" else
                     ["selected_clips", "completed_clips", "fully_rechecked_false_negatives", "recovered_false_negatives",
                      "fully_rechecked_real_controls", "new_false_alarms_on_paired_controls"])
            report = folder / ("summary.json" if style == "defaker" else "aggregate.json")
            report.write_text(json.dumps({"status": "complete", **dict.fromkeys(names, 0)}))
            result = summary.audit_recheck("model", report, self.manifest, baseline, summary.digest(self.mp), 0.5)
            self.assertEqual(result["status"], "independently_verified")
            self.assertEqual(result["window_input_audit"]["parsed_rows"], 0)

    def test_retained_video_and_prediction_changes_are_visible(self):
        baseline, originals = self.audit()
        same = summary.retained_check(self.manifest, self.mp, baseline, self.pp, originals, 0.5, 1e-6)
        self.assertEqual(same["n_compared"], 3)
        self.assertEqual(same["n_scores_exactly_equal"], 3)
        changed_manifest = copy.deepcopy(self.manifest); changed_manifest[0]["sha256"] = "d" * 64
        changed = summary.retained_check(changed_manifest, self.mp, baseline, self.pp, originals, 0.5, 1e-6)
        self.assertEqual(changed["n_unresolved"], 1)
        self.assertEqual(changed["n_compared"], 2)


if __name__ == "__main__":
    unittest.main()
