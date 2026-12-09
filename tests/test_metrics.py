import importlib.util
from pathlib import Path
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location("evaluate_script", Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.manifest = [{"sample_id": "r", "label": 0, "dataset": "mixed"},
                         {"sample_id": "f", "label": 1, "dataset": "mixed"},
                         {"sample_id": "film", "label": 1, "dataset": "filmbench"}]

    def test_ground_truth_precedence_and_ai_only_no_accuracy(self):
        predictions = [{"sample_id": "r", "label": 1, "pred_label": 0, "score_fake": 0.1},
                       {"sample_id": "f", "label": 0, "score_fake": 0.8},
                       {"sample_id": "film", "pred_label": 0}]
        report = M.evaluate(self.manifest, {"cv": predictions, "vlm": predictions})
        self.assertEqual(report["n_expected_predictions"], 6)
        self.assertEqual(report["n_errors"], 0)
        mixed, film = report["metrics"][:2]
        self.assertEqual(mixed["accuracy"], 1)
        self.assertEqual(mixed["balanced_accuracy"], 1)
        self.assertEqual(mixed["false_positive_rate"], 0)
        self.assertEqual(film["ai_recall"], 0)
        for forbidden in ("accuracy", "balanced_accuracy", "false_positive_rate", "true_negatives"):
            self.assertNotIn(forbidden, film)
        with tempfile.TemporaryDirectory() as folder:
            M.save_report(report, folder)
            self.assertEqual({p.name for p in Path(folder).iterdir()}, {"metrics.csv", "predictions.csv", "report.md", "results.json"})

    def test_missing_failed_and_invalid_predictions_keep_expected_denominators(self):
        predictions = [{"sample_id": "r", "score_fake": float("nan")},
                       {"sample_id": "film", "error": {"type": "DecodeError", "message": "bad mp4"}}]
        report = M.evaluate(self.manifest, {"broken": predictions})
        self.assertEqual(report["n_errors"], 3)
        self.assertEqual(report["n_valid_predictions"], 0)
        self.assertEqual([r["status"] for r in report["outcomes"]], ["invalid_prediction", "missing", "model_error"])
        mixed, film = report["metrics"]
        self.assertEqual(mixed["n_expected"], 2)
        self.assertIsNone(mixed["accuracy"])
        self.assertEqual((film["ai_recall_lower_bound"], film["ai_recall_upper_bound"]), (0, 1))
        self.assertIsNone(film["ai_recall"])

    def test_duplicates_and_unexpected_ids_fail_closed(self):
        for rows in ([{"sample_id": "r", "pred_label": 0}] * 2,
                     [{"sample_id": "unrelated", "pred_label": 0}]):
            with self.assertRaises(ValueError):
                M.evaluate(self.manifest, {"model": rows})
        with self.assertRaises(ValueError):
            M.evaluate(self.manifest + [self.manifest[0]], {"model": []})

    def test_invalid_values_and_gt_mismatch_do_not_become_predictions(self):
        truth = self.manifest[0]
        for extra in ({"score_fake": 1.1}, {"score_fake": float("inf")}, {"score_fake": True},
                      {"pred_label": True}, {"pred_label": 2}, {"label": 0},
                      {"pred_label": 0, "true_label": 1}, {"pred_label": 0, "dataset": "other"}):
            outcome = M.normalize_prediction({"sample_id": "r", **extra}, truth, 0.5)
            self.assertEqual(outcome["status"], "invalid_prediction", extra)


if __name__ == "__main__":
    unittest.main()
