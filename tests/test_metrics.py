"""Unit checks for the unified metric registry. Inputs are tiny synthetic arrays."""
import math
import unittest

import numpy as np

from qwen_research.metrics import (MetricError, METRICS, align_probability_matrix, compute_metric,
    fill_submission_columns, final_prediction_values, improved, output_contract,
    output_format, per_class_f1, register_metric, resolve_metric_from_text)

BINARY_PROBS = [[0.9, 0.1], [0.2, 0.8], [0.8, 0.2], [0.3, 0.7]]
BINARY_LABELS = ["a", "b", "a", "b"]


class BuiltinMetricTests(unittest.TestCase):
    def test_regression_metrics_match_closed_form(self):
        self.assertAlmostEqual(compute_metric("RMSE", [1, 2, 3], [1, 2, 4]), math.sqrt(1 / 3))
        self.assertAlmostEqual(compute_metric("MAE", [1, 2, 3], [1, 2, 4]), 1 / 3)
        self.assertAlmostEqual(compute_metric("R2", [1, 2, 3], [1, 2, 2]), 0.5)
        self.assertAlmostEqual(compute_metric("RMSE", [5, 5], [5, 5]), 0.0)

    def test_f1_variants_match_closed_form(self):
        prediction = ["a", "b", "a", "a"]
        self.assertAlmostEqual(compute_metric("Macro F1", BINARY_LABELS, prediction,
                                              classes=["a", "b"]), (0.8 + 2 / 3) / 2)
        self.assertAlmostEqual(compute_metric("Weighted F1", BINARY_LABELS, prediction,
                                              classes=["a", "b"]), (2 * 0.8 + 2 * (2 / 3)) / 4)

    def test_accuracy_matches_closed_form(self):
        self.assertAlmostEqual(compute_metric("Accuracy", BINARY_LABELS,
                                              ["a", "b", "a", "a"], classes=["a", "b"]), 0.75)
        self.assertAlmostEqual(compute_metric("Accuracy", BINARY_LABELS, BINARY_LABELS,
                                              classes=["a", "b"]), 1.0)

    def test_roc_auc_binary_uses_positive_class_probability(self):
        self.assertAlmostEqual(compute_metric("ROC-AUC", BINARY_LABELS, BINARY_PROBS,
                                              classes=["a", "b"]), 1.0)
        inverted = [list(reversed(row)) for row in BINARY_PROBS]
        self.assertAlmostEqual(compute_metric("ROC-AUC", BINARY_LABELS, inverted,
                                              classes=["a", "b"]), 0.0)

    def test_roc_auc_multiclass_is_macro_over_present_classes(self):
        probs = [[.6, .3, .1], [.2, .5, .3], [.7, .2, .1], [.1, .8, .1]]
        truth = ["a", "b", "a", "b"]
        self.assertAlmostEqual(compute_metric("ROC-AUC", truth, probs,
                                              classes=["a", "b", "c"]), 1.0)

    def test_roc_auc_undefined_for_single_class_rows(self):
        with self.assertRaises(MetricError):
            compute_metric("ROC-AUC", ["a", "a"], [[.9, .1], [.8, .2]], classes=["a", "b"])

    def test_log_loss_matches_closed_form(self):
        expected = -(math.log(.9) + math.log(.8) + math.log(.8) + math.log(.7)) / 4
        self.assertAlmostEqual(compute_metric("LogLoss", BINARY_LABELS, BINARY_PROBS,
                                              classes=["a", "b"]), expected)
        probs = [[.6, .3, .1], [.2, .5, .3], [.7, .2, .1], [.1, .8, .1]]
        expected = -(math.log(.6) + math.log(.5) + math.log(.7) + math.log(.8)) / 4
        self.assertAlmostEqual(compute_metric("LogLoss", ["a", "b", "a", "b"], probs,
                                              classes=["a", "b", "c"]), expected)

    def test_invalid_predictions_fail_loudly_without_substitution(self):
        for name in ("RMSE", "MAE", "R2"):
            with self.subTest(name=name):
                with self.assertRaises(MetricError):
                    compute_metric(name, [1.0, float("nan")], [1.0, 2.0])
        with self.assertRaises(MetricError):
            compute_metric("RMSE", [1, 2], [1])
        with self.assertRaises(MetricError):
            compute_metric("ROC-AUC", BINARY_LABELS, [[.1, .9], [1.2, -.2]], classes=["a", "b"])
        with self.assertRaises(MetricError):
            compute_metric("ROC-AUC", BINARY_LABELS, [[.5, .5], [.5, .5]], classes=["a", "b"])
        with self.assertRaises(MetricError):
            compute_metric("ROC-AUC", BINARY_LABELS, ["a", "b", "a", "b"], classes=["a", "b"])
        with self.assertRaises(MetricError):
            compute_metric("LogLoss", BINARY_LABELS, [[.1, .9]], classes=["a", "b"])
        with self.assertRaises(MetricError):
            compute_metric("Macro F1", ["a", "b"], ["a"], classes=["a", "b"])

    def test_per_class_f1_reports_every_class(self):
        values = per_class_f1(BINARY_LABELS, ["a", "b", "a", "a"], ["a", "b"])
        self.assertAlmostEqual(values["a"], 0.8)
        self.assertAlmostEqual(values["b"], 2 / 3)


class DirectionTests(unittest.TestCase):
    def test_every_builtin_direction_matches_the_specification(self):
        expected = {"RMSE": "minimize", "MAE": "minimize", "R2": "maximize",
                    "Macro F1": "maximize", "Weighted F1": "maximize",
                    "Accuracy": "maximize",
                    "ROC-AUC": "maximize", "LogLoss": "minimize"}
        self.assertEqual(set(METRICS), set(expected))
        for name, direction in expected.items():
            self.assertEqual(METRICS[name].direction, direction, name)
            self.assertEqual(METRICS[name].task_type,
                             "classification" if name in ("Macro F1", "Weighted F1", "Accuracy",
                                                          "ROC-AUC", "LogLoss") else "regression",
                             name)
        self.assertTrue(METRICS["ROC-AUC"].requires_probabilities)
        self.assertTrue(METRICS["LogLoss"].requires_probabilities)
        self.assertFalse(METRICS["Macro F1"].requires_probabilities)
        self.assertFalse(METRICS["Weighted F1"].requires_probabilities)
        self.assertFalse(METRICS["Accuracy"].requires_probabilities)

    def test_improved_honors_direction_and_first_result(self):
        self.assertTrue(improved(1.0, None, "RMSE"))
        self.assertTrue(improved(1.0, 2.0, "RMSE"))
        self.assertFalse(improved(2.0, 1.0, "RMSE"))
        self.assertFalse(improved(1.0, 1.0, "RMSE"))
        self.assertTrue(improved(0.8, 0.7, "ROC-AUC"))
        self.assertFalse(improved(0.7, 0.8, "ROC-AUC"))
        self.assertFalse(improved(1.0, 1.0 - 1e-9, "RMSE", min_improvement=1e-6))


class RegistrationTests(unittest.TestCase):
    def test_custom_metric_registers_and_unknown_names_fail(self):
        register_metric("unit-test-hackathon-metric", "regression", "minimize",
                        lambda y, p, c: float(np.abs(np.asarray(y) - np.asarray(p)).max()))
        try:
            self.assertEqual(compute_metric("unit-test-hackathon-metric", [1, 5], [2, 3]), 2.0)
            with self.assertRaises(MetricError):
                register_metric("unit-test-hackathon-metric", "regression", "minimize", abs)
            with self.assertRaises(MetricError):
                compute_metric("does-not-exist", [1], [1])
        finally:
            METRICS.pop("unit-test-hackathon-metric", None)


class SubmissionFormatTests(unittest.TestCase):
    def test_output_format_follows_metric_and_cardinality(self):
        self.assertEqual(output_format("RMSE", 0)["kind"], "number")
        self.assertEqual(output_format("Macro F1", 3)["kind"], "label")
        self.assertEqual(output_format("Weighted F1", 2)["kind"], "label")
        self.assertEqual(output_format("Accuracy", 2)["kind"], "label")
        self.assertEqual(output_format("ROC-AUC", 2)["kind"], "probability")
        self.assertEqual(output_format("LogLoss", 2)["kind"], "probability")
        # Multiclass probability metrics still require probabilities: the
        # template must carry one probability column per class.
        self.assertEqual(output_format("ROC-AUC", 3)["kind"], "probability")
        self.assertEqual(output_format("LogLoss", 3)["kind"], "probability")

    def test_final_prediction_values_converts_each_format(self):
        values = final_prediction_values("RMSE", (), regression_values=[1, 2])
        self.assertEqual(values.tolist(), [1.0, 2.0])
        labels = final_prediction_values("Macro F1", ["a", "b"],
                                         probabilities=[[.4, .6], [.9, .1]])
        self.assertEqual(labels.tolist(), ["b", "a"])
        labels = final_prediction_values("Accuracy", ["a", "b"],
                                         probabilities=[[.4, .6], [.9, .1]])
        self.assertEqual(labels.tolist(), ["b", "a"])
        positive = final_prediction_values("ROC-AUC", ["a", "b"],
                                           probabilities=[[.4, .6], [.9, .1]])
        self.assertEqual(positive.tolist(), [.6, .1])
        # A single column cannot express a multiclass probability matrix; the
        # mismatch is an explicit error, never a silent fallback to argmax labels.
        with self.assertRaises(MetricError):
            final_prediction_values("LogLoss", ["a", "b", "c"],
                                    probabilities=[[.5, .3, .2]])
        with self.assertRaises(MetricError):
            final_prediction_values("ROC-AUC", ["a"], probabilities=[[1.0]])
        with self.assertRaises(MetricError):
            final_prediction_values("RMSE", (), regression_values=[float("nan")])

    def test_output_contract_binds_template_columns_to_classes(self):
        contract = output_contract(["id", "prob_b", "prob_a"], ["id", "x"], "target",
                                   "classification", "LogLoss", ["a", "b"])
        self.assertEqual(contract["probability_columns"], {"prob_b": "b", "prob_a": "a"})
        self.assertEqual(contract["prediction_kind"], "probability")
        # Single binary column without a declared positive class is ambiguous.
        with self.assertRaises(MetricError):
            output_contract(["id", "target"], ["id", "x"], "target",
                            "classification", "ROC-AUC", ["yes", "no"])
        contract = output_contract(["id", "target"], ["id", "x"], "target",
                                   "classification", "ROC-AUC", ["yes", "no"],
                                   positive_class="yes")
        self.assertEqual(contract["probability_columns"], {"target": "yes"})
        # Ambiguous p0/p1 naming is rejected, not guessed.
        with self.assertRaises(MetricError):
            output_contract(["id", "p0", "p1"], ["id"], "target",
                            "classification", "LogLoss", ["a", "b"])
        # A single column cannot hold a multiclass probability matrix.
        with self.assertRaises(MetricError):
            output_contract(["id", "target"], ["id", "x"], "target",
                            "classification", "LogLoss", ["a", "b", "c"])
        # Missing class columns are rejected.
        with self.assertRaises(MetricError):
            output_contract(["id", "prob_a"], ["id", "x"], "target",
                            "classification", "LogLoss", ["a", "b", "c"])
        # Label and numeric templates stay single-column.
        contract = output_contract(["id", "target"], ["id", "x"], "target",
                                   "classification", "Macro F1", ["a", "b"])
        self.assertEqual(contract["prediction_kind"], "label")

    def test_fill_submission_columns_covers_every_contract_kind(self):
        import pandas as pd
        sample = pd.DataFrame({"id": ["1", "2"], "target": ["", ""],
                               "prob_a": ["", ""], "prob_b": ["", ""]})
        contract = output_contract(["id", "target"], ["id"], "target",
                                   "classification", "Macro F1", ["a", "b"])
        fill_submission_columns(sample, contract,
                                probabilities=[[.9, .1], [.2, .8]], classes=["a", "b"])
        self.assertEqual(sample["target"].tolist(), ["a", "b"])
        contract = output_contract(["id", "prob_a", "prob_b"], ["id"], "target",
                                   "classification", "LogLoss", ["a", "b"])
        fill_submission_columns(sample, contract,
                                probabilities=[[.9, .1], [.2, .8]], classes=["a", "b"])
        self.assertEqual(sample["prob_a"].tolist(), [.9, .2])
        self.assertEqual(sample["prob_b"].tolist(), [.1, .8])
        contract = output_contract(["id", "target"], ["id"], "target",
                                   "regression", "RMSE")
        fill_submission_columns(sample, contract, regression_values=[1.5, 2.5])
        self.assertEqual(sample["target"].tolist(), [1.5, 2.5])
        # Row counts must match; malformed matrices fail loudly.
        with self.assertRaises(MetricError):
            fill_submission_columns(sample, contract, regression_values=[1.0])

    def test_align_probability_matrix_reorders_columns(self):
        matrix = np.asarray([[.1, .8, .1], [.3, .3, .4]])
        aligned = align_probability_matrix(matrix, ["b", "a", "c"], ["a", "b", "c"])
        self.assertAlmostEqual(aligned[0, 0], .8)
        self.assertAlmostEqual(aligned[1, 2], .4)
        with self.assertRaises(MetricError):
            align_probability_matrix(matrix, ["a", "b"], ["a", "b", "c"])


class ResolveTests(unittest.TestCase):
    def test_each_metric_phrase_resolves(self):
        for phrase, name, kind in (("RMSE", "RMSE", "regression"),
                                   ("root mean squared error", "RMSE", "regression"),
                                   ("MAE", "MAE", "regression"),
                                   ("R-squared", "R2", "regression"),
                                   ("R²", "R2", "regression"),
                                   ("Macro F1", "Macro F1", "classification"),
                                   ("Weighted F1", "Weighted F1", "classification"),
                                   ("Accuracy", "Accuracy", "classification"),
                                   ("accuracy", "Accuracy", "classification"),
                                   ("ROC AUC", "ROC-AUC", "classification"),
                                   ("log loss", "LogLoss", "classification"),
                                   ("cross entropy", "LogLoss", "classification"),
                                   ("average = 'macro'", "Macro F1", "classification")):
            with self.subTest(phrase=phrase):
                resolved = resolve_metric_from_text(f"Task metric: {phrase}\n")
                self.assertEqual(resolved["metric"], name)
                self.assertEqual(resolved["task_type"], kind)

    def test_first_mention_is_primary_over_supplementary(self):
        resolved = resolve_metric_from_text("Macro F1; supplementary Accuracy and Weighted F1\n")
        self.assertEqual(resolved["metric"], "Macro F1")
        resolved = resolve_metric_from_text("Accuracy; supplementary Macro F1 and Weighted F1\n")
        self.assertEqual(resolved["metric"], "Accuracy")
        resolved = resolve_metric_from_text("Evaluate with MAE after considering RMSE\n")
        self.assertEqual(resolved["metric"], "MAE")

    def test_missing_or_empty_metric_fails_without_substitution(self):
        for text in ("Only cohen kappa is mentioned\n", "balanced accuracy\n", "", None):
            with self.subTest(text=text):
                with self.assertRaises(MetricError):
                    resolve_metric_from_text(text)

    def test_output_section_headings_stop_the_scan(self):
        text = "## Формат\nPredictions are scored by Macro F1 against RMSE\n"
        with self.assertRaises(MetricError):
            resolve_metric_from_text(text)


if __name__ == "__main__":
    unittest.main()
