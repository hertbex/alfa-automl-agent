"""Contract tests for the post-processing module; fixtures are synthetic.

Success of these fixtures is not evidence of ML quality (AGENTS.md rule).
"""
import json
import unittest

import numpy as np

from qwen_research.postprocessing import (fit_policy, predict_labels,
                                          transform_probabilities,
                                          per_class_report, confusion_matrix)

CLASSES = ["frequent_a", "frequent_b", "rare_c", "rare_d"]


def synthetic_scores(rows=4000, seed=11, rare_bias=-2.2):
    """Raw probabilities of an overconfident model that under-predicts rare
    classes; supports follow a 60/30/7/3 profile."""
    rng = np.random.default_rng(seed)
    truth = rng.choice(CLASSES, size=rows, p=[.60, .30, .07, .03])
    index = {name: position for position, name in enumerate(CLASSES)}
    scores = np.full((rows, len(CLASSES)), -3.0)
    for row, name in enumerate(truth):
        scores[row, index[name]] += 4.0
    noise = rng.normal(0, 1.4, size=(rows, len(CLASSES)))
    logits = scores + noise
    logits[:, 2:] += rare_bias
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    return probabilities / probabilities.sum(axis=1, keepdims=True), truth


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.P, self.y = synthetic_scores()

    def test_noop_labels_equal_argmax_and_roundtrip(self):
        policy = fit_policy(self.P, self.y, CLASSES, method="noop")
        labels = predict_labels(self.P, CLASSES, policy)
        np.testing.assert_array_equal(labels, np.asarray(
            [CLASSES[position] for position in self.P.argmax(axis=1)], dtype=object))
        restored = json.loads(json.dumps(policy))
        np.testing.assert_array_equal(predict_labels(self.P, CLASSES, restored), labels)

    def test_noop_transform_is_row_normalized_input(self):
        policy = fit_policy(self.P, self.y, CLASSES, method="noop")
        transformed = transform_probabilities(self.P, CLASSES, policy)
        np.testing.assert_allclose(transformed.sum(axis=1), 1.0, atol=1e-9)
        np.testing.assert_allclose(
            transformed / transformed.sum(axis=1, keepdims=True), transformed)

    def test_label_policies_never_change_probabilities(self):
        for method in ("tau", "bias", "legacy_multipliers"):
            policy = fit_policy(self.P, self.y, CLASSES, method=method)
            transformed = transform_probabilities(self.P, CLASSES, policy)
            np.testing.assert_allclose(
                transformed, transform_probabilities(self.P, CLASSES,
                                                     fit_policy(self.P, self.y, CLASSES,
                                                                method="noop")))

    def test_tau_boosts_rare_recall_on_imbalanced_scores(self):
        policy = fit_policy(self.P, self.y, CLASSES, method="tau")
        self.assertGreater(policy["tau"], 0.0)
        base = predict_labels(self.P, CLASSES, fit_policy(self.P, self.y, CLASSES,
                                                          method="noop"))
        adjusted = predict_labels(self.P, CLASSES, policy)
        rare_positions = np.isin(self.y, CLASSES[2:])
        base_recall = float(np.mean(base[rare_positions] == self.y[rare_positions]))
        adjusted_recall = float(np.mean(adjusted[rare_positions] == self.y[rare_positions]))
        self.assertGreaterEqual(adjusted_recall, base_recall - 1e-9)
        self.assertGreater(policy["selection_macro_f1"], policy["selection_macro_f1_raw"])

    def test_json_roundtrip_and_determinism(self):
        first = fit_policy(self.P, self.y, CLASSES, method="bias", seed=3)
        second = fit_policy(self.P, self.y, CLASSES, method="bias", seed=3)
        self.assertEqual(json.dumps(first, sort_keys=True),
                         json.dumps(second, sort_keys=True))
        restored = json.loads(json.dumps(first))
        np.testing.assert_array_equal(predict_labels(self.P, CLASSES, restored),
                                      predict_labels(self.P, CLASSES, first))

    def test_legacy_multipliers_match_calibration_module(self):
        from qwen_research.calibration import calibrated_argmax, optimize_class_multipliers
        policy = fit_policy(self.P, self.y, CLASSES, method="legacy_multipliers")
        multipliers, _, _ = optimize_class_multipliers(self.P, self.y, CLASSES)
        expected = calibrated_argmax(self.P, CLASSES, multipliers)
        np.testing.assert_array_equal(predict_labels(self.P, CLASSES, policy), expected)

    def test_temperature_and_bcts_reduce_nll(self):
        P, y = synthetic_scores(seed=5, rare_bias=0.0)
        hot = np.clip(P, 1e-12, 1.0) ** 3
        hot /= hot.sum(axis=1, keepdims=True)
        noop_nll = float(-np.mean(np.log(np.clip(
            hot[np.arange(len(y)), [CLASSES.index(name) for name in y]], 1e-12, 1))))
        for method in ("temperature", "bcts"):
            policy = fit_policy(hot, y, CLASSES, method=method)
            self.assertLess(policy["selection_nll"], policy["selection_nll_raw"])
            self.assertLess(policy["selection_nll"], noop_nll)
            transformed = transform_probabilities(hot, CLASSES, policy)
            np.testing.assert_allclose(transformed.sum(axis=1), 1.0, atol=1e-9)
            self.assertTrue(np.isfinite(transformed).all())

    def test_bcts_keeps_contracts_separate(self):
        # The label rule stays the raw F1-driven argmax; the bcts bias lives
        # only in the normalized-probability contract.
        policy = fit_policy(self.P, self.y, CLASSES, method="bcts")
        labels = predict_labels(self.P, CLASSES, policy)
        noop = fit_policy(self.P, self.y, CLASSES, method="noop")
        np.testing.assert_array_equal(
            labels, predict_labels(self.P, CLASSES, noop))
        transformed = transform_probabilities(self.P, CLASSES, policy)
        self.assertTrue(np.isfinite(transformed).all())
        np.testing.assert_allclose(transformed.sum(axis=1), 1.0, atol=1e-9)

    def test_shape_class_order_and_finite_validation(self):
        policy = fit_policy(self.P, self.y, CLASSES, method="tau")
        with self.assertRaises(ValueError):
            predict_labels(self.P[:, :2], CLASSES, policy)
        with self.assertRaises(ValueError):
            predict_labels(self.P, ["a", "b", "c", "d"], policy)
        with self.assertRaises(ValueError):
            predict_labels(self.P, list(reversed(CLASSES)), policy)
        broken = self.P.copy()
        broken[0, 0] = np.nan
        with self.assertRaises(ValueError):
            predict_labels(broken, CLASSES, policy)
        with self.assertRaises(ValueError):
            predict_labels(self.P.ravel(), CLASSES, policy)

    def test_unknown_and_missing_select_labels(self):
        with self.assertRaises(ValueError):
            fit_policy(self.P, list(self.y) + ["never_seen"], CLASSES)
        with self.assertRaises(ValueError):
            fit_policy(self.P[:-1], self.y, CLASSES)
        with_nan = list(self.y)
        with_nan[7] = None
        policy = fit_policy(self.P, with_nan, CLASSES, method="tau")
        self.assertEqual(policy["n_select"], len(self.y) - 1)

    def test_source_prior_validation(self):
        with self.assertRaises(ValueError):
            fit_policy(self.P, self.y, CLASSES, source_prior=[0.5, 0.5])
        with self.assertRaises(ValueError):
            fit_policy(self.P, self.y, CLASSES, source_prior=[0.0, 0, 0, 0])
        policy = fit_policy(self.P, self.y, CLASSES, method="tau",
                            source_prior=[.25, .25, .25, .25])
        self.assertAlmostEqual(sum(policy["source_prior"]), 1.0, places=9)

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            fit_policy(self.P, self.y, CLASSES, method="magic")

    def test_f1_bias_never_below_legacy_on_selection(self):
        policy = fit_policy(self.P, self.y, CLASSES, method="f1_bias")
        self.assertGreaterEqual(policy["selection_macro_f1"],
                                policy["selection_macro_f1_legacy"] - 1e-12)
        from sklearn.metrics import f1_score
        from qwen_research.calibration import optimize_class_multipliers, calibrated_argmax
        m, _, _ = optimize_class_multipliers(self.P, self.y, CLASSES)
        independent_legacy = f1_score(self.y, calibrated_argmax(self.P, CLASSES, m),
                                     labels=CLASSES, average="macro", zero_division=0)
        self.assertAlmostEqual(policy["selection_macro_f1_legacy"], independent_legacy)
        raw = np.asarray(CLASSES)[self.P.argmax(axis=1)]
        self.assertAlmostEqual(policy["selection_macro_f1_raw"],
                               f1_score(self.y, raw, labels=CLASSES, average="macro", zero_division=0))
        labels = predict_labels(self.P, CLASSES, policy)
        self.assertAlmostEqual(policy["selection_macro_f1"],
                               f1_score(self.y, labels, labels=CLASSES, average="macro", zero_division=0))
        self.assertGreaterEqual(policy["selection_macro_f1"], independent_legacy - 1e-12)
        self.assertTrue(set(labels) <= set(CLASSES))
        # Label policy: probabilities stay unchanged (row-normalized input).
        transformed = transform_probabilities(self.P, CLASSES, policy)
        np.testing.assert_allclose(transformed.sum(axis=1), 1.0, atol=1e-9)

    def test_per_class_report_and_confusion(self):
        policy = fit_policy(self.P, self.y, CLASSES, method="noop")
        labels = predict_labels(self.P, CLASSES, policy)
        report = per_class_report(self.y, labels, CLASSES)
        self.assertEqual(set(report), set(CLASSES))
        self.assertEqual(sum(entry["support"] for entry in report.values()), len(self.y))
        matrix = confusion_matrix(self.y, labels, CLASSES)
        self.assertEqual(sum(sum(row.values()) for row in matrix.values()), len(self.y))
        correct = sum(matrix[name][name] for name in CLASSES)
        self.assertEqual(correct, int((labels == np.asarray(self.y, dtype=object)).sum()))


if __name__ == "__main__":
    unittest.main()
