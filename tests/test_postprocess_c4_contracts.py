"""C4 policy contracts missed by test_postprocessing.py.

Synthetic fixtures only; success is not evidence of ML quality (AGENTS.md).
Covers: f1_bias at T=1 with delta=log(multipliers) equals legacy decisions,
the argmax(logP/T+delta) == argmax(logP+T*delta) equivalence, zero
probabilities, nonpositive temperature and delta-shape guards.
"""
import unittest

import numpy as np

from qwen_research.postprocessing import (fit_policy, predict_labels,
                                          transform_probabilities)
from qwen_research.calibration import optimize_class_multipliers

CLASSES = ["freq_a", "freq_b", "rare_c", "rare_d"]


def scores(rows=3000, seed=17):
    rng = np.random.default_rng(seed)
    truth = rng.choice(CLASSES, size=rows, p=[.55, .30, .10, .05])
    index = {name: position for position, name in enumerate(CLASSES)}
    logits = rng.normal(-2.0, 1.3, size=(rows, len(CLASSES)))
    for row, name in enumerate(truth):
        logits[row, index[name]] += 3.5
    logits[:, 2:] -= 1.5
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    return probabilities / probabilities.sum(axis=1, keepdims=True), truth


class F1BiasContractTests(unittest.TestCase):
    def setUp(self):
        self.P, self.y = scores()

    def test_f1_bias_t1_delta_log_multipliers_equals_legacy(self):
        legacy = fit_policy(self.P, self.y, CLASSES, method="legacy_multipliers")
        multipliers, _, _ = optimize_class_multipliers(self.P, self.y, CLASSES)
        equivalent = {"version": legacy["version"], "method": "f1_bias",
                      "classes": CLASSES, "temperature": 1.0,
                      "delta": [float(np.log(np.clip(m, 1e-6, None)))
                                for m in multipliers]}
        np.testing.assert_array_equal(
            predict_labels(self.P, CLASSES, equivalent),
            predict_labels(self.P, CLASSES, legacy))

    def test_temperature_scale_equivalence(self):
        policy = fit_policy(self.P, self.y, CLASSES, method="f1_bias", seed=42)
        temperature = float(policy["temperature"])
        if temperature == 1.0:  # equivalence still must hold; force a probe value
            temperature = 0.7
        delta = np.asarray(policy["delta"], dtype="float64")
        log_p = np.log(np.clip(self.P, 1e-12, 1.0))
        left = (log_p / temperature + delta).argmax(axis=1)
        right = (log_p + temperature * delta).argmax(axis=1)
        np.testing.assert_array_equal(left, right)
        probe = dict(policy, temperature=temperature)
        np.testing.assert_array_equal(
            predict_labels(self.P, CLASSES, probe),
            np.asarray([CLASSES[p] for p in left], dtype=object))

    def test_zero_probabilities_are_guarded(self):
        with_zeros = self.P.copy()
        with_zeros[0] = 0.0
        with_zeros[1, -1] = 0.0
        policy = fit_policy(self.P, self.y, CLASSES, method="f1_bias")
        for method_policy in (policy, fit_policy(self.P, self.y, CLASSES,
                                                 method="legacy_multipliers")):
            labels = predict_labels(with_zeros, CLASSES, method_policy)
            self.assertEqual(len(labels), len(with_zeros))
        transformed = transform_probabilities(with_zeros, CLASSES, policy)
        self.assertTrue(np.isfinite(transformed).all())
        np.testing.assert_allclose(transformed.sum(axis=1), 1.0, atol=1e-9)

    def test_policy_guards(self):
        policy = fit_policy(self.P, self.y, CLASSES, method="f1_bias")
        with self.assertRaises(ValueError):
            predict_labels(self.P, CLASSES, dict(policy, temperature=0.0))
        with self.assertRaises(ValueError):
            predict_labels(self.P, CLASSES, dict(policy, temperature=-1.0))
        with self.assertRaises(ValueError):
            predict_labels(self.P, CLASSES, dict(policy, delta=[0.1, 0.2]))
        with self.assertRaises(ValueError):
            predict_labels(self.P, CLASSES, dict(policy, delta=[np.nan] * len(CLASSES)))


if __name__ == "__main__":
    unittest.main()
