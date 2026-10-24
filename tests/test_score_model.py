"""Tests for tools/score_model.py against the known platform points.

The platform evaluates a hidden test split; dev metrics alone do not
reproduce the published scores (see ANALYSIS.md for the proof and the
scenario analysis). These tests verify the formula family H1 on the central
scenario's implied test metrics, which reproduce v3/v4/v6 by construction,
plus the analytic identities and the CLI contract. No network, no secrets.
"""
import json
import unittest
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from score_model import (platform_score, rmse_needed, f1_needed, marginal, main)

# Platform points (REPORT.md, sessions 019-021): raw -> percent/100.
PLATFORM_RAW = {"v3": 761.949, "v4": 1490.507, "v6": 1350.859}
# Dev metrics (REPORT.md, documented sources in ANALYSIS.md).
DEV = {"v3": (44.0688, 0.6229), "v4": (41.76, 0.6745), "v6": (41.65, 0.6745)}
# Central scenario parameters (ANALYSIS.md).
B, BF, W = 44.0688, 0.55, 5000.0
# Anchors used to derive implied test metrics: v3 regression at dev,
# v4 classification at dev (justification in ANALYSIS.md).


def implied_test_metrics():
    s2_v4 = W * (DEV["v4"][1] - BF) / (1 - BF)
    r4 = B - (PLATFORM_RAW["v4"] - s2_v4) * B / W
    r6 = r4 + (PLATFORM_RAW["v4"] - PLATFORM_RAW["v6"]) * B / W
    s1_v3 = W * (B - DEV["v3"][0]) / B
    f3 = BF + (PLATFORM_RAW["v3"] - s1_v3) * (1 - BF) / W
    return {"v3": (DEV["v3"][0], f3), "v4": (r4, DEV["v4"][1]), "v6": (r6, DEV["v4"][1])}


class ScoreFormulaTests(unittest.TestCase):
    def test_known_platform_points_are_reproduced_on_implied_metrics(self):
        for name, (rmse, f1) in implied_test_metrics().items():
            score = platform_score(rmse, f1, baseline_rmse=B, baseline_f1=BF,
                                   weight_regression=W, weight_classification=W)
            self.assertAlmostEqual(score, PLATFORM_RAW[name], delta=1e-6, msg=name)

    def test_implied_test_metrics_stay_near_dev(self):
        for name, (rmse, f1) in implied_test_metrics().items():
            self.assertLess(abs(f1 - DEV[name][1]), 0.02, name)
            self.assertLess(abs(rmse - DEV[name][0]), 3.0, name)

    def test_more_improvement_is_monotone_more_score(self):
        base = platform_score(36.0, 0.675)
        self.assertGreater(platform_score(34.0, 0.675), base)
        self.assertGreater(platform_score(36.0, 0.70), base)
        self.assertLess(platform_score(38.0, 0.675), base)
        self.assertLess(platform_score(36.0, 0.65), base)

    def test_marginal_values_match_documented_table(self):
        self.assertAlmostEqual(marginal(36.0, 0.675, new_rmse=34.0), 226.9, delta=0.1)
        self.assertAlmostEqual(marginal(36.0, 0.675, new_rmse=32.0), 453.8, delta=0.1)
        self.assertAlmostEqual(marginal(36.0, 0.675, new_f1=0.70), 277.8, delta=0.1)
        self.assertAlmostEqual(marginal(36.0, 0.675, new_f1=0.72), 500.0, delta=0.1)

    def test_inverse_helpers_hit_the_target(self):
        target = 2940.0
        rmse = rmse_needed(target, 0.675)
        self.assertAlmostEqual(platform_score(rmse, 0.675), target, delta=1e-6)
        f1 = f1_needed(target, 36.0)
        self.assertAlmostEqual(platform_score(36.0, f1), target, delta=1e-6)

    def test_validation_rejects_impossible_inputs(self):
        with self.assertRaises(ValueError):
            platform_score(36.0, 1.5)
        with self.assertRaises(ValueError):
            platform_score(-1.0, 0.675)
        with self.assertRaises(ValueError):
            platform_score(36.0, 0.675, baseline_rmse=0.0)
        with self.assertRaises(ValueError):
            platform_score(36.0, 0.675, baseline_f1=1.0)

    def test_cli_reports_score_target_and_marginal(self):
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / "tools" / "score_model.py"),
             "--rmse", "35.8809", "--f1", "0.6745", "--percent", "--target", "2940", "--marginal"],
            capture_output=True, text=True, check=True)
        payload = json.loads(proc.stdout)
        self.assertAlmostEqual(payload["score_raw"], 2312.3, delta=0.2)
        self.assertAlmostEqual(payload["score_percent"], 23.123, delta=0.01)
        self.assertAlmostEqual(payload["rmse_needed_at_this_f1"], 30.349, delta=0.01)
        self.assertAlmostEqual(payload["f1_needed_at_this_rmse"], 0.7310, delta=0.001)
        self.assertEqual(payload["marginal"]["rmse_36_to_34"], 226.9)


if __name__ == "__main__":
    unittest.main()
