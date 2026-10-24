"""Unit checks for universal feature blocks, calibration and class weights.

All fixtures are tiny synthetic arrays; the leakage test asserts the strict
out-of-fold property of panel statistics numerically.
"""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from qwen_research.algorithms import (AlgorithmError, power_class_weights,
                                      validate_parameters)
from qwen_research.calibration import (calibrated_argmax,
                                       optimize_class_multipliers)
from qwen_research.features import (FEATURE_BLOCKS, build_feature_frame,
                                    detect_symmetric_pairs)


class SymmetricPairTests(unittest.TestCase):
    def test_mirrored_names_are_detected(self):
        columns = ["id", "sbytes", "dbytes", "spkts", "dpkts", "heating_degree_days",
                   "cooling_degree_days", "january_min_temp_c", "january_max_temp_c",
                   "unrelated"]
        pairs = detect_symmetric_pairs(columns)
        self.assertIn(("sbytes", "dbytes"), pairs)
        self.assertIn(("heating_degree_days", "cooling_degree_days"), pairs)
        self.assertIn(("january_min_temp_c", "january_max_temp_c"), pairs)
        flat = {name for pair in pairs for name in pair}
        self.assertNotIn("unrelated", flat)
        self.assertNotIn("id", flat)


def _panel_fixture(buildings: int = 150, years: int = 8):
    """A realistic panel: coarse categories, per-building dimensions, noise."""
    rows = buildings * years
    rng = np.random.default_rng(3)
    building_ids = np.repeat(np.arange(buildings), years)
    frame = pd.DataFrame({
        "year_factor": np.tile(np.arange(1, years + 1), buildings),
        "facility_type": (building_ids % 10).astype(str),      # 10 coarse types
        "state": "S1",
        # Continuous, unique per building: the identity column to discover.
        "floor_area": 800.0 + building_ids * 13.7,
        # Coarse shared attribute: splits nothing on its own.
        "year_built": 1900 + (building_ids % 20) * 3,
        # Noise: unique per row, must never enter the key.
        "energy_rating": rng.normal(size=rows),
    })
    y = pd.Series(building_ids.astype(float) * 1.5 + rng.normal(size=rows) * 0.05)
    all_rows = list(range(rows))
    # Interleaved folds so every entity spans several folds (a contiguous
    # split would align with the contiguous entity blocks and leave every
    # building wholly inside a single fold).
    folds = [[row for row in all_rows if row % 5 == part] for part in range(5)]
    config = {"task_type": "regression",
              "oof_folds": {"rows": all_rows, "folds": folds}}
    return frame, y, config


class PanelStatisticsTests(unittest.TestCase):
    def test_entity_mean_excludes_the_rows_own_fold(self):
        from qwen_research.features import _empirical_bayes_m, _entity_key
        train, y, config = _panel_fixture()
        test = train.iloc[:5].copy().reset_index(drop=True)
        x, xt, info = build_feature_frame(train, test, y, config,
                                          ["panel_target_stats"])
        self.assertTrue(info["panel_activated"], info)
        # The greedy panel-signature search must discover the per-building
        # identity column and never admit per-row noise.
        self.assertIn("floor_area", info["panel_stable_numeric_columns"])
        self.assertNotIn("energy_rating", info["panel_stable_numeric_columns"])
        self.assertGreaterEqual(info["panel_signature"], 0.9)
        mean = x["entity__oof_target_mean"]
        # Entities present outside the row's fold must match the manual
        # hierarchical Empirical-Bayes computation exactly; entities wholly
        # inside one fold must fall back to the fold-excluded prior, never
        # to their own targets.
        rows = np.asarray(config["oof_folds"]["rows"])
        folds = [np.asarray(fold) for fold in config["oof_folds"]["folds"]]
        stable = info["panel_stable_numeric_columns"]
        coarse = _entity_key(train, "year_factor", [])
        exact = _entity_key(train, "year_factor", stable)
        targets = y.astype(float)
        dev = rows[rows < len(train)]
        grouped = targets.iloc[dev].groupby(exact.iloc[dev].to_numpy())
        m_eb = _empirical_bayes_m(grouped.size(), grouped.var(ddof=1),
                                  grouped.mean())
        self.assertGreaterEqual(m_eb, 0.01)
        covered = 0
        for fold in folds:
            inside = fold[fold < len(train)]
            outside = np.setdiff1d(dev, inside)
            prior = float(targets.iloc[outside].mean())
            coarse_out = coarse.iloc[outside].to_numpy()
            exact_out = exact.iloc[outside].to_numpy()
            coarse_groups = targets.iloc[outside].groupby(coarse_out)
            coarse_est = (coarse_groups.mean() * coarse_groups.size()
                          + m_eb * prior) / (coarse_groups.size() + m_eb)
            expected = {}
            for key, member in targets.iloc[outside].groupby(exact_out):
                coarse_key = coarse_out[exact_out == key][0]
                base = float(coarse_est.loc[coarse_key])
                expected[key] = (member.sum() + m_eb * base) / (len(member) + m_eb)
            expected = exact.iloc[inside].map(expected)
            has_statistic = expected.notna().to_numpy()
            np.testing.assert_allclose(mean.to_numpy()[inside][has_statistic],
                                       expected.to_numpy()[has_statistic], rtol=1e-6)
            covered += int(has_statistic.sum())
            # Rows without an out-of-fold view carry the fold-excluded prior,
            # which must differ from their own entity mean (leak guard).
            uncovered = ~has_statistic
            if uncovered.any():
                values = mean.to_numpy()[inside][uncovered]
                # Exact prior equality proves no entity-specific target
                # leaked into rows without an out-of-fold view (entities in
                # this fold average far from the pooled prior).
                np.testing.assert_allclose(values, prior, rtol=1e-5)
        self.assertGreater(covered, 0)

    def test_lags_exclude_the_rows_own_fold(self):
        from qwen_research.features import _entity_key
        train, y, config = _panel_fixture()
        test = train.iloc[:5].copy().reset_index(drop=True)
        x, xt, info = build_feature_frame(train, test, y, config,
                                          ["panel_target_stats"])
        self.assertIn("entity__last_target", x.columns)
        stable = info["panel_stable_numeric_columns"]
        exact = _entity_key(train, "year_factor", stable)
        rows = np.asarray(config["oof_folds"]["rows"])
        folds = [np.asarray(fold) for fold in config["oof_folds"]["folds"]]
        times = train["year_factor"].astype(float)
        covered = 0
        for fold in folds:
            inside = fold[fold < len(train)]
            outside = np.setdiff1d(rows[rows < len(train)], inside)
            hist_t = times.iloc[outside]
            hist_y = y.astype(float).iloc[outside]
            hist_key = exact.iloc[outside]
            prior = float(hist_y.mean())
            for position in inside[:20]:
                same_entity = hist_key == exact.iloc[position]
                earlier = same_entity & (hist_t <= times.iloc[position])
                if earlier.any():
                    # The latest strictly-outside observation at or before
                    # this row's time; own fold rows must never appear.
                    latest = hist_t[earlier].max()
                    expected = float(hist_y[earlier & (hist_t == latest)].iloc[0])
                    self.assertAlmostEqual(float(x["entity__last_target"].iloc[position]),
                                           expected, places=5)
                    covered += 1
                else:
                    # No earlier out-of-fold history: the fold prior fills in,
                    # never the row's own fold targets (leak guard).
                    self.assertAlmostEqual(float(x["entity__last_target"].iloc[position]),
                                           prior, places=5)
        self.assertGreater(covered, 0)

    def test_exact_integer_keys_and_zero_anomalies(self):
        from qwen_research.features import (_key_column_values,
                                            _positive_anomalies_to_nan)
        integral = pd.Series([1952.0, 1950.0, 165983.0, np.nan])
        np.testing.assert_array_equal(
            _key_column_values(integral).to_numpy()[:3],
            np.array(["1952", "1950", "165983"]))
        # Three-digit rounding used to glue 1952 and 1950; fractions keep
        # five significant digits now.
        fractional = pd.Series([12.345678, 12.346501])
        self.assertNotEqual(_key_column_values(fractional).iloc[0],
                            _key_column_values(fractional).iloc[1])
        positives = pd.Series([1900.0, 1952.0, 0.0, 1987.0])
        self.assertTrue(np.isnan(_positive_anomalies_to_nan(positives).iloc[2]))
        signed = pd.Series([-5.0, 0.0, 3.0])
        self.assertEqual(_positive_anomalies_to_nan(signed).iloc[1], 0.0)

    def test_key_healing_fills_only_unambiguous_gaps(self):
        from qwen_research.features import _heal_key_columns
        combined = pd.DataFrame({
            "facility_type": ["A", "A", "A", "B", "B", "B"],
            "year_built": [1952.0, 1952.0, np.nan, 1970.0, np.nan, np.nan],
            "floor_area": [100.0, 100.0, 100.0, 200.0, np.nan, 999.0],
        })
        healed = _heal_key_columns(combined,
                                   ["facility_type", "year_built", "floor_area"])
        # Row 2: facility A carries exactly one year -> healed.
        self.assertEqual(float(healed["year_built"].iloc[2]), 1952.0)
        # Rows 4-5: their floor areas disagree (200 vs 999), so the year is
        # ambiguous; and their own key gaps block unambiguous anchoring.
        self.assertTrue(np.isnan(healed["year_built"].iloc[4]))
        self.assertTrue(np.isnan(healed["year_built"].iloc[5]))
        self.assertTrue(np.isnan(healed["floor_area"].iloc[4]))
        # Row 5 was never missing a floor value.
        self.assertEqual(float(healed["floor_area"].iloc[5]), 999.0)

    def test_blocks_without_triggers_change_nothing(self):
        rng = np.random.default_rng(5)
        train = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
        y = pd.Series(rng.normal(size=300))
        config = {"task_type": "regression", "oof_folds": {}}
        test = train.iloc[:10].copy().reset_index(drop=True)
        x, xt, info = build_feature_frame(train, test, y, config, list(FEATURE_BLOCKS))
        self.assertFalse(info["panel_activated"])
        self.assertEqual(info["added_columns"], 0)
        self.assertEqual(list(x.columns), list(train.columns))

    def test_output_frames_are_finite_and_row_aligned(self):
        train, y, config = _panel_fixture(buildings=130, years=8)
        train["jan_min_temp"] = np.linspace(-10, 10, len(train))
        train["jan_max_temp"] = np.linspace(0, 20, len(train))
        test = train.iloc[:7].copy().reset_index(drop=True)
        original = set(train.columns)
        x, xt, info = build_feature_frame(train, test, y, config,
                                          ["symmetric_pairs", "panel_target_stats",
                                           "missing_group_stats"])
        self.assertEqual(len(x), len(train))
        self.assertEqual(len(xt), len(test))
        added = [name for name in x.columns if name not in original]
        self.assertTrue(added)
        for frame in (x, xt):
            for name in added:
                self.assertTrue(np.isfinite(pd.to_numeric(frame[name], errors="coerce")).all(),
                                name)


class CalibrationTests(unittest.TestCase):
    def test_multipliers_recover_a_rare_class_lost_by_argmax(self):
        rng = np.random.default_rng(7)
        classes = ["common", "rare"]
        truth = np.asarray(["common"] * 60 + ["rare"] * 20)
        matrix = np.zeros((80, 2))
        matrix[:60, 0] = rng.uniform(0.55, 0.9, 60)
        matrix[:60, 1] = 1 - matrix[:60, 0]
        matrix[60:, 0] = rng.uniform(0.45, 0.55, 20)   # barely loses argmax
        matrix[60:, 1] = 1 - matrix[60:, 0]
        multipliers, calibrated, baseline = optimize_class_multipliers(
            matrix, truth, classes)
        self.assertGreater(calibrated, baseline)
        labels = calibrated_argmax(matrix, classes, multipliers)
        self.assertTrue((labels[60:] == "rare").mean() > 0.5)
        # Calibration never degrades the fitted metric below the argmax baseline.
        self.assertGreaterEqual(calibrated, baseline - 1e-12)

    def test_calibration_never_moves_when_it_cannot_help(self):
        matrix = np.asarray([[0.9, 0.1], [0.2, 0.8], [0.85, 0.15], [0.3, 0.7]])
        truth = ["a", "b", "a", "b"]
        multipliers, calibrated, baseline = optimize_class_multipliers(
            matrix, truth, ["a", "b"])
        self.assertAlmostEqual(calibrated, baseline)
        np.testing.assert_allclose(multipliers, np.ones(2))


class ClassWeightTests(unittest.TestCase):
    def test_power_weights_are_normalized_and_favor_rare_classes(self):
        labels = ["a"] * 90 + ["b"] * 10
        weights = power_class_weights(labels, 0.5)
        self.assertAlmostEqual(weights.mean(), 1.0)
        self.assertGreater(weights[90:].mean(), weights[:90].mean())
        self.assertIsNone(power_class_weights(["a"] * 100, 0.5))

    def test_schema_accepts_blocks_and_power_and_rejects_garbage(self):
        full = {"iterations": 100, "depth": 6, "learning_rate": 0.05,
                "l2_leaf_reg": 3.0}
        validated = validate_parameters("catboost",
                                        dict(full, feature_blocks=["symmetric_pairs"],
                                             class_weight_power=0.5),
                                        "classification", require_full=True)
        self.assertEqual(validated["feature_blocks"], ["symmetric_pairs"])
        self.assertEqual(validated["class_weight_power"], 0.5)
        with self.assertRaises(AlgorithmError):
            validate_parameters("catboost",
                                dict(full, feature_blocks=["nonexistent_block"]),
                                "classification")
        with self.assertRaises(AlgorithmError):
            validate_parameters("catboost", dict(full, class_weight_power=1.5),
                                "classification")
        with self.assertRaises(AlgorithmError):
            validate_parameters("catboost", dict(full, class_weight_power=0.5),
                                "regression")
        with self.assertRaises(AlgorithmError):
            validate_parameters("catboost", dict(full, feature_blocks=[]), "regression")


class CurriculumTests(unittest.TestCase):
    def test_presets_are_contract_valid_for_both_task_types(self):
        from qwen_research.planner import build_curriculum
        from qwen_research.algorithms import available_algorithms
        available = tuple(available_algorithms())
        for task_type in ("regression", "classification"):
            queue = build_curriculum(task_type, available)
            self.assertGreaterEqual(len(queue), 2, task_type)
            for hypothesis in queue:
                validate_parameters(hypothesis.algorithm, dict(hypothesis.parameters),
                                    task_type, require_full=True)


class WorkerIntegrationTests(unittest.TestCase):
    def test_classification_with_blocks_weights_and_calibration_publishes(self):
        from qwen_research.tabular import CatBoostRunner, prepare_data
        from qwen_research.journal import atomic_json
        from qwen_research.metrics import output_contract
        from qwen_research.submission import PredictionRule, SubmissionSchema, inspect_submission
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rng = np.random.default_rng(23)
            target = pd.Series(rng.choice(["a", "b", "c"], size=240, p=[.6, .3, .1]))
            train = pd.DataFrame({"id": range(240), "x": rng.normal(size=240),
                                  "sbytes": rng.uniform(1, 100, 240),
                                  "dbytes": rng.uniform(1, 100, 240),
                                  "target": target})
            test = pd.DataFrame({"id": range(1000, 1010), "x": rng.normal(size=10),
                                 "sbytes": rng.uniform(1, 100, 10),
                                 "dbytes": rng.uniform(1, 100, 10)})
            train.to_csv(root / "train.csv", index=False)
            test.to_csv(root / "test.csv", index=False)
            pd.DataFrame({"id": test["id"], "target": "a"}).to_csv(
                root / "sample_submission.csv", index=False)
            config = prepare_data(root, "target", "classification", root / "config.json")
            config["metric"] = "Macro F1"
            config["direction"] = "maximize"
            config["output_contract"] = output_contract(
                ["id", "target"], ["id", "x"], "target", "classification",
                "Macro F1", ["a", "b", "c"])
            atomic_json(root / "config.json", config)
            runner = CatBoostRunner(root / "config.json", root / "experiments", threads=1)
            parameters = {"iterations": 60, "depth": 4, "learning_rate": 0.1,
                          "l2_leaf_reg": 3.0,
                          "feature_blocks": ["symmetric_pairs", "group_numeric_stats"],
                          "class_weight_power": 0.5}
            result = runner._launch("fixture", "catboost", parameters, 240,
                                    champion_score=-1e9)
            self.assertEqual(result["status"], "succeeded", result.get("error"))
            diagnostics = result["diagnostics"]
            self.assertGreater(diagnostics["feature_blocks"]["added_columns"], 0)
            self.assertIn("calibration", diagnostics)
            metadata = json.loads(Path(result["artifacts"]["metadata"]).read_text())
            self.assertIn("symmetric_pairs", metadata["feature_blocks"])
            schema = SubmissionSchema.from_sample(
                root / "sample_submission.csv", id_columns=("id",),
                rules={"target": PredictionRule("label", ("a", "b", "c"))})
            inspect_submission(schema, Path(result["artifacts"]["submission"]))


if __name__ == "__main__":
    unittest.main()
