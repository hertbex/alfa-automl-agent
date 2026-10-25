"""Two-stage model checks: hybrid init scores and rare-vs-frequent classifier.

Synthetic fixtures only exercise contracts and honesty properties (own-label
exclusion, alignment, fallback guards), never model quality claims.
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from qwen_research.tabular import DataError, TabularRunner, prepare_data
from qwen_research.two_stage import (TwoStageClassifier, fold_init_scores,
                                     frequency_split, hybrid_init_scores)

try:
    from qwen_research.algorithms import available_algorithms, validate_parameters
    AVAILABLE = set(available_algorithms())
except Exception:  # pragma: no cover - registry unavailable
    AVAILABLE = set()


def panel_frames(directory, rows=1200):
    """Synthetic building-like panel: entities observed over six years."""
    rng = np.random.default_rng(7)
    entities = 200
    year_of = rng.integers(1, 7, size=rows)
    base = rng.normal(40.0, 8.0, size=entities)
    entity = rng.integers(0, entities, size=rows)
    facility = np.where(entity % 3 == 0, "office",
                        np.where(entity % 3 == 1, "retail", "school"))
    size = 500 + (entity * 37) % 900
    target = (base[entity] + 0.01 * size + 0.5 * year_of
              + rng.normal(0, 2.0, size=rows))
    frame = pd.DataFrame({
        "row_id": [f"r{index:04d}" for index in range(rows)],
        "year": year_of,
        "facility_type": facility,
        "floor_area": size,
        "target": np.round(target, 4)})
    train, test = frame.iloc[:1000], frame.iloc[1000:]
    train.to_csv(directory / "train.csv", index=False)
    test.drop(columns=["target"]).to_csv(directory / "test.csv", index=False)
    sample = test[["row_id"]].copy()
    sample["target"] = 0.0
    sample.to_csv(directory / "sample_submission.csv", index=False)


def skewed_classification_frames(directory, rows=2200):
    """Five classes with skewed supports: A/B frequent, C/D/E rare."""
    rng = np.random.default_rng(11)
    labels = (["A"] * 1100 + ["B"] * 600 + ["C"] * 280 + ["D"] * 140 + ["E"] * 80)
    rng.shuffle(labels)
    codes = np.asarray([ord(label) - ord("A") for label in labels])
    numeric = rng.normal(0, 1, size=(rows, 3)) + 2.5 * codes.reshape(-1, 1)
    frame = pd.DataFrame({
        "row_id": [f"r{index:04d}" for index in range(rows)],
        "f0": np.round(numeric[:, 0], 4),
        "f1": np.round(numeric[:, 1], 4),
        "f2": np.round(numeric[:, 2], 4),
        "kind": pd.Series(codes).map({0: "alpha", 1: "beta", 2: "gamma",
                                      3: "delta", 4: "epsilon"}),
        "target": labels})
    train, test = frame.iloc[:1800], frame.iloc[1800:]
    train.to_csv(directory / "train.csv", index=False)
    test.drop(columns=["target"]).to_csv(directory / "test.csv", index=False)
    sample = test[["row_id"]].copy()
    sample["target"] = "A"
    sample.to_csv(directory / "sample_submission.csv", index=False)


class FrequencySplitTests(unittest.TestCase):
    def test_prefix_covers_required_share(self):
        labels = ["A"] * 100 + ["B"] * 60 + ["C"] * 25 + ["D"] * 10 + ["E"] * 5
        frequent, rare, share = frequency_split(labels)
        self.assertEqual(frequent, ["A", "B"])
        self.assertEqual(rare, ["C", "D", "E"])
        self.assertAlmostEqual(share, 40 / 200)

    def test_degenerate_supports_return_none(self):
        labels = ["A"] * 50 + ["B"] * 50 + ["C"] * 50
        self.assertEqual(frequency_split(labels), (None, None, 0.0))
        labels = ["A"] * 50 + ["B"] * 50
        self.assertEqual(frequency_split(labels), (None, None, 0.0))


class HybridInitScoreTests(unittest.TestCase):
    def fixture(self, rows=600):
        rng = np.random.default_rng(3)
        # Warm rows come from shared entities; a middle block holds cold
        # singletons (no entity history) exactly like new buildings.
        entity = rng.integers(0, 120, size=rows)
        start = rows // 2
        entity[start:start + max(1, min(50, rows // 12))] = np.arange(
            1000, 1000 + max(1, min(50, rows // 12)))
        year = rng.integers(1, 7, size=rows)
        x = pd.DataFrame({
            "year": year,
            "facility_type": pd.Series(entity % 3).map(
                {0: "office", 1: "retail", 2: "school"}),
            "floor_area": 500 + (entity * 37) % 900})
        xt = x.iloc[:100].copy()
        labels = pd.Series(30.0 + (entity * 13) % 40 + rng.normal(0, 1.0, size=rows))
        # Entity history columns exactly as the panel block emits them:
        # count counts the entity's OTHER rows, so singletons are cold.
        eb = labels.mean() * np.ones(rows)
        count = np.zeros(rows)
        for value in np.unique(entity):
            mask = entity == value
            others = int(mask.sum()) - 1
            count[mask] = others
            if others > 0:
                eb[mask] = labels[mask].mean()
        x["entity_v2__mean"] = eb
        x["entity_v2__count"] = count
        xt["entity_v2__mean"] = labels.mean()
        xt["entity_v2__count"] = 0
        return x, xt, labels

    def l1_parameters(self):
        return {"n_estimators": 60, "num_leaves": 7, "learning_rate": 0.1,
                "min_child_samples": 5}

    def test_warm_rows_take_the_eb_prior_exactly(self):
        if "lightgbm" not in AVAILABLE:
            self.skipTest("lightgbm unavailable")
        x, xt, labels = self.fixture()
        pool = np.arange(500)
        f0, f0_test, info = hybrid_init_scores(
            x, xt, labels, pool, "lightgbm", self.l1_parameters(),
            ["facility_type"], threads=2, seed=5)
        self.assertTrue(info["active"])
        warm = x["entity_v2__count"].to_numpy() > 0
        self.assertTrue(warm.any())
        np.testing.assert_allclose(f0[warm], x["entity_v2__mean"].to_numpy()[warm])
        self.assertTrue(np.isfinite(f0).all() and np.isfinite(f0_test).all())
        self.assertEqual(info["mode"], "hybrid")

    def test_pool_rows_never_appear_in_their_own_l1_fold(self):
        if "lightgbm" not in AVAILABLE:
            self.skipTest("lightgbm unavailable")
        from unittest.mock import patch
        import qwen_research.two_stage as two_stage_module
        x, xt, labels = self.fixture()
        pool = np.arange(500)
        calls = []
        real_fit = two_stage_module._fit_any

        def spy(algorithm, kind, parameters, x_fit, y_fit, x_eval, y_eval, *rest,
                **kwargs):
            calls.append((list(x_fit.index), list(x_eval.index) if x_eval is not None else []))
            return real_fit(algorithm, kind, parameters, x_fit, y_fit, x_eval,
                            y_eval, *rest, **kwargs)

        with patch.object(two_stage_module, "_fit_any", spy):
            two_stage_module.hybrid_init_scores(
                x, xt, labels, pool, "lightgbm", self.l1_parameters(),
                ["facility_type"], threads=2, seed=5)
        fold_calls = [call for call in calls if len(call) == 2 and call[1]
                      and set(call[0]) <= set(pool.tolist())
                      and set(call[1]) <= set(pool.tolist())]
        self.assertGreaterEqual(len(fold_calls), 3)
        covered = set()
        for fit_rows, eval_rows in fold_calls:
            self.assertFalse(set(fit_rows) & set(eval_rows),
                             "an L1 fold trained on its own evaluation rows")
            covered.update(eval_rows)
        self.assertEqual(covered, set(pool.tolist()))

    def test_small_pool_degrades_to_inactive(self):
        if "lightgbm" not in AVAILABLE:
            self.skipTest("lightgbm unavailable")
        x, xt, labels = self.fixture(rows=40)
        f0, f0_test, info = hybrid_init_scores(
            x, xt, labels, np.arange(6), "lightgbm", self.l1_parameters(),
            ["facility_type"], threads=2, seed=5)
        self.assertFalse(info["active"])
        np.testing.assert_array_equal(f0, np.zeros(len(x)))

    def test_cold_training_rows_use_saved_oof_not_full_fit_predictions(self):
        from unittest.mock import patch
        import qwen_research.two_stage as stage
        x,xt,y=self.fixture(rows=100)
        x['entity_v2__count']=0
        pool=np.arange(60)
        def fit(*args,**kwargs):
            return None,set(args[3].index),20,None
        def predict(algorithm,kind,prep,model,frame):
            return np.asarray([999. if i in model else 7. for i in frame.index])
        with patch.object(stage,'_fit_any',fit), patch.object(stage,'_predict_any',predict), \
                patch.object(stage,'_last_iterations',return_value=20):
            f0,_,info=stage.hybrid_init_scores(x,xt,y,pool,'lightgbm',
                self.l1_parameters(),['facility_type'],threads=2,seed=5)
        self.assertTrue(info['active'])
        np.testing.assert_array_equal(f0[pool],np.full(len(pool),7.))

    def test_missing_eb_columns_deactivate_the_stage(self):
        if "lightgbm" not in AVAILABLE:
            self.skipTest("lightgbm unavailable")
        x, xt, labels = self.fixture()
        plain = x.drop(columns=["entity_v2__mean", "entity_v2__count"])
        plain_xt = xt.drop(columns=["entity_v2__mean", "entity_v2__count"])
        f0, f0_test, info = hybrid_init_scores(
            plain, plain_xt, labels, np.arange(500), "lightgbm",
            self.l1_parameters(), ["facility_type"], threads=2, seed=5)
        self.assertFalse(info["active"])
        self.assertIn("panel EB columns", info["reason"])
        np.testing.assert_array_equal(f0, np.zeros(len(plain)))

    def test_fold_variant_matches_warm_column_and_shapes(self):
        if "lightgbm" not in AVAILABLE:
            self.skipTest("lightgbm unavailable")
        x, xt, labels = self.fixture()
        f0, f0_test, info = fold_init_scores(
            x, xt, labels, np.arange(400), "lightgbm", self.l1_parameters(),
            ["facility_type"], threads=2, seed=5)
        self.assertTrue(info["active"])
        self.assertEqual(f0.shape, (len(x),))
        self.assertEqual(f0_test.shape, (len(xt),))
        warm = x["entity_v2__count"].to_numpy() > 0
        np.testing.assert_allclose(f0[warm], x["entity_v2__mean"].to_numpy()[warm])


class TwoStageClassifierTests(unittest.TestCase):
    def data(self):
        rng = np.random.default_rng(11)
        rows = 1500
        labels = (["A"] * 750 + ["B"] * 420 + ["C"] * 180 + ["D"] * 100 + ["E"] * 50)[:rows]
        rng.shuffle(labels)
        codes = np.asarray([ord(label) - ord("A") for label in labels])
        numeric = rng.normal(0, 1, size=(rows, 3)) + 2.5 * codes.reshape(-1, 1)
        x = pd.DataFrame({"f0": numeric[:, 0], "f1": numeric[:, 1],
                          "kind": pd.Series(codes % 2).map({0: "a", 1: "b"})})
        return x, pd.Series(labels)

    def classifier(self):
        if "lightgbm" not in AVAILABLE:
            self.skipTest("lightgbm unavailable")
        x, labels = self.data()
        fit = np.arange(1200)
        valid = np.arange(1200, 1500)
        return TwoStageClassifier(
            "lightgbm", {"n_estimators": 80, "num_leaves": 15,
                         "learning_rate": 0.1, "min_child_samples": 10},
            x, labels, fit, valid, ["kind"], threads=2, seed=5), x, labels, valid

    def test_split_and_probability_contract(self):
        classifier, x, labels, valid = self.classifier()
        self.assertTrue(classifier.info["active"])
        self.assertEqual(classifier.frequent, ["A", "B"])
        self.assertEqual(classifier.rare, ["C", "D", "E"])
        matrix = classifier.predict_rows(x, valid)
        self.assertEqual(matrix.shape, (len(valid), 5))
        self.assertTrue((matrix >= 0).all())
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0, atol=1e-9)
        self.assertEqual([str(value) for value in np.unique(labels)],
                         classifier.classes)

    def test_refit_full_returns_aligned_test_probabilities(self):
        classifier, x, labels, valid = self.classifier()
        xt = x.iloc[valid].reset_index(drop=True)
        matrix = classifier.refit_full(x, labels, xt)
        self.assertEqual(matrix.shape, (len(xt), 5))
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0, atol=1e-9)

    def test_uniform_classes_fall_back_to_inactive(self):
        if "lightgbm" not in AVAILABLE:
            self.skipTest("lightgbm unavailable")
        x, labels = self.data()
        labels = pd.Series(["A", "B", "C"] * 400)
        classifier = TwoStageClassifier(
            "lightgbm", {"n_estimators": 40, "num_leaves": 7,
                         "learning_rate": 0.1, "min_child_samples": 10},
            x, labels, np.arange(1000), np.arange(1000, 1200), ["kind"],
            threads=2, seed=5)
        self.assertFalse(classifier.info["active"])


class RegistryFlagTests(unittest.TestCase):
    def test_flags_are_task_gated(self):
        if "lightgbm" not in AVAILABLE:
            self.skipTest("lightgbm unavailable")
        base = {"n_estimators": 60, "num_leaves": 7, "learning_rate": 0.1,
                "min_child_samples": 5}
        validate_parameters("lightgbm", dict(base, panel_two_stage=True),
                            "regression", require_full=True)
        validate_parameters("lightgbm",
                            dict(base, classification_two_stage=True),
                            "classification", require_full=True)
        with self.assertRaises(Exception):
            validate_parameters("lightgbm", dict(base, panel_two_stage=True),
                                "classification", require_full=True)
        with self.assertRaises(Exception):
            validate_parameters("lightgbm",
                                dict(base, classification_two_stage=True),
                                "regression", require_full=True)


class RunnerIntegrationTests(unittest.TestCase):
    def task_spec(self, task_type, validation_id, metric):
        return SimpleNamespace(task_type=task_type, validation_id=validation_id,
                               metric=metric)

    def run_experiment(self, runner, task, experiment_id, algorithm, parameters):
        spec = SimpleNamespace(
            experiment_id=experiment_id,
            proposal=SimpleNamespace(algorithm=algorithm, parameters=parameters,
                                     feature_code=None))
        return runner.run(task, spec, timeout_s=600)

    def test_regression_two_stage_end_to_end(self):
        if "lightgbm" not in AVAILABLE:
            self.skipTest("lightgbm unavailable")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            root = Path(directory)
            panel_frames(root)
            config = prepare_data(str(root), "target", "regression",
                                  root / "config.json")
            task = self.task_spec("regression", config["validation_id"], "RMSE")
            runner = TabularRunner(root / "config.json", root / "experiments", threads=2)
            outcome = self.run_experiment(runner, task, "e000", "lightgbm", {
                "n_estimators": 120, "num_leaves": 15, "learning_rate": 0.1,
                "min_child_samples": 10, "feature_blocks": ["panel_bayes_v2"],
                "panel_two_stage": True})
            self.assertEqual(outcome.status, "succeeded", outcome.error)
            experiment = Path(outcome.artifacts["metadata"]).parent
            result = json.loads((experiment / "worker-result.json").read_text(encoding="utf-8"))
            stage = result["diagnostics"]["two_stage"]
            self.assertTrue(stage["active"], stage)
            self.assertEqual(stage["mode"], "hybrid")
            self.assertIn("oof", outcome.artifacts)
            oof = np.load(outcome.artifacts["oof"])
            self.assertEqual(str(oof["kind"][0]), "values")
            raw = np.load(outcome.artifacts["oof_test"])
            self.assertTrue(np.isfinite(raw["prediction"]).all())
            self.assertTrue((experiment / "candidate.csv").is_file())

    def test_classification_two_stage_end_to_end(self):
        if "lightgbm" not in AVAILABLE:
            self.skipTest("lightgbm unavailable")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            root = Path(directory)
            skewed_classification_frames(root)
            config = prepare_data(str(root), "target", "classification",
                                  root / "config.json")
            task = self.task_spec("classification", config["validation_id"],
                                  "Macro F1")
            runner = TabularRunner(root / "config.json", root / "experiments", threads=2)
            outcome = self.run_experiment(runner, task, "e000", "lightgbm", {
                "n_estimators": 120, "num_leaves": 15, "learning_rate": 0.1,
                "min_child_samples": 10,
                "feature_blocks": ["symmetric_pairs"],
                "classification_two_stage": True})
            self.assertEqual(outcome.status, "succeeded", outcome.error)
            experiment = Path(outcome.artifacts["metadata"]).parent
            result = json.loads((experiment / "worker-result.json").read_text(encoding="utf-8"))
            stage = result["diagnostics"]["two_stage_classification"]
            self.assertTrue(stage["active"], stage)
            self.assertEqual(stage["frequent"], ["A", "B"])
            self.assertEqual(stage["rare"], ["C", "D", "E"])

    def test_regression_two_stage_rejects_target_transforms(self):
        if "lightgbm" not in AVAILABLE:
            self.skipTest("lightgbm unavailable")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            root = Path(directory)
            panel_frames(root)
            config = prepare_data(str(root), "target", "regression",
                                  root / "config.json")
            task = self.task_spec("regression", config["validation_id"], "RMSE")
            runner = TabularRunner(root / "config.json", root / "experiments", threads=2)
            outcome = self.run_experiment(runner, task, "e000", "lightgbm", {
                "n_estimators": 60, "num_leaves": 7, "learning_rate": 0.1,
                "min_child_samples": 5, "feature_blocks": ["panel_bayes_v2"],
                "panel_two_stage": True, "log_target": True})
            self.assertEqual(outcome.status, "failed", outcome.error)
            self.assertIn("panel_two_stage", outcome.error)


if __name__ == "__main__":
    unittest.main()
