"""Real training checks for the algorithm registry. Fixtures are synthetic.

These verify execution paths and contracts, not model quality; small synthetic
datasets only exercise that each family really trains, predicts and saves.
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from qwen_research.algorithms import (FAMILIES, AlgorithmError, algorithm_schemas,
                                      available_algorithms, predict_family,
                                      prepare_and_fit, validate_parameters)
from qwen_research.tabular import DataError, TabularRunner, prepare_data

AVAILABLE = set(available_algorithms())


def frames(directory, *, classification):
    """Write a small synthetic task: one numeric, one categorical feature."""
    import pandas as pd
    rows = []
    for index in range(90):
        cluster = index % 3
        value = 2.5 * cluster + ((index * 37) % 10) / 25.0
        kind = ("alpha", "beta", "gamma")[cluster] if index % 7 else "rare"
        noise = ((index * 11) % 13) / 40.0
        rows.append({"row_id": f"r{index:03d}", "value": value, "kind": kind,
                     "target": (str("abc"[cluster]) if classification
                                else round(10.0 * cluster + value + noise, 4))})
    frame = pd.DataFrame(rows)
    train = frame.iloc[:72]
    test = frame.iloc[72:]
    train.to_csv(directory / "train.csv", index=False)
    test.drop(columns=["target"]).to_csv(directory / "test.csv", index=False)
    sample = test[["row_id"]].copy()
    sample["target"] = 0.0 if not classification else "a"
    sample.to_csv(directory / "sample_submission.csv", index=False)


def prepared(directory, task_type):
    config_path = Path(directory) / "config.json"
    return prepare_data(str(directory), "target", task_type, config_path)


class RegistryContractTests(unittest.TestCase):
    def test_unknown_parameter_and_incomplete_config_are_rejected(self):
        for name, family in FAMILIES.items():
            if name not in AVAILABLE:
                continue
            with self.assertRaises(AlgorithmError):
                validate_parameters(name, {"unexpected": 1}, "regression")
            with self.assertRaises(AlgorithmError):
                validate_parameters(name, {}, family["task_types"][0], require_full=True)

    def test_out_of_bounds_and_bool_tricks_are_rejected(self):
        with self.assertRaises(AlgorithmError):
            validate_parameters("lightgbm", {"n_estimators": 5, "num_leaves": 31,
                                             "learning_rate": 0.1, "min_child_samples": 10},
                                "regression", require_full=True)
        with self.assertRaises(AlgorithmError):
            validate_parameters("mlp_torch", {"hidden_size": True, "depth": 2, "dropout": 0.1,
                                              "learning_rate": 0.001}, "regression", require_full=True)

    def test_transform_options_are_task_gated(self):
        with self.assertRaises(AlgorithmError):
            validate_parameters("linear", {"regularization": 1.0, "log_target": True},
                                "classification")
        config = validate_parameters("random_forest", {"n_estimators": 100, "max_depth": 8,
                                                       "log_target": True}, "regression")
        self.assertTrue(config["log_target"])

    def test_class_weighting_values(self):
        with self.assertRaises(AlgorithmError):
            validate_parameters("hist_gradient_boosting", {"max_iter": 100, "learning_rate": 0.1,
                                                           "class_weighting": "heavy"},
                                "classification")
        config = validate_parameters("hist_gradient_boosting", {"max_iter": 100, "learning_rate": 0.1,
                                                                "class_weighting": "sqrt"},
                                     "classification")
        self.assertEqual(config["class_weighting"], "sqrt")

    def test_schema_contains_bounds_and_options_for_every_family(self):
        schemas = algorithm_schemas()
        self.assertEqual(set(schemas), set(FAMILIES))
        for name, schema in schemas.items():
            self.assertIn("required", schema)
            for option in ("add_missing_count", "log_target"):
                self.assertIn(option, schema["options"])
            for key in schema["required"]:
                self.assertIn(key, schema["bounds"])


class RobustLossTests(unittest.TestCase):
    """Huber/Quantile training-loss options: regression-gated and bounded."""

    ROBUST_FAMILIES = ("catboost", "lightgbm", "xgboost")
    PLAIN_FAMILIES = ("hist_gradient_boosting", "random_forest", "linear", "mlp_torch")

    def test_options_validate_for_regression_only(self):
        for name in self.ROBUST_FAMILIES:
            if name not in AVAILABLE:
                continue
            config = validate_parameters(name, {"robust_loss": "huber",
                                                "robust_delta": 1.5}, "regression")
            self.assertEqual((config["robust_loss"], config["robust_delta"]), ("huber", 1.5))
            config = validate_parameters(name, {"robust_loss": "quantile",
                                                "quantile_alpha": 0.4}, "regression")
            self.assertEqual((config["robust_loss"], config["quantile_alpha"]), ("quantile", 0.4))
            with self.assertRaises(AlgorithmError):
                validate_parameters(name, {"robust_loss": "huber"}, "classification")
            with self.assertRaises(AlgorithmError):
                validate_parameters(name, {"robust_delta": 1.0}, "classification")
            with self.assertRaises(AlgorithmError):
                validate_parameters(name, {"robust_loss": "laplace"}, "regression")
            with self.assertRaises(AlgorithmError):
                validate_parameters(name, {"robust_delta": 9.0}, "regression")
            with self.assertRaises(AlgorithmError):
                validate_parameters(name, {"robust_delta": 0.01}, "regression")
            with self.assertRaises(AlgorithmError):
                validate_parameters(name, {"robust_loss": "quantile",
                                           "quantile_alpha": 0.01}, "regression")
            with self.assertRaises(AlgorithmError):
                validate_parameters(name, {"robust_loss": "quantile",
                                           "quantile_alpha": 0.99}, "regression")

    def test_plain_families_reject_robust_options(self):
        for name in self.PLAIN_FAMILIES:
            if name not in AVAILABLE:
                continue
            with self.assertRaises(AlgorithmError):
                validate_parameters(name, {"robust_loss": "huber"}, "regression")

    def test_schemas_expose_robust_options_for_boosting_families_only(self):
        schemas = algorithm_schemas()
        for name in self.ROBUST_FAMILIES:
            if name not in AVAILABLE:
                continue
            for option in ("robust_loss", "robust_delta", "quantile_alpha"):
                self.assertIn(option, schemas[name]["options"])
        for name in self.PLAIN_FAMILIES:
            for option in ("robust_loss", "robust_delta", "quantile_alpha"):
                self.assertNotIn(option, schemas[name]["options"])


class FamilyTrainingTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import pandas as pd
        self.np = np
        self.pd = pd
        rng = np.random.default_rng(7)
        n = 96
        self.x = pd.DataFrame({
            "value": rng.normal(size=n).round(4),
            "count": rng.integers(0, 5, size=n).astype(float),
            "kind": pd.Series(rng.choice(["x", "y", "z"], size=n)).where(
                rng.random(n) > 0.1, other=None).astype(object),
        })
        self.kind_columns = ["kind"]
        cluster = self.x["kind"].fillna("z").map({"x": 0.0, "y": 1.0, "z": 2.0})
        self.y_regression = pd.Series(3.0 * self.x["value"] + cluster + rng.normal(0, .1, size=n)).round(5)
        self.y_classes = pd.Series(np.where(self.x["value"] > 0.3, "p",
                                   np.where(self.x["value"] < -0.3, "q", "r")))

    def fit(self, algorithm, task_type, **overrides):
        parameters = validate_parameters(algorithm, dict(overrides), task_type, require_full=True)
        parameters.pop("add_missing_count", None)
        parameters.pop("log_target", None)
        x_fit, y_fit = self.x.iloc[:64], (self.y_regression if task_type == "regression"
                                          else self.y_classes).iloc[:64]
        x_valid, y_valid = self.x.iloc[64:], (self.y_regression if task_type == "regression"
                                              else self.y_classes).iloc[64:]
        return prepare_and_fit(algorithm, task_type, parameters, x_fit, y_fit, x_valid, y_valid,
                               self.x, self.x.iloc[64:], self.kind_columns,
                               threads=2, seed=11, optimize_macro_f1=False)

    def check(self, algorithm, task_type, best_iterations, **overrides):
        prep, model, best = self.fit(algorithm, task_type, **overrides)
        prediction = predict_family(algorithm, task_type, model, prep.transform(self.x.iloc[64:]))
        self.assertEqual(len(prediction), 32)
        self.assertTrue(self.np.isfinite(prediction.astype(float)).all()
                        if task_type == "regression" else set(prediction) <= set(self.y_classes))
        if task_type == "regression":
            rmse = float(self.np.sqrt(((prediction - self.y_regression.iloc[64:].to_numpy()) ** 2).mean()))
            self.assertLess(rmse, 2.0)  # synthetic signal must be learned, fixtures are not random
        if best_iterations is not None:
            self.assertIsInstance(best, int)
            self.assertGreaterEqual(best, 1)
        return prediction

    def test_lightgbm(self):
        if "lightgbm" not in AVAILABLE:
            self.skipTest("lightgbm unavailable")
        self.check("lightgbm", "regression", 1, n_estimators=60, num_leaves=8,
                   learning_rate=0.1, min_child_samples=5)
        self.check("lightgbm", "classification", 1, n_estimators=60, num_leaves=8,
                   learning_rate=0.1, min_child_samples=5, class_weighting="sqrt")

    def test_robust_loss_objectives_train_and_predict(self):
        if "lightgbm" in AVAILABLE:
            self.check("lightgbm", "regression", 1, n_estimators=60, num_leaves=8,
                       learning_rate=0.1, min_child_samples=5,
                       robust_loss="huber", robust_delta=1.2)
        if "xgboost" in AVAILABLE:
            self.check("xgboost", "regression", 1, n_estimators=40, max_depth=3,
                       learning_rate=0.2, robust_loss="quantile", quantile_alpha=0.5)

    def test_xgboost(self):
        if "xgboost" not in AVAILABLE:
            self.skipTest("xgboost unavailable")
        self.check("xgboost", "regression", 1, n_estimators=40, max_depth=3, learning_rate=0.2)
        self.check("xgboost", "classification", 1, n_estimators=40, max_depth=3, learning_rate=0.2)

    def test_hist_gradient_boosting(self):
        if "hist_gradient_boosting" not in AVAILABLE:
            self.skipTest("sklearn unavailable")
        self.check("hist_gradient_boosting", "regression", None, max_iter=60, learning_rate=0.1)
        self.check("hist_gradient_boosting", "classification", None, max_iter=60,
                   learning_rate=0.1, class_weighting="balanced")

    def test_random_forest(self):
        if "random_forest" not in AVAILABLE:
            self.skipTest("sklearn unavailable")
        self.check("random_forest", "regression", None, n_estimators=50, max_depth=6)
        self.check("random_forest", "classification", None, n_estimators=50, max_depth=6)

    def test_linear(self):
        if "linear" not in AVAILABLE:
            self.skipTest("sklearn unavailable")
        self.check("linear", "regression", None, regularization=1.0)
        self.check("linear", "classification", None, regularization=1.0,
                   class_weighting="balanced")

    def test_mlp_torch(self):
        if "mlp_torch" not in AVAILABLE:
            self.skipTest("torch unavailable")
        self.check("mlp_torch", "regression", 1, hidden_size=32, depth=2, dropout=0.0,
                   learning_rate=0.01, epochs=8, batch_size=32)
        self.check("mlp_torch", "classification", 1, hidden_size=32, depth=1, dropout=0.0,
                   learning_rate=0.02, epochs=8, batch_size=32)

    def test_unseen_category_maps_to_dedicated_code(self):
        if "hist_gradient_boosting" not in AVAILABLE:
            self.skipTest("sklearn unavailable")
        prep, model, _ = self.fit("hist_gradient_boosting", "regression",
                                  max_iter=30, learning_rate=0.1)
        mutated = self.x.iloc[64:].copy()
        mutated["kind"] = "brand_new_level"
        prediction = predict_family("hist_gradient_boosting", "regression",
                                    model, prep.transform(mutated))
        self.assertEqual(len(prediction), 32)
        self.assertTrue(self.np.isfinite(prediction).all())


class RunnerIntegrationTests(unittest.TestCase):
    def task_spec(self, task_type, validation_id, metric):
        return SimpleNamespace(task_type=task_type, validation_id=validation_id, metric=metric)

    def proposal(self, algorithm, parameters):
        return SimpleNamespace(algorithm=algorithm, parameters=parameters, feature_code=None)

    def run_experiment(self, runner, task, experiment_id, algorithm, parameters):
        spec = SimpleNamespace(experiment_id=experiment_id,
                               proposal=self.proposal(algorithm, parameters))
        return runner.run(task, spec, timeout_s=180)

    def test_end_to_end_generic_training_publication_and_reload(self):
        if "hist_gradient_boosting" not in AVAILABLE:
            self.skipTest("sklearn unavailable")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            root = Path(directory)
            frames(root, classification=True)
            config = prepared(root, "classification")
            task = self.task_spec("classification", config["validation_id"], "Macro F1")
            runner = TabularRunner(root / "config.json", root / "experiments", threads=2)
            # The first successful experiment always refits and saves artifacts.
            better = self.run_experiment(runner, task, "e000", "hist_gradient_boosting",
                                         {"max_iter": 80, "learning_rate": 0.15,
                                          "class_weighting": "balanced"})
            self.assertEqual(better.status, "succeeded", better.error)
            runner.champion_score = better.score
            metadata = json.loads(Path(better.artifacts["metadata"]).read_text(encoding="utf-8"))
            self.assertEqual(metadata["algorithm"], "hist_gradient_boosting")
            self.assertIn("audit_parameters", metadata)
            self.assertEqual(Path(better.artifacts["model"]).name, "model.joblib")
            self.assertTrue(Path(better.artifacts["submission"]).is_file())
            # A losing family run must not save artifacts (refit is skipped).
            baseline = self.run_experiment(runner, task, "e001", "baseline", {})
            if baseline.status == "succeeded" and baseline.score <= runner.champion_score:
                self.assertNotIn("submission", baseline.artifacts)
                self.assertNotIn("model", baseline.artifacts)
                self.assertLessEqual(set(baseline.artifacts), {"oof", "oof_test"})
            # Duplicate effective configuration is refused without a new launch.
            with self.assertRaises(DataError):
                self.run_experiment(runner, task, "e002", "hist_gradient_boosting",
                                    {"max_iter": 80, "learning_rate": 0.15,
                                     "class_weighting": "balanced"})
            # Same parameters for a different family stay allowed.
            unavailable = SimpleNamespace(experiment_id="e003", proposal=self.proposal(
                "never_registered", {}))
            with self.assertRaises(DataError):
                runner.run(task, unavailable, timeout_s=30)
            # Audit refits the recorded configuration on untouched rows.
            audit = runner.audit(SimpleNamespace(experiment_id="e001",
                                                 proposal=self.proposal(
                                                     "hist_gradient_boosting", {})),
                                 better, timeout_s=180)
            self.assertEqual(audit["status"], "succeeded", audit.get("error"))
            # Saved bundle predicts standalone, without training or API access.
            from qwen_research.predict import predict_saved
            model_directory = Path(better.artifacts["model"]).parent
            outcome = predict_saved(model_directory, root / "test.csv",
                                    root / "sample_submission.csv", root / "reloaded.csv",
                                    threads=2)
            self.assertTrue(outcome["source"].startswith("saved_real_model_"))
            self.assertEqual(outcome["rows"], 18)
            import pandas as pd
            reloaded = pd.read_csv(root / "reloaded.csv", dtype=str)
            self.assertEqual(len(reloaded), 18)
            self.assertTrue(set(reloaded["target"]) <= {"a", "b", "c"})

    def test_end_to_end_catboost_regression_still_works(self):
        if "catboost" not in AVAILABLE:
            self.skipTest("catboost unavailable")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            root = Path(directory)
            frames(root, classification=False)
            config = prepared(root, "regression")
            task = self.task_spec("regression", config["validation_id"], "RMSE")
            runner = TabularRunner(root / "config.json", root / "experiments", threads=2)
            result = self.run_experiment(runner, task, "e000", "catboost",
                                         {"iterations": 60, "depth": 4, "learning_rate": 0.2,
                                          "l2_leaf_reg": 3.0})
            self.assertEqual(result.status, "succeeded", result.error)
            metadata = json.loads(Path(result.artifacts["metadata"]).read_text(encoding="utf-8"))
            self.assertEqual(metadata.get("algorithm", "catboost"), "catboost")
            self.assertTrue(Path(result.artifacts["model"]).name == "model.cbm")
            from qwen_research.predict import predict_saved
            outcome = predict_saved(Path(result.artifacts["model"]).parent, root / "test.csv",
                                    root / "sample_submission.csv", root / "reloaded.csv",
                                    threads=2)
            self.assertEqual(outcome["source"], "saved_real_catboost_model")

    def test_end_to_end_catboost_robust_loss(self):
        if "catboost" not in AVAILABLE:
            self.skipTest("catboost unavailable")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            root = Path(directory)
            frames(root, classification=False)
            config = prepared(root, "regression")
            task = self.task_spec("regression", config["validation_id"], "RMSE")
            runner = TabularRunner(root / "config.json", root / "experiments", threads=2)
            # The option keys must map to a CatBoost loss_function, never reach
            # the constructor; OOF folds refit with the same robust loss.
            result = self.run_experiment(runner, task, "e000", "catboost",
                                         {"iterations": 60, "depth": 4, "learning_rate": 0.2,
                                          "l2_leaf_reg": 3.0, "robust_loss": "huber",
                                          "robust_delta": 1.0})
            self.assertEqual(result.status, "succeeded", result.error)
            self.assertEqual(result.diagnostics["oof"]["status"], "saved",
                             result.diagnostics.get("oof"))
            metadata = json.loads(Path(result.artifacts["metadata"]).read_text(encoding="utf-8"))
            self.assertEqual(metadata["parameters"]["loss_function"], "Huber:delta=1.0")
            self.assertEqual(metadata["audit_parameters"]["loss_function"], "Huber:delta=1.0")
            self.assertTrue(Path(result.artifacts["model"]).name == "model.cbm")


if __name__ == "__main__":
    unittest.main()
