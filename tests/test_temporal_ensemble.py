"""Forecast-regime ensemble: gate math, worker path and leakage isolation.

Fixtures are synthetic; they verify contracts and structural leakage bounds,
not model quality (AGENTS.md rule).
"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from qwen_research.temporal_ensemble import (blend_forecast_champions,
                                             inverse_error_weights)


def make_task():
    return SimpleNamespace(task_type="regression", metric="RMSE", target="target",
                           validation_id="v-test")


class WeightTests(unittest.TestCase):
    def test_inverse_error_weights_sum_to_one(self):
        weights = inverse_error_weights([2.0, 4.0, 8.0])
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertAlmostEqual(weights[0], 4 / 7)
        self.assertTrue(weights[0] > weights[1] > weights[2])

    def test_zero_and_negative_scores_are_bounded(self):
        weights = inverse_error_weights([0.0, 1.0])
        self.assertTrue(all(w > 0 for w in weights))
        self.assertAlmostEqual(sum(weights), 1.0)


class FakeRunner:
    def __init__(self, predictions, scores):
        self.predictions = predictions
        self.scores = scores
        self.calls = []

    def forecast_member(self, publication, *, timeout_s):
        self.calls.append((publication["experiment_id"], timeout_s))
        index = len(self.calls) - 1
        experiment_id = publication["experiment_id"]
        return {"experiment_id": experiment_id, "score": self.scores[experiment_id],
                "rows": self.rows, "kind": "values", "classes": None,
                "prediction": self.predictions[experiment_id], "duration_s": 1.0}


class FakePublisher:
    def __init__(self, root, sample_path):
        self.artifacts_root = root
        self.schema = SimpleNamespace(sample_path=sample_path)
        self.published = []

    def __call__(self, experiment, result):
        self.published.append((experiment, result))
        return SimpleNamespace(experiment_id=experiment.experiment_id)


class WritingPublisher(FakePublisher):
    """Mirrors the real publisher: every accepted publication rewrites
    submission.csv; `fail=True` simulates a publication-time error."""

    def __init__(self, root, sample_path, output_path):
        super().__init__(root, sample_path)
        self.output_path = Path(output_path)
        self.fail = False

    def __call__(self, experiment, result):
        if self.fail:
            raise OSError("simulated publication failure")
        import shutil
        shutil.copyfile(result.artifacts["submission"], self.output_path)
        return super().__call__(experiment, result)


def write_publication(root, experiment_id, values, target="target", score=1.0):
    import pandas as pd
    directory = root / experiment_id
    directory.mkdir(parents=True, exist_ok=True)
    submission = directory / "candidate.csv"
    pd.DataFrame({"row_id": [f"r{i}" for i in range(len(values))],
                  target: values}).to_csv(submission, index=False)
    metadata = directory / "model-metadata.json"
    metadata.write_text("{}", encoding="utf-8")
    return {"experiment_id": experiment_id, "score": score, "algorithm": "catboost",
            "parameters": {}, "metric": "RMSE",
            "artifacts": {"submission": str(submission), "metadata": str(metadata)}}


class GateTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import pandas as pd
        self.np = np
        self.pd = pd

    def build(self, tmp, audit_truth, member_predictions, member_scores, candidate_values=None):
        root = Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        sample_path = root / "sample.csv"
        self.pd.DataFrame({"row_id": [f"r{i}" for i in range(6)],
                           "target": [0.0] * 6}).to_csv(sample_path, index=False)
        config = {"audit_indices": [2, 3, 4, 5]}
        task = make_task()
        y = self.pd.Series([9.0, 11.0, *audit_truth], index=range(6))
        candidate_values = candidate_values or {}
        publications = [write_publication(root, name, candidate_values.get(name, [1.0] * 6))
                        for name in member_predictions]
        runner = FakeRunner(member_predictions, member_scores)
        runner.rows = self.np.asarray(config["audit_indices"])
        publisher = FakePublisher(root / "artifacts", sample_path)
        return task, config, runner, publisher, publications, y

    def test_ensemble_published_on_true_audit_improvement(self):
        truth = self.np.asarray([10.0, 12.0, 14.0, 16.0])
        predictions = {"m1": truth + [2.0, -2.0, 2.0, -2.0],
                       "m2": truth + [-2.0, 2.0, -2.0, 2.0]}
        with tempfile.TemporaryDirectory() as tmp:
            task, config, runner, publisher, publications, y = self.build(
                tmp, truth, predictions, {"m1": 2.0, "m2": 2.0},
                candidate_values={"m1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                                  "m2": [0.0] * 6})
            info = blend_forecast_champions(task, config, runner, publisher,
                                            publications, y=y, timeout_s=200.0)
            self.assertEqual(info["status"], "ensemble_published", info)
            self.assertEqual(info["ensemble_audit_score"], 0.0)
            self.assertEqual(len(publisher.published), 1)
            experiment, result = publisher.published[0]
            self.assertEqual(result.status, "succeeded")
            csv = result.artifacts["submission"]
            blended = self.pd.read_csv(csv)["target"].to_numpy()
            # Weights 0.5/0.5 over forecasts [1..6] and [0..0].
            self.np.testing.assert_allclose(blended, [0.5, 1.0, 1.5, 2.0, 2.5, 3.0])

    def test_champion_kept_when_blend_does_not_improve_audit(self):
        truth = self.np.asarray([10.0, 12.0, 14.0, 16.0])
        predictions = {"m1": truth + 1.0, "m2": truth + 5.0}
        with tempfile.TemporaryDirectory() as tmp:
            task, config, runner, publisher, publications, y = self.build(
                tmp, truth, predictions, {"m1": 1.0, "m2": 5.0})
            info = blend_forecast_champions(task, config, runner, publisher,
                                            publications, y=y, timeout_s=200.0)
            self.assertEqual(info["status"], "single_model_kept", info)
            self.assertEqual(len(publisher.published), 0)
            self.assertGreater(info["ensemble_audit_score"], info["single_audit_score"])

    def test_skips_without_two_candidates_or_audit_rows(self):
        truth = self.np.asarray([10.0, 12.0, 14.0, 16.0])
        predictions = {"m1": truth}
        with tempfile.TemporaryDirectory() as tmp:
            task, config, runner, publisher, publications, y = self.build(
                tmp, truth, predictions, {"m1": 2.0})
            info = blend_forecast_champions(task, config, runner, publisher,
                                            publications, y=y, timeout_s=200.0)
            self.assertEqual(info["status"], "skipped")
            self.assertIn("two", info["reason"])
        with tempfile.TemporaryDirectory() as tmp:
            task, config, runner, publisher, publications, y = self.build(
                tmp, truth, predictions, {"m1": 2.0})
            config["audit_indices"] = [5]
            info = blend_forecast_champions(task, config, runner, publisher,
                                            publications, y=y, timeout_s=200.0)
            self.assertEqual(info["status"], "skipped")
        with tempfile.TemporaryDirectory() as tmp:
            task, config, runner, publisher, publications, y = self.build(
                tmp, truth, predictions, {"m1": 2.0})
            info = blend_forecast_champions(task, config, runner, publisher,
                                            publications, y=y, timeout_s=10.0)
            self.assertEqual(info["status"], "skipped")
            self.assertEqual(runner.calls, [])

    def test_classification_and_mismatched_rows_are_refused(self):
        truth = self.np.asarray([10.0, 12.0, 14.0, 16.0])
        predictions = {"m1": truth, "m2": truth + 1.0}
        with tempfile.TemporaryDirectory() as tmp:
            task, config, runner, publisher, publications, y = self.build(
                tmp, truth, predictions, {"m1": 1.0, "m2": 2.0})
            task.task_type = "classification"
            info = blend_forecast_champions(task, config, runner, publisher,
                                            publications, y=y, timeout_s=200.0)
            self.assertEqual(info["status"], "skipped")
        with tempfile.TemporaryDirectory() as tmp:
            task, config, runner, publisher, publications, y = self.build(
                tmp, truth, predictions, {"m1": 1.0, "m2": 2.0})
            runner.rows = self.np.asarray([9, 9, 9, 9])
            info = blend_forecast_champions(task, config, runner, publisher,
                                            publications, y=y, timeout_s=200.0)
            self.assertEqual(info["status"], "skipped")
            self.assertIn("audit rows", info["reason"])

    def test_never_raises_on_broken_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = blend_forecast_champions(make_task(), {}, None, None, [],
                                            y=self.pd.Series(dtype="float64"),
                                            timeout_s=10.0)
            self.assertIn(info["status"], ("skipped", "failed"))


class DirectionGuardTests(unittest.TestCase):
    """P2: the forecast scheme ranks by ascending score and weights by inverse
    error. For maximize metrics (R2) both steps are wrong, so the scheme is
    refused outright and the verified champion stays published."""

    def setUp(self):
        import numpy as np
        import pandas as pd
        self.np = np
        self.pd = pd

    def test_r2_counterexample_refuses_the_scheme_and_keeps_the_champion(self):
        # Mandatory counterexample: model A has R2=0.9, B has R2=0.6. Sorting
        # ascending plus inverse-error weights would prefer B (smaller
        # number); the direction guard must fire before any member training.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.mkdir(parents=True, exist_ok=True)
            sample_path = root / "sample.csv"
            self.pd.DataFrame({"row_id": [f"r{i}" for i in range(6)],
                               "target": [0.0] * 6}).to_csv(sample_path, index=False)
            task = SimpleNamespace(task_type="regression", metric="R2", target="target",
                                   validation_id="v-test")
            config = {"audit_indices": [2, 3, 4, 5]}
            y = self.pd.Series([9.0, 11.0, 10.0, 12.0, 14.0, 16.0], index=range(6))
            publications = [write_publication(root, "A", [1.0] * 6, score=0.9),
                            write_publication(root, "B", [0.0] * 6, score=0.6)]
            runner = FakeRunner({"A": y.iloc[2:].to_numpy(), "B": y.iloc[2:].to_numpy()},
                                {"A": 0.9, "B": 0.6})
            runner.rows = self.np.asarray(config["audit_indices"])
            publisher = FakePublisher(root / "artifacts", sample_path)
            info = blend_forecast_champions(task, config, runner, publisher,
                                            publications, y=y, timeout_s=200.0)
            self.assertEqual(info["status"], "skipped")
            self.assertIn("maximize", info["reason"])
            self.assertEqual(runner.calls, [])
            self.assertEqual(publisher.published, [])

    def test_rmse_still_runs_the_scheme(self):
        # The guard must not change RMSE behavior: minimize metrics proceed.
        truth = self.np.asarray([10.0, 12.0, 14.0, 16.0])
        predictions = {"m1": truth + [2.0, -2.0, 2.0, -2.0],
                       "m2": truth + [-2.0, 2.0, -2.0, 2.0]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.mkdir(parents=True, exist_ok=True)
            sample_path = root / "sample.csv"
            self.pd.DataFrame({"row_id": [f"r{i}" for i in range(6)],
                               "target": [0.0] * 6}).to_csv(sample_path, index=False)
            task = SimpleNamespace(task_type="regression", metric="RMSE", target="target",
                                   validation_id="v-test")
            config = {"audit_indices": [2, 3, 4, 5]}
            y = self.pd.Series([9.0, 11.0, *truth], index=range(6))
            publications = [write_publication(root, "m1", [1.0] * 6, score=2.0),
                            write_publication(root, "m2", [0.0] * 6, score=2.0)]
            runner = FakeRunner(predictions, {"m1": 2.0, "m2": 2.0})
            runner.rows = self.np.asarray(config["audit_indices"])
            publisher = FakePublisher(root / "artifacts", sample_path)
            info = blend_forecast_champions(task, config, runner, publisher,
                                            publications, y=y, timeout_s=200.0)
            self.assertEqual(info["status"], "ensemble_published", info)


class ChampionPolicyTests(unittest.TestCase):
    """P4: the audit period only gates the ensemble. When the blend does not
    beat the best audit member, the previously published development champion
    stays on disk byte-identical — audit never reselects the single model
    (documented rule; changing it is a quality-policy decision requiring a
    temporal ablation)."""

    def setUp(self):
        import numpy as np
        import pandas as pd
        self.np = np
        self.pd = pd

    def build(self, tmp, member_predictions, member_scores, champion_values):
        root = Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        sample_path = root / "sample.csv"
        self.pd.DataFrame({"row_id": [f"r{i}" for i in range(6)],
                           "target": [0.0] * 6}).to_csv(sample_path, index=False)
        task = SimpleNamespace(task_type="regression", metric="RMSE", target="target",
                               validation_id="v-test")
        config = {"audit_indices": [2, 3, 4, 5]}
        y = self.pd.Series([9.0, 11.0, 10.0, 12.0, 14.0, 16.0], index=range(6))
        publications = [write_publication(root, name, champion_values.get(name, [1.0] * 6))
                        for name in member_predictions]
        runner = FakeRunner(member_predictions, member_scores)
        runner.rows = self.np.asarray(config["audit_indices"])
        publisher = WritingPublisher(root / "artifacts", sample_path, root / "submission.csv")
        return task, config, runner, publisher, publications, y, root

    def test_single_model_kept_preserves_the_published_dev_champion(self):
        # Development ranked A first (A was published as the champion). On the
        # audit period B is better (RMSE 1 vs 2) and the inverse-error blend
        # (weights 1/3, 2/3 -> truth+4/3) is worse than B. The published CSV
        # must remain A's development forecast, byte-identical.
        truth = self.np.asarray([10.0, 12.0, 14.0, 16.0])
        champion_values = {"A": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "B": [0.0] * 6}
        with tempfile.TemporaryDirectory() as tmp:
            task, config, runner, publisher, publications, y, root = self.build(
                tmp, {"A": truth + 2.0, "B": truth + 1.0}, {"A": 2.0, "B": 1.0},
                champion_values)
            # Simulate the earlier development-stage publication of champion A.
            self.pd.DataFrame({"row_id": [f"r{i}" for i in range(6)],
                               "target": champion_values["A"]}).to_csv(
                root / "submission.csv", index=False)
            before = (root / "submission.csv").read_bytes()
            info = blend_forecast_champions(task, config, runner, publisher,
                                            publications, y=y, timeout_s=200.0)
            self.assertEqual(info["status"], "single_model_kept", info)
            self.assertEqual(publisher.published, [])
            self.assertEqual((root / "submission.csv").read_bytes(), before)
            published = self.pd.read_csv(root / "submission.csv")["target"].to_numpy()
            self.np.testing.assert_allclose(published, champion_values["A"])

    def test_publication_failure_keeps_previous_valid_submission(self):
        # Timeout/publication error during the blend stage must leave the
        # previous valid submission.csv untouched (the improving fixture
        # reaches publication, which then raises).
        truth = self.np.asarray([10.0, 12.0, 14.0, 16.0])
        predictions = {"m1": truth + [2.0, -2.0, 2.0, -2.0],
                       "m2": truth + [-2.0, 2.0, -2.0, 2.0]}
        with tempfile.TemporaryDirectory() as tmp:
            task, config, runner, publisher, publications, y, root = self.build(
                tmp, predictions, {"m1": 2.0, "m2": 2.0},
                {"m1": [1.0] * 6, "m2": [0.0] * 6})
            self.pd.DataFrame({"row_id": [f"r{i}" for i in range(6)],
                               "target": [0.5] * 6}).to_csv(root / "submission.csv",
                                                            index=False)
            before = (root / "submission.csv").read_bytes()
            publisher.fail = True
            info = blend_forecast_champions(task, config, runner, publisher,
                                            publications, y=y, timeout_s=200.0)
            self.assertEqual(info["status"], "failed")
            self.assertEqual((root / "submission.csv").read_bytes(), before)


class WorkerMemberTests(unittest.TestCase):
    def task_spec(self, config):
        return SimpleNamespace(task_type="regression", validation_id=config["validation_id"],
                               metric="RMSE")

    def proposal(self, algorithm, parameters):
        return SimpleNamespace(algorithm=algorithm, parameters=parameters, feature_code=None)

    def test_member_trains_on_development_only_and_ignores_audit_targets(self):
        if "catboost" not in available():
            self.skipTest("catboost unavailable")
        import numpy as np
        import pandas as pd
        from qwen_research.tabular import TabularRunner, prepare_data
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            root = Path(directory)
            write_frames(root)
            config = prepare_data(str(root), "target", "regression", root / "config.json")
            task = self.task_spec(config)
            runner = TabularRunner(root / "config.json", root / "experiments", threads=2)
            spec = SimpleNamespace(experiment_id="e000", proposal=self.proposal("baseline", {}))
            result = runner.run(task, spec, timeout_s=240)
            self.assertEqual(result.status, "succeeded", result.error)
            publication = {"experiment_id": "e000", "score": result.score,
                           "algorithm": "baseline", "parameters": {},
                           "artifacts": dict(result.artifacts)}
            audit_rows = config["audit_indices"]
            member = runner.forecast_member(publication, timeout_s=240)
            self.assertIsNotNone(member)
            self.assertEqual(list(member["rows"]), audit_rows)
            self.assertTrue(np.isfinite(member["prediction"]).all())
            # Structural leakage bound: mutating audit targets must not change
            # the member prediction, only its audit score.
            frame = pd.read_csv(root / "train.csv")
            frame.loc[audit_rows, "target"] += 1e6
            frame.to_csv(root / "train.csv", index=False)
            mutated = runner.forecast_member(publication, timeout_s=240)
            self.assertIsNotNone(mutated)
            self.assertNotEqual(mutated["score"], member["score"])
            np.testing.assert_allclose(mutated["prediction"], member["prediction"])


def available():
    from qwen_research.algorithms import available_algorithms
    return set(available_algorithms())


def write_frames(root):
    """Synthetic panel regression: one entity across six yearly periods."""
    import pandas as pd
    rows = []
    for entity in range(40):
        level = 5.0 * (entity % 7)
        for period in range(1, 7):
            value = level + 2.0 * period + ((entity * 13 + period * 7) % 11) / 10.0
            rows.append({"row_id": f"e{entity:03d}p{period}", "entity": f"b{entity % 7}",
                         "year_factor": period, "size": 10.0 + entity % 5,
                         "target": round(value, 4)})
    frame = pd.DataFrame(rows)
    train, test = frame.iloc[:200], frame.iloc[200:]
    train.to_csv(root / "train.csv", index=False)
    test.drop(columns=["target"]).to_csv(root / "test.csv", index=False)
    sample = test[["row_id"]].copy()
    sample["target"] = 0.0
    sample.to_csv(root / "sample_submission.csv", index=False)


if __name__ == "__main__":
    unittest.main()
