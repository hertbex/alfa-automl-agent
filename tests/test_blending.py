"""Blending and submission-lifecycle checks on synthetic OOF artifacts.

No training and no datasets: OOF/test artifacts are constructed directly, and
publication goes through the real validated atomic publisher.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qwen_research.blending import blend_published_experiments
from qwen_research.contracts import ExperimentResult, ExperimentSpec, Hypothesis, TaskSpec
from qwen_research.submission import PredictionRule, SubmissionPublisher, SubmissionSchema
from qwen_research.train import _collect_oof_candidates, _publish_fallback_submission


def regression_task():
    return TaskSpec("blend-fixture", "regression", "target", "RMSE", "minimize",
                    "split-v1", ("catboost", "lightgbm"))


def classification_task():
    return TaskSpec("blend-fixture", "classification", "target", "Macro F1", "maximize",
                    "split-v1", ("catboost", "lightgbm"))


class BlendFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir()
        self.sample = self.root / "sample.csv"
        self.output = self.root / "published.csv"
        self.artifacts.mkdir(exist_ok=True)

    def publisher(self, task, *, rule):
        schema = SubmissionSchema.from_sample(self.sample, id_columns=("id",),
                                              rules={"target": rule})
        return SubmissionPublisher(task, schema, artifacts_root=self.artifacts,
                                   output_path=self.output)

    def save_candidate(self, experiment_id, rows, oof, test, classes=(), kind="values"):
        directory = self.artifacts / experiment_id
        directory.mkdir(exist_ok=True)
        class_names = np.asarray(classes, dtype="U")
        np.savez_compressed(directory / "oof.npz", rows=np.asarray(rows, dtype=int),
                            fold_ids=np.zeros(len(rows), dtype=int),
                            kind=np.asarray([kind]), classes=class_names, prediction=oof)
        np.savez_compressed(directory / "oof-test.npz", kind=np.asarray([kind]),
                            classes=class_names, prediction=test)
        return {"experiment_id": experiment_id, "title": experiment_id, "score": None,
                "artifacts": {"oof": str(directory / "oof.npz"),
                              "oof_test": str(directory / "oof-test.npz")}}

    def sample_with_ids(self, count):
        self.sample.write_text("id,target\n" + "".join(f"{i:03d},0\n" for i in range(count)),
                               encoding="utf-8")


class RegressionBlendTests(BlendFixture):
    def setUp(self):
        super().setUp()
        self.task = regression_task()
        self.sample_with_ids(4)
        self.y = np.array([10.0, 20.0, 30.0, 40.0])
        import pandas as pd
        self.y = pd.Series(self.y)

    def publications(self, scores=(5.0, 6.0)):
        errors = np.array([1.0, -1.0, 1.0, -1.0])
        strong = self.save_candidate("e001", [0, 1, 2, 3],
                                     self.y.to_numpy() + errors,
                                     self.y.to_numpy() + errors)
        weak = self.save_candidate("e002", [0, 1, 2, 3],
                                   self.y.to_numpy() - errors,
                                   self.y.to_numpy() - errors)
        strong["score"], weak["score"] = scores
        return [strong, weak]

    def test_improving_ensemble_republishes_submission(self):
        publisher = self.publisher(self.task, rule=PredictionRule("number"))
        blend = blend_published_experiments(self.task, publisher, self.publications(), y=self.y)
        self.assertEqual(blend["status"], "ensemble_published", blend)
        self.assertLess(blend["ensemble_oof_score"], blend["single_oof_score"])
        rows = self.output.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(rows[0], "id,target")
        values = np.asarray([float(row.split(",")[1]) for row in rows[1:]])
        self.assertTrue(np.allclose(values, self.y.to_numpy(), atol=1e-6))

    def test_worse_ensemble_keeps_the_single_model_submission(self):
        publisher = self.publisher(self.task, rule=PredictionRule("number"))
        perfect = self.save_candidate("e001", [0, 1, 2, 3], self.y.to_numpy(),
                                      np.array([10.0, 20.0, 30.0, 40.0]))
        noisy = self.save_candidate("e002", [0, 1, 2, 3],
                                    self.y.to_numpy() + np.array([4.0, -4.0, 4.0, -4.0]),
                                    np.array([0.0, 50.0, 0.0, 50.0]))
        perfect["score"], noisy["score"] = 1.0, 9.0
        original = b"id,target\n001,10\n002,20\n003,30\n004,40\n"
        self.output.write_bytes(original)
        blend = blend_published_experiments(self.task, publisher, [perfect, noisy], y=self.y)
        self.assertEqual(blend["status"], "single_model_kept", blend)
        self.assertEqual(self.output.read_bytes(), original)

    def test_misaligned_or_unusable_candidates_are_skipped(self):
        publisher = self.publisher(self.task, rule=PredictionRule("number"))
        publications = self.publications()
        publications[1]["artifacts"]["oof"] = str(self.artifacts / "missing.npz")
        blend = blend_published_experiments(self.task, publisher, publications, y=self.y)
        self.assertEqual(blend["status"], "skipped")
        self.assertEqual(blend["skipped"][0]["experiment_id"], "e002")
        shifted = self.save_candidate("e003", [1, 2, 3, 4], self.y.to_numpy(), np.zeros(4))
        publications = self.publications() + [dict(shifted, score=1.0)]
        blend = blend_published_experiments(self.task, publisher, publications, y=self.y)
        self.assertEqual(blend["status"], "skipped")

    def test_too_few_candidates_skip_blending_without_publication(self):
        publisher = self.publisher(self.task, rule=PredictionRule("number"))
        blend = blend_published_experiments(self.task, publisher, [], y=self.y)
        self.assertEqual(blend["status"], "skipped")
        self.assertFalse(self.output.exists())


class ClassificationBlendTests(BlendFixture):
    def setUp(self):
        super().setUp()
        self.task = classification_task()
        self.sample_with_ids(4)
        import pandas as pd
        self.truth = pd.Series(["a", "b", "a", "b"])
        self.classes = ["a", "b"]

    def test_probability_blending_publishes_labels(self):
        publisher = self.publisher(self.task, rule=PredictionRule("label", ("a", "b")))
        # Each candidate is right on one diagonal and wrong on the other; their
        # probability average classifies every row correctly.
        first = np.array([[.7, .3], [.6, .4], [.7, .3], [.6, .4]])
        second = np.array([[.4, .6], [.35, .65], [.4, .6], [.35, .65]])
        one = self.save_candidate("e001", [0, 1, 2, 3], first, first,
                                  classes=self.classes, kind="probabilities")
        two = self.save_candidate("e002", [0, 1, 2, 3], second, second,
                                  classes=self.classes, kind="probabilities")
        one["score"] = two["score"] = 1 / 3
        blend = blend_published_experiments(self.task, publisher, [one, two], y=self.truth)
        self.assertEqual(blend["status"], "ensemble_published", blend)
        self.assertGreater(blend["ensemble_oof_score"], blend["single_oof_score"])
        values = [row.split(",")[1] for row in self.output.read_text(encoding="utf-8").strip().splitlines()[1:]]
        self.assertEqual(values, ["a", "b", "a", "b"])

    def test_disagreeing_class_orders_are_rejected(self):
        publisher = self.publisher(self.task, rule=PredictionRule("label", ("a", "b")))
        matrix = np.array([[.7, .3], [.4, .6], [.7, .3], [.4, .6]])
        first = self.save_candidate("e001", [0, 1, 2, 3], matrix, matrix,
                                    classes=self.classes, kind="probabilities")
        second = self.save_candidate("e002", [0, 1, 2, 3], matrix, matrix, classes=["b", "a"],
                                     kind="probabilities")
        blend = blend_published_experiments(self.task, publisher, [first, second], y=self.truth)
        self.assertEqual(blend["status"], "skipped")
        self.assertFalse(self.output.exists())


class FallbackSubmissionTests(BlendFixture):
    def frames(self, directory):
        import pandas as pd
        records = []
        for index in range(45):
            cluster = index % 3
            value = 2.5 * cluster + ((index * 37) % 10) / 25.0
            records.append({"row_id": f"r{index:03d}", "value": value,
                            "target": round(10.0 * cluster + value, 4)})
        frame = pd.DataFrame(records)
        split = 36
        frame.iloc[:split].to_csv(Path(directory) / "train.csv", index=False)
        frame.iloc[split:].drop(columns=["target"]).to_csv(Path(directory) / "test.csv", index=False)
        sample = frame.iloc[split:][["row_id"]].copy()
        sample["target"] = 0.0
        sample.to_csv(Path(directory) / "sample_submission.csv", index=False)

    def test_constant_submission_is_published_and_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            from qwen_research.metrics import metric_direction
            from qwen_research.tabular import default_metric, load_frames, prepare_data
            root = Path(directory)
            self.frames(root)
            config = prepare_data(str(root), "target", "regression", root / "config.json")
            metric = default_metric("regression")
            task = TaskSpec("fallback-fixture", "regression", "target", metric,
                            metric_direction(metric), config["validation_id"], ("catboost",))
            _, _, _, _, y, _ = load_frames(config)
            schema = SubmissionSchema.from_sample(root / "sample_submission.csv",
                id_columns=("row_id",), rules={"target": PredictionRule("number")})
            output = root / "submission.csv"
            publisher = SubmissionPublisher(task, schema, artifacts_root=root / "artifacts",
                                            output_path=output)
            outcome = _publish_fallback_submission(task, config, schema, publisher, root,
                                                   y, metric, ())
            self.assertEqual(outcome["status"], "published", outcome)
            published = output.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(published[0], "row_id,target")
            self.assertEqual(len(published) - 1, 9)
            constants = {row.split(",")[-1] for row in published[1:]}
            self.assertEqual(len(constants), 1)

    def test_fallback_reports_failure_without_raising(self):
        task = regression_task()
        outcome = _publish_fallback_submission(task, {"data_directory": "nowhere"}, None,
                                               None, self.root, None, "RMSE", ())
        self.assertEqual(outcome["status"], "failed")
        self.assertIn("error", outcome)


class BlendPoolCollectionTests(unittest.TestCase):
    def test_runner_ups_with_oof_join_the_blend_pool(self):
        """Non-champion successful experiments must reach the blend input."""
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiments = root / "experiments"
            for name, score, oof in (("e001-catboost", 41.76, "oof1.npz"),
                                     ("e002-lightgbm", 41.99, "oof2.npz"),
                                     ("e003-failed", None, None),
                                     ("e004-no-oof", 43.5, None)):
                experiment = experiments / name
                experiment.mkdir(parents=True)
                artifacts = {}
                if oof:
                    artifacts = {"oof": str(experiment / oof),
                                 "oof_test": str(experiment / "t.npz")}
                (experiment / "worker-result.json").write_text(json.dumps({
                    "status": "failed" if score is None and name.endswith("failed") else "succeeded",
                    "score": score, "artifacts": artifacts,
                    "diagnostics": {"algorithm": name.split("-")[1]}}), encoding="utf-8")
            publications = [{"experiment_id": "e001-catboost", "title": "champion",
                             "score": 41.76,
                             "artifacts": {"oof": str(experiments / "e001-catboost" / "oof1.npz")}}]
            collected = _collect_oof_candidates(experiments, publications)
            ids = [entry["experiment_id"] for entry in collected]
            self.assertIn("e002-lightgbm", ids)       # runner-up with OOF joins
            self.assertNotIn("e001-catboost", ids)    # champion not duplicated
            self.assertNotIn("e003-failed", ids)      # failures never join
            self.assertNotIn("e004-no-oof", ids)      # no artifacts, no blend


if __name__ == "__main__":
    unittest.main()
