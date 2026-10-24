"""T26: block-aware predict — the saved feature pipeline must roundtrip.

A model trained with generated feature blocks is reloaded without training
and asked to predict the very same test rows; the numbers must equal the
published candidate.csv bit for bit. Raw-feature models keep the old path.
"""
import json
import tempfile
import unittest
from pathlib import Path

from qwen_research.algorithms import available_algorithms
from qwen_research.tabular import DataError, TabularRunner, prepare_data

AVAILABLE = set(available_algorithms())


def panel_frames(directory):
    """Synthetic regression task with mirrored columns, NaNs and a categorical."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(11)
    rows = []
    for index in range(170):
        cluster = index % 3
        area = 40.0 + 9.0 * cluster + rng.normal(0, 1.2)
        counter = area * rng.uniform(0.8, 1.2) + rng.normal(0, 0.4)
        quality = rng.normal(5, 2) if rng.random() > 0.12 else np.nan
        kind = ("wood", "brick", "panel")[cluster]
        rows.append({"row_id": f"r{index:04d}",
                     "s_area": round(area, 3), "d_area": round(counter, 3),
                     "quality": quality, "kind": kind,
                     "target": round(2.0 * area + 1.5 * counter
                                     + 4.0 * cluster + rng.normal(0, 0.3), 4)})
    frame = pd.DataFrame(rows)
    train, test = frame.iloc[:140], frame.iloc[140:]
    train.to_csv(directory / "train.csv", index=False)
    test.drop(columns=["target"]).to_csv(directory / "test.csv", index=False)
    sample = test[["row_id"]].copy()
    sample["target"] = 0.0
    sample.to_csv(directory / "sample_submission.csv", index=False)


class BlockAwareRoundtripTests(unittest.TestCase):
    def _train(self, root, algorithm, parameters):
        from types import SimpleNamespace
        config = prepare_data(str(root), "target", "regression", root / "config.json")
        config["metric"] = "RMSE"
        config["direction"] = "minimize"
        from qwen_research.journal import atomic_json
        atomic_json(root / "config.json", config)
        task = SimpleNamespace(task_type="regression", validation_id=config["validation_id"],
                               metric="RMSE", direction="minimize")
        runner = TabularRunner(root / "config.json", root / "experiments", threads=2)
        spec = SimpleNamespace(experiment_id="e000",
                               proposal=SimpleNamespace(algorithm=algorithm,
                                                        parameters=dict(parameters),
                                                        feature_code=None))
        result = runner.run(task, spec, timeout_s=240)
        self.assertEqual(result.status, "succeeded", result.error)
        return result

    def _assert_roundtrip(self, root, result, algorithm):
        import numpy as np
        import pandas as pd
        from qwen_research.predict import predict_saved
        model_directory = Path(result.artifacts["model"]).parent
        metadata = json.loads((model_directory / "model-metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["feature_blocks"],
                         ["symmetric_pairs", "group_numeric_stats", "missing_group_stats"])
        self.assertEqual(metadata.get("feature_pipeline"), "feature-pipeline.json")
        pipeline = json.loads((model_directory / "feature-pipeline.json").read_text(encoding="utf-8"))
        self.assertEqual(pipeline["target"], "target")
        self.assertTrue(pipeline["statistics_indices"], "statistics pool must be recorded")
        outcome = predict_saved(model_directory, root / "test.csv",
                                root / "sample_submission.csv", root / "reloaded.csv",
                                threads=2)
        self.assertEqual(outcome["api_requests"], 0)
        self.assertTrue(str(outcome["source"]).startswith("saved_real_"))
        published = pd.read_csv(result.artifacts["submission"])
        reloaded = pd.read_csv(root / "reloaded.csv")
        # Roundtrip: the rebuilt feature frame reproduces the published
        # submission exactly; any drift would silently change predictions.
        np.testing.assert_array_equal(published["target"].to_numpy(),
                                      reloaded["target"].to_numpy())

    def test_catboost_block_model_roundtrip(self):
        if "catboost" not in AVAILABLE:
            self.skipTest("catboost unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            panel_frames(root)
            result = self._train(root, "catboost",
                                 {"iterations": 60, "depth": 4, "learning_rate": 0.2,
                                  "l2_leaf_reg": 3.0,
                                  "feature_blocks": ["symmetric_pairs", "group_numeric_stats",
                                                     "missing_group_stats"]})
            self.assertEqual(Path(result.artifacts["model"]).name, "model.cbm")
            self._assert_roundtrip(root, result, "catboost")

    def test_generic_bundle_block_model_roundtrip(self):
        if "hist_gradient_boosting" not in AVAILABLE:
            self.skipTest("sklearn unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            panel_frames(root)
            result = self._train(root, "hist_gradient_boosting",
                                 {"max_iter": 60, "learning_rate": 0.15,
                                  "feature_blocks": ["symmetric_pairs", "group_numeric_stats",
                                                     "missing_group_stats"]})
            self.assertEqual(Path(result.artifacts["model"]).name, "model.joblib")
            self._assert_roundtrip(root, result, "hist_gradient_boosting")

    def test_missing_pipeline_file_fails_loudly(self):
        if "catboost" not in AVAILABLE:
            self.skipTest("catboost unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            panel_frames(root)
            result = self._train(root, "catboost",
                                 {"iterations": 60, "depth": 4, "learning_rate": 0.2,
                                  "l2_leaf_reg": 3.0,
                                  "feature_blocks": ["symmetric_pairs"]})
            model_directory = Path(result.artifacts["model"]).parent
            pipeline_path = model_directory / "feature-pipeline.json"
            backup = model_directory / "pipeline.bak"
            pipeline_path.replace(backup)
            try:
                from qwen_research.predict import predict_saved
                with self.assertRaises(DataError) as caught:
                    predict_saved(model_directory, root / "test.csv",
                                  root / "sample_submission.csv", root / "out.csv", threads=2)
                self.assertIn("feature-pipeline.json", str(caught.exception))
            finally:
                backup.replace(pipeline_path)

    def test_unavailable_data_directory_fails_loudly(self):
        if "catboost" not in AVAILABLE:
            self.skipTest("catboost unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            panel_frames(root)
            result = self._train(root, "catboost",
                                 {"iterations": 60, "depth": 4, "learning_rate": 0.2,
                                  "l2_leaf_reg": 3.0,
                                  "feature_blocks": ["symmetric_pairs"]})
            model_directory = Path(result.artifacts["model"]).parent
            from qwen_research.predict import predict_saved
            with self.assertRaises(DataError) as caught:
                predict_saved(model_directory, root / "test.csv",
                              root / "sample_submission.csv", root / "out.csv", threads=2,
                              data_directory=root / "moved-away")
            self.assertIn("--data-dir", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
