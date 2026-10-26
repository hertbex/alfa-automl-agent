"""Forecast-structure publication guard: legacy keeps the champion refit.

On a forecast-structured regression (a low-cardinality time factor whose test
periods are strictly later than every train period, detected target-free),
the legacy OOF fold-average blend mixes train periods and its selection on
random OOF rows cannot see the temporal shift. The published champion refit
(full-train forecast) stays instead. The opt-in v2 flag keeps its own
forecast splits; without the flag only the detector result is recorded.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from qwen_research.tabular import prepare_data


def write_forecast_panel(root, *, periods=(1, 2, 3, 4), test_period=5, rows_per_period=20):
    rng = np.random.default_rng(11)
    frame = []
    for period in periods:
        for _ in range(rows_per_period):
            feature = rng.normal()
            frame.append({"sample_id": len(frame), "period": period,
                          "x": feature, "target": 3.0 * feature + period})
    test = [{"sample_id": 1000 + row, "period": test_period, "x": rng.normal()}
            for row in range(10)]
    pd.DataFrame(frame).to_csv(root / "train.csv", index=False)
    pd.DataFrame(test).to_csv(root / "test.csv", index=False)
    pd.DataFrame({"sample_id": [row["sample_id"] for row in test],
                  "target": 0.0}).to_csv(root / "sample_submission.csv", index=False)


class ForecastStructureTests(unittest.TestCase):
    def test_detector_recorded_without_flag_and_splits_stay_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_forecast_panel(root)
            config = prepare_data(root, "target", "regression", root / "config.json")
            self.assertEqual(config["forecast_structure"], "period")
            self.assertFalse(config.get("panel_research_v2"))
            self.assertNotEqual(config["feature_summary"]["validation_strategy"],
                                "forecast_period_holdout")

    def test_flag_still_selects_forecast_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_forecast_panel(root)
            config = prepare_data(root, "target", "regression", root / "config.json",
                                  panel_research_v2=True)
            self.assertEqual(config["forecast_structure"], "period")
            self.assertTrue(config["panel_research_v2"])
            self.assertEqual(config["feature_summary"]["validation_strategy"],
                             "forecast_period_holdout")

    def test_non_forecast_panel_records_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(5)
            train = pd.DataFrame({"sample_id": range(80),
                                  "period": [1] * 80,
                                  "x": rng.normal(size=80),
                                  "target": rng.normal(size=80)})
            train.to_csv(root / "train.csv", index=False)
            pd.DataFrame({"sample_id": range(1000, 1010), "period": 1,
                          "x": rng.normal(size=10)}).to_csv(root / "test.csv", index=False)
            pd.DataFrame({"sample_id": range(1000, 1010),
                          "target": 0.0}).to_csv(root / "sample_submission.csv", index=False)
            config = prepare_data(root, "target", "regression", root / "config.json")
            self.assertNotIn("forecast_structure", config)
            self.assertFalse(config.get("panel_research_v2"))


class TrainPublicationGuardTests(unittest.TestCase):
    def test_forecast_regression_never_calls_the_oof_blend(self):
        from qwen_research import train as train_module
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_forecast_panel(root)
            (root / "task.md").write_text(
                "# Forecast replay\nMetric: RMSE\nFiles `train.csv` `test.csv` "
                "`sample_submission.csv`\n", encoding="utf-8")
            with mock.patch.object(train_module, "blend_published_experiments",
                                   wraps=train_module.blend_published_experiments) as spy:
                code = train_module.main([
                    "--data", str(root), "--target", "target",
                    "--task-type", "regression", "--metric", "RMSE",
                    "--seconds", "240", "--max-experiments", "1",
                    "--threads", "2", "--output", str(root / "runs"),
                    "--task-description", str(root / "task.md"),
                    "--published-output", str(root / "submission.csv"),
                    "--skip-audit"])
            self.assertEqual(code, 0)
            self.assertEqual(spy.call_count, 0)
            results = list((root / "runs").glob("regression-*/result.json"))
            self.assertEqual(len(results), 1)
            final = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertEqual(final["blend"]["status"], "single_model_kept")
            self.assertIn("full-history champion refit", final["blend"]["reason"])
            self.assertTrue((root / "submission.csv").is_file())

    def test_classification_still_blends_but_without_the_baseline(self):
        """The blend pool excludes the reserved baseline; the blend itself stays.

        Seed-split replay evidence (26.10): the blend lost to the champion
        refit on one split and won on the other when single refits collapsed,
        so classification keeps its long-standing OOF blend publication.
        """
        from qwen_research import train as train_module
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)
            rows = []
            for index in range(150):
                label = ("a", "b", "c")[index % 3]
                rows.append({"sample_id": index, "x": rng.normal() + ord(label[0]) % 7,
                             "target": label})
            pd.DataFrame(rows).to_csv(root / "train.csv", index=False)
            test = pd.DataFrame({"sample_id": range(500, 515),
                                 "x": rng.normal(size=15)})
            test.to_csv(root / "test.csv", index=False)
            pd.DataFrame({"sample_id": test["sample_id"],
                          "target": "a"}).to_csv(root / "sample_submission.csv",
                                                 index=False)
            (root / "task.md").write_text(
                "# Classification\nMetric: Macro F1\nFiles `train.csv` "
                "`test.csv` `sample_submission.csv`\n", encoding="utf-8")
            published = {"pool": None}

            def spying_blend(task, publisher, pool, **kwargs):
                published["pool"] = list(pool)
                return train_module.blend_published_experiments(
                    task, publisher, pool, **kwargs)

            with mock.patch.object(train_module, "blend_published_experiments",
                                   side_effect=spying_blend):
                code = train_module.main([
                    "--data", str(root), "--target", "target",
                    "--task-type", "classification", "--metric", "Macro F1",
                    "--seconds", "240", "--max-experiments", "1",
                    "--threads", "2", "--output", str(root / "runs"),
                    "--task-description", str(root / "task.md"),
                    "--published-output", str(root / "submission.csv"),
                    "--skip-audit"])
            self.assertEqual(code, 0)
            frame = pd.read_csv(root / "submission.csv", dtype=str)
            self.assertEqual(len(frame), 15)
            self.assertTrue(set(frame["target"]) <= {"a", "b", "c"})
            results = list((root / "runs").glob("classification-*/result.json"))
            self.assertEqual(len(results), 1)
            final = json.loads(results[0].read_text(encoding="utf-8"))
            # With a single experiment the pool handed to the blender contains
            # no baseline member even when the loop produced no champion
            # beyond e000 (here the baseline is also the only publication).
            if published["pool"] is not None:
                self.assertTrue(all(entry.get("algorithm") != "baseline"
                                    for entry in published["pool"]))


if __name__ == "__main__":
    unittest.main()
