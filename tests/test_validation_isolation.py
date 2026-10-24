"""Validation isolation checks: fixed folds, stratification and no leakage.

Synthetic CSV fixtures live only inside temporary directories; these tests
verify structure and contracts, not model quality.
"""
import tempfile
import unittest
from pathlib import Path

from qwen_research.algorithms import TablePreprocessor
from qwen_research.tabular import DataError, TabularRunner, build_oof_folds, prepare_data


def frames(directory, *, classification=True, rows=90, rare_class=False):
    import pandas as pd
    records = []
    for index in range(rows):
        cluster = index % 3
        # Per-row unique values keep duplicate-row grouping from hijacking the fold scheme.
        value = round(2.5 * cluster + index * 0.013, 4)
        kind = ("alpha", "beta", "gamma")[cluster] if index % 7 else "rare"
        if classification:
            target = str("abc"[cluster])
            if rare_class and index >= rows - rows // 5 - 1:
                target = "solo"
        else:
            target = round(10.0 * cluster + value, 4)
        records.append({"row_id": f"r{index:03d}", "value": value, "kind": kind,
                        "grp": f"g{index % 7}", "target": target})
    frame = pd.DataFrame(records)
    split = rows - rows // 5
    frame.iloc[:split].to_csv(directory / "train.csv", index=False)
    frame.iloc[split:].drop(columns=["target"]).to_csv(directory / "test.csv", index=False)
    sample = frame.iloc[split:][["row_id"]].copy()
    sample["target"] = "a" if classification else 0.0
    sample.to_csv(directory / "sample_submission.csv", index=False)


def prepared(directory, task_type, **kwargs):
    return prepare_data(str(directory), "target", task_type,
                        Path(directory) / "config.json", **kwargs)


class FixedFoldTests(unittest.TestCase):
    def test_prepare_data_is_deterministic_within_a_seed(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            frames(Path(first)); frames(Path(second))
            one = prepared(Path(first), "classification")
            two = prepared(Path(second), "classification")
            self.assertEqual(one["validation_id"], two["validation_id"])
            self.assertEqual(one["train_indices"], two["train_indices"])
            self.assertEqual(one["valid_indices"], two["valid_indices"])
            self.assertEqual(one["audit_indices"], two["audit_indices"])
            self.assertEqual(one["oof_folds"], two["oof_folds"])

    def test_seed_change_changes_the_split_contract(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            frames(Path(first)); frames(Path(second))
            one = prepared(Path(first), "classification", seed=42)
            two = prepared(Path(second), "classification", seed=43)
            self.assertNotEqual(one["validation_id"], two["validation_id"])
            self.assertNotEqual(one["train_indices"], two["train_indices"])

    def test_folds_cover_development_rows_exactly_once(self):
        with tempfile.TemporaryDirectory() as directory:
            frames(Path(directory))
            config = prepared(Path(directory), "classification")
            info = config["oof_folds"]
            self.assertGreaterEqual(info["n_splits"], 2)
            development = sorted(config["train_indices"] + config["valid_indices"])
            covered = sorted(row for fold in info["folds"] for row in fold)
            self.assertEqual(covered, development)
            self.assertEqual(sorted(info["rows"]), development)
            for position, fold in enumerate(info["folds"]):
                for other in info["folds"][position + 1:]:
                    self.assertEqual(set(fold) & set(other), set())

    def test_classification_uses_stratified_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            frames(Path(directory))
            config = prepared(Path(directory), "classification")
            self.assertEqual(config["oof_folds"]["scheme"], "stratified_kfold")
            import pandas as pd
            labels = pd.read_csv(Path(directory) / "train.csv", dtype={"target": str})["target"]
            development = config["train_indices"] + config["valid_indices"]
            global_counts = labels.iloc[development].value_counts()
            for fold in config["oof_folds"]["folds"]:
                fold_counts = labels.iloc[fold].value_counts()
                self.assertEqual(set(fold_counts.index), set(global_counts.index))

    def test_regression_uses_shuffled_kfold(self):
        with tempfile.TemporaryDirectory() as directory:
            frames(Path(directory), classification=False)
            config = prepared(Path(directory), "regression")
            self.assertEqual(config["oof_folds"]["scheme"], "kfold")

    def test_single_rare_class_is_rejected_by_the_existing_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            frames(Path(directory), rare_class=True)
            with self.assertRaises(DataError):
                prepared(Path(directory), "classification")

    def test_group_column_keeps_groups_whole_across_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            frames(Path(directory), rows=70)
            config = prepared(Path(directory), "classification", group_column="grp")
            self.assertEqual(config["oof_folds"]["scheme"], "group_kfold")
            import pandas as pd
            groups = pd.read_csv(Path(directory) / "train.csv", dtype={"grp": str})["grp"]
            fold_groups = [set(groups.iloc[fold]) for fold in config["oof_folds"]["folds"]]
            for position, values in enumerate(fold_groups):
                for other in fold_groups[position + 1:]:
                    self.assertEqual(values & other, set())

    def test_time_column_produces_chronological_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            import pandas as pd
            frames(Path(directory), classification=False, rows=60)
            path = Path(directory) / "train.csv"
            frame = pd.read_csv(path)
            frame["stamp"] = pd.date_range("2026-01-01", periods=len(frame), freq="h")
            frame.to_csv(path, index=False)
            config = prepared(Path(directory), "regression", time_column="stamp")
            self.assertEqual(config["oof_folds"]["scheme"], "chronological")
            stamps = frame["stamp"]
            ends = [stamps.iloc[fold].max() for fold in config["oof_folds"]["folds"]]
            self.assertEqual(ends, sorted(ends))

    def test_tiny_data_records_folds_unavailable(self):
        info, reason = build_oof_folds("classification", [0, 1], None)
        self.assertIsNone(info)
        self.assertTrue(reason)
        with tempfile.TemporaryDirectory() as directory:
            frames(Path(directory), rows=40)
            config = prepared(Path(directory), "classification")
            self.assertIn("folds", config["oof_folds"])
            self.assertGreaterEqual(config["oof_folds"]["n_splits"], 2)


class FoldBuilderTests(unittest.TestCase):
    def test_builder_respects_explicit_group_and_order_inputs(self):
        import pandas as pd
        labels = pd.Series(["a", "b"] * 20)
        info, _ = build_oof_folds("classification", list(range(40)), labels, k_max=4)
        self.assertEqual(info["scheme"], "stratified_kfold")
        info, _ = build_oof_folds("classification", list(range(40)), labels,
                                  groups=["g1"] * 40, k_max=3)
        self.assertIsNone(info)
        info, _ = build_oof_folds("classification", list(range(40)), labels,
                                  groups=["g%d" % (i // 8) for i in range(40)], k_max=3)
        self.assertEqual(info["scheme"], "group_kfold")
        info, _ = build_oof_folds("regression", list(range(40)), pd.Series(range(40)),
                                  order=list(range(40)), k_max=4)
        self.assertEqual(info["scheme"], "chronological")

    def test_class_counts_shape_the_fold_scheme(self):
        import pandas as pd
        labels = pd.Series(["a"] * 20 + ["b"] * 17 + ["solo"] * 3)
        info, _ = build_oof_folds("classification", list(range(40)), labels, k_max=5)
        # Three members of the rare class still allow reduced 3-fold stratification.
        self.assertEqual((info["scheme"], info["n_splits"]), ("stratified_kfold", 3))
        labels = pd.Series(["a"] * 20 + ["b"] * 19 + ["solo"])
        info, _ = build_oof_folds("classification", list(range(40)), labels, k_max=5)
        self.assertEqual((info["scheme"], info["n_splits"]), ("kfold_unstratified", 5))
        covered = sorted(row for fold in info["folds"] for row in fold)
        self.assertEqual(covered, list(range(40)))


class LeakageTests(unittest.TestCase):
    def test_preprocessor_statistics_come_from_fit_rows_only(self):
        import pandas as pd
        # Eleven outlier rows flip the full-frame median; the ten fit rows stay clean.
        frame = pd.DataFrame({"value": [1.0] * 10 + [1.0e9] * 11, "kind": ["x"] * 21})
        prep = TablePreprocessor(["kind"], impute=True, scale=True).fit(frame.iloc[:10],
                                                                        (frame, frame))
        self.assertLess(prep.medians["value"], 10.0)
        prep_full = TablePreprocessor(["kind"], impute=True, scale=True).fit(frame, (frame, frame))
        self.assertGreater(prep_full.medians["value"], 1.0e8)

    def test_champion_run_produces_oof_on_the_fixed_rows(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            root = Path(directory)
            frames(root, classification=True, rows=90)
            config = prepared(root, "classification")
            runner = TabularRunner(root / "config.json", root / "experiments", threads=2)
            from types import SimpleNamespace
            task = SimpleNamespace(task_type="classification", validation_id=config["validation_id"],
                                   metric="Macro F1")
            spec = SimpleNamespace(experiment_id="e000", proposal=SimpleNamespace(
                algorithm="baseline", parameters={}, feature_code=None))
            result = runner.run(task, spec, timeout_s=600)
            self.assertEqual(result.status, "succeeded", result.error)
            self.assertEqual(result.diagnostics["oof"]["status"], "saved",
                             result.diagnostics.get("oof"))
            info = config["oof_folds"]
            import numpy as np
            with np.load(result.artifacts["oof"], allow_pickle=False) as data:
                self.assertEqual(sorted(int(row) for row in data["rows"]), info["rows"])
                self.assertEqual(data["prediction"].shape, (len(info["rows"]), 3))
                self.assertTrue(np.allclose(data["prediction"].sum(axis=1), 1.0, atol=1e-6))
            with np.load(result.artifacts["oof_test"], allow_pickle=False) as data:
                test_rows = data["prediction"].shape[0]
            sample_rows = len(root.joinpath("sample_submission.csv").read_text(encoding="utf-8").strip().splitlines()) - 1
            self.assertEqual(test_rows, sample_rows)


class DirectiveGuardTests(unittest.TestCase):
    """Agents may propose algorithms and parameters; folds and the metric are fixed."""

    def test_decision_cannot_override_metric_folds_or_split(self):
        import json
        from qwen_research.contracts import TaskSpec
        from qwen_research.contracts import parse_decision
        task_spec = TaskSpec("t", "regression", "target", "RMSE", "minimize",
                             "fixed-split", ("catboost",))
        base = {"action": "experiment", "title": "t", "observation": "o", "hypothesis": "h",
                "algorithm": "catboost", "parameters": {}, "expected_effect": "e",
                "feature_code": None}
        for override in ({"metric": "MAE"}, {"direction": "maximize"},
                         {"validation_id": "own-split"}, {"folds": [[0, 1], [2, 3]]},
                         {"seed": 7}, {"train_indices": [0, 1]}):
            payload = dict(base, **override)
            with self.subTest(override=override):
                with self.assertRaises(Exception):
                    parse_decision(json.dumps(payload), task_spec)

    def test_algorithm_parameters_cannot_affect_folds_or_metric(self):
        from qwen_research.algorithms import validate_parameters as validate_family_parameters
        from qwen_research.tabular import DataError, validated_parameters
        for raw in ({"metric": "MAE"}, {"seed": 7}, {"train_indices": [1, 2]},
                    {"valid_indices": [3]}, {"folds": [[0], [1]]},
                    {"iterations": 100, "depth": 4, "learning_rate": 0.1,
                     "l2_leaf_reg": 3.0, "validation_id": "custom"}):
            with self.subTest(raw=raw):
                with self.assertRaises((DataError, Exception)):
                    validated_parameters(raw, "regression", require_full=True)
        with self.assertRaises(Exception):
            validate_family_parameters("lightgbm",
                {"n_estimators": 50, "num_leaves": 15, "learning_rate": 0.1,
                 "min_child_samples": 5, "metric": "RMSE"}, "regression", require_full=True)

    def test_result_with_changed_metric_or_split_is_rejected(self):
        from qwen_research.contracts import (ContractError, ExperimentResult, ExperimentSpec,
                                             Hypothesis, TaskSpec)
        task_spec = TaskSpec("t", "regression", "target", "RMSE", "minimize",
                             "fixed-split", ("catboost",))
        spec = ExperimentSpec("e001", Hypothesis("t", "o", "h", "catboost", {}, "e"))
        result = ExperimentResult("e001", "succeeded", "RMSE", "fixed-split", score=1.0)
        result.validate(task_spec, spec)
        for changed in ({"metric": "MAE"}, {"validation_id": "easier"}):
            with self.subTest(changed=changed):
                with self.assertRaises(ContractError):
                    type(result)(**{**{f: getattr(result, f) for f in
                        ("experiment_id", "status", "metric", "validation_id", "score")},
                        **changed}).validate(task_spec, spec)

    def test_platform_budget_targets_minute_165_of_180(self):
        import inspect
        from qwen_research.platform_entry import main as platform_main
        from qwen_research.train import platform_reserve
        self.assertEqual(platform_reserve(10800), 900.0)
        # With the platform default the research deadline stays at/before minute 165.
        self.assertLessEqual(10725 - platform_reserve(10725), 165 * 60)
        self.assertEqual(platform_reserve(1440), 120.0)
        self.assertEqual(inspect.signature(platform_main).parameters["default_seconds"].default,
                         10740)


class ConfigImmutabilityTests(unittest.TestCase):
    def test_runner_run_does_not_rewrite_the_fixed_split_config(self):
        import hashlib
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            root = Path(directory)
            frames(root, classification=True)
            config = prepared(root, "classification")
            config_path = root / "config.json"
            before = hashlib.sha256(config_path.read_bytes()).hexdigest()
            runner = TabularRunner(config_path, root / "experiments", threads=2)
            from types import SimpleNamespace
            task = SimpleNamespace(task_type="classification",
                                   validation_id=config["validation_id"], metric="Macro F1")
            spec = SimpleNamespace(experiment_id="e000", proposal=SimpleNamespace(
                algorithm="baseline", parameters={}, feature_code=None))
            result = runner.run(task, spec, timeout_s=600)
            self.assertEqual(result.status, "succeeded", result.error)
            self.assertEqual(hashlib.sha256(config_path.read_bytes()).hexdigest(), before)


if __name__ == "__main__":
    unittest.main()
