"""Real local tabular training. No generated code execution or pretrained models."""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import time
from pathlib import Path

from .contracts import ExperimentResult
from .journal import Redactor, atomic_json


class DataError(ValueError):
    pass


DEFAULT_PARAMETERS = {"iterations": 400, "depth": 6, "learning_rate": 0.07,
                      "l2_leaf_reg": 3.0, "add_missing_count": True, "log_target": False}
BOUNDS = {"iterations": (50, 3000, int), "depth": (3, 10, int),
          "learning_rate": (0.005, 0.3, float), "l2_leaf_reg": (0.1, 100., float),
          "random_strength": (0., 10., float), "bagging_temperature": (0., 5., float),
          "rsm": (0.5, 1., float), "border_count": (32, 254, int)}


def validated_parameters(raw, task_type, *, require_full=False):
    if not isinstance(raw, dict) or set(raw) - (set(BOUNDS) | {
            "add_missing_count", "log_target", "auto_class_weights"}):
        raise DataError("Unsupported CatBoost parameter; use the allowed parameter schema")
    if require_full and {"iterations", "depth", "learning_rate", "l2_leaf_reg"} - set(raw):
        raise DataError("Return a complete configuration: iterations, depth, learning_rate, l2_leaf_reg are required")
    result = dict(DEFAULT_PARAMETERS)
    for key, value in raw.items():
        if key in BOUNDS:
            low, high, kind = BOUNDS[key]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not low <= value <= high
                    or (kind is int and int(value) != value)):
                raise DataError("CatBoost parameter outside allowed bounds: " + key)
            result[key] = kind(value)
        elif key in {"add_missing_count", "log_target"}:
            if type(value) is not bool or (key == "log_target" and value and task_type != "regression"):
                raise DataError("Invalid transform option: " + key)
            result[key] = value
        elif key == "auto_class_weights":
            if task_type != "classification" or value not in (None, "Balanced", "SqrtBalanced"):
                raise DataError("Invalid auto_class_weights")
            result[key] = value
    return result


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_fingerprint(directory):
    return {name: file_hash(Path(directory) / name)
            for name in ("train.csv", "test.csv", "sample_submission.csv")}


def load_frames(config):
    import numpy as np
    import pandas as pd
    root = Path(config["data_directory"])
    sample = pd.read_csv(root / "sample_submission.csv", dtype=str, keep_default_na=False)
    target = config["target"]
    if target not in sample or len(sample.columns) < 2:
        raise DataError("Template must contain the target and at least one ID column")
    ids = [c for c in sample.columns if c != target]
    dtypes = {c: str for c in ids}
    if config["task_type"] == "classification":
        dtypes[target] = str
    train = pd.read_csv(root / "train.csv", dtype=dtypes)
    test = pd.read_csv(root / "test.csv", dtype={c: str for c in ids})
    if target not in train or target in test or any(c not in train or c not in test for c in ids):
        raise DataError("Train/test target or ID columns do not match the template")
    if len(train) < 30 or len(test) != len(sample) or train[target].isna().any():
        raise DataError("Need at least 30 labeled rows and exactly the template's test rows")
    if sample[ids].duplicated().any() or test[ids].duplicated().any() or test[ids].isna().any().any():
        raise DataError("Test/template IDs must be unique and nonempty")
    if not sample[ids].equals(test[ids].reset_index(drop=True)):
        raise DataError("Test and template ID order differ; align input files before training")
    excluded = set(ids + [target]) | set(config.get("exclude_features", []))
    columns = [c for c in train if c not in excluded]
    if not columns or set(columns) != set(test.columns) - excluded:
        raise DataError("Train/test feature columns differ")
    x = train[columns].copy()
    xt = test[columns].copy()
    cat = []
    for name in columns:
        if pd.api.types.is_numeric_dtype(x[name]) and not pd.api.types.is_bool_dtype(x[name]):
            x[name] = pd.to_numeric(x[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
            xt[name] = pd.to_numeric(xt[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
        else:
            cat.append(name)
            x[name] = x[name].fillna("__MISSING__").astype(str)
            xt[name] = xt[name].fillna("__MISSING__").astype(str)
    y = train[target].astype(str) if config["task_type"] == "classification" else pd.to_numeric(train[target], errors="raise")
    if config["task_type"] == "regression" and not np.isfinite(y.to_numpy()).all():
        raise DataError("Regression target contains non-finite values")
    if config["task_type"] == "classification" and y.nunique() < 2:
        raise DataError("Classification needs at least two classes")
    return train, sample, x, xt, y, cat


def prepare_data(data_directory, target, task_type, destination, *, seed=42,
                 audit_fraction=0.15, group_column=None, time_column=None):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    if task_type not in ("regression", "classification"):
        raise DataError("Supported task types: regression, classification")
    if group_column and time_column:
        raise DataError("Choose group or temporal validation, not both")
    config = {"data_directory": str(Path(data_directory).resolve()), "target": target,
              "task_type": task_type, "seed": seed,
              "exclude_features": [c for c in (group_column, time_column) if c]}
    train, sample, x, _, y, cat = load_frames(config)
    index = np.arange(len(train))
    if time_column:
        if time_column not in train:
            raise DataError("Unknown time column")
        dates = pd.to_datetime(train[time_column], errors="raise", utc=True)
        if dates.isna().any():
            raise DataError("Temporal split requires nonmissing timestamps")
        ordered = np.argsort(dates.to_numpy(), kind="stable")
        audit_at = int(len(index) * (1 - audit_fraction))
        valid_at = int(audit_at * .8)
        fit, valid, audit = ordered[:valid_at], ordered[valid_at:audit_at], ordered[audit_at:]
        if (dates.iloc[fit].max() >= dates.iloc[valid].min()
                or dates.iloc[valid].max() >= dates.iloc[audit].min()):
            raise DataError("Timestamp ties cross split boundaries; choose another time/group scheme")
        strategy = "chronological"
    else:
        # Keep exact duplicate feature rows together to reduce optimistic leakage.
        if group_column and group_column not in train:
            raise DataError("Unknown group column")
        groups = train[group_column] if group_column else pd.util.hash_pandas_object(x, index=False)
        grouped = bool(group_column) or groups.duplicated().any()
        if group_column and (group_column not in train or groups.isna().any()):
            raise DataError("Group column must exist and have no missing values")
        if grouped:
            dev, audit = next(GroupShuffleSplit(n_splits=1, test_size=audit_fraction,
                                                random_state=seed).split(index, y, groups))
            a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed + 1).split(
                dev, y.iloc[dev], groups.iloc[dev]))
            fit, valid = dev[a], dev[b]
            strategy = "group_column" if group_column else "group_exact_duplicate_features"
        else:
            stratify = y if task_type == "classification" else None
            dev, audit = train_test_split(index, test_size=audit_fraction, random_state=seed,
                                         stratify=stratify)
            fit, valid = train_test_split(dev, test_size=.2, random_state=seed + 1,
                stratify=y.iloc[dev] if stratify is not None else None)
            strategy = "stratified" if stratify is not None else "random"
    if any(len(a) < 2 for a in (fit, valid, audit)):
        raise DataError("Split is too small")
    if task_type == "classification":
        classes = set(y)
        if any(set(y.iloc[a]) != classes for a in (fit, valid, audit)):
            raise DataError("Every split must contain every class; supply an appropriate group/time split")
    config.update(train_indices=fit.tolist(), valid_indices=valid.tolist(), audit_indices=audit.tolist())
    source_hash = file_hash(Path(data_directory) / "train.csv")
    config["validation_id"] = hashlib.sha256(json.dumps({"train_sha256": source_hash,
        "fit": fit.tolist(), "valid": valid.tolist(), "audit": audit.tolist(),
        "target": target, "task_type": task_type,
        "excluded": config["exclude_features"]}, sort_keys=True).encode()).hexdigest()
    development = np.concatenate([fit, valid])
    summary = {"train_rows": len(train), "test_rows": len(sample), "features": len(x.columns),
        "categorical_columns": cat, "numeric_columns": [c for c in x if c not in cat],
        "missing_fraction": round(float(x.iloc[development].isna().mean().mean()), 6),
        "validation_strategy": strategy, "fit_rows": len(fit), "valid_rows": len(valid),
        "audit_rows": len(audit), "target_summary_development_only": {}}
    if task_type == "regression":
        summary["target_summary_development_only"] = {k: float(v) for k, v in y.iloc[development].describe().items()}
    else:
        summary["target_summary_development_only"] = {"class_counts": {
            str(k): int(v) for k, v in y.iloc[development].value_counts().items()}}
    config["feature_summary"] = summary
    config["data_fingerprint"] = data_fingerprint(data_directory)
    atomic_json(Path(destination), config)
    return config


def _score(kind, truth, prediction):
    from sklearn.metrics import mean_squared_error, f1_score
    return float(math.sqrt(mean_squared_error(truth, prediction))) if kind == "regression" else float(
        f1_score(truth, prediction, average="macro", zero_division=0))


def _worker(config_path, directory, parameters, threads, mode="research", fixed_iterations=None,
            champion_score=None):
    # Child gets no API credential and performs no network or generated-code execution.
    os.environ.pop("OPENAI_API_KEY", None)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(threads)
    if hasattr(os, "setsid"):
        os.setsid()
    directory = Path(directory)
    started = time.monotonic()
    try:
        import numpy as np
        from catboost import CatBoostClassifier, CatBoostRegressor
        config = json.loads(Path(config_path).read_text())
        kind = config["task_type"]
        parameters = validated_parameters(parameters, kind)
        effective_parameters = dict(parameters)
        atomic_json(directory / "progress.json", {"stage": "loading_real_data", "elapsed_s": time.monotonic() - started})
        _, sample, x, xt, y, cat = load_frames(config)
        add_missing = parameters.pop("add_missing_count", False)
        log_target = parameters.pop("log_target", False)
        if add_missing:
            if "__automl_missing_count" in x:
                raise DataError("Reserved generated feature name already exists")
            x["__automl_missing_count"] = x.isna().sum(axis=1)
            xt["__automl_missing_count"] = xt.isna().sum(axis=1)
        if log_target and bool((y < 0).any()):
            raise DataError("log_target requires nonnegative targets")
        fit = config["train_indices"]
        valid = config["valid_indices"]
        if mode == "audit":
            fit = fit + valid
            valid = config["audit_indices"]
            parameters["iterations"] = int(fixed_iterations)
        labels = np.log1p(y) if log_target else y
        constructor = CatBoostRegressor if kind == "regression" else CatBoostClassifier
        parameters.update(thread_count=threads, random_seed=config["seed"],
                          allow_writing_files=False, verbose=False)
        if kind == "regression":
            parameters["loss_function"] = "RMSE"
        else:
            parameters["loss_function"] = "Logloss" if y.nunique() == 2 else "MultiClass"
            if config.get("optimize_macro_f1"):
                parameters["eval_metric"] = "TotalF1:average=Macro;use_weights=false"
        model = constructor(**parameters)
        kwargs = {} if mode == "audit" else {"eval_set": (x.iloc[valid], labels.iloc[valid]),
                    "early_stopping_rounds": 80, "use_best_model": True}
        atomic_json(directory / "progress.json", {"stage": "fitting_audit" if mode == "audit" else "fitting_validation",
                                                  "elapsed_s": time.monotonic() - started})
        model.fit(x.iloc[fit], labels.iloc[fit], cat_features=cat, **kwargs)
        prediction = model.predict(x.iloc[valid]).reshape(-1)
        if log_target:
            prediction = np.expm1(prediction)
        if kind == "classification":
            prediction = prediction.astype(str)
        score = _score(kind, y.iloc[valid], prediction)
        if not math.isfinite(score):
            raise DataError("Scorer returned a non-finite result")
        best_iterations = int(model.tree_count_)
        diagnostics = {"validation_rows": len(valid), "fit_rows": len(fit),
                       "best_iterations": best_iterations, "source": "real_catboost_training",
                       "effective_parameters": effective_parameters}
        if kind == "classification":
            from sklearn.metrics import accuracy_score, f1_score
            diagnostics.update(accuracy=float(accuracy_score(y.iloc[valid], prediction)),
                per_class_f1={str(label): float(value) for label, value in zip(sorted(y.unique()),
                    f1_score(y.iloc[valid], prediction, labels=sorted(y.unique()), average=None, zero_division=0))})
        else:
            missing = x.iloc[valid].drop(columns=["__automl_missing_count"], errors="ignore").isna().any(axis=1).to_numpy()
            diagnostics["rmse_missing_rows"] = _score(kind, y.iloc[valid].to_numpy()[missing], prediction[missing]) if missing.any() else None
            diagnostics["rmse_complete_rows"] = _score(kind, y.iloc[valid].to_numpy()[~missing], prediction[~missing]) if (~missing).any() else None
        artifacts = {}
        improved = champion_score is None or (score < champion_score if kind == "regression" else score > champion_score)
        diagnostics["full_refit_performed"] = mode == "research" and improved
        if mode == "research" and improved:
            atomic_json(directory / "progress.json", {"stage": "refitting_full_train", "validation_score": score,
                                                      "elapsed_s": time.monotonic() - started})
            parameters["iterations"] = best_iterations
            final_model = constructor(**parameters)
            final_model.fit(x, labels, cat_features=cat)
            test_prediction = final_model.predict(xt).reshape(-1)
            if log_target:
                test_prediction = np.expm1(test_prediction)
            if kind == "classification":
                test_prediction = test_prediction.astype(str)
            sample[config["target"]] = test_prediction
            csv_path = directory / "candidate.csv"
            sample.to_csv(csv_path, index=False)
            model_path = directory / "model.cbm"
            final_model.save_model(str(model_path))
            metadata = directory / "model-metadata.json"
            atomic_json(metadata, {"parameters": parameters, "log_target": log_target,
                "add_missing_count": add_missing, "feature_columns": list(x.columns),
                "categorical_columns": cat, "validation_id": config["validation_id"],
                "best_iterations": best_iterations, "target": config["target"], "task_type": kind,
                "data_fingerprint": config.get("data_fingerprint") or data_fingerprint(config["data_directory"])})
            artifacts = {"submission": str(csv_path.resolve()), "model": str(model_path.resolve()),
                         "metadata": str(metadata.resolve())}
        atomic_json(directory / "worker-result.json", {"status": "succeeded", "score": score,
            "duration_s": time.monotonic() - started, "diagnostics": diagnostics,
            "artifacts": artifacts, "evaluation": "untouched_audit_holdout" if mode == "audit" else "development_validation"})
        atomic_json(directory / "progress.json", {"stage": "finished", "elapsed_s": time.monotonic() - started})
    except Exception as exc:
        atomic_json(directory / "worker-result.json", {"status": "failed", "score": None,
            "duration_s": time.monotonic() - started, "diagnostics": {}, "artifacts": {},
            "error": Redactor().clean(f"{type(exc).__name__}: {exc}")[:1500]})


class CatBoostRunner:
    def __init__(self, config_path, artifacts_root, *, threads=8, memory_gb=32, baseline_from=None):
        self.config_path = str(Path(config_path).resolve())
        self.artifacts_root = Path(artifacts_root).resolve()
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.threads = min(8, threads, os.cpu_count() or 1)
        self.memory_bytes = int(memory_gb * 1024 ** 3)
        self.baseline_from = Path(baseline_from).resolve() if baseline_from else None
        self.seen_effective = set()
        self.champion_score = None
        self.baseline_parameters = json.loads(Path(self.config_path).read_text()).get("baseline_parameters", dict(DEFAULT_PARAMETERS))

    def _cached_baseline(self, task, spec):
        import shutil
        if self.baseline_parameters != DEFAULT_PARAMETERS:
            raise DataError('Baseline cache cannot override an adaptive baseline')
        started = time.monotonic()
        source = self.baseline_from
        cached = json.loads((source / "worker-result.json").read_text())
        metadata = json.loads((source / "model-metadata.json").read_text())
        config = json.loads(Path(self.config_path).read_text())
        if (metadata.get("validation_id") != task.validation_id or cached.get("status") != "succeeded"
                or metadata.get("task_type") != task.task_type or metadata.get("target") != task.target
                or cached.get("diagnostics", {}).get("source") != "real_catboost_training"
                or not isinstance(cached.get("score"), (float, int)) or not math.isfinite(cached["score"])):
            raise DataError("Cached baseline must be real training from the identical data/split/target")
        if metadata.get("data_fingerprint") != data_fingerprint(config["data_directory"]):
            raise DataError("Cached baseline needs matching train, test and template content hashes")
        if cached.get("diagnostics", {}).get("effective_parameters") != DEFAULT_PARAMETERS:
            raise DataError("Cached baseline needs the exact original baseline training parameters")
        # Local opt-in cache, never automatic reuse across tasks.
        for key, value in DEFAULT_PARAMETERS.items():
            actual = metadata.get(key) if key in ("log_target", "add_missing_count") else metadata.get("parameters", {}).get(key)
            if key == "iterations":
                continue  # Early stopping may reduce tree count; training parameters are recorded in diagnostics.
            if actual != value and not (key == "log_target" and actual is None and value is False):
                raise DataError("Cached model is not the configured baseline")
        directory = self.artifacts_root / "cached-baseline"
        directory.mkdir()
        artifacts = {}
        for key, name in (("submission", "candidate.csv"), ("model", "model.cbm"), ("metadata", "model-metadata.json")):
            shutil.copyfile(source / name, directory / name)
            artifacts[key] = str((directory / name).resolve())
        diagnostics = dict(cached["diagnostics"], source="cached_real_training",
                           original_training_seconds=cached["duration_s"], effective_parameters=dict(DEFAULT_PARAMETERS))
        return ExperimentResult(spec.experiment_id, "succeeded", task.metric, task.validation_id,
            score=cached["score"], duration_s=time.monotonic() - started, diagnostics=diagnostics, artifacts=artifacts)

    def _launch(self, ident, parameters, timeout_s, mode="research", fixed_iterations=None,
                champion_score=None):
        import psutil
        import uuid
        directory = self.artifacts_root / (ident + "-" + uuid.uuid4().hex[:8])
        directory.mkdir()
        process = multiprocessing.get_context("spawn").Process(target=_worker, args=(
            self.config_path, str(directory), parameters, self.threads, mode, fixed_iterations, champion_score))
        started = time.monotonic()
        process.start()
        stopped = None
        peak_rss = 0
        memory_samples = 0
        try:
            while process.is_alive():
                elapsed = time.monotonic() - started
                try:
                    parent = psutil.Process(process.pid)
                    # CatBoost uses native threads, not subprocess workers. Process
                    # enumeration is prohibited in some local macOS sandboxes.
                    rss = parent.memory_info().rss
                    memory_samples += 1
                    peak_rss = max(peak_rss, rss)
                except (psutil.Error, OSError):
                    rss = 0
                if elapsed >= timeout_s or rss > self.memory_bytes:
                    stopped = "timeout" if elapsed >= timeout_s else "memory_limit"
                    break
                process.join(.2)
        finally:
            # Ctrl+C and unexpected monitoring errors must not leave training behind.
            if process.is_alive():
                process.terminate()
                process.join(2)
                if process.is_alive():
                    process.kill()
                process.join(2)
        process.join()
        resources = {"peak_rss_bytes": peak_rss if memory_samples else None,
                     "memory_monitor_samples": memory_samples, "threads": self.threads}
        if stopped:
            result = {"status": "timeout" if stopped == "timeout" else "failed", "score": None,
                "duration_s": time.monotonic() - started, "error": stopped, "diagnostics": resources, "artifacts": {}}
            atomic_json(directory / "worker-result.json", result)
            atomic_json(directory / "progress.json", {"stage": stopped, "elapsed_s": result["duration_s"]})
            return result
        path = directory / "worker-result.json"
        if not path.exists():
            result = {"status": "failed", "score": None, "duration_s": time.monotonic() - started,
                    "error": f"Training process exited with code {process.exitcode}", "diagnostics": resources, "artifacts": {}}
            atomic_json(path, result)
            return result
        result = json.loads(path.read_text())
        result["diagnostics"].update(resources)
        atomic_json(path, result)
        return result

    def run(self, task, spec, *, timeout_s):
        if spec.proposal.feature_code is not None:
            raise DataError("Generated feature code is not supported by this local runner")
        if spec.proposal.algorithm not in ("baseline", "catboost"):
            raise DataError("This runner supports catboost only")
        parameters = dict(self.baseline_parameters) if spec.proposal.algorithm == "baseline" else validated_parameters(
            dict(spec.proposal.parameters), task.task_type, require_full=True)
        identity = json.dumps(parameters, sort_keys=True)
        if identity in self.seen_effective:
            raise DataError("Duplicate effective configuration: defaults already evaluated; change a meaningful parameter")
        self.seen_effective.add(identity)
        if spec.proposal.algorithm == "baseline" and self.baseline_from:
            return self._cached_baseline(task, spec)
        result = self._launch(spec.experiment_id, parameters, timeout_s, champion_score=self.champion_score)
        return ExperimentResult(spec.experiment_id, result["status"], task.metric, task.validation_id,
            score=result["score"], duration_s=result["duration_s"], diagnostics=result["diagnostics"],
            artifacts=result["artifacts"], error=result.get("error", ""))

    def audit(self, spec, best_result, *, timeout_s):
        metadata = json.loads(Path(best_result.artifacts["metadata"]).read_text())
        parameters = dict(self.baseline_parameters) if spec.proposal.algorithm == "baseline" else dict(spec.proposal.parameters)
        return self._launch("audit", parameters, timeout_s, mode="audit", fixed_iterations=metadata["best_iterations"])
