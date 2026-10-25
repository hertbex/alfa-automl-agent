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
import pandas as pd
from .metrics import (MetricError, align_probability_matrix, compute_metric,
                      fill_submission_columns,
                      improved as metric_improved, metric_requires_probabilities, metric_spec,
                      output_format, per_class_f1)
from .dictionary import read_dictionary
from .algorithms import (CATBOOST as CATBOOST_ALGORITHM, FAMILIES as ALGORITHM_FAMILIES,
                         AlgorithmError, available_algorithms, prepare_and_fit,
                         predict_family, predict_proba_family, save_model_bundle,
                         validate_parameters as validate_family_parameters)


class DataError(ValueError):
    pass


def default_metric(task_type):
    """Metric used when a config predates explicit metric recording."""
    return "RMSE" if task_type == "regression" else "Macro F1"


def config_metric(config):
    """Metric name from a run config; unknown recorded names fail loudly."""
    name = config.get("metric")
    if not name:
        return default_metric(config["task_type"])
    try:
        metric_spec(name)
    except MetricError as exc:
        raise DataError(str(exc)) from None
    return name


# CatBoost stays the reserved baseline family; its contract is unchanged.
DEFAULT_PARAMETERS = dict(ALGORITHM_FAMILIES[CATBOOST_ALGORITHM]["defaults"])
BOUNDS = ALGORITHM_FAMILIES[CATBOOST_ALGORITHM]["bounds"]


def validated_algorithm_parameters(algorithm, raw, task_type, *, require_full=False):
    try:
        return validate_family_parameters(algorithm, raw, task_type, require_full=require_full)
    except AlgorithmError as exc:
        raise DataError(str(exc)) from None


def validated_parameters(raw, task_type, *, require_full=False):
    return validated_algorithm_parameters(CATBOOST_ALGORITHM, raw, task_type, require_full=require_full)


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
    ids = config.get('id_columns')
    if ids is None:
        contract = config.get('output_contract')
        if contract:
            ids = list(contract['id_columns'])
        else:
            # ID columns are template columns that also exist in test.csv; the
            # rest are output columns (one target column or per-class
            # probabilities for multiclass probability metrics).
            test_header = pd.read_csv(root / "test.csv", nrows=0).columns.tolist()
            ids = [c for c in sample.columns if c != target and c in test_header]
            if not ids:
                ids = [c for c in sample.columns if c != target]
    if not ids or len(sample.columns) < 2 or any(c not in sample for c in ids):
        raise DataError("Template must contain ID and prediction columns")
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
                 audit_fraction=0.15, group_column=None, time_column=None, panel_research_v2=False):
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
    train, sample, x, test_x, y, cat = load_frames(config)
    # A class rarer than three rows cannot survive the fit/valid/audit split;
    # fail loudly instead of silently dropping classes.
    if task_type == 'classification' and y.value_counts().min() < 3:
        raise DataError('Rare class has fewer than 3 rows: cannot preserve every class across fit/validation/audit; no classes are dropped')
    index = np.arange(len(train))
    forecast_column = None
    if task_type == "regression" and not group_column and not time_column:
        # The same target-free temporal-structure detector serves both policies:
        # the opt-in v2 forecast splits and (without the flag) the publication
        # guard that keeps the full-history champion refit instead of an OOF
        # fold-average blend on forecast-structured tasks.
        from .features import detect_time_column
        detected = detect_time_column(x)
        if detected is not None and x[detected].notna().all() and test_x[detected].notna().all():
            periods = np.sort(x[detected].unique())
            if len(periods) >= 4 and test_x[detected].min() > periods[-1]:
                forecast_column = detected
                config["forecast_structure"] = detected
    if forecast_column and panel_research_v2:
        period = x[forecast_column]
        fit = np.flatnonzero((period < periods[-2]).to_numpy())
        valid = np.flatnonzero((period == periods[-2]).to_numpy())
        audit = np.flatnonzero((period == periods[-1]).to_numpy())
        strategy = "forecast_period_holdout"
        fold_groups, fold_order = None, period.to_numpy()
        config["panel_research_v2"] = True
        config["forecast_period_column"] = forecast_column
    elif time_column:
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
        fold_groups, fold_order = None, dates.astype("int64").to_numpy()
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
            try:
                stratify = y if task_type == "classification" else None
                dev, audit = train_test_split(index, test_size=audit_fraction, random_state=seed,
                                              stratify=stratify)
                fit, valid = train_test_split(dev, test_size=.2, random_state=seed + 1,
                    stratify=y.iloc[dev] if stratify is not None else None)
            except ValueError as exc:
                raise DataError(f"Split is not feasible for this data: {exc}") from None
            strategy = "stratified" if stratify is not None else "random"
        fold_groups, fold_order = (groups if grouped else None), None
    if any(len(a) < 2 for a in (fit, valid, audit)):
        raise DataError("Split is too small")
    if task_type == "classification":
        classes = set(y)
        if any(set(y.iloc[a]) != classes for a in (fit, valid, audit)):
            raise DataError("Every split must contain every class; supply an appropriate group/time split")
    config.update(train_indices=fit.tolist(), valid_indices=valid.tolist(), audit_indices=audit.tolist())
    development = np.concatenate([fit, valid])
    # The out-of-fold split is fixed once here; every later experiment and the
    # final blending reuse these exact rows so model changes cannot reshuffle them.
    fold_info, fold_reason = build_oof_folds(task_type, development, y, groups=fold_groups,
                                             order=fold_order, seed=seed)
    config["oof_folds"] = fold_info or {"available": False, "reason": fold_reason}
    source_hash = file_hash(Path(data_directory) / "train.csv")
    config["validation_id"] = hashlib.sha256(json.dumps({"train_sha256": source_hash,
        "fit": fit.tolist(), "valid": valid.tolist(), "audit": audit.tolist(),
        "oof_folds": fold_info["folds"] if fold_info else None,
        "target": target, "task_type": task_type,
        "excluded": config["exclude_features"]}, sort_keys=True).encode()).hexdigest()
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
    dictionary = Path(data_directory)/'data_dictionary.csv'
    if dictionary.is_file():
        summary['data_dictionary'] = read_dictionary(dictionary, set(train.columns))
    config["feature_summary"] = summary
    config["data_fingerprint"] = data_fingerprint(data_directory)
    atomic_json(Path(destination), config)
    return config


def _score(kind, truth, prediction):
    """Backwards-compatible scorer for earlier integrations and tests."""
    return compute_metric(default_metric(kind), truth, prediction)


def build_oof_folds(task_type, development_indices, labels, *, groups=None, order=None,
                    seed=42, k_max=5):
    """Build the fixed out-of-fold split over development rows; call once per task.

    Classification uses stratified folds when every class fits into every fold,
    regression uses shuffled KFold. Group or temporal structure replaces random
    assignment with GroupKFold/TimeSeriesSplit so related rows never leak across
    folds. Returns (info, reason); info is None when folds are impossible.
    """
    import numpy as np
    dev = np.asarray(list(development_indices), dtype=int)
    if len(dev) < 4:
        return None, "development split is too small for fold validation"
    k = max(2, min(int(k_max), len(dev) // 2))
    folds = None
    train_folds = None
    scheme = ""
    try:
        if order is not None:
            from sklearn.model_selection import TimeSeriesSplit
            ordered = dev[np.argsort(np.asarray(order)[dev], kind="stable")]
            k = min(k, len(ordered) - 2)
            if k < 2:
                return None, "temporal development split is too small for fold validation"
            periods = np.unique(np.asarray(order)[ordered])
            if len(periods) < 3:
                return None, "temporal OOF needs at least three distinct periods"
            k = min(k, len(periods)-1)
            pairs = list(TimeSeriesSplit(n_splits=k).split(periods))
            folds = [ordered[np.isin(np.asarray(order)[ordered], periods[va])].tolist()
                     for tr, va in pairs]
            train_folds = [ordered[np.isin(np.asarray(order)[ordered], periods[tr])].tolist()
                           for tr, va in pairs]
            scheme = "chronological"
        elif groups is not None:
            from sklearn.model_selection import GroupKFold
            values = np.asarray([str(value) for value in np.asarray(groups)[dev]])
            k = min(k, len(set(values.tolist())))
            if k < 2:
                return None, "too few groups for fold validation"
            folds = [dev[test].tolist() for _, test in
                     GroupKFold(n_splits=k).split(dev.reshape(-1, 1), None, values)]
            scheme = "group_kfold"
        elif task_type == "classification":
            from sklearn.model_selection import KFold, StratifiedKFold
            counts = labels.iloc[dev].value_counts()
            stratified_k = min(k, int(counts.min()))
            if stratified_k >= 2:
                folds = [dev[test].tolist() for _, test in
                         StratifiedKFold(n_splits=stratified_k, shuffle=True,
                                         random_state=seed).split(dev.reshape(-1, 1),
                                                                  labels.iloc[dev])]
                scheme = "stratified_kfold"
            else:
                folds = [dev[test].tolist() for _, test in
                         KFold(n_splits=k, shuffle=True, random_state=seed).split(dev)]
                scheme = "kfold_unstratified"
        else:
            from sklearn.model_selection import KFold
            folds = [dev[test].tolist() for _, test in
                     KFold(n_splits=k, shuffle=True, random_state=seed).split(dev)]
            scheme = "kfold"
    except ValueError as exc:
        return None, f"fold construction failed: {exc}"
    rows = sorted(row for fold in folds for row in fold)
    return {"scheme": scheme, "n_splits": len(folds), "folds": folds, "rows": rows,
            "train_folds": train_folds}, ""


def panel_model_config(config, algorithm):
    """Measured family policy; other metrics/tasks/families retain their keys."""
    result = dict(config)
    if (config.get('panel_final_r') and config.get('panel_research_v2')
            and config.get('task_type') == 'regression' and config.get('metric') == 'RMSE'
            and algorithm == 'lightgbm'):
        result['panel_refine_keys'] = True
    return result


def _worker(config_path, directory, algorithm, parameters, threads, mode="research",
            fixed_iterations=None, champion_score=None):
    # Child gets no API credential and performs no network or generated-code execution.
    os.environ.pop("OPENAI_API_KEY", None)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(threads)
    from .openmp import ensure_openmp_runtime
    # Spawned workers import lightgbm/xgboost themselves; make sure the
    # OpenMP runtime resolves even on minimal images.
    ensure_openmp_runtime()
    if hasattr(os, "setsid"):
        os.setsid()
    directory = Path(directory)
    started = time.monotonic()
    try:
        import numpy as np
        config = panel_model_config(json.loads(Path(config_path).read_text(encoding="utf-8")), algorithm)
        kind = config["task_type"]
        parameters = validated_algorithm_parameters(algorithm, parameters, kind)
        effective_parameters = dict(parameters)
        atomic_json(directory / "progress.json", {"stage": "loading_real_data", "elapsed_s": time.monotonic() - started})
        _, sample, x, xt, y, cat = load_frames(config)
        add_missing = parameters.pop("add_missing_count", False)
        log_target = parameters.pop("log_target", False)
        feature_blocks = tuple(parameters.pop("feature_blocks", ()) or ())
        class_weight_power = (float(parameters.pop("class_weight_power", 0.0) or 0.0)
                              if kind == "classification" else 0.0)
        target_winsor_q = (float(parameters.pop("target_winsor_q", 0.0) or 0.0)
                           if kind == "regression" else 0.0)
        panel_two_stage = (bool(parameters.pop("panel_two_stage", False))
                           if kind == "regression" else False)
        classification_two_stage = (bool(parameters.pop("classification_two_stage", False))
                                    if kind == "classification" else False)
        if panel_two_stage and (log_target or target_winsor_q > 0.0):
            raise DataError("panel_two_stage cannot be combined with target "
                            "transforms (log_target, target_winsor_q)")
        if add_missing:
            if "__automl_missing_count" in x:
                raise DataError("Reserved generated feature name already exists")
            x["__automl_missing_count"] = x.isna().sum(axis=1)
            xt["__automl_missing_count"] = xt.isna().sum(axis=1)
        raw_feature_x, raw_feature_xt = x.copy(), xt.copy()
        feature_info = {"requested_blocks": list(feature_blocks), "added_columns": 0}
        fit = config["train_indices"]
        valid = config["valid_indices"]
        statistics_pool = None
        if mode in ("audit", "forecast_member"):
            # Both audit modes score the untouched audit holdout: members train
            # on the full development pool and never see audit rows or labels.
            fit = fit + valid
            valid = config["audit_indices"]
            # Generated feature statistics must come from the same training
            # pool the member model actually fits on.
            statistics_pool = list(fit)
            if algorithm == CATBOOST_ALGORITHM:
                parameters["iterations"] = int(fixed_iterations)
            elif fixed_iterations:
                iterations_key = ALGORITHM_FAMILIES[algorithm]["iterations_key"]
                if iterations_key:
                    parameters[iterations_key] = int(fixed_iterations)
        if feature_blocks:
            from .features import build_feature_frame
            build_config = (dict(config, feature_statistics_indices=statistics_pool)
                            if statistics_pool is not None else config)
            x, xt, feature_info = build_feature_frame(x, xt, y, build_config, feature_blocks)
        if log_target and bool((y < 0).any()):
            raise DataError("log_target requires nonnegative targets")
        labels = np.log1p(y) if log_target else y
        winsor_info = None
        if target_winsor_q > 0.0 and kind == "regression":
            # Heavy right tails dominate the squared loss; models train on the
            # clipped target while validation and test stay untouched, so the
            # reported metric stays honest. Applies to the raw target before
            # any log transform of the labels.
            cap = float(pd.Series(y).quantile(target_winsor_q))
            labels = pd.Series(y).clip(upper=cap)
            winsor_info = {"quantile": target_winsor_q, "cap": round(cap, 6),
                           "clipped_rows": int((y > cap).sum())}
        # Stage D residual boosting (brief 3.7): train on (target - panel
        # prior) and add the prior back at predict time. The prior column is
        # the panel block's fold-excluded Empirical-Bayes entity mean.
        prior_column = x.attrs.get("panel_prior_column") if feature_blocks else None
        residual_mode = (kind == "regression"
                         and bool(parameters.get("residual_prior"))
                         and prior_column is not None and prior_column in x.columns)
        parameters.pop("residual_prior", None)
        if residual_mode and panel_two_stage:
            raise DataError("residual_prior cannot be combined with panel_two_stage")
        if residual_mode and log_target:
            raise DataError("residual_prior cannot be combined with log_target")
        fit_labels = labels
        residual_info = None
        if residual_mode:
            fit_labels = labels - x[prior_column]
            residual_info = {"prior_column": prior_column}
        classes = sorted(y.unique()) if kind == "classification" else None
        metric_name = config_metric(config)
        needs_probabilities = (kind == "classification"
                               and metric_requires_probabilities(metric_name))
        optimize_macro_f1 = bool(config.get("optimize_macro_f1")) and metric_name == "Macro F1"
        sample_weights = None
        if class_weight_power > 0.0 and kind == "classification":
            from .algorithms import power_class_weights
            sample_weights = power_class_weights(labels.iloc[fit], class_weight_power)
        f0 = None
        f0_test = None
        two_stage_info = None
        if panel_two_stage:
            # Hybrid init score: EB target prior where entity history exists,
            # an L1 GBDT (target-free columns, out-of-fold inside the pool)
            # where it does not. The main model trains on the residuals.
            from .two_stage import hybrid_init_scores
            f0, f0_test, two_stage_info = hybrid_init_scores(
                x, xt, labels,
                statistics_pool if statistics_pool is not None else fit,
                algorithm, parameters, cat, threads=threads, seed=config["seed"])
            if not two_stage_info.get("active"):
                f0 = f0_test = None
        if f0 is not None:
            labels = labels - pd.Series(f0, index=labels.index)
        two_stage_classifier = None
        two_stage_classification_info = None
        if classification_two_stage:
            from .two_stage import TwoStageClassifier
            candidate = TwoStageClassifier(
                algorithm, parameters, x, labels, fit,
                None if mode in ("audit", "forecast_member") else valid, cat,
                threads=threads, seed=config["seed"],
                optimize_macro_f1=optimize_macro_f1,
                class_weight_power=class_weight_power, classes=classes)
            two_stage_classification_info = candidate.info
            two_stage_classifier = candidate if candidate.info.get("active") else None
        if two_stage_classifier is not None:
            probabilities = two_stage_classifier.predict_rows(x, valid)
            prediction = np.asarray([classes[position] for position in probabilities.argmax(axis=1)])
            best_iterations = two_stage_classifier.total_iterations
            source = "real_two_stage_classification"
            prep = None
        elif algorithm == CATBOOST_ALGORITHM:
            from catboost import CatBoostClassifier, CatBoostRegressor
            constructor = CatBoostRegressor if kind == "regression" else CatBoostClassifier
            parameters.update(thread_count=threads, random_seed=config["seed"],
                              allow_writing_files=False, verbose=False)
            if kind == "regression":
                # An explicit robust loss overrides metric matching; the option
                # keys themselves must never reach the CatBoost constructor.
                robust_loss = parameters.pop("robust_loss", None)
                robust_delta = float(parameters.pop("robust_delta", 0.9) or 0.9)
                quantile_alpha = float(parameters.pop("quantile_alpha", 0.5) or 0.5)
                if robust_loss == "huber":
                    parameters["loss_function"] = f"Huber:delta={robust_delta}"
                elif robust_loss == "quantile":
                    parameters["loss_function"] = f"Quantile:alpha={quantile_alpha}"
                else:
                    # Match the training loss to the recorded target metric.
                    parameters["loss_function"] = "MAE" if metric_name == "MAE" else "RMSE"
            else:
                for robust_key in ("robust_loss", "robust_delta", "quantile_alpha"):
                    parameters.pop(robust_key, None)
                parameters["loss_function"] = "Logloss" if y.nunique() == 2 else "MultiClass"
                if optimize_macro_f1:
                    parameters["eval_metric"] = "TotalF1:average=Macro;use_weights=false"
            model = constructor(**parameters)
            kwargs = {} if mode in ("audit", "forecast_member") else {"eval_set": (x.iloc[valid], fit_labels.iloc[valid]),
                        "early_stopping_rounds": 80, "use_best_model": True}
            if sample_weights is not None:
                kwargs["sample_weight"] = sample_weights
            atomic_json(directory / "progress.json", {"stage": "fitting_audit" if mode == "audit" else "fitting_validation",
                                                      "elapsed_s": time.monotonic() - started})
            model.fit(x.iloc[fit], fit_labels.iloc[fit], cat_features=cat, **kwargs)
            if kind == "classification":
                raw_matrix = np.asarray(model.predict_proba(x.iloc[valid]), dtype="float64")
                probabilities = align_probability_matrix(
                    raw_matrix, [str(value) for value in model.classes_], classes)
                prediction = np.asarray([classes[position] for position in probabilities.argmax(axis=1)])
            else:
                prediction = model.predict(x.iloc[valid]).reshape(-1).astype("float64")
                if f0 is not None:
                    prediction = prediction + f0[np.asarray(valid, dtype=int)]
                if residual_mode:
                    prediction = prediction + x.iloc[valid][prior_column].to_numpy()
                probabilities = None
            best_iterations = int(model.tree_count_)
            source = "real_catboost_training"
        else:
            atomic_json(directory / "progress.json", {"stage": "fitting_audit" if mode == "audit" else "fitting_validation",
                                                      "elapsed_s": time.monotonic() - started})
            prep, model, best_iterations = prepare_and_fit(
                algorithm, kind, parameters, x.iloc[fit], fit_labels.iloc[fit],
                None if mode in ("audit", "forecast_member") else x.iloc[valid],
                None if mode in ("audit", "forecast_member") else fit_labels.iloc[valid],
                x, xt, cat, threads=threads, seed=config["seed"],
                optimize_macro_f1=optimize_macro_f1, sample_weight=sample_weights)
            valid_matrix = prep.transform(x.iloc[valid])
            if kind == "classification":
                probabilities, model_classes = predict_proba_family(algorithm, kind, model, valid_matrix)
                probabilities = align_probability_matrix(probabilities, model_classes, classes)
                prediction = np.asarray([classes[position] for position in probabilities.argmax(axis=1)])
            else:
                prediction = predict_family(algorithm, kind, model, valid_matrix).reshape(-1)
                if f0 is not None:
                    prediction = prediction + f0[np.asarray(valid, dtype=int)]
                if residual_mode:
                    prediction = prediction + x.iloc[valid][prior_column].to_numpy()
                probabilities = None
            source = "real_" + algorithm + "_training"
        if kind == "regression" and log_target:
            prediction = np.expm1(prediction)
        calibration_info = None
        if (kind == "classification" and not needs_probabilities
                and metric_name == "Macro F1"
                and probabilities is not None and mode not in ("audit", "forecast_member")):
            # Label metrics: fit per-class multipliers on the out-of-sample
            # validation probabilities and re-predict with them. Rare-class
            # recall under Macro F1 recovers without touching the model.
            # Metric guard: the multipliers are selected by Macro F1, so they
            # are fitted only under a Macro F1 metric. Weighted F1/Accuracy
            # publish plain argmax labels; probability metrics (ROC-AUC,
            # LogLoss) publish raw probabilities; regression never reaches
            # this classification policy.
            from .calibration import optimize_class_multipliers
            multipliers, calibrated_score, baseline_score = optimize_class_multipliers(
                probabilities, y.iloc[valid], classes)
            use_multipliers = calibrated_score > baseline_score + 1e-9
            policy = None
            if config.get("postprocess_f1_bias") and metric_name == "Macro F1":
                # Opt-in generalization of the legacy policy: per-class
                # log-delta plus temperature, fitted on the same validation
                # rows; adopted only when it scores strictly better here.
                from .postprocessing import fit_policy, predict_labels
                candidate = fit_policy(probabilities, y.iloc[valid], classes,
                                       method="f1_bias")
                from sklearn.metrics import f1_score
                candidate_labels = predict_labels(probabilities, classes, candidate)
                candidate_score = float(f1_score(
                    [str(value) for value in y.iloc[valid]], candidate_labels,
                    labels=[str(value) for value in classes], average="macro",
                    zero_division=0))
                current = calibrated_score if use_multipliers else baseline_score
                if candidate_score > current + 1e-9:
                    policy = {"method": "f1_bias",
                              "temperature": float(candidate["temperature"]),
                              "delta": [float(value) for value in candidate["delta"]],
                              "classes": [str(value) for value in classes]}
                    prediction = candidate_labels
                    calibration_info = {"fitted_on": "validation_rows",
                                        "policy": policy,
                                        "macro_f1_raw": round(float(baseline_score), 6),
                                        "macro_f1_policy": round(float(candidate_score), 6)}
            if policy is None and use_multipliers:
                from .calibration import calibrated_argmax
                prediction = calibrated_argmax(probabilities, classes, multipliers)
                calibration_info = {"fitted_on": "validation_rows",
                                    "macro_f1_raw": round(float(baseline_score), 6),
                                    "macro_f1_calibrated": round(float(calibrated_score), 6),
                                    "multipliers": {str(label): round(float(value), 4)
                                                    for label, value in zip(classes, multipliers)}}
        if kind == "classification":
            score = compute_metric(metric_name, y.iloc[valid],
                                   probabilities if needs_probabilities else prediction,
                                   classes=classes)
        else:
            score = compute_metric(metric_name, y.iloc[valid], prediction)
        diagnostics = {"validation_rows": len(valid), "fit_rows": len(fit),
                       "best_iterations": best_iterations, "source": source,
                       "effective_parameters": effective_parameters, "algorithm": algorithm,
                       "metric": metric_name, "feature_blocks": feature_info,
                       "class_weight_power": class_weight_power or None,
                       "calibration": calibration_info,
                       "target_winsor": winsor_info,
                        "two_stage": two_stage_info,
                        "two_stage_classification": two_stage_classification_info,
                        "residual_prior": residual_info}
        if kind == "classification":
            from sklearn.metrics import accuracy_score
            diagnostics.update(accuracy=float(accuracy_score(y.iloc[valid], prediction)),
                per_class_f1=per_class_f1(y.iloc[valid], prediction, classes))
        else:
            missing = x.iloc[valid].drop(columns=["__automl_missing_count"], errors="ignore").isna().any(axis=1).to_numpy()
            diagnostics["rmse_missing_rows"] = compute_metric("RMSE", y.iloc[valid].to_numpy()[missing], prediction[missing]) if missing.any() else None
            diagnostics["rmse_complete_rows"] = compute_metric("RMSE", y.iloc[valid].to_numpy()[~missing], prediction[~missing]) if (~missing).any() else None
        artifacts = {}
        improved = metric_improved(score, champion_score, metric_name)
        diagnostics["full_refit_performed"] = mode == "research" and improved
        refit_parameters = None
        refit_statistics_pool = None
        if mode == "research" and improved:
            if config.get("panel_research_v2") and feature_blocks:
                from .features import build_feature_frame
                refit_statistics_pool = list(range(len(y)))
                refit_config = dict(config, feature_statistics_indices=refit_statistics_pool)
                x, xt, _ = build_feature_frame(raw_feature_x, raw_feature_xt, y, refit_config, feature_blocks)
            if f0 is not None:
                # The full refit re-anchors F0 on the complete training pool:
                # warm rows take the leave-one-row-out EB column of the rebuilt
                # frame, cold rows a pool-fit L1, so the champion's residual
                # target stays consistent with its own init score.
                from .two_stage import hybrid_init_scores
                f0_full, f0_test, refit_stage = hybrid_init_scores(
                    x, xt, y, list(range(len(y))), algorithm, parameters, cat,
                    threads=threads, seed=config["seed"])
                labels = y - pd.Series(f0_full, index=y.index)
                two_stage_info["refit"] = {
                    "l1_iterations": refit_stage.get("l1_iterations"),
                    "warm_train_rows": refit_stage.get("warm_train_rows"),
                    "warm_test_rows": refit_stage.get("warm_test_rows")}
            atomic_json(directory / "progress.json", {"stage": "refitting_full_train", "validation_score": score,
                                                      "elapsed_s": time.monotonic() - started})
            test_prediction = None
            test_probabilities = None
            full_weights = None
            if class_weight_power > 0.0 and kind == "classification":
                from .algorithms import power_class_weights
                full_weights = power_class_weights(labels, class_weight_power)
            fit_labels_full = (labels - x[prior_column]) if residual_mode else labels
            if two_stage_classifier is not None:
                refit_parameters = dict(parameters)
                refit_parameters["classification_two_stage"] = True
                test_probabilities = two_stage_classifier.refit_full(x, labels, xt)
            elif algorithm == CATBOOST_ALGORITHM:
                parameters["iterations"] = best_iterations
                refit_parameters = dict(parameters)
                final_model = constructor(**parameters)
                fit_kwargs = {"sample_weight": full_weights} if full_weights is not None else {}
                final_model.fit(x, fit_labels_full, cat_features=cat, **fit_kwargs)
                if kind == "classification":
                    raw_matrix = np.asarray(final_model.predict_proba(xt), dtype="float64")
                    test_probabilities = align_probability_matrix(
                        raw_matrix, [str(value) for value in final_model.classes_], classes)
                else:
                    test_prediction = final_model.predict(xt).reshape(-1).astype("float64")
                    if f0_test is not None:
                        test_prediction = test_prediction + f0_test
                    if residual_mode:
                        test_prediction = test_prediction + xt[prior_column].to_numpy()
            else:
                refit_parameters = dict(parameters)
                iterations_key = ALGORITHM_FAMILIES[algorithm]["iterations_key"]
                if best_iterations and iterations_key:
                    refit_parameters[iterations_key] = best_iterations
                prep_full, final_model, _ = prepare_and_fit(
                    algorithm, kind, refit_parameters, x, fit_labels_full, None, None, x, xt, cat,
                    threads=threads, seed=config["seed"],
                    optimize_macro_f1=optimize_macro_f1, sample_weight=full_weights)
                full_matrix = prep_full.transform(xt)
                if kind == "classification":
                    test_probabilities, model_classes = predict_proba_family(
                        algorithm, kind, final_model, full_matrix)
                    test_probabilities = align_probability_matrix(test_probabilities, model_classes, classes)
                else:
                    test_prediction = predict_family(algorithm, kind, final_model, full_matrix).reshape(-1)
                    if f0_test is not None:
                        test_prediction = test_prediction + f0_test
                    if residual_mode:
                        test_prediction = test_prediction + xt[prior_column].to_numpy()
            if panel_two_stage and refit_parameters is not None:
                refit_parameters["panel_two_stage"] = True
            if kind == "regression" and log_target:
                test_prediction = np.expm1(test_prediction)
            if calibration_info is not None and test_probabilities is not None:
                policy = calibration_info.get("policy")
                if policy is not None:
                    # f1_bias decision in log space: argmax of the rescaled
                    # matrix equals predict_labels, label templates only
                    # consume argmax.
                    logs = np.log(np.clip(test_probabilities, 1e-12, 1.0)) \
                        / float(policy["temperature"]) \
                        + np.asarray(policy["delta"], dtype="float64")
                    test_probabilities = np.exp(logs)
                else:
                    # The champion's submission uses the multipliers fitted on
                    # the validation rows: rare classes keep their boosted
                    # recall.
                    multiplier_vector = np.asarray(
                        [calibration_info["multipliers"][str(label)] for label in classes],
                        dtype="float64")
                    test_probabilities = test_probabilities * multiplier_vector
            # The output contract (train.py stores it in data-config.json) decides
            # which template columns are filled; multiclass probability templates
            # get one column per class instead of argmax labels.
            contract = config.get("output_contract")
            if contract is None:
                if kind == "regression":
                    contract = {"target": config["target"], "prediction_kind": "number",
                                "output_columns": [config["target"]], "probability_columns": {}}
                elif needs_probabilities and len(classes) > 2:
                    raise MetricError(
                        f"Metric {metric_name} needs a probability template with one "
                        "column per class; a single target column cannot hold it")
                elif needs_probabilities:
                    contract = {"target": config["target"], "prediction_kind": "probability",
                                "output_columns": [config["target"]],
                                "probability_columns": {config["target"]: classes[1]}}
                else:
                    contract = {"target": config["target"], "prediction_kind": "label",
                                "output_columns": [config["target"]], "probability_columns": {}}
            fill_submission_columns(sample, contract,
                regression_values=test_prediction, probabilities=test_probabilities,
                classes=classes if kind == "classification" else None)
            csv_path = directory / "candidate.csv"
            sample.to_csv(csv_path, index=False)
            if algorithm == CATBOOST_ALGORITHM and two_stage_classifier is None:
                model_path = directory / "model.cbm"
                final_model.save_model(str(model_path))
            else:
                model_path = directory / "model.joblib"
                save_model_bundle(model_path, algorithm=algorithm, task_type=kind,
                    prep=prep_full if two_stage_classifier is None else None,
                    model=final_model if two_stage_classifier is None else two_stage_classifier,
                    classes=classes if kind == "classification" else None,
                    feature_columns=list(x.columns), categorical_columns=cat,
                    log_target=log_target, add_missing_count=add_missing)
            submission_format = (output_format(metric_name, len(classes))
                                 if kind == "classification" else {"kind": "number"})
            probability_columns = (contract.get("probability_columns") or {}
                                   if contract.get("prediction_kind") == "probability" else {})
            positive = next(iter(probability_columns.values()), None) \
                if len(probability_columns) == 1 else None
            metadata_payload = {"algorithm": algorithm, "parameters": dict(refit_parameters),
                "audit_parameters": dict(refit_parameters),
                "log_target": log_target,
                "add_missing_count": add_missing, "feature_columns": list(x.columns),
                "categorical_columns": cat, "validation_id": config["validation_id"],
                "best_iterations": best_iterations, "target": config["target"], "task_type": kind,
                "metric": metric_name, "output_format": submission_format["kind"],
                "probability_class": str(positive) if positive is not None else None,
                "output_columns": list(contract["output_columns"]),
                "probability_columns": {str(k): str(v) for k, v in probability_columns.items()},
                "feature_blocks": list(feature_blocks),
                "class_weight_power": class_weight_power or None,
                "calibration": calibration_info,
                "target_winsor": winsor_info,
                "panel_two_stage": panel_two_stage or None,
                "classification_two_stage": classification_two_stage or None,
                "two_stage": two_stage_info,
                "two_stage_classification": two_stage_classification_info,
                "residual_prior": residual_info,
                "classes": classes if kind == "classification" else None,
                "data_fingerprint": config.get("data_fingerprint") or data_fingerprint(config["data_directory"])}
            if feature_blocks:
                # Persist the exact recipe of the generated feature blocks so
                # predict_saved can rebuild them for new rows (T26). The
                # statistics pool is the one the saved refit model was built on.
                statistics_pool_for_predict = (refit_statistics_pool
                                               if refit_statistics_pool is not None
                                               else list(config.get("train_indices") or range(len(y))))
                atomic_json(directory / "feature-pipeline.json", {
                    "blocks": list(feature_blocks),
                    "data_directory": config["data_directory"],
                    "target": config["target"],
                    "task_type": kind,
                    "seed": config["seed"],
                    "exclude_features": list(config.get("exclude_features") or []),
                    "panel_research_v2": bool(config.get("panel_research_v2")),
                    "forecast_period_column": config.get("forecast_period_column"),
                    "panel_key_policy": config.get("panel_key_policy"),
                    "panel_refine_keys": bool(config.get("panel_refine_keys")),
                    "panel_hierarchical_loo": bool(config.get("panel_hierarchical_loo")),
                    "oof_folds": config.get("oof_folds"),
                    "statistics_indices": statistics_pool_for_predict})
                metadata_payload["feature_pipeline"] = "feature-pipeline.json"
            metadata = directory / "model-metadata.json"
            atomic_json(metadata, metadata_payload)
            artifacts = {"submission": str(csv_path.resolve()), "model": str(model_path.resolve()),
                         "metadata": str(metadata.resolve())}
        # The champion and its submission are recorded before the optional OOF
        # stage; a timeout during OOF therefore cannot lose a valid submission.
        if mode == "forecast_member":
            # Audit-period predictions of the development-pool member. The
            # ensemble weights and gate are derived from these rows only; the
            # published test forecast stays the saved full-history refit.
            member_path = directory / "forecast-member.npz"
            member_kind = ("probabilities"
                           if kind == "classification" and probabilities is not None else "values")
            payload = {"rows": np.asarray(valid, dtype=np.int64),
                       "kind": np.asarray(member_kind)}
            if member_kind == "probabilities":
                payload["classes"] = np.asarray([str(value) for value in classes])
                payload["prediction"] = np.asarray(probabilities, dtype="float64")
            else:
                payload["prediction"] = np.asarray(prediction, dtype="float64")
            np.savez(member_path, **payload)
            artifacts = {"forecast_member": str(member_path.resolve())}
        atomic_json(directory / "worker-result.json", {"status": "succeeded", "score": score,
            "duration_s": time.monotonic() - started, "diagnostics": diagnostics,
            "artifacts": artifacts,
            "evaluation": "untouched_audit_holdout" if mode in ("audit", "forecast_member") else "development_validation"})
        if mode == "research":
            # OOF artifacts are saved for EVERY successful experiment so the
            # final blend can combine families, not only successive champions.
            # Fold models use the early-stopped iteration count on the same
            # feature frame; failures degrade to diagnostics only.
            oof_parameters = dict(parameters)
            if algorithm == CATBOOST_ALGORITHM:
                oof_parameters["iterations"] = int(best_iterations)
            else:
                iterations_key = ALGORITHM_FAMILIES[algorithm]["iterations_key"]
                if best_iterations and iterations_key:
                    oof_parameters[iterations_key] = best_iterations
            _save_oof_artifacts(directory, config, algorithm, kind, metric_name, classes,
                                needs_probabilities, optimize_macro_f1, x, xt, y,
                                y if f0 is not None else labels, cat,
                                threads, log_target, oof_parameters, artifacts, diagnostics,
                                class_weight_power=class_weight_power,
                                raw_features=(raw_feature_x, raw_feature_xt), feature_blocks=feature_blocks,
                                two_stage_regression=f0 is not None,
                                two_stage_classification=two_stage_classifier is not None,
                                residual_prior=residual_mode)
            atomic_json(directory / "worker-result.json", {"status": "succeeded", "score": score,
                "duration_s": time.monotonic() - started, "diagnostics": diagnostics,
                "artifacts": artifacts, "evaluation": "development_validation"})
        atomic_json(directory / "progress.json", {"stage": "finished", "elapsed_s": time.monotonic() - started})
    except Exception as exc:
        atomic_json(directory / "worker-result.json", {"status": "failed", "score": None,
            "duration_s": time.monotonic() - started, "diagnostics": {}, "artifacts": {},
            "error": Redactor().clean(f"{type(exc).__name__}: {exc}")[:1500]})


def _save_oof_artifacts(directory, config, algorithm, kind, metric_name, classes,
                        needs_probabilities, optimize_macro_f1, x, xt, y, labels, cat,
                        threads, log_target, fold_parameters, artifacts, diagnostics,
                        class_weight_power=0.0, raw_features=None, feature_blocks=(),
                        two_stage_regression=False, two_stage_classification=False,
                        residual_prior=False):
    """Train the fixed OOF folds once for a champion experiment; never fatal.

    Each fold model sees only its own training rows, and its out-of-fold
    predictions cover exactly the fixed rows recorded in the task config. Saved
    npz artifacts keep the row order and class order so final blending can
    verify alignment. Any failure degrades to diagnostics only; the already
    published champion and submission stay untouched.
    """
    import numpy as np
    info = config.get("oof_folds") or {}
    folds = info.get("folds") or []
    try:
        if len(folds) < 2:
            raise DataError(info.get("reason") or "the task config records no fixed folds")
        rows = np.asarray(info.get("rows") or sorted(row for fold in folds for row in fold), dtype=int)
        if len(set(rows.tolist())) != len(rows):
            raise DataError("Fixed OOF rows are not unique")
        position = {int(row): index for index, row in enumerate(rows)}
        parameters = dict(fold_parameters or {})
        if algorithm == CATBOOST_ALGORITHM:
            from catboost import CatBoostClassifier, CatBoostRegressor
            constructor = CatBoostRegressor if kind == "regression" else CatBoostClassifier
        else:
            iterations_key = ALGORITHM_FAMILIES[algorithm]["iterations_key"]
            if iterations_key and parameters.get(iterations_key) is None:
                raise DataError("OOF refit needs the recorded iteration count")
        fold_ids = np.zeros(len(rows), dtype=int)
        oof = (np.zeros((len(rows), len(classes)), dtype="float64")
               if kind == "classification" else np.zeros(len(rows), dtype="float64"))
        test_stack = []
        fold_scores = []
        for index, fold in enumerate(folds):
            fold_positions = [position[int(row)] for row in fold]
            if not fold_positions:
                raise DataError("A fixed OOF fold is empty")
            fold_ids[fold_positions] = index
            fit_rows = (np.asarray(info["train_folds"][index], dtype=int)
                        if info.get("train_folds") is not None else
                        rows[sorted(set(range(len(rows))) - set(fold_positions))])
            eval_rows = rows[fold_positions]
            fold_x, fold_xt = x, xt
            if raw_features is not None and (config.get("panel_research_v2") or set(feature_blocks) & {"panel_keys_v2", "panel_bayes_v2", "panel_lags_v2"}):
                from .features import build_feature_frame
                fold_config = dict(config, feature_statistics_indices=fit_rows.tolist())
                fold_x, fold_xt, _ = build_feature_frame(raw_features[0], raw_features[1], y,
                                                        fold_config, feature_blocks)
            fold_weights = None
            if class_weight_power > 0.0 and kind == "classification":
                from .algorithms import power_class_weights
                fold_weights = power_class_weights(labels.iloc[fit_rows], class_weight_power)
            fold_labels = labels
            fold_prior_column = fold_x.attrs.get("panel_prior_column")
            fold_residual = (residual_prior and kind == "regression"
                             and fold_prior_column in fold_x
                             and fold_prior_column in fold_xt)
            if fold_residual:
                fold_labels = labels - fold_x[fold_prior_column]
            fold_f0_train = fold_f0_test = None
            if two_stage_regression and kind == "regression":
                from .two_stage import fold_init_scores
                fold_f0_train, fold_f0_test, fold_stage = fold_init_scores(
                    fold_x, fold_xt, labels, fit_rows, algorithm, parameters, cat,
                    threads=threads, seed=config["seed"])
                if fold_stage.get("active"):
                    fold_labels = labels - pd.Series(fold_f0_train, index=labels.index)
                else:
                    fold_f0_train = fold_f0_test = None
            fold_classifier = None
            if two_stage_classification and kind == "classification":
                from .two_stage import TwoStageClassifier
                fold_classifier = TwoStageClassifier(
                    algorithm, dict(parameters), fold_x, labels, fit_rows, eval_rows,
                    cat, threads=threads, seed=config["seed"],
                    optimize_macro_f1=optimize_macro_f1,
                    class_weight_power=class_weight_power, classes=classes)
                if not fold_classifier.info.get("active"):
                    fold_classifier = None
            if fold_classifier is not None:
                matrix = fold_classifier.predict_rows(fold_x, eval_rows)
                test_matrix = fold_classifier.predict_frame(fold_xt)
            elif algorithm == CATBOOST_ALGORITHM:
                fold_model = constructor(**dict(parameters))
                fold_kwargs = {"sample_weight": fold_weights} if fold_weights is not None else {}
                fold_model.fit(fold_x.iloc[fit_rows], fold_labels.iloc[fit_rows], cat_features=cat,
                               **fold_kwargs)
                if kind == "classification":
                    matrix = align_probability_matrix(
                        np.asarray(fold_model.predict_proba(fold_x.iloc[eval_rows]), dtype="float64"),
                        [str(value) for value in fold_model.classes_], classes)
                    test_matrix = align_probability_matrix(
                        np.asarray(fold_model.predict_proba(fold_xt), dtype="float64"),
                        [str(value) for value in fold_model.classes_], classes)
                else:
                    matrix = fold_model.predict(fold_x.iloc[eval_rows]).reshape(-1).astype("float64")
                    test_matrix = fold_model.predict(fold_xt).reshape(-1).astype("float64")
            else:
                prep_fold, model_fold, _ = prepare_and_fit(
                    algorithm, kind, dict(parameters), fold_x.iloc[fit_rows], fold_labels.iloc[fit_rows],
                    None, None, fold_x, fold_xt, cat, threads=threads, seed=config["seed"],
                    optimize_macro_f1=optimize_macro_f1, sample_weight=fold_weights)
                if kind == "classification":
                    matrix, model_classes = predict_proba_family(
                        algorithm, kind, model_fold, prep_fold.transform(fold_x.iloc[eval_rows]))
                    matrix = align_probability_matrix(matrix, model_classes, classes)
                    test_matrix, test_classes = predict_proba_family(
                        algorithm, kind, model_fold, prep_fold.transform(fold_xt))
                    test_matrix = align_probability_matrix(test_matrix, test_classes, classes)
                else:
                    matrix = predict_family(algorithm, kind, model_fold,
                                            prep_fold.transform(fold_x.iloc[eval_rows])).reshape(-1)
                    test_matrix = predict_family(algorithm, kind, model_fold,
                                                 prep_fold.transform(fold_xt)).reshape(-1)
            if kind == "regression" and fold_f0_train is not None:
                matrix = matrix + fold_f0_train[eval_rows]
                test_matrix = test_matrix + fold_f0_test
            if fold_residual:
                matrix = matrix + fold_x.iloc[eval_rows][fold_prior_column].to_numpy()
                test_matrix = test_matrix + fold_xt[fold_prior_column].to_numpy()
            if kind == "regression" and log_target:
                matrix = np.expm1(matrix)
                test_matrix = np.expm1(test_matrix)
            oof[fold_positions] = matrix
            test_stack.append(np.asarray(test_matrix, dtype="float64"))
            if kind == "classification":
                fold_truth = y.iloc[eval_rows]
                fold_score = compute_metric(metric_name, fold_truth, matrix if needs_probabilities
                    else np.asarray([classes[position_] for position_ in matrix.argmax(axis=1)]),
                    classes=classes)
            else:
                fold_score = compute_metric(metric_name, y.iloc[eval_rows], matrix)
            fold_scores.append(fold_score)
        test_prediction = np.mean(np.stack(test_stack), axis=0)
        kind_marker = "probabilities" if kind == "classification" else "values"
        class_names = np.asarray(classes or [], dtype="U")
        np.savez_compressed(directory / "oof.npz", rows=rows, fold_ids=fold_ids,
                            kind=np.asarray([kind_marker]), classes=class_names, prediction=oof)
        np.savez_compressed(directory / "oof-test.npz", kind=np.asarray([kind_marker]),
                            classes=class_names, prediction=test_prediction)
        artifacts["oof"] = str((directory / "oof.npz").resolve())
        artifacts["oof_test"] = str((directory / "oof-test.npz").resolve())
        diagnostics["oof"] = {"status": "saved", "scheme": info.get("scheme"),
            "n_splits": len(folds), "rows": int(len(rows)),
            "mean_fold_score": float(np.mean(fold_scores)),
            "fold_scores": [float(value) for value in fold_scores]}
    except Exception as exc:
        diagnostics["oof"] = {"status": "failed",
                              "error": Redactor().clean(f"{type(exc).__name__}: {exc}")[:300]}


class TabularRunner:
    def __init__(self, config_path, artifacts_root, *, threads=8, memory_gb=32, baseline_from=None):
        self.config_path = str(Path(config_path).resolve())
        self.artifacts_root = Path(artifacts_root).resolve()
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.threads = min(8, threads, os.cpu_count() or 1)
        self.memory_bytes = int(memory_gb * 1024 ** 3)
        self.baseline_from = Path(baseline_from).resolve() if baseline_from else None
        self.seen_effective = set()
        self.champion_score = None
        self.baseline_parameters = json.loads(Path(self.config_path).read_text(encoding="utf-8")).get("baseline_parameters", dict(DEFAULT_PARAMETERS))
        # Only families whose library actually imports here can be executed.
        self.algorithms = set(available_algorithms())

    def _cached_baseline(self, task, spec):
        import shutil
        if self.baseline_parameters != DEFAULT_PARAMETERS:
            raise DataError('Baseline cache cannot override an adaptive baseline')
        started = time.monotonic()
        source = self.baseline_from
        cached = json.loads((source / "worker-result.json").read_text(encoding="utf-8"))
        metadata = json.loads((source / "model-metadata.json").read_text(encoding="utf-8"))
        config = json.loads(Path(self.config_path).read_text(encoding="utf-8"))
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

    def _launch(self, ident, algorithm, parameters, timeout_s, mode="research", fixed_iterations=None,
                champion_score=None):
        import psutil
        import uuid
        directory = self.artifacts_root / (ident + "-" + uuid.uuid4().hex[:8])
        directory.mkdir()
        process = multiprocessing.get_context("spawn").Process(target=_worker, args=(
            self.config_path, str(directory), algorithm, parameters, self.threads, mode, fixed_iterations, champion_score))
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
            path = directory / "worker-result.json"
            recorded = None
            if path.exists():
                try:
                    recorded = json.loads(path.read_text(encoding="utf-8"))
                except ValueError:
                    recorded = None
            if recorded and recorded.get("status") == "succeeded":
                # The worker had already saved the champion and submission before
                # the deadline; that valid result must survive the stop.
                result = recorded
            else:
                result = {"status": "timeout" if stopped == "timeout" else "failed", "score": None,
                    "duration_s": time.monotonic() - started, "error": stopped,
                    "diagnostics": resources, "artifacts": {}}
            atomic_json(path, result)
            atomic_json(directory / "progress.json", {"stage": stopped, "elapsed_s": result["duration_s"]})
            return result
        path = directory / "worker-result.json"
        if not path.exists():
            result = {"status": "failed", "score": None, "duration_s": time.monotonic() - started,
                    "error": f"Training process exited with code {process.exitcode}", "diagnostics": resources, "artifacts": {}}
            atomic_json(path, result)
            return result
        result = json.loads(path.read_text(encoding="utf-8"))
        result["diagnostics"].update(resources)
        atomic_json(path, result)
        return result

    def run(self, task, spec, *, timeout_s):
        if spec.proposal.feature_code is not None:
            raise DataError("Generated feature code is not supported by this local runner")
        requested = spec.proposal.algorithm
        if requested == "baseline":
            algorithm, parameters = CATBOOST_ALGORITHM, dict(self.baseline_parameters)
        elif requested in self.algorithms:
            algorithm = requested
            parameters = validated_algorithm_parameters(
                requested, dict(spec.proposal.parameters), task.task_type, require_full=True)
        else:
            raise DataError("This runner supports only available registered algorithms: "
                            + ", ".join(sorted(self.algorithms)))
        identity = algorithm + ":" + json.dumps(parameters, sort_keys=True)
        if identity in self.seen_effective:
            raise DataError("Duplicate effective configuration: defaults already evaluated; change a meaningful parameter")
        self.seen_effective.add(identity)
        if requested == "baseline" and self.baseline_from:
            return self._cached_baseline(task, spec)
        result = self._launch(spec.experiment_id, algorithm, parameters, timeout_s,
                              champion_score=self.champion_score)
        return ExperimentResult(spec.experiment_id, result["status"], task.metric, task.validation_id,
            score=result["score"], duration_s=result["duration_s"], diagnostics=result["diagnostics"],
            artifacts=result["artifacts"], error=result.get("error", ""))

    def audit(self, spec, best_result, *, timeout_s):
        metadata = json.loads(Path(best_result.artifacts["metadata"]).read_text(encoding="utf-8"))
        algorithm = metadata.get("algorithm", CATBOOST_ALGORITHM)
        if algorithm == CATBOOST_ALGORITHM or "audit_parameters" not in metadata:
            # Legacy/primary path: the recorded best iteration count fixes the refit.
            parameters = dict(self.baseline_parameters) if spec.proposal.algorithm == "baseline" else dict(spec.proposal.parameters)
            return self._launch("audit", algorithm, parameters, timeout_s, mode="audit",
                                fixed_iterations=metadata["best_iterations"])
        return self._launch("audit", algorithm, dict(metadata["audit_parameters"]), timeout_s, mode="audit")

    def forecast_member(self, publication, *, timeout_s):
        """Retrain one published champion on the full development pool with its
        recorded iteration count and return its untouched-audit predictions.

        The training pool is structurally fit+valid indices; audit rows and
        labels are used only for scoring. Test prediction stays the saved
        full-history refit forecast (candidate.csv). Returns None on failure.
        """
        import numpy as np
        artifacts = publication.get("artifacts") or {}
        metadata_path = artifacts.get("metadata")
        if not metadata_path or not Path(metadata_path).is_file():
            return None
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        algorithm = metadata.get("algorithm", CATBOOST_ALGORITHM)
        if algorithm == CATBOOST_ALGORITHM or "audit_parameters" not in metadata:
            parameters = (dict(self.baseline_parameters)
                          if publication.get("algorithm") == "baseline"
                          else dict(publication.get("parameters") or {}))
            fixed = int(metadata.get("best_iterations") or 0) or None
        else:
            parameters = dict(metadata["audit_parameters"])
            # audit_parameters contains constructor knobs after the worker
            # popped feature/target transforms. Rebuild the same model recipe
            # used by the saved full-history forecast, not a raw-feature model.
            parameters['feature_blocks'] = list(metadata.get('feature_blocks') or [])
            parameters['add_missing_count'] = bool(metadata.get('add_missing_count'))
            parameters['log_target'] = bool(metadata.get('log_target'))
            if metadata.get('residual_prior'):
                parameters['residual_prior'] = True
            if metadata.get('panel_two_stage'):
                parameters['panel_two_stage'] = True
            if metadata.get('target_winsor'):
                parameters['target_winsor_q'] = metadata['target_winsor']['quantile']
            fixed = int(metadata.get('best_iterations') or 0) or None
            iterations_key = ALGORITHM_FAMILIES[algorithm]['iterations_key']
            if fixed and iterations_key:
                # Proposal lower bounds prevent silly searches, but early
                # stopping may legitimately select fewer trees. Validate a
                # bounded constructor proposal, then restore the exact trusted
                # iteration count inside the fixed-iteration worker path.
                lower, upper, _ = ALGORITHM_FAMILIES[algorithm]['bounds'][iterations_key]
                parameters[iterations_key] = max(lower, min(upper, fixed))
        result = self._launch("forecast-" + str(publication.get("experiment_id", "member")),
                              algorithm, parameters, timeout_s,
                              mode="forecast_member", fixed_iterations=fixed)
        if result.get("status") != "succeeded":
            return None
        member_path = (result.get("artifacts") or {}).get("forecast_member")
        if not member_path or not Path(member_path).is_file():
            return None
        with np.load(member_path, allow_pickle=False) as payload:
            rows = payload["rows"].astype(int)
            kind = str(payload["kind"])
            prediction = payload["prediction"]
            classes = [str(value) for value in payload["classes"]] if "classes" in payload else None
        score = result.get("score")
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            return None
        return {"experiment_id": str(publication.get("experiment_id")), "score": float(score),
                "rows": rows, "kind": kind, "classes": classes,
                "prediction": np.asarray(prediction, dtype="float64"),
                "duration_s": float(result.get("duration_s") or 0.0)}


# Backwards-compatible name for earlier integrations and tests.
CatBoostRunner = TabularRunner
