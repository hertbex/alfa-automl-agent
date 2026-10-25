"""Predict with a locally trained model of any registered algorithm; no API/training."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from .submission import PredictionRule, SubmissionSchema, inspect_submission
from .tabular import DataError


def _load_feature_pipeline(directory, metadata):
    """Return the persisted feature-block recipe, or None for raw-feature models."""
    if not metadata.get("feature_blocks"):
        return None
    path = Path(directory) / "feature-pipeline.json"
    if not path.is_file():
        raise DataError("This model was trained with generated feature blocks, but "
                        "feature-pipeline.json is missing from the model directory; "
                        "use the published submission.csv instead")
    pipeline = json.loads(path.read_text(encoding="utf-8"))
    for key in ("blocks", "data_directory", "target", "task_type", "seed"):
        if key not in pipeline:
            raise DataError(f"feature-pipeline.json is incomplete: no {key}")
    if list(pipeline["blocks"]) != list(metadata["feature_blocks"]):
        raise DataError("feature-pipeline.json blocks conflict with model metadata")
    return pipeline


def _rebuild_block_features(pipeline, test_path, *, add_missing_count, data_directory=None):
    """Deterministically regenerate the trained feature blocks for new rows.

    Loads the original training data from the recorded data directory, applies
    the recorded statistics pool and blocks via build_feature_frame, and
    returns the generated feature frame for the new test rows plus the
    categorical column list. Any input mismatch fails loudly instead of
    producing silently different features.
    """
    import numpy as np
    import pandas as pd
    from .features import build_feature_frame
    from .tabular import load_frames

    root = Path(data_directory or pipeline["data_directory"])
    if not root.is_dir():
        raise DataError(f"Training data directory is unavailable: {root}; "
                        "pass --data-dir to point at the original train/test files")
    config = {"data_directory": str(root.resolve()), "target": pipeline["target"],
              "task_type": pipeline["task_type"], "seed": pipeline["seed"],
              "exclude_features": list(pipeline.get("exclude_features") or [])}
    if pipeline.get("panel_research_v2"):
        config["panel_research_v2"] = True
    if pipeline.get("forecast_period_column"):
        config["forecast_period_column"] = pipeline["forecast_period_column"]
    if pipeline.get("panel_key_policy"):
        config["panel_key_policy"] = pipeline["panel_key_policy"]
    for key in ("panel_refine_keys", "panel_hierarchical_loo"):
        if key in pipeline:
            config[key] = bool(pipeline[key])
    if pipeline.get("oof_folds"):
        config["oof_folds"] = pipeline["oof_folds"]
    statistics = pipeline.get("statistics_indices")
    if statistics is not None:
        config["feature_statistics_indices"] = [int(index) for index in statistics]
    _, _, x_raw, _, y, cat = load_frames(config)
    generated = "__automl_missing_count"
    frame = pd.read_csv(test_path)
    if set(x_raw.columns) - set(frame):
        raise DataError("Test data is missing trained feature columns")
    xt = frame[list(x_raw.columns)].copy()
    for name in x_raw.columns:
        if name in cat:
            xt[name] = xt[name].fillna("__MISSING__").astype(str)
        else:
            xt[name] = pd.to_numeric(xt[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if add_missing_count:
        if generated in xt or generated in x_raw:
            raise DataError("Reserved generated feature name already exists")
        xt[generated] = xt.isna().sum(axis=1)
        x_raw = x_raw.copy()
        x_raw[generated] = x_raw.isna().sum(axis=1)
    _, xt_built, _ = build_feature_frame(x_raw, xt, y, config, tuple(pipeline["blocks"]))
    return xt_built, cat


def _saved_label_predictions(probabilities, classes, metadata):
    """Replay the recorded label decision; never calibrate probability metrics."""
    import numpy as np
    calibration = metadata.get('calibration') or {}
    if metadata.get('metric') == 'Macro F1' and calibration:
        if calibration.get('policy') is not None:
            from .postprocessing import predict_labels
            return predict_labels(probabilities, classes, calibration['policy'])
        if calibration.get('multipliers') is not None:
            from .calibration import calibrated_argmax
            vector = np.asarray([calibration['multipliers'][str(label)] for label in classes],
                                dtype='float64')
            return calibrated_argmax(probabilities, classes, vector)
    return np.asarray(classes, dtype=str)[np.asarray(probabilities).argmax(axis=1)]


def predict_saved(model_directory, test_path, sample_path, output_path, *, threads=8,
                  target=None, task_type=None, data_directory=None):
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier, CatBoostRegressor

    if not 1 <= threads <= 8:
        raise DataError("Use 1..8 threads")
    directory = Path(model_directory).resolve()
    metadata = json.loads((directory / "model-metadata.json").read_text(encoding="utf-8"))
    pipeline = _load_feature_pipeline(directory, metadata)
    target = target or metadata.get("target")
    task_type = task_type or metadata.get("task_type")
    if not target or task_type not in ("regression", "classification"):
        raise DataError("Model metadata needs target/task_type, or pass them explicitly")
    if metadata.get("target", target) != target or metadata.get("task_type", task_type) != task_type:
        raise DataError("Target/task type conflict with model metadata")
    sample = pd.read_csv(sample_path, dtype=str, keep_default_na=False)
    # Wide probability templates keep one output column per class; the trained
    # contract (metadata) records which column belongs to which class.
    probability_columns = {str(k): str(v)
                           for k, v in (metadata.get("probability_columns") or {}).items()}
    output_columns = [str(c) for c in (metadata.get("output_columns") or [target])]
    if not set(output_columns) <= set(sample.columns) or len(sample.columns) < 2:
        raise DataError("Template needs prediction and ID columns")
    ids = [c for c in sample if c not in output_columns]
    frame = pd.read_csv(test_path, dtype={c: str for c in ids})
    if any(c not in frame for c in ids) or not sample[ids].equals(frame[ids]):
        raise DataError("Test IDs and order must match the template")
    columns = metadata["feature_columns"]
    generated = "__automl_missing_count"
    if pipeline is not None:
        xt_built, _ = _rebuild_block_features(pipeline, test_path,
                                              add_missing_count=metadata["add_missing_count"],
                                              data_directory=data_directory)
        diverged = [c for c in columns if c not in xt_built]
        if diverged:
            raise DataError("Feature rebuild diverged from training; missing generated "
                            f"columns: {diverged[:5]}")
        cats = metadata["categorical_columns"]
        x = xt_built[columns].copy()
        for column in columns:
            if column in cats:
                x[column] = x[column].fillna("__MISSING__").astype(str)
            else:
                x[column] = pd.to_numeric(x[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    else:
        raw_columns = [c for c in columns if c != generated] if metadata["add_missing_count"] else columns
        if set(raw_columns) - set(frame):
            raise DataError("Test data is missing trained feature columns")
        x = frame[raw_columns].copy()
        cats = metadata["categorical_columns"]
        for column in raw_columns:
            if column in cats:
                x[column] = x[column].fillna("__MISSING__").astype(str)
            else:
                x[column] = pd.to_numeric(x[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if metadata["add_missing_count"]:
            x[generated] = x.isna().sum(axis=1)
        x = x[columns]
    residual_info = metadata.get("residual_prior")
    residual_column = None
    if residual_info:
        if pipeline is None:
            raise DataError("Residual-prior models require the persisted feature pipeline")
        residual_column = residual_info.get("prior_column")
        if not residual_column or residual_column not in x:
            raise DataError("Residual-prior feature pipeline did not reproduce the prior column")
    algorithm = metadata.get("algorithm", "catboost")
    metric = metadata.get("metric")
    probabilities = None
    calibrated_labels = (task_type == 'classification' and not probability_columns
                         and metric == 'Macro F1' and bool(metadata.get('calibration')))
    if algorithm == "catboost":
        model_file = directory / "model.cbm"
        model = (CatBoostRegressor if task_type == "regression" else CatBoostClassifier)()
        model.load_model(str(model_file))
        if list(model.feature_names_) != columns:
            raise DataError("Model feature names conflict with metadata")
        if task_type == "classification" and metric and (probability_columns or calibrated_labels):
            probabilities = np.asarray(model.predict_proba(x), dtype="float64")
            classes = [str(value) for value in model.classes_]
        else:
            predictions = model.predict(x, thread_count=threads).reshape(-1)
            classes = [str(value) for value in model.classes_] if task_type == "classification" else None
        source = "saved_real_catboost_model"
    else:
        import joblib
        model_file = directory / "model.joblib"
        bundle = joblib.load(model_file)
        if (not hasattr(bundle, "predict") or getattr(bundle, "algorithm", None) != algorithm
                or bundle.task_type != task_type or list(bundle.feature_columns) != columns):
            raise DataError("Saved model bundle conflicts with metadata")
        if task_type == "classification" and metric and (probability_columns or calibrated_labels):
            probabilities, classes = bundle.predict_proba(x)
        else:
            predictions = bundle.predict(x).reshape(-1)
            classes = bundle.classes
        source = "saved_real_model_" + algorithm
    if calibrated_labels:
        predictions = _saved_label_predictions(probabilities, classes, metadata)
        probabilities = None
    if residual_column is not None:
        predictions = predictions + x[residual_column].to_numpy()
    if metadata.get("log_target"):
        if task_type != "regression":
            raise DataError("log_target is only valid for regression")
        predictions = np.expm1(predictions)
    if task_type == "classification":
        if not classes:
            raise DataError("Classification metadata needs the trained class list")
        if probabilities is None:
            predictions = predictions.astype(str)
    if probabilities is not None:
        from .metrics import align_probability_matrix, fill_submission_columns
        probabilities = align_probability_matrix(probabilities, classes, sorted(classes))
        contract = {"target": target, "output_columns": output_columns,
                    "prediction_kind": "probability", "probability_columns": probability_columns}
        fill_submission_columns(sample, contract, probabilities=probabilities,
                                classes=sorted(classes))
        rules = {column: PredictionRule("probability") for column in output_columns}
        probability_sum_columns = tuple(output_columns) if len(output_columns) > 1 else ()
    else:
        sample[target] = predictions
        rule = PredictionRule("number") if task_type == "regression" else PredictionRule(
            "label", tuple(str(c) for c in classes))
        rules = {target: rule}
        probability_sum_columns = ()
    schema = SubmissionSchema.from_sample(sample_path, id_columns=tuple(ids), rules=rules,
                                          probability_sum_columns=probability_sum_columns)
    output = Path(output_path).resolve()
    if output.suffix.lower() != ".csv":
        raise DataError("Prediction output must be a .csv file")
    if output in {Path(test_path).resolve(), Path(sample_path).resolve(), Path(test_path).resolve().parent / "train.csv", model_file,
                  directory / "model-metadata.json"}:
        raise DataError("Output must not overwrite input data or model files")
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".prediction-", suffix=".csv", dir=output.parent)
    os.close(descriptor)
    try:
        sample.to_csv(temporary, index=False)
        checked = inspect_submission(schema, Path(temporary))
        os.replace(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {"source": source, "output": str(output),
            "rows": len(sample), "api_requests": 0, "validation_id": metadata["validation_id"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-directory", type=Path)
    source.add_argument("--run", type=Path, help="Use the saved champion and data paths from a real run")
    parser.add_argument("--test", type=Path)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--target")
    parser.add_argument("--task-type", choices=("regression", "classification"))
    parser.add_argument("--data-dir", type=Path,
                        help="Override the training data directory recorded in the model")
    args = parser.parse_args(argv)
    try:
        if args.run:
            config = json.loads((args.run / "data-config.json").read_text(encoding="utf-8"))
            final = args.run / "result.json"
            if final.exists():
                best = json.loads(final.read_text(encoding="utf-8"))["research"]["best_result"]
            else:
                champions = list((args.run / "journals").rglob("champion.json"))
                if not champions:
                    raise DataError("This run has no saved champion yet")
                best = json.loads(champions[0].read_text(encoding="utf-8"))["result"]
            if not best:
                raise DataError("This run has no successful model")
            args.model_directory = Path(best["artifacts"]["model"]).parent
            args.test = args.test or Path(config["data_directory"]) / "test.csv"
            args.sample = args.sample or Path(config["data_directory"]) / "sample_submission.csv"
            args.target = args.target or config["target"]
            args.task_type = args.task_type or config["task_type"]
        if not args.test or not args.sample:
            raise DataError("Pass --test and --sample, or use --run")
        result = predict_saved(args.model_directory, args.test, args.sample, args.output,
            threads=args.threads, target=args.target, task_type=args.task_type,
            data_directory=args.data_dir)
    except (DataError, ValueError, OSError) as exc:
        parser.exit(1, f"Prediction failed: {type(exc).__name__}: {exc}\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
