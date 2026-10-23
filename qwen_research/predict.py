"""Predict with a locally trained model of any registered algorithm; no API/training."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from .submission import PredictionRule, SubmissionSchema, inspect_submission
from .tabular import DataError


def predict_saved(model_directory, test_path, sample_path, output_path, *, threads=8,
                  target=None, task_type=None):
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier, CatBoostRegressor

    if not 1 <= threads <= 8:
        raise DataError("Use 1..8 threads")
    directory = Path(model_directory).resolve()
    metadata = json.loads((directory / "model-metadata.json").read_text(encoding="utf-8"))
    if metadata.get("feature_blocks"):
        raise DataError("This model was trained with generated feature blocks; "
                        "use the published submission.csv (block-aware predict "
                        "is not implemented yet)")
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
    algorithm = metadata.get("algorithm", "catboost")
    metric = metadata.get("metric")
    probabilities = None
    if algorithm == "catboost":
        model_file = directory / "model.cbm"
        model = (CatBoostRegressor if task_type == "regression" else CatBoostClassifier)()
        model.load_model(str(model_file))
        if list(model.feature_names_) != columns:
            raise DataError("Model feature names conflict with metadata")
        if task_type == "classification" and metric and probability_columns:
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
        if task_type == "classification" and metric and probability_columns:
            probabilities, classes = bundle.predict_proba(x)
        else:
            predictions = bundle.predict(x).reshape(-1)
            classes = bundle.classes
        source = "saved_real_model_" + algorithm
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
            threads=args.threads, target=args.target, task_type=args.task_type)
    except (DataError, ValueError, OSError) as exc:
        parser.exit(1, f"Prediction failed: {type(exc).__name__}: {exc}\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
