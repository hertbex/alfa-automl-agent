"""Unified metric registry: the single scoring path for every module.

Every experiment, diagnostic and ensemble comparison computes its metric here.
A metric name not present in the registry is always an explicit error; callers
never silently substitute another metric. Probability-based metrics (ROC-AUC,
LogLoss) receive class-probability matrices aligned to the supplied class order,
never final class labels. Registration via register_metric() extends the
registry for metrics that are not built in.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Dict, Sequence

import numpy as np


class MetricError(ValueError):
    """Undefined metric, invalid predictions or a registration conflict."""


@dataclass(frozen=True)
class MetricSpec:
    name: str
    task_type: str  # "regression" or "classification"
    direction: str  # "minimize" or "maximize"
    requires_probabilities: bool  # predictions must be a class-probability matrix


METRICS: Dict[str, MetricSpec] = {}
FUNCTIONS: Dict[str, Callable] = {}


def register_metric(name, task_type, direction, function, *, requires_probabilities=False,
                    override=False):
    """Register a metric implementation; built-ins cannot be silently replaced."""
    if (not isinstance(name, str) or not name.strip()
            or task_type not in ("regression", "classification")
            or direction not in ("minimize", "maximize") or not callable(function)):
        raise MetricError("Invalid metric registration")
    if name in METRICS and not override:
        raise MetricError(f"Metric {name!r} is already registered; use override=True")
    METRICS[name] = MetricSpec(name.strip(), task_type, direction, bool(requires_probabilities))
    FUNCTIONS[name.strip()] = function


def metric_spec(name) -> MetricSpec:
    if name not in METRICS:
        raise MetricError("Unsupported metric: " + str(name) + "; supported: "
                          + ", ".join(sorted(METRICS)))
    return METRICS[name]


def metric_direction(name) -> str:
    return metric_spec(name).direction


def metric_task_type(name) -> str:
    return metric_spec(name).task_type


def metric_requires_probabilities(name) -> bool:
    return metric_spec(name).requires_probabilities


def improved(score, champion, name, *, min_improvement=0.0) -> bool:
    """Compare a candidate score against the champion honoring the metric direction."""
    spec = metric_spec(name)
    if champion is None:
        return True
    gain = (champion - score if spec.direction == "minimize" else score - champion)
    return bool(gain > min_improvement)


# ---------------------------------------------------------------------------
# Input validation helpers. Invalid predictions fail loudly with MetricError;
# no caller ever receives a silently clipped or substituted score.
# ---------------------------------------------------------------------------

def _numeric(values, label):
    array = np.asarray(values, dtype="float64").reshape(-1)
    if not len(array):
        raise MetricError(f"{label} is empty")
    if not np.isfinite(array).all():
        raise MetricError(f"{label} contains NaN or infinite values")
    return array


def _label_array(values):
    return np.asarray([str(value) for value in np.asarray(values).reshape(-1)])


def _probability_matrix(prediction, rows, classes):
    matrix = np.asarray(prediction, dtype="float64")
    if matrix.ndim != 2 or matrix.shape != (rows, len(classes)):
        raise MetricError("Probability predictions must be an (n_rows, n_classes) matrix "
                          "aligned to the supplied class order")
    if not np.isfinite(matrix).all():
        raise MetricError("Probability predictions contain NaN or infinite values")
    if float(matrix.min()) < 0.0 or float(matrix.max()) > 1.0:
        raise MetricError("Probability predictions must lie within [0, 1]")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6):
        raise MetricError("Probability rows must sum to 1")
    return matrix


def _class_order(classes, labels):
    if classes is None:
        return sorted(set(labels.tolist()))
    order = [str(value) for value in classes]
    if len(order) < 2 or len(set(order)) != len(order):
        raise MetricError("Classification needs at least two unique classes")
    return order


# ---------------------------------------------------------------------------
# Built-in implementations. Signature: (y, prediction, classes) -> float.
# ---------------------------------------------------------------------------

def _rmse(y, prediction, _classes):
    from sklearn.metrics import mean_squared_error
    return float(math.sqrt(mean_squared_error(y, prediction)))


def _mae(y, prediction, _classes):
    from sklearn.metrics import mean_absolute_error
    return float(mean_absolute_error(y, prediction))


def _r2(y, prediction, _classes):
    from sklearn.metrics import r2_score
    return float(r2_score(y, prediction))


def _f1(average):
    def scorer(labels, prediction_labels, classes):
        from sklearn.metrics import f1_score
        return float(f1_score(labels, prediction_labels, labels=classes, average=average,
                              zero_division=0))
    return scorer


def _accuracy(labels, prediction_labels, _classes):
    from sklearn.metrics import accuracy_score
    return float(accuracy_score(labels, prediction_labels))


def _roc_auc(labels, matrix, classes):
    if len(classes) < 2:
        raise MetricError("ROC-AUC needs at least two classes")
    from sklearn.metrics import roc_auc_score
    present = set(np.unique(labels).tolist())
    if len(present) < 2:
        raise MetricError("ROC-AUC is undefined when the evaluation rows contain a single class")
    if len(classes) == 2:
        # The probability column of the lexicographically second class is the
        # positive-class score; this matches the published submission format.
        return float(roc_auc_score((labels == classes[1]).astype(int), matrix[:, 1]))
    # Macro one-versus-rest over the classes present in these rows; a class that
    # is absent from a fold has no defined AUC and is excluded from the average.
    scores = [float(roc_auc_score((labels == value).astype(int), matrix[:, index]))
              for index, value in enumerate(classes) if value in present]
    if not scores:
        raise MetricError("ROC-AUC is undefined: no present class has a valid score")
    return float(sum(scores) / len(scores))


def _log_loss(labels, matrix, classes):
    from sklearn.metrics import log_loss
    # sklearn re-encodes the labels argument in sorted order; encode explicitly
    # so probability columns keep the supplied class order.
    index = {value: position for position, value in enumerate(classes)}
    encoded = np.asarray([index[str(value)] for value in labels])
    return float(log_loss(encoded, matrix, labels=list(range(len(classes)))))


register_metric("RMSE", "regression", "minimize", _rmse)
register_metric("MAE", "regression", "minimize", _mae)
register_metric("R2", "regression", "maximize", _r2)
register_metric("Macro F1", "classification", "maximize", _f1("macro"))
register_metric("Weighted F1", "classification", "maximize", _f1("weighted"))
register_metric("Accuracy", "classification", "maximize", _accuracy)
register_metric("ROC-AUC", "classification", "maximize", _roc_auc, requires_probabilities=True)
register_metric("LogLoss", "classification", "minimize", _log_loss, requires_probabilities=True)


def compute_metric(name, y_true, prediction, *, classes=None) -> float:
    """The only supported way to score predictions anywhere in this project."""
    spec = metric_spec(name)
    try:
        if spec.task_type == "regression":
            y = _numeric(y_true, "Regression target")
            p = _numeric(prediction, "Regression predictions")
            if len(y) != len(p):
                raise MetricError("Target and prediction lengths differ")
            value = FUNCTIONS[name](y, p, None)
        else:
            labels = _label_array(y_true)
            if not len(labels):
                raise MetricError("Classification target is empty")
            order = _class_order(classes, labels)
            if spec.requires_probabilities:
                matrix = _probability_matrix(prediction, len(labels), order)
                value = FUNCTIONS[name](labels, matrix, order)
            else:
                predicted = _label_array(prediction)
                if len(predicted) != len(labels):
                    raise MetricError("Target and prediction lengths differ")
                value = FUNCTIONS[name](labels, predicted, order)
    except MetricError:
        raise
    except (ValueError, TypeError) as exc:
        raise MetricError(f"Metric {name} failed on the supplied predictions: {exc}") from None
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise MetricError(f"Metric {name} returned a non-finite value")
    return float(value)


def per_class_f1(y_true, predicted_labels, classes) -> Dict[str, float]:
    """Diagnostic helper; the target metric always goes through compute_metric."""
    labels = _label_array(y_true)
    predicted = _label_array(predicted_labels)
    if len(predicted) != len(labels):
        raise MetricError("Target and prediction lengths differ")
    from sklearn.metrics import f1_score
    order = _class_order(classes, labels)
    values = f1_score(labels, predicted, labels=order, average=None, zero_division=0)
    return {label: float(value) for label, value in zip(order, values)}


def align_probability_matrix(matrix, source_classes, target_classes):
    """Reorder probability columns from the model's class order to the task order."""
    source = [str(value) for value in source_classes]
    target = [str(value) for value in target_classes]
    if len(set(source)) != len(source) or len(set(target)) != len(target):
        raise MetricError("Class lists must be unique")
    if source == target:
        return matrix
    array = np.asarray(matrix, dtype="float64")
    if array.ndim != 2 or array.shape[1] != len(source):
        raise MetricError("Probability matrix does not match its class list")
    if any(value not in source for value in target):
        raise MetricError("Model class list does not cover the task classes")
    return array[:, [source.index(value) for value in target]]


def final_prediction_values(name, classes, *, regression_values=None, probabilities=None):
    """Convert model outputs into the values written to a single submission column.

    Label metrics publish argmax labels; binary probability metrics publish the
    positive-class column (the lexicographically second class); regression
    publishes the numeric values after any inverse target transform. Multiclass
    probability metrics cannot be expressed in one column: use a template with
    one probability column per class (see output_contract) instead of argmax
    labels, which would silently change the meaning of the submission.
    """
    spec = metric_spec(name)
    if spec.task_type == "regression":
        if regression_values is None:
            raise MetricError("Regression submissions need numeric values")
        values = np.asarray(regression_values, dtype="float64").reshape(-1)
        if not np.isfinite(values).all():
            raise MetricError("Regression predictions contain NaN or infinite values")
        return values
    order = [str(value) for value in (() if classes is None else classes)]
    if len(order) < 2 or len(set(order)) != len(order):
        raise MetricError("Classification submissions need at least two unique classes")
    matrix = _probability_matrix(probabilities, int(np.asarray(probabilities).shape[0]), order)
    if spec.requires_probabilities:
        if len(order) != 2:
            raise MetricError(
                f"Metric {name} needs one probability column per class ({len(order)} classes); "
                "a single target column cannot hold a class-probability matrix")
        return matrix[:, 1].copy()
    return np.asarray([order[position] for position in matrix.argmax(axis=1)])


def output_format(name, class_count) -> Dict[str, str]:
    """Submission column format demanded by the metric.

    Returns {"kind": "number"|"label"|"probability", "note": str}. Probability
    metrics (ROC-AUC, LogLoss) always need probabilities in the submission:
    binary tasks publish the positive-class probability in a single column,
    multiclass tasks need one probability column per class as declared by the
    template (see output_contract). A single-column multiclass probability
    template is rejected instead of being replaced with argmax labels.
    """
    spec = metric_spec(name)
    if spec.task_type == "regression":
        return {"kind": "number", "note": ""}
    if not spec.requires_probabilities:
        return {"kind": "label", "note": ""}
    if class_count == 2:
        return {"kind": "probability",
                "note": "single column holds the positive-class probability "
                        + "(the lexicographically second class unless the template "
                        + "declares another positive class)"}
    return {"kind": "probability",
            "note": "the template must contain one probability column per class "
                    "(exact class names or prob_<class>); a single target column "
                    "cannot express multiclass probabilities"}


def output_contract(sample_columns, test_columns, target, task_type, metric,
                    classes=(), positive_class=None) -> Dict[str, object]:
    """Bind the submission template to the metric before any training starts.

    ID columns are template columns also present in test.csv; everything else
    is an output column. Label/numeric metrics must expose exactly the target
    column. Probability metrics either use one column per class (exact class
    names or prob_<class>) or, for binary tasks, a single column bound to an
    explicit positive class (or 0/1 labels). Anything ambiguous is an error:
    the meaning of the submission is never silently changed.
    """
    columns = [str(value) for value in sample_columns or ()]
    if len(columns) != len(set(columns)) or not columns:
        raise MetricError("Submission template columns must be unique and nonempty")
    known = {str(value) for value in test_columns or ()}
    ids = [column for column in columns if column in known and column != target]
    outputs = [column for column in columns if column not in ids]
    if not ids or not outputs:
        raise MetricError("Submission template needs explicit ID and prediction columns")
    spec = metric_spec(metric)
    if spec.task_type != task_type:
        raise MetricError(f"Metric {metric} does not belong to task type {task_type}")
    if not spec.requires_probabilities:
        if outputs != [target]:
            raise MetricError("Label/numeric template must have one target output column")
        return {"target": target, "id_columns": ids, "output_columns": outputs,
                "prediction_kind": "number" if task_type == "regression" else "label",
                "probability_columns": {}, "metric": metric}
    labels = sorted(str(value) for value in (() if classes is None else classes))
    if len(labels) < 2:
        raise MetricError("Probability output needs at least two training classes")
    mapping: Dict[str, str] = {}
    if len(outputs) == 1 and len(labels) == 2:
        positive = (str(positive_class) if positive_class is not None
                    else ("1" if labels == ["0", "1"] else None))
        if positive not in labels:
            raise MetricError("Single probability column needs an explicit positive class "
                              "(or 0/1 labels)")
        mapping[outputs[0]] = positive
    else:
        # No guessing of p0/p1 indices: exact label names or prob_<label> only.
        for column in outputs:
            label = column if column in labels else column.removeprefix("prob_")
            if label not in labels or label in mapping.values():
                raise MetricError("Probability columns must identify classes unambiguously")
            mapping[column] = label
        if set(mapping.values()) != set(labels):
            raise MetricError("Probability template must contain every class")
    return {"target": target, "id_columns": ids, "output_columns": outputs,
            "prediction_kind": "probability", "probability_columns": mapping,
            "metric": metric}


def fill_submission_columns(sample, contract, *, regression_values=None,
                            probabilities=None, classes=None):
    """Fill every template output column from model outputs per the contract.

    `probabilities` must be a matrix aligned to `classes` (the canonical sorted
    order used across the pipeline). Multiclass probability templates get one
    column per class; binary single-column templates get the declared positive
    class probability; label templates get argmax labels; regression gets the
    numeric values. Returns the filled sample.
    """
    if not isinstance(contract, dict):
        raise MetricError("A validated output contract is required to fill a submission")
    outputs = [str(value) for value in contract.get("output_columns") or ()]
    kind = str(contract.get("prediction_kind") or "")
    missing = [column for column in outputs if column not in sample.columns]
    if missing or not outputs:
        raise MetricError("Submission template is missing contract output columns")
    if kind == "number":
        if regression_values is None:
            raise MetricError("Regression submissions need numeric values")
        values = np.asarray(regression_values, dtype="float64").reshape(-1)
        if len(values) != len(sample):
            raise MetricError("Regression predictions do not match the template row count")
        if not np.isfinite(values).all():
            raise MetricError("Regression predictions contain NaN or infinite values")
        sample[outputs[0]] = values
        return sample
    order = [str(value) for value in (() if classes is None else classes)]
    if len(order) < 2 or len(set(order)) != len(order):
        raise MetricError("Classification submissions need at least two unique classes")
    mapping = {str(column): str(label)
               for column, label in (contract.get("probability_columns") or {}).items()}
    if kind == "probability":
        matrix = _probability_matrix(probabilities, int(np.asarray(probabilities).shape[0]), order)
        if not mapping or any(column not in outputs or label not in order
                              for column, label in mapping.items()):
            raise MetricError("Contract probability columns do not match the template classes")
        for column, label in mapping.items():
            sample[column] = matrix[:, order.index(label)].copy()
        return sample
    if kind == "label":
        if outputs != [contract.get("target")]:
            raise MetricError("Label template must have one target output column")
        # Labels only need argmax; rows may be rescaled (e.g. calibrated
        # per-class multipliers) without summing to one.
        matrix = np.asarray(probabilities, dtype="float64")
        if (matrix.ndim != 2 or matrix.shape != (len(sample), len(order))
                or not np.isfinite(matrix).all()):
            raise MetricError("Label predictions need a finite (rows, classes) matrix")
        sample[outputs[0]] = np.asarray(
            [order[position] for position in matrix.argmax(axis=1)])
        return sample
    raise MetricError(f"Unknown prediction kind {kind!r}")


def positive_class_from_text(text):
    """Extract an explicit positive class from a task description, or None."""
    if not isinstance(text, str):
        return None
    match = re.search(r"(?im)^\s*(?:positive_class|positive class|положительный класс)"
                      r"\s*[:=]\s*[`'\"]?([^`'\"\n]+)", text)
    return match.group(1).strip() if match else None


# ---------------------------------------------------------------------------
# Metric detection from a task description. The first metric named in the
# description is the primary one; supplementary mentions never override it.
# ---------------------------------------------------------------------------

_PATTERNS = (
    ("RMSE", re.compile(r"(?i)\brmse\b|root[\s-]mean[\s-]squared[\s-]*(error)?")),
    ("MAE", re.compile(r"(?i)\bmae\b|mean[\s-]absolute[\s-]*error")),
    ("R2", re.compile(r"(?i)\br2\b|\br²\b|\br\^2\b|r[\s-]squared|coefficient[\s-]of[\s-]determination")),
    ("Macro F1", re.compile(r"(?i)macro[\s-]?f1|average\s*=\s*['\"]macro")),
    ("Weighted F1", re.compile(r"(?i)weighted[\s-]?f1")),
    # "balanced accuracy" is a different, unsupported metric: it must keep
    # failing loudly instead of being read as plain accuracy.
    ("Accuracy", re.compile(r"(?i)(?<!balanced )\baccuracy\b")),
    ("ROC-AUC", re.compile(r"(?i)roc[\s_-]?auc|(?<![a-z0-9])auc(?![a-z0-9])")),
    ("LogLoss", re.compile(r"(?i)log[\s-]?loss|logarithmic[\s-]loss|cross[\s-]?entropy")),
)


def resolve_metric_from_text(text) -> Dict[str, str]:
    """Return {"metric", "task_type"} for a task description, or raise MetricError.

    Only the description section before an output-format heading is scanned so
    that supplementary metric mentions in the submission spec do not distract.
    An explicitly marked primary metric ("основная метрика" / "primary metric")
    takes precedence; otherwise text after "дополнительно" / "supplementary" is
    ignored, and within the remaining source the earliest named metric wins.
    """
    if not isinstance(text, str) or not text.strip():
        raise MetricError("Task description is empty; the metric cannot be detected")
    section = re.split(r"(?im)^##\s+(?:формат|output)", text)[0]
    primary = re.findall(r"(?im)^.*(?:основная\s+метрика|primary\s+metric)[^\n]*$", section)
    if primary:
        source = "\n".join(primary)
    else:
        source = re.split(r"(?i)дополнительно|supplementary", section)[0]
    # A negative lookbehind for one literal space misses repeated spaces,
    # tabs and hyphens. Mask the unsupported compound before token matching.
    source = re.sub(r"(?i)\bbalanced[\s_-]+accuracy\b", "unsupported_balanced_metric", source)
    found = []
    for name, pattern in _PATTERNS:
        match = pattern.search(source)
        if match:
            found.append((match.start(), name))
    if not found:
        raise MetricError("Task metric is unsupported or ambiguous; supported metrics: "
                          + ", ".join(sorted(METRICS)))
    found.sort()
    if len({name for position, name in found}) > 1 and found[0][0] == found[1][0]:
        raise MetricError("Task metric is ambiguous at the same description position")
    name = found[0][1]
    return {"metric": name, "task_type": METRICS[name].task_type}
