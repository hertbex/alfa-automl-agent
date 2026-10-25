"""Bounded final blending of accepted champions on the fixed OOF folds.

Reads the OOF/test artifacts saved by the runner for improving experiments,
builds a small bounded set of weighted averages, evaluates every candidate on
the same fixed OOF rows with the task metric, and republishes submission.csv
only when the ensemble demonstrably beats the best single model on those rows.
No training happens here; every failure degrades to keeping the current
submission. OOF and test predictions are combined separately, never mixed.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .contracts import ExperimentResult, ExperimentSpec, Hypothesis, TaskSpec
from .metrics import (MetricError, compute_metric, fill_submission_columns,
                      improved as metric_improved, metric_requires_probabilities, metric_spec)
from .submission import SubmissionPublisher

MAX_BLEND_MEMBERS = 4
MAX_CANDIDATES = 8
MIN_IMPROVEMENT = 1e-9
MAX_CORRELATION = 0.999


class BlendError(ValueError):
    pass


class _Candidate:
    __slots__ = ("experiment_id", "title", "score", "rows", "oof", "test", "classes", "kind",
                 "oof_score")

    def __init__(self, experiment_id, title, score, rows, oof, test, classes, kind):
        self.experiment_id = experiment_id
        self.title = title
        self.score = score
        self.rows = rows
        self.oof = oof
        self.test = test
        self.classes = classes
        self.kind = kind

    def labels(self):
        if self.kind != "probabilities":
            raise BlendError("Labels need a probability matrix")
        return np.asarray([self.classes[position] for position in self.oof.argmax(axis=1)])

    def test_labels(self):
        if self.kind != "probabilities":
            raise BlendError("Labels need a probability matrix")
        return np.asarray([self.classes[position] for position in self.test.argmax(axis=1)])


def _load_candidate(publication: Dict, task: TaskSpec) -> Tuple[Optional[_Candidate], str]:
    artifacts = publication.get("artifacts") or {}
    oof_path, test_path = artifacts.get("oof"), artifacts.get("oof_test")
    if not oof_path or not test_path:
        return None, "no OOF artifacts"
    try:
        with np.load(oof_path, allow_pickle=False) as data:
            rows = np.asarray(data["rows"], dtype=int)
            oof = np.asarray(data["prediction"], dtype="float64")
            kind = str(data["kind"][0])
            classes = [str(value) for value in data["classes"].tolist()]
            fold_ids_shape = tuple(np.asarray(data["fold_ids"]).shape)
        with np.load(test_path, allow_pickle=False) as data:
            test = np.asarray(data["prediction"], dtype="float64")
            if str(data["kind"][0]) != kind or [str(v) for v in data["classes"].tolist()] != classes:
                return None, "OOF and test artifacts disagree"
    except (OSError, ValueError, KeyError) as exc:
        return None, f"unreadable OOF artifacts: {type(exc).__name__}"
    expected_kind = "values" if task.task_type == "regression" else "probabilities"
    if kind != expected_kind:
        return None, "artifact kind does not match the task type"
    width = oof.shape[1] if oof.ndim == 2 else None
    if (oof.ndim not in (1, 2) or len(rows) != len(oof)
            or (kind == "probabilities" and (width is None or width != len(classes) or width < 2))
            or test.shape != ((len(test),) if kind == "values" else (len(test), width))):
        return None, "OOF shapes are inconsistent"
    if len(set(rows.tolist())) != len(rows):
        return None, "OOF rows are not unique"
    return _Candidate(str(publication.get("experiment_id")), str(publication.get("title", "")),
                      publication.get("score"), rows, oof, test, classes, kind), ""


def _combine(members: List[_Candidate], weights, attribute):
    stack = np.stack([np.asarray(getattr(member, attribute), dtype="float64") * weight
                      for member, weight in zip(members, weights)], axis=0)
    return stack.sum(axis=0)


def _uniform_score(members: List[_Candidate], truth, metric: str, *, test=False) -> float:
    needs_probabilities = metric_requires_probabilities(metric)
    attribute = "test" if test else "oof"
    combined = _combine(members, [1.0 / len(members)] * len(members), attribute)
    classes = members[0].classes
    if members[0].kind == "probabilities" and not needs_probabilities:
        prediction = np.asarray([classes[position] for position in combined.argmax(axis=1)])
    else:
        prediction = combined
    return compute_metric(metric, truth, prediction, classes=classes)


def _diverse_order(candidates: List[_Candidate]) -> List[_Candidate]:
    chosen = [candidates[0]]
    baseline = np.asarray(candidates[0].oof, dtype="float64").reshape(-1)
    for candidate in candidates[1:]:
        if len(chosen) >= MAX_BLEND_MEMBERS:
            break
        vector = np.asarray(candidate.oof, dtype="float64").reshape(-1)
        if vector.std() == 0 or baseline.std() == 0:
            continue
        correlation = float(np.corrcoef(baseline, vector)[0, 1])
        if not np.isfinite(correlation) or abs(correlation) > MAX_CORRELATION:
            continue
        chosen.append(candidate)
    return chosen


def _contract_for_publication(publisher: SubmissionPublisher, task: TaskSpec,
                              contract: Optional[Dict], classes: List[str]) -> Dict:
    """Use the validated contract or rebuild an equivalent one from the schema.

    The schema already froze the template columns and their rules; the rebuild
    only reattaches class labels to probability columns so the blended matrix
    lands in the right columns for multiclass probability templates.
    """
    if contract is not None:
        return contract
    schema = publisher.schema
    outputs = [column for column, _ in schema.rules]
    kinds = {rule.kind for _, rule in schema.rules}
    if len(kinds) != 1:
        raise BlendError("Submission schema mixes prediction kinds")
    kind = kinds.pop()
    mapping: Dict[str, str] = {}
    if kind == "probability":
        labels = sorted(str(value) for value in classes)
        if len(outputs) == 1 and len(labels) == 2:
            mapping[outputs[0]] = labels[1]
        else:
            for column in outputs:
                label = column if column in labels else column.removeprefix("prob_")
                if label not in labels or label in mapping.values():
                    raise BlendError("Probability columns must identify classes unambiguously")
                mapping[column] = label
            if set(mapping.values()) != set(labels):
                raise BlendError("Probability template must contain every class")
    return {"target": task.target, "id_columns": list(schema.id_columns),
            "output_columns": outputs, "prediction_kind": kind,
            "probability_columns": mapping}


def blend_published_experiments(task: TaskSpec, publisher: SubmissionPublisher,
                                publications: List[Dict], *, y,
                                contract: Optional[Dict] = None) -> Optional[Dict]:
    """Evaluate bounded ensembles on the fixed OOF rows; republish only on real gains.

    `y` is the full training target series indexed by absolute row number. The
    published submission changes only when an ensemble beats the best single
    candidate under the task metric; otherwise the current file stays untouched.
    """
    spec = metric_spec(task.metric)
    skipped: List[Dict] = []
    candidates: List[_Candidate] = []
    for publication in publications:
        candidate, reason = _load_candidate(publication, task)
        if candidate is None:
            skipped.append({"experiment_id": str(publication.get("experiment_id")),
                            "reason": reason})
            continue
        candidates.append(candidate)
    if len(candidates) < 2:
        return {"status": "skipped", "reason": "fewer than two usable OOF candidates",
                "skipped": skipped}
    rows = candidates[0].rows
    if any(not np.array_equal(candidate.rows, rows) for candidate in candidates[1:]):
        return {"status": "skipped", "reason": "candidates use different OOF rows",
                "skipped": skipped}
    classes = candidates[0].classes
    if any(candidate.classes != classes for candidate in candidates[1:]):
        return {"status": "skipped", "reason": "candidates disagree on the class order",
                "skipped": skipped}
    reverse = spec.direction == "maximize"
    ranked = sorted(candidates, key=lambda candidate: candidate.score, reverse=reverse)
    top = [candidate for candidate in ranked
           if candidate.score is not None][:MAX_CANDIDATES][:MAX_BLEND_MEMBERS]
    truth = y.iloc[rows]
    truth = truth.astype(str) if task.task_type == "classification" else truth.astype("float64")
    for candidate in top:
        if task.task_type == "classification":
            prediction = (candidate.oof if metric_requires_probabilities(task.metric)
                          else candidate.labels())
        else:
            prediction = candidate.oof
        candidate.oof_score = compute_metric(task.metric, truth, prediction, classes=classes)
    best_single = (max if spec.direction == "maximize" else min)(
        top, key=lambda candidate: candidate.oof_score)
    best_single_score = best_single.oof_score
    pool = _diverse_order(top)
    pool = [best_single] + [candidate for candidate in pool if candidate is not best_single]
    members = [best_single]
    current_score = best_single_score
    while len(members) < MAX_BLEND_MEMBERS:
        best_addition, best_addition_score = None, None
        for candidate in pool:
            if candidate in members:
                continue
            score = _uniform_score(members + [candidate], truth, task.metric)
            if metric_improved(score, current_score, task.metric, min_improvement=MIN_IMPROVEMENT):
                best_addition, best_addition_score = candidate, score
        if best_addition is None:
            break
        members.append(best_addition)
        current_score = best_addition_score
    if len(members) > 1:
        ordered_scores = [member.score for member in members]
        if spec.direction == "minimize":
            weights = [1.0 / max(value, 1e-12) for value in ordered_scores]
        else:
            weights = [max(value, 1e-12) for value in ordered_scores]
        total = sum(weights)
        weights = [value / total for value in weights]
        combined = _combine(members, weights, "oof")
        if members[0].kind == "probabilities" and not metric_requires_probabilities(task.metric):
            prediction = np.asarray([classes[position] for position in combined.argmax(axis=1)])
        else:
            prediction = combined
        weighted_score = compute_metric(task.metric, truth, prediction, classes=classes)
        if not metric_improved(weighted_score, current_score, task.metric,
                               min_improvement=MIN_IMPROVEMENT):
            weights = [1.0 / len(members)] * len(members)
        else:
            current_score = weighted_score
    else:
        weights = [1.0]
    if not metric_improved(current_score, best_single_score, task.metric,
                           min_improvement=MIN_IMPROVEMENT):
        return {"status": "single_model_kept", "members": [member.experiment_id for member in members],
                "ensemble_oof_score": current_score, "single_oof_score": best_single_score,
                "skipped": skipped}
    combined_test = _combine(members, weights, "test")
    calibration = None
    if task.task_type == "classification" and task.metric == "Macro F1":
        # Fit per-class multipliers on the blended OOF matrix and apply them
        # to the blended test matrix before labels are produced. Metric guard:
        # the multipliers are selected by Macro F1, so this never runs under
        # Weighted F1/Accuracy (plain argmax labels) or probability metrics
        # (raw probabilities must reach the submission untouched).
        from .calibration import optimize_class_multipliers
        combined_oof = _combine(members, weights, "oof")
        multipliers, calibrated_f1, baseline_f1 = optimize_class_multipliers(
            combined_oof, truth, classes)
        if calibrated_f1 > baseline_f1 + 1e-9:
            combined_test = combined_test * multipliers
            calibration = {"macro_f1_raw": round(float(baseline_f1), 6),
                           "macro_f1_calibrated": round(float(calibrated_f1), 6),
                           "multipliers": {str(label): round(float(value), 4)
                                           for label, value in zip(classes, multipliers)}}
    import pandas as pd
    sample = pd.read_csv(publisher.schema.sample_path, dtype=str, keep_default_na=False)
    fill_contract = _contract_for_publication(publisher, task, contract, classes)
    if task.task_type == "regression":
        fill_submission_columns(sample, fill_contract, regression_values=combined_test)
    else:
        fill_submission_columns(sample, fill_contract, probabilities=combined_test,
                                classes=classes)
    blend_directory = publisher.artifacts_root / "blend"
    blend_directory.mkdir(parents=True, exist_ok=True)
    candidate_csv = blend_directory / "candidate.csv"
    sample.to_csv(candidate_csv, index=False)
    experiment = ExperimentSpec("blend", Hypothesis(
        "OOF-блендинг лучших экспериментов",
        f"{len(members)} экспериментов имеют OOF-артефакты на одних фолдах",
        "Взвешенное усреднение предсказаний снижает ошибку относительно лучшей одиночной модели",
        "blend", {}, f"OOF-метрика {current_score} против {best_single_score} у одиночной модели"))
    result = ExperimentResult("blend", "succeeded", task.metric, task.validation_id,
        score=current_score, duration_s=0.0,
        diagnostics={"members": [member.experiment_id for member in members],
                     "weights": [float(value) for value in weights],
                     "single_oof_score": best_single_score,
                     "rows": int(len(rows)), "metric": task.metric},
        artifacts={"submission": str(candidate_csv.resolve())})
    publisher(experiment, result)
    return {"status": "ensemble_published", "experiment_id": "blend",
            "members": [member.experiment_id for member in members],
            "weights": [float(value) for value in weights],
            "ensemble_oof_score": current_score, "single_oof_score": best_single_score,
            "calibration": calibration,
            "skipped": skipped}
