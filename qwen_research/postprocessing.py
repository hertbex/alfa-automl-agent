"""Label-policy and probability post-processing with frozen JSON policies.

Two strictly separated contracts (research_brief.md §4):

- ``predict_labels`` — the Macro F1 decision rule. Policies may shift the
  decision towards rare classes (tau logit adjustment, bounded bias, legacy
  per-class multipliers); they never touch stored probabilities.
- ``transform_probabilities`` — the normalized-probability contract for
  LogLoss/ROC-AUC. Temperature/BCTS rescale probabilities; label policies
  return the input unchanged (renormalized).

``fit_policy`` fits on out-of-sample selection rows only and returns a
JSON-serializable policy dict; nothing here reads production files, trains
models or touches the network. Deterministic given the inputs and seed.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EPSILON = 1e-12
POLICY_VERSION = 1
DEFAULT_TAU_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.75)
DEFAULT_TEMPERATURE_GRID = (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0)
DEFAULT_BIAS_GRID = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
LABEL_METHODS = ("noop", "tau", "bias", "legacy_multipliers", "f1_bias")
PROBABILITY_METHODS = ("noop", "temperature", "bcts")


def _classes_value(classes: Sequence[str]) -> List[str]:
    order = [str(value) for value in classes]
    if len(order) < 2 or len(set(order)) != len(order):
        raise ValueError("classes must contain at least two unique labels")
    return order


def _matrix(P: np.ndarray, order: List[str]) -> np.ndarray:
    matrix = np.asarray(P, dtype="float64")
    if matrix.ndim != 2 or matrix.shape[1] != len(order) or matrix.shape[0] == 0:
        raise ValueError("P must be a nonempty (rows, classes) matrix matching classes")
    if not np.isfinite(matrix).all():
        raise ValueError("P contains NaN or infinite values")
    return np.clip(matrix, EPSILON, 1.0)


def _normalized_rows(matrix: np.ndarray) -> np.ndarray:
    total = matrix.sum(axis=1, keepdims=True)
    return matrix / np.maximum(total, EPSILON)


def _labels_from_scores(scores: np.ndarray, order: List[str]) -> np.ndarray:
    positions = scores.argmax(axis=1)
    return np.asarray([order[position] for position in positions], dtype=object)


def _prior_value(source_prior: Optional[Sequence[float]], order: List[str],
                 labels: np.ndarray) -> np.ndarray:
    if source_prior is None:
        counts = np.asarray([(labels == name).sum() for name in order], dtype="float64")
        prior = np.maximum(counts, 1.0)
    else:
        prior = np.asarray(source_prior, dtype="float64")
        if prior.shape != (len(order),) or not np.isfinite(prior).all() or (prior <= 0).any():
            raise ValueError("source_prior must be positive and match classes")
    return prior / prior.sum()


def _macro_f1(truth: np.ndarray, prediction: np.ndarray, order: List[str]) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(truth, prediction, labels=order, average="macro",
                          zero_division=0))


def _stratified_folds(labels: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Deterministic stratified fold ids; every class appears where support allows."""
    rng = np.random.default_rng(seed)
    assignment = np.empty(len(labels), dtype="int64")
    for name in np.unique(labels):
        positions = np.flatnonzero(labels == name)
        shuffled = positions[rng.permutation(len(positions))]
        assignment[shuffled] = np.arange(len(shuffled)) % folds
    return assignment


def _log_matrix(matrix: np.ndarray) -> np.ndarray:
    return np.log(np.clip(matrix, EPSILON, 1.0))


def fit_policy(P_select: np.ndarray, y_select: Sequence, classes: Sequence[str],
               source_prior: Optional[Sequence[float]] = None, *,
               method: str = "tau", seed: int = 0,
               tau_grid: Sequence[float] = DEFAULT_TAU_GRID,
               bias_grid: Sequence[float] = DEFAULT_BIAS_GRID,
               temperature_grid: Sequence[float] = DEFAULT_TEMPERATURE_GRID,
               bias_bound: float = 1.0, bias_cycles: int = 3,
               folds: int = 5) -> Dict:
    """Fit a post-processing policy on out-of-sample selection rows.

    Returns a JSON-serializable dict; ``predict_labels`` and
    ``transform_probabilities`` are the only consumers. The selection rows
    must be out-of-sample for whatever produced ``P_select``; fitting here
    and reporting on the same rows would be a selection-screen, not an
    independent estimate (research_brief.md §5).
    """
    order = _classes_value(classes)
    matrix = _matrix(P_select, order)
    raw_labels = list(y_select)
    if len(raw_labels) != len(matrix):
        raise ValueError("y_select length must match P_select rows")
    present = np.asarray([value is not None and not (isinstance(value, float)
                          and math.isnan(value)) for value in raw_labels])
    labels_all = np.asarray([str(value) if value is not None and not
                             (isinstance(value, float) and math.isnan(value)) else ""
                             for value in raw_labels], dtype=object)
    known = present & np.isin(labels_all, order)
    if not np.isin(labels_all[present], order).all():
        unknown = sorted({str(value) for value in labels_all[present]
                          if value not in order})
        raise ValueError(f"y_select contains labels outside classes: {unknown[:5]}")
    truth = labels_all[known]
    select = matrix[known]
    prior = _prior_value(source_prior, order, truth)
    head = {"version": POLICY_VERSION, "method": str(method), "classes": order,
            "source_prior": [float(value) for value in prior],
            "fitted_on": "selection_rows", "n_select": int(len(truth)), "seed": int(seed)}
    if method == "noop":
        policy = dict(head, tau=0.0, delta=[0.0] * len(order),
                      selection_macro_f1=_macro_f1(
                          truth, _labels_from_scores(_log_matrix(select), order), order))
        return policy
    if method == "legacy_multipliers":
        from .calibration import optimize_class_multipliers
        multipliers, calibrated, baseline = optimize_class_multipliers(select, truth, order)
        policy = dict(head, multipliers=[float(value) for value in multipliers],
                      selection_macro_f1=calibrated, selection_macro_f1_raw=baseline)
        return policy
    if method == "tau":
        log_p = _log_matrix(select)
        log_pi = np.log(np.maximum(prior, EPSILON))
        best_tau, best_score = 0.0, -1.0
        for tau in tau_grid:
            if tau < 0:
                raise ValueError("tau must be nonnegative")
            score = _macro_f1(truth, _labels_from_scores(log_p - float(tau) * log_pi, order), order)
            if score > best_score + 1e-12:
                best_tau, best_score = float(tau), score
        policy = dict(head, tau=best_tau, selection_macro_f1=best_score,
                      selection_macro_f1_raw=_macro_f1(
                          truth, _labels_from_scores(log_p, order), order))
        return policy
    if method == "f1_bias":
        # Generalized legacy policy: score = log(P)/T + delta_c. Legacy
        # multipliers are the T=1, delta=log(m) special case; the finer
        # temperature/delta search around that seed can only improve the
        # selection metric. Every accepted step must improve Macro F1.
        from .calibration import optimize_class_multipliers
        multipliers, legacy_f1, raw_f1 = optimize_class_multipliers(select, truth, order)
        log_p = _log_matrix(select)
        delta = np.log(np.clip(multipliers, 1e-6, None))
        best_t, best_score, best_delta = 1.0, legacy_f1, delta.copy()
        for temperature in temperature_grid:
            scaled = log_p / float(temperature)
            local_delta = delta.copy()
            local_score = _macro_f1(truth, _labels_from_scores(
                scaled + local_delta, order), order)
            for _ in range(max(1, bias_cycles)):
                improved = False
                for index in range(len(order)):
                    for step in bias_grid:
                        trial = local_delta.copy()
                        trial[index] += float(step) * (1.0 if trial[index] >= 0 else -1.0)
                        value = _macro_f1(truth, _labels_from_scores(
                            scaled + trial, order), order)
                        if value > local_score + 1e-12:
                            local_delta, local_score = trial, value
                            improved = True
                if not improved:
                    break
            if local_score > best_score + 1e-12:
                best_t, best_score, best_delta = float(temperature), local_score, local_delta.copy()
        policy = dict(head, temperature=best_t,
                      delta=[float(value) for value in best_delta],
                      selection_macro_f1=best_score,
                      selection_macro_f1_legacy=legacy_f1, selection_macro_f1_raw=raw_f1)
        return policy
    if method == "bias":
        log_p = _log_matrix(select)
        log_pi = np.log(np.maximum(prior, EPSILON))
        best_tau, best_score = 0.0, -1.0
        for tau in tau_grid:
            score = _macro_f1(truth, _labels_from_scores(log_p - float(tau) * log_pi, order), order)
            if score > best_score + 1e-12:
                best_tau, best_score = float(tau), score
        # Bounded per-class additive corrections around the tau anchor.
        # Centered (a shared shift never changes argmax); every accepted step
        # must improve Macro F1, so the policy can only move away from tau.
        support = np.asarray([(truth == name).sum() for name in order], dtype="float64")
        rare_bound = bias_bound * np.clip(support / max(support.mean(), 1.0), 0.25, 1.0)
        delta = np.zeros(len(order), dtype="float64")
        base = log_p - best_tau * log_pi
        bound = np.minimum(bias_bound, rare_bound)
        for _ in range(max(1, bias_cycles)):
            improved = False
            for index in range(len(order)):
                for step in bias_grid:
                    candidate = delta.copy()
                    trial = float(np.clip(candidate[index] + step, -bound[index], bound[index]))
                    candidate[index] = trial
                    candidate = candidate - candidate.mean()
                    score = _macro_f1(truth, _labels_from_scores(base + candidate, order), order)
                    if score > best_score + 1e-12:
                        delta, best_score = candidate, score
                        improved = True
            if not improved:
                break
        policy = dict(head, tau=best_tau, delta=[float(value) for value in delta],
                      selection_macro_f1=best_score, bias_bound=float(bias_bound))
        policy["selection_macro_f1_tau_only"] = _macro_f1(
            truth, _labels_from_scores(log_p - best_tau * log_pi, order), order)
        return policy
    if method in ("temperature", "bcts"):
        truth_codes = np.asarray([order.index(name) for name in truth])
        log_p = _log_matrix(select)
        nll = lambda lp: float(-np.mean(
            lp[np.arange(len(truth_codes)), truth_codes]
            - _logsumexp(lp, axis=1)))
        best_t, best_nll = 1.0, nll(log_p)
        for temperature in temperature_grid:
            if temperature <= 0:
                raise ValueError("temperature must be positive")
            value = nll(log_p / float(temperature))
            if value < best_nll - 1e-12:
                best_t, best_nll = float(temperature), value
        shifted = log_p / best_t
        if method == "bcts":
            bias = np.zeros(len(order), dtype="float64")
            for _ in range(2):
                for index in range(len(order)):
                    for step in bias_grid:
                        trial = bias.copy()
                        trial[index] += step
                        value = nll(shifted + trial)
                        if value < best_nll - 1e-12:
                            bias, best_nll = trial, value
            shifted = shifted + bias
        else:
            bias = np.zeros(len(order), dtype="float64")
        policy = dict(head, temperature=best_t, bias=[float(value) for value in bias],
                      selection_nll=best_nll, selection_nll_raw=nll(log_p))
        return policy
    raise ValueError(f"Unknown post-processing method: {method!r}")


def _logsumexp(matrix: np.ndarray, axis: int) -> np.ndarray:
    top = matrix.max(axis=axis, keepdims=True)
    return (top + np.log(np.exp(matrix - top).sum(axis=axis, keepdims=True))).squeeze(axis)


def _policy_head(policy: Dict, classes: Sequence[str]) -> List[str]:
    if not isinstance(policy, dict):
        raise ValueError("policy must be a JSON dict")
    order = _classes_value(classes)
    if [str(value) for value in policy.get("classes", [])] != order:
        raise ValueError("policy class order does not match the provided classes")
    method = str(policy.get("method", "noop"))
    if method not in LABEL_METHODS and method not in PROBABILITY_METHODS:
        raise ValueError(f"Unknown policy method: {method!r}")
    return order


def predict_labels(P_raw: np.ndarray, classes: Sequence[str], policy: Dict) -> np.ndarray:
    """Decision-rule contract: labels from raw probabilities under the policy."""
    order = _policy_head(policy, classes)
    matrix = _matrix(P_raw, order)
    method = str(policy.get("method", "noop"))
    log_p = _log_matrix(matrix)
    if method in ("noop", "temperature", "bcts"):
        return _labels_from_scores(log_p, order)
    prior = np.asarray(policy.get("source_prior", []), dtype="float64")
    if method == "f1_bias":
        temperature = float(policy.get("temperature", 1.0))
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("policy temperature must be positive")
        delta = np.asarray(policy.get("delta", []), dtype="float64")
        if delta.shape != (len(order),) or not np.isfinite(delta).all():
            raise ValueError("policy delta must be finite and match classes")
        return _labels_from_scores(log_p / temperature + delta, order)
    if prior.shape != (len(order),) or not np.isfinite(prior).all() or (prior <= 0).any():
        raise ValueError("policy source_prior must be positive and match classes")
    log_pi = np.log(prior)
    if method == "legacy_multipliers":
        multipliers = np.asarray(policy.get("multipliers", []), dtype="float64")
        if multipliers.shape != (len(order),) or not np.isfinite(multipliers).all() \
                or (multipliers <= 0).any():
            raise ValueError("policy multipliers must be positive and match classes")
        return _labels_from_scores(log_p + np.log(multipliers), order)
    tau = float(policy.get("tau", 0.0))
    scores = log_p - tau * log_pi
    if method == "bias":
        delta = np.asarray(policy.get("delta", []), dtype="float64")
        if delta.shape != (len(order),) or not np.isfinite(delta).all():
            raise ValueError("policy delta must be finite and match classes")
        scores = scores + delta
    return _labels_from_scores(scores, order)


def transform_probabilities(P_raw: np.ndarray, classes: Sequence[str],
                            policy: Dict) -> np.ndarray:
    """Normalized-probability contract for LogLoss/ROC-AUC.

    Label policies (tau/bias/legacy multipliers) are decision rules, not
    probability models: they return the input rows unchanged (renormalized,
    epsilon-guarded). Temperature/BCTS genuinely rescale the probabilities.
    """
    order = _policy_head(policy, classes)
    matrix = _matrix(P_raw, order)
    method = str(policy.get("method", "noop"))
    if method in ("noop", "tau", "bias", "legacy_multipliers", "f1_bias"):
        return _normalized_rows(matrix)
    temperature = float(policy.get("temperature", 1.0))
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("policy temperature must be positive")
    shifted = _log_matrix(matrix) / temperature
    if method == "bcts":
        bias = np.asarray(policy.get("bias", []), dtype="float64")
        if bias.shape != (len(order),) or not np.isfinite(bias).all():
            raise ValueError("policy bias must be finite and match classes")
        shifted = shifted + bias
    return _normalized_rows(np.exp(shifted - _logsumexp(shifted, axis=1)[:, None]))


def per_class_report(truth: Sequence, prediction: np.ndarray,
                     classes: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Per-class precision/recall/F1/support under the canonical class order."""
    order = _classes_value(classes)
    truth_values = np.asarray([str(value) for value in truth], dtype=object)
    prediction_values = np.asarray([str(value) for value in prediction], dtype=object)
    if len(truth_values) != len(prediction_values):
        raise ValueError("truth and prediction lengths differ")
    report: Dict[str, Dict[str, float]] = {}
    for name in order:
        actual = truth_values == name
        predicted = prediction_values == name
        support = int(actual.sum())
        predicted_positive = int(predicted.sum())
        true_positive = int((actual & predicted).sum())
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall > 0 else 0.0)
        report[name] = {"precision": round(precision, 6), "recall": round(recall, 6),
                        "f1": round(f1, 6), "support": support}
    return report


def confusion_matrix(truth: Sequence, prediction: np.ndarray,
                     classes: Sequence[str]) -> Dict[str, Dict[str, int]]:
    """Confusion counts: matrix[true][predicted] under the canonical order."""
    order = _classes_value(classes)
    truth_values = np.asarray([str(value) for value in truth], dtype=object)
    prediction_values = np.asarray([str(value) for value in prediction], dtype=object)
    return {true_name: {predicted_name: int(((truth_values == true_name)
            & (prediction_values == predicted_name)).sum()) for predicted_name in order}
            for true_name in order}
