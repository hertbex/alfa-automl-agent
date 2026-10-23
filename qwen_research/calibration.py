"""Threshold calibration that directly maximizes the reported metric.

Uncalibrated multiclass boosting picks argmax probabilities, which silently
sacrifices rare classes under Macro F1: their recall collapses even when the
model ranks them correctly. This module fits per-class probability
multipliers on out-of-sample predictions (the development validation fold or
OOF matrix) by coordinate descent, then applies them wherever labels are
produced. Calibration can only improve the fitted score by construction; it
never touches probability metrics (ROC-AUC/LogLoss) or regression.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


def calibrated_argmax(probabilities: np.ndarray, classes: Sequence[str],
                      multipliers: np.ndarray) -> np.ndarray:
    adjusted = np.asarray(probabilities, dtype="float64") * np.asarray(multipliers)
    positions = adjusted.argmax(axis=1)
    return np.asarray([str(classes[position]) for position in positions])


def optimize_class_multipliers(probabilities: np.ndarray, truth: Sequence[str],
                               classes: Sequence[str], *, cycles: int = 3,
                               grid: Optional[Sequence[float]] = None
                               ) -> Tuple[np.ndarray, float, float]:
    """Coordinate descent over per-class multipliers maximizing Macro F1.

    `probabilities` must be out-of-sample for `truth` (validation fold or
    OOF). Returns (multipliers, calibrated_f1, baseline_f1); multipliers
    start at one and only change when they improve the metric.
    """
    from sklearn.metrics import f1_score

    matrix = np.asarray(probabilities, dtype="float64")
    labels = np.asarray([str(value) for value in truth])
    order = [str(value) for value in classes]
    if matrix.ndim != 2 or matrix.shape[1] != len(order) or len(labels) != len(matrix):
        raise ValueError("Probability matrix must align with classes and truth")

    def score(multipliers: np.ndarray) -> float:
        adjusted = matrix * multipliers
        predictions = np.asarray([order[index] for index in adjusted.argmax(axis=1)])
        return float(f1_score(labels, predictions, labels=order, average="macro",
                              zero_division=0))

    multipliers = np.ones(len(order), dtype="float64")
    baseline = score(multipliers)
    best = baseline
    steps = tuple(grid) if grid is not None else (
        0.25, 0.4, 0.6, 0.8, 0.9, 1.1, 1.25, 1.5, 1.8, 2.2, 2.8)
    for _ in range(max(1, cycles)):
        improved = False
        for index in range(len(order)):
            current = multipliers[index]
            for step in steps:
                candidate = multipliers.copy()
                candidate[index] = current * step
                if candidate[index] < 0.05 or candidate[index] > 20.0:
                    continue
                value = score(candidate)
                if value > best + 1e-9:
                    multipliers, best = candidate, value
                    improved = True
        if not improved:
            break
    return multipliers, best, baseline
