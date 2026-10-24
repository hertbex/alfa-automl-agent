"""Recovered organizer score formula: estimate the platform score from metrics.

Formula family (hypothesis H1, see ANALYSIS.md):

    raw = Wr * (B - RMSE) / B  +  Wf * (F1 - BF) / (1 - BF)

    raw       platform score out of 10000 (REPORT.md quotes raw/100 as "%")
    B         organizer baseline RMSE
    BF        organizer baseline Macro F1
    Wr, Wf    per-task weights (central scenario: 5000 each)

The platform evaluates a hidden test split, so dev metrics do not reproduce
the published scores directly. Parameters default to the central scenario of
ANALYSIS.md (B=44.0688, BF=0.55, equal weights), which reproduces the three
known platform points on plausible implied test metrics. Pass your own
parameters via arguments or keyword arguments.

Offline, no network access, no secrets.
"""
from __future__ import annotations

import argparse
import json
import sys

DEFAULT_B = 44.0688
DEFAULT_BF = 0.55
DEFAULT_W = 5000.0


def platform_score(rmse: float, f1: float, *, baseline_rmse: float = DEFAULT_B,
                   baseline_f1: float = DEFAULT_BF,
                   weight_regression: float = DEFAULT_W,
                   weight_classification: float = DEFAULT_W) -> float:
    """Platform score estimate in raw points (out of 10000)."""
    _validate(rmse, f1, baseline_rmse, baseline_f1)
    s1 = weight_regression * (baseline_rmse - rmse) / baseline_rmse
    s2 = weight_classification * (f1 - baseline_f1) / (1.0 - baseline_f1)
    return s1 + s2


def rmse_needed(target_raw: float, f1: float, *, baseline_rmse: float = DEFAULT_B,
                baseline_f1: float = DEFAULT_BF, weight_regression: float = DEFAULT_W,
                weight_classification: float = DEFAULT_W) -> float:
    """RMSE that reaches `target_raw` while Macro F1 stays at `f1`."""
    s2 = weight_classification * (f1 - baseline_f1) / (1.0 - baseline_f1)
    s1 = target_raw - s2
    return baseline_rmse * (1.0 - s1 / weight_regression)


def f1_needed(target_raw: float, rmse: float, *, baseline_rmse: float = DEFAULT_B,
              baseline_f1: float = DEFAULT_BF, weight_regression: float = DEFAULT_W,
              weight_classification: float = DEFAULT_W) -> float:
    """Macro F1 that reaches `target_raw` while RMSE stays at `rmse`."""
    s1 = weight_regression * (baseline_rmse - rmse) / baseline_rmse
    s2 = target_raw - s1
    return baseline_f1 + s2 * (1.0 - baseline_f1) / weight_classification


def marginal(rmse: float, f1: float, new_rmse: float | None = None,
             new_f1: float | None = None, **params) -> float:
    """Score change of one metric improvement holding the other fixed."""
    return platform_score(new_rmse if new_rmse is not None else rmse,
                          new_f1 if new_f1 is not None else f1, **params) \
        - platform_score(rmse, f1, **params)


def _validate(rmse, f1, baseline_rmse, baseline_f1) -> None:
    if not 0.0 < f1 <= 1.0:
        raise ValueError(f"Macro F1 must be in (0, 1], got {f1}")
    if rmse <= 0:
        raise ValueError(f"RMSE must be positive, got {rmse}")
    if baseline_rmse <= 0:
        raise ValueError("baseline RMSE must be positive")
    if not 0.0 <= baseline_f1 < 1.0:
        raise ValueError("baseline Macro F1 must be in [0, 1)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rmse", type=float, help="regression RMSE (test estimate)")
    parser.add_argument("--f1", type=float, help="classification Macro F1 (test estimate)")
    parser.add_argument("--baseline-rmse", type=float, default=DEFAULT_B)
    parser.add_argument("--baseline-f1", type=float, default=DEFAULT_BF)
    parser.add_argument("--weight-regression", type=float, default=DEFAULT_W)
    parser.add_argument("--weight-classification", type=float, default=DEFAULT_W)
    parser.add_argument("--target", type=float, help="raw score target; prints required RMSE/F1")
    parser.add_argument("--marginal", action="store_true",
                        help="print the four standard improvement estimates from --rmse/--f1")
    parser.add_argument("--percent", action="store_true", help="also print score as percent of 10000")
    args = parser.parse_args(argv)

    params = dict(baseline_rmse=args.baseline_rmse, baseline_f1=args.baseline_f1,
                  weight_regression=args.weight_regression,
                  weight_classification=args.weight_classification)
    if args.rmse is None or args.f1 is None:
        parser.error("--rmse and --f1 are required")

    score = platform_score(args.rmse, args.f1, **params)
    result = {"score_raw": round(score, 3)}
    if args.percent:
        result["score_percent"] = round(score / 100.0, 3)
    if args.target is not None:
        result["rmse_needed_at_this_f1"] = round(
            rmse_needed(args.target, args.f1, **params), 4)
        result["f1_needed_at_this_rmse"] = round(
            f1_needed(args.target, args.rmse, **params), 4)
    if args.marginal:
        result["marginal"] = {
            "rmse_36_to_34": round(marginal(36.0, 0.675, new_rmse=34.0, **params), 1),
            "rmse_36_to_32": round(marginal(36.0, 0.675, new_rmse=32.0, **params), 1),
            "f1_0675_to_070": round(marginal(36.0, 0.675, new_f1=0.70, **params), 1),
            "f1_0675_to_072": round(marginal(36.0, 0.675, new_f1=0.72, **params), 1),
        }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
