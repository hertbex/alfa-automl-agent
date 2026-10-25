"""Offline A/B of final-blend algorithms on saved OOF artifacts. No training.

Loads the oof.npz/oof-test.npz artifacts written by a finished run and
re-evaluates what each blend variant WOULD have published, scoring the
combined test predictions against the replay truth held by this parent
process. Selection for every variant happens on the same OOF rows the
production blender uses; the test/truth column never enters any fit.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load_candidates(run_root):
    """Every successful experiment with OOF artifacts under .automl/runs."""
    candidates = []
    for result_path in sorted(run_root.glob(".automl/runs/*/experiments/*/worker-result.json")):
        data = json.loads(result_path.read_text(encoding="utf-8"))
        if data.get("status") != "succeeded" or data.get("score") is None:
            continue
        artifacts = data.get("artifacts") or {}
        oof_path, test_path = artifacts.get("oof"), artifacts.get("oof_test")
        if not oof_path or not test_path:
            continue
        with np.load(oof_path, allow_pickle=False) as oof:
            rows = np.asarray(oof["rows"], dtype=int)
            prediction = np.asarray(oof["prediction"], dtype="float64")
            kind = str(oof["kind"][0])
            classes = [str(v) for v in oof["classes"].tolist()]
        with np.load(test_path, allow_pickle=False) as tst:
            test = np.asarray(tst["prediction"], dtype="float64")
        candidates.append({
            "experiment_id": result_path.parent.name,
            "algorithm": (data.get("diagnostics") or {}).get("algorithm", "?"),
            "score": float(data["score"]), "rows": rows, "oof": prediction,
            "test": test, "classes": classes, "kind": kind})
    return candidates


def metric_score(metric, truth, prediction, classes):
    if metric == "RMSE":
        return float(np.sqrt(np.mean((np.asarray(truth, dtype="float64")
                                      - np.asarray(prediction, dtype="float64")) ** 2)))
    from sklearn.metrics import f1_score
    labels = np.asarray([classes[p] for p in np.asarray(prediction).argmax(axis=1)]) \
        if np.asarray(prediction).ndim == 2 else np.asarray(prediction)
    return float(f1_score(np.asarray(truth, dtype=str), labels, labels=classes,
                          average="macro", zero_division=0))


def better(metric, a, b):
    """True when score a is better than score b under the metric direction."""
    return a < b - 1e-12 if metric == "RMSE" else a > b + 1e-12


def combined(members, weights, attribute):
    stack = np.stack([np.asarray(m[attribute], dtype="float64") * w
                      for m, w in zip(members, weights)], axis=0)
    return stack.sum(axis=0)


def oof_eval(members, weights, truth, metric, classes):
    prediction = combined(members, weights, "oof")
    if metric != "RMSE":
        prediction = prediction.argmax(axis=1)
    return metric_score(metric, truth, prediction, classes)


# ---------------------------------------------------------------- variants

def variant_current(candidates, truth, metric, classes):
    """Replicates qwen_research.blending member selection and weights.

    Faithful mirror: top-8 by validation score; per-candidate OOF score;
    best_single = best OOF member; diverse pool decorrelated against the
    first candidate; greedy uniform additions; inverse-score weights kept
    only when they improve the OOF metric, else uniform.
    """
    reverse = metric != "RMSE"
    ranked = sorted(candidates, key=lambda c: c["score"], reverse=reverse)
    top = ranked[:8]
    for candidate in top:
        candidate["oof_score"] = metric_score(
            metric, truth,
            candidate["oof"] if metric == "RMSE" else candidate["oof"].argmax(axis=1),
            classes)
    best_single = (min if metric == "RMSE" else max)(top, key=lambda c: c["oof_score"])
    base = np.asarray(top[0]["oof"], dtype="float64").reshape(-1)
    pool = [top[0]]
    for candidate in top[1:]:
        if len(pool) >= 4:
            break
        vector = np.asarray(candidate["oof"], dtype="float64").reshape(-1)
        if vector.std() == 0 or base.std() == 0:
            continue
        correlation = float(np.corrcoef(base, vector)[0, 1])
        if not np.isfinite(correlation) or abs(correlation) > 0.999:
            continue
        pool.append(candidate)
    pool = [best_single] + [c for c in pool if c is not best_single]
    members, current = [best_single], best_single["oof_score"]
    while len(members) < 4:
        best_addition, best_score = None, None
        for candidate in pool:
            if any(candidate is m for m in members):
                continue
            score = oof_eval(members + [candidate],
                             [1.0 / (len(members) + 1)] * (len(members) + 1),
                             truth, metric, classes)
            if better(metric, score, current) and (best_score is None
                                                   or better(metric, score, best_score)):
                best_addition, best_score = candidate, score
        if best_addition is None:
            break
        members.append(best_addition)
        current = best_score
    if len(members) > 1:
        if metric == "RMSE":
            weights = [1.0 / max(m["score"], 1e-12) for m in members]
        else:
            weights = [max(m["score"], 1e-12) for m in members]
        total = sum(weights)
        weights = [w / total for w in weights]
        weighted = oof_eval(members, weights, truth, metric, classes)
        if better(metric, weighted, current):
            current = weighted
        else:
            weights = [1.0 / len(members)] * len(members)
    else:
        weights = [1.0]
    return members, weights


def variant_caruana(candidates, truth, metric, classes, *, steps=40, pool_size=8):
    """Greedy ensemble selection with replacement over the score-ranked pool."""
    reverse = metric != "RMSE"
    ranked = sorted(candidates, key=lambda c: c["score"], reverse=reverse)[:pool_size]
    counts = {id(c): 0 for c in ranked}
    counts[id(ranked[0])] = 1
    total = 1

    def weights_now():
        return [counts[id(c)] / total for c in ranked]

    current = oof_eval(ranked, weights_now(), truth, metric, classes)
    for _ in range(steps):
        best_pick, best_score = None, None
        for candidate in ranked:
            counts[id(candidate)] += 1
            score = oof_eval(ranked, [c / (total + 1) for c in
                                      [counts[id(x)] for x in ranked]],
                             truth, metric, classes)
            counts[id(candidate)] -= 1
            if better(metric, score, current) and (best_score is None
                                                   or better(metric, score, best_score)):
                best_pick, best_score = candidate, score
        if best_pick is None:
            break
        counts[id(best_pick)] += 1
        total += 1
        current = best_score
    members = [c for c in ranked if counts[id(c)] > 0]
    weights = [counts[id(c)] / total for c in members]
    return members, weights


def variant_diverse_caruana(candidates, truth, metric, classes):
    """Family-diverse pool first, then Caruana with replacement."""
    reverse = metric != "RMSE"
    ranked = sorted(candidates, key=lambda c: c["score"], reverse=reverse)
    pool, seen_families = [], set()
    for candidate in ranked:
        if candidate["algorithm"] in seen_families:
            continue
        pool.append(candidate)
        seen_families.add(candidate["algorithm"])
    for candidate in ranked:
        if len(pool) >= 8 or any(candidate is p for p in pool):
            continue
        pool.append(candidate)
    return variant_caruana(pool, truth, metric, classes)


def refine_weights(members, weights, truth, metric, classes, *, sweeps=3, step=0.05):
    """Bounded coordinate descent on the weight simplex (OOF objective)."""
    weights = list(weights)
    current = oof_eval(members, weights, truth, metric, classes)
    for _ in range(sweeps):
        improved = False
        for i in range(len(weights)):
            for j in range(len(weights)):
                if i == j or weights[j] <= step:
                    continue
                trial = list(weights)
                trial[i] += step
                trial[j] -= step
                score = oof_eval(members, trial, truth, metric, classes)
                if better(metric, score, current):
                    weights, current, improved = trial, score, True
        if not improved:
            break
    return weights, current


def calibrated_test(members, weights, truth_oof, classes):
    """Mirror production: fit Macro F1 multipliers on blended OOF, apply to test."""
    blended_oof = combined(members, weights, "oof")
    blended_test = combined(members, weights, "test")
    from qwen_research.calibration import optimize_class_multipliers
    multipliers, calibrated, baseline = optimize_class_multipliers(
        blended_oof, truth_oof, classes)
    if calibrated > baseline + 1e-9:
        blended_test = blended_test * multipliers
    return blended_test.argmax(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="replay/run root with train.csv + .automl")
    parser.add_argument("--target", required=True)
    parser.add_argument("--metric", default="RMSE", choices=("RMSE", "Macro F1"))
    parser.add_argument("--truth-column", help="replay time column (regression temporal replay)")
    parser.add_argument("--truth-test", type=Path, help="parquet/csv with the held-out truth in test order")
    parser.add_argument("--official-train", type=Path, help="original train.csv the replay was carved from")
    args = parser.parse_args()

    import pandas as pd
    run_root = args.run.resolve()
    candidates = load_candidates(run_root)
    if len(candidates) < 2:
        raise SystemExit(f"only {len(candidates)} candidates with OOF artifacts")
    classes = candidates[0]["classes"]
    rows = candidates[0]["rows"]
    train = pd.read_csv(run_root / "train.csv")
    truth_oof = (train[args.target].iloc[rows].astype(str).to_numpy()
                 if args.metric != "RMSE" else train[args.target].iloc[rows].to_numpy("float64"))
    if args.truth_test is not None:
        truth_test = np.load(args.truth_test, allow_pickle=False)
        truth_test = np.asarray(truth_test if truth_test.ndim else truth_test)
    elif args.official_train is not None and args.truth_column:
        official = pd.read_csv(args.official_train)
        truth_test = official.loc[official[args.truth_column]
                                  == official[args.truth_column].max(), args.target].to_numpy()
    else:
        raise SystemExit("need --truth-test or (--official-train and --truth-column)")
    print(f"run={run_root.name} candidates={len(candidates)} "
          f"oof_rows={len(rows)} test_rows={len(truth_test)} metric={args.metric}")
    for candidate in candidates:
        print(f"  {candidate['experiment_id']:<28} {candidate['algorithm']:<10} "
              f"valid={candidate['score']:.6f}")

    champion = min(candidates, key=lambda c: c["score"]) if args.metric == "RMSE" \
        else max(candidates, key=lambda c: c["score"])
    champion_test = metric_score(args.metric, truth_test, champion["test"], classes)
    print(f"champion-only ({champion['experiment_id']}): test={champion_test:.6f}")

    variants = {
        "current": lambda: variant_current(candidates, truth_oof, args.metric, classes),
        "caruana": lambda: variant_caruana(candidates, truth_oof, args.metric, classes),
        "diverse_caruana": lambda: variant_diverse_caruana(candidates, truth_oof, args.metric, classes),
    }
    report = {"run": str(run_root), "metric": args.metric,
              "champion_test": champion_test, "variants": {}}
    for name, build in variants.items():
        members, weights = build()
        oof_score = oof_eval(members, weights, truth_oof, args.metric, classes)
        test_prediction = (combined(members, weights, "test") if args.metric == "RMSE"
                           else calibrated_test(members, weights, truth_oof, classes))
        test_score = metric_score(args.metric, truth_test, test_prediction, classes)
        weights2, _ = refine_weights(members, weights, truth_oof, args.metric, classes)
        refined_prediction = (combined(members, weights2, "test") if args.metric == "RMSE"
                              else calibrated_test(members, weights2, truth_oof, classes))
        test_score_refined = metric_score(args.metric, truth_test, refined_prediction, classes)
        entry = {"members": {m["experiment_id"]: round(w, 4) for m, w in zip(members, weights)},
                 "oof": round(oof_score, 6), "test": round(test_score, 6),
                 "refined_test": round(test_score_refined, 6),
                 "weights_refined": [round(w, 4) for w in weights2]}
        report["variants"][name] = entry
        print(f"{name:<16} oof={oof_score:.6f} test={test_score:.6f} "
              f"test_refined={test_score_refined:.6f} members={entry['members']}")
    out = run_root / "blend-variants.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
