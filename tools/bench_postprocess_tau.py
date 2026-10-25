"""C2 bench: tau/bias/calibration policies on official classification data.

Fully nested protocol (research_brief.md §4/§5, TASKS.md C2):
  - official train.csv -> stratified development / untouched audit (per seed)
  - inner stratified folds inside development train the fold models whose
    out-of-fold probabilities select the policy (tau grid, legacy multipliers,
    temperature, BCTS)
  - one model trained on the whole development scores the untouched audit with
    the frozen policies; audit labels never enter any fit
Controls: raw argmax (noop) and the current legacy multipliers policy.
Base-model spec is identical across fold/full models and seeds.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

CANONICAL_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.75)
# Preserve the prior model specification for a controlled rerun. Earlier
# run-history differences are confounded by the uninitialized audit mask;
# they do not establish a LightGBM nondeterminism defect.
BASE_PARAMETERS = {"n_estimators": 500, "num_leaves": 127, "learning_rate": 0.06,
                   "min_child_samples": 40, "feature_fraction": 0.8,
                   "bagging_fraction": 0.8, "reg_lambda": 1.0,
                   "force_row_wise": True, "deterministic": True}
CLASS_WEIGHT_POWER = 0.5
INNER_FOLDS = 5


def stratified_split(y, audit_fraction, seed):
    rng = np.random.default_rng(seed)
    audit = np.zeros(len(y), dtype=bool)
    for name in np.unique(y):
        positions = np.flatnonzero(y == name)
        shuffled = positions[rng.permutation(len(positions))]
        take = max(1, int(round(len(shuffled) * audit_fraction)))
        audit[shuffled[:take]] = True
    return np.flatnonzero(~audit), np.flatnonzero(audit)


def predict_raw(algorithm, parameters, x, y, fit_rows, eval_x, x_all, x_test, cat,
                threads, seed, eval_rows=None):
    """Raw out-of-sample probabilities from a pinned lightgbm spec.

    Fits LGBMClassifier directly (not through algorithms.prepare_and_fit)
    to preserve the earlier benchmark specification. Its run-history
    differences were confounded by the old uninitialized split mask;
    model nondeterminism has not been established. Preprocessing is the project's own
    TablePreprocessor with the lightgbm mode, so the frames match production.
    """
    if algorithm != "lightgbm":
        raise ValueError("This benchmark implements lightgbm only")
    import lightgbm as lgb
    from qwen_research.algorithms import (TablePreprocessor, _PREPROCESSING,
                                          power_class_weights)
    from qwen_research.metrics import align_probability_matrix
    fit_x, fit_y = x.iloc[fit_rows], y.iloc[fit_rows]
    weights = power_class_weights(fit_y, CLASS_WEIGHT_POWER)
    prep = TablePreprocessor(cat, **_PREPROCESSING[algorithm]).fit(fit_x, (x_all, x_test))
    model = lgb.LGBMClassifier(random_state=seed, n_jobs=threads, verbosity=-1,
                               **{**parameters, "class_weight": None})
    model.fit(prep.transform(fit_x), fit_y.astype(str), sample_weight=weights)
    probabilities = model.predict_proba(prep.transform(eval_x))
    canonical = sorted(y.astype(str).unique())
    return align_probability_matrix(probabilities, [str(v) for v in model.classes_],
                                    canonical)


def macro_f1(truth, prediction, order):
    from sklearn.metrics import f1_score
    return float(f1_score(truth, prediction, labels=order, average="macro",
                          zero_division=0))


def _production_preset():
    """Champion classification lightgbm preset (planner curriculum #1)."""
    from qwen_research.algorithms import available_algorithms
    from qwen_research.planner import build_curriculum
    for hypothesis in build_curriculum("classification", set(available_algorithms())):
        if hypothesis.algorithm == "lightgbm":
            return dict(hypothesis.parameters)
    raise RuntimeError("no lightgbm classification preset found")


def predict_raw_production(parameters, class_weight_power, x_aug, y, fit_rows,
                           eval_rows, cat, threads, seed, eval_y=None,
                           n_estimators_override=None):
    """Production-like fit on feature-augmented frames: the preset's own
    parameters and class_weight_power; early stopping on the inner validation
    (eval_y) mirrors the production development-validation stop; the final
    refit uses the recorded iteration count (no eval), like the champion
    candidate refit."""
    import lightgbm as lgb
    from qwen_research.algorithms import (TablePreprocessor, _PREPROCESSING,
                                          power_class_weights)
    from qwen_research.metrics import align_probability_matrix
    params = dict(parameters)
    if n_estimators_override is not None:
        params["n_estimators"] = int(n_estimators_override)
    fit_x, fit_y = x_aug.iloc[fit_rows], y.iloc[fit_rows]
    weights = power_class_weights(fit_y, class_weight_power)
    prep = TablePreprocessor(cat, **_PREPROCESSING["lightgbm"]).fit(fit_x, (x_aug, x_aug))
    model = lgb.LGBMClassifier(random_state=seed, n_jobs=threads, verbosity=-1,
                               **{**params, "class_weight": None})
    if eval_y is not None:
        model.fit(prep.transform(fit_x), fit_y.astype(str), sample_weight=weights,
                  eval_set=[(prep.transform(x_aug.iloc[eval_rows]),
                             eval_y.astype(str))],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        model.fit(prep.transform(fit_x), fit_y.astype(str), sample_weight=weights)
    probabilities = model.predict_proba(prep.transform(x_aug.iloc[eval_rows]))
    canonical = sorted(y.astype(str).unique())
    aligned = align_probability_matrix(probabilities, [str(v) for v in model.classes_],
                                       canonical)
    trees = getattr(model, "best_iteration_", None) or model.n_estimators
    return aligned, int(trees)


def run_seed_production(seed, args, x, xt, y, cat, order, out):
    """C3: the champion preset (real parameters, class_weight_power and the
    four feature blocks) under the corrected nested protocol. Supervised
    block statistics come from config['train_indices'] (fit pool only), the
    same fallback the production worker relies on."""
    from qwen_research import postprocessing as pp
    from qwen_research.features import build_feature_frame
    started = time.monotonic()
    preset = _production_preset()
    blocks = list(preset.get("feature_blocks", []))
    class_weight_power = float(preset.get("class_weight_power", 0.5))
    model_params = {key: value for key, value in preset.items()
                    if key not in ("feature_blocks", "class_weight_power")}
    dev, audit = stratified_split(y.to_numpy(), args.audit_fraction, seed)
    fold_ids = pp._stratified_folds(y.iloc[dev].to_numpy(), INNER_FOLDS, seed + 1)
    fold_full = np.full(len(y), -1, dtype="int64")
    fold_full[dev] = fold_ids
    oof = np.full((len(dev), len(order)), np.nan)
    best_iterations = []
    for fold in range(INNER_FOLDS):
        fit_rows = dev[fold_ids != fold]
        eval_rows = dev[fold_ids == fold]
        fold_config = {"train_indices": list(map(int, fit_rows)),
                       "valid_indices": list(map(int, eval_rows)), "seed": seed}
        x_aug, _xt_aug, _info = build_feature_frame(x, xt, y, fold_config, blocks)
        probabilities, trees = predict_raw_production(
            model_params, class_weight_power, x_aug, y, fit_rows, eval_rows,
            cat, args.threads, seed, eval_y=y.iloc[eval_rows])
        oof[fold_ids == fold] = probabilities
        best_iterations.append(trees)
        print(f"seed {seed} production fold {fold + 1}/{INNER_FOLDS} done "
              f"trees={trees}", flush=True)
    truth_dev = y.iloc[dev].to_numpy().astype(str)
    policies = {}
    for method in ("noop", "tau", "bias", "legacy_multipliers", "f1_bias",
                   "temperature", "bcts"):
        policies[method] = pp.fit_policy(oof, truth_dev, order, method=method, seed=seed)
    final_config = {"train_indices": list(map(int, dev)),
                    "valid_indices": list(map(int, audit)), "seed": seed}
    x_aug, _xt_aug, _info = build_feature_frame(x, xt, y, final_config, blocks)
    final_trees = max(best_iterations)
    audit_p, used_trees = predict_raw_production(
        model_params, class_weight_power, x_aug, y, dev, audit,
        cat, args.threads, seed, n_estimators_override=final_trees)
    print(f"seed {seed} production final fit trees={used_trees}", flush=True)
    truth_audit = y.iloc[audit].to_numpy().astype(str)
    results = {}
    for method, policy in policies.items():
        labels = pp.predict_labels(audit_p, order, policy)
        results[method] = {"audit_macro_f1": macro_f1(truth_audit, labels, order),
                           "selection_macro_f1": policy.get("selection_macro_f1"),
                           "selection_macro_f1_raw": policy.get("selection_macro_f1_raw"),
                           "tau": policy.get("tau", 0.0),
                           "temperature": policy.get("temperature"),
                           "delta": policy.get("delta")}
        if method in ("noop", "tau", "legacy_multipliers", "bias", "f1_bias"):
            results[method]["per_class"] = pp.per_class_report(truth_audit, labels, order)
            results[method]["confusion"] = pp.confusion_matrix(truth_audit, labels, order)
    manifest = {"role": "production_like_audit", "seed": seed,
                "algorithm": "lightgbm", "parameters": model_params,
                "feature_blocks": blocks, "class_weight_power": class_weight_power,
                "fold_best_iterations": best_iterations,
                "final_trees": int(used_trees),
                "early_stopping_rounds": 100, "classes": order,
                "n_development": int(len(dev)), "n_audit": int(len(audit)),
                "n_features_raw": int(x.shape[1]),
                "split_sha256": {"dev": index_hash(dev), "audit": index_hash(audit),
                                 "fold_full": index_hash(fold_full),
                                 "y_dev": index_hash(y.iloc[dev].to_numpy().astype(str)),
                                 "y_audit": index_hash(truth_audit)},
                "duration_s": round(time.monotonic() - started, 2)}
    (out / f"manifest_seed{seed}_production.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    per_seed = {"seed": seed, "results": results, "manifest": manifest}
    (out / f"summary_seed{seed}_production.json").write_text(
        json.dumps(per_seed, indent=2) + "\n", encoding="utf-8")
    return per_seed


def index_hash(*arrays):
    """Stable SHA256 over raw index/label arrays for split provenance."""
    import hashlib
    hasher = hashlib.sha256()
    for array in arrays:
        hasher.update(np.ascontiguousarray(np.asarray(array)).tobytes())
        hasher.update(b"|")
    return hasher.hexdigest()


def run_seed(seed, args, x, xt, y, cat, order, out):
    from qwen_research import postprocessing as pp
    started = time.monotonic()
    dev, audit = stratified_split(y.to_numpy(), args.audit_fraction, seed)
    fold_ids = pp._stratified_folds(y.iloc[dev].to_numpy(), INNER_FOLDS, seed + 1)
    # Full-length fold map: dev rows carry their inner fold id, audit rows -1.
    fold_full = np.full(len(y), -1, dtype="int64")
    fold_full[dev] = fold_ids
    oof = np.full((len(dev), len(order)), np.nan)
    for fold in range(INNER_FOLDS):
        fit_rows = dev[fold_ids != fold]
        eval_rows = dev[fold_ids == fold]
        oof[fold_ids == fold] = predict_raw(
            args.algorithm, BASE_PARAMETERS, x, y, fit_rows, x.iloc[eval_rows],
            x, xt, cat, args.threads, seed)
        print(f"seed {seed} fold {fold + 1}/{INNER_FOLDS} done", flush=True)
    truth_dev = y.iloc[dev].to_numpy().astype(str)
    policies = {}
    for method in ("noop", "tau", "bias", "legacy_multipliers", "f1_bias",
                   "temperature", "bcts"):
        policies[method] = pp.fit_policy(oof, truth_dev, order, method=method, seed=seed)
    audit_p = predict_raw(args.algorithm, BASE_PARAMETERS, x, y, dev, x.iloc[audit],
                          x, xt, cat, args.threads, seed)
    truth_audit = y.iloc[audit].to_numpy().astype(str)
    results = {}
    for method, policy in policies.items():
        labels = pp.predict_labels(audit_p, order, policy)
        results[method] = {"audit_macro_f1": macro_f1(truth_audit, labels, order),
                           "selection_macro_f1": policy.get("selection_macro_f1"),
                           "selection_macro_f1_raw": policy.get("selection_macro_f1_raw"),
                           "tau": policy.get("tau", 0.0),
                           "temperature": policy.get("temperature"),
                           "delta": policy.get("delta")}
        if method in ("noop", "tau", "legacy_multipliers", "bias", "f1_bias"):
            results[method]["per_class"] = pp.per_class_report(truth_audit, labels, order)
            results[method]["confusion"] = pp.confusion_matrix(truth_audit, labels, order)
    bundle = out / f"prediction_bundle_seed{seed}.npz"
    np.savez(bundle, rows=audit.astype("int64"), dev=dev.astype("int64"),
             fold_full=fold_full, classes=np.asarray(order), prediction=audit_p)
    manifest = {"role": "audit_raw_probabilities", "seed": seed,
                "algorithm": args.algorithm, "parameters": BASE_PARAMETERS,
                "class_weight_power": CLASS_WEIGHT_POWER,
                "calibration_applied": False, "classes": order,
                "n_development": int(len(dev)), "n_audit": int(len(audit)),
                "n_features": int(x.shape[1]),
                "split_sha256": {"dev": index_hash(dev), "audit": index_hash(audit),
                                 "fold_full": index_hash(fold_full),
                                 "y_dev": index_hash(y.iloc[dev].to_numpy().astype(str)),
                                 "y_audit": index_hash(truth_audit)},
                "duration_s": round(time.monotonic() - started, 2)}
    (out / f"manifest_seed{seed}.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"seed": seed, "results": results, "bundle": str(bundle),
            "manifest": manifest, "truth_audit": truth_audit, "audit_p": audit_p,
            "order": order}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="work/data/classification")
    parser.add_argument("--target", default="attack_cat")
    parser.add_argument("--algorithm", choices=("lightgbm",), default="lightgbm")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    parser.add_argument("--audit-fraction", type=float, default=0.2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", default="work/round3_c")
    parser.add_argument("--mode", choices=("surrogate", "production"),
                        default="surrogate")
    args = parser.parse_args()
    from qwen_research.tabular import load_frames
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    config = {"data_directory": str(Path(args.data).resolve()), "target": args.target,
              "task_type": "classification", "seed": 42, "exclude_features": []}
    train, sample, x, xt, y, cat = load_frames(config)
    order = sorted(y.astype(str).unique())
    print(f"rows={len(x)} classes={order} cat={cat} mode={args.mode}", flush=True)
    if args.mode == "production":
        gates = []
        for seed in args.seeds:
            per_seed = run_seed_production(seed, args, x, xt, y, cat, order, out)
            raw = per_seed["results"]["noop"]["audit_macro_f1"]
            legacy = per_seed["results"]["legacy_multipliers"]["audit_macro_f1"]
            for method in ("tau", "bias", "f1_bias", "temperature", "bcts"):
                value = per_seed["results"][method]["audit_macro_f1"]
                gates.append({"seed": seed, "method": method,
                              "audit_macro_f1": value,
                              "delta_vs_raw": round(value - raw, 6),
                              "delta_vs_legacy": round(value - legacy, 6)})
        print(json.dumps(gates, indent=2), flush=True)
        return 0
    runs = []
    for seed in args.seeds:
        runs.append(run_seed(seed, args, x, xt, y, cat, order, out))
    summary = {"base_parameters": BASE_PARAMETERS,
               "class_weight_power": CLASS_WEIGHT_POWER, "inner_folds": INNER_FOLDS,
               "algorithm": args.algorithm, "target": args.target,
               "audit_fraction": args.audit_fraction,
               "data_sha256_train": sha256(Path(args.data) / "train.csv"),
               "seeds": []}
    for run in runs:
        per_seed = {"seed": run["seed"], "results": run["results"],
                    "manifest": run["manifest"]}
        summary["seeds"].append(per_seed)
        (out / f"summary_seed{run['seed']}.json").write_text(
            json.dumps(per_seed, indent=2) + "\n", encoding="utf-8")
    gates = []
    for run in runs:
        raw = run["results"]["noop"]["audit_macro_f1"]
        legacy = run["results"]["legacy_multipliers"]["audit_macro_f1"]
        for method in ("tau", "bias", "f1_bias", "temperature", "bcts"):
            value = run["results"][method]["audit_macro_f1"]
            gates.append({"seed": run["seed"], "method": method, "audit_macro_f1": value,
                          "delta_vs_raw": round(value - raw, 6),
                          "delta_vs_legacy": round(value - legacy, 6)})
    summary["gates"] = gates
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps(gates, indent=2), flush=True)


def sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    sys.exit(main())
