"""Opt-in two-stage models: regression residual boosting and rare-vs-frequent
classification.

Regression (``panel_two_stage``): a hybrid init score ``F0`` anchors every row -
the hierarchical EB target prior for rows with entity history (warm) or an L1
GBDT fitted WITHOUT target-derived columns for cold rows. The main model then
trains on residuals ``y - F0`` and predictions add ``F0`` back. Inside the
statistics pool the L1 stage uses out-of-fold predictions so each row's F0
never contains its own label; holdout and test rows use the pool-fit L1. The
stage deactivates when the v2 panel columns are absent: without the EB anchor
the pure residual stage measured worse (bench 25.10), so the flag is a no-op
on tasks without panel structure.

Classification (``classification_two_stage``): classes are split by support
frequency into frequent/rare groups (minimal prefix covering ``_COVERAGE`` of
fit rows; no class names are hardcoded). A binary gate model estimates
P(rare); two expert models estimate P(class | group) on their own subsets.
The combined probability ``P(class) = P(group) * P(class | group)`` keeps the
prediction soft - a wrong gate can still be outvoted, unlike a hard cascade.
Guards fall back to inactive (single-model path) when the split is degenerate.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

TARGET_DERIVED_PREFIXES = ("entity_v2__", "entity__")
EB_MEAN_COLUMN = "entity_v2__mean"
EB_COUNT_COLUMN = "entity_v2__count"
_L1_FOLDS = 3
_L1_ITERATIONS_SCALE = 0.5
_L1_ITERATIONS_MIN = 120
_L1_ITERATIONS_MAX = 900
_COVERAGE = 0.7          # frequent prefix must cover this share of fit rows
_MIN_RARE_SHARE = 0.03   # rare group needs enough rows to train its expert
_MAX_RARE_SHARE = 0.5
_MIN_EXPERT_ROWS = 40
_MIN_EVAL_ROWS = 20


def _l1_columns(columns):
    return [name for name in columns
            if not str(name).startswith(TARGET_DERIVED_PREFIXES)]


def _iterations_key(algorithm):
    from .algorithms import FAMILIES
    return FAMILIES.get(algorithm, {}).get("iterations_key")


def _l1_parameters(algorithm, parameters):
    scaled = dict(parameters)
    key = _iterations_key(algorithm)
    if key and scaled.get(key) is not None:
        scaled[key] = int(np.clip(round(_L1_ITERATIONS_SCALE * float(scaled[key])),
                                  _L1_ITERATIONS_MIN, _L1_ITERATIONS_MAX))
    return scaled


def _fit_any(algorithm, kind, parameters, x_fit, y_fit, x_eval, y_eval,
             x_all, x_test, categorical_columns, *, threads, seed,
             optimize_macro_f1=False, sample_weight=None):
    """Fit one family (catboost or a prepare_and_fit family).

    Returns (prep, model, best_iterations, classes); prep is None for catboost,
    classes is the probability column order for classification else None.
    Mirrors the tabular worker's fitting contracts so both stages behave like
    standalone experiments of the same family.
    """
    if algorithm == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        constructor = CatBoostRegressor if kind == "regression" else CatBoostClassifier
        common = dict(parameters)
        common.update(thread_count=threads, random_seed=seed,
                      allow_writing_files=False, verbose=False)
        if kind == "regression":
            common.setdefault("loss_function", "RMSE")
        else:
            common.setdefault("loss_function",
                              "Logloss" if pd.Series(y_fit).nunique() == 2 else "MultiClass")
            if optimize_macro_f1:
                common["eval_metric"] = "TotalF1:average=Macro;use_weights=false"
        model = constructor(**common)
        kwargs = {}
        if x_eval is not None and y_eval is not None:
            kwargs = {"eval_set": (x_eval, y_eval),
                      "early_stopping_rounds": 80, "use_best_model": True}
        if sample_weight is not None:
            kwargs["sample_weight"] = sample_weight
        model.fit(x_fit, y_fit, cat_features=categorical_columns, **kwargs)
        classes = ([str(value) for value in model.classes_]
                   if kind == "classification" else None)
        return None, model, int(model.tree_count_), classes
    from .algorithms import prepare_and_fit, predict_proba_family
    if x_test is None:
        # The preprocessor pools categorical statistics over the extra frames;
        # an absent test frame falls back to the training universe.
        x_test = x_all
    prep, model, best_iterations = prepare_and_fit(
        algorithm, kind, parameters, x_fit, y_fit, x_eval, y_eval,
        x_all, x_test, categorical_columns, threads=threads, seed=seed,
        optimize_macro_f1=optimize_macro_f1, sample_weight=sample_weight)
    if kind != "classification":
        return prep, model, best_iterations, None
    _, classes = predict_proba_family(algorithm, kind, model, prep.transform(x_fit))
    return prep, model, best_iterations, classes


def _predict_any(algorithm, kind, prep, model, frame):
    """Predict with a fitted family on a raw frame; values or (matrix, order)."""
    if algorithm == "catboost":
        if kind == "classification":
            matrix = np.asarray(model.predict_proba(frame), dtype="float64")
            return matrix, [str(value) for value in model.classes_]
        return np.asarray(model.predict(frame), dtype="float64").reshape(-1)
    from .algorithms import predict_family, predict_proba_family
    matrix = prep.transform(frame)
    if kind == "classification":
        return predict_proba_family(algorithm, kind, model, matrix)
    return predict_family(algorithm, kind, model, matrix).reshape(-1)


def _warm_mask(frame):
    if EB_COUNT_COLUMN in frame.columns:
        return (pd.to_numeric(frame[EB_COUNT_COLUMN], errors="coerce")
                .fillna(0).to_numpy() > 0)
    return np.zeros(len(frame), dtype=bool)


def _hybrid_f0(x, xt, l1_train, l1_test, info):
    warm_train, warm_test = _warm_mask(x), _warm_mask(xt)
    eb_train = (pd.to_numeric(x[EB_MEAN_COLUMN], errors="coerce").to_numpy()
                if EB_MEAN_COLUMN in x.columns else np.full(len(x), np.nan))
    eb_test = (pd.to_numeric(xt[EB_MEAN_COLUMN], errors="coerce").to_numpy()
               if EB_MEAN_COLUMN in xt.columns else np.full(len(xt), np.nan))
    f0_train = np.where(warm_train & np.isfinite(eb_train), eb_train, l1_train)
    f0_test = np.where(warm_test & np.isfinite(eb_test), eb_test, l1_test)
    info.update(mode="hybrid" if EB_MEAN_COLUMN in x.columns else "l1_only",
                warm_train_rows=int(warm_train.sum()),
                cold_train_rows=int((~warm_train).sum()),
                warm_test_rows=int(warm_test.sum()))
    return f0_train, f0_test


def hybrid_init_scores(x, xt, labels, pool, algorithm, parameters,
                       categorical_columns, *, threads, seed):
    """Hybrid F0 for every train/test row; returns (train, test, info).

    Warm rows (entity history exists) take the EB target prior column; cold
    rows take the L1 GBDT fitted without target-derived columns. Pool rows get
    out-of-fold L1 predictions so each row's F0 never contains its own label;
    non-pool rows and test rows use the pool-fit L1.
    """
    started = time.monotonic()
    labels = pd.Series(np.asarray(labels, dtype="float64"))
    pool = np.sort(np.asarray(list(pool), dtype=int))
    if len(pool) < 8:
        return (np.zeros(len(x)), np.zeros(len(xt)),
                {"active": False, "reason": "statistics pool too small for an L1 stage"})
    columns = _l1_columns(x.columns)
    dropped = [name for name in x.columns if name not in columns]
    if not columns:
        return (np.zeros(len(x)), np.zeros(len(xt)),
                {"active": False, "reason": "no target-free columns for the L1 stage"})
    if EB_MEAN_COLUMN not in x.columns or EB_COUNT_COLUMN not in x.columns:
        # Measured 25.10 (bench-c-reg): without the EB prior the pure L1->L2
        # residual stage loses 0.8-2.5 RMSE - the hybrid anchor is the point.
        return (np.zeros(len(x)), np.zeros(len(xt)),
                {"active": False,
                 "reason": "panel EB columns absent: the hybrid stage needs the v2 panel blocks"})
    x_l1, xt_l1 = x[columns], xt[columns]
    l1_parameters = _l1_parameters(algorithm, parameters)

    from sklearn.model_selection import KFold
    folds = min(_L1_FOLDS, len(pool))
    fold_iter = list(KFold(n_splits=folds, shuffle=True,
                           random_state=seed).split(pool))
    l1_pool = np.zeros(len(pool), dtype="float64")
    best_iterations = []
    for train_positions, eval_positions in fold_iter:
        train_rows, eval_rows = pool[train_positions], pool[eval_positions]
        prep, model, _, _ = _fit_any(
            algorithm, "regression", dict(l1_parameters),
            x_l1.iloc[train_rows], labels.iloc[train_rows],
            x_l1.iloc[eval_rows], labels.iloc[eval_rows],
            x_l1, xt_l1, categorical_columns, threads=threads, seed=seed)
        l1_pool[eval_positions] = _predict_any(
            algorithm, "regression", prep, model, x_l1.iloc[eval_rows])
        best_iterations.append(_last_iterations(algorithm, model, prep))
    final_parameters = dict(l1_parameters)
    key = _iterations_key(algorithm)
    if key:
        final_parameters[key] = int(np.median(best_iterations))
    prep, model, _, _ = _fit_any(
        algorithm, "regression", final_parameters, x_l1.iloc[pool],
        labels.iloc[pool], None, None, x_l1, xt_l1,
        categorical_columns, threads=threads, seed=seed)
    l1_train = np.zeros(len(x), dtype="float64")
    l1_train[pool] = _predict_any(algorithm, "regression", prep, model, x_l1.iloc[pool])
    outside = np.setdiff1d(np.arange(len(x)), pool)
    if len(outside):
        l1_train[outside] = _predict_any(algorithm, "regression", prep, model,
                                         x_l1.iloc[outside])
    l1_test = _predict_any(algorithm, "regression", prep, model, xt_l1)
    info = {"active": True, "l1_algorithm": algorithm,
            "l1_iterations": int(final_parameters[key]) if key else None,
            "l1_folds": int(folds), "l1_columns": len(columns),
            "dropped_target_columns": dropped,
            "f0_train_mean": None, "f0_test_mean": None,
            "seconds": round(time.monotonic() - started, 3)}
    f0_train, f0_test = _hybrid_f0(x, xt, l1_train, l1_test, info)
    info["f0_train_mean"] = float(np.mean(f0_train))
    info["f0_test_mean"] = float(np.mean(f0_test))
    return f0_train, f0_test, info


def _last_iterations(algorithm, model, prep):
    """Best iteration count of a fitted family (prep unused; kept symmetric)."""
    if algorithm == "catboost":
        return int(model.tree_count_)
    return int(getattr(model, "best_iteration_", None) or 0) + 1


def fold_init_scores(x, xt, labels, fit_rows, algorithm, parameters,
                     categorical_columns, *, threads, seed):
    """Per-fixed-fold F0 for the OOF artifact stage.

    The fold's L2 trains on ``y - F0`` where warm rows use the fold-rebuilt EB
    column (already excluding fold-eval rows) and cold rows use one L1 fitted
    on the fold's training rows only - the standard init-score convention.
    Eval and test predictions add F0 back so stored OOF stays on the raw
    target scale whatever model produced it.
    """
    labels = pd.Series(np.asarray(labels, dtype="float64"))
    fit_rows = np.sort(np.asarray(list(fit_rows), dtype=int))
    columns = _l1_columns(x.columns)
    if (not columns or len(fit_rows) < 8
            or EB_MEAN_COLUMN not in x.columns or EB_COUNT_COLUMN not in x.columns):
        return np.zeros(len(x)), np.zeros(len(xt)), {"active": False,
                                                     "reason": "fold too small or no panel EB columns"}
    x_l1, xt_l1 = x[columns], xt[columns]
    l1_parameters = _l1_parameters(algorithm, parameters)
    prep, model, _, _ = _fit_any(
        algorithm, "regression", l1_parameters, x_l1.iloc[fit_rows],
        labels.iloc[fit_rows], None, None, x_l1, xt_l1,
        categorical_columns, threads=threads, seed=seed)
    l1_train = np.zeros(len(x), dtype="float64")
    l1_train[fit_rows] = _predict_any(algorithm, "regression", prep, model,
                                      x_l1.iloc[fit_rows])
    outside = np.setdiff1d(np.arange(len(x)), fit_rows)
    if len(outside):
        l1_train[outside] = _predict_any(algorithm, "regression", prep, model,
                                         x_l1.iloc[outside])
    l1_test = _predict_any(algorithm, "regression", prep, model, xt_l1)
    info = {"active": True}
    f0_train, f0_test = _hybrid_f0(x, xt, l1_train, l1_test, info)
    return f0_train, f0_test, info


def frequency_split(labels, coverage=_COVERAGE):
    """Split classes into (frequent, rare) by fit-row support; no class names.

    The frequent group is the minimal prefix of classes sorted by descending
    support whose cumulative share reaches ``coverage``; every remaining class
    is rare. Returns (frequent, rare, rare_row_share) or (None, None, 0.0)
    when the split would be degenerate.
    """
    labels = pd.Series(np.asarray(labels, dtype=object))
    counts = labels.value_counts()
    if len(counts) < 4:
        return None, None, 0.0
    total = float(counts.sum())
    cumulative = (counts.cumsum() / total).to_numpy()
    prefix = int(np.searchsorted(cumulative, coverage) + 1)
    prefix = max(2, min(prefix, len(counts) - 2))
    frequent = [str(value) for value in counts.index[:prefix]]
    rare = [str(value) for value in counts.index[prefix:]]
    rare_share = float(counts.loc[counts.index.isin(rare)].sum()) / total
    if (not frequent or not rare or rare_share < _MIN_RARE_SHARE
            or rare_share > _MAX_RARE_SHARE):
        return None, None, 0.0
    return frequent, rare, rare_share


class TwoStageClassifier:
    """Soft rare-vs-frequent classifier: gate * expert probabilities.

    Fits on the fit rows only; ``predict_rows`` scores any rows of the same
    feature frame honestly (no training row reuse). ``refit_full`` rebuilds
    gate and experts on all rows with the recorded iteration counts and
    returns aligned test probabilities.
    """

    def __init__(self, algorithm, parameters, x, labels, fit_rows, eval_rows,
                 categorical_columns, *, threads, seed, optimize_macro_f1=False,
                 class_weight_power=0.0, classes=None):
        self.algorithm = algorithm
        self.parameters = dict(parameters)
        self._categorical_columns = list(categorical_columns or ())
        self._threads, self._seed = threads, seed
        self._optimize_macro_f1 = optimize_macro_f1
        self._class_weight_power = float(class_weight_power or 0.0)
        self.classes = ([str(value) for value in classes]
                        if classes is not None
                        else sorted(str(value) for value in pd.unique(
                            pd.Series(labels).astype(str))))
        self.info = {"active": False}
        fit_rows = np.asarray(list(fit_rows), dtype=int)
        eval_rows = (np.asarray(list(eval_rows), dtype=int)
                     if eval_rows is not None else np.array([], dtype=int))
        labels = pd.Series(labels).astype(str).reset_index(drop=True)
        frequent, rare, rare_share = frequency_split(labels.iloc[fit_rows])
        if frequent is None:
            self.info = {"active": False,
                         "reason": "class supports do not form a rare/frequent split"}
            return
        self.frequent, self.rare = frequent, rare
        self.info = {"active": True, "frequent": frequent, "rare": rare,
                     "rare_row_share": round(rare_share, 4)}
        rare_set, frequent_set = set(rare), set(frequent)
        gate_labels = labels.map(lambda value: "rare" if value in rare_set else "frequent")
        fit_values = labels.iloc[fit_rows].to_numpy()
        rare_rows = fit_rows[np.isin(fit_values, list(rare_set))]
        frequent_rows = fit_rows[np.isin(fit_values, list(frequent_set))]
        if min(len(rare_rows), len(frequent_rows)) < _MIN_EXPERT_ROWS:
            self.info = {"active": False, "reason": "a group expert has too few rows"}
            return
        from .algorithms import power_class_weights

        def weights(subset_labels):
            if self._class_weight_power <= 0:
                return None
            return power_class_weights(subset_labels, self._class_weight_power)

        def eval_subset(rows, allowed):
            picked = rows[np.isin(labels.iloc[rows].to_numpy(), list(allowed))]
            return picked if len(picked) >= _MIN_EVAL_ROWS else None

        gate_eval = eval_subset(eval_rows, rare_set | frequent_set)
        (self.gate_prep, self.gate_model, self.gate_iterations, self.gate_classes) = _fit_any(
            algorithm, "classification", dict(self.parameters), x.iloc[fit_rows],
            gate_labels.iloc[fit_rows],
            x.iloc[gate_eval] if gate_eval is not None else None,
            gate_labels.iloc[gate_eval] if gate_eval is not None else None,
            x, None, self._categorical_columns, threads=threads, seed=seed,
            optimize_macro_f1=optimize_macro_f1,
            sample_weight=weights(gate_labels.iloc[fit_rows]))
        rare_eval = eval_subset(eval_rows, rare_set)
        (self.rare_prep, self.rare_model, self.rare_iterations, self.rare_classes) = _fit_any(
            algorithm, "classification", dict(self.parameters), x.iloc[rare_rows],
            labels.iloc[rare_rows],
            x.iloc[rare_eval] if rare_eval is not None else None,
            labels.iloc[rare_eval] if rare_eval is not None else None,
            x, None, self._categorical_columns, threads=threads, seed=seed,
            optimize_macro_f1=optimize_macro_f1,
            sample_weight=weights(labels.iloc[rare_rows]))
        frequent_eval = eval_subset(eval_rows, frequent_set)
        (self.frequent_prep, self.frequent_model, self.frequent_iterations,
         self.frequent_classes) = _fit_any(
            algorithm, "classification", dict(self.parameters), x.iloc[frequent_rows],
            labels.iloc[frequent_rows],
            x.iloc[frequent_eval] if frequent_eval is not None else None,
            labels.iloc[frequent_eval] if frequent_eval is not None else None,
            x, None, self._categorical_columns, threads=threads, seed=seed,
            optimize_macro_f1=optimize_macro_f1,
            sample_weight=weights(labels.iloc[frequent_rows]))
        self._gate_position = {name: index for index, name in enumerate(self.gate_classes)}
        self._rare_position = {name: index for index, name in enumerate(self.rare_classes)}
        self._frequent_position = {name: index
                                   for index, name in enumerate(self.frequent_classes)}
        self.total_iterations = int(self.gate_iterations + self.rare_iterations
                                    + self.frequent_iterations)
        self.info.update(gate_iterations=int(self.gate_iterations),
                         rare_iterations=int(self.rare_iterations),
                         frequent_iterations=int(self.frequent_iterations))

    def _combine(self, gate_matrix, rare_matrix, frequent_matrix):
        """gate * expert probabilities on the global class column order."""
        rows = gate_matrix.shape[0]
        gate_rare = gate_matrix[:, self._gate_position["rare"]].astype("float64")
        combined = np.zeros((rows, len(self.classes)), dtype="float64")
        for index, name in enumerate(self.classes):
            position = self._rare_position.get(name)
            if position is not None:
                combined[:, index] += gate_rare * rare_matrix[:, position]
            position = self._frequent_position.get(name)
            if position is not None:
                combined[:, index] += (1.0 - gate_rare) * frequent_matrix[:, position]
        total = combined.sum(axis=1, keepdims=True)
        return combined / np.maximum(total, 1e-12)

    def predict_frame(self, frame):
        """Any frame with the training columns -> aligned probability matrix."""
        if not self.info.get("active"):
            raise RuntimeError("two-stage classifier is inactive")
        gate, _ = _predict_any(self.algorithm, "classification",
                               self.gate_prep, self.gate_model, frame)
        rare, _ = _predict_any(self.algorithm, "classification",
                               self.rare_prep, self.rare_model, frame)
        frequent, _ = _predict_any(self.algorithm, "classification",
                                   self.frequent_prep, self.frequent_model, frame)
        return self._combine(gate, rare, frequent)

    def predict_rows(self, x, rows):
        """Rows of the training frame -> aligned probability matrix."""
        return self.predict_frame(x.iloc[np.asarray(list(rows), dtype=int)])

    def refit_full(self, x, labels, xt):
        """Refit gate/experts on all rows; returns test probabilities aligned."""
        if not self.info.get("active"):
            raise RuntimeError("two-stage classifier is inactive")
        labels = pd.Series(labels).astype(str).reset_index(drop=True)
        parameters = dict(self.parameters)
        key = _iterations_key(self.algorithm)
        rare_set, frequent_set = set(self.rare), set(self.frequent)
        gate_labels = labels.map(lambda value: "rare" if value in rare_set else "frequent")
        rare_rows = np.flatnonzero(np.isin(labels.to_numpy(), list(rare_set)))
        frequent_rows = np.flatnonzero(np.isin(labels.to_numpy(), list(frequent_set)))
        from .algorithms import power_class_weights

        def weights(subset_labels):
            if self._class_weight_power <= 0:
                return None
            return power_class_weights(subset_labels, self._class_weight_power)

        fixed = dict(parameters)
        if key and self.info.get("gate_iterations"):
            fixed[key] = int(round((self.info["gate_iterations"]
                                    + self.info["rare_iterations"]
                                    + self.info["frequent_iterations"]) / 3.0))
        (self.gate_prep, self.gate_model, _, self.gate_classes) = _fit_any(
            self.algorithm, "classification", fixed, x, gate_labels, None, None,
            x, xt, self._categorical_columns, threads=self._threads, seed=self._seed,
            optimize_macro_f1=self._optimize_macro_f1,
            sample_weight=weights(gate_labels))
        (self.rare_prep, self.rare_model, _, self.rare_classes) = _fit_any(
            self.algorithm, "classification", fixed, x.iloc[rare_rows],
            labels.iloc[rare_rows], None, None, x, xt,
            self._categorical_columns, threads=self._threads, seed=self._seed,
            optimize_macro_f1=self._optimize_macro_f1,
            sample_weight=weights(labels.iloc[rare_rows]))
        (self.frequent_prep, self.frequent_model, _, self.frequent_classes) = _fit_any(
            self.algorithm, "classification", fixed, x.iloc[frequent_rows],
            labels.iloc[frequent_rows], None, None, x, xt,
            self._categorical_columns, threads=self._threads, seed=self._seed,
            optimize_macro_f1=self._optimize_macro_f1,
            sample_weight=weights(labels.iloc[frequent_rows]))
        self._gate_position = {name: index for index, name in enumerate(self.gate_classes)}
        self._rare_position = {name: index for index, name in enumerate(self.rare_classes)}
        self._frequent_position = {name: index
                                   for index, name in enumerate(self.frequent_classes)}
        return self.predict_frame(xt)
