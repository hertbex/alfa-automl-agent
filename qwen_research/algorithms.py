"""Algorithm registry: several ML families with strict parameter contracts.

Every family trains from scratch on the supplied data; no pretrained weights,
downloads or generated code. Availability is probed by actually importing the
library, so an algorithm that cannot load in the current environment (for
example LightGBM without an OpenMP runtime) is never offered to the planner.
"""
from __future__ import annotations

import math
import threading


class AlgorithmError(ValueError):
    pass


_BOOL = "boolean"
_OPTIONS = {
    "add_missing_count": {"task_types": ("regression", "classification"), "type": _BOOL},
    "log_target": {"task_types": ("regression",), "type": _BOOL},
    "auto_class_weights": {"task_types": ("classification",),
                           "values": (None, "Balanced", "SqrtBalanced")},
    "class_weighting": {"task_types": ("classification",),
                        "values": (None, "balanced", "sqrt")},
    "class_weight_power": {"task_types": ("classification",),
                           "bounds": (0.0, 1.0)},
    "target_winsor_q": {"task_types": ("regression",),
                        "bounds": (0.9, 1.0)},
    "robust_loss": {"task_types": ("regression",),
                    "values": (None, "huber", "quantile")},
    "robust_delta": {"task_types": ("regression",),
                     "bounds": (0.05, 5.0)},
    "quantile_alpha": {"task_types": ("regression",),
                       "bounds": (0.1, 0.9)},
    "panel_two_stage": {"task_types": ("regression",), "type": _BOOL},
    "classification_two_stage": {"task_types": ("classification",), "type": _BOOL},
    "residual_prior": {"task_types": ("regression",), "type": _BOOL},
    "feature_blocks": {"task_types": ("regression", "classification"),
                       "items": ("symmetric_pairs", "panel_target_stats",
                                 "group_numeric_stats", "missing_group_stats",
                                 "panel_keys_v2", "panel_bayes_v2", "panel_lags_v2", "classification_v2",
                  "duplicate_multiplicity", "symmetric_pairs_v2", "quasi_frequency")},
}

# iterations_key fixes the number of rounds/epochs when refitting on the full
# data (None when the family has no such knob).
FAMILIES = {
    "catboost": {
        "library": "catboost", "task_types": ("regression", "classification"),
        "iterations_key": "iterations",
        "defaults": {"iterations": 400, "depth": 6, "learning_rate": 0.07,
                     "l2_leaf_reg": 3.0, "add_missing_count": True, "log_target": False},
        "bounds": {"iterations": (50, 3000, int), "depth": (3, 10, int),
                   "learning_rate": (0.005, 0.3, float), "l2_leaf_reg": (0.1, 100., float),
                   "random_strength": (0., 10., float), "bagging_temperature": (0., 5., float),
                   "rsm": (0.5, 1., float), "border_count": (32, 254, int)},
        "required": ("iterations", "depth", "learning_rate", "l2_leaf_reg"),
        "options": ("auto_class_weights", "class_weight_power",
                    "robust_loss", "robust_delta", "quantile_alpha")},
    "lightgbm": {
        "library": "lightgbm", "task_types": ("regression", "classification"),
        "iterations_key": "n_estimators",
        "defaults": {"n_estimators": 500, "num_leaves": 63, "learning_rate": 0.05,
                     "min_child_samples": 20, "add_missing_count": False, "log_target": False},
        "bounds": {"n_estimators": (20, 4000, int), "num_leaves": (7, 255, int),
                   "learning_rate": (0.005, 0.3, float), "min_child_samples": (5, 200, int),
                   "feature_fraction": (0.5, 1.0, float), "bagging_fraction": (0.5, 1.0, float),
                   "reg_lambda": (0.0, 100.0, float)},
        "required": ("n_estimators", "num_leaves", "learning_rate", "min_child_samples"),
        "options": ("class_weighting", "class_weight_power",
                    "robust_loss", "robust_delta", "quantile_alpha")},
    "xgboost": {
        "library": "xgboost", "task_types": ("regression", "classification"),
        "iterations_key": "n_estimators",
        "defaults": {"n_estimators": 500, "max_depth": 6, "learning_rate": 0.05,
                     "add_missing_count": False, "log_target": False},
        "bounds": {"n_estimators": (20, 4000, int), "max_depth": (2, 12, int),
                   "learning_rate": (0.005, 0.3, float), "subsample": (0.5, 1.0, float),
                   "colsample_bytree": (0.5, 1.0, float), "reg_lambda": (0.0, 100.0, float),
                   "min_child_weight": (1, 50, int)},
        "required": ("n_estimators", "max_depth", "learning_rate"),
        "options": ("class_weight_power", "robust_loss", "robust_delta", "quantile_alpha")},
    "hist_gradient_boosting": {
        "library": "sklearn", "task_types": ("regression", "classification"),
        "iterations_key": "max_iter",
        "defaults": {"max_iter": 400, "learning_rate": 0.06, "add_missing_count": False,
                     "log_target": False},
        "bounds": {"max_iter": (20, 2000, int), "learning_rate": (0.005, 0.3, float),
                   "max_leaf_nodes": (7, 127, int), "min_samples_leaf": (5, 200, int),
                   "l2_regularization": (0.0, 100.0, float)},
        "required": ("max_iter", "learning_rate"),
        "options": ("class_weighting",)},
    "random_forest": {
        "library": "sklearn", "task_types": ("regression", "classification"),
        "iterations_key": None,
        "defaults": {"n_estimators": 400, "max_depth": 16, "add_missing_count": False,
                     "log_target": False},
        "bounds": {"n_estimators": (50, 1500, int), "max_depth": (2, 32, int),
                   "min_samples_leaf": (1, 50, int), "max_features": (0.2, 1.0, float)},
        "required": ("n_estimators", "max_depth"),
        "options": ("class_weighting",)},
    "linear": {
        "library": "sklearn", "task_types": ("regression", "classification"),
        "iterations_key": None,
        "defaults": {"regularization": 1.0, "add_missing_count": False, "log_target": False},
        "bounds": {"regularization": (0.0001, 100.0, float)},
        "required": ("regularization",),
        "options": ("class_weighting",)},
    "mlp_torch": {
        "library": "torch", "task_types": ("regression", "classification"),
        "iterations_key": "epochs",
        "defaults": {"hidden_size": 128, "depth": 2, "dropout": 0.1,
                     "learning_rate": 0.001, "epochs": 40, "batch_size": 256,
                     "add_missing_count": False, "log_target": False},
        "bounds": {"hidden_size": (16, 512, int), "depth": (1, 6, int),
                   "dropout": (0.0, 0.6, float), "learning_rate": (0.0001, 0.1, float),
                   "weight_decay": (0.0, 0.1, float), "epochs": (5, 200, int),
                   "batch_size": (32, 1024, int)},
        "required": ("hidden_size", "depth", "dropout", "learning_rate"),
        "options": ("class_weighting",)},
}

CATBOOST = "catboost"
GENERIC_OPTIONS = ("add_missing_count", "log_target", "feature_blocks",
                   "target_winsor_q", "panel_two_stage",
                   "classification_two_stage", "residual_prior")
_available = {}
_available_lock = threading.Lock()


def algorithm_available(name):
    """Import the family library once; a broken import means unavailable."""
    family = FAMILIES.get(name)
    if family is None:
        raise AlgorithmError("Unknown algorithm: " + str(name))
    library = family["library"]
    with _available_lock:
        if library not in _available:
            try:
                if library == "sklearn":
                    import sklearn  # noqa: F401
                else:
                    __import__(library)
                _available[library] = True
            except Exception:
                _available[library] = False
        return _available[library]


def available_algorithms():
    return [name for name in FAMILIES if algorithm_available(name)]


def validate_parameters(algorithm, raw, task_type, *, require_full=False):
    """Validate a proposal against the family contract; returns the full config."""
    family = FAMILIES.get(algorithm)
    if family is None:
        raise AlgorithmError("Unknown algorithm: " + str(algorithm))
    if task_type not in family["task_types"]:
        raise AlgorithmError(f"{algorithm} does not support {task_type}")
    options = set(family["options"]) | set(GENERIC_OPTIONS)
    if not isinstance(raw, dict) or set(raw) - (set(family["bounds"]) | options):
        raise AlgorithmError(f"Unsupported {algorithm} parameter; use the allowed parameter schema")
    if require_full and set(family["required"]) - set(raw):
        raise AlgorithmError("Return a complete configuration: "
                             + ", ".join(family["required"]) + " are required")
    result = dict(family["defaults"])
    for key, value in raw.items():
        if key in family["bounds"]:
            low, high, kind = family["bounds"][key]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not low <= value <= high
                    or (kind is int and int(value) != value)):
                raise AlgorithmError(f"{algorithm} parameter outside allowed bounds: {key}")
            result[key] = kind(value)
        else:
            spec = _OPTIONS[key]
            if "values" in spec:
                if value not in spec["values"]:
                    raise AlgorithmError(f"Invalid {key}")
                if value is not None and task_type not in spec["task_types"]:
                    raise AlgorithmError(f"Option {key} requires one of {spec['task_types']}")
                result[key] = value
            elif "items" in spec:
                allowed_items = set(spec["items"])
                if (not isinstance(value, (list, tuple)) or not value
                        or len(set(value)) != len(value)
                        or any(item not in allowed_items for item in value)):
                    raise AlgorithmError(f"Invalid {key}: choose unique blocks from "
                                         + ", ".join(spec["items"]))
                result[key] = list(value)
            elif "bounds" in spec:
                low, high = spec["bounds"]
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or not low <= value <= high):
                    raise AlgorithmError(f"{key} outside allowed bounds {low}..{high}")
                if task_type not in spec["task_types"]:
                    raise AlgorithmError(f"Option {key} requires one of {spec['task_types']}")
                result[key] = float(value)
            elif type(value) is not bool:
                raise AlgorithmError(f"Invalid transform option: {key}")
            elif value and task_type not in spec["task_types"]:
                raise AlgorithmError(f"Option {key} requires one of {spec['task_types']}")
            else:
                result[key] = value
    return result


def algorithm_schemas(names=None):
    """Prompt-facing description of the requested families."""
    schemas = {}
    for name, family in FAMILIES.items():
        if names is not None and name not in names:
            continue
        schema = {
            "required": list(family["required"]),
            "bounds": {key: {"min": low, "max": high, "type": kind.__name__}
                       for key, (low, high, kind) in family["bounds"].items()},
            "task_types": list(family["task_types"]),
        }
        options = {}
        for key in tuple(family["options"]) + GENERIC_OPTIONS:
            options[key] = _OPTIONS[key]
        schema["options"] = options
        schemas[name] = schema
    return schemas


def _string_values(series):
    """Robust category conversion: NaN/None become the explicit missing level."""
    return series.fillna("__MISSING__").astype(str)


def _class_weights(labels, mode):
    """Class weights from fit labels only; None disables weighting."""
    if mode not in ("balanced", "sqrt"):
        return None
    counts = labels.value_counts()
    total = len(labels)
    if mode == "balanced":
        return {str(label): float(total) / (len(counts) * int(count)) for label, count in counts.items()}
    return {str(label): float(math.sqrt(total / (len(counts) * int(count)))) for label, count in counts.items()}


class TablePreprocessor:
    """Deterministic raw-frame transformation shared by non-CatBoost families.

    Categorical codes come from the values seen during fit (train frames plus
    the supplied test frame; target-independent); unseen values map to a
    dedicated code. Medians, scaler and one-hot statistics use the fit rows
    only, so evaluation rows never shape the preprocessing.
    """

    def __init__(self, categorical_columns, *, category_dtype=False, impute=False,
                 scale=False, onehot=False):
        self.categorical_columns = list(categorical_columns)
        self.category_dtype = category_dtype
        self.impute = impute
        self.scale = scale
        self.onehot = onehot
        self.categories = {}
        self.medians = {}
        self.numeric_columns = []
        self.scaler = None
        self.encoder = None

    def fit(self, stats_frame, category_frames):
        import pandas as pd
        self.numeric_columns = [c for c in stats_frame if c not in self.categorical_columns]
        if self.categorical_columns:
            combined = pd.concat([frame[self.categorical_columns] for frame in category_frames],
                                 ignore_index=True)
            for column in self.categorical_columns:
                self.categories[column] = sorted(pd.unique(_string_values(combined[column])).tolist())
        if self.numeric_columns and (self.impute or self.scale):
            self.medians = {}
            for column in self.numeric_columns:
                median = float(stats_frame[column].median())
                self.medians[column] = median if math.isfinite(median) else 0.0
        if self.numeric_columns and self.scale:
            from sklearn.preprocessing import StandardScaler
            self.scaler = StandardScaler().fit(self._numeric_matrix(stats_frame))
        if self.onehot:
            from sklearn.preprocessing import OneHotEncoder
            self.encoder = OneHotEncoder(min_frequency=25, handle_unknown="ignore",
                                         sparse_output=False)
            self.encoder.fit(_string_values(stats_frame[self.categorical_columns]))
        return self

    def _numeric_matrix(self, frame):
        import numpy as np
        matrix = frame[self.numeric_columns].to_numpy(dtype="float64").copy()
        if self.impute:
            for position, column in enumerate(self.numeric_columns):
                values = matrix[:, position]
                values[~np.isfinite(values)] = self.medians[column]
        if self.scale and self.scaler is not None:
            matrix = self.scaler.transform(matrix)
        return matrix

    def transform(self, frame):
        """Return a model-ready DataFrame (category dtype) or float matrix."""
        import numpy as np
        import pandas as pd
        if self.category_dtype:
            data = {}
            for column in frame.columns:
                if column in self.categorical_columns:
                    dtype = pd.CategoricalDtype(categories=self.categories[column])
                    data[column] = _string_values(frame[column]).astype(dtype)
                else:
                    data[column] = frame[column].astype("float64")
            return pd.DataFrame(data, index=frame.index, columns=list(frame.columns))
        numeric_matrix = self._numeric_matrix(frame) if self.numeric_columns else None
        if self.onehot:
            encoded = self.encoder.transform(_string_values(frame[self.categorical_columns]))
            if numeric_matrix is not None:
                return np.hstack([numeric_matrix, encoded])
            return encoded
        columns = []
        for column in frame.columns:
            if column in self.categorical_columns:
                mapping = {value: float(index) for index, value in enumerate(self.categories[column])}
                codes = _string_values(frame[column]).map(mapping).to_numpy(dtype="float64")
                columns.append(np.where(np.isnan(codes), -1.0, codes))
            else:
                position = self.numeric_columns.index(column)
                columns.append(numeric_matrix[:, position])
        if not columns:
            return np.empty((len(frame), 0))
        return np.column_stack(columns)


_PREPROCESSING = {
    "lightgbm": {"category_dtype": True},
    "xgboost": {"category_dtype": True},
    "hist_gradient_boosting": {},
    "random_forest": {"impute": True},
    "linear": {"impute": True, "scale": True, "onehot": True},
    "mlp_torch": {"impute": True, "scale": True},
}


def _fit_lightgbm(kind, xtr, ytr, xva, yva, params, threads, seed, optimize_macro_f1,
                  sample_weight=None, target_metric=None):
    import lightgbm as lgb
    weights = _class_weights(ytr, params.get("class_weighting")) if kind == "classification" else None
    common = {"n_estimators": params["n_estimators"], "num_leaves": params["num_leaves"],
              "learning_rate": params["learning_rate"],
              "min_child_samples": params["min_child_samples"],
              "random_state": seed, "n_jobs": threads, "verbosity": -1}
    for key in ("feature_fraction", "bagging_fraction", "reg_lambda"):
        if key in params:
            common[key] = params[key]
    if kind == "regression":
        if target_metric is not None:
            evaluation_metric = {"RMSE": "l2", "R2": "l2", "MAE": "l1"}.get(target_metric)
            if evaluation_metric is None:
                raise AlgorithmError("Unsupported LightGBM stopping metric: " + str(target_metric))
            # Explicit metric disables objective-dependent defaults (including
            # robust objectives); only the requested target selects iterations.
            common["metric"] = evaluation_metric
        # Robust objectives for heavy right tails; delta/alpha come from the
        # validated contract and map to LightGBM's own objective parameters.
        loss = params.get("robust_loss")
        if loss == "huber":
            common["objective"] = "huber"
            common["alpha"] = float(params.get("robust_delta", 0.9))
        elif loss == "quantile":
            common["objective"] = "quantile"
            common["alpha"] = float(params.get("quantile_alpha", 0.5))
    constructor = lgb.LGBMRegressor if kind == "regression" else lgb.LGBMClassifier
    if kind == "classification":
        common["class_weight"] = weights
    model = constructor(**common)
    fit_common = {"sample_weight": sample_weight} if sample_weight is not None else {}
    if xva is not None:
        metric = (evaluation_metric if target_metric is not None else "l1") if kind == "regression" else None
        model.fit(xtr, ytr, eval_set=[(xva, yva)], eval_metric=metric,
                  callbacks=[lgb.early_stopping(80, verbose=False,
                     first_metric_only=kind == "regression" and target_metric is not None)], **fit_common)
        # LightGBM best_iteration_ is already a count, unlike XGBoost's
        # zero-based best_iteration. Preserve the classification path here.
        return model, int(model.best_iteration_) + (1 if kind == "classification" else 0)
    model.fit(xtr, ytr, **fit_common)
    return model, params["n_estimators"]


def _fit_xgboost(kind, xtr, ytr, xva, yva, params, threads, seed, optimize_macro_f1,
                 sample_weight=None):
    from xgboost import XGBClassifier, XGBRegressor
    common = {"n_estimators": params["n_estimators"], "max_depth": params["max_depth"],
              "learning_rate": params["learning_rate"], "random_state": seed,
              "n_jobs": threads, "tree_method": "hist", "enable_categorical": True}
    for key in ("subsample", "colsample_bytree", "reg_lambda", "min_child_weight"):
        if key in params:
            common[key] = params[key]
    if xva is not None:
        common["early_stopping_rounds"] = 80
    if kind == "regression":
        # Robust objectives for heavy right tails, mirroring the CatBoost and
        # LightGBM robust_loss option on xgboost's own objective names.
        loss = params.get("robust_loss")
        if loss == "huber":
            common["objective"] = "reg:pseudohubererror"
            common["huber_slope"] = float(params.get("robust_delta", 1.0))
        elif loss == "quantile":
            common["objective"] = "reg:quantileerror"
            common["quantile_alpha"] = float(params.get("quantile_alpha", 0.5))
    # Recent xgboost releases require numeric class indices; encode and restore.
    classes = None
    if kind == "classification":
        classes = sorted(ytr.unique())
        index = {label: position for position, label in enumerate(classes)}
        ytr = ytr.map(index)
        yva = yva.map(index) if yva is not None else None
    model = (XGBRegressor if kind == "regression" else XGBClassifier)(**common)
    fit_common = {"sample_weight": sample_weight} if sample_weight is not None else {}
    if xva is not None:
        model.fit(xtr, ytr, eval_set=[(xva, yva)], verbose=False, **fit_common)
        best = getattr(model, "best_iteration", None)
        best_iterations = int(best) + 1 if best is not None else params["n_estimators"]
    else:
        model.fit(xtr, ytr, **fit_common)
        best_iterations = params["n_estimators"]
    if classes is not None:
        model.automl_classes_ = list(classes)
    return model, best_iterations


def _fit_hist_gradient_boosting(kind, xtr, ytr, xva, yva, params, threads, seed, optimize_macro_f1):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    weights = _class_weights(ytr, params.get("class_weighting")) if kind == "classification" else None
    if kind == "classification" and params.get("class_weighting") == "balanced":
        weights = "balanced"
    common = {"max_iter": params["max_iter"], "learning_rate": params["learning_rate"],
              "random_state": seed, "early_stopping": False}
    for key in ("max_leaf_nodes", "min_samples_leaf", "l2_regularization"):
        if key in params:
            common[key] = params[key]
    if kind == "regression":
        model = HistGradientBoostingRegressor(**common)
    else:
        model = HistGradientBoostingClassifier(class_weight=weights, **common)
    model.fit(xtr, ytr)
    return model, None


def _fit_random_forest(kind, xtr, ytr, xva, yva, params, threads, seed, optimize_macro_f1):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    weights = _class_weights(ytr, params.get("class_weighting")) if kind == "classification" else None
    if kind == "classification" and params.get("class_weighting") == "balanced_subsample":
        weights = "balanced_subsample"
    common = {"n_estimators": params["n_estimators"], "max_depth": params["max_depth"],
              "random_state": seed, "n_jobs": threads}
    for key in ("min_samples_leaf", "max_features"):
        if key in params:
            common[key] = params[key]
    if kind == "regression":
        model = RandomForestRegressor(**common)
    else:
        model = RandomForestClassifier(class_weight=weights, **common)
    model.fit(xtr, ytr)
    return model, None


def _fit_linear(kind, xtr, ytr, xva, yva, params, threads, seed, optimize_macro_f1):
    from sklearn.linear_model import LogisticRegression, Ridge
    if kind == "regression":
        model = Ridge(alpha=params["regularization"])
    else:
        weights = None
        if params.get("class_weighting") == "balanced":
            weights = "balanced"
        elif params.get("class_weighting") == "sqrt":
            weights = _class_weights(ytr, "sqrt")
        model = LogisticRegression(C=1.0 / params["regularization"], max_iter=2000,
                                   class_weight=weights)
    model.fit(xtr, ytr)
    return model, None


class _MLP:
    """Plain torch MLP rebuilt from a saved config; never pickled as a module."""

    @staticmethod
    def build(config):
        import torch

        class Network(torch.nn.Module):
            def __init__(self, input_dim, hidden_size, depth, dropout, num_outputs):
                super().__init__()
                layers = []
                width = input_dim
                for _ in range(depth):
                    layers += [torch.nn.Linear(width, hidden_size), torch.nn.ReLU(),
                               torch.nn.Dropout(dropout)]
                    width = hidden_size
                layers.append(torch.nn.Linear(width, num_outputs))
                self.network = torch.nn.Sequential(*layers)

            def forward(self, batch):
                return self.network(batch)

        return Network(config["input_dim"], config["hidden_size"], config["depth"],
                       config["dropout"], config["num_outputs"])


def _fit_mlp_torch(kind, xtr, ytr, xva, yva, params, threads, seed, optimize_macro_f1):
    import numpy as np
    import torch
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    classes = sorted(ytr.unique()) if kind == "classification" else None
    if kind == "classification":
        index = {label: position for position, label in enumerate(classes)}
        target = torch.as_tensor([index[str(label)] for label in ytr], dtype=torch.long)
        num_outputs = len(classes)
        weights = None
        if params.get("class_weighting") == "sqrt":
            weight_values = _class_weights(ytr, "sqrt")
            weights = torch.as_tensor([weight_values[str(label)] for label in classes],
                                      dtype=torch.float32)
    else:
        target = torch.as_tensor(ytr.to_numpy(dtype="float64"), dtype=torch.float32)
        num_outputs = 1
    features = torch.as_tensor(np.array(xtr, dtype="float32"))
    config = {"input_dim": features.shape[1], "hidden_size": params["hidden_size"],
              "depth": params["depth"], "dropout": params["dropout"], "num_outputs": num_outputs}
    network = _MLP.build(config)
    criterion = (torch.nn.MSELoss() if kind == "regression"
                 else torch.nn.CrossEntropyLoss(weight=weights))
    optimizer = torch.optim.AdamW(network.parameters(), lr=params["learning_rate"],
                                  weight_decay=params.get("weight_decay", 0.0))
    batch_size = int(params["batch_size"])
    generator = torch.Generator().manual_seed(seed)
    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    stale = 0
    validation = None
    if xva is not None:
        validation_features = torch.as_tensor(np.array(xva, dtype="float32"))
        if kind == "classification":
            validation_target = torch.as_tensor(
                [index[str(label)] for label in yva], dtype=torch.long)
        else:
            validation_target = torch.as_tensor(yva.to_numpy(dtype="float64"), dtype=torch.float32)
        validation = (validation_features, validation_target)
    for epoch in range(int(params["epochs"])):
        network.train()
        order = torch.randperm(len(features), generator=generator)
        for start in range(0, len(features), batch_size):
            chunk = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = criterion(network(features[chunk]),
                             target[chunk] if kind == "classification" else target[chunk].view(-1, 1))
            loss.backward()
            optimizer.step()
        if validation is not None:
            network.eval()
            with torch.no_grad():
                estimate = criterion(network(validation[0]),
                                     validation[1] if kind == "classification"
                                     else validation[1].view(-1, 1)).item()
            if estimate + 1e-6 < best_loss:
                best_loss, best_epoch, stale = estimate, epoch, 0
                best_state = {key: value.detach().clone() for key, value in network.state_dict().items()}
            else:
                stale += 1
                if stale >= 12:
                    break
    if best_state is not None:
        network.load_state_dict(best_state)
    return {"config": config, "state": network.state_dict(), "classes": classes,
            "task_type": kind}, (best_epoch + 1 if validation is not None else int(params["epochs"]))


_FITTERS = {
    "lightgbm": _fit_lightgbm,
    "xgboost": _fit_xgboost,
    "hist_gradient_boosting": _fit_hist_gradient_boosting,
    "random_forest": _fit_random_forest,
    "linear": _fit_linear,
    "mlp_torch": _fit_mlp_torch,
}


def power_class_weights(labels, power):
    """Smoothed class weights (N/(K*N_c))^power per row, normalized to mean 1.

    Power 0.3-0.6 typically recovers recall on rare classes under Macro F1
    without destroying the dominant classes, unlike full 'balanced' weights.
    """
    import numpy as np
    values = np.asarray([str(value) for value in labels], dtype=object)
    classes, counts = np.unique(values, return_counts=True)
    if len(classes) < 2 or counts.max() / max(counts.min(), 1) < 2.2:
        return None
    weight_map = {label: float((len(values) / (len(classes) * max(count, 1))) ** power)
                  for label, count in zip(classes, counts)}
    weights = np.asarray([weight_map[value] for value in values], dtype="float64")
    return weights / weights.mean()


def prepare_and_fit(algorithm, kind, parameters, x_fit, y_fit, x_valid, y_valid,
                    x_all, x_test, categorical_columns, *, threads, seed,
                    optimize_macro_f1, sample_weight=None, target_metric=None):
    """Fit a non-CatBoost family; returns (preprocessor, model, best_iterations).

    `parameters` must already be a validated full configuration; transform
    options (add_missing_count/log_target/feature_blocks) are handled by the
    caller. `sample_weight` (per-fit-row, from class_weight_power) is applied
    by families that support it and ignored elsewhere.
    """
    if algorithm not in _FITTERS:
        raise AlgorithmError(algorithm + " is not a generic registered family")
    prep = TablePreprocessor(categorical_columns, **_PREPROCESSING[algorithm]).fit(
        x_fit, (x_all, x_test))
    xtr = prep.transform(x_fit)
    xva = prep.transform(x_valid) if x_valid is not None else None
    fitter = _FITTERS[algorithm]
    if algorithm in ("lightgbm", "xgboost"):
        metric_kwargs = {"target_metric": target_metric} if algorithm == "lightgbm" else {}
        model, best_iterations = fitter(kind, xtr, y_fit, xva, y_valid,
                                        parameters, threads, seed, optimize_macro_f1,
                                        sample_weight=sample_weight, **metric_kwargs)
    else:
        model, best_iterations = fitter(kind, xtr, y_fit, xva, y_valid,
                                        parameters, threads, seed, optimize_macro_f1)
    return prep, model, best_iterations


def predict_family(algorithm, kind, model, matrix):
    """Matrix -> predictions: floats for regression, string labels otherwise."""
    import numpy as np
    if algorithm == "mlp_torch":
        import torch
        network = _MLP.build(model["config"])
        network.load_state_dict(model["state"])
        network.eval()
        outputs = []
        with torch.no_grad():
            features = torch.as_tensor(np.array(matrix, dtype="float32"))
            for start in range(0, len(features), 4096):
                outputs.append(network(features[start:start + 4096]).numpy())
        raw = np.concatenate([output.reshape(len(output), -1) for output in outputs], axis=0)
        if kind == "classification":
            positions = raw.argmax(axis=1)
            return np.asarray([str(model["classes"][position]) for position in positions])
        return raw.reshape(-1).astype("float64")
    prediction = model.predict(matrix)
    if kind == "classification":
        classes = getattr(model, "automl_classes_", None)
        if classes is not None:
            prediction = [classes[int(value)] for value in prediction]
        return np.asarray([str(value) for value in prediction])
    return np.asarray(prediction, dtype="float64").reshape(-1)


def predict_proba_family(algorithm, kind, model, matrix):
    """Matrix -> (class-probability matrix, class list in column order).

    Probabilities feed ROC-AUC/LogLoss scoring, OOF storage and ensembling.
    Column order is always reported explicitly and must be aligned through
    metrics.align_probability_matrix before mixing with other models.
    """
    import numpy as np
    if kind != "classification":
        raise AlgorithmError("Probability predictions require a classification task")
    if algorithm == "mlp_torch":
        import torch
        network = _MLP.build(model["config"])
        network.load_state_dict(model["state"])
        network.eval()
        outputs = []
        with torch.no_grad():
            features = torch.as_tensor(np.array(matrix, dtype="float32"))
            for start in range(0, len(features), 4096):
                outputs.append(network(features[start:start + 4096]).numpy())
        raw = np.concatenate([output.reshape(len(output), -1) for output in outputs], axis=0)
        shifted = raw - raw.max(axis=1, keepdims=True)
        weights = np.exp(shifted)
        return weights / weights.sum(axis=1, keepdims=True), [str(value) for value in model["classes"]]
    if not hasattr(model, "predict_proba"):
        raise AlgorithmError(algorithm + " does not expose a probability output")
    probabilities = np.asarray(model.predict_proba(matrix), dtype="float64")
    classes = getattr(model, "automl_classes_", None)
    if classes is None:
        classes = getattr(model, "classes_", None)
    if classes is None:
        classes = list(range(probabilities.shape[1]))
    return probabilities, [str(value) for value in classes]


class TabularBundle:
    """Saved non-CatBoost model: preprocessing plus the fitted estimator."""

    def __init__(self, algorithm, task_type, prep, model, classes, feature_columns,
                 categorical_columns, log_target=False, add_missing_count=False):
        self.algorithm = algorithm
        self.task_type = task_type
        self.prep = prep
        self.model = model
        self.classes = None if classes is None else [str(value) for value in classes]
        self.feature_columns = list(feature_columns)
        self.categorical_columns = list(categorical_columns)
        self.log_target = log_target
        self.add_missing_count = add_missing_count

    @property
    def classes_(self):
        """sklearn-style alias for the saved class list."""
        return self.classes

    def predict(self, frame):
        matrix = self.prep.transform(frame[self.feature_columns])
        return predict_family(self.algorithm, self.task_type, self.model, matrix)

    def predict_proba(self, frame):
        """Frame -> (class-probability matrix, classes in bundle column order)."""
        matrix = self.prep.transform(frame[self.feature_columns])
        probabilities, classes = predict_proba_family(self.algorithm, self.task_type,
                                                      self.model, matrix)
        from .metrics import align_probability_matrix
        if self.classes:
            probabilities = align_probability_matrix(probabilities, classes, self.classes)
            return probabilities, list(self.classes)
        return probabilities, classes


def save_model_bundle(path, *, algorithm, task_type, prep, model, classes, feature_columns,
                      categorical_columns, log_target=False, add_missing_count=False):
    import joblib
    bundle = TabularBundle(algorithm, task_type, prep, model, classes, feature_columns,
                           categorical_columns, log_target=log_target,
                           add_missing_count=add_missing_count)
    joblib.dump(bundle, path)
    return bundle
