"""Universal feature blocks for the tabular trainer (no dataset names).

Every operator is driven by statistical or name-shape triggers so the same
code works on public and hidden private tasks:
- symmetric_pairs: ratio/difference/sum for columns whose names form mirrored
  pairs (s*/d*, src_*/dst_*, *_min_*/ *_max_*, heating_*/cooling_*, in_*/out_*);
- panel_target_stats: when a time-like factor exists and rows repeat a
  composite entity key, smoothed out-of-fold target statistics per entity
  (mean/count for regression, per-class rates for classification). Every
  development row only sees statistics computed without its own fold; test
  and audit rows use all development rows. The audit holdout never
  contributes to any statistic;
- group_numeric_stats: group z-scores of the most target-associated numerics
  inside the most granular categorical columns (target-free, computed over
  train+test);
- missing_group_stats: was-missing flags and group-median-filled copies of
  the most-missing numerics.

Blocks are strictly additive float32 columns: the submission contract, id
handling and categorical plumbing are unaffected.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

FEATURE_BLOCKS = ("symmetric_pairs", "panel_target_stats",
                  "group_numeric_stats", "missing_group_stats",
                  "panel_keys_v2", "panel_bayes_v2", "panel_lags_v2", "classification_v2",
                  "duplicate_multiplicity", "symmetric_pairs_v2", "quasi_frequency")

_PAIR_PATTERNS = (
    (r"^s([a-z0-9_]+)$", r"d\1"),
    (r"^src_([a-z0-9_]+)$", r"dst_\1"),
    (r"([a-z0-9_]+)_src_([a-z0-9_]+)$", r"\1_dst_\2"),
    (r"([a-z0-9_]+)_src$", r"\1_dst"),
    (r"([a-z0-9_]+)_min_([a-z0-9_]+)$", r"\1_max_\2"),
    (r"^min_([a-z0-9_]+)$", r"max_\1"),
    (r"^heating_([a-z0-9_]+)$", r"cooling_\1"),
    (r"^in_([a-z0-9_]+)$", r"out_\1"),
)

_TIME_HINTS = ("year", "month", "period", "step", "wave", "cohort", "round",
               "quarter", "season", "time")
_MAX_PAIRS = 12
_MAX_GROUP_CATS = 2
_GROUP_CAT_CARDINALITY = (3, 200)
_MAX_GROUP_NUMERICS = 6
_MAX_MISSING_NUMERICS = 4
_MISSING_FRACTION = (0.02, 0.70)
_PANEL_MIN_DUPLICATE_FRACTION = 0.10
_PANEL_MIN_ROWS = 1000
_MAX_PANEL_CLASSES = 12
_SMOOTHING = 10.0


def detect_symmetric_pairs(columns: Sequence[str], limit: int = _MAX_PAIRS) -> List[Tuple[str, str]]:
    """Name-shape detection of mirrored column pairs; no dataset constants."""
    available = set(columns)
    pairs: List[Tuple[str, str]] = []
    visited = set()
    for column in columns:
        if column in visited:
            continue
        for pattern, replacement in _PAIR_PATTERNS:
            if re.match(pattern, column):
                partner = re.sub(pattern, replacement, column)
                if partner in available and partner != column:
                    pairs.append((column, partner))
                    visited.update((column, partner))
                    break
    return pairs[:limit]


def _numeric_columns(frame: pd.DataFrame) -> List[str]:
    return [name for name in frame.columns
            if pd.api.types.is_numeric_dtype(frame[name])]


def detect_time_column(frame: pd.DataFrame) -> Optional[str]:
    """A low-cardinality integer factor whose name hints at time/period."""
    for name in _numeric_columns(frame):
        lowered = name.lower()
        if not any(hint in lowered for hint in _TIME_HINTS):
            continue
        values = frame[name].dropna()
        if 2 <= values.nunique() <= 25 and np.allclose(values % 1, 0):
            return name
    return None


def _round_significant(values: pd.Series, digits: int = 3) -> pd.Series:
    """Round to `digits` significant digits so identical sources match exactly."""
    numeric = pd.to_numeric(values, errors="coerce")
    magnitude = np.floor(np.log10(np.abs(numeric).clip(lower=1e-12)))
    # Guard both overflow directions for extreme/inf values before the power.
    magnitude = np.clip(np.nan_to_num(magnitude, nan=0.0), -30.0, 30.0)
    factor = 10.0 ** (digits - 1 - magnitude)
    return (numeric * factor).round() / factor


def _entity_key(frame: pd.DataFrame, time_column: Optional[str],
                extra_numeric: Sequence[str] = ()) -> pd.Series:
    """Composite key over categorical columns plus stable rounded numerics."""
    parts = []
    categorical = [name for name in frame.columns
                   if not pd.api.types.is_numeric_dtype(frame[name])
                   and name != time_column]
    for name in categorical:
        parts.append(frame[name].astype(str))
    for name in extra_numeric:
        if name == time_column:
            continue
        parts.append(_round_significant(frame[name]).astype(str))
    if not parts:
        return pd.Series(index=frame.index, dtype=str)
    return parts[0].str.cat(parts[1:], sep="|")


_PANEL_MAX_GROUP = 60
_PANEL_GREEDY_STEPS = 8
_PANEL_GREEDY_TIME_S = 30.0
# A column joins the key only on a decisive signature jump: random-value
# collisions create tiny multi-period pairs worth a few percent of rows,
# while a true identity column lifts whole coarse groups onto real entities.
_PANEL_GREEDY_MARGIN = 0.10


def _panel_signature_score(key: pd.Series, time_values: pd.Series) -> float:
    """Fraction of rows in small groups whose entity spans several periods.

    A key identifies real entities when its groups are compact (<= max group
    size) and each group was observed at more than one time value - the
    panel signature. Over-specific keys (mostly singleton groups) and coarse
    keys (huge groups) both score near zero.
    """
    counts = key.value_counts()
    if counts.empty:
        return 0.0
    panel = pd.DataFrame({"key": key.to_numpy(), "t": time_values.to_numpy()})
    periods = panel.groupby("key")["t"].nunique()
    qualifies = counts[(counts <= _PANEL_MAX_GROUP) & (periods.reindex(counts.index).fillna(0) >= 2)]
    return float(qualifies.sum()) / max(len(key), 1)


def _greedy_panel_key(frame: pd.DataFrame, time_column: str) -> Tuple[pd.Series, List[str], float]:
    """Greedy forward selection of numeric columns by panel signature.

    Starts from the categorical key; repeatedly adds the rounded numeric
    column that most increases the fraction of rows inside compact
    multi-period groups. Weather-like columns split groups into single-period
    fragments and never help; object dimensions (areas, year of construction)
    collapse groups onto individual entities and win.
    """
    import time as _time
    started = _time.monotonic()
    time_values = frame[time_column]
    categorical = [name for name in frame.columns
                   if not pd.api.types.is_numeric_dtype(frame[name])]
    key = _entity_key(frame, time_column) if categorical else (
        pd.Series([""] * len(frame), index=frame.index, dtype=str))
    best_score = _panel_signature_score(key, time_values)
    chosen: List[str] = []
    candidates = [name for name in _numeric_columns(frame)
                  if name != time_column and frame[name].nunique(dropna=True) >= 2]
    # Continuous identifiers carry the specificity; try them first.
    candidates.sort(key=lambda name: -frame[name].nunique(dropna=True))
    for _ in range(_PANEL_GREEDY_STEPS):
        improved = False
        for name in candidates:
            if _time.monotonic() - started > _PANEL_GREEDY_TIME_S:
                break
            candidate_key = _entity_key(frame, time_column, chosen + [name])
            score = _panel_signature_score(candidate_key, time_values)
            if score > best_score + _PANEL_GREEDY_MARGIN:
                key, best_score, improved = candidate_key, score, True
                chosen.append(name)
                candidates.remove(name)
                break
        if not improved or _time.monotonic() - started > _PANEL_GREEDY_TIME_S:
            break
    return key, chosen, best_score


def _development_folds(config: Dict, row_count: int) -> List[np.ndarray]:
    """Fixed folds over development rows (audit rows are never included)."""
    info = config.get("oof_folds") or {}
    folds = [np.asarray(fold, dtype=int) for fold in (info.get("folds") or [])]
    rows = np.asarray(info.get("rows") or [], dtype=int)
    if folds and rows.size and rows.max() < row_count and len(rows) >= 4:
        return folds
    step = max(row_count // 5, 1)
    return [np.arange(start, min(start + step, row_count))
            for start in range(0, row_count, step) if start < row_count]


def _oof_assignment(statistics_by_fold: List[Tuple[np.ndarray, Dict]],
                    row_count: int) -> Dict[str, np.ndarray]:
    """Assign fold-excluded statistics to each covered train row."""
    columns: Dict[str, np.ndarray] = {}
    for inside, stats in statistics_by_fold:
        for name, values in stats.items():
            column = columns.setdefault(name, np.full(row_count, np.nan))
            column[inside] = values
    return columns


def build_feature_frame(train: pd.DataFrame, test: pd.DataFrame, y: pd.Series,
                        config: Dict, blocks: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Apply the requested universal feature blocks; returns augmented frames.

    `train`/`test` are model feature frames (ids/target excluded), `y` is the
    full training target aligned with `train`. Blocks without a trigger add
    nothing; every original column is kept.
    """
    x = train.copy()
    xt = test.copy()
    added: List[str] = []
    info: Dict = {"requested_blocks": list(blocks or ()), "added_columns": 0,
                  "panel_activated": False}
    blocks = tuple(block for block in (blocks or ()) if block in FEATURE_BLOCKS)
    if not blocks:
        return x, xt, info

    def track(name: str, train_values, test_values) -> None:
        x[name] = np.asarray(train_values, dtype="float32")
        xt[name] = np.asarray(test_values, dtype="float32")
        added.append(name)

    if config.get("panel_research_v2") and "panel_target_stats" in blocks:
        blocks = tuple(b for b in blocks if b != "panel_target_stats") + ("panel_bayes_v2",)
    v2 = set(blocks) & {"panel_keys_v2", "panel_bayes_v2", "panel_lags_v2"}
    if v2:
        from .panel_history import add_panel_history
        x, xt, panel_info = add_panel_history(x, xt, y, config,
            adaptive=bool(v2 & {"panel_bayes_v2", "panel_lags_v2"}),
            lags="panel_lags_v2" in v2)
        info["panel_v2"] = panel_info
        added.extend(panel_info.get("added_columns", []))
        # The old panel implementation is retained only for controlled ablation.
        blocks = tuple(b for b in blocks if b != "panel_target_stats")
    if set(blocks) & {"classification_v2", "duplicate_multiplicity", "symmetric_pairs_v2", "quasi_frequency"} and config.get("task_type") == "classification":
        # Target-free duplicate multiplicity, computed before generated features.
        raw = pd.concat([train, test], ignore_index=True)
        hashes = pd.util.hash_pandas_object(raw, index=False)
        counts = hashes.map(hashes.value_counts()).to_numpy()
        if ("classification_v2" in blocks or "duplicate_multiplicity" in blocks) and (counts > 1).mean() >= .01:
            track("row__log_multiplicity", np.log1p(counts[:len(x)]), np.log1p(counts[len(x):]))
        for left, right in (detect_symmetric_pairs(list(train), limit=24)
                            if "classification_v2" in blocks or "symmetric_pairs_v2" in blocks else []):
            a, b = pd.to_numeric(train[left], errors="coerce"), pd.to_numeric(train[right], errors="coerce")
            at, bt = pd.to_numeric(test[left], errors="coerce"), pd.to_numeric(test[right], errors="coerce")
            track(f"pair_v2__{left}__asym__{right}", (a-b)/(a.abs()+b.abs()+1e-6),
                  (at-bt)/(at.abs()+bt.abs()+1e-6))
            track(f"pair_v2__{left}__logdiff__{right}", np.sign(a)*np.log1p(a.abs())-np.sign(b)*np.log1p(b.abs()),
                  np.sign(at)*np.log1p(at.abs())-np.sign(bt)*np.log1p(bt.abs()))
        pool = config.get("feature_statistics_indices", config.get("train_indices", list(range(len(x)))))
        quasi = [c for c in _numeric_columns(train) if 2 <= train[c].nunique() <= 40
                 and np.allclose(train[c].dropna() % 1, 0)]
        selected = _top_numerics_by_target(train.iloc[pool][quasi].reset_index(drop=True),
                                          pd.Series(np.asarray(y)[pool]), 5)
        if "classification_v2" not in blocks and "quasi_frequency" not in blocks:
            selected = []
        for c in selected:
            freq = raw[c].value_counts(normalize=True, dropna=False)
            track(f"quasi__{c}__frequency", train[c].map(freq), test[c].map(freq))
        info["quasi_columns"] = selected

    if "symmetric_pairs" in blocks:
        pairs = detect_symmetric_pairs(list(x.columns))
        used_pairs = []
        for left, right in pairs:
            a = pd.to_numeric(x[left], errors="coerce")
            b = pd.to_numeric(x[right], errors="coerce")
            if a.nunique(dropna=True) < 2 or b.nunique(dropna=True) < 2:
                continue
            at = pd.to_numeric(xt[left], errors="coerce")
            bt = pd.to_numeric(xt[right], errors="coerce")
            median = np.nanmedian(np.abs(b.to_numpy()))
            scale = float(median) if np.isfinite(median) and median > 0 else 1.0
            track(f"pair__{left}__over__{right}",
                  a / (b.abs() + scale), at / (bt.abs() + scale))
            track(f"pair__{left}__minus__{right}", a - b, at - bt)
            track(f"pair__{left}__plus__{right}", a + b, at + bt)
            used_pairs.append([left, right])
        info["symmetric_pairs"] = used_pairs

    time_column = detect_time_column(x)
    if "panel_target_stats" in blocks and time_column is not None and len(x) >= _PANEL_MIN_ROWS:
        # Greedy panel-signature search picks the entity key: columns join the
        # key only when they increase the fraction of rows inside compact
        # multi-period groups. Falls back to the categorical key when the
        # signature never improves (no real panel structure).
        key_train, key_columns, signature = _greedy_panel_key(x, time_column)
        key_test = _entity_key(xt, time_column, key_columns)
        duplicate_fraction = 1.0 - key_train.nunique() / max(len(key_train), 1)
        info["panel_duplicate_fraction"] = round(float(duplicate_fraction), 4)
        info["panel_stable_numeric_columns"] = key_columns
        info["panel_signature"] = round(float(signature), 4)
        stable = key_columns
        is_classification = config.get("task_type") == "classification"
        classes = (sorted(str(value) for value in pd.Series(y).astype(str).unique())
                   if is_classification else None)
        if (duplicate_fraction >= _PANEL_MIN_DUPLICATE_FRACTION
                and (classes is None or len(classes) <= _MAX_PANEL_CLASSES)):
            row_count = len(x)
            folds = _development_folds(config, row_count)
            dev_mask = np.zeros(row_count, dtype=bool)
            for fold in folds:
                dev_mask[fold[fold < row_count]] = True
            dev_positions = np.flatnonzero(dev_mask)
            targets = (pd.Series(y).astype(str) if is_classification
                       else pd.to_numeric(pd.Series(y), errors="raise"))

            def entity_statistics(positions: np.ndarray) -> Dict[str, Dict]:
                subset = key_train.iloc[positions]
                grouped = targets.iloc[positions].groupby(subset.values)
                counts = grouped.size()
                result: Dict[str, Dict] = {
                    "entity__dev_count": counts.to_dict()}
                if is_classification:
                    for label in classes:
                        rate = grouped.apply(
                            lambda values, label=label: float((values == label).sum()))
                        prior = float((targets.iloc[positions] == label).mean())
                        smoothed = (rate + _SMOOTHING * prior) / (counts + _SMOOTHING)
                        result[f"entity__rate_{label}"] = smoothed.to_dict()
                else:
                    prior = float(targets.iloc[positions].mean())
                    means = grouped.mean()
                    smoothed = (means * counts + _SMOOTHING * prior) / (counts + _SMOOTHING)
                    result["entity__oof_target_mean"] = smoothed.to_dict()
                    # Within-entity dispersion: volatile consumers behave
                    # differently from stable ones at the same mean level.
                    stds = grouped.std()
                    global_std = float(targets.iloc[positions].std())
                    result["entity__oof_target_std"] = stds.fillna(
                        global_std).to_dict()
                return result

            per_fold: List[Tuple[np.ndarray, Dict[str, Dict]]] = []
            for fold in folds:
                inside = fold[fold < row_count]
                outside = np.setdiff1d(dev_positions, inside)
                if not len(inside) or not len(outside):
                    continue
                stats = entity_statistics(outside)
                keys = key_train.iloc[inside]
                per_fold.append((inside, {
                    name: keys.map(mapping).astype("float64").to_numpy()
                    for name, mapping in stats.items()}))
            columns = _oof_assignment(per_fold, row_count)
            full_stats = entity_statistics(dev_positions)
            # Entities entirely inside one fold have no out-of-fold view; their
            # train rows get the global prior (never their own target values).
            if is_classification:
                priors = {f"entity__rate_{label}": float((targets.iloc[dev_positions] == label).mean())
                          for label in (classes or [])}
            else:
                priors = {"entity__oof_target_mean": float(targets.iloc[dev_positions].mean()),
                          "entity__oof_target_std": float(targets.iloc[dev_positions].std())}
            priors["entity__dev_count"] = 0.0
            # Test rows use all development rows (no own-fold issue).
            for name, mapping in full_stats.items():
                test_values = key_test.map(mapping).astype("float64").to_numpy()
                if not np.isfinite(test_values).all():
                    test_values = np.where(np.isfinite(test_values), test_values,
                                           priors.get(name, 0.0))
                train_column = columns.get(name)
                if train_column is None:
                    continue
                missing = ~np.isfinite(train_column)
                if missing.any():
                    train_column[missing] = priors.get(name, 0.0)
                track(name, train_column, test_values)
            info["panel_activated"] = True

    group_columns: List[str] = []
    if "group_numeric_stats" in blocks:
        categorical = [name for name in x.columns
                       if not pd.api.types.is_numeric_dtype(x[name])]
        candidates = []
        for name in categorical:
            cardinality = int(x[name].nunique(dropna=True))
            if _GROUP_CAT_CARDINALITY[0] <= cardinality <= _GROUP_CAT_CARDINALITY[1]:
                candidates.append((cardinality, name))
        candidates.sort(reverse=True)
        group_columns = [name for _, name in candidates[:_MAX_GROUP_CATS]]
        info["group_columns"] = group_columns
        pool = config.get("feature_statistics_indices", config.get("train_indices", list(range(len(x)))))
        top_numerics = _top_numerics_by_target(x.iloc[pool].reset_index(drop=True),
            pd.Series(np.asarray(y)[pool]), _MAX_GROUP_NUMERICS)
        for group in group_columns:
            combined_groups = pd.concat([x[group], xt[group]], ignore_index=True)
            for name in top_numerics:
                values = pd.concat([pd.to_numeric(x[name], errors="coerce"),
                                    pd.to_numeric(xt[name], errors="coerce")],
                                   ignore_index=True)
                grouped = values.groupby(combined_groups.values)
                zscore = (values - grouped.transform("mean")) / (
                    grouped.transform("std").fillna(0.0) + 1e-6)
                track(f"{name}__z_in__{group}",
                      zscore.iloc[:len(x)].to_numpy(), zscore.iloc[len(x):].to_numpy())

    if "missing_group_stats" in blocks:
        fractions = {name: float(x[name].isna().mean())
                     for name in _numeric_columns(x)}
        chosen = sorted((name for name, fraction in fractions.items()
                         if _MISSING_FRACTION[0] <= fraction <= _MISSING_FRACTION[1]),
                        key=lambda name: -fractions[name])[:_MAX_MISSING_NUMERICS]
        info["missing_handled"] = chosen
        fill_group = group_columns[0] if group_columns else None
        for name in chosen:
            track(f"{name}__isna", x[name].isna(), xt[name].isna())
            if fill_group is None:
                continue
            combined_values = pd.concat([pd.to_numeric(x[name], errors="coerce"),
                                         pd.to_numeric(xt[name], errors="coerce")],
                                        ignore_index=True)
            combined_groups = pd.concat([x[fill_group], xt[fill_group]], ignore_index=True)
            medians = combined_values.groupby(combined_groups.values).median()
            train_filled = pd.to_numeric(x[name], errors="coerce").fillna(
                x[fill_group].map(medians))
            test_filled = pd.to_numeric(xt[name], errors="coerce").fillna(
                xt[fill_group].map(medians))
            track(f"{name}__group_filled", train_filled, test_filled)

    for name in added:
        for frame in (x, xt):
            values = pd.to_numeric(frame[name], errors="coerce")
            values = values.fillna(values.median()).fillna(0.0)
            frame[name] = values.astype("float32")
    info["added_columns"] = len(added)
    assert len(x) == len(train) and len(xt) == len(test)
    return x, xt, info


def _top_numerics_by_target(frame: pd.DataFrame, y: pd.Series, limit: int) -> List[str]:
    """Numerics with the strongest monotonic association with the target."""
    codes = pd.Series(y).astype("category").cat.codes
    scored = []
    for name in _numeric_columns(frame):
        values = pd.to_numeric(frame[name], errors="coerce")
        paired = pd.concat([values, codes], axis=1).dropna()
        if len(paired) < 30 or paired.iloc[:, 0].nunique() < 2:
            continue
        correlation = abs(paired.corr(method="spearman").iloc[0, 1])
        if np.isfinite(correlation):
            scored.append((float(correlation), name))
    scored.sort(reverse=True)
    return [name for _, name in scored[:limit]]
