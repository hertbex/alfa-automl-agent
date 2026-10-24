"""Opt-in hierarchical panel features, fitted inside each evaluation training pool.

No dataset/column constants. Keys use target-free panel-signature discovery.
All supervised values (including priors and EB hyperparameters) exclude the
query fold. Directed history uses strictly earlier periods, never ties/future.
"""
import numpy as np
import pandas as pd


def numeric_key(values):
    v = pd.to_numeric(values, errors='coerce').replace([np.inf, -np.inf], np.nan)
    finite = v.dropna()
    integral = len(finite) and (np.abs(finite - np.rint(finite)) < 1e-8).mean() >= .98
    if integral:
        return v.map(lambda z: '<NA>' if pd.isna(z) else format(float(z), '.0f')
                     if abs(z - round(z)) < 1e-8 else format(float(z), '.5g'))
    return v.map(lambda z: '<NA>' if pd.isna(z) else format(float(z), '.5g'))


def key_for(frame, numeric, time_column):
    cats = [c for c in frame if not pd.api.types.is_numeric_dtype(frame[c]) and c != time_column]
    parts = [frame[c].fillna('<NA>').astype(str) for c in cats]
    parts += [numeric_key(frame[c]) for c in numeric]
    # Hash typed columns, avoiding ambiguous string concatenation delimiters.
    data = pd.concat(parts, axis=1) if parts else pd.DataFrame({'constant': np.zeros(len(frame))}, index=frame.index)
    return pd.util.hash_pandas_object(data, index=False).astype(str)


def choose_keys(frame, time_column):
    # Preserve the established target-free discovery chain; only change how
    # its numeric components are represented, not which entities were selected.
    from .features import _greedy_panel_key, _panel_signature_score
    _, chosen, _ = _greedy_panel_key(frame, time_column)
    if not chosen:
        score = _panel_signature_score(key_for(frame, [], time_column), frame[time_column])
        for c in frame.select_dtypes(include="number"):
            if c == time_column:
                continue
            candidate = _panel_signature_score(key_for(frame, [c], time_column), frame[time_column])
            if candidate > score + .1:
                chosen, score = [c], candidate
    score = _panel_signature_score(key_for(frame, chosen, time_column), frame[time_column])
    return chosen, score


def eb_strength(groups):
    """One-way unequal-size ANOVA moment estimate; no validation-label tuning."""
    counts = groups.count().astype(float)
    means = groups.mean()
    n, k = counts.sum(), len(counts)
    if k < 2 or n <= k:
        return 10.0  # not identifiable: conservative fixed prior, recorded below
    within = float(((counts-1)*groups.var().fillna(0)).sum() / (n-k))
    grand = float((counts*means).sum()/n)
    ms_between = float((counts*(means-grand)**2).sum()/(k-1))
    n0 = float((n-(counts**2).sum()/n)/(k-1))
    between = max((ms_between-within)/max(n0, 1e-12), 0.)
    if within == 0 and between > 0:
        return .001
    return float(np.clip(within/max(between, 1e-12), .001, 1000.))


def add_panel_history(train, test, y, config, *, adaptive=True, lags=False):
    from .features import detect_time_column
    tcol = detect_time_column(train)
    info = {'active': False, 'policy': 'outer_train_only; inner_fold_exclusion; strict_past_lags'}
    if tcol is None or config.get('task_type') != 'regression' or len(train) < 1000:
        return train, test, info
    chosen, signature = choose_keys(train, tcol)
    if signature < .1:
        return train, test, info
    # Target-free leave-one-key-column-out healing. Only uniquely determined
    # values are filled; valid zeros are never guessed to be missing.
    joint = pd.concat([train, test], ignore_index=True)
    cat_columns = [c for c in joint if not pd.api.types.is_numeric_dtype(joint[c]) and c != tcol]
    for c in chosen:
        other = cat_columns + [name for name in chosen if name != c]
        if not other or not joint[c].isna().any():
            continue
        grouped = joint.groupby(other, dropna=False, sort=False)[c]
        unique = grouped.transform("nunique")
        candidate = grouped.transform("first")
        joint[c] = joint[c].where(joint[c].notna() | (unique != 1), candidate)
    key_train_frame = joint.iloc[:len(train)].copy()
    key_train_frame.index = train.index
    key_test_frame = joint.iloc[len(train):].copy()
    key_test_frame.index = test.index
    make_key = key_for
    if config.get('panel_key_policy') == 'legacy_ablation':
        from .features import _entity_key
        make_key = lambda frame, cols, time: _entity_key(frame, time, cols)
    joint_keys = [make_key(joint, chosen[:i], tcol) for i in range(len(chosen)+1)]
    keys = [k.iloc[:len(train)].set_axis(train.index) for k in joint_keys]
    test_keys = [k.iloc[len(train):].set_axis(test.index) for k in joint_keys]
    pool = np.asarray(config.get('feature_statistics_indices', config.get('train_indices',
        (config.get('oof_folds') or {}).get('rows', list(range(len(train)))))), dtype=int)
    if len(pool) < 2:
        return train, test, info
    if len(np.unique(pool)) != len(pool) or pool.min() < 0 or pool.max() >= len(train):
        raise ValueError('Invalid panel statistics training pool')
    pool = np.sort(pool)  # fold encodings must not depend on caller index order
    targets = pd.to_numeric(pd.Series(np.asarray(y)), errors='raise')
    times = pd.to_numeric(train[tcol], errors='coerce').to_numpy()
    test_times = pd.to_numeric(test[tcol], errors='coerce').to_numpy()
    columns = ['entity_v2__mean', 'entity_v2__std', 'entity_v2__count']
    if lags:
        columns += ['entity_v2__last', 'entity_v2__min', 'entity_v2__max',
                    'entity_v2__median', 'entity_v2__trend', 'entity_v2__past_count',
                    'entity_v2__time_since_last']
    out = np.full((len(train), len(columns)), np.nan)
    out_test = np.full((len(test), len(columns)), np.nan)
    strengths = []

    def compute(outside, queries, qkeys, qt):
        prior = float(targets.iloc[outside].mean())
        std = float(targets.iloc[outside].std())
        std = std if np.isfinite(std) else 0.
        result = np.tile(np.asarray([prior, std, 0.] +
            ([0., 0., 0., 0., 0., 0., 0.] if lags else [])), (len(queries), 1))
        for key, query_key in zip(keys, qkeys):
            table = pd.DataFrame({'key': key.iloc[outside].to_numpy(),
                'y': targets.iloc[outside].to_numpy(), 'time': times[outside]})
            grouped = table.groupby('key', sort=False)['y']
            count, mean = grouped.count(), grouped.mean()
            m = eb_strength(grouped) if adaptive else 10.
            strengths.append(m)
            ids = query_key.iloc[queries]
            n = ids.map(count).fillna(0).to_numpy()
            mu = ids.map(mean).to_numpy()
            weight = n/(n+m)
            result[:, 0] = np.where(n > 0, weight*np.nan_to_num(mu)+(1-weight)*result[:, 0], result[:, 0])
            sd = ids.map(grouped.std()).to_numpy()
            result[:, 1] = np.where(np.isfinite(sd), sd, result[:, 1])
            result[:, 2] = np.where(n > 0, n, result[:, 2])
            if lags:
                # <=25 periods by trigger: bounded group aggregation per horizon.
                for period in np.unique(qt[queries][np.isfinite(qt[queries])]):
                    mask = qt[queries] == period
                    history = table.loc[table.time < period]
                    if history.empty:
                        continue
                    g = history.groupby('key', sort=False)
                    lookup = ids.iloc[np.flatnonzero(mask)]
                    cnt = lookup.map(g.size()).fillna(0).to_numpy()
                    use = cnt > 0
                    at = np.flatnonzero(mask)[use]
                    if not len(at):
                        continue
                    # Average ties at the latest period; row order has no meaning.
                    tied = history.groupby(['key','time'], sort=False).y.mean().reset_index()
                    last = tied.sort_values('time').groupby('key', sort=False).tail(1).set_index('key')
                    vals = [lookup.map(last.y), lookup.map(g.y.min()), lookup.map(g.y.max()),
                            lookup.map(g.y.median())]
                    moments = history.assign(ty=history.time*history.y, tt=history.time**2).groupby('key').agg(
                        t=('time','mean'), yy=('y','mean'), ty=('ty','mean'), tt=('tt','mean'))
                    slope = (moments.ty-moments.t*moments.yy)/(moments.tt-moments.t**2).replace(0,np.nan)
                    vals += [lookup.map(slope).fillna(0), pd.Series(cnt), period-lookup.map(last.time)]
                    for j, value in enumerate(vals):
                        result[at, j+3] = np.asarray(value)[use]
        return result

    # Inner folds cover ONLY the allowed outer training pool. Non-pool rows
    # (validation/audit) use the full pool, never their own or each other's y.
    inner = np.array_split(pool, min(5, len(pool)))
    for fold in inner:
        outside = np.setdiff1d(pool, fold)
        if len(outside):
            out[fold] = compute(outside, fold, keys, times)
    holdout = np.setdiff1d(np.arange(len(train)), pool)
    if len(holdout):
        out[holdout] = compute(pool, holdout, keys, times)
    out_test[:] = compute(pool, np.arange(len(test)), test_keys, test_times)
    x, xt = train.copy(), test.copy()
    for j, col in enumerate(columns):
        x[col] = out[:,j].astype('float32')
        xt[col] = out_test[:,j].astype('float32')
    info.update(active=True, key_columns=chosen, signature=signature,
                added_columns=columns, eb_min=float(min(strengths)), eb_max=float(max(strengths)),
                statistics_rows=len(pool))
    return x, xt, info
