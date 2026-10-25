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


def choose_keys(frame, time_column, *, refine=False):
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
    if refine and chosen:
        # Target-free collision repair: only accept an additional numeric
        # identity component if it retains >=98% multi-period coverage AND removes
        # at least half the within-period collisions. Weather-like columns
        # split the panel by period and fail the coverage requirement.
        def collisions(key):
            counts = pd.DataFrame({'key':key.to_numpy(),
                                   'time':frame[time_column].to_numpy()}).groupby(
                                       ['key','time'],dropna=False).size()
            return int(counts[counts > 1].sum())
        current = collisions(key_for(frame, chosen, time_column))
        best = None
        if current >= max(10, .02 * len(frame)):
            for column in frame.select_dtypes(include='number'):
                if column == time_column or column in chosen or frame[column].nunique() < 2:
                    continue
                candidate = key_for(frame, chosen + [column], time_column)
                coverage = _panel_signature_score(candidate, frame[time_column])
                if coverage + 1e-12 < .98 * score:
                    continue
                collision_count = collisions(candidate)
                if collision_count <= .5 * current and (best is None or collision_count < best[0]):
                    best = collision_count, column, coverage
        if best is not None:
            _, column, score = best
            chosen = chosen + [column]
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
    info = {'active': False, 'policy': 'outer_train_only; leave_one_row_out; strict_past_lags'}
    if tcol is None or config.get('task_type') != 'regression' or len(train) < 1000:
        return train, test, info
    chosen, signature = (choose_keys(train, tcol, refine=True)
                         if config.get('panel_refine_keys') else choose_keys(train, tcol))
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
    hierarchical_loo = bool(config.get('panel_hierarchical_loo', False))

    def eb_strength_rows(table, lookup):
        """Row-wise EB strength with the row's own label excluded everywhere.

        Mirrors eb_strength (one-way ANOVA moment estimate) recomputed per
        query row without that row, so no supervised value - prior, within or
        between variance - contains the encoded row's own target.
        """
        y = table.y.to_numpy(dtype="float64")
        group = pd.factorize(table.key.to_numpy(), sort=False)[0]
        k = int(group.max()) + 1 if len(group) else 0
        n_g = np.bincount(group, minlength=k).astype("float64")
        S_g = np.bincount(group, weights=y, minlength=k)
        S2_g = np.bincount(group, weights=y * y, minlength=k)
        ss_g = S2_g - S_g ** 2 / n_g
        N = float(len(table)); T = float(y.sum()); T2 = float((y * y).sum())
        within = float(ss_g.sum())
        a2sq = float((n_g * (S_g / n_g) ** 2).sum())
        n2_total = float((n_g ** 2).sum())
        g = group[lookup]
        y_i = y[lookup]
        singleton = n_g[g] <= 1.0
        n = n_g[g] - 1.0
        S_q = S_g[g] - y_i
        mean_q = np.where(singleton, 0.0, S_q / np.where(singleton, 1.0, n))
        n_q = np.where(singleton, 0.0, n)
        within_q = within - ss_g[g] + np.where(singleton, 0.0, S2_g[g] - y_i ** 2 - S_q ** 2 / np.where(singleton, 1.0, n))
        Nq = N - 1.0
        Tq = T - y_i
        kq = k - singleton.astype("float64")
        grand_q = Tq / Nq
        a2sq_q = a2sq - (n_g[g] * (S_g[g] / n_g[g]) ** 2) + n_q * mean_q ** 2
        between_num_q = a2sq_q - 2 * grand_q * Tq + grand_q ** 2 * Nq
        n2_q = n2_total - (n_g[g] ** 2) + n_q ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            n0_q = (Nq - n2_q / Nq) / (kq - 1.0)
            msw_q = within_q / (Nq - kq)
            msb_q = between_num_q / (kq - 1.0)
            between_q = np.maximum((msb_q - msw_q) / np.where(n0_q > 0, n0_q, np.nan), 0.0)
            m = np.where(between_q > 0,
                         np.where(msw_q == 0, .001, msw_q / np.maximum(between_q, 1e-12)),
                         np.where(msw_q == 0, 10.0, 1000.0))
        # Same non-identifiable ANOVA fallback as scalar eb_strength().
        m = np.where((kq < 2) | (Nq <= kq), 10.0, m)
        return np.clip(m, .001, 1000.0)

    def compute(outside, queries, qkeys, qt, *, leave_self_out=False):
        prior = float(targets.iloc[outside].mean())
        std = float(targets.iloc[outside].std())
        std = std if np.isfinite(std) else 0.
        result = np.tile(np.asarray([prior, std, 0.] +
            ([0., 0., 0., 0., 0., 0., 0.] if lags else [])), (len(queries), 1))
        for level, (key, query_key) in enumerate(zip(keys, qkeys)):
            table = pd.DataFrame({'key': key.iloc[outside].to_numpy(),
                'y': targets.iloc[outside].to_numpy(), 'time': times[outside]})
            grouped = table.groupby('key', sort=False)['y']
            count, mean = grouped.count(), grouped.mean()
            ids = query_key.iloc[queries]
            if leave_self_out:
                # Exact leave-one-row-out: a pool row is encoded from its
                # entity's other pool rows only, mimicking forecast-time
                # availability while keeping its own label out. Fold blocks
                # would drop whole entities when rows are stored grouped.
                y_all = table.y.to_numpy(dtype="float64")
                # Group codes index group aggregates, never individual labels.
                # Every query here is a row of the sorted statistics pool.
                row_positions = np.searchsorted(outside, queries)
                if not np.array_equal(outside[row_positions], queries):
                    raise ValueError('LOO queries must belong to the statistics pool')
                group_of = pd.factorize(table.key.to_numpy(), sort=False)[0]
                safe = group_of[row_positions]
                in_group = np.ones(len(queries), dtype=bool)
                own = y_all[row_positions]
                k = int(group_of.max()) + 1
                n_g = np.bincount(group_of, minlength=k).astype("float64")
                S_g = np.bincount(group_of, weights=y_all, minlength=k)
                S2_g = np.bincount(group_of, weights=y_all * y_all, minlength=k)
                n = np.where(in_group, n_g[safe] - 1.0, 0.0)
                total = np.where(in_group, S_g[safe] - own, 0.0)
                mu = np.divide(total, n, out=np.full_like(total, np.nan), where=n > 0)
                square = np.where(in_group, S2_g[safe] - own ** 2, 0.0)
                centered = square - total ** 2 / np.where(n > 0, n, 1.0)
                sd = np.sqrt(np.maximum(centered / np.where(n > 1, n - 1.0, 1.0), 0.0))
                sd = np.where(n > 1, sd, np.nan)
                # Every supervised quantity drops the own label: prior, std
                # and the EB strength itself (see eb_strength_rows).
                pool_n = float(len(table)); pool_total = float(y_all.sum())
                pool_sq = float((y_all * y_all).sum())
                prior_row = (pool_total - np.where(in_group, own, 0.0)) / max(pool_n - 1.0, 1.0)
                spread = (pool_sq - np.where(in_group, own ** 2, 0.0)) - prior_row ** 2 * (pool_n - 1.0)
                std_row = np.sqrt(np.maximum(spread / max(pool_n - 2.0, 1.0), 0.0))
                m = eb_strength_rows(table, row_positions) if adaptive else np.full(len(queries), 10.0)
                strengths.extend([float(np.min(m)), float(np.max(m))])
                # Initialize the own-label-free global prior ONCE, then
                # inherit the parent estimate exactly like query encoding.
                # The consistent hierarchy is research opt-in: the measured
                # ablation was mixed across families, so keep release policy.
                base = result[:, 0] if hierarchical_loo and level > 0 else prior_row
                fallback = std_row
            else:
                m = eb_strength(grouped) if adaptive else 10.
                strengths.append(m)
                ids = query_key.iloc[queries]
                n = ids.map(count).fillna(0).to_numpy(dtype="float64")
                mu = ids.map(mean).to_numpy(dtype="float64")
                sd = ids.map(grouped.std()).to_numpy(dtype="float64")
                base = result[:, 0]
                fallback = std
            weight = n/(n+m)
            result[:, 0] = np.where(n > 0, weight*np.nan_to_num(mu)+(1-weight)*base, base)
            result[:, 1] = np.where(np.isfinite(sd), sd, fallback)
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

    # Pool rows are encoded leave-one-row-out of the allowed outer pool only.
    # Non-pool rows (validation/audit) use the full pool, never their own y.
    out[pool] = compute(pool, pool, keys, times, leave_self_out=True)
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
                statistics_rows=len(pool), hierarchical_loo=hierarchical_loo)
    if config.get('panel_history_diagnostics'):
        # Diagnostics only: never alter the model feature matrix/count column.
        # 2 = exact history; 1 = coarse-only; 0 = no known group.
        train_any = np.zeros(len(train), dtype=bool)
        test_any = np.zeros(len(test), dtype=bool)
        own = np.zeros(len(train)); own[pool] = 1.
        train_level = np.full(len(train), -1, dtype=int)
        test_level = np.full(len(test), -1, dtype=int)
        for level, (key, query_key) in enumerate(zip(keys, test_keys)):
            counts = key.iloc[pool].value_counts()
            train_n = key.map(counts).fillna(0).to_numpy() - own
            test_n = query_key.map(counts).fillna(0).to_numpy()
            train_any |= train_n > 0; test_any |= test_n > 0
            train_level[train_n > 0] = level
            test_level[test_n > 0] = level
        info['availability'] = {
            'train': np.where(train_n > 0, 2, train_any.astype(int)).tolist(),
            'test': np.where(test_n > 0, 2, test_any.astype(int)).tolist(),
            'train_exact_count': train_n.tolist(), 'test_exact_count': test_n.tolist(),
            'train_fallback_level': train_level.tolist(), 'test_fallback_level': test_level.tolist(),
        }
    return x, xt, info
