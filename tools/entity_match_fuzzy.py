"""В3 research: fuzzy entity matching for panel keys (measurement only).

The exact panel key (rounded floor_area + exact year_built + categories)
splits one physical entity into several rows when a value is jittered or
re-entered. This tool measures how many exact keys a fuzzy key would merge:

- floor_area is bucketed by quantiles of the pooled train+test column, so
  candidate pairs stay local without dataset constants; the decision
  tolerance is the median spacing between consecutive distinct values (one
  re-measurement step);
- year_built is matched inside a +/- window, including buckets that straddle
  a window or quantile edge (adjacent-cell union pass);
- every other key column must match exactly.

Outputs measured statistics only: distinct keys before/after, merge counts,
cluster sizes and the panel signature score (compact multi-period fraction)
per key. No training, no target column, no invented numbers. Deterministic.

Usage:
  python tools/entity_match_fuzzy.py --data work/data/regression \
      [--area floor_area] [--year year_built] [--time Year_Factor] \
      [--categories "building_class,usage"] [--year-window 2] \
      [--area-quantiles 40] [--output work/t30/entity_match.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen_research.features import _key_column_values, _panel_signature_score  # noqa: E402

MAX_PAIRWISE_GROUP = 500


def load_frames(data_directory):
    root = Path(data_directory)
    frames = []
    for name in ("train.csv", "test.csv"):
        path = root / name
        if path.is_file():
            frames.append(pd.read_csv(path, low_memory=False))
    if not frames:
        raise SystemExit(f"no train.csv/test.csv under {root}")
    return pd.concat(frames, ignore_index=True, sort=False)


def key_component(frame, column):
    """Key-safe form of one column: numerics keep exact integers, strings
    pass through (features._key_column_values is numeric-only)."""
    values = frame[column]
    if pd.api.types.is_numeric_dtype(values):
        return _key_column_values(values)
    return values.fillna("__MISSING__").astype(str)


def exact_key(frame, columns):
    key = key_component(frame, columns[0])
    for name in columns[1:]:
        key = key.str.cat(key_component(frame, name), sep="|")
    return key


def fuzzy_assignments(area_values, year_values, *, n_quantiles, year_window):
    """Quantile buckets for locality plus tolerance-based fuzzy matching.

    Quantile buckets and year windows only restrict WHICH pairs are compared
    (locality); the decision uses explicit tolerances: the area tolerance is
    the median spacing between consecutive distinct pooled values (one
    re-measurement step), the year tolerance is the requested window. Buckets
    also never split a pair: adjacent buckets are compared too. Returns
    cluster ids; deterministic.
    """
    finite = area_values.dropna()
    if finite.nunique() < n_quantiles:
        edges = np.linspace(finite.min(), finite.max() + 1e-9, 3)
    else:
        edges = np.quantile(finite.to_numpy(dtype="float64"),
                            np.linspace(0.0, 1.0, n_quantiles + 1))
    edges = np.unique(edges)
    buckets = pd.Series(pd.cut(area_values, bins=edges, labels=False,
                               include_lowest=True))

    distinct = np.sort(finite.unique())
    area_tolerance = float(np.median(np.diff(distinct))) if len(distinct) > 1 else 0.0
    area_tolerance = area_tolerance * (1 + 1e-9) + 1e-12

    parent = np.arange(len(area_values))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    width = 2 * int(year_window) + 1
    year_floor = np.floor(pd.to_numeric(year_values, errors="coerce") / width)
    groups = {}
    for position in range(len(area_values)):
        area_bucket = buckets.iloc[position]
        year_bucket = year_floor[position]
        if pd.isna(area_bucket) or pd.isna(year_bucket):
            continue
        groups.setdefault((int(area_bucket), int(year_bucket)), []).append(position)

    def join_groups(left, right, values, tolerance):
        if not left or not right or len(left) * len(right) > MAX_PAIRWISE_GROUP ** 2:
            return
        for i in left:
            for j in right:
                area_i, area_j = area_values.iloc[i], area_values.iloc[j]
                year_i, year_j = year_values.iloc[i], year_values.iloc[j]
                if any(pd.isna(v) for v in (area_i, area_j, year_i, year_j)):
                    continue
                if (abs(float(area_i) - float(area_j)) <= area_tolerance
                        and abs(float(year_i) - float(year_j)) <= tolerance):
                    union(i, j)

    # Candidates: identical cell plus the four neighbour cells (a quantile or
    # window edge must not split one entity). Every candidate pair still has
    # to satisfy both tolerances.
    keys = sorted(groups)
    group = lambda b, t: groups.get((b, t), [])
    for area_bucket, year_bucket in keys:
        same = group(area_bucket, year_bucket)
        join_groups(same, same[1:], area_values, float(year_window))
        join_groups(group(area_bucket, year_bucket - 1), same, area_values,
                    float(year_window))
        join_groups(group(area_bucket, year_bucket + 1), same, area_values,
                    float(year_window))
        join_groups(group(area_bucket - 1, year_bucket), same, area_values,
                    float(year_window))
        join_groups(group(area_bucket + 1, year_bucket), same, area_values,
                    float(year_window))

    return pd.Series([find(node) for node in range(len(area_values))], dtype="int64")


def describe_clusters(key, label):
    counts = key.value_counts()
    sizes = counts.value_counts().sort_index()
    distribution = {str(int(size)): int(number) for size, number in sizes.items()
                    if size <= 10}
    return {"label": label, "distinct_keys": int(counts.size),
            "duplicate_row_fraction": round(float(1.0 - counts.size / max(len(key), 1)), 6),
            "cluster_size_histogram_head": distribution}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="directory with train.csv/test.csv")
    parser.add_argument("--area", default="floor_area")
    parser.add_argument("--year", default="year_built")
    parser.add_argument("--time", default="Year_Factor",
                        help="period column for the panel signature; empty to skip")
    parser.add_argument("--categories", default="",
                        help="comma-separated extra key columns that must match exactly")
    parser.add_argument("--year-window", type=int, default=2)
    parser.add_argument("--area-quantiles", type=int, default=40)
    parser.add_argument("--output", type=Path, help="write the JSON report here")
    args = parser.parse_args(argv)

    frame = load_frames(args.data)
    for column in (args.area, args.year):
        if column not in frame:
            raise SystemExit(f"column {column!r} is not in the data")
    categories = [name for name in args.categories.split(",") if name]
    missing = [name for name in categories if name not in frame]
    if missing:
        raise SystemExit(f"category columns missing: {missing}")

    base_columns = categories + [args.year]
    exact = exact_key(frame, base_columns)
    fuzzy_parts = fuzzy_assignments(frame[args.area], frame[args.year],
                                    n_quantiles=max(2, args.area_quantiles),
                                    year_window=args.year_window).astype(str)
    if categories:
        cats = frame[categories[0]].astype(str)
        for name in categories[1:]:
            cats = cats.str.cat(frame[name].astype(str), sep="|")
        fuzzy = cats.str.cat(fuzzy_parts, sep="|")
    else:
        fuzzy = fuzzy_parts

    year_fuzzy = exact_key(frame, categories + [args.year])
    exact = exact.str.cat(_key_column_values(frame[args.area]), sep="|")
    report = {        "rows": int(len(frame)),
        "area_quantiles": int(args.area_quantiles),
        "year_window": int(args.year_window),
        "keys_compared": {
            "exact": describe_clusters(exact, "exact (rounded area + exact year + categories)"),
            "fuzzy_year_only": describe_clusters(year_fuzzy, "exact key without area"),
            "fuzzy": describe_clusters(fuzzy, "quantile area bucket + year window + categories"),
        },
    }
    pairs = pd.DataFrame({"exact": exact.to_numpy(), "fuzzy": fuzzy.to_numpy()})
    keys_per_cluster = pairs.groupby("fuzzy")["exact"].nunique()
    report["merges"] = {
        "exact_keys_merged_into_fuzzy": max(0, int(exact.nunique() - fuzzy.nunique())),
        "rows_in_mixed_clusters": int(pairs["fuzzy"].map(keys_per_cluster).gt(1).sum()),
    }
    if args.time and args.time in frame:
        time_values = pd.to_numeric(frame[args.time], errors="coerce")
        report["panel_signature"] = {
            "metric": "fraction of rows in compact multi-period groups",
            "exact": round(_panel_signature_score(exact, time_values), 6),
            "fuzzy": round(_panel_signature_score(fuzzy, time_values), 6),
        }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
