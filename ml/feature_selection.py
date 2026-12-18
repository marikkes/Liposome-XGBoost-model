"""
Feature study tools for the within_api setting.

Design rules
------------
* Every candidate feature set is scored with the SAME repeated within-API
  K-fold splits, so differences between sets are paired (fair).
* Models use fixed, moderate hyperparameters (no Optuna) so that differences
  come from the features, not from tuning noise.
* Ranking features happens only on training folds (see rfe_cv_curve), so the
  reported error is not optimistic.
* API_mean baseline is computed on the same splits: a feature set is only
  useful if it beats it.

Put this file in ml/ and import from your own script.
"""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MIN_SAMPLES_PER_API = 4

DEFAULT_PARAMS = dict(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.9,
    colsample_bytree=0.8,
    min_child_weight=2,
    reg_lambda=1.0,
    gamma=0.0,
    objective="reg:squarederror",
    n_jobs=1,
    random_state=42,
)


# ---------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------
def within_api_kfold(groups, n_splits=5, seed=0, min_samples=MIN_SAMPLES_PER_API):
    """
    K-fold where every eligible API (>= min_samples rows) is spread over the
    folds. APIs with fewer rows are always in training, never in validation.
    The fold each partition lands in is randomised per API.
    """
    groups = np.asarray(groups)
    rng = np.random.RandomState(seed)
    all_idx = np.arange(len(groups))

    parts_per_fold = [[] for _ in range(n_splits)]
    for api in pd.unique(groups):
        idx = np.flatnonzero(groups == api)
        if len(idx) < min_samples:
            continue
        idx = rng.permutation(idx)
        parts = np.array_split(idx, n_splits)
        fold_order = rng.permutation(n_splits)
        for part, fold in zip(parts, fold_order):
            parts_per_fold[fold].append(part)

    splits = []
    for fold in range(n_splits):
        if not parts_per_fold[fold]:
            continue
        val = np.concatenate(parts_per_fold[fold])
        if len(val) == 0:
            continue
        train = np.setdiff1d(all_idx, val)
        splits.append((train, val))
    return splits


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------
def _metrics(y, pred, groups):
    mask = ~np.isnan(pred)
    y_, p_, g_ = y[mask], pred[mask], np.asarray(groups)[mask]
    err = np.abs(y_ - p_)
    per_api = pd.Series(err).groupby(g_).mean()
    return {
        "MAE": err.mean(),
        "RMSE": np.sqrt(mean_squared_error(y_, p_)),
        "R2": r2_score(y_, p_),
        "MedianAPI_MAE": per_api.median(),
        "MacroAPI_MAE": per_api.mean(),
    }


def _to_numpy(X, columns):
    return X[list(columns)].to_numpy(dtype=float)


# ---------------------------------------------------------------------
# Scoring one feature set
# ---------------------------------------------------------------------
def evaluate(X, y, groups, columns=None, params=None,
             n_repeats=10, n_splits=5, seed=0):
    """Return one row of metrics per repeat (DataFrame)."""
    y = np.asarray(y, dtype=float)
    columns = list(X.columns) if columns is None else list(columns)
    params = {**DEFAULT_PARAMS, **(params or {})}
    Xn = _to_numpy(X, columns)

    rows = []
    for r in range(n_repeats):
        pred = np.full(len(y), np.nan)
        for tr, va in within_api_kfold(groups, n_splits, seed + r):
            m = XGBRegressor(**params).fit(Xn[tr], y[tr])
            pred[va] = m.predict(Xn[va])
        rows.append(_metrics(y, pred, groups))
    return pd.DataFrame(rows)


def api_mean_baseline(y, groups, n_repeats=10, n_splits=5, seed=0):
    """Predict the mean EE of the API in the training part (same splits)."""
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    rows = []
    for r in range(n_repeats):
        pred = np.full(len(y), np.nan)
        for tr, va in within_api_kfold(groups, n_splits, seed + r):
            means = pd.Series(y[tr]).groupby(groups[tr]).mean()
            p = pd.Series(groups[va]).map(means).to_numpy()
            pred[va] = np.where(np.isnan(p), y[tr].mean(), p)
        rows.append(_metrics(y, pred, groups))
    return pd.DataFrame(rows)


def compare(X, y, groups, configs, params=None, n_repeats=10, n_splits=5,
            seed=0, include_baseline=True):
    """
    configs: dict name -> list of columns. The FIRST entry is the reference.
    Prints/returns a table with mean +- SD over repeats and the PAIRED
    difference in MAE against the reference (negative = better).
    """
    results = {}
    if include_baseline:
        results["API-mean baseline"] = api_mean_baseline(
            y, groups, n_repeats, n_splits, seed)
    for name, cols in configs.items():
        results[name] = evaluate(X, y, groups, cols, params,
                                 n_repeats, n_splits, seed)

    ref_name = next(iter(configs))
    ref = results[ref_name]["MAE"].to_numpy()
    rows = []
    for name, df in results.items():
        diff = df["MAE"].to_numpy() - ref
        rows.append({
            "config": name,
            "n_features": len(configs[name]) if name in configs else np.nan,
            "MAE": f'{df["MAE"].mean():.2f} +- {df["MAE"].std():.2f}',
            "MedianAPI_MAE": f'{df["MedianAPI_MAE"].mean():.2f}',
            "R2": f'{df["R2"].mean():.3f}',
            f"dMAE vs {ref_name}": f"{diff.mean():+.2f}",
            "better in": f"{(diff < 0).mean():.0%} of repeats",
        })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    return table, results


# ---------------------------------------------------------------------
# Step 1: hygiene (target-free)
# ---------------------------------------------------------------------
def basic_filter(X, groups, api_columns=(), min_minority=2, corr_threshold=0.95):
    """
    Remove constant columns, binary flags with fewer than `min_minority`
    non-majority rows, and near-duplicate columns (|r| > threshold).

    api_columns are constant within an API, so their correlation is computed
    on one row per API (otherwise Salmon calcitonin's 40 rows dominate).
    Returns (kept_columns, report DataFrame).
    """
    groups = np.asarray(groups)
    api_columns = [c for c in api_columns if c in X.columns]
    dropped = []

    keep = []
    for c in X.columns:
        vc = X[c].value_counts(dropna=False)
        if len(vc) <= 1:
            dropped.append((c, "constant"))
        elif X[c].nunique() == 2 and vc.iloc[1:].sum() < min_minority:
            dropped.append((c, f"flag with <{min_minority} minority rows"))
        else:
            keep.append(c)

    def drop_correlated(cols, frame):
        cols = [c for c in cols if c in keep]
        if len(cols) < 2:
            return
        corr = frame[cols].corr().abs()
        for i, ci in enumerate(cols):
            if ci not in keep:
                continue
            for cj in cols[i + 1:]:
                if cj in keep and corr.loc[ci, cj] > corr_threshold:
                    keep.remove(cj)
                    dropped.append((cj, f"|r|={corr.loc[ci, cj]:.2f} with {ci}"))

    api_level = X[api_columns].groupby(groups).first() if api_columns else None
    other_cols = [c for c in X.columns if c not in api_columns]
    drop_correlated(other_cols, X)
    if api_columns:
        drop_correlated(api_columns, api_level)

    report = pd.DataFrame(dropped, columns=["column", "reason"])
    return keep, report


def make_groups(columns, rules):
    """
    rules: dict group_name -> list of prefixes, e.g.
        {"api": ["api_"], "lipid": ["lipid_"], "process": [...]}
    Unmatched columns go to "other" (print and check it!).
    """
    out = {name: [] for name in rules}
    out["other"] = []
    for c in columns:
        for name, prefixes in rules.items():
            if any(c.startswith(p) for p in prefixes):
                out[name].append(c)
                break
        else:
            out["other"].append(c)
    return {k: v for k, v in out.items() if v}


# ---------------------------------------------------------------------
# Step 2: group ablation
# ---------------------------------------------------------------------
def group_ablation(X, y, groups, feature_groups, base_columns=None, **kw):
    """Leave-one-group-out and group-only comparison against the full set."""
    base = list(X.columns) if base_columns is None else list(base_columns)
    configs = {"all": base}
    for g, cols in feature_groups.items():
        rest = [c for c in base if c not in cols]
        if rest:
            configs[f"without {g} ({len(cols)})"] = rest
    return compare(X, y, groups, configs, **kw)


def add_group(X, y, groups, base_columns, candidate_groups, **kw):
    """Does adding a candidate group (e.g. new API features) help?"""
    configs = {"base": list(base_columns)}
    for g, cols in candidate_groups.items():
        configs[f"base + {g}"] = list(base_columns) + [c for c in cols if c not in base_columns]
    return compare(X, y, groups, configs, **kw)


# ---------------------------------------------------------------------
# Step 3: recursive feature elimination with honest (in-fold) ranking
# ---------------------------------------------------------------------
def _rank_drop_order(model, cols):
    imp = model.feature_importances_
    return sorted(range(len(cols)), key=lambda i: (imp[i], -i))   # low first


def _k_sequence(n_start, always_keep, step_frac, min_features):
    n_fixed = len(always_keep)
    k = n_start
    seq = [k]
    while k > max(min_features, n_fixed):
        n_drop = max(1, int(round(step_frac * k)))
        k = max(k - n_drop, min_features, n_fixed)
        seq.append(k)
    return seq


def rfe_cv_curve(X, y, groups, columns=None, always_keep=(), params=None,
                 step_frac=0.15, min_features=5, n_repeats=5, n_splits=5, seed=0):
    """
    Honest error-vs-number-of-features curve.
    In every training fold, features are ranked by XGBoost gain on the
    training rows only and removed step by step; the validation rows of that
    fold are predicted at every size. Nothing about the validation rows is
    used to choose features.
    Returns a DataFrame with one row per (k, repeat).
    """
    y = np.asarray(y, dtype=float)
    columns = list(X.columns) if columns is None else list(columns)
    always_keep = [c for c in always_keep if c in columns]
    params = {**DEFAULT_PARAMS, **(params or {})}
    Xn_all = X[columns].to_numpy(dtype=float)
    col_idx = {c: i for i, c in enumerate(columns)}
    fixed = {col_idx[c] for c in always_keep}
    ks = _k_sequence(len(columns), always_keep, step_frac, min_features)

    rows = []
    for r in range(n_repeats):
        preds = {k: np.full(len(y), np.nan) for k in ks}
        for tr, va in within_api_kfold(groups, n_splits, seed + r):
            active = list(range(len(columns)))
            for k in ks:
                m = XGBRegressor(**params).fit(Xn_all[tr][:, active], y[tr])
                preds[k][va] = m.predict(Xn_all[va][:, active])
                if k == ks[-1]:
                    break
                order = _rank_drop_order(m, active)
                droppable = [active[i] for i in order if active[i] not in fixed]
                n_drop = len(active) - ks[ks.index(k) + 1]
                to_drop = set(droppable[:n_drop])
                active = [a for a in active if a not in to_drop]
        for k in ks:
            row = _metrics(y, preds[k], groups)
            row.update({"k": k, "repeat": r})
            rows.append(row)
    return pd.DataFrame(rows)


def choose_k(curve, metric="MAE"):
    """
    Smallest feature count whose mean error is within one SD (across
    repeats) of the best. Returns (k, summary table).
    """
    s = curve.groupby("k")[metric].agg(["mean", "std"]).sort_index(ascending=False)
    best = s["mean"].idxmin()
    limit = s.loc[best, "mean"] + s.loc[best, "std"]
    ok = s[s["mean"] <= limit]
    return int(ok.index.min()), s


def rfe_select(X, y, k, columns=None, always_keep=(), params=None,
               step_frac=0.15, n_seeds=5):
    """
    Final selection on ALL data: eliminate down to k features, averaging
    importances over several seeds at every step for stability.
    """
    y = np.asarray(y, dtype=float)
    columns = list(X.columns) if columns is None else list(columns)
    always_keep = [c for c in always_keep if c in columns]
    params = {**DEFAULT_PARAMS, **(params or {})}
    active = list(columns)
    while len(active) > max(k, len(always_keep)):
        Xn = X[active].to_numpy(dtype=float)
        imp = np.zeros(len(active))
        for s in range(n_seeds):
            m = XGBRegressor(**{**params, "random_state": 1000 + s}).fit(Xn, y)
            imp += m.feature_importances_
        order = sorted(range(len(active)), key=lambda i: (imp[i], -i))
        droppable = [active[i] for i in order if active[i] not in always_keep]
        n_drop = max(1, int(round(step_frac * len(active))))
        n_drop = min(n_drop, len(active) - k)
        active = [a for a in active if a not in set(droppable[:n_drop])]
    return active