"""
Feature study for the within_api setting.

Run from the repo root:   python ml/feature_study.py
Writes ml/selected_features.json, which train_xgboost.py picks up.
Needs ml/feature_selection.py (and the apx_* columns in api_properties.db).
"""

import json
from pathlib import Path

from make_dataset import make_dataset
from lipid_utils import get_lipid_type_fraction_columns
from feature_selection import (
    basic_filter, make_groups, group_ablation, compare,
    rfe_cv_curve, choose_k, rfe_select,
)

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_PATH = BASE_DIR / "ml" / "selected_features.json"

N_REPEATS = 10          # repeated within-API 5-fold CV for comparisons
RFE_REPEATS = 5

# Order matters: the first matching rule wins.
GROUP_RULES = {
    "api_extra": ["api_apx_"],
    "api_seq": ["api_seq_"],                                 
    "charge_row": ["seq_charge_at_hydration_ph",              
                   "net_lipid_charge", "charge_interaction"],
    "tm": ["tm_", "hydration_minus_tm"],
    "composition": ["api_to_lipid_ratio", "n_lipids"],
    "api_base": ["api_"],
    "lipid": ["lipid_"],
    "method": ["method_"],
    "process": ["organic_solvent_", "hydration_medium_", "rehydration_medium_"],
}


def main():
    db = BASE_DIR / "db" / "work"
    X, y, groups = make_dataset(
        db / "formulations_work.db", db / "api_properties.db",
        db / "lipid_properties.db", None, primary_method_filter=None,
    )
    y = y.to_numpy()
    groups = groups.to_numpy()

    # Columns the optimiser needs: lipid fractions are its decision variables,
    # plus n_lipids, api_to_lipid_ratio and the method one-hot columns.
    protected = (
        ["n_lipids", "api_to_lipid_ratio"]
        + get_lipid_type_fraction_columns(X.columns)
        + [c for c in X.columns if c.startswith("method_")]
    )
    protected = [c for c in dict.fromkeys(protected) if c in X.columns]

    # ---- Step 1: target-free hygiene --------------------------------------
    api_cols = [c for c in X.columns if c.startswith("api_") and c != "api_to_lipid_ratio"]
    keep, report = basic_filter(X, groups, api_columns=api_cols)
    print("\n=== Removed by basic filter ===")
    print(report.to_string(index=False))
    keep_set = set(keep) | set(protected)
    X = X[[c for c in X.columns if c in keep_set]]
    print(f"\nColumns after filter: {X.shape[1]} (protected: {len(protected)})")

    feature_groups = make_groups(X.columns, GROUP_RULES)
    print("\n=== Feature groups ===")
    for g, cols in feature_groups.items():
        print(f"{g:12s} {len(cols):3d}")
    if "other" in feature_groups:
        print("CHECK 'other':", feature_groups["other"])

    # ---- Step 2: which groups matter? (with API-mean baseline) -----------
    print("\n=== Group ablation (paired, repeated within-API CV) ===")
    group_ablation(X, y, groups, feature_groups, n_repeats=N_REPEATS)

    # ---- Step 3: honest elimination curve ----------------------------------
    print("\n=== RFE curve (ranking done inside training folds) ===")
    curve = rfe_cv_curve(
        X, y, groups, always_keep=protected,
        n_repeats=RFE_REPEATS, min_features=max(8, len(protected)),
    )
    k, summary = choose_k(curve, tol=0.15)
    print(summary.round(2).to_string())
    print(f"\nChosen number of features: {k}")

    selected = rfe_select(X, y, k, always_keep=protected)
    print("\nSelected columns:")
    for c in selected:
        print("  ", c)

    # ---- Step 4: confirm on the same repeated splits -----------------------
    print("\n=== Final comparison ===")
    compare(X, y, groups,
            {"all (filtered)": list(X.columns), "selected": selected},
            n_repeats=N_REPEATS)

    OUT_PATH.write_text(json.dumps(selected, indent=2))
    print(f"\nSaved {len(selected)} columns to {OUT_PATH}")


if __name__ == "__main__":
    main()