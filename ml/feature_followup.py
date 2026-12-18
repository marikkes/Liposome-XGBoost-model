"""
Follow-up to feature_study.py. Run from the repo root:
    python ml/feature_followup.py

Sections (edit RUN to select):
 A  Does the Tm feature vary within each API?
 B  Drop the new groups (api_extra, api_seq, charge_row) together?
 C  Which part of the lipid group hurts: type fractions, slot descriptors, aggregates?
 D  Is the Tm gain from the composition summary or from hydration temp - Tm?
 E  Candidate feature sets side by side
"""

from make_dataset import make_dataset
from lipid_utils import get_lipid_type_fraction_columns
from feature_selection import basic_filter, make_groups, compare, group_ablation
from feature_study import BASE_DIR, GROUP_RULES

RUN = {"A", "B", "C", "D", "E"}
N_REPEATS = 10


def load():
    db = BASE_DIR / "db" / "work"
    X, y, groups = make_dataset(
        db / "formulations_work.db", db / "api_properties.db",
        db / "lipid_properties.db", None, primary_method_filter=None,
    )
    y, groups = y.to_numpy(), groups.to_numpy()
    protected = (
        ["n_lipids", "api_to_lipid_ratio"]
        + get_lipid_type_fraction_columns(X.columns)
        + [c for c in X.columns if c.startswith("method_")]
    )
    protected = [c for c in dict.fromkeys(protected) if c in X.columns]
    api_cols = [c for c in X.columns if c.startswith("api_") and c != "api_to_lipid_ratio"]
    keep, _ = basic_filter(X, groups, api_columns=api_cols)
    keep_set = set(keep) | set(protected)
    X = X[[c for c in X.columns if c in keep_set]]
    return X, y, groups, protected


def main():
    X, y, groups, protected = load()
    fg = make_groups(X.columns, GROUP_RULES)
    all_cols = list(X.columns)

    drop_new = fg.get("api_extra", []) + fg.get("api_seq", []) + fg.get("charge_row", [])
    lean = [c for c in all_cols if c not in drop_new]

    type_frac = [c for c in get_lipid_type_fraction_columns(X.columns) if c in X.columns]
    lipid_cols = fg.get("lipid", [])
    slots = [c for c in lipid_cols
             if c.startswith(("lipid_1_", "lipid_2_", "lipid_3_")) and c not in type_frac]
    aggs = [c for c in lipid_cols
            if c.startswith(("lipid_weighted", "lipid_min", "lipid_max"))]

    if "A" in RUN:
        print("\n=== A. Within-API variation of hydration_minus_tm ===")
        tbl = X.assign(api=groups).groupby("api")["hydration_minus_tm"].agg(["count", "min", "max"])
        tbl["spread"] = tbl["max"] - tbl["min"]
        print(tbl.round(1).to_string())
        print("rows with a value:", int(X["hydration_minus_tm"].notna().sum()), "of", len(X))

    if "B" in RUN:
        print("\n=== B. Drop api_extra + api_seq + charge_row ===")
        compare(X, y, groups, {
            "all (filtered)": all_cols,
            "lean (no api_extra/api_seq/charge_row)": lean,
        }, n_repeats=N_REPEATS)

    if "C" in RUN:
        print("\n=== C. Inside the lipid group ===")
        lipid_groups = {"lipid type fractions": type_frac,
                        "lipid slot descriptors": slots,
                        "lipid aggregates": aggs}
        group_ablation(X, y, groups, {k: v for k, v in lipid_groups.items() if v},
                       base_columns=all_cols, n_repeats=N_REPEATS)

    if "D" in RUN:
        print("\n=== D. Tm: composition summary vs relation to hydration temperature ===")
        tm_comp = [c for c in ("tm_weighted", "tm_max", "tm_coverage") if c in X.columns]
        tm_rel = [c for c in ("hydration_minus_tm", "hydration_minus_tm_max") if c in X.columns]
        group_ablation(X, y, groups,
                       {"tm composition summary": tm_comp,
                        "tm relative to hydration temp": tm_rel},
                       base_columns=all_cols, n_repeats=N_REPEATS)

    if "E" in RUN:
        print("\n=== E. Candidate sets ===")
        no_slots = [c for c in lean if c not in slots]
        no_slots_aggs = [c for c in no_slots if c not in aggs]
        compare(X, y, groups, {
            "all (filtered)": all_cols,
            "lean": lean,
            "lean - slot descriptors": no_slots,
            "lean - slot descriptors - aggregates": no_slots_aggs,
        }, n_repeats=N_REPEATS)
        print("\nType fraction columns are kept in every set (the optimiser needs them).")


if __name__ == "__main__":
    main()