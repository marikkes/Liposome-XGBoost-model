from pathlib import Path
import sqlite3
import pandas as pd

from lipid_utils import filter_excluded_lipid_rows

def load_and_engineer_features(db_path: Path) -> pd.DataFrame:

    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM formulations", conn)
    conn.close()

    # ---------- Temporary lipid exclusion ----------

    df = filter_excluded_lipid_rows(df)

    if df.empty:
        raise ValueError(
            "No formulations remain after lipid exclusion."
        )

    # ---------- Select valid modelling rows ----------

    df = df[df["ee_mean"].notna()].copy()

    mol_fraction_cols = [
        "lipid_1_mol_fraction",
        "lipid_2_mol_fraction",
        "lipid_3_mol_fraction",
    ]

    # Exclude old records without a valid molar conversion
    df["api_to_lipid_ratio"] = pd.to_numeric(
        df["api_to_lipid_ratio"],
        errors="coerce"
    )

    df = df[df["api_to_lipid_ratio"].notna()].copy()

    if df.empty:
        raise ValueError("No rows with valid molar ratios found.")

    # ---------- Normalize lipid molar fractions ----------

    mol_fractions = df[mol_fraction_cols].fillna(0.0)

    fraction_sum = mol_fractions.sum(axis=1)

    valid = fraction_sum > 0

    df = df.loc[valid].copy()

    mol_fractions = mol_fractions.loc[valid].div(
        fraction_sum.loc[valid],
        axis=0
    )

    df[mol_fraction_cols] = mol_fractions

    # ---------- Number of lipids ----------

    df["n_lipids"] = (mol_fractions > 0).sum(axis=1)

    # ---------- Slot-based molar fractions ----------

    df["lipid_1_fraction"] = mol_fractions["lipid_1_mol_fraction"]
    df["lipid_2_fraction"] = mol_fractions["lipid_2_mol_fraction"]
    df["lipid_3_fraction"] = mol_fractions["lipid_3_mol_fraction"]

    # ---------- Overall fractions for each lipid ----------

    lipid_cols = ["lipid_1", "lipid_2", "lipid_3"]

    unique_lipids = (
        df[lipid_cols]
        .melt(value_name="lipid")["lipid"]
        .dropna()
        .unique()
    )

    for lipid in unique_lipids:

        qty = (
            df["lipid_1"].eq(lipid).astype(float)
            * mol_fractions["lipid_1_mol_fraction"]

            + df["lipid_2"].eq(lipid).astype(float)
            * mol_fractions["lipid_2_mol_fraction"]

            + df["lipid_3"].eq(lipid).astype(float)
            * mol_fractions["lipid_3_mol_fraction"]
        )

        df[f"lipid_{lipid}_fraction"] = qty

    return df