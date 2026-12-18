from pathlib import Path
import sys
import pandas as pd
import numpy as np
import sqlite3

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from feature_engineering import load_and_engineer_features
from get_api_profile import load_api_properties, API_EXCLUDED_COLUMNS
from get_lipid_profile import load_lipid_properties, build_lipid_slots
from process_parameters import encode_process_features
from sequence_features import row_level_charge_features
from process_physics_features import tm_features

def make_dataset(db_path: Path, api_db_path: Path, lipid_db_path: Path, dataset_db_path: Path = None, primary_method_filter=None):

    # Hent feature-engineeret DataFrame
    df = load_and_engineer_features(db_path)

    # ---------- Validate preparation method ----------

    if "method" not in df.columns:
        raise ValueError(
            "Required column 'method' is missing from the formulations database. "
            "Please update the database schema."
        )

    if df["method"].isna().any():
        raise ValueError(
            "Missing preparation methods found. "
            "Every formulation must have a primary method."
        )

    print("Method columns:", [
        c for c in df.columns if "method" in c.lower()
    ])

    if primary_method_filter is not None:
        df = df[df["method"] == primary_method_filter]

    df = standardize_lipid_quantity_columns(df)

    fraction_cols = [
        c for c in df.columns if c.startswith("lipid_") 
        and c.endswith("_fraction")
        and not c.startswith("lipid_1_")
        and not c.startswith("lipid_2_")
        and not c.startswith("lipid_3_")
        ]

    # ---------- Load lipid properties ----------
    lipid_df = load_lipid_properties(lipid_db_path)

    # ---------- Load API properties ----------

    api_df = load_api_properties(api_db_path)

    # Select all API properties except metadata.
    api_source_feature_cols = [
        c for c in api_df.columns
        if c != "api" and c not in API_EXCLUDED_COLUMNS
    ]

    # Ensure all selected API properties are numerical.
    non_numeric_cols = [
        c for c in api_source_feature_cols
        if not pd.api.types.is_numeric_dtype(api_df[c])
    ]

    if non_numeric_cols:
        raise TypeError(
            "Non-numeric API columns found among model features: "
            f"{non_numeric_cols}. "
            "Either encode these features or add them to "
            "API_EXCLUDED_COLUMNS."
        )

    # Merge only the selected API properties.
    df = df.merge(
        api_df[["api"] + api_source_feature_cols],
        on="api",
        how="left"
    )

    # Prefix API features.
    df = df.rename(
        columns={
            col: f"api_{col}"
            for col in api_source_feature_cols
        }
    )

    # Final API feature names used by the model.
    api_feature_cols = [
        f"api_{col}"
        for col in api_source_feature_cols
    ]

    print(f"\nAPI features included: {len(api_feature_cols)}")
    print(api_feature_cols)

    # Debug
    missing = df["api_molecular_weight"].isna().sum()
    print(f"Missing API molecular weights: {missing}")

    # NEW: process parameters (hydration, solvent, extrusion, coating ...)
    # Must come AFTER the merge (merge resets the index, so this keeps X aligned).
    # NR is NULL in the database; here "not applicable" becomes 0/"none" and
    # "applicable but not reported" becomes NaN
    process_features = encode_process_features(df)

    # Compute lipid features for each row in the dataset
    lipid_features = df.apply(
    lambda row: compute_lipid_features(row, lipid_df),
    axis=1
    )

    df = pd.concat([df, lipid_features], axis=1)
    print("DF:", df.columns.tolist())

    slot_fraction_cols = [
    "lipid_1_fraction",
    "lipid_2_fraction",
    "lipid_3_fraction"
    ]

    lipid_feature_cols = [
        c for c in lipid_features.columns
        if c not in [
            "lipid_1_smiles",
            "lipid_1_smiles_source",
            "lipid_1_descriptor_source",
            "lipid_2_smiles",
            "lipid_2_smiles_source",
            "lipid_2_descriptor_source",
            "lipid_3_smiles",
            "lipid_3_smiles_source",
            "lipid_3_descriptor_source",
        ]
    ]

    feature_cols = ([
        "n_lipids",
        #"total_lipid_qty", fjernet denne siden det viktige er api to lipid ratio
        #"api_qty", fjernet denne for at ikke mengden api skal "telle" to ganger i modellen
        "api_to_lipid_ratio",
    ] 
    + fraction_cols
    + api_feature_cols
    + slot_fraction_cols
    + lipid_feature_cols
    )

    # ---------- Encode preparation method ----------

    method_features = pd.get_dummies(
        df["method"],
        prefix="method",
        dtype=np.int8
    )

    # ---------- Create final model dataset ----------

    X = pd.concat(
        [
            df[feature_cols],
            method_features,
            process_features,
        ],
        axis=1
    )
    row_feats = row_level_charge_features(
        df, api_col="api", ph=process_features.get("hydration_ph")
    )
    X = pd.concat([X, row_feats], axis=1)
    y = df.loc[X.index, "ee_mean"]
    groups = df.loc[X.index, "api"]

    tm_feats = tm_features(
        X, X["hydration_temp_c"], room_flag=X.get("hydration_temp_room")
    )
    X = pd.concat([X, tm_feats], axis=1)

    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Groups shape:", groups.shape)

    # ---------- Save final model dataset ----------
    if dataset_db_path is not None:

        save_dataset_to_sqlite(
            X,
            y,
            groups,
            dataset_db_path
        )

    return X, y, groups

def compute_lipid_features(row, lipid_df):
    lipid_names = [row["lipid_1"], row["lipid_2"], row["lipid_3"]]
    molar_fractions = [
        row["lipid_1_qty"],
        row["lipid_2_qty"],
        row["lipid_3_qty"]
    ]

    total = sum(
        q for q in molar_fractions
        if pd.notna(q) and q > 0
    )

    fractions = [
        (q / total) if pd.notna(q) and total > 0 else 0
        for q in molar_fractions
    ]

    if total == 0:
        return pd.Series()

    # ---------- Build slots ----------
    features = build_lipid_slots(lipid_names, lipid_df)
 
    # ---------- Add slot fractions ----------
    #for i in range(3):
    #    features[f"lipid_{i+1}_fraction"] = fractions[i]

    # ----------  Weighted features ----------
    weighted_logp = 0
    weighted_hbond = 0
    logps = []

    for i in range(3):
        frac = fractions[i]
        logp = features.get(f"lipid_{i+1}_logp")
        hbond = features.get(f"lipid_{i+1}_hbond_donor_count")

        if pd.notna(logp):
            weighted_logp += frac * logp
            logps.append(logp)

        if pd.notna(hbond):
            weighted_hbond += frac * hbond
    
    # ---------- Max / Min ----------
    if logps:
        features["lipid_max_logp"] = max(logps)
        features["lipid_min_logp"] = min(logps)
    else:
        features["lipid_max_logp"] = np.nan
        features["lipid_min_logp"] = np.nan

    features["lipid_weighted_logp"] = weighted_logp
    features["lipid_weighted_hbond_donors"] = weighted_hbond

    # ---------- Lipid-lipid interactions ----------
    l1_logp = features.get("lipid_1_logp")
    l2_logp = features.get("lipid_2_logp")
    l3_logp = features.get("lipid_3_logp")

    if pd.notna(l1_logp) and pd.notna(l2_logp):
        features["lipid_1_2_logp_diff"] = l1_logp - l2_logp
    else:
        features["lipid_1_2_logp_diff"] = np.nan

    if pd.notna(l1_logp) and pd.notna(l3_logp):
        features["lipid_1_3_logp_diff"] = l1_logp - l3_logp
    else:
        features["lipid_1_3_logp_diff"] = np.nan

    # Tail diff
    l1_tail = features.get("lipid_1_tail_length_mean")
    l2_tail = features.get("lipid_2_tail_length_mean")

    if pd.notna(l1_tail) and pd.notna(l2_tail):
        features["lipid_1_2_tail_diff"] = l1_tail - l2_tail
    else:
        features["lipid_1_2_tail_diff"] = np.nan

    # ---------- API interactions ----------
    api_logp = row.get("api_logp")
    api_hbond = row.get("api_hbond_donor_count")

    if pd.notna(api_logp):
        if pd.notna(l1_logp):
            features["api_lipid_1_logp_diff"] = api_logp - l1_logp
        else:
            features["api_lipid_1_logp_diff"] = np.nan

        if pd.notna(l2_logp):
            features["api_lipid_2_logp_diff"] = api_logp - l2_logp
        else:
            features["api_lipid_2_logp_diff"] = np.nan

    if pd.notna(api_hbond) and pd.notna(features.get("lipid_1_hbond_donor_count")):
        features["api_lipid_1_hbond_donor_diff"] = (
            api_hbond - features["lipid_1_hbond_donor_count"]
        )
    else:
        features["api_lipid_1_hbond_donor_diff"] = np.nan

    return pd.Series(features)

def standardize_lipid_quantity_columns(df):

    mol_fraction_cols = [
        f"lipid_{i}_mol_fraction" for i in range(1, 4)
    ]

    qty_cols = [
        f"lipid_{i}_qty" for i in range(1, 4)
    ]

    # Make sure the expected molar fraction columns exist
    missing = [c for c in mol_fraction_cols if c not in df.columns]

    if missing:
        raise KeyError(
            f"Missing molar fraction columns: {missing}"
        )

    # Convert to numeric values
    mol_values = df[mol_fraction_cols].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Detect values that could not be converted
    invalid = df[mol_fraction_cols].notna() & mol_values.isna()

    if invalid.any().any():
        raise ValueError(
            "Non-numeric values found in molar fraction columns:\n"
            f"{df.loc[invalid.any(axis=1), mol_fraction_cols].head()}"
        )

    # Molar fractions cannot be negative
    if (mol_values < 0).any().any():
        raise ValueError("Negative lipid molar fractions found.")

    # Normalize each formulation so the lipid fractions sum to 1
    totals = mol_values.sum(axis=1, min_count=1)

    invalid_totals = totals.notna() & (totals <= 0)

    if invalid_totals.any():
        raise ValueError(
            "Some formulations have lipid quantities but their "
            "total molar fraction is zero."
        )

    normalized = mol_values.div(totals, axis=0)

    # Store the normalized molar fractions in the original qty columns
    for i in range(1, 4):

        df[f"lipid_{i}_qty"] = normalized[f"lipid_{i}_mol_fraction"]

        # Keep the existing slot_fraction features synchronized
        df[f"lipid_{i}_fraction"] = normalized[f"lipid_{i}_mol_fraction"]

    # Remove the intermediate columns
    columns_to_drop = (
        mol_fraction_cols
        + [f"lipid_{i}_qty_raw" for i in range(1, 4)]
    )

    df = df.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    print("\nStandardized lipid quantities:")
    print(df[qty_cols].head())

    return df

def print_lipid_examples(df, lipid_feature_cols):

    for n in [1, 2, 3]:
        subset = df[df["n_lipids"] == n]

        if len(subset) == 0:
            print(f"\nNo rows found with n_lipids = {n}")
            continue

        row = subset.iloc[0]

        print(f"\n==================== n_lipids = {n} ====================")
        print(row[lipid_feature_cols].to_string())

def save_dataset_to_sqlite(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    db_path: Path
):

    db_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------- Final feature matrix ----------
    X_db = X.reset_index(drop=True).copy()

    X_db.insert(
        0,
        "dataset_row_id",
        np.arange(len(X_db))
    )

    # ---------- Target and metadata ----------
    metadata = pd.DataFrame({
        "dataset_row_id": np.arange(len(X)),
        "api": groups.loc[X.index].to_numpy(),
        "ee_mean": y.loc[X.index].to_numpy()
    })

    with sqlite3.connect(db_path) as conn:

        X_db.to_sql(
            "model_X",
            conn,
            if_exists="replace",
            index=False
        )

        metadata.to_sql(
            "model_metadata",
            conn,
            if_exists="replace",
            index=False
        )

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_model_metadata_api
            ON model_metadata(api)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_model_metadata_ee
            ON model_metadata(ee_mean)
        """)

    print(f"\nModel dataset saved to: {db_path}")
    print(f"Feature matrix: {X.shape}")
    print(f"Number of features: {X.shape[1]}")

if __name__ == "__main__":
    from pathlib import Path

    BASE_DIR = Path(__file__).resolve().parent.parent
    DB_PATH = BASE_DIR / "db" / "work" / "formulations_work.db"
    API_DB_PATH = BASE_DIR / "db" / "work" / "api_properties.db"
    LIPID_DB_PATH = BASE_DIR / "db" / "work" / "lipid_properties.db"
    DATASET_DB_PATH = BASE_DIR / "db" / "work" / "model_dataset.db"

    X, y, groups = make_dataset(DB_PATH, API_DB_PATH, LIPID_DB_PATH, DATASET_DB_PATH)

    #Feilsøking:
    df_debug = X.copy()
    lipid_feature_cols = [c for c in df_debug.columns if c.startswith("lipid_") or c.startswith("api_lipid")]
    print_lipid_examples(df_debug, lipid_feature_cols)

    # ---------- Lagre til CSV ----------
    output_dir = BASE_DIR / "ml" 
    output_dir.mkdir(parents=True, exist_ok=True)

    X_path = output_dir / "X.csv"
    y_path = output_dir / "y.csv"

    X.to_csv(X_path, index=False)
    y.to_csv(y_path, index=False)

    print(f"Saved X to: {X_path}")
    print(f"Saved y to: {y_path}")

    print(X.head())
    print(y.head())