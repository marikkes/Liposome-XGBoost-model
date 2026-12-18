import sqlite3
import pandas as pd
from pathlib import Path
import numpy as np

API_EXCLUDED_COLUMNS = {
    "descriptor_source",
    "smiles",
    "smiles_source",
}

def load_api_properties(db_path: Path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM api_properties", conn)
    conn.close()

    return df

def get_api_profile(api_name, api_df):
    row = api_df[api_df["api"] == api_name].iloc[0]

    profile = {}
    for col in api_df.columns:
        if col != "api" and col not in API_EXCLUDED_COLUMNS:
            profile[f"api_{col}"] = row[col]

    return profile

def preprocess_api_profile(api_profile, X_reference):

    api_profile = api_profile.copy()

    # Keep only features used by the trained model.
    # Preserve missing numerical descriptors as NaN.
    processed_profile = {}

    for key, value in api_profile.items():

        if key not in X_reference.columns:
            continue

        processed_profile[key] = (
            np.nan if pd.isna(value) else value
        )

    # Check that all API features required by the model exist.
    required_api_features = [
        c for c in X_reference.columns
        if c.startswith("api_")
        and c != "api_to_lipid_ratio"
    ]

    missing_features = [
        c for c in required_api_features
        if c not in processed_profile
    ]

    if missing_features:
        raise KeyError(
            f"API profile lacks required features: {missing_features}"
        )

    return processed_profile