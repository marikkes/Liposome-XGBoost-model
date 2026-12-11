import sqlite3
import pandas as pd
from pathlib import Path

def load_api_properties(db_path: Path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM api_properties", conn)
    conn.close()

    return df

def get_api_profile(api_name, api_df):
    row = api_df[api_df["api"] == api_name].iloc[0]

    profile = {}
    for col in api_df.columns:
        if col != "api":
            profile[f"api_{col}"] = row[col]
            profile[f"api_{col}_missing"] = int(pd.isna(row[col]))

    return profile

def preprocess_api_profile(api_profile, X_reference):

    api_profile = api_profile.copy()

    for key in list(api_profile.keys()):

        # Skip missing flags themselves
        if key.endswith("_missing"):
            continue

        # Check whether the descriptor is missing
        is_missing = pd.isna(api_profile[key])

        missing_key = key + "_missing"

        # Make sure missing descriptors exist in the training features
        if is_missing and key not in X_reference.columns:
            raise KeyError(
                f"API profile key '{key}' not found in reference feature set"
            )

        # Keep the missing flag consistent with the descriptor
        if missing_key in X_reference.columns:
            api_profile[missing_key] = int(is_missing)

        # Preserve NaN instead of imputing with the training median
        if is_missing:
            api_profile[key] = float("nan")

    return api_profile