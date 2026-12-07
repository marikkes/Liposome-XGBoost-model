import pandas as pd

LIPID_PRIORITY = {
    # Main phospholipids
    "DPPC": 1,
    "DSPC": 1,
    "DMPC": 1,
    "DAPC": 1,
    "Egg PC": 1,
    "Soy PC": 1,

    # Helper lipids
    "DOPE": 2,
    "DPPG": 2,
    "CHEMS": 2,

    # Cationic lipids
    "DOTAP": 3,

    # Sterols LAST
    "Chol": 4,
}

# List of lipids to temporarilyexclude due to pending manual review
EXCLUDED_LIPIDS = {
    "HEPC",
    "DSPE-PEG2000",
}

def normalize_lipid_name(name):
    if pd.isna(name):
        return ""

    return " ".join(str(name).strip().casefold().split())


def filter_excluded_lipid_rows(df, verbose=True):

    lipid_cols = [
        col for col in ["lipid_1", "lipid_2", "lipid_3"]
        if col in df.columns
    ]

    if not lipid_cols:
        raise ValueError(
            "Could not find lipid name columns in the dataset."
        )

    excluded = {
        normalize_lipid_name(name)
        for name in EXCLUDED_LIPIDS
    }

    if not excluded:
        return df.copy()

    # Identify formulations containing at least one excluded lipid
    matches = pd.DataFrame(
        {
            col: df[col].map(normalize_lipid_name).isin(excluded)
            for col in lipid_cols
        },
        index=df.index
    )

    exclude_mask = matches.any(axis=1)

    if verbose:

        print("\nTemporary lipid exclusion:")
        print(f"Rows before filtering: {len(df)}")

        for name in EXCLUDED_LIPIDS:

            normalized = normalize_lipid_name(name)

            count = sum(
                df[col].map(normalize_lipid_name).eq(normalized).sum()
                for col in lipid_cols
            )

            print(f"  {name}: {count} occurrences")

        print(f"Rows excluded: {exclude_mask.sum()}")
        print(f"Rows retained: {(~exclude_mask).sum()}")

    return df.loc[~exclude_mask].copy()

def get_lipid_type_fraction_columns(X_columns):
    return [
        col for col in X_columns
        if col.startswith("lipid_")
        and col.endswith("_fraction")
        and not col.startswith("lipid_1")
        and not col.startswith("lipid_2")
        and not col.startswith("lipid_3")
    ]

def get_available_lipids(X_columns):
    lipids = get_lipid_type_fraction_columns(X_columns)

    available = []
    
    for col in lipids:
        lipid_name = lipid_name_from_column(col)
        
        if lipid_name not in EXCLUDED_LIPIDS:
            available.append(col)

    return available

def sort_lipids(chosen_lipids):
    """
    Sort lipids according to biological role.
    """

    def priority(col):
        lipid_name = lipid_name_from_column(col)
        return LIPID_PRIORITY.get(lipid_name, 999)

    return sorted(chosen_lipids, key=priority)

def extract_present_lipids(row, lipid_cols, threshold=0.01):
    """
    Returns dict: {lipid_column: value}
    only for lipids above threshold.
    """
    return {
        col: float(row[col])
        for col in lipid_cols
        if row[col] > threshold
    }

def lipid_name_from_column(col: str) -> str:
    """
    Convert dataframe column name -> clean lipid name.
    """
    return col.replace("lipid_", "").replace("_fraction", "")

def lipid_column_from_name(name: str) -> str:
    """
    Convert clean lipid name -> dataframe column name.
    (Useful for safe reconstruction if needed later)
    """
    return f"lipid_{name}_fraction"

def get_available_lipid_names(X_columns):

    lipid_columns = get_available_lipids(X_columns)

    return list(dict.fromkeys(
        lipid_name_from_column(col)
        for col in lipid_columns
    ))