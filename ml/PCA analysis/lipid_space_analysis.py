from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

import sqlite3
import joblib

def main():

    BASE_DIR = Path(__file__).resolve().parent.parent.parent

    LIPID_DB = (
        BASE_DIR
        / "db"
        / "work"
        / "lipid_properties.db"
    )


    # Load lipid data
    with sqlite3.connect(LIPID_DB) as conn:
        lipids = pd.read_sql(
            "SELECT * FROM lipid_properties",
            conn
        )

        # -----------------------
    # Assign lipid functions
    # -----------------------

    lipid_function_map = {

        # Structural lipids
        "DPPC": "Structure",
        "DSPC": "Structure",
        "DMPC": "Structure",
        "DAPC": "Structure",
        "Egg PC": "Structure",
        "Soy PC": "Structure",
        "L-alpha-lecithin": "Structure",
        "HEPC": "Structure",

        # Membrane-support / helper lipids
        "DOPE": "Helper",
        "CHEMS": "Helper",
        "Chol": "Helper",
        "Sp80": "Helper",
        "Tween 80": "Helper",
        "Palmitic acid": "Helper",

        # Charged lipids
        "DMPG": "Charge",
        "DSPG": "Charge",
        "DPPG": "Charge",
        "DOTAP": "Charge",
        "DMTAP": "Charge",
        "DCP": "Charge",
        "Stearylamine": "Charge",
        "Phosphatidyl Glycerol": "Charge",

        # Functionalized lipids
        "DSPE-PEG": "Functionalized",
        "MPB-PE": "Functionalized",
    }

    # Remove accidental leading/trailing whitespace
    lipids["lipid_name"] = lipids["lipid_name"].astype("string").str.strip()

    # Identify lipids without an assigned function
    unassigned_mask = ~lipids["lipid_name"].isin(lipid_function_map)

    unassigned = lipids.loc[
        unassigned_mask,
        "lipid_name"
    ].dropna().unique()

    if len(unassigned) > 0:
        print("\nWARNING: The following lipids have no assigned function:")
        print(unassigned)

    # Assign functional classes, with a fallback for unknown lipids
    lipids["lipid_function"] = (
        lipids["lipid_name"]
        .map(lipid_function_map)
        .fillna("Other / unassigned")
    )


    #print(lipids.head())

   
    # -----------------------
    # Select descriptors
    # -----------------------

    # Select numerical physicochemical descriptors.
    numeric_cols = lipids.select_dtypes(
        include="number"
    ).columns.tolist()

    # Exclude database identifiers and missingness indicators.
    excluded_cols = {
        "id",
        "lipid_id",
        "rowid",
        "row_id",
        "index",
    }

    descriptor_cols = [
        col for col in numeric_cols
        if col.lower() not in excluded_cols
        and not col.lower().endswith("_missing")
    ]

    # -----------------------
    # Exclude lipids with many missing descriptors
    # -----------------------

    MAX_LIPID_MISSING_FRACTION = 0.25

    missing_fraction = (
        lipids[descriptor_cols]
        .isna()
        .mean(axis=1)
    )

    # Identify excluded lipids.
    excluded_mask = (
        missing_fraction > MAX_LIPID_MISSING_FRACTION
    )

    excluded_lipids = lipids.loc[excluded_mask].copy()

    # Keep only lipids with sufficiently complete descriptors.
    pca_lipids = lipids.loc[~excluded_mask].copy()

    print("\nLipids excluded from PCA:")

    if excluded_lipids.empty:
        print("None")
    else:
        for idx in excluded_lipids.index:
            name = lipids.loc[idx, "lipid_name"]
            missing_pct = missing_fraction.loc[idx] * 100

            print(f"{name}: {missing_pct:.1f}% missing")

    print(
        f"\nLipids retained for PCA: "
        f"{len(pca_lipids)} / {len(lipids)}"
    )

    # -----------------------
    # Exclude descriptors with many missing values
    # -----------------------

    MAX_FEATURE_MISSING_FRACTION = 0.20

    feature_missing_fraction = (
        pca_lipids[descriptor_cols]
        .isna()
        .mean()
    )

    dropped_features = feature_missing_fraction[
        feature_missing_fraction > MAX_FEATURE_MISSING_FRACTION
    ].index.tolist()

    descriptor_cols = [
        col for col in descriptor_cols
        if col not in dropped_features
    ]

    print("\nDescriptors excluded from PCA:")
    print(dropped_features)

    print(
        f"\nDescriptors retained: {len(descriptor_cols)}"
    )

    # Check that sufficient data remains.
    if len(pca_lipids) < 4:
        raise ValueError(
            "Too few lipids remain for PCA. "
            "Check the missing-value threshold."
        )

    if len(descriptor_cols) < 3:
        raise ValueError(
            "Too few descriptors remain for 3-component PCA."
        )

    # -----------------------
    # Impute remaining missing values
    # -----------------------

    X = pca_lipids[descriptor_cols]

    # Median imputation for relatively small amounts of missing data.
    imputer = SimpleImputer(strategy="median")

    X_imputed = imputer.fit_transform(X)

    if pd.isna(X_imputed).any():
        raise ValueError(
            "Missing values remain after imputation."
        )

    # -----------------------
    # Scale
    # -----------------------

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X_imputed)

    # -----------------------
    # PCA
    # -----------------------

    pca = PCA()

    X_pca = pca.fit_transform(X_scaled)

    # Variance explained
    variance = pca.explained_variance_ratio_

    for i, v in enumerate(variance):
        print(f"PC{i+1}: {v:.2%}")


    # -----------------------
    # Loadings
    # -----------------------

    loadings = pd.DataFrame(
        pca.components_.T,
        columns=[f"PC{i+1}" for i in range(pca.components_.shape[0])],
        index=descriptor_cols
    )

    print("\nPCA loadings:")
    print(loadings.head(20))

    # -----------------------
    # Save PCA results
    # -----------------------

    output_file = BASE_DIR / "lipid_pca_results.xlsx"

    # Variance explained
    variance_df = pd.DataFrame({
        "Principal Component": [f"PC{i+1}" for i in range(len(variance))],
        "Explained Variance": variance,
        "Explained Variance (%)": variance * 100,
        "Cumulative Variance (%)": variance.cumsum() * 100,
    })

    # PCA scores (lipid coordinates)
    scores_df = pd.DataFrame(
        X_pca,
        columns=[f"PC{i+1}" for i in range(X_pca.shape[1])]
    )
    scores_df.insert(0, "lipid_name", pca_lipids["lipid_name"])

    with pd.ExcelWriter(output_file) as writer:
        variance_df.to_excel(
            writer,
            sheet_name="Variance Explained",
            index=False,
        )

        loadings.to_excel(
            writer,
            sheet_name="Loadings",
        )

        scores_df.to_excel(
            writer,
            sheet_name="Scores",
            index=False,
        )

    print(f"\nPCA results saved to:\n{output_file}")

    # -----------------------
    # Define plot colors
    # -----------------------

    function_colors = {
        "Structure": "tab:blue",
        "Helper": "tab:orange",
        "Charge": "tab:green",
        "Functionalized": "tab:purple",
        "Other / unassigned": "tab:gray",
    }

    # -----------------------
    # Plot: PC1 vs PC2
    # -----------------------

    plt.figure(figsize=(9, 7))

    for category, color in function_colors.items():

        mask = (
            pca_lipids["lipid_function"]
            == category
        )

        plt.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            color=color,
            label=category,
            s=60,
            alpha=0.8
        )

    for i, lipid in enumerate(lipids["lipid_name"]):
        plt.text(
            X_pca[i,0],
            X_pca[i,1],
            lipid
        )

    plt.xlabel(
        f"PC1 ({variance[0]:.1%})"
    )

    plt.ylabel(
        f"PC2 ({variance[1]:.1%})"
    )

    plt.title(
        "Lipid chemical space (PC1 vs PC2)"
    )
    
    plot_file = BASE_DIR / "lipid_pca_plot.png"

    plt.savefig(plot_file, dpi=300, bbox_inches="tight")
    print(f"PCA plot saved to:\n{plot_file}")

    plt.show()


    # -----------------------
    # Plot: PC1 vs PC2 vs PC3
    # -----------------------

    fig = plt.figure(figsize=(10, 8))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    for category, color in function_colors.items():

        mask = (
            pca_lipids["lipid_function"]
            == category
        )

        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            X_pca[mask, 2],
            color=color,
            label=category,
            s=50,
            alpha=0.8
        )

    for i, lipid in enumerate(pca_lipids["lipid_name"]):

        ax.text(
            X_pca[i, 0],
            X_pca[i, 1],
            X_pca[i, 2],
            lipid,
            fontsize=7
        )

    ax.set_xlabel(
        f"PC1 ({variance[0]:.1%})"
    )

    ax.set_ylabel(
        f"PC2 ({variance[1]:.1%})"
    )

    ax.set_zlabel(
        f"PC3 ({variance[2]:.1%})"
    )

    ax.set_title(
        "Lipid chemical space (PC1–PC3)"
    )

    plot_3d_file = BASE_DIR / "lipid_pca_plot_3d.png"

    plt.savefig(
        plot_3d_file,
        dpi=300,
        bbox_inches="tight"
    )

    print(
        f"3D PCA plot saved to:\n{plot_3d_file}"
    )

    plt.show()

    # -----------------------
    # Save PCA model
    # -----------------------

    MODEL_PATH = (
        BASE_DIR
        / "models"
        / "lipid_pca_model.joblib"
    )

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        {
            "scaler": scaler,
            "imputer": imputer,
            "pca": pca,
            "descriptor_cols": descriptor_cols,
            "lipid_names": pca_lipids["lipid_name"].values,
            "scores": X_pca,
        },
        MODEL_PATH
    )

    print(f"\nPCA model saved to:\n{MODEL_PATH}")

    

if __name__ == "__main__":
    main()