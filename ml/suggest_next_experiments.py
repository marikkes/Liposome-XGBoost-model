from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from get_api_profile import preprocess_api_profile
from make_dataset import make_dataset
from lipid_utils import get_available_lipids, get_lipid_type_fraction_columns, sort_lipids, extract_present_lipids, lipid_name_from_column
from formulation_utils import generate_candidates, load_pca_model, build_default_process_profile, DEFAULT_PROCESS_PROFILE
from classes.experiment_config import ExperimentConfig
from ml_utils import predict_with_uncertainty, load_models


def compute_novelty(candidates, X_existing):

    # Missing values are only replaced for distance calculation.
    # Features are standardized (fit on existing data) before computing distances.
    # Model input remains unchanged.
    candidates_filled = candidates.fillna(0)
    X_existing_filled = X_existing.fillna(0)

    scaler = StandardScaler().fit(X_existing_filled)

    X_existing_scaled = scaler.transform(X_existing_filled)
    candidates_scaled = scaler.transform(candidates_filled)
    
    distances = pairwise_distances(candidates_scaled, X_existing_scaled)
    min_dist = distances.min(axis=1)  # nærmeste nabo

    return min_dist

# -----------------------------
# Normalization function
# -----------------------------
def normalize(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-8)
# Mean, std and novelty have completely different scales and novelty will dominate if we dont normalize

# -----------------------------
# Acquisition function
# -----------------------------
def acquisition(mean, std, novelty, beta, gamma):
    """
    Calculate acquisition score for selecting next experiments.

    Parameters:
        mean (np.ndarray): Predicted mean values from the ensemble models.
        std (np.ndarray): Predicted standard deviation values from the ensemble models.
        novelty (np.ndarray): Novelty scores for the candidates.
        beta (float): Weight for the uncertainty term.
        gamma (float): Weight for the novelty term.
    """

    mean_norm = normalize(mean)
    std_norm = normalize(std)
    novelty_norm = normalize(novelty)

    return (
        mean_norm
        + beta * std_norm
        + gamma * novelty_norm
    )

# -----------------------------
# Select a diverse batch of high-acquisition experiments
# -----------------------------
def select_diverse_top(df, X_columns, n_select, score_weight,
    diversity_weight):
    """
    Select diverse high-acquisition formulations.

    The highest-scoring candidate is selected first.
    For batch selection, subsequent candidates balance
    acquisition score and diversity.
    """

    df = df.copy()

    if n_select == 1:
        return df.loc[[df["score"].idxmax()]]

    # -------------------------
    # 1. Scale formulation features
    # -------------------------
    scaler = StandardScaler()

    X = scaler.fit_transform(
        df[X_columns].fillna(0)
    )

    # -------------------------
    # 2. Start with highest acquisition score
    # -------------------------
    selected_idx = [
        df["score"].idxmax()
    ]

    remaining_idx = [
        idx for idx in df.index
        if idx not in selected_idx
    ]
    
    # -------------------------
    # 3. Select remaining candidates
    # -------------------------
    while len(selected_idx) < min(n_select, len(df)):

        selected_positions = [
            df.index.get_loc(idx)
            for idx in selected_idx
        ]

        remaining_positions = [
            df.index.get_loc(idx)
            for idx in remaining_idx
        ]

        distances = pairwise_distances(
            X[remaining_positions],
            X[selected_positions]
        )

        min_distances = distances.min(axis=1)

        # Normalize distance and acquisition score
        distance_norm = normalize(min_distances)

        score_values = df.loc[
            remaining_idx,
            "score"
        ].to_numpy()

        score_norm = normalize(score_values)

        # Balance acquisition quality and diversity
        combined_score = (
            score_weight * score_norm
            + diversity_weight * distance_norm
        )

        best_position = np.argmax(combined_score)

        next_idx = remaining_idx[best_position]

        selected_idx.append(next_idx)
        remaining_idx.remove(next_idx)

    return df.loc[selected_idx]

# -----------------------------
# Add preparation method variants
# -----------------------------

def add_method_variants(candidates, X_columns):

    method_cols = [
        col for col in X_columns
        if col.startswith("method_")
    ]

    # No method features in training data
    if not method_cols:
        return candidates

    # Check that all expected method columns exist
    missing_cols = [
        col for col in method_cols
        if col not in candidates.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Candidate generation is missing method columns: "
            f"{missing_cols}"
        )

    # Reset all method indicators
    base = candidates.copy()
    base.loc[:, method_cols] = 0.0

    variants = []

    # Create one candidate for each available method
    for method_col in method_cols:

        variant = base.copy()

        # Set exactly one method indicator to 1
        variant[method_col] = 1.0

        variants.append(variant)

    return pd.concat(
        variants,
        ignore_index=True
    )

# -----------------------------
# Suggest experiments
# -----------------------------
def suggest_next(config: ExperimentConfig, X_existing):

    candidates = generate_candidates(config)

    # Add preparation method variants
    candidates = add_method_variants(
        candidates,
        config.X_columns
    )

    mean, std = predict_with_uncertainty(
        config.models,
        candidates
    )

    novelty = compute_novelty(
        candidates,
        X_existing
    )

    candidates["mean_ee"] = mean
    candidates["uncertainty"] = std
    candidates["novelty"] = novelty

    candidates["score"] = acquisition(
        mean,
        std,
        novelty,
        beta=config.beta,
        gamma=config.gamma
    )

    top = select_diverse_top(
        candidates,
        X_columns=config.X_columns,
        n_select=config.n_suggestions,
        score_weight=config.score_weight,
        diversity_weight=config.diversity_weight
    )

    return top

# -----------------------------
# Format formulations
# -----------------------------
def format_formulations(df):
    lipid_cols = get_lipid_type_fraction_columns(df.columns)

    method_cols = [
        col for col in df.columns
        if col.startswith("method_")
    ]

    formatted = []

    for idx, row in df.iterrows():
        entry = {}

        # Preparation method from the fixed process profile
        method_cols = [
            col for col in df.columns
            if col.startswith("method_")
        ]

        selected_methods = [
            col.removeprefix("method_")
            for col in method_cols
            if row[col] == 1
        ]

        entry["method"] = (
            selected_methods[0]
            if selected_methods else None
        )

        # Basic info
        entry["api_to_lipid_ratio"] = round(row["api_to_lipid_ratio"], 3)

        # Extract ONLY lipids that are actually present
        present = extract_present_lipids(row, lipid_cols, threshold=0.01)

        sorted_lipids = sort_lipids(list(present.keys()))

        entry["lipids"] = {
            lipid_name_from_column(col): round(present[col], 3)
            for col in sorted_lipids
        }

        entry["n_lipids"] = len(sorted_lipids)

        # Results
        entry["mean_ee"] = round(row["mean_ee"], 2)
        entry["uncertainty"] = round(row["uncertainty"], 2)
        entry["novelty"] = round(row["novelty"], 1)
        entry["score"] = round(row["score"], 3)

        formatted.append(entry)

    return formatted

# -----------------------------
# MAIN
# -----------------------------
def main():

    BASE_DIR = Path(__file__).resolve().parent.parent
    DB_PATH = BASE_DIR / "db" / "work" / "formulations_work.db"
    API_DB_PATH = BASE_DIR / "db" / "work" / "api_properties.db"
    LIPID_DB_PATH = BASE_DIR / "db" / "work" / "lipid_properties.db"
    MODEL_DIR = BASE_DIR / "models"

    X, _, groups = make_dataset(
            DB_PATH,
            API_DB_PATH,
            LIPID_DB_PATH
        )

    # -----------------------------
    # Identify available lipids
    # -----------------------------

    lipid_columns = get_available_lipids(X.columns)

    available_lipids = [
        lipid_name_from_column(col)
        for col in lipid_columns
    ]

    if not available_lipids:
        raise ValueError(
            "No available lipid features found in the training dataset."
        )

    print("\nLipids available for candidate generation:")
    print(available_lipids)


    # -----------------------------
    # Create experiment config
    # -----------------------------

    config = ExperimentConfig(
        models=[],
        X_columns=X.columns,
        api_db_path=API_DB_PATH,
    )

    # -----------------------------
    # Set default process profile
    # -----------------------------

    config.process_profile = build_default_process_profile(X)

    print("\nUsing default process profile:")

    for key, value in DEFAULT_PROCESS_PROFILE.items():
        print(f"{key:<32} {value}")


    # -----------------------------
    # Load filtered PCA model
    # -----------------------------

    if config.lipid_selection_mode == "PCA":

        config.pca_model = load_pca_model(
            config.n_pca_components,
            available_lipids=available_lipids
        )

    print("Loading models...")
    config.models = load_models(MODEL_DIR, config.n_models)

    print("Generating next experiments...")
    # Change mode here to "exploitation" if you want to prioritize high predicted EE
    top = suggest_next(config, X)

    print("\nTop next experiments:")
    formatted = format_formulations(top)

    for i, f in enumerate(formatted, 1):
        print(f"\n--- Experiment {i} ---")
        print(f"method: {f['method']}")
        print(f"n_lipids: {f['n_lipids']}")
        print(f"api_to_lipid_ratio: {f['api_to_lipid_ratio']}")

        print("lipids:")
        for lipid, frac in f["lipids"].items():
            print(f"  - {lipid}: {frac}")

        print(f"mean_ee: {f['mean_ee']}")
        print(f"uncertainty: {f['uncertainty']}")
        print(f"novelty: {f['novelty']}")
        print(f"score: {f['score']}")


if __name__ == "__main__":
    main()