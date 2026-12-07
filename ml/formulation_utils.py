from pathlib import Path

import numpy as np
import pandas as pd
import warnings

from lipid_utils import get_available_lipids, lipid_name_from_column, lipid_column_from_name, sort_lipids
from sklearn.neighbors import NearestNeighbors
from classes.experiment_config import ExperimentConfig

import joblib

from classes.pca_model import PCAModel

# -----------------------------
# Default process profile
# -----------------------------

DEFAULT_PROCESS_PROFILE = {

    # Primary preparation method
    "method": "Thin-film hydration",

    # Hydration conditions
    "hydration_ph": 7.4,
    "hydration_temp_c": 60.0,

    # API loading
    "api_loading_route": "Aqueous co-hydration of lipid film",

    # Media and solvents
    "hydration_medium": "PBS",
    "organic_solvent": "Chloroform",

    # Additional processing
    "post_pegylation": 0,
    "post_pegylation_duration_h": 0.0,

    "lyophilization": 0,

    "extrusion_performed": 1,
    "extrusion_pore_nm": 100.0,

    "sonication": 0,

    "coating": 0,
    "coating_layer_1": None,
    "coating_layer_2": None,

    # No dehydration-rehydration cycles assumed
    "dr_cycles": 0,
    "rehydration_medium": None,
}

# -----------------------------
# Process feature identification
# -----------------------------

PROCESS_NUMERIC_FEATURES = {
    "hydration_ph",
    "hydration_temp_c",
    "hydration_temp_room",
    "post_pegylation",
    "lyophilization",
    "extrusion_performed",
    "sonication",
    "coating",
    "dr_cycles",
    "post_pegylation_duration_h",
    "extrusion_pore_nm",
    "n_coating_layers",
}

PROCESS_CATEGORICAL_PREFIXES = (
    "method_",
    "api_loading_route_",
    "coating_layer_1_",
    "coating_layer_2_",
    "organic_solvent_",
    "hydration_medium_",
    "rehydration_medium_",
)

def get_process_feature_columns(X_columns):

    return [
        col for col in X_columns
        if (
            col in PROCESS_NUMERIC_FEATURES
            or col in {
                f"{name}_missing"
                for name in PROCESS_NUMERIC_FEATURES
            }
            or col.startswith(PROCESS_CATEGORICAL_PREFIXES)
        )
    ]

# -----------------------------
# Build default process profile
# -----------------------------

def build_default_process_profile(X):

    process_cols = get_process_feature_columns(X.columns)

    if not process_cols:
        raise ValueError(
            "No process features found in the training dataset."
        )

    # Initialize all process features to zero
    profile = {
        col: 0.0
        for col in process_cols
    }

    # ---------- Numeric features ----------

    numeric_settings = {
        "hydration_ph": DEFAULT_PROCESS_PROFILE["hydration_ph"],
        "hydration_temp_c": DEFAULT_PROCESS_PROFILE["hydration_temp_c"],
        "hydration_temp_room": 0.0,

        "post_pegylation": DEFAULT_PROCESS_PROFILE["post_pegylation"],
        "post_pegylation_duration_h": DEFAULT_PROCESS_PROFILE["post_pegylation_duration_h"],

        "lyophilization": DEFAULT_PROCESS_PROFILE["lyophilization"],

        "extrusion_performed": DEFAULT_PROCESS_PROFILE["extrusion_performed"],
        "extrusion_pore_nm": DEFAULT_PROCESS_PROFILE["extrusion_pore_nm"],

        "sonication": DEFAULT_PROCESS_PROFILE["sonication"],

        "coating": DEFAULT_PROCESS_PROFILE["coating"],
        "n_coating_layers": 0.0,

        "dr_cycles": DEFAULT_PROCESS_PROFILE["dr_cycles"],
    }

    for col, value in numeric_settings.items():

        if col not in profile:
            raise ValueError(
                f"Expected process feature '{col}' not found in X."
            )

        profile[col] = float(value)

    # All specified process values are known.
    # Not-applicable parameters are represented as zero.
    for col in PROCESS_NUMERIC_FEATURES:

        missing_col = f"{col}_missing"

        if missing_col in profile:
            profile[missing_col] = 0.0

    # ---------- Primary preparation method ----------

    method = DEFAULT_PROCESS_PROFILE["method"]

    method_col = f"method_{method}"

    if method_col not in profile:
        available = [
            col for col in process_cols
            if col.startswith("method_")
        ]

        raise ValueError(
            f"Preparation method '{method}' is not represented "
            f"in the training features. Available: {available}"
        )

    profile[method_col] = 1.0

    # ---------- Categorical features ----------

    def set_category(prefix, label):

        category_col = f"{prefix}_{label}"

        if category_col in profile:
            profile[category_col] = 1.0

        else:
            # Rare categories may have been grouped as "other"
            other_col = f"{prefix}_other"

            if other_col in profile:
                profile[other_col] = 1.0

                warnings.warn(
                    f"'{label}' under {prefix} is not a separate "
                    "training feature. Using the 'other' category."
                )

            else:
                raise ValueError(
                    f"Category '{label}' under '{prefix}' "
                    "cannot be represented by the trained model."
                )

    # API loading route
    set_category(
        "api_loading_route",
        "film_hydration"
    )

    # Hydration medium
    set_category(
        "hydration_medium",
        "pbs"
    )

    # Organic solvent
    set_category(
        "organic_solvent",
        "chloroform"
    )

    # Coating layers are not applicable (coating = 0).
    # Rehydration medium is not applicable (dr_cycles = 0).
    # All corresponding categorical features therefore remain zero.

    # ---------- Check numerical values against training range ----------

    for col in [
        "hydration_ph",
        "hydration_temp_c",
        "extrusion_pore_nm",
    ]:

        observed = pd.to_numeric(
            X[col],
            errors="coerce"
        ).dropna()

        value = profile[col]

        if not observed.empty:

            lower = observed.min()
            upper = observed.max()

            if value < lower or value > upper:

                warnings.warn(
                    f"Default {col} = {value} is outside the "
                    f"training range [{lower}, {upper}]. "
                    "Predictions may involve extrapolation."
                )

    return profile

def normalize_weights(weights):
    weights = np.array(weights, dtype=float)
    return weights / weights.sum()

def sort_lipid_weight_pairs(lipids, weights):
    lipid_to_weight = dict(zip(lipids, weights))

    sorted_lipids = sort_lipids(lipids)

    sorted_weights = np.array([
        lipid_to_weight[lipid]
        for lipid in sorted_lipids
    ])

    return sorted_lipids, sorted_weights

def load_pca_model(n_components, available_lipids=None):

    model_path = (
        Path(__file__).resolve().parent.parent
        / "models"
        / "lipid_pca_model.joblib"
    )

    pca_model = joblib.load(model_path)

    lipid_names = np.asarray(pca_model["lipid_names"])
    lipid_scores = np.asarray(pca_model["scores"])[:, :n_components]

    pca = pca_model["pca"]

    # Restrict PCA candidates to lipids available in XGBoost
    if available_lipids is not None:

        allowed = set(available_lipids)

        keep = np.array([
            name in allowed
            for name in lipid_names
        ])

        excluded = lipid_names[~keep].tolist()

        lipid_names = lipid_names[keep]
        lipid_scores = lipid_scores[keep]

        if len(lipid_names) == 0:
            raise ValueError(
                "No PCA lipids overlap with the available "
                "XGBoost lipid features."
            )

        print("\nPCA lipid selection:")
        print(f"Available lipids: {len(lipid_names)}")
        print(f"Excluded lipids: {excluded}")

    # Rebuild nearest-neighbour model using filtered lipids
    nn = NearestNeighbors(
        n_neighbors=len(lipid_names)
    )

    nn.fit(lipid_scores)

    return PCAModel(
        lipid_names=lipid_names,
        lipid_scores=lipid_scores,
        pca=pca,
        nn=nn,
    )

def nearest_lipid(point, pca_model, used_lipids=None):
    """
    Returns the nearest unused lipid to a point in PCA space.
    """

    if used_lipids is None:
        used_lipids = []

    _, indices = pca_model.nn.kneighbors(
        point.reshape(1, -1)
    )
    
    for idx in indices[0]:
        lipid = pca_model.lipid_names[idx]

        if lipid not in used_lipids:
            return lipid

    raise RuntimeError("No unused lipids available.")

def choose_lipids_random(config: ExperimentConfig):
    lipid_columns = get_available_lipids(config.X_columns)
    lipids = [
            lipid_name_from_column(col)
            for col in lipid_columns
        ]
    chosen = np.random.choice(lipids, size=np.random.randint(1, 4), replace=False)

    return chosen


def choose_lipids_pca(n_lipids, config: ExperimentConfig):

    chosen = []

    # Standard deviation of each PC
    scales = np.sqrt(config.pca_model.pca.explained_variance_[:config.n_pca_components])

    for _ in range(n_lipids):

        point = np.random.normal(
            loc=0,
            scale=scales
        )

        lipid = nearest_lipid(
            point,
            config.pca_model,
            used_lipids=chosen
        )

        chosen.append(lipid)

    return np.array(chosen)

# -----------------------------
# Candidate generation
# -----------------------------
def generate_candidates(config: ExperimentConfig):
    candidates = []

    while len(candidates) < config.n_candidates:
        # choose 1–3 lipids and sort them based on type
        chosen = choose_lipids(config)
        chosen = sort_lipids(chosen)

        weights = np.random.dirichlet(np.ones(len(chosen)))

        if min(weights) < 0.05: # Enforces a minimum lipid fraction of 5%, preventing candidates with very small fractions of a lipid
            continue

        row = build_formulation_row(
            X_columns=config.X_columns,
            chosen_lipids=chosen,
            weights=weights,
            api_ratio=10 ** np.random.uniform(
                np.log10(config.api_ratio_min),
                np.log10(config.api_ratio_max),
            ),
            api_profile=config.api_profile,
            process_profile=config.process_profile,
        )

        candidates.append(row)

    return pd.DataFrame(candidates)

def choose_lipids(config: ExperimentConfig):
    if config.lipid_selection_mode == "RANDOM":
        chosen = choose_lipids_random(config)
    elif config.lipid_selection_mode == "PCA":
        n_lipids = np.random.randint(1, 4)
        chosen = choose_lipids_pca(n_lipids, config)
    else:
        raise ValueError(
            f"Unknown lipid selection mode: {config.lipid_selection_mode}"
        )
    return chosen

def build_formulation_row(
    X_columns,
    chosen_lipids,
    weights,
    api_ratio,
    api_profile=None,
    process_profile=None
):

    row = dict.fromkeys(X_columns, 0.0)

    # ---------- Lipid features ----------

    for lipid, w in zip(chosen_lipids, weights):

        lipid_column = lipid_column_from_name(lipid)

        if lipid_column not in row:
            raise ValueError(
                f"Lipid column {lipid_column} not found in X_columns"
            )

        row[lipid_column] = float(w)

    row["n_lipids"] = len(chosen_lipids)
    row["api_to_lipid_ratio"] = float(api_ratio)

    # ---------- Fixed process features ----------

    process_cols = get_process_feature_columns(X_columns)

    if process_cols:

        if process_profile is None:
            raise ValueError(
                "A process profile must be supplied because "
                "the training dataset contains process features."
            )

        missing = [
            col for col in process_cols
            if col not in process_profile
        ]

        if missing:
            raise ValueError(
                f"Process profile is missing features: {missing}"
            )

        for col in process_cols:
            row[col] = process_profile[col]

    # ---------- API features ----------

    if api_profile is not None:

        for key, value in api_profile.items():

            if key in row:
                row[key] = value

    return row

# Add stronger constraints here if needed, e.g., minimum lipid fraction 0.05 etc. For now, we just ensure that the weights sum to 1.
def generate_lipid_weights(trial, n_lipids):
    """
    Generate lipid fractions using stick-breaking.
    Returns weights that sum to 1.
    """

    if n_lipids == 1:
        return np.array([1.0])

    elif n_lipids == 2:
        u1 = trial.suggest_float(
            "u1",
            0.05,
            0.95
        )

        return np.array([
            u1,
            1 - u1
        ])

    elif n_lipids == 3:
        u1 = trial.suggest_float(
            "u1",
            0.05,
            0.95
        )

        u2 = trial.suggest_float(
            "u2",
            0.05,
            0.95
        )

        return np.array([
            u1,
            (1-u1)*u2,
            (1-u1)*(1-u2)
        ])
    else:
        raise ValueError("Only 1-3 lipids supported")

def choose_lipid_from_pca_trial(
    trial,
    lipid_index,
    config
):
    """
    Let Optuna choose a point in PCA space,
    then return the nearest lipid.
    """

    n_components = config.n_pca_components

    # PCA ranges from actual lipid space
    scores = config.pca_model.lipid_scores

    chosen_point = []

    for i in range(n_components):

        pc_min = scores[:, i].min()
        pc_max = scores[:, i].max()

        value = trial.suggest_float(
            f"lipid_{lipid_index}_PC{i+1}",
            pc_min,
            pc_max
        )

        chosen_point.append(value)

    point = np.array(chosen_point)

    lipid = nearest_lipid(
        point,
        config.pca_model
    )

    return lipid