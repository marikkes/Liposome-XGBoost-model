import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, LeaveOneGroupOut, KFold, GroupKFold

# ---------------------------------------------------------
# within_api settings (shared by outer split and inner CV)
# ---------------------------------------------------------
MIN_SAMPLES_PER_API = 4    # APIs with fewer samples only go to training
MIN_TRAIN_PER_API = 3      # each tested API keeps at least this many training samples
TEST_FRACTION = 0.3        # target share of each API's samples in the test set

# =========================================================
# OUTER EVALUATION SPLITS
# =========================================================

def create_split(X, y, groups, split_mode="within_api"):

    if not (len(X) == len(y) == len(groups)):
        raise ValueError(
            "X, y and groups must contain the same number of samples."
        )

    groups_array = np.asarray(groups)

    if pd.isna(groups_array).any():
        raise ValueError("Missing API group labels found.")

    if split_mode == "random":

        indices = np.arange(len(X))

        train_idx, test_idx = train_test_split(
            indices,
            test_size=0.2,
            random_state=42
        )

    elif split_mode == "within_api":
        rng = np.random.RandomState(42)

        test_idx = []

        unique_apis = pd.unique(groups_array)

        for api in unique_apis:

            api_idx = np.flatnonzero(groups_array == api)

            if len(api_idx) < MIN_SAMPLES_PER_API:
                continue

            # Round half up (Python's round() rounds halves to even)
            n_test = int(np.floor(TEST_FRACTION * len(api_idx) + 0.5))

            # At least 1 test sample, but always keep MIN_TRAIN_PER_API in training
            n_test = max(1, min(n_test, len(api_idx) - MIN_TRAIN_PER_API))

            api_test_idx = rng.choice(
                api_idx,
                size=n_test,
                replace=False
            )

            test_idx.extend(api_test_idx)


        test_idx = np.array(test_idx)

        if len(test_idx) == 0:
            raise ValueError(
                "No test samples selected for within_api split."
            )

        train_idx = np.setdiff1d(
            np.arange(len(X)),
            test_idx
        )

    else:
        raise ValueError(
            f"Unknown split mode: {split_mode}"
        )


    return train_idx, test_idx

def create_splits(X, y, groups, split_mode="within_api"):
    """
    Create outer evaluation splits.

    random:
        One random 80/20 split.

    within_api:
        About 70/30 per API (rounded, keeping at least 3 training samples per tested API)

    api:
        Leave-One-API-Out cross-validation.
    """

    if split_mode == "api":

        groups_array = np.asarray(groups)

        if pd.isna(groups_array).any():
            raise ValueError(
                "Missing API group labels found."
            )
        
        if pd.Series(groups_array).nunique() < 2:
            raise ValueError(
                "Leave-One-API-Out requires at least two APIs."
            )

        splitter = LeaveOneGroupOut()

        return list(
            splitter.split(
                X,
                y,
                groups=groups_array
            )
        )

    return [
        create_split(X, y, groups, split_mode)
    ]

# =========================================================
# INNER CROSS-VALIDATION SPLITS
# =========================================================

def create_cv_splits(
    X,
    y,
    groups,
    split_mode="within_api",
    n_splits=5
):

    """
    Create inner CV splits for hyperparameter optimization.

    random:
        Standard shuffled K-fold.

    within_api:
        Split formulations within each API.

    api:
        GroupKFold, keeping each API entirely within
        either training or validation.
    """

    groups_array = np.asarray(groups)

    if pd.isna(groups_array).any():
        raise ValueError("Missing API group labels found.")

    if split_mode == "random":

        if len(X) < 2:
            raise ValueError("Not enough samples for cross-validation.")

        cv = KFold(
            n_splits=min(n_splits, len(X)),
            shuffle=True,
            random_state=42
        )

        return list(cv.split(X, y))

    elif split_mode == "api":

        n_groups = pd.Series(groups_array).nunique()

        if n_groups < 2:
            raise ValueError(
                "GroupKFold requires at least two APIs."
            )

        cv = GroupKFold(
            n_splits=min(n_splits, n_groups)
        )

        return list(
            cv.split(X, y, groups=groups_array)
        )

    elif split_mode == "within_api":

        rng = np.random.RandomState(42)

        all_indices = np.arange(len(X))

        unique_apis = pd.unique(groups_array)

        eligible_groups = []

        for api in unique_apis:

            api_idx = np.flatnonzero(groups_array == api)

            if len(api_idx) >= MIN_SAMPLES_PER_API:
                eligible_groups.append(api_idx)

        if not eligible_groups:
            raise ValueError(
                "No APIs have enough samples for within_api CV."
            )

        # Determine the number of folds.
        max_group_size = max(
            len(idx) for idx in eligible_groups
        )

        actual_n_splits = min(
            n_splits,
            max_group_size
        )

        # Divide each API's formulations across the folds.
        api_partitions = []

        for api_idx in eligible_groups:

            shuffled_idx = rng.permutation(api_idx)

            partitions = np.array_split(
                shuffled_idx,
                actual_n_splits
            )

            api_partitions.append(partitions)

        splits = []

        for fold in range(actual_n_splits):

            # Combine validation samples from all eligible APIs.
            val_parts = [
                partitions[fold]
                for partitions in api_partitions
                if len(partitions[fold]) > 0
            ]

            val_idx = np.concatenate(val_parts)

            train_idx = np.setdiff1d(
                all_indices,
                val_idx
            )

            splits.append((train_idx, val_idx))

        return splits

    else:
        raise ValueError(
            f"Unknown split mode: {split_mode}"
        )
