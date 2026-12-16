import numpy as np
import pandas as pd
import pytest

import train_test_splits as tts


def make_data(groups):
    """Create small, index-aligned X, y and API-group inputs."""
    n_samples = len(groups)
    X = pd.DataFrame({"feature": np.arange(n_samples, dtype=float)})
    y = pd.Series(np.arange(n_samples, dtype=float))
    groups = pd.Series(groups)
    return X, y, groups


def assert_train_test_partition(train_idx, test_idx, n_samples):
    """Check that train/test are disjoint and together cover the data."""
    train_idx = np.asarray(train_idx)
    test_idx = np.asarray(test_idx)

    assert set(train_idx).isdisjoint(set(test_idx))
    assert sorted(np.concatenate([train_idx, test_idx]).tolist()) == list(
        range(n_samples)
    )


# ---------------------------------------------------------------------
# Outer evaluation splits
# ---------------------------------------------------------------------


def test_create_split_random_is_reproducible_and_80_20():
    X, y, groups = make_data(["A"] * 10)

    first_train, first_test = tts.create_split(
        X, y, groups, split_mode="random"
    )
    second_train, second_test = tts.create_split(
        X, y, groups, split_mode="random"
    )

    assert_train_test_partition(first_train, first_test, len(X))
    assert len(first_test) == 2
    np.testing.assert_array_equal(first_train, second_train)
    np.testing.assert_array_equal(first_test, second_test)


def test_create_split_within_api_splits_only_eligible_apis():
    # A and C meet min_samples=4; B does not and should remain in training.
    X, y, groups = make_data(["A"] * 5 + ["B"] * 3 + ["C"] * 4)

    train_idx, test_idx = tts.create_split(
        X, y, groups, split_mode="within_api"
    )

    assert_train_test_partition(train_idx, test_idx, len(X))

    test_group_counts = groups.iloc[test_idx].value_counts().to_dict()
    assert test_group_counts == {"A": 2, "C": 2}

    b_indices = np.flatnonzero(groups.to_numpy() == "B")
    assert set(b_indices).issubset(set(train_idx))


def test_create_split_within_api_raises_when_no_api_is_eligible():
    X, y, groups = make_data(["A"] * 3 + ["B"] * 2)

    with pytest.raises(ValueError, match="No test samples selected"):
        tts.create_split(X, y, groups, split_mode="within_api")


def test_create_splits_api_uses_leave_one_api_out():
    X, y, groups = make_data(["A"] * 2 + ["B"] * 3 + ["C"] * 4)

    cv_splits = tts.create_splits(X, y, groups, split_mode="api")

    assert len(cv_splits) == groups.nunique()

    held_out_apis = []
    for train_idx, test_idx in cv_splits:
        assert_train_test_partition(train_idx, test_idx, len(X))

        test_groups = set(groups.iloc[test_idx])
        train_groups = set(groups.iloc[train_idx])

        assert len(test_groups) == 1
        assert test_groups.isdisjoint(train_groups)
        held_out_apis.extend(test_groups)

    assert set(held_out_apis) == set(groups.unique())
    assert len(held_out_apis) == groups.nunique()


def test_create_splits_api_requires_at_least_two_apis():
    X, y, groups = make_data(["A"] * 5)

    with pytest.raises(ValueError, match="at least two APIs"):
        tts.create_splits(X, y, groups, split_mode="api")


def test_create_split_rejects_mismatched_input_lengths():
    X = pd.DataFrame({"feature": [1.0, 2.0, 3.0]})
    y = pd.Series([1.0, 2.0])
    groups = pd.Series(["A", "A", "B"])

    with pytest.raises(ValueError, match="same number of samples"):
        tts.create_split(X, y, groups, split_mode="random")

def test_within_api_small_api_keeps_three_train():
    groups = ["A"] * 4 + ["B"] * 10
    X = np.zeros((14, 1)); y = np.zeros(14)
    train_idx, test_idx = tts.create_split(X, y, groups, "within_api")
    test_A = [i for i in test_idx if groups[i] == "A"]
    test_B = [i for i in test_idx if groups[i] == "B"]
    assert len(test_A) == 1      # 4 samples: 1 test, 3 train
    assert len(test_B) == 3      # 10 samples: 30%


# ---------------------------------------------------------------------
# Inner cross-validation splits used during hyperparameter optimization
# ---------------------------------------------------------------------


def test_create_cv_splits_random_partitions_every_sample_once():
    X, y, groups = make_data(["A"] * 10)

    cv_splits = tts.create_cv_splits(
        X, y, groups, split_mode="random", n_splits=5
    )

    assert len(cv_splits) == 5

    validation_indices = []
    for train_idx, val_idx in cv_splits:
        assert_train_test_partition(train_idx, val_idx, len(X))
        assert len(val_idx) == 2
        validation_indices.extend(val_idx)

    assert sorted(validation_indices) == list(range(len(X)))
    assert len(validation_indices) == len(set(validation_indices))


def test_create_cv_splits_api_keeps_each_api_in_one_validation_fold():
    X, y, groups = make_data(["A"] * 2 + ["B"] * 3 + ["C"] * 4)

    cv_splits = tts.create_cv_splits(
        X, y, groups, split_mode="api", n_splits=5
    )

    # n_splits is capped at the number of distinct APIs (three here).
    assert len(cv_splits) == 3

    validation_groups = []
    for train_idx, val_idx in cv_splits:
        assert_train_test_partition(train_idx, val_idx, len(X))

        train_groups = set(groups.iloc[train_idx])
        val_groups = set(groups.iloc[val_idx])

        assert train_groups.isdisjoint(val_groups)
        assert len(val_groups) == 1
        validation_groups.extend(val_groups)

    assert set(validation_groups) == set(groups.unique())
    assert len(validation_groups) == groups.nunique()


def test_create_cv_splits_within_api_partitions_eligible_apis_only():
    # C has fewer than four samples and is therefore never a validation API.
    X, y, groups = make_data(["A"] * 8 + ["B"] * 5 + ["C"] * 3)

    cv_splits = tts.create_cv_splits(
        X, y, groups, split_mode="within_api", n_splits=5
    )

    assert len(cv_splits) == 5

    eligible_indices = set(
        np.flatnonzero(groups.isin(["A", "B"]).to_numpy())
    )
    validation_indices = []

    for train_idx, val_idx in cv_splits:
        assert_train_test_partition(train_idx, val_idx, len(X))
        assert len(val_idx) > 0
        assert set(val_idx).issubset(eligible_indices)

        # The ineligible API remains in the training data for every fold.
        c_indices = set(np.flatnonzero(groups.to_numpy() == "C"))
        assert c_indices.issubset(set(train_idx))

        validation_indices.extend(val_idx)

    # Every sample from eligible APIs is used for validation exactly once.
    assert set(validation_indices) == eligible_indices
    assert len(validation_indices) == len(set(validation_indices))


def test_create_cv_splits_within_api_raises_when_no_api_is_eligible():
    X, y, groups = make_data(["A"] * 3 + ["B"] * 2)

    with pytest.raises(ValueError, match="No APIs have enough samples"):
        tts.create_cv_splits(
            X, y, groups, split_mode="within_api", n_splits=5
        )


def test_create_cv_splits_api_requires_at_least_two_apis():
    X, y, groups = make_data(["A"] * 5)

    with pytest.raises(ValueError, match="at least two APIs"):
        tts.create_cv_splits(X, y, groups, split_mode="api")


@pytest.mark.parametrize("function_name", ["outer", "inner"])
def test_split_functions_reject_missing_api_group_labels(function_name):
    X, y, groups = make_data(["A", "A", "B", "B"])
    groups.iloc[2] = np.nan

    if function_name == "outer":
        with pytest.raises(ValueError, match="Missing API group labels"):
            tts.create_split(X, y, groups, split_mode="random")
    else:
        with pytest.raises(ValueError, match="Missing API group labels"):
            tts.create_cv_splits(X, y, groups, split_mode="random")


def test_split_functions_reject_unknown_split_mode():
    X, y, groups = make_data(["A"] * 5)

    with pytest.raises(ValueError, match="Unknown split mode"):
        tts.create_split(X, y, groups, split_mode="not_a_strategy")

    with pytest.raises(ValueError, match="Unknown split mode"):
        tts.create_cv_splits(X, y, groups, split_mode="not_a_strategy")
