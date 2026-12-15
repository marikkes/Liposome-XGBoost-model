import numpy as np
import pandas as pd

import train_xgboost as txgb


class DummyTrial:
    def suggest_int(self, name, low, high):
        return low

    def suggest_float(self, name, low, high, log=False):
        return low


def test_objective_returns_cross_validation_rmse(monkeypatch):
    X = pd.DataFrame({
        "feature": [1.0, 2.0, 3.0, 4.0, 5.0],
    })

    y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    groups = pd.Series([0, 0, 1, 1, 2])

    expected_scores = np.array([-1.0, -2.0, -3.0])

    mock_splits = [
        (np.array([0, 1, 2]), np.array([3, 4])),
        (np.array([0, 1, 3]), np.array([2, 4])),
        (np.array([0, 2, 3]), np.array([1, 4])),
    ]

    captured_kwargs = {}

    def mock_cross_val_score(*args, **kwargs):
        captured_kwargs.update(kwargs)
        return expected_scores

    monkeypatch.setattr(
        txgb,
        "create_cv_splits",
        lambda *args, **kwargs: mock_splits,
    )

    monkeypatch.setattr(
        txgb,
        "cross_val_score",
        mock_cross_val_score,
    )

    trial = DummyTrial()

    result = txgb.objective(
        trial,
        X,
        y,
        groups,
    )

    # Confirm that RMSE is the optimization metric.
    assert (
        captured_kwargs["scoring"]
        == "neg_root_mean_squared_error"
    )

    # The objective returns positive mean RMSE.
    assert np.isclose(result, 2.0)