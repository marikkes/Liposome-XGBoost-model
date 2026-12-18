from pathlib import Path

from make_dataset import make_dataset
from classes.experiment_config import ExperimentConfig
from formulation_utils import load_pca_model
from formulation_run_db import get_run_db_path, save_run

from sklearn.model_selection import cross_val_score
from train_test_splits import create_splits, create_cv_splits
from sklearn.metrics import mean_absolute_error, r2_score

import xgboost as xgb
import optuna
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
import json

def objective(trial, X, y, groups, split_mode="within_api"):
    params = {
        # The number of boosting rounds (trees) to build. A higher value can lead to better performance but may also increase the risk of overfitting.
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000), 
        # The maximum depth of each tree. Deeper trees can capture more complex patterns but may also overfit the training data.
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        # The learning rate controls the contribution of each tree to the final prediction. A lower learning rate may lead to better performance but requires more boosting rounds.
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        # The fraction of data to consider when building each tree. A lower value can help prevent overfitting but may also reduce model performance.
        "subsample": trial.suggest_float("subsample", 0.8, 1.0),
        # The fraction of features to consider when building each tree. A lower value can help prevent overfitting but may also reduce model performance.
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        # Controls the minimum number of samples required to create a new node in the tree. A higher value can help prevent overfitting but may also reduce model performance.
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 3),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 3.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 2.0),
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": -1,
    }

    # Generate CV splits according to the selected strategy.
    cv_splits = create_cv_splits(
        X,
        y,
        groups,
        split_mode=split_mode,
        n_splits=5
    )

    model = xgb.XGBRegressor(**params)

    # Use cross-validation to evaluate the model's performance, better than a single train-test split that would be sensitive to the specific split.
    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv_splits,
        scoring="neg_root_mean_squared_error",
        n_jobs=1
    )

    # Optuna minimizes the mean cross-validation RMSE.
    # Scikit-learn returns negative RMSE scores, so negate their mean.
    return -float(np.mean(scores))

def evaluate_model(X, y, groups, split_mode, n_trials=30, n_models=5):

    splits = create_splits(
        X,
        y,
        groups,
        split_mode=split_mode
    )

    all_predictions = []
    fold_parameters = []

    for fold, (train_idx, test_idx) in enumerate(splits, start=1):

        print("\n" + "=" * 60)
        print(f"Fold {fold}/{len(splits)}")
        print("=" * 60)

        # Split data
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        groups_train = groups.iloc[train_idx]
        groups_test = groups.iloc[test_idx]

        if split_mode == "api":
            held_out_api = groups_test.iloc[0]
            print(f"Held-out API: {held_out_api}")

        else:
            held_out_api = None
            print(f"Split strategy: {split_mode}")
        
        print(f"Training samples: {len(train_idx)}")
        print(f"Test samples: {len(test_idx)}")

        # -----------------------------------------
        # Hyperparameter optimization
        # -----------------------------------------

        study = optuna.create_study(direction="minimize")

        study.optimize(
            lambda trial: objective(
                trial,
                X_train,
                y_train,
                groups_train,
                split_mode
            ),
            n_trials=n_trials
        )

        print("Best parameters:")
        print(study.best_params)

        fold_parameters.append({
            "Fold": fold,
            "Held_out_API": held_out_api,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            **study.best_params
        })

        # -----------------------------------------
        # Train ensemble
        # -----------------------------------------

        fold_models = []

        for i in range(n_models):

            model = xgb.XGBRegressor(
                **study.best_params,
                objective="reg:squarederror",
                random_state=42 + fold * 100 + i,
                n_jobs=-1
            )

            model.fit(X_train, y_train)

            fold_models.append(model)

        # -----------------------------------------
        # Predict
        # -----------------------------------------

        predictions = np.mean(
            [
                model.predict(X_test)
                for model in fold_models
            ],
            axis=0
        )

        fold_results = pd.DataFrame({
            "Fold": fold,
            "Dataset_Index": X.index.to_numpy()[test_idx],
            "API": groups_test.to_numpy(),
            "Observed_EE": np.asarray(y_test).ravel(),
            "Predicted_EE": predictions,
        })

        fold_results["Residual"] = (
            fold_results["Observed_EE"]
            - fold_results["Predicted_EE"]
        )

        all_predictions.append(fold_results)

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    parameters_df = pd.DataFrame(fold_parameters)

    return predictions_df, parameters_df


def train_final_ensemble(
    X,
    y,
    groups,
    split_mode,
    model_dir,
    n_trials=100,
    n_models=5
):

    print("\n" + "=" * 60)
    print("Training final ensemble using all available data")
    print("=" * 60)

    # Hyperparameter optimization using the entire dataset.
    study = optuna.create_study(direction="minimize")

    study.optimize(
        lambda trial: objective(
            trial,
            X,
            y,
            groups,
            split_mode
        ),
        n_trials=n_trials
    )

    print("\nFinal model parameters:")
    print(study.best_params)

    # Train final ensemble.
    model_dir.mkdir(parents=True, exist_ok=True)

    models = []

    for i in range(n_models):

        model = xgb.XGBRegressor(
            **study.best_params,
            objective="reg:squarederror",
            random_state=42 + i,
            n_jobs=-1
        )

        model.fit(X, y)

        models.append(model)

        joblib.dump(
            model,
            model_dir / f"xgb_model_{i}.pkl"
        )

    return models, study

def main():
    # ---------- Finn database ----------
    BASE_DIR = Path(__file__).resolve().parent.parent
    DB_PATH = BASE_DIR / "db" / "work" / "formulations_work.db"
    API_DB_PATH = BASE_DIR / "db" / "work" / "api_properties.db"
    LIPID_DB_PATH = BASE_DIR / "db" / "work" / "lipid_properties.db"
    DATASET_DB_PATH = BASE_DIR / "db" / "work" / "model_dataset.db"

    # ---------- Last datasett ----------
    X, y, groups = make_dataset(DB_PATH, API_DB_PATH, LIPID_DB_PATH, DATASET_DB_PATH, primary_method_filter=None)

    # ---------- Optional: use the selected feature subset ----------
    SELECTED_PATH = BASE_DIR / "ml" / "selected_features.json"
    if SELECTED_PATH.exists():
        selected = json.loads(SELECTED_PATH.read_text())
        missing = [c for c in selected if c not in X.columns]
        if missing:
            raise ValueError(f"Selected features not in dataset: {missing}")
        X = X[selected]
        print(f"Using {len(selected)} selected features from {SELECTED_PATH.name}")

    print("Dataset:")
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print()

    # ---------- Experiment configuration ----------
    config = ExperimentConfig(
        models=[],
        X_columns=X.columns,
        api_db_path=API_DB_PATH,
        # split_mode="within_api"  # Optional: override the default
    )

    missing_in_profile = [
        c for c in config.X_columns
        if c.startswith("api_") and c != "api_to_lipid_ratio"
        and c not in config.api_profile
    ]
    if missing_in_profile:
        raise ValueError(f"API profile lacks features used by the model: {missing_in_profile}")

    # ---------- Evaluation ----------

    split_mode = config.split_mode

    print(f"\nRunning evaluation with split strategy: {split_mode}")

    evaluation_predictions, fold_parameters = evaluate_model(
        X,
        y,
        groups,
        split_mode=split_mode,
        n_trials=30,
        n_models=5
    )

    # ---------- Overall metrics ----------

    y_true = evaluation_predictions["Observed_EE"].to_numpy()
    y_pred = evaluation_predictions["Predicted_EE"].to_numpy()

    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r2 = r2_score(y_true, y_pred)

    print("\nModel evaluation")
    print("----------------")
    print(f"Split strategy: {split_mode}")
    print(f"Test samples: {len(evaluation_predictions)}")
    print(f"Test APIs: {evaluation_predictions['API'].nunique()}")
    print(f"MAE: {mae:.2f} EE%-points")
    print(f"R²: {r2:.3f}")
    print(f"RMSE: {rmse:.2f} EE%-points")
    
    # ---------- Per-API performance ----------

    evaluation_predictions["Absolute_Error"] = np.abs(
        evaluation_predictions["Residual"]
    )

    evaluation_predictions["Squared_Error"] = (
        evaluation_predictions["Residual"] ** 2
    )

    api_results = (
        evaluation_predictions
        .groupby("API")
        .agg(
            n=("Observed_EE", "size"),
            MAE=("Absolute_Error", "mean"),
            RMSE=("Squared_Error", lambda x: np.sqrt(x.mean())),
            Mean_Residual=("Residual", "mean"),
            Mean_EE=("Observed_EE", "mean"),
            Mean_Predicted=("Predicted_EE", "mean")
        )
        .sort_values("RMSE")
    )

    macro_mae = api_results["MAE"].mean()
    macro_rmse = api_results["RMSE"].mean()

    print("\nPerformance per API:")
    print(api_results)

    print(f"\nMacro-averaged API RMSE: {macro_rmse:.2f}")
    print(f"Macro-averaged API MAE: {macro_mae:.2f}")

    print("\nLargest prediction errors:")

    print(
        evaluation_predictions
        .assign(
            Absolute_Error=lambda df: np.abs(df["Residual"])
        )
        .sort_values("Absolute_Error", ascending=False)
        [
            [
                "API",
                "Observed_EE",
                "Predicted_EE",
                "Residual",
                "Absolute_Error"
            ]
        ]
        .head(15)
        .to_string(index=False)
    )

    # ---------- Save evaluation results ----------

    evaluation_predictions.to_csv(
        "evaluation_predictions.csv",
        index=False
    )

    fold_parameters.to_csv(
        "evaluation_fold_parameters.csv",
        index=False
    )

    # ---------- Create plots ----------

    residuals = evaluation_predictions["Residual"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # 1. Predicted vs observed
    axes[0].scatter(y_true, y_pred, alpha=0.8)

    lower = min(y_true.min(), y_pred.min())
    upper = max(y_true.max(), y_pred.max())

    axes[0].plot(
        [lower, upper],
        [lower, upper],
        "--",
        color="gray",
        label="Perfect prediction"
    )

    axes[0].set_xlabel("Observed EE (%)")
    axes[0].set_ylabel("Predicted EE (%)")
    axes[0].set_title("Predicted vs observed EE")
    axes[0].legend()

    # 2. Residual plot
    axes[1].scatter(y_pred, residuals, alpha=0.8)
    axes[1].axhline(0, linestyle="--", color="gray")

    axes[1].set_xlabel("Predicted EE (%)")
    axes[1].set_ylabel("Residual (percentage points)")
    axes[1].set_title("Residuals vs predicted EE")

    plt.tight_layout()
    plt.savefig("model_evaluation.png", dpi=300, bbox_inches="tight")
    plt.show()

    # ---------- Train final ensemble ----------

    MODEL_DIR = BASE_DIR / "models"

    models, final_study = train_final_ensemble(
        X,
        y,
        groups,
        split_mode=split_mode,
        model_dir=MODEL_DIR,
        n_trials=100,
        n_models=5
    )

    config.models = models

    if config.lipid_selection_mode == "PCA":
        config.pca_model = load_pca_model(config.n_pca_components)


    # ---------- Feature importance ----------
    feature_importances = np.array([
        model.feature_importances_
        for model in config.models
    ])

    mean_importances = feature_importances.mean(axis=0)
    std_importances = feature_importances.std(axis=0)

    importance_df = pd.DataFrame({
        "feature": config.X_columns,
        "importance": mean_importances,
        "std": std_importances
    }).sort_values(
        "importance",
        ascending=False
    )

    print("Feature importance:")
    print(importance_df.head(20))

    run_db_path = get_run_db_path(BASE_DIR)
    
    comment = input("Describe the changes from the previous run:\n> ").strip()

    if not comment:
        raise RuntimeError("A comment is required to save this run.")

    save_run(
        run_db_path,
        config.api_name,
        "training",
        comment,
        None,
        None,
        {
            "split_mode": split_mode,
            "evaluation_fold_parameters": fold_parameters.to_dict("records"),
            "final_model_params": final_study.best_params,
            "evaluation_n_trials": 30,
            "final_training_n_trials": len(final_study.trials),
            "n_models": len(models),
            "n_evaluation_samples": len(evaluation_predictions),
        },
        float(mae),
        float(r2),
    )

    print(f"\n✅ Run saved to database: {run_db_path}")

    

if __name__ == "__main__":
    main()