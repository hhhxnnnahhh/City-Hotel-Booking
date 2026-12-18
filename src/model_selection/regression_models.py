from pathlib import Path

import joblib
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "regression"


# Regression candidates and their verified evaluation results.
# Model selection uses CV RMSE only (lower is better).
REGRESSION_MODELS = [
    {
        "name": "XGBoost Tuned",
        "artifact": "xgboost/tuned_pipeline.joblib",
        "cv_rmse": 14.8559831654,
        "cv_mae": 8.9707960395,
        "cv_r2": 0.8487313095,
        "cv_rmse_std": 0.7000315823,
        "test_rmse": 14.5150118499,
        "test_mae": 8.7531106099,
        "test_r2": 0.8526016443,
        "source": "XGBoost metadata.json",
    },
    {
        "name": "XGBoost Baseline",
        "artifact": "xgboost/baseline_pipeline.joblib",
        "cv_rmse": 16.0484804736,
        "cv_mae": 10.1405905564,
        "cv_r2": 0.8236443474,
        "cv_rmse_std": 0.6275733233,
        "test_rmse": 15.5809519255,
        "test_mae": 10.1745832643,
        "test_r2": 0.8301577149,
        "source": "XGBoost metadata.json",
    },
    {
        "name": "Random Forest Tuned",
        "artifact": "rf_tuned_pipeline.joblib",
        "cv_rmse": 15.6039,
        "cv_mae": 9.3918,
        "cv_r2": 0.8335,
        "cv_rmse_std": 0.5061,
        "test_rmse": 15.42667,
        "test_mae": 9.33097,
        "test_r2": 0.83350,
        "source": "Random Forest tuned notebook results",
    },
    {
        "name": "Random Forest Baseline",
        "artifact": "rf_baseline_pipeline.joblib",
        "cv_rmse": 16.4489788737,
        "cv_mae": 9.4995769282,
        "cv_r2": 0.8146705015,
        "cv_rmse_std": 0.4428702690,
        "test_rmse": None,
        "test_mae": None,
        "test_r2": None,
        "source": "rf_baseline_metadata.json",
    },
    {
        "name": "SVR Tuned",
        "artifact": "svr_tuned_pipeline.joblib",
        "cv_rmse": 18.6775,
        "cv_mae": 12.2785,
        "cv_r2": 0.7614,
        "cv_rmse_std": 0.3178,
        "test_rmse": 17.36077,
        "test_mae": 11.83312,
        "test_r2": 0.78914,
        "source": "SVR notebook results",
    },
    {
        "name": "SVR Baseline",
        "artifact": "svr_baseline_pipeline.joblib",
        "cv_rmse": 19.4752,
        "cv_mae": 12.5332,
        "cv_r2": 0.7407,
        "cv_rmse_std": None,
        "test_rmse": None,
        "test_mae": None,
        "test_r2": None,
        "source": "SVR notebook results",
    },
    {
        "name": "SVR PCA Tuned",
        "artifact": "svr_pca_tuned_pipeline.joblib",
        "cv_rmse": 18.6917,
        "cv_mae": 12.2222,
        "cv_r2": 0.7610,
        "cv_rmse_std": 0.3062,
        "test_rmse": 17.34359,
        "test_mae": 11.79370,
        "test_r2": 0.78956,
        "source": "SVR PCA notebook results",
    },
    {
        "name": "SVR PCA Baseline",
        "artifact": "svr_pca_baseline_pipeline.joblib",
        "cv_rmse": 19.4735,
        "cv_mae": 12.5330,
        "cv_r2": 0.7407,
        "cv_rmse_std": None,
        "test_rmse": None,
        "test_mae": None,
        "test_r2": None,
        "source": "SVR PCA notebook results",
    },
    {
        "name": "Ridge Tuned",
        "artifact": "ridge/linear_tuned_pipeline.joblib",
        "cv_rmse": 20.3610871228,
        "cv_mae": 13.9176426698,
        "cv_r2": 0.7164866786,
        "cv_rmse_std": 0.9116284917,
        "test_rmse": 19.0985380958,
        "test_mae": 13.5356970803,
        "test_r2": 0.7448132624,
        "source": "Ridge metadata.json",
    },
    {
        "name": "Ridge Baseline",
        "artifact": "ridge/linear_baseline_pipeline.joblib",
        "cv_rmse": 20.3613489142,
        "cv_mae": 13.9164885681,
        "cv_r2": 0.7164794087,
        "cv_rmse_std": 0.9091401964,
        "test_rmse": 19.0969548636,
        "test_mae": 13.5307578019,
        "test_r2": 0.7448555696,
        "source": "Ridge metadata.json",
    },
]


def get_regression_comparison():
    """
    Build a comparison of regression models with valid CV results
    and existing saved pipeline artifacts.
    """

    results = []

    for candidate in REGRESSION_MODELS:
        artifact_path = ARTIFACTS_DIR / candidate["artifact"]
        cv_rmse = candidate["cv_rmse"]

        # Exclude missing artifacts.
        if not artifact_path.is_file():
            continue

        # Exclude invalid CV RMSE values.
        if (
            cv_rmse is None
            or not isinstance(cv_rmse, (int, float))
            or not pd.notna(cv_rmse)
            or cv_rmse < 0
        ):
            continue

        results.append(
            {
                "Model": candidate["name"],
                "CV RMSE": cv_rmse,
                "CV MAE": candidate["cv_mae"],
                "CV R2": candidate["cv_r2"],
                "CV RMSE Std": candidate["cv_rmse_std"],
                "Test RMSE": candidate["test_rmse"],
                "Test MAE": candidate["test_mae"],
                "Test R2": candidate["test_r2"],
                "Artifact": str(artifact_path),
                "Source": candidate["source"],
            }
        )

    if not results:
        raise ValueError(
            "No regression models have both valid CV results and existing artifacts."
        )

    comparison = pd.DataFrame(results)

    return comparison.sort_values(
        by="CV RMSE",
        ascending=True,
    ).reset_index(drop=True)


def get_best_regression_model():
    """
    Select the regression model with the lowest CV RMSE
    and load its already-trained pipeline.
    """

    comparison = get_regression_comparison()

    best_row = comparison.iloc[0]

    best_model = joblib.load(best_row["Artifact"])

    return {
        "name": best_row["Model"],
        "model": best_model,
        "artifact_path": best_row["Artifact"],
        "selection_metric": "CV RMSE",
        "selection_score": best_row["CV RMSE"],
        "metrics": {
            "CV RMSE": best_row["CV RMSE"],
            "CV MAE": best_row["CV MAE"],
            "CV R2": best_row["CV R2"],
            "CV RMSE Std": best_row["CV RMSE Std"],
            "Test RMSE": best_row["Test RMSE"],
            "Test MAE": best_row["Test MAE"],
            "Test R2": best_row["Test R2"],
        },
    }


if __name__ == "__main__":
    print("\n========== REGRESSION MODEL COMPARISON ==========\n")

    comparison = get_regression_comparison()

    print(
        comparison.drop(columns=["Artifact"]).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    best = get_best_regression_model()

    print("\n========== BEST REGRESSION MODEL ==========")
    print("Model:", best["name"])
    print("Selection metric:", best["selection_metric"])
    print(f"Selection score: {best['selection_score']:.4f}")
    print("Artifact:", best["artifact_path"])

    print("\nMetrics:")
    for metric, value in best["metrics"].items():
        if value is not None and pd.notna(value):
            print(f"{metric}: {value:.4f}")
