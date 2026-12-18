
from pathlib import Path

import joblib
import pandas as pd


# Project root
ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_DIR = ROOT / "artifacts" / "classification"
OUTPUT_DIR = ROOT / "outputs" / "classification"


# Every saved classification model and its corresponding results file
CLASSIFICATION_MODELS = [
    {
        "folder": "decision_tree",
        "name": "Decision Tree",
        "artifact": "decision_tree_baseline.joblib",
        "results": "decision_tree/results.csv",
    },
    {
        "folder": "decision_tree_tuned",
        "name": "Tuned Decision Tree",
        "artifact": "decision_tree_tuned.joblib",
        "results": "decision_tree/tuned/results.csv",
    },
    {
        "folder": "gradient_boosting",
        "name": "Gradient Boosting",
        "artifact": "gradient_boosting_baseline.joblib",
        "results": "gradient_boosting/results.csv",
    },
    {
        "folder": "gradient_boosting_tuned",
        "name": "Tuned Gradient Boosting",
        "artifact": "gradient_boosting_tuned.joblib",
        "results": "gradient_boosting/tuned/results.csv",
    },
    {
        "folder": "knn",
        "name": "K-Nearest Neighbors",
        "artifact": "knn_baseline.joblib",
        "results": "knn/results.csv",
    },
    {
        "folder": "knn_tuned",
        "name": "Tuned K-Nearest Neighbors",
        "artifact": "knn_tuned.joblib",
        "results": "knn/tuned/results.csv",
    },
    {
        "folder": "logistic_regression",
        "name": "Logistic Regression",
        "artifact": "logistic_regression_baseline.joblib",
        "results": "logistic_regression/results.csv",
    },
    {
        "folder": "logistic_regression_tuned",
        "name": "Tuned Logistic Regression",
        "artifact": "logistic_regression_tuned.joblib",
        "results": "logistic_regression/tuned/results.csv",
    },
]


def get_classification_comparison():

    results = []

    for item in CLASSIFICATION_MODELS:

        results_path = OUTPUT_DIR / item["results"]
        artifact_path = ARTIFACT_DIR / item["artifact"]

        if not results_path.exists():
            raise FileNotFoundError(
                f"Results file not found: {results_path}"
            )

        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {artifact_path}"
            )

        # Read the model's evaluation results
        df = pd.read_csv(results_path)

        if df.empty:
            raise ValueError(f"No results found in {results_path}")

        row = df.iloc[0]

        results.append({
            "Model": row["Model"],
            "Accuracy": row["Accuracy"],
            "Precision": row["Precision"],
            "Recall": row["Recall"],
            "F1-score": row["F1-score"],
            "ROC-AUC": row["ROC-AUC"],
            "Artifact": str(artifact_path),
        })

    comparison = pd.DataFrame(results)

    return comparison.sort_values(
        by="F1-score",
        ascending=False
    ).reset_index(drop=True)


def get_best_classification_model(metric="F1-score"):

    comparison = get_classification_comparison()

    if metric not in comparison.columns:
        raise ValueError(f"Invalid selection metric: {metric}")

    # Select the model with the highest chosen metric
    best_row = comparison.loc[comparison[metric].idxmax()]

    # Load its already-trained pipeline
    best_model = joblib.load(best_row["Artifact"])

    return {
        "name": best_row["Model"],
        "model": best_model,
        "artifact_path": best_row["Artifact"],
        "selection_metric": metric,
        "selection_score": best_row[metric],
        "metrics": {
            "Accuracy": best_row["Accuracy"],
            "Precision": best_row["Precision"],
            "Recall": best_row["Recall"],
            "F1-score": best_row["F1-score"],
            "ROC-AUC": best_row["ROC-AUC"],
        },
    }


if __name__ == "__main__":

    print("\n========== CLASSIFICATION MODEL COMPARISON ==========\n")

    comparison = get_classification_comparison()

    print(
        comparison.drop(columns=["Artifact"]).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    best = get_best_classification_model()

    print("\n========== BEST CLASSIFICATION MODEL ==========")
    print("Model:", best["name"])
    print("Selection metric:", best["selection_metric"])
    print(f"Selection score: {best['selection_score']:.4f}")
    print("Artifact:", best["artifact_path"])
    print("\nMetrics:")

    for metric, value in best["metrics"].items():
        print(f"{metric}: {value:.4f}")

