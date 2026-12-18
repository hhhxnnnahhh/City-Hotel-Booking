
from pathlib import Path

import joblib
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
COMPARISON_PATH = PROJECT_ROOT / "outputs" / "clustering_comparison.csv"

MODEL_PATH = ARTIFACTS_DIR / "clustering_best_model.joblib"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "clustering_preprocessor_v4_pca.joblib"


def get_clustering_comparison():
    """Load clustering model comparison results."""

    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(
            f"Comparison file not found: {COMPARISON_PATH}"
        )

    return pd.read_csv(COMPARISON_PATH)


def get_best_clustering_model():
    """
    Load the official tuned K-Means champion.

    Champion:
    - K-Means
    - preprocessing4_pca
    - K = 3
    - Trained on 53,035 deduplicated bookings
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"K-Means model not found: {MODEL_PATH}"
        )

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessor not found: {PREPROCESSOR_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    return {
        "name": "Tuned K-Means (preprocessing4_pca)",
        "model": model,
        "preprocessor": preprocessor,
        "artifact_path": MODEL_PATH,
        "selection_metric": "Silhouette Score",
        "selection_score": 0.1505,
        "metrics": {
            "Silhouette": 0.1505,
            "Davies-Bouldin": 2.2386,
            "Min Cluster %": 2.38,
            "Max Cluster %": 67.64,
            "Min/Max Ratio": 0.0352,
            "Number of Clusters": 3,
        },
    }
