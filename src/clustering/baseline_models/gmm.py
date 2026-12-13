from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from src.clustering.evaluate_internal import evaluate_internal
from src.clustering.preprocessing import prepare_clustering_data

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "gmm_baseline.joblib"


def run_baseline_gmm(
    X_proc: np.ndarray,
    df: pd.DataFrame | None = None,
    n_components: int = 4,
    covariance_type: str = "diag",
    random_state: int = 42,
    save_to_csv: bool = False,
    save_artifact: bool = False,
    save_pca_plot: bool = False,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
) -> tuple[GaussianMixture, np.ndarray, dict]:
    """
    Runs untuned Baseline Gaussian Mixture Model (K=4, covariance_type='diag'),
    evaluates it with Layer 1 internal metrics, and optionally saves the fitted
    model artifact to disk.
    """
    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        reg_covar=1e-4,
        random_state=random_state,
    )
    labels = model.fit_predict(X_proc)

    if save_artifact:
        artifact_path = Path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, artifact_path)
        print(f"Saved GMM artifact to: {artifact_path}")

    metrics = evaluate_internal(
        X_proc,
        labels,
        model_name=f"GMM Baseline cov={covariance_type}",
        random_state=random_state,
        verbose=True,
        save_to_csv=save_to_csv,
        save_pca_plot=save_pca_plot,
    )

    # GMM-specific probabilistic check
    probs = model.predict_proba(X_proc)
    print(f"BIC: {model.bic(X_proc):,.1f} | Mean Assignment Confidence: {probs.max(axis=1).mean():.3f}")

    if df is not None:
        summary = (
            df.assign(cluster=labels)
            .groupby("cluster")[["LeadTime", "ADR", "total_nights"]]
            .mean()
            .round(2)
        )
        print("\nMean booking traits per cluster:")
        print(summary)

    return model, labels, metrics


if __name__ == "__main__":
    df, X_proc, _, _ = prepare_clustering_data(save_artifact=False)
    run_baseline_gmm(
        X_proc,
        df=df,
        n_components=7,
        covariance_type="diag",
        random_state=42,
        save_to_csv=False,
        save_artifact=False,
        save_pca_plot=False,
    )