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
    n_components: int = 3,
    covariance_type: str = "full",
    reg_covar: float = 1e-4,
    random_state: int = 42,
    save_to_csv: bool = False,
    save_artifact: bool = False,
    save_pca_plot: bool = False,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
) -> tuple[GaussianMixture, np.ndarray, dict]:
    """
    Runs untuned Baseline Gaussian Mixture Model, logs active model parameters,
    evaluates Layer 1 internal metrics (Silhouette, DBI, cluster shares, min/max ratio),
    and optionally saves the fitted model artifact to disk.
    """
    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        reg_covar=reg_covar,
        random_state=random_state,
    )

    print("=== GMM Baseline Run Configuration ===")
    for param_name, param_val in model.get_params().items():
        print(f"  {param_name:<18}: {param_val}")

    labels = model.fit_predict(X_proc)

    if save_artifact:
        artifact_path = Path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, artifact_path)
        print(f"\nSaved GMM baseline artifact to: {artifact_path}")

    metrics = evaluate_internal(
        X_proc,
        labels,
        model_name=f"GMM Baseline (cov={covariance_type})",
        random_state=random_state,
        verbose=True,
        save_to_csv=save_to_csv,
        save_pca_plot=save_pca_plot,
    )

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
        n_components=3,
        covariance_type="full",
        reg_covar=1e-4,
        random_state=42,
        save_to_csv=True,
        save_artifact=False,
        save_pca_plot=False,
    )