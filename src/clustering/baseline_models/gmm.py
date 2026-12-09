import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from src.clustering.evaluate_internal import evaluate_internal
from src.clustering.preprocessing import prepare_clustering_data


def run_baseline_gmm(
    X_proc: np.ndarray,
    df: pd.DataFrame | None = None,
    n_components: int = 3,
    covariance_type: str = "full",
    random_state: int = 42,
    save_to_csv: bool = False,
) -> tuple[GaussianMixture, np.ndarray, dict]:
    """
    Runs untuned Baseline Gaussian Mixture Model (K=3, covariance_type='full')
    and evaluates it with Layer 1 internal metrics.
    """
    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        reg_covar=1e-4,
        random_state=random_state,
    )
    labels = model.fit_predict(X_proc)

    metrics = evaluate_internal(
        X_proc,
        labels,
        model_name=f"GMM Baseline (K={n_components}, cov={covariance_type})",
        random_state=random_state,
        verbose=True,
        save_to_csv=save_to_csv,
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
    run_baseline_gmm(X_proc, df=df, n_components=10, covariance_type="full", random_state=42)