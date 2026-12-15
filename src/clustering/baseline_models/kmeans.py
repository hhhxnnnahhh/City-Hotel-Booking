from pathlib import Path
import joblib
import numpy as np
from sklearn.cluster import KMeans

from src.clustering.evaluate_internal import evaluate_internal
from src.clustering.preprocessing import prepare_clustering_data

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "kmeans_baseline.joblib"


def run_baseline_kmeans(
    k: int = 3,
    random_state: int = 42,
    n_init: int = 10,
    save_to_csv: bool = False,
    save_artifact: bool = False,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
):
    df, X_proc, _, _ = prepare_clustering_data(save_artifact=False)

    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=n_init,
        random_state=random_state,
    )
    labels = model.fit_predict(X_proc)

    if save_artifact:
        artifact_path = Path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, artifact_path)
        print(f"Saved K-Means artifact to: {artifact_path}")

    evaluate_internal(
        X_proc,
        labels,
        model_name=f"K-Means Baseline (K={k})",
        random_state=random_state,
        save_to_csv=save_to_csv,
    )

    summary = (
        df.assign(cluster=labels)
        .groupby("cluster")[["LeadTime", "ADR", "total_nights"]]
        .mean()
        .round(2)
    )
    print("\nMean booking traits per cluster:")
    print(summary)

    return model, labels


if __name__ == "__main__":
    run_baseline_kmeans(k=3)