import numpy as np
from sklearn.cluster import KMeans

from src.clustering.evaluate_internal import evaluate_internal
from src.clustering.preprocessing import prepare_clustering_data


def run_baseline_kmeans(k: int = 3, random_state: int = 42, n_init: int = 10):
    df, X_proc, _, _ = prepare_clustering_data(save_artifact=False)

    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=n_init,
        random_state=random_state,
    )
    labels = model.fit_predict(X_proc)

    evaluate_internal(X_proc, labels, model_name=f"K-Means Baseline (K={k})", save_to_csv=True)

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