import numpy as np
from sklearn.cluster import KMeans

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

    counts = np.bincount(labels, minlength=k)
    shares = counts / len(X_proc)

    print(f"Baseline K-Means (K={k}) | Inertia: {model.inertia_:.2f}")
    for cluster_id in range(k):
        print(f"  Cluster {cluster_id}: {counts[cluster_id]} rows ({shares[cluster_id]:.1%})")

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