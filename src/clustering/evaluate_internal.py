import numpy as np
from sklearn.metrics import davies_bouldin_score, silhouette_score


def evaluate_internal(
    X: np.ndarray,
    labels: np.ndarray,
    model_name: str = "Model",
    sil_sample_size: int = 10000,
    random_state: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Layer 1 unsupervised geometric evaluation (strictly label-free & model-agnostic).
    Computes bounded Silhouette Score, Davies-Bouldin Index (ideal = 0),
    full cluster percentage shares, and min/max cluster size ratio.
    """
    unique_clusters = np.unique(labels[labels >= 0])
    n_clusters = len(unique_clusters)
    n_samples = len(X)

    if n_clusters < 2:
        raise ValueError(f"{model_name}: need at least 2 clusters, got {n_clusters}.")

    sample_size = min(sil_sample_size, n_samples)
    sil = float(
        silhouette_score(X, labels, sample_size=sample_size, random_state=random_state)
    )
    dbi = float(davies_bouldin_score(X, labels))

    counts = np.array([(labels == c).sum() for c in unique_clusters])
    shares = counts / n_samples
    min_max_ratio = float(shares.min() / shares.max())

    shares_str = " | ".join(
        [f"C{c}: {s * 100:.1f}%" for c, s in zip(unique_clusters, shares)]
    )

    if verbose:
        print(f"\n=== Layer 1 Internal Evaluation: {model_name} (K={n_clusters}) ===")
        print(f"  Silhouette Score (higher = better) : {sil:.4f}")
        print(f"  Davies-Bouldin   (ideal  = 0.0000) : {dbi:.4f}")
        print(f"  Cluster Shares                     : {shares_str}")
        print(f"  Min/Max Size Ratio                 : {min_max_ratio:.4f}")

    return {
        "model": model_name,
        "n_clusters": int(n_clusters),
        "silhouette": round(sil, 4),
        "davies_bouldin": round(dbi, 4),
        "min_max_ratio": round(min_max_ratio, 4),
        "min_cluster_pct": round(float(shares.min() * 100), 2),
        "max_cluster_pct": round(float(shares.max() * 100), 2),
        "cluster_shares": shares_str,
    }