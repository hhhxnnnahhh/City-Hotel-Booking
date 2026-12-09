from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMPARISON_PATH = PROJECT_ROOT / "outputs" / "clustering_comparison.csv"


def upsert_comparison_row(
    metrics: dict,
    csv_path: Path = DEFAULT_COMPARISON_PATH,
) -> pd.DataFrame:
    """
    Inserts or updates a single model row (keyed by 'model') in
    outputs/clustering_comparison.csv without duplicating entries across re-runs.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([metrics])

    if csv_path.exists():
        df_existing = pd.read_csv(csv_path)
        df_existing = df_existing[df_existing["model"] != metrics["model"]]
        df_updated = pd.concat([df_existing, new_row], ignore_index=True)
    else:
        df_updated = new_row

    df_updated.to_csv(csv_path, index=False)
    return df_updated


def evaluate_internal(
    X: np.ndarray,
    labels: np.ndarray,
    model_name: str = "Model",
    sil_sample_size: int = 10000,
    random_state: int = 42,
    verbose: bool = True,
    save_to_csv: bool = False,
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

    metrics = {
        "model": model_name,
        "n_clusters": int(n_clusters),
        "silhouette": round(sil, 4),
        "davies_bouldin": round(dbi, 4),
        "min_max_ratio": round(min_max_ratio, 4),
        "min_cluster_pct": round(float(shares.min() * 100), 2),
        "max_cluster_pct": round(float(shares.max() * 100), 2),
        "cluster_shares": shares_str,
    }

    if save_to_csv:
        upsert_comparison_row(metrics)

    return metrics