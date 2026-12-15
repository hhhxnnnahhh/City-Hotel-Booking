from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMPARISON_PATH = PROJECT_ROOT / "outputs" / "clustering_comparison.csv"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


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


def plot_clusters_pca_2d(
    X: np.ndarray,
    labels: np.ndarray,
    model_name: str = "Model",
    sample_size: int = 10000,
    random_state: int = 42,
    save_path: str | Path | None = None,
) -> Path:
    """
    Projects X onto 2D PCA space (matching the team's PCA(n_components=2) convention)
    and saves a cluster scatter plot to outputs/figures/.
    """
    pca_2d = PCA(n_components=2, random_state=random_state)
    X_2d = pca_2d.fit_transform(X)

    # Subsample for crisp scatter rendering without overplotting all 78,890 points
    if len(X_2d) > sample_size:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X_2d), size=sample_size, replace=False)
        X_plot = X_2d[idx]
        labels_plot = labels[idx]
    else:
        X_plot = X_2d
        labels_plot = labels

    if save_path is None:
        safe_name = (
            model_name.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("=", "")
            .replace(",", "")
        )
        save_path = DEFAULT_FIGURES_DIR / f"pca_2d_{safe_name}.png"
    else:
        save_path = Path(save_path)

    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    for cluster_id in np.unique(labels_plot):
        mask = labels_plot == cluster_id
        lbl = f"Noise (-1)" if cluster_id == -1 else f"Cluster {cluster_id}"
        ax.scatter(
            X_plot[mask, 0],
            X_plot[mask, 1],
            s=10,
            alpha=0.45,
            label=lbl,
        )

    var_1 = pca_2d.explained_variance_ratio_[0] * 100
    var_2 = pca_2d.explained_variance_ratio_[1] * 100
    ax.set_xlabel(f"PC1 ({var_1:.2f}% variance)")
    ax.set_ylabel(f"PC2 ({var_2:.2f}% variance)")
    ax.set_title(f"2D PCA Cluster Projection — {model_name}")
    ax.legend(markerscale=2, frameon=True)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 2D PCA cluster plot to: {save_path}")
    return save_path


def evaluate_internal(
    X: np.ndarray,
    labels: np.ndarray,
    model_name: str = "Model",
    sil_sample_size: int = 10000,
    random_state: int = 42,
    verbose: bool = True,
    save_to_csv: bool = False,
    save_pca_plot: bool = False,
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

    if save_pca_plot:
        plot_clusters_pca_2d(
            X,
            labels,
            model_name=model_name,
            sample_size=sil_sample_size,
            random_state=random_state,
        )

    return metrics