from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from sklearn.cluster import AgglomerativeClustering

from src.clustering.evaluate_internal import evaluate_internal, upsert_comparison_row
from src.clustering.preprocessing import prepare_clustering_data

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
DEFAULT_ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "agglomerative_baseline.joblib"


def plot_dendrogram(
    X_sub: np.ndarray,
    method: str = "ward",
    metric: str = "euclidean",
    distance_threshold: float | None = None,
    p: int = 30,
    save_path: Path = DEFAULT_FIGURES_DIR / "agglomerative_dendrogram.png",
) -> Path:
    """
    Computes the hierarchical linkage matrix on the representative subset
    and saves a truncated dendrogram showing the top `p` merged clusters,
    optionally drawing the horizontal cut threshold.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    Z = scipy_linkage(X_sub, method=method, metric=metric)

    fig, ax = plt.subplots(figsize=(12, 6))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=p,
        leaf_rotation=45.0,
        leaf_font_size=9.0,
        show_contracted=True,
        ax=ax,
    )

    if distance_threshold is not None:
        ax.axhline(
            y=distance_threshold,
            color="crimson",
            linestyle="--",
            linewidth=1.5,
            label=f"Cut Threshold = {distance_threshold}",
        )
        ax.legend(loc="upper right")

    ax.set_title(
        f"Agglomerative Hierarchical Clustering Dendrogram "
        f"(n={len(X_sub):,}, threshold={distance_threshold}, linkage='{method}', top {p} merges)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Cluster Index or (Sample Count in Merged Node)", fontsize=10)
    ax.set_ylabel("Merge Distance", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved dendrogram to: {save_path}")
    return save_path


def run_baseline_agglomerative(
    n_clusters: int | None = 3,
    linkage: str = "ward",
    metric: str = "euclidean",
    distance_threshold: float | None = None,
    compute_full_tree: bool | str = "auto",
    memory=None,
    sample_size: int = 10000,
    random_state: int = 42,
    save_to_csv: bool = True,
    save_pca_plot: bool = True,
    save_dendrogram: bool = True,
    save_artifact: bool = False,
):
    """
    Runs Agglomerative Hierarchical Clustering on a reproducible
    representative subset of H2_clean_linearreg.csv (to avoid O(N^2) ~49 GB
    pairwise distance memory overhead on 78,890 rows), logging all active
    hyperparameters and metrics to outputs/clustering_comparison.csv.
    """
    df, X_proc, _, _ = prepare_clustering_data(save_artifact=False)

    # Reproducible representative subset (matching sil_sample_size=10000)
    n_total = len(X_proc)
    actual_sample_size = min(sample_size, n_total)
    rng = np.random.default_rng(random_state)
    sample_idx = np.sort(rng.choice(n_total, size=actual_sample_size, replace=False))

    X_sub = X_proc[sample_idx]
    df_sub = df.iloc[sample_idx].reset_index(drop=True)

    print(
        f"Representative Subset: {actual_sample_size:,} / {n_total:,} rows "
        f"(random_state={random_state})"
    )

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric=metric,
        linkage=linkage,
        distance_threshold=distance_threshold,
        compute_full_tree=compute_full_tree,
        memory=memory,
    )
    active_params = model.get_params()
    print(f"Active Model Parameters: {active_params}")

    labels = model.fit_predict(X_sub)
    discovered_k = model.n_clusters_

    if save_dendrogram:
        dendro_name = (
            f"agglomerative_dendrogram_thresh_{int(distance_threshold)}.png"
            if distance_threshold is not None
            else "agglomerative_dendrogram.png"
        )
        plot_dendrogram(
            X_sub,
            method=linkage,
            metric=metric,
            distance_threshold=distance_threshold,
            p=30,
            save_path=DEFAULT_FIGURES_DIR / dendro_name,
        )

    thresh_tag = f", thresh={distance_threshold}" if distance_threshold is not None else ""
    model_label = f"Agglomerative Baseline (K={discovered_k}, {linkage}{thresh_tag}, n={actual_sample_size})"

    # Compute Layer 1 metrics without saving yet so we can attach model params first
    metrics = evaluate_internal(
        X_sub,
        labels,
        model_name=model_label,
        sil_sample_size=actual_sample_size,
        random_state=random_state,
        verbose=True,
        save_to_csv=False,
        save_pca_plot=save_pca_plot,
    )

    # Record active model parameters alongside evaluation metrics in the CSV
    metrics.update(
        {
            "linkage": linkage,
            "metric": metric,
            "distance_threshold": distance_threshold if distance_threshold is not None else "None",
            "compute_full_tree": str(compute_full_tree),
            "sample_size": actual_sample_size,
            "random_state": random_state,
            "params": str(active_params),
        }
    )

    if save_to_csv:
        upsert_comparison_row(metrics)
        print(f"Logged metrics & parameters for '{model_label}' to outputs/clustering_comparison.csv")

    summary = (
        df_sub.assign(cluster=labels)
        .groupby("cluster")[["LeadTime", "ADR", "total_nights"]]
        .mean()
        .round(2)
    )
    print("\nMean booking traits per cluster (10k representative subset):")
    print(summary)

    if save_artifact:
        DEFAULT_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": model,
                "sample_idx": sample_idx,
                "labels": labels,
                "params": active_params,
                "random_state": random_state,
            },
            DEFAULT_ARTIFACT_PATH,
        )
        print(f"Saved model artifact to: {DEFAULT_ARTIFACT_PATH}")

    return model, labels, sample_idx


if __name__ == "__main__":
    run_baseline_agglomerative(
        n_clusters=3,
        linkage="ward",
        metric="euclidean",
        distance_threshold=None,
        compute_full_tree="auto",
        memory=None,
        sample_size=10000,
        random_state=42,
        save_to_csv=True,
        save_pca_plot=False,
        save_dendrogram=False,
        save_artifact=False,
    )