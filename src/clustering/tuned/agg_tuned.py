from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
from optuna.samplers import NSGAIISampler
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering

from src.clustering.evaluate_internal import evaluate_internal, upsert_comparison_row
from src.clustering.preprocessing import prepare_clustering_data
from src.clustering.preprocessing2 import prepare_clustering_data2
from src.clustering.preprocessing3 import prepare_clustering_data3
from src.clustering.preprocessing4 import prepare_clustering_data4
from src.clustering.preprocessing4_pca import prepare_clustering_data4_pca
from src.clustering.preprocessing_nodup import prepare_clustering_data_NODUP

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
DEFAULT_ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "agglomerative_tuned.joblib"

PREPROCESSOR_REGISTRY = {
    "preprocessingmain": prepare_clustering_data,
    "preprocessing2": prepare_clustering_data2,
    "NODUP": prepare_clustering_data_NODUP,
    "preprocessing3": prepare_clustering_data3,
    "preprocessing4": prepare_clustering_data4,
    "preprocessing4_pca": prepare_clustering_data4_pca,
}

# Valid (linkage, metric) combinations supported by sklearn AgglomerativeClustering
LINKAGE_METRIC_CONFIGS = {
    "ward_euclidean": ("ward", "euclidean"),
    "complete_euclidean": ("complete", "euclidean"),
    "complete_manhattan": ("complete", "manhattan"),
    "complete_cosine": ("complete", "cosine"),
    "average_euclidean": ("average", "euclidean"),
    "average_cosine": ("average", "cosine"),
    "average_spearman": ("average", "spearman"),
}


def _compute_spearman_distance_matrix(X_sub: np.ndarray) -> np.ndarray:
    """
    Computes pairwise Spearman rank dissimilarity d(i, j) = 1 - rho(i, j)
    across rows (inspired by Nezar et al., 2026), returning a symmetric N x N matrix.
    """
    # Rank each row across features, then compute Pearson correlation on ranks
    ranks = np.apply_along_axis(
        lambda r: np.argsort(np.argsort(r)).astype(np.float64),
        axis=1,
        arr=X_sub,
    )
    corr = np.corrcoef(ranks)
    corr = np.nan_to_num(corr, nan=0.0)
    dist = np.clip(1.0 - corr, a_min=0.0, a_max=2.0)
    np.fill_diagonal(dist, 0.0)
    return dist


def _fit_agglomerative(
    X_sub: np.ndarray,
    n_clusters: int,
    linkage: str,
    metric: str,
    spearman_dist: np.ndarray | None = None,
) -> tuple[AgglomerativeClustering, np.ndarray]:
    if metric == "spearman":
        if spearman_dist is None:
            spearman_dist = _compute_spearman_distance_matrix(X_sub)
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="precomputed",
            linkage=linkage,
        )
        labels = model.fit_predict(spearman_dist)
    else:
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric=metric,
            linkage=linkage,
        )
        labels = model.fit_predict(X_sub)
    return model, labels


def plot_tuned_dendrogram(
    X_sub: np.ndarray,
    linkage: str,
    metric: str,
    spearman_dist: np.ndarray | None = None,
    p: int = 30,
    save_path: Path = DEFAULT_FIGURES_DIR / "agglomerative_tuned_dendrogram.png",
) -> Path:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if metric == "spearman":
        if spearman_dist is None:
            spearman_dist = _compute_spearman_distance_matrix(X_sub)
        condensed = squareform(spearman_dist, checks=False)
        Z = scipy_linkage(condensed, method=linkage)
    else:
        scipy_metric = "cityblock" if metric == "manhattan" else metric
        Z = scipy_linkage(X_sub, method=linkage, metric=scipy_metric)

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
    ax.set_title(
        f"Tuned Agglomerative Dendrogram "
        f"(n={len(X_sub):,}, linkage='{linkage}', metric='{metric}', top {p} merges)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Cluster Index or (Sample Count in Merged Node)", fontsize=10)
    ax.set_ylabel("Merge Distance", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved tuned dendrogram to: {save_path}")
    return save_path


def _select_default_pareto_trial(
    best_trials: list[optuna.trial.FrozenTrial],
    min_ratio_floor: float = 0.05,
) -> optuna.trial.FrozenTrial:
    """
    Picks a starting winner from the Pareto front (highest Silhouette among trials
    that avoid severe cluster collapse, falling back to highest Silhouette overall).
    """
    healthy = [
        t for t in best_trials
        if t.user_attrs.get("min_max_ratio", 0.0) >= min_ratio_floor
    ]
    pool = healthy if healthy else best_trials
    return max(pool, key=lambda t: t.values[0])


def run_tuned_agglomerative(
    prep_variant: str = "preprocessingmain",
    k_min: int = 2,
    k_max: int = 8,
    n_trials: int = 49,
    sample_size: int = 10000,
    random_state: int = 42,
    save_to_csv: bool = False,
    save_artifact: bool = False,
    save_pca_plot: bool = False,
    save_dendrogram: bool = False,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
):
    if prep_variant not in PREPROCESSOR_REGISTRY:
        raise ValueError(
            f"Unknown prep_variant='{prep_variant}'. "
            f"Choose from {list(PREPROCESSOR_REGISTRY.keys())}."
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    prep_fn = PREPROCESSOR_REGISTRY[prep_variant]
    df, X_proc, _, _ = prep_fn(save_artifact=False)

    # Reproducible representative subset (matching agg.py and sil_sample_size=10000)
    n_total = len(X_proc)
    actual_sample_size = min(sample_size, n_total)
    rng = np.random.default_rng(random_state)
    sample_idx = np.sort(rng.choice(n_total, size=actual_sample_size, replace=False))

    X_sub = X_proc[sample_idx]
    df_sub = df.iloc[sample_idx].reset_index(drop=True)

    # Precompute Spearman distance matrix once so average_spearman trials are instant
    spearman_dist = _compute_spearman_distance_matrix(X_sub)

    print(f"\n{'=' * 76}")
    print(
        f"Tuning Agglomerative [{prep_variant}] | Subset: {actual_sample_size:,} / {n_total:,} "
        f"| Cols: {X_sub.shape[1]} | Trials: {n_trials}"
    )
    print(f"{'=' * 76}")

    config_names = list(LINKAGE_METRIC_CONFIGS.keys())

    def objective(trial: optuna.trial.Trial) -> tuple[float, float]:
        k = trial.suggest_int("n_clusters", k_min, k_max)
        cfg_name = trial.suggest_categorical("linkage_metric", config_names)
        linkage, metric = LINKAGE_METRIC_CONFIGS[cfg_name]

        _, labels = _fit_agglomerative(
            X_sub,
            n_clusters=k,
            linkage=linkage,
            metric=metric,
            spearman_dist=spearman_dist,
        )

        metrics = evaluate_internal(
            X_sub,
            labels,
            model_name=f"Agglomerative Candidate (K={k}, {linkage}, {metric})",
            sil_sample_size=actual_sample_size,
            random_state=random_state,
            verbose=False,
            save_to_csv=False,
            save_pca_plot=False,
        )

        trial.set_user_attr("min_max_ratio", metrics["min_max_ratio"])
        trial.set_user_attr("min_cluster_pct", metrics["min_cluster_pct"])
        trial.set_user_attr("max_cluster_pct", metrics["max_cluster_pct"])
        trial.set_user_attr("cluster_shares", metrics["cluster_shares"])

        # Hard guardrail: reject degenerate micro-cluster splits before Pareto ranking
        if metrics["min_max_ratio"] < 0.05 or metrics["min_cluster_pct"] < 2.0:
            return -1.0, 999.0

        # Objective 1: maximize Silhouette | Objective 2: minimize Davies-Bouldin
        return metrics["silhouette"], metrics["davies_bouldin"]

    study = optuna.create_study(
        directions=["maximize", "minimize"],
        sampler=NSGAIISampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials)

    print(f"\n=== Pareto Front Trials [{prep_variant}] (Silhouette ↑, Davies-Bouldin ↓) ===")
    for t in sorted(
        study.best_trials,
        key=lambda tr: (tr.params["n_clusters"], tr.params["linkage_metric"]),
    ):
        sil_val, dbi_val = t.values
        print(
            f"  Trial #{t.number:02d} | K={t.params['n_clusters']}, cfg={t.params['linkage_metric']:<18} "
            f"-> Sil={sil_val:.4f}, DBI={dbi_val:.4f}, "
            f"Min/Max={t.user_attrs['min_max_ratio']:.4f} | {t.user_attrs['cluster_shares']}"
        )

    chosen_trial = _select_default_pareto_trial(study.best_trials)
    best_k = int(chosen_trial.params["n_clusters"])
    best_cfg = str(chosen_trial.params["linkage_metric"])
    best_linkage, best_metric = LINKAGE_METRIC_CONFIGS[best_cfg]

    print(
        f"\nSelected Trial #{chosen_trial.number} [{prep_variant}] -> "
        f"n_clusters={best_k}, linkage='{best_linkage}', metric='{best_metric}'"
    )

    best_model, best_labels = _fit_agglomerative(
        X_sub,
        n_clusters=best_k,
        linkage=best_linkage,
        metric=best_metric,
        spearman_dist=spearman_dist,
    )

    if save_dendrogram:
        plot_tuned_dendrogram(
            X_sub,
            linkage=best_linkage,
            metric=best_metric,
            spearman_dist=spearman_dist,
            p=30,
            save_path=DEFAULT_FIGURES_DIR / f"agglomerative_tuned_dendrogram_{prep_variant}.png",
        )

    model_label = (
        f"Agglomerative Tuned [{prep_variant}] "
        f"(K={best_k}, {best_linkage}, {best_metric}, n={actual_sample_size})"
    )

    metrics = evaluate_internal(
        X_sub,
        best_labels,
        model_name=model_label,
        sil_sample_size=actual_sample_size,
        random_state=random_state,
        verbose=True,
        save_to_csv=False,
        save_pca_plot=save_pca_plot,
    )

    metrics.update(
        {
            "linkage": best_linkage,
            "metric": best_metric,
            "sample_size": actual_sample_size,
            "random_state": random_state,
            "params": str(best_model.get_params()),
        }
    )

    if save_to_csv:
        upsert_comparison_row(metrics)
        print(f"Logged metrics & parameters for '{model_label}' to outputs/clustering_comparison.csv")

    if "total_nights" not in df_sub.columns:
        df_sub["total_nights"] = (
            df_sub["StaysInWeekendNights"] + df_sub["StaysInWeekNights"]
        )

    summary = (
        df_sub.assign(cluster=best_labels)
        .groupby("cluster")[["LeadTime", "ADR", "total_nights"]]
        .mean()
        .round(2)
    )
    print("\nMean booking traits per cluster (10k representative subset):")
    print(summary)

    if save_artifact:
        artifact_path = Path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": best_model,
                "prep_variant": prep_variant,
                "sample_idx": sample_idx,
                "labels": best_labels,
                "linkage": best_linkage,
                "metric": best_metric,
                "params": best_model.get_params(),
                "random_state": random_state,
            },
            artifact_path,
        )
        print(f"Saved tuned Agglomerative artifact to: {artifact_path}")

    return study, best_model, best_labels, sample_idx


if __name__ == "__main__":
    # 1. Default preprocessor run (saves artifact + dendrogram + PCA plot + CSV row)
    run_tuned_agglomerative(
        prep_variant="preprocessingmain",
        save_to_csv=True,
        save_artifact=True,
        save_pca_plot=True,
        save_dendrogram=True,
    )

    # 2. Additional preprocessing variants (logged to CSV for comparison without overwriting artifact)
    for variant in ["preprocessing2", "NODUP", "preprocessing3", "preprocessing4", "preprocessing4_pca"]:
        run_tuned_agglomerative(
            prep_variant=variant,
            save_to_csv=True,
            save_artifact=False,
            save_pca_plot=False,
            save_dendrogram=False,
        )