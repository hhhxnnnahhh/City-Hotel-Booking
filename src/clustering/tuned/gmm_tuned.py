from pathlib import Path
import warnings
import joblib
import optuna
from optuna.samplers import NSGAIISampler
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

from src.clustering.evaluate_internal import evaluate_internal
from src.clustering.preprocessing import prepare_clustering_data
from src.clustering.preprocessing2 import prepare_clustering_data2
from src.clustering.preprocessing3 import prepare_clustering_data3
from src.clustering.preprocessing4 import prepare_clustering_data4
from src.clustering.preprocessing4_pca import prepare_clustering_data4_pca
from src.clustering.preprocessing_nodup import prepare_clustering_data_NODUP

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "gmm_tuned.joblib"

PREPROCESSOR_REGISTRY = {
    "preprocessingmain": prepare_clustering_data,
    "preprocessing2": prepare_clustering_data2,
    "NODUP": prepare_clustering_data_NODUP,
    "preprocessing3": prepare_clustering_data3,
    "preprocessing4": prepare_clustering_data4,
    "preprocessing4_pca": prepare_clustering_data4_pca,
}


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


def run_tuned_gmm(
    prep_variant: str = "preprocessingmain",
    k_min: int = 2,
    k_max: int = 8,
    cov_choices: list[str] | None = None,
    reg_covar: float = 1e-3,
    init_params: str = "k-means++",
    n_trials: int = 21,
    random_state: int = 42,
    save_to_csv: bool = True,
    save_artifact: bool = False,
    save_pca_plot: bool = False,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
):
    if prep_variant not in PREPROCESSOR_REGISTRY:
        raise ValueError(
            f"Unknown prep_variant='{prep_variant}'. "
            f"Choose from {list(PREPROCESSOR_REGISTRY.keys())}."
        )

    if cov_choices is None:
        cov_choices = ["full", "tied", "diag"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    # Load and preprocess data once before running trials
    prep_fn = PREPROCESSOR_REGISTRY[prep_variant]
    df, X_proc, _, _ = prep_fn(save_artifact=False)

    print(f"\n{'=' * 72}")
    print(f"Tuning GMM [{prep_variant}] | Shape: {X_proc.shape} | Trials: {n_trials}")
    print(f"{'=' * 72}")

    def objective(trial: optuna.trial.Trial) -> tuple[float, float]:
        k = trial.suggest_int("n_clusters", k_min, k_max)
        cov_type = trial.suggest_categorical("covariance_type", cov_choices)

        try:
            model = GaussianMixture(
                n_components=k,
                covariance_type=cov_type,
                reg_covar=reg_covar,
                init_params=init_params,
                n_init=3,
                max_iter=200,
                random_state=random_state,
            )
            labels = model.fit_predict(X_proc)
        except ValueError:
            # Guard against ill-defined covariance edge cases
            return -1.0, 999.0

        metrics = evaluate_internal(
            X_proc,
            labels,
            model_name=f"GMM Candidate (K={k}, cov={cov_type})",
            random_state=random_state,
            verbose=False,
            save_to_csv=False,
            save_pca_plot=False,
        )

        # Keep secondary Layer 1 diagnostics in trial metadata for manual review
        trial.set_user_attr("min_max_ratio", metrics["min_max_ratio"])
        trial.set_user_attr("min_cluster_pct", metrics["min_cluster_pct"])
        trial.set_user_attr("max_cluster_pct", metrics["max_cluster_pct"])
        trial.set_user_attr("cluster_shares", metrics["cluster_shares"])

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
        key=lambda tr: (tr.params["n_clusters"], tr.params["covariance_type"]),
    ):
        sil_val, dbi_val = t.values
        print(
            f"  Trial #{t.number:02d} | K={t.params['n_clusters']}, cov={t.params['covariance_type']:<4} "
            f"-> Sil={sil_val:.4f}, DBI={dbi_val:.4f}, "
            f"Min/Max={t.user_attrs['min_max_ratio']:.4f} | {t.user_attrs['cluster_shares']}"
        )

    chosen_trial = _select_default_pareto_trial(study.best_trials)
    best_k = int(chosen_trial.params["n_clusters"])
    best_cov = str(chosen_trial.params["covariance_type"])

    print(
        f"\nSelected Trial #{chosen_trial.number} [{prep_variant}] -> "
        f"n_clusters={best_k}, covariance_type='{best_cov}'"
    )

    # Fit once with the selected hyperparameters (higher n_init & max_iter for final stability)
    best_model = GaussianMixture(
        n_components=best_k,
        covariance_type=best_cov,
        reg_covar=reg_covar,
        init_params=init_params,
        n_init=5,
        max_iter=300,
        random_state=random_state,
    )
    best_labels = best_model.fit_predict(X_proc)

    if save_artifact:
        artifact_path = Path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, artifact_path)
        print(f"Saved tuned GMM artifact to: {artifact_path}")

    evaluate_internal(
        X_proc,
        best_labels,
        model_name=f"GMM Tuned [{prep_variant}] (K={best_k}, cov={best_cov})",
        random_state=random_state,
        verbose=True,
        save_to_csv=save_to_csv,
        save_pca_plot=save_pca_plot,
    )

    if "total_nights" not in df.columns:
        df["total_nights"] = (
            df["StaysInWeekendNights"] + df["StaysInWeekNights"]
        )

    summary = (
        df.assign(cluster=best_labels)
        .groupby("cluster")[["LeadTime", "ADR", "total_nights"]]
        .mean()
        .round(2)
    )
    print("\nMean booking traits per cluster:")
    print(summary)

    return study, best_model, best_labels


if __name__ == "__main__":
    # 1. Default preprocessor run (saves artifact + PCA plot + CSV row)
    run_tuned_gmm(
        prep_variant="preprocessingmain",
        save_to_csv=True,
        save_artifact=True,
        save_pca_plot=True,
    )

    # 2. Additional preprocessing variants (logged to CSV for comparison without overwriting artifact)
    for variant in ["preprocessing2", "NODUP", "preprocessing3", "preprocessing4", "preprocessing4_pca"]:
        run_tuned_gmm(
            prep_variant=variant,
            save_to_csv=True,
            save_artifact=False,
            save_pca_plot=False,
        )