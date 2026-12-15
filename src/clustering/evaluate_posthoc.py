from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import pairwise_distances_argmin_min

from src.clustering.evaluate_internal import evaluate_internal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MASTER_CSV = PROJECT_ROOT / "outputs" / "clustering_posthoc_results.csv"


def _align_df_to_labels(
    df: pd.DataFrame,
    labels: np.ndarray,
    sample_idx: np.ndarray | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Aligns the full 47-column DataFrame with `labels`, supporting both full-dataset
    runs (78,890 rows) and subsampled runs (e.g., 10,000-row Agglomerative runs).
    """
    n_labels = len(labels)
    n_df = len(df)

    if sample_idx is not None:
        if len(sample_idx) != n_labels:
            raise ValueError(
                f"Length mismatch: len(sample_idx)={len(sample_idx)} vs len(labels)={n_labels}."
            )
        df_aligned = df.iloc[sample_idx].reset_index(drop=True).copy()
    elif n_labels == n_df:
        df_aligned = df.reset_index(drop=True).copy()
    elif n_labels < n_df:
        rng = np.random.default_rng(random_state)
        inferred_idx = np.sort(rng.choice(n_df, size=n_labels, replace=False))
        df_aligned = df.iloc[inferred_idx].reset_index(drop=True).copy()
    else:
        raise ValueError(f"len(labels)={n_labels} cannot exceed len(df)={n_df}.")

    if "total_nights" not in df_aligned.columns and {
        "StaysInWeekendNights",
        "StaysInWeekNights",
    }.issubset(df_aligned.columns):
        df_aligned["total_nights"] = (
            df_aligned["StaysInWeekendNights"] + df_aligned["StaysInWeekNights"]
        )

    if "total_guests" not in df_aligned.columns and {"Adults", "Children", "Babies"}.issubset(
        df_aligned.columns
    ):
        df_aligned["total_guests"] = (
            df_aligned["Adults"]
            + df_aligned["Children"].fillna(0)
            + df_aligned["Babies"].fillna(0)
        )

    return df_aligned


def _top_category_with_pct(series: pd.Series) -> str:
    clean = series.dropna().astype(str)
    if clean.empty:
        return "N/A"
    vc = clean.value_counts(normalize=True) * 100.0
    return f"{vc.index[0]} ({vc.iloc[0]:.1f}%)"


def _top_n_categories_with_pct(series: pd.Series, n: int = 3) -> str:
    clean = series.dropna().astype(str)
    if clean.empty:
        return "N/A"
    vc = clean.value_counts(normalize=True).head(n) * 100.0
    return ", ".join([f"{cat} ({pct:.1f}%)" for cat, pct in vc.items()])


def _category_breakdown_pct(series: pd.Series, categories: list[str], prefix: str) -> dict:
    clean = series.dropna().astype(str)
    if clean.empty:
        return {f"{prefix}_{c}_pct": 0.0 for c in categories}
    vc = clean.value_counts(normalize=True) * 100.0
    return {f"{prefix}_{c}_pct": round(float(vc.get(c, 0.0)), 2) for c in categories}


def _extract_params_str(estimator, extra_params: dict | None = None) -> str:
    params_dict = {}
    if estimator is not None and hasattr(estimator, "get_params"):
        raw = estimator.get_params(deep=False)
        keep_keys = [
            "n_clusters",
            "n_components",
            "covariance_type",
            "reg_covar",
            "init",
            "init_params",
            "n_init",
            "linkage",
            "metric",
            "distance_threshold",
            "random_state",
        ]
        params_dict.update({k: raw[k] for k in keep_keys if k in raw and raw[k] is not None})
    if extra_params:
        params_dict.update(extra_params)
    return ", ".join([f"{k}={v}" for k, v in params_dict.items()]) if params_dict else "N/A"


def _upsert_posthoc_rows(new_df: pd.DataFrame, csv_path: Path = DEFAULT_MASTER_CSV) -> pd.DataFrame:
    """
    Upserts rows into the single master CSV keyed by (model_name, prep_name),
    so re-running an experiment updates its rows cleanly while preserving other runs.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        model_val = new_df["model_name"].iloc[0]
        prep_val = new_df["prep_name"].iloc[0]
        mask_keep = ~(
            (existing["model_name"] == model_val) & (existing["prep_name"] == prep_val)
        )
        combined = pd.concat([existing[mask_keep], new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(csv_path, index=False)
    return combined


def _compute_temporal_metrics(
    df: pd.DataFrame,
    preprocessor,
    estimator,
    split_year: int = 2017,
    random_state: int = 42,
) -> dict[int, dict]:
    """
    Fits cloned preprocessor + estimator on ArrivalDateYear < split_year (2015-2016)
    and evaluates segment share & cancellation stability on ArrivalDateYear == split_year (2017).
    """
    train_mask = df["ArrivalDateYear"] < split_year
    test_mask = df["ArrivalDateYear"] == split_year
    df_train = df.loc[train_mask].reset_index(drop=True).copy()
    df_test = df.loc[test_mask].reset_index(drop=True).copy()

    if df_train.empty or df_test.empty:
        return {}

    prep_cloned = clone(preprocessor)
    X_train = prep_cloned.fit_transform(df_train)
    X_test = prep_cloned.transform(df_test)

    model_cloned = clone(estimator)
    train_labels = model_cloned.fit_predict(X_train)
    test_labels = model_cloned.predict(X_test)

    train_int = evaluate_internal(
        X_train, train_labels, model_name="temp_train", random_state=random_state, verbose=False
    )
    test_int = evaluate_internal(
        X_test, test_labels, model_name="temp_test", random_state=random_state, verbose=False
    )

    df_train["cluster"] = train_labels
    df_test["cluster"] = test_labels

    temporal_map = {}
    for cid in sorted(np.unique(np.concatenate([train_labels, test_labels]))):
        tr_grp = df_train[df_train["cluster"] == cid]
        te_grp = df_test[df_test["cluster"] == cid]
        tr_share = (len(tr_grp) / len(df_train)) * 100.0
        te_share = (len(te_grp) / len(df_test)) * 100.0
        tr_cancel = float(tr_grp["IsCanceled"].mean() * 100.0) if len(tr_grp) > 0 else np.nan
        te_cancel = float(te_grp["IsCanceled"].mean() * 100.0) if len(te_grp) > 0 else np.nan

        temporal_map[int(cid)] = {
            "temp_2015_16_share_pct": round(tr_share, 2),
            "temp_2017_share_pct": round(te_share, 2),
            "temp_share_drift_pp": round(te_share - tr_share, 2),
            "temp_2015_16_cancel_pct": round(tr_cancel, 2),
            "temp_2017_cancel_pct": round(te_cancel, 2),
            "temp_2015_16_sil": train_int["silhouette"],
            "temp_2017_sil": test_int["silhouette"],
        }
    return temporal_map


def evaluate_posthoc(
    df: pd.DataFrame,
    X_proc: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    prep_name: str,
    estimator=None,
    preprocessor=None,
    extra_params: dict | None = None,
    sample_idx: np.ndarray | None = None,
    run_temporal_check: bool = True,
    split_year: int = 2017,
    random_state: int = 42,
    save_to_csv: bool = True,
    csv_path: Path = DEFAULT_MASTER_CSV,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Unified Layer 2 Post-Hoc Evaluation Module:
    Takes a fitted clustering model, preprocessor, data, and labels, computes:
      1. Model & Preprocessor metadata + exact hyperparameters
      2. Layer 1 internal geometric scores (Silhouette, DBI, Min/Max Ratio, Shares)
      3. Post-hoc held-out outcome & loyalty profiling (IsCanceled, Lift, Revenue at Risk,
         IsRepeatedGuest, has_company, Top 3 Nationalities)
      4. Full within-cluster % breakdowns (DepositType, MarketSegment, CustomerType, binary flags)
      5. Real-booking medoid persona card per cluster
      6. 2015-2016 -> 2017 temporal stability check (when estimator supports `.predict()`)
    And upserts all rows into ONE single master CSV: `outputs/clustering_posthoc_results.csv`.
    """
    if len(X_proc) != len(labels):
        raise ValueError(
            f"X_proc rows ({len(X_proc)}) must match labels length ({len(labels)})."
        )

    df_work = _align_df_to_labels(
        df, labels=labels, sample_idx=sample_idx, random_state=random_state
    )
    labels_arr = np.asarray(labels)
    df_work["cluster"] = labels_arr

    valid_mask = labels_arr >= 0
    valid_df = df_work[valid_mask].copy()
    X_valid = X_proc[valid_mask]
    valid_labels = labels_arr[valid_mask]

    if valid_df.empty:
        raise ValueError("No valid non-negative cluster labels found.")

    # 1. Layer 1 Internal Metrics
    internal_metrics = evaluate_internal(
        X_valid,
        valid_labels,
        model_name=f"{model_name} [{prep_name}]",
        random_state=random_state,
        verbose=False,
        save_to_csv=False,
    )

    params_str = _extract_params_str(estimator, extra_params=extra_params)

    # 2. Temporal Stability Check (if inductive estimator & preprocessor are passed)
    temporal_map = {}
    if (
        run_temporal_check
        and preprocessor is not None
        and estimator is not None
        and hasattr(estimator, "predict")
        and "ArrivalDateYear" in df.columns
    ):
        temporal_map = _compute_temporal_metrics(
            df=df,
            preprocessor=preprocessor,
            estimator=estimator,
            split_year=split_year,
            random_state=random_state,
        )

    # 3. Group Country into Top 10 overall + 'Other'
    if "Country" in valid_df.columns:
        top10_countries = valid_df["Country"].dropna().value_counts().head(10).index
        valid_df["Country_Top10"] = np.where(
            valid_df["Country"].isin(top10_countries),
            valid_df["Country"].astype(str),
            "Other",
        )
    else:
        valid_df["Country_Top10"] = "N/A"

    valid_df["booking_revenue"] = (
        valid_df["ADR"].clip(lower=0) * valid_df["total_nights"].clip(lower=0)
    )
    valid_df["canceled_revenue"] = np.where(
        valid_df["IsCanceled"] == 1, valid_df["booking_revenue"], 0.0
    )

    total_bookings = len(valid_df)
    overall_cancel_rate = float(valid_df["IsCanceled"].mean())
    overall_repeat_rate = (
        float(valid_df["IsRepeatedGuest"].mean())
        if "IsRepeatedGuest" in valid_df.columns
        else np.nan
    )
    overall_company_rate = (
        float(valid_df["has_company"].mean())
        if "has_company" in valid_df.columns
        else np.nan
    )
    total_hotel_rev_at_risk = float(valid_df["canceled_revenue"].sum())
    total_hotel_gross_rev = float(valid_df["booking_revenue"].sum())

    deposit_cats = ["No Deposit", "Non Refund", "Refundable"]
    segment_cats = ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate"]
    customer_cats = ["Transient", "Transient-Party", "Contract", "Group"]

    rows = []
    for cid in sorted(valid_df["cluster"].unique()):
        grp_mask = valid_df["cluster"].to_numpy() == cid
        grp = valid_df.loc[grp_mask]
        X_cluster = X_valid[grp_mask]
        n_c = len(grp)

        # Medoid booking closest to cluster centroid
        centroid = X_cluster.mean(axis=0, keepdims=True)
        closest_local_idx, min_dist = pairwise_distances_argmin_min(
            centroid, X_cluster, metric="euclidean"
        )
        medoid = grp.iloc[int(closest_local_idx[0])]

        cancel_rate = float(grp["IsCanceled"].mean())
        cancel_lift = cancel_rate / overall_cancel_rate if overall_cancel_rate > 0 else np.nan
        rev_at_risk = float(grp["canceled_revenue"].sum())
        rev_at_risk_share = (
            (rev_at_risk / total_hotel_rev_at_risk) * 100.0
            if total_hotel_rev_at_risk > 0
            else 0.0
        )
        gross_rev_share = (
            (float(grp["booking_revenue"].sum()) / total_hotel_gross_rev) * 100.0
            if total_hotel_gross_rev > 0
            else 0.0
        )

        repeat_rate = (
            float(grp["IsRepeatedGuest"].mean())
            if "IsRepeatedGuest" in grp.columns
            else np.nan
        )
        company_rate = (
            float(grp["has_company"].mean())
            if "has_company" in grp.columns
            else np.nan
        )

        row = {
            # --- Identity, Config & Layer 1 Scores ---
            "model_name": model_name,
            "prep_name": prep_name,
            "model_params": params_str,
            "n_features": int(X_valid.shape[1]),
            "n_rows_evaluated": int(total_bookings),
            "n_clusters": internal_metrics["n_clusters"],
            "silhouette": internal_metrics["silhouette"],
            "davies_bouldin": internal_metrics["davies_bouldin"],
            "min_max_ratio": internal_metrics["min_max_ratio"],
            "all_cluster_shares": internal_metrics["cluster_shares"],
            # --- Cluster Volume & Revenue Shares (%) ---
            "cluster": int(cid),
            "n_bookings": int(n_c),
            "booking_share_pct": round((n_c / total_bookings) * 100.0, 2),
            "gross_rev_share_pct": round(gross_rev_share, 2),
            # --- Post-Hoc Held-Out Outcomes & Risk ---
            "hotel_baseline_cancel_pct": round(overall_cancel_rate * 100.0, 2),
            "cancellation_rate_pct": round(cancel_rate * 100.0, 2),
            "cancellation_lift": round(cancel_lift, 2),
            "revenue_at_risk_eur": round(rev_at_risk, 2),
            "revenue_at_risk_share_pct": round(rev_at_risk_share, 2),
            "repeated_guest_pct": round(repeat_rate * 100.0, 2)
            if not np.isnan(repeat_rate)
            else np.nan,
            "repeated_guest_lift": round(repeat_rate / overall_repeat_rate, 2)
            if (not np.isnan(overall_repeat_rate) and overall_repeat_rate > 0)
            else np.nan,
            "has_company_pct": round(company_rate * 100.0, 2)
            if not np.isnan(company_rate)
            else np.nan,
            "top_3_nationalities": _top_n_categories_with_pct(grp["Country_Top10"], n=3),
            # --- Behavioral Profile (Medians, Means & Dominant Categories) ---
            "LeadTime_median": round(float(grp["LeadTime"].median()), 1),
            "LeadTime_mean": round(float(grp["LeadTime"].mean()), 1),
            "ADR_median": round(float(grp["ADR"].median()), 2),
            "ADR_mean": round(float(grp["ADR"].mean()), 2),
            "total_nights_median": round(float(grp["total_nights"].median()), 1),
            "total_nights_mean": round(float(grp["total_nights"].mean()), 2),
            "total_guests_mean": round(float(grp["total_guests"].mean()), 2),
            "special_requests_mean": round(float(grp["TotalOfSpecialRequests"].mean()), 2),
            "booking_changes_mean": round(float(grp["BookingChanges"].mean()), 2),
            "prev_cancellations_mean": round(float(grp["PreviousCancellations"].mean()), 2),
            "prev_not_canceled_mean": round(
                float(grp["PreviousBookingsNotCanceled"].mean()), 2
            ),
            "has_children_pct": round(float(grp["has_children"].mean() * 100.0), 2)
            if "has_children" in grp.columns
            else np.nan,
            "has_agent_pct": round(float(grp["has_agent"].mean() * 100.0), 2)
            if "has_agent" in grp.columns
            else np.nan,
            "top_MarketSegment": _top_category_with_pct(grp["MarketSegment"]),
            "top_DepositType": _top_category_with_pct(grp["DepositType"]),
            "top_CustomerType": _top_category_with_pct(grp["CustomerType"]),
            "top_ReservedRoomType": _top_category_with_pct(grp["ReservedRoomType"]),
        }

        # Detailed within-cluster % breakdowns
        row.update(_category_breakdown_pct(grp["DepositType"], deposit_cats, "dep"))
        row.update(_category_breakdown_pct(grp["MarketSegment"], segment_cats, "seg"))
        row.update(_category_breakdown_pct(grp["CustomerType"], customer_cats, "cust"))

        # Real-booking Medoid Persona Card fields
        row.update(
            {
                "medoid_dist": round(float(min_dist[0]), 4),
                "medoid_LeadTime": int(medoid["LeadTime"]),
                "medoid_ADR": round(float(medoid["ADR"]), 2),
                "medoid_nights": int(medoid["total_nights"]),
                "medoid_guests": int(medoid["total_guests"]),
                "medoid_segment": str(medoid["MarketSegment"]),
                "medoid_deposit": str(medoid["DepositType"]),
                "medoid_customer": str(medoid["CustomerType"]),
                "medoid_country": str(medoid.get("Country", "N/A")),
                "medoid_actual_IsCanceled": int(medoid["IsCanceled"]),
            }
        )

        # Temporal Stability fields (2015-2016 -> 2017)
        t_info = temporal_map.get(int(cid), {})
        row.update(
            {
                "temp_2015_16_share_pct": t_info.get("temp_2015_16_share_pct", np.nan),
                "temp_2017_share_pct": t_info.get("temp_2017_share_pct", np.nan),
                "temp_share_drift_pp": t_info.get("temp_share_drift_pp", np.nan),
                "temp_2015_16_cancel_pct": t_info.get("temp_2015_16_cancel_pct", np.nan),
                "temp_2017_cancel_pct": t_info.get("temp_2017_cancel_pct", np.nan),
                "temp_2015_16_sil": t_info.get("temp_2015_16_sil", np.nan),
                "temp_2017_sil": t_info.get("temp_2017_sil", np.nan),
            }
        )

        rows.append(row)

    result_df = pd.DataFrame(rows)

    if verbose:
        print(f"\n{'=' * 92}")
        print(
            f"Layer 2 Post-Hoc Evaluation: {model_name} | Prep: {prep_name} "
            f"| Sil={internal_metrics['silhouette']:.4f}, DBI={internal_metrics['davies_bouldin']:.4f}"
        )
        print(f"Params: {params_str}")
        print(f"{'=' * 92}")
        summary_cols = [
            "cluster",
            "booking_share_pct",
            "cancellation_rate_pct",
            "cancellation_lift",
            "revenue_at_risk_share_pct",
            "LeadTime_median",
            "ADR_median",
            "total_nights_mean",
            "top_MarketSegment",
            "top_DepositType",
        ]
        print(result_df[summary_cols].to_string(index=False))

    if save_to_csv:
        _upsert_posthoc_rows(result_df, csv_path=csv_path)
        if verbose:
            print(f"\nUpserted {len(result_df)} rows into: {csv_path}")

    return result_df


if __name__ == "__main__":
    # Runnable smoke test on GMM Tuned [preprocessing2] (your best full-dataset model)
    from sklearn.mixture import GaussianMixture
    from src.clustering.preprocessing2 import prepare_clustering_data2

    df_data, X_data, _, prep_obj = prepare_clustering_data2(save_artifact=False)
    gmm_model = GaussianMixture(
        n_components=2,
        covariance_type="full",
        reg_covar=1e-3,
        init_params="k-means++",
        n_init=5,
        max_iter=300,
        random_state=42,
    )
    gmm_labels = gmm_model.fit_predict(X_data)

    evaluate_posthoc(
        df=df_data,
        X_proc=X_data,
        labels=gmm_labels,
        model_name="GMM Tuned",
        prep_name="preprocessing2",
        estimator=gmm_model,
        preprocessor=prep_obj,
        save_to_csv=True,
        verbose=True,
    )