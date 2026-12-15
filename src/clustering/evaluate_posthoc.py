from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances_argmin_min

from src.clustering.evaluate_internal import evaluate_internal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POSTHOC_CSV = PROJECT_ROOT / "outputs" / "clustering_posthoc_results.csv"


def _prepare_eval_df(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    if len(df) != len(labels):
        raise ValueError(f"Row mismatch: len(df)={len(df)} vs len(labels)={len(labels)}.")

    df_out = df.reset_index(drop=True).copy()
    df_out["cluster"] = np.asarray(labels, dtype=int)

    if "total_nights" not in df_out.columns and {
        "StaysInWeekendNights",
        "StaysInWeekNights",
    }.issubset(df_out.columns):
        df_out["total_nights"] = (
            df_out["StaysInWeekendNights"] + df_out["StaysInWeekNights"]
        )

    if "total_guests" not in df_out.columns and {"Adults", "Children", "Babies"}.issubset(
        df_out.columns
    ):
        df_out["total_guests"] = (
            df_out["Adults"]
            + df_out["Children"].fillna(0)
            + df_out["Babies"].fillna(0)
        )

    df_out["booking_revenue"] = (
        df_out["ADR"].clip(lower=0) * df_out["total_nights"].clip(lower=0)
    )
    df_out["canceled_revenue"] = np.where(
        df_out["IsCanceled"] == 1, df_out["booking_revenue"], 0.0
    )
    return df_out


def _top_category_pct(series: pd.Series) -> str:
    clean = series.dropna().astype(str)
    if clean.empty:
        return "N/A"
    vc = clean.value_counts(normalize=True) * 100.0
    return f"{vc.index[0]} ({vc.iloc[0]:.1f}%)"


def _top_n_categories_pct(series: pd.Series, n: int = 3) -> str:
    clean = series.dropna().astype(str)
    if clean.empty:
        return "N/A"
    vc = clean.value_counts(normalize=True).head(n) * 100.0
    return ", ".join([f"{cat} ({pct:.1f}%)" for cat, pct in vc.items()])


def evaluate_posthoc(
    df: pd.DataFrame,
    X_proc: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    prep_name: str,
    random_state: int = 42,
    save_to_csv: bool = True,
    csv_path: Path = DEFAULT_POSTHOC_CSV,
    verbose: bool = True,
) -> pd.DataFrame:
    df_work = _prepare_eval_df(df, labels)
    labels_arr = df_work["cluster"].to_numpy()

    internal = evaluate_internal(
        X_proc,
        labels_arr,
        model_name=f"{model_name} [{prep_name}]",
        random_state=random_state,
        verbose=False,
    )

    if "Country" in df_work.columns:
        top10_countries = df_work["Country"].dropna().value_counts().head(10).index
        df_work["Country_Top10"] = np.where(
            df_work["Country"].isin(top10_countries),
            df_work["Country"].astype(str),
            "Other",
        )
    else:
        df_work["Country_Top10"] = "N/A"

    n_total = len(df_work)
    base_cancel = float(df_work["IsCanceled"].mean())
    base_repeat = float(df_work["IsRepeatedGuest"].mean()) if "IsRepeatedGuest" in df_work.columns else np.nan
    total_rev_risk = float(df_work["canceled_revenue"].sum())
    total_gross_rev = float(df_work["booking_revenue"].sum())

    rows = []
    for cid in sorted(df_work["cluster"].unique()):
        mask = labels_arr == cid
        grp = df_work.loc[mask]
        X_c = X_proc[mask]

        centroid = X_c.mean(axis=0, keepdims=True)
        medoid_idx, medoid_dist = pairwise_distances_argmin_min(centroid, X_c, metric="euclidean")
        medoid = grp.iloc[int(medoid_idx[0])]

        cancel_rate = float(grp["IsCanceled"].mean())
        rev_risk = float(grp["canceled_revenue"].sum())
        repeat_rate = float(grp["IsRepeatedGuest"].mean()) if "IsRepeatedGuest" in grp.columns else np.nan

        rows.append({
            "model_name": model_name,
            "prep_name": prep_name,
            "n_clusters": internal["n_clusters"],
            "silhouette": internal["silhouette"],
            "davies_bouldin": internal["davies_bouldin"],
            "cluster": int(cid),
            "n_bookings": int(len(grp)),
            "booking_share_pct": round((len(grp) / n_total) * 100.0, 2),
            "gross_rev_share_pct": round((float(grp["booking_revenue"].sum()) / total_gross_rev) * 100.0, 2),
            "hotel_baseline_cancel_pct": round(base_cancel * 100.0, 2),
            "cancellation_rate_pct": round(cancel_rate * 100.0, 2),
            "cancellation_lift": round(cancel_rate / base_cancel, 2) if base_cancel > 0 else np.nan,
            "revenue_at_risk_eur": round(rev_risk, 2),
            "revenue_at_risk_share_pct": round((rev_risk / total_rev_risk) * 100.0, 2) if total_rev_risk > 0 else 0.0,
            "repeated_guest_pct": round(repeat_rate * 100.0, 2) if not np.isnan(repeat_rate) else np.nan,
            "repeated_guest_lift": round(repeat_rate / base_repeat, 2) if (not np.isnan(base_repeat) and base_repeat > 0) else np.nan,
            "has_company_pct": round(float(grp["has_company"].mean() * 100.0), 2) if "has_company" in grp.columns else np.nan,
            "top_3_nationalities": _top_n_categories_pct(grp["Country_Top10"], n=3),
            "LeadTime_median": round(float(grp["LeadTime"].median()), 1),
            "LeadTime_mean": round(float(grp["LeadTime"].mean()), 1),
            "ADR_median": round(float(grp["ADR"].median()), 2),
            "ADR_mean": round(float(grp["ADR"].mean()), 2),
            "total_nights_mean": round(float(grp["total_nights"].mean()), 2),
            "total_guests_mean": round(float(grp["total_guests"].mean()), 2),
            "special_requests_mean": round(float(grp["TotalOfSpecialRequests"].mean()), 2),
            "booking_changes_mean": round(float(grp["BookingChanges"].mean()), 2),
            "prev_cancellations_mean": round(float(grp["PreviousCancellations"].mean()), 2),
            "top_MarketSegment": _top_category_pct(grp["MarketSegment"]),
            "top_DepositType": _top_category_pct(grp["DepositType"]),
            "top_CustomerType": _top_category_pct(grp["CustomerType"]),
            "top_ReservedRoomType": _top_category_pct(grp["ReservedRoomType"]),
            "medoid_dist": round(float(medoid_dist[0]), 4),
            "medoid_LeadTime": int(medoid["LeadTime"]),
            "medoid_ADR": round(float(medoid["ADR"]), 2),
            "medoid_nights": int(medoid["total_nights"]),
            "medoid_guests": int(medoid["total_guests"]),
            "medoid_segment": str(medoid["MarketSegment"]),
            "medoid_deposit": str(medoid["DepositType"]),
            "medoid_customer": str(medoid["CustomerType"]),
            "medoid_country": str(medoid.get("Country", "N/A")),
            "medoid_actual_IsCanceled": int(medoid["IsCanceled"]),
        })

    result_df = pd.DataFrame(rows)

    if verbose:
        print(f"\n{'=' * 88}")
        print(
            f"Layer 2 Post-Hoc Evaluation: {model_name} [{prep_name}] "
            f"| K={internal['n_clusters']} | Sil={internal['silhouette']:.4f} | DBI={internal['davies_bouldin']:.4f}"
        )
        print(f"{'=' * 88}")
        print("\n[1] Held-Out Risk, Revenue & Loyalty:")
        print(result_df[[
            "cluster", "n_bookings", "booking_share_pct", "cancellation_rate_pct",
            "cancellation_lift", "revenue_at_risk_eur", "revenue_at_risk_share_pct",
            "repeated_guest_pct", "has_company_pct",
        ]].to_string(index=False))
        print("\n[2] Behavioral Profile & Dominant Segments:")
        print(result_df[[
            "cluster", "LeadTime_mean", "LeadTime_median", "ADR_mean","ADR_median", "total_nights_mean",
            "special_requests_mean", "top_MarketSegment", "top_DepositType", "top_3_nationalities",
        ]].to_string(index=False))
        print("\n[3] Real-Booking Medoid Persona Cards:")
        print(result_df[[
            "cluster", "medoid_LeadTime", "medoid_ADR", "medoid_nights", "medoid_guests",
            "medoid_segment", "medoid_deposit", "medoid_country", "medoid_actual_IsCanceled",
        ]].to_string(index=False))
        print("\n[4] Extended Means, Guest Mix & Room/Customer Types:")
        print(result_df[[
            "cluster", "LeadTime_mean", "ADR_mean", "total_guests_mean",
            "booking_changes_mean", "prev_cancellations_mean",
            "top_CustomerType", "top_ReservedRoomType",
        ]].to_string(index=False))

    if save_to_csv:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        result_df.to_csv(csv_path, index=False)
        if verbose:
            print(f"\nSaved clean Champion post-hoc results ({len(result_df)} rows) to: {csv_path}")

    return result_df


if __name__ == "__main__":
    from src.clustering.preprocessing4_pca import prepare_clustering_data4_pca

    df_champion, X_champion, _, _ = prepare_clustering_data4_pca(save_artifact=False)
    best_kmeans = joblib.load(PROJECT_ROOT / "artifacts" / "clustering_best_model.joblib")
    champion_labels = best_kmeans.predict(X_champion)

    evaluate_posthoc(
        df=df_champion,
        X_proc=X_champion,
        labels=champion_labels,
        model_name="K-Means Tuned",
        prep_name="preprocessing4_pca",
        save_to_csv=True,
        verbose=True,
    )