from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "H2_clean_linearreg.csv"

NUMERIC_CANDIDATES = [
    "LeadTime", "ADR", "total_nights", "waiting_lead_ratio",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "total_guests",
    "Children", "TotalOfSpecialRequests", "BookingChanges",
    "PreviousCancellations", "PreviousBookingsNotCanceled",
    "arrival_month", "arrival_dow",
]

BINARY_CANDIDATES = ["has_children", "has_agent"]

CATEGORICAL_CANDIDATES = [
    "MarketSegment", "CustomerType", "DepositType", "Meal", "ReservedRoomType",
]

POSTHOC_TARGETS = ["IsCanceled", "IsRepeatedGuest", "has_company"]


def _cramers_v(x: pd.Series, y: pd.Series) -> float:
    ct = pd.crosstab(x, y)
    chi2 = chi2_contingency(ct)[0]
    n = ct.sum().sum()
    r, k = ct.shape
    return float(np.sqrt(chi2 / (n * max(min(r - 1, k - 1), 1))))


def run_feature_diagnostics(csv_path: Path = DATA_PATH) -> None:
    df = pd.read_csv(csv_path, low_memory=False).reset_index(drop=True)

    print("=== LOOP 1: UNSUPERVISED GEOMETRY AUDIT (SPARSITY, SKEW & Z-SPIKE) ===")
    rows_l1 = []
    for col in NUMERIC_CANDIDATES + BINARY_CANDIDATES:
        s = df[col]
        zero_pct = (s == 0).mean() * 100
        skew = float(s.skew())
        max_z = float(((s - s.mean()) / (s.std() + 1e-9)).abs().max())
        rows_l1.append({
            "feature": col,
            "zero_%": round(zero_pct, 1),
            "skewness": round(skew, 2),
            "max_abs_z": round(max_z, 2),
        })
    print(pd.DataFrame(rows_l1).to_string(index=False))

    print("\n=== LOOP 1B: HIGH FEATURE-TO-FEATURE CORRELATIONS (|r| > 0.70) ===")
    corr_mat = df[NUMERIC_CANDIDATES + BINARY_CANDIDATES].corr().abs()
    for i, c1 in enumerate(corr_mat.columns):
        for c2 in corr_mat.columns[i + 1:]:
            val = corr_mat.loc[c1, c2]
            if val > 0.70:
                print(f"  {c1:<28} <-> {c2:<28} : r = {val:.3f}")

    print("\n=== LOOP 2: DIAGNOSTIC POST-HOC TARGET ALIGNMENT (INSPECTION ONLY) ===")
    rows_l2 = []
    for col in NUMERIC_CANDIDATES + BINARY_CANDIDATES:
        row = {"feature": col, "type": "num/bin"}
        for t in POSTHOC_TARGETS:
            row[f"corr_{t}"] = round(float(df[col].corr(df[t])), 4)
        rows_l2.append(row)

    for col in CATEGORICAL_CANDIDATES:
        row = {"feature": col, "type": "cat (CramersV)"}
        for t in POSTHOC_TARGETS:
            row[f"corr_{t}"] = round(_cramers_v(df[col], df[t]), 4)
        rows_l2.append(row)

    df_l2 = pd.DataFrame(rows_l2).sort_values("corr_IsCanceled", ascending=False)
    print(df_l2.to_string(index=False))


if __name__ == "__main__":
    run_feature_diagnostics()