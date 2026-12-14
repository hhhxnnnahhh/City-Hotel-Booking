from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "H2_clean_linearreg.csv"
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "clustering_preprocessor.joblib"

# 20 Leakage-Free Pre-Arrival Features
SKEWED_COLS = ["LeadTime", "ADR", "waiting_lead_ratio","Children"]

NUMERIC_COLS = [
    "StaysInWeekendNights", "StaysInWeekNights", "Adults",
    "TotalOfSpecialRequests", "BookingChanges", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "arrival_month", "arrival_dow",
]

BINARY_COLS = ["has_agent"]

CATEGORICAL_COLS = [
    "MarketSegment", "CustomerType", "DepositType", "Meal", "ReservedRoomType",
]

SELECTED_FEATURES = SKEWED_COLS + NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS


def _clip_log1p(X: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(X, a_min=0, a_max=None))


def build_preprocessor() -> Pipeline:
  skewed_pipe = Pipeline([
      ("log1p", FunctionTransformer(_clip_log1p, feature_names_out="one-to-one")),
      ("scaler", StandardScaler()),
  ])

  col_transformer = ColumnTransformer(
      transformers=[
          ("skewed", skewed_pipe, SKEWED_COLS),
          ("numeric", StandardScaler(), NUMERIC_COLS),
          ("binary", StandardScaler(), BINARY_COLS),
          (
              "categorical",
              OneHotEncoder(
                  drop=None, handle_unknown="ignore", sparse_output=False
              ),
              CATEGORICAL_COLS,
          ),
      ],
      remainder="drop",
  )

  return Pipeline([
      ("prep", col_transformer),
      ("pca", PCA(n_components=0.85, random_state=42)),
  ])


def prepare_clustering_data_pca(
    csv_path: Path = DATA_PATH, save_artifact: bool = True
):
  df = pd.read_csv(csv_path, low_memory=False).reset_index(drop=True)
  preprocessor = build_preprocessor()
  X_processed = preprocessor.fit_transform(df[SELECTED_FEATURES])

  n_comp = preprocessor.named_steps["pca"].n_components_
  feature_names = [f"PC{i + 1}" for i in range(n_comp)]

  if save_artifact:
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, ARTIFACT_PATH)

  return df, X_processed, feature_names, preprocessor

if __name__ == "__main__":
    df, X_proc, feat_names, _ = prepare_clustering_data_pca()
    print(f"Shape: {X_proc.shape} | NaNs: {np.isnan(X_proc).sum()} | Saved: {ARTIFACT_PATH.name}")