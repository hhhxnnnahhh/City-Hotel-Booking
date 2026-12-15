from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Paths (No-Duplicates dataset: H2_clean.csv)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "H2_clean.csv"
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "clustering_preprocessor_v4.joblib"

# 20 Leakage-Free Pre-Arrival Features (same feature set refined in preprocessing2 & 3)
SKEWED_COLS = [
    "LeadTime",
    "ADR",
    "waiting_lead_ratio",
    "Children",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "BookingChanges",
]

NUMERIC_COLS = [
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "TotalOfSpecialRequests",
    "arrival_month",
    "arrival_dow",
]

BINARY_COLS = ["has_agent"]

CATEGORICAL_COLS = [
    "MarketSegment",
    "CustomerType",
    "DepositType",
    "Meal",
    "ReservedRoomType",
]

SELECTED_FEATURES = SKEWED_COLS + NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS


def _clip_log1p(X: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(X, a_min=0, a_max=None))


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Maps each category to its training proportion in [0, 1] (unsupervised)."""

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.freq_maps_ = {
            col: X_df[col].value_counts(normalize=True).to_dict()
            for col in X_df.columns
        }
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X)
        encoded = pd.DataFrame(index=X_df.index)
        for col in X_df.columns:
            encoded[col] = X_df[col].map(self.freq_maps_[col]).fillna(0.0)
        return encoded.to_numpy(dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features)
        return np.asarray([f"col_{i}" for i in range(len(self.freq_maps_))])


def build_preprocessor() -> ColumnTransformer:
    skewed_pipe = Pipeline([
        ("log1p", FunctionTransformer(_clip_log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])

    freq_pipe = Pipeline([
        ("freq", FrequencyEncoder()),
        ("scaler", StandardScaler()),
    ])

    return ColumnTransformer(
        transformers=[
            ("skewed", skewed_pipe, SKEWED_COLS),
            ("numeric", StandardScaler(), NUMERIC_COLS),
            ("binary", "passthrough", BINARY_COLS),
            ("categorical", freq_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def prepare_clustering_data4(csv_path: Path = DATA_PATH, save_artifact: bool = False):
    df = pd.read_csv(csv_path, low_memory=False).reset_index(drop=True)
    preprocessor = build_preprocessor()
    X_processed = preprocessor.fit_transform(df[SELECTED_FEATURES])

    if save_artifact:
        ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(preprocessor, ARTIFACT_PATH)

    return df, X_processed, list(preprocessor.get_feature_names_out()), preprocessor


if __name__ == "__main__":
    df, X_proc, feat_names, _ = prepare_clustering_data4()
    print(f"Shape: {X_proc.shape} | NaNs: {np.isnan(X_proc).sum()} | Features: {len(feat_names)}")