from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Paths (Deduplicated H2 dataset)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "H2_clean.csv"
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "clustering_preprocessor_v4_pca.joblib"

# 20 Leakage-Free Pre-Arrival Features (same refined set as preprocessing4.py)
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
    """Unsupervised frequency encoder mapping each category to its training proportion in [0, 1]."""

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


def build_preprocessor(n_components: float | int = 0.90, random_state: int = 42) -> Pipeline:
    """Builds the v4 ColumnTransformer followed by PCA dimensionality reduction."""
    skewed_pipe = Pipeline([
        ("log1p", FunctionTransformer(_clip_log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])

    freq_pipe = Pipeline([
        ("freq", FrequencyEncoder()),
        ("scaler", StandardScaler()),
    ])

    col_transformer = ColumnTransformer(
        transformers=[
            ("skewed", skewed_pipe, SKEWED_COLS),
            ("numeric", StandardScaler(), NUMERIC_COLS),
            ("binary", "passthrough", BINARY_COLS),
            ("categorical", freq_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )

    return Pipeline([
        ("features", col_transformer),
        ("pca", PCA(n_components=n_components, random_state=random_state)),
    ])


def prepare_clustering_data4_pca(
    csv_path: Path = DATA_PATH,
    n_components: float | int = 0.90,
    save_artifact: bool = True,
):
    df = pd.read_csv(csv_path, low_memory=False).reset_index(drop=True)
    pipeline = build_preprocessor(n_components=n_components)
    X_pca = pipeline.fit_transform(df[SELECTED_FEATURES])

    pca_step = pipeline.named_steps["pca"]
    pc_names = [f"PC{i + 1}" for i in range(pca_step.n_components_)]

    if save_artifact:
        ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, ARTIFACT_PATH)

    return df, X_pca, pc_names, pipeline


if __name__ == "__main__":
    df, X_proc, feat_names, pipe = prepare_clustering_data4_pca(n_components=0.90)
    cum_var = pipe.named_steps["pca"].explained_variance_ratio_.sum() * 100
    print(
        f"Shape: {X_proc.shape} | Retained Variance: {cum_var:.2f}% | "
        f"NaNs: {np.isnan(X_proc).sum()} | Saved: {ARTIFACT_PATH.name}"
    )