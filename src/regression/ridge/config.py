"""Configuration, constants and paths for the Ridge ADR regression package."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

SEED = 42
N_SPLITS = 5

TARGET_COLUMN = "ADR"
GROUP_COLUMN = "dup_group"

VARIANTS: tuple[str, ...] = ("linear", "linear_pca")
MODEL_KINDS: tuple[str, ...] = ("baseline", "tuned")
DEFAULT_VARIANT = "linear"
DEFAULT_MODEL = "tuned"

ALLOWED_ARRIVAL_YEAR_MIN = 2015
ALLOWED_ARRIVAL_YEAR_MAX = 2017

BASELINE_ALPHA = 1.0
BASELINE_SOLVER = "cholesky"
CROSSCHECK_SOLVER = "svd"
SOLVER_TOLERANCE = 1e-6
BASELINE_PCA_N_COMPONENTS = 6
PCA_N_COMPONENTS_GRID: tuple[int, ...] = (3, 4, 5, 6)
PCA_EQUIVALENCE_TOLERANCE = 1e-6
ALPHA_GRID_SIZE = 25

N_ADR_BANDS = 5
LARGE_ERROR_THRESHOLDS: tuple[int, ...] = (20, 50)

PARAM_ALPHA = "regressor__model__alpha"
PARAM_N_COMPONENTS = "regressor__preprocessor__pca__pca__n_components"

# scikit-learn version that pickled the two preprocessor templates (notebook 04).
# Loading warns (never fails) when the current version is different.
TEMPLATE_SKLEARN_VERSION = "1.7.2"

NUM_LOG: tuple[str, ...] = ("LeadTime", "total_nights")
NUM_RAW: tuple[str, ...] = ("Adults", "Children", "Babies", "ArrivalDateYear")
BINARY: tuple[str, ...] = ("IsRepeatedGuest", "has_previous_cancellations", "has_company")
CAT: tuple[str, ...] = (
    "arrival_month",
    "arrival_dow",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "CustomerType",
    "Agent",
)
NUM_ALL: tuple[str, ...] = NUM_LOG + NUM_RAW
PCA_INPUT_FEATURES: tuple[str, ...] = NUM_ALL
MODEL_FEATURES: tuple[str, ...] = NUM_LOG + NUM_RAW + BINARY + CAT
STRING_COLUMNS: tuple[str, ...] = ("arrival_month", "arrival_dow", "Agent")

FEATURE_SPECS: tuple[dict[str, str], ...] = (
    {"feature": "LeadTime", "type": "numeric",
     "note": "Days between booking creation and arrival; known when the booking is created."},
    {"feature": "total_nights", "type": "numeric",
     "note": "StaysInWeekendNights + StaysInWeekNights; the requested stay length is known at booking creation."},
    {"feature": "Adults", "type": "numeric",
     "note": "Number of adults on the booking; known at booking creation."},
    {"feature": "Children", "type": "numeric",
     "note": "Number of children on the booking; known at booking creation."},
    {"feature": "Babies", "type": "numeric",
     "note": "Number of babies on the booking; known at booking creation."},
    {"feature": "ArrivalDateYear", "type": "numeric",
     "note": "Arrival year; the arrival date is chosen at booking creation. Inference rejects years outside 2015-2017."},
    {"feature": "IsRepeatedGuest", "type": "binary",
     "note": "Repeated-guest flag from booking history; known at booking creation."},
    {"feature": "has_previous_cancellations", "type": "binary",
     "note": "PreviousCancellations > 0; previous bookings are known at booking creation."},
    {"feature": "has_company", "type": "binary",
     "note": "Company != 'None'; the company on the booking is known at booking creation."},
    {"feature": "arrival_month", "type": "categorical",
     "note": "Arrival month as a number string ('1'-'12'); the arrival date is chosen at booking creation."},
    {"feature": "arrival_dow", "type": "categorical",
     "note": "Arrival weekday as a number string ('0'=Monday..'6'=Sunday); the arrival date is chosen at booking creation."},
    {"feature": "Meal", "type": "categorical",
     "note": "Meal plan on the booking; known at booking creation."},
    {"feature": "Country", "type": "categorical",
     "note": "Guest country on the booking; known at booking creation."},
    {"feature": "MarketSegment", "type": "categorical",
     "note": "Market segment of the booking; known at booking creation."},
    {"feature": "DistributionChannel", "type": "categorical",
     "note": "Channel used to make the booking; known at booking creation."},
    {"feature": "ReservedRoomType", "type": "categorical",
     "note": "Room type requested; known at booking creation."},
    {"feature": "DepositType", "type": "categorical",
     "note": "Deposit type; set at booking creation."},
    {"feature": "CustomerType", "type": "categorical",
     "note": "Customer type of the booking; known at booking creation."},
    {"feature": "Agent", "type": "categorical",
     "note": "Travel agent identifier as a string ('None' when no agent); known at booking creation."},
)

FEATURE_TYPES: dict[str, str] = {spec["feature"]: spec["type"] for spec in FEATURE_SPECS}
FEATURE_NOTES: dict[str, str] = {spec["feature"]: spec["note"] for spec in FEATURE_SPECS}

DEPLOYMENT_RULE = (
    "Deploy the tuned variant with the lowest CV RMSE. If the tuned variants are numerically "
    "equivalent (absolute difference of best mean validation RMSE <= 1e-6), deploy linear, the "
    "simpler variant. The default prediction uses variant=linear, model=tuned."
)

ONE_SE_RULE = (
    "Diagnostic only, never used for selection: largest alpha whose mean validation RMSE is within "
    "one standard error of the best mean validation RMSE. Standard error = fold standard deviation "
    "/ sqrt(n_splits). For linear_pca the n_components of the best configuration stays fixed."
)


def make_alpha_grid() -> np.ndarray:
    """Return the Ridge alpha grid: np.logspace(-3, 3, 25)."""
    return np.logspace(-3, 3, ALPHA_GRID_SIZE)


def _alpha_values_text() -> str:
    return "; ".join(f"{value:.10g}" for value in make_alpha_grid())


def search_space_rows(variant: Optional[str] = None) -> list[dict[str, str]]:
    """Rows of the search space table. Filter by variant when given."""
    alpha_meaning = (
        "Ridge L2 penalty strength (regressor__model__alpha). Larger alpha gives stronger "
        "shrinkage of the coefficients."
    )
    alpha_why = (
        "The penalty controls the bias-variance trade-off. The best value depends on the data and "
        "is not fixed by theory."
    )
    rows: list[dict[str, str]] = [
        {"variant": "linear", "parameter": PARAM_ALPHA, "values": _alpha_values_text(),
         "meaning": alpha_meaning, "why_tuned": alpha_why},
        {"variant": "linear_pca", "parameter": PARAM_ALPHA, "values": _alpha_values_text(),
         "meaning": alpha_meaning, "why_tuned": alpha_why},
        {"variant": "linear_pca", "parameter": PARAM_N_COMPONENTS,
         "values": "; ".join(str(value) for value in PCA_N_COMPONENTS_GRID),
         "meaning": (
             "Number of PCA components kept on the 6 scaled numeric features only "
             "(regressor__preprocessor__pca__pca__n_components). Binary and categorical "
             "columns stay outside PCA."
         ),
         "why_tuned": (
             "Cross-validation is the justification for the retained component count. Explained "
             "variance alone keeps all 6 components at the 90/95/99% thresholds."
         )},
    ]
    if variant is not None:
        rows = [row for row in rows if row["variant"] == variant]
    return rows


EXAMPLE_RECORDS: tuple[dict[str, Any], ...] = (
    {
        "LeadTime": 35,
        "StaysInWeekendNights": 1,
        "StaysInWeekNights": 4,
        "Adults": 2,
        "Children": 0,
        "Babies": 0,
        "ArrivalDateYear": 2016,
        "ArrivalDateMonth": "July",
        "ArrivalDateDayOfMonth": 15,
        "IsRepeatedGuest": 0,
        "PreviousCancellations": 0,
        "Company": "None",
        "Meal": "BB",
        "Country": "PRT",
        "MarketSegment": "Online TA",
        "DistributionChannel": "TA/TO",
        "ReservedRoomType": "A",
        "DepositType": "No Deposit",
        "CustomerType": "Transient",
        "Agent": "9.0",
    },
    {
        "LeadTime": 3,
        "StaysInWeekendNights": 2,
        "StaysInWeekNights": 0,
        "Adults": 1,
        "Children": 0,
        "Babies": 0,
        "ArrivalDateYear": 2015,
        "ArrivalDateMonth": "December",
        "ArrivalDateDayOfMonth": 31,
        "IsRepeatedGuest": 1,
        "PreviousCancellations": 1,
        "Company": "ExampleCompany",
        "Meal": "HB",
        "Country": "GBR",
        "MarketSegment": "Direct",
        "DistributionChannel": "Direct",
        "ReservedRoomType": "A",
        "DepositType": "No Deposit",
        "CustomerType": "Transient",
        "Agent": "9.0",
    },
)

TABLE_DATA_CHECKS = "01_data_checks.csv"
TABLE_FEATURE_INVENTORY = "02_feature_inventory.csv"
TABLE_MODEL_CONFIGS = "03_model_configs.csv"
TABLE_BASELINE_CV_FOLDS = "04_baseline_cv_folds.csv"
TABLE_SEARCH_SPACE = "05_search_space.csv"
TABLE_SEARCH_RESULTS = "06_search_results.csv"
TABLE_TUNED_CV_FOLDS = "07_tuned_cv_folds.csv"
TABLE_CV_COMPARISON = "08_cv_comparison.csv"
TABLE_TEST_METRICS = "09_test_metrics.csv"
TABLE_ERROR_BY_SLICE = "10_error_by_slice.csv"
TABLE_COEFFICIENTS = "11_coefficients.csv"
TABLE_TIMINGS = "12_timings.csv"
TABLE_PCA_EQUIVALENCE = "13_pca_equivalence.csv"
TABLE_DIAGNOSTICS = "14_diagnostics.csv"
TABLE_PCA_EXPLAINED_VARIANCE = "15_pca_explained_variance.csv"
TABLE_TEST_RESIDUAL_SUMMARY = "16_test_residual_summary.csv"

TABLES: tuple[str, ...] = (
    TABLE_DATA_CHECKS,
    TABLE_FEATURE_INVENTORY,
    TABLE_MODEL_CONFIGS,
    TABLE_BASELINE_CV_FOLDS,
    TABLE_SEARCH_SPACE,
    TABLE_SEARCH_RESULTS,
    TABLE_TUNED_CV_FOLDS,
    TABLE_CV_COMPARISON,
    TABLE_TEST_METRICS,
    TABLE_ERROR_BY_SLICE,
    TABLE_COEFFICIENTS,
    TABLE_TIMINGS,
    TABLE_PCA_EQUIVALENCE,
    TABLE_DIAGNOSTICS,
    TABLE_PCA_EXPLAINED_VARIANCE,
    TABLE_TEST_RESIDUAL_SUMMARY,
)

PREDICTIONS_OOF = "oof_predictions.csv"
PREDICTIONS_TEST = "test_predictions.csv"
PREDICTIONS_PREFIX = "predictions_"

FIGURE_DPI = 150
FIGURE_ALPHA_CURVE = "01_alpha_curve.png"
FIGURE_N_COMPONENTS_CURVE = "02_n_components_curve.png"
FIGURE_CV_BASELINE_VS_TUNED = "03_cv_baseline_vs_tuned.png"
FIGURE_CV_TRAIN_VS_VALIDATION = "04_cv_train_vs_validation.png"
FIGURE_RANKED_CANDIDATES = "05_ranked_candidates.png"
FIGURE_PCA_SCREE_CUMULATIVE = "06_pca_scree_cumulative.png"
FIGURE_ACTUAL_VS_PREDICTED_OOF = "07_actual_vs_predicted_oof.png"
FIGURE_ACTUAL_VS_PREDICTED_TEST = "08_actual_vs_predicted_test.png"
FIGURE_TEST_RESIDUAL_HISTOGRAM = "09_test_residual_histogram.png"
FIGURE_RESIDUALS_VS_PREDICTED = "10_residuals_vs_predicted.png"
FIGURE_ERROR_BY_MONTH = "11_error_by_month.png"
FIGURE_COEFFICIENTS = "12_coefficients.png"

FIGURES: tuple[str, ...] = (
    FIGURE_ALPHA_CURVE,
    FIGURE_N_COMPONENTS_CURVE,
    FIGURE_CV_BASELINE_VS_TUNED,
    FIGURE_CV_TRAIN_VS_VALIDATION,
    FIGURE_RANKED_CANDIDATES,
    FIGURE_PCA_SCREE_CUMULATIVE,
    FIGURE_ACTUAL_VS_PREDICTED_OOF,
    FIGURE_ACTUAL_VS_PREDICTED_TEST,
    FIGURE_TEST_RESIDUAL_HISTOGRAM,
    FIGURE_RESIDUALS_VS_PREDICTED,
    FIGURE_ERROR_BY_MONTH,
    FIGURE_COEFFICIENTS,
)

MARKER_RELATIVE_PATH = Path("data") / "processed" / "linreg" / "train_raw_features.csv"


def find_project_root(start: Optional[Path] = None) -> Path:
    """Search upward for the data marker and return the project root."""
    candidates: list[Path] = []
    if start is not None:
        candidates.append(Path(start).resolve())
    candidates.append(Path.cwd().resolve())
    candidates.append(Path(__file__).resolve().parent)
    for base in candidates:
        for parent in (base, *base.parents):
            if (parent / MARKER_RELATIVE_PATH).is_file():
                return parent
    raise FileNotFoundError(
        "Could not find the project root. Searched upward for "
        f"'{MARKER_RELATIVE_PATH.as_posix()}' from the current directory and the package location."
    )


@dataclass(frozen=True)
class RidgePaths:
    project_root: Path
    data_dir: Path
    artifacts_dir: Path
    out_dir: Path

    @property
    def train_path(self) -> Path:
        return self.data_dir / "train_raw_features.csv"

    @property
    def test_path(self) -> Path:
        return self.data_dir / "test_raw_features.csv"

    @property
    def preprocessing_config_path(self) -> Path:
        return self.data_dir / "preprocessing_config.json"

    @property
    def pca_preprocessing_config_path(self) -> Path:
        return self.data_dir / "pca_preprocessing_config.json"

    @property
    def pca_explained_variance_path(self) -> Path:
        return self.data_dir / "pca_explained_variance.csv"

    @property
    def column_decisions_path(self) -> Path:
        return self.data_dir / "column_decisions.csv"

    def template_path(self, variant: str) -> Path:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}. Expected one of {VARIANTS}.")
        return self.data_dir / f"preprocessor_{variant}.joblib"

    def pipeline_path(self, variant: str, model: str) -> Path:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}. Expected one of {VARIANTS}.")
        if model not in MODEL_KINDS:
            raise ValueError(f"Unknown model {model!r}. Expected one of {MODEL_KINDS}.")
        return self.artifacts_dir / f"{variant}_{model}_pipeline.joblib"

    @property
    def metadata_path(self) -> Path:
        return self.artifacts_dir / "metadata.json"

    @property
    def tables_dir(self) -> Path:
        return self.out_dir / "tables"

    @property
    def predictions_dir(self) -> Path:
        return self.out_dir / "predictions"

    @property
    def figures_dir(self) -> Path:
        return self.out_dir / "figures"

    @property
    def logs_dir(self) -> Path:
        return self.out_dir / "logs"

    @property
    def run_manifest_path(self) -> Path:
        return self.out_dir / "run_manifest.json"

    @property
    def docs_results_dir(self) -> Path:
        return self.project_root / "docs" / "regression" / "ridge" / "results"

    @property
    def docs_results_tables_dir(self) -> Path:
        return self.docs_results_dir / "tables"

    @property
    def docs_results_figures_dir(self) -> Path:
        return self.docs_results_dir / "figures"

    def table(self, name: str) -> Path:
        return self.tables_dir / name

    def prediction_file(self, name: str) -> Path:
        return self.predictions_dir / name

    def figure(self, name: str) -> Path:
        return self.figures_dir / name


def _resolve_path(value: Optional[Any], default: Path, project_root: Path) -> Path:
    if value is None:
        return default
    path = Path(value)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def make_paths(
    data_dir: Optional[Any] = None,
    artifacts_dir: Optional[Any] = None,
    out_dir: Optional[Any] = None,
    project_root: Optional[Any] = None,
) -> RidgePaths:
    """Build paths. Relative overrides are resolved against the project root."""
    root = Path(project_root).resolve() if project_root is not None else find_project_root()
    return RidgePaths(
        project_root=root,
        data_dir=_resolve_path(data_dir, root / "data" / "processed" / "linreg", root),
        artifacts_dir=_resolve_path(artifacts_dir, root / "artifacts" / "regression" / "ridge", root),
        out_dir=_resolve_path(out_dir, root / "outputs" / "regression" / "ridge", root),
    )


def ensure_output_dirs(paths: RidgePaths) -> None:
    """Create artifacts and output folders if they do not exist."""
    for directory in (
        paths.artifacts_dir,
        paths.out_dir,
        paths.tables_dir,
        paths.predictions_dir,
        paths.figures_dir,
        paths.logs_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)