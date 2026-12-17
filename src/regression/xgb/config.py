"""Configuration, constants and paths for the XGBoost ADR regression package."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

SEED = 42
N_SPLITS = 5
N_ITER_DEFAULT = 40
N_ADR_BANDS = 5

# Large-error thresholds in ADR price units.
# Fixed in advance and documented in the methodology document. Never tuned on data.
LARGE_ERROR_THRESHOLDS: tuple[float, ...] = (20, 50)

TARGET_COLUMN = "ADR"
GROUP_COLUMN = "dup_group"

ALLOWED_ARRIVAL_YEAR_MIN = 2015
ALLOWED_ARRIVAL_YEAR_MAX = 2017

# scikit-learn version that pickled data/processed/linreg/preprocessor_tree.joblib.
# Loading warns (never fails) when the current version is different.
TEMPLATE_SKLEARN_VERSION = "1.9.1"

# These three columns are stored as strings in the CSV files.
# arrival_month is "1".."12"; arrival_dow is "0" (Monday) .. "6" (Sunday); Agent is "9", "None", ...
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
     "note": "Arrival month as a number string ('1'-'12'), made from ArrivalDateMonth; chosen at booking creation."},
    {"feature": "arrival_dow", "type": "categorical",
     "note": "Arrival weekday as a number string ('0'=Monday..'6'=Sunday), made from the arrival date; chosen at booking creation."},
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

MODEL_FEATURES: tuple[str, ...] = tuple(spec["feature"] for spec in FEATURE_SPECS)
FEATURE_TYPES: dict[str, str] = {spec["feature"]: spec["type"] for spec in FEATURE_SPECS}
FEATURE_NOTES: dict[str, str] = {spec["feature"]: spec["note"] for spec in FEATURE_SPECS}

# Search space for RandomizedSearchCV.
# Keys use the "model__" prefix of the pipeline step name.
# For randint the upper bound is exclusive. uniform uses loc and scale = high - low.
# The text fields are plain-language explanations of well-known XGBoost behaviour.
# They contain no numbers from results.
SEARCH_SPACE_SPEC: tuple[dict[str, Any], ...] = (
    {
        "parameter": "model__n_estimators",
        "distribution": "randint", "low": 200, "high": 1000,
        "note": "integers from 200 to 999 (upper bound is exclusive)",
        "why_tuned": (
            "More trees let the model add many small corrections, so the best number depends on the "
            "learning rate and on how quickly the model starts to overfit."
        ),
        "effect_if_increased": (
            "Training time grows, training error usually falls, and validation error can rise after "
            "the useful number of trees is passed."
        ),
        "risk": (
            "Too many trees slow every fit and can overfit, because later trees start to fit noise "
            "in the training rows."
        ),
    },
    {
        "parameter": "model__learning_rate",
        "distribution": "loguniform", "low": 0.02, "high": 0.2,
        "note": "log-uniform between 0.02 and 0.2",
        "why_tuned": (
            "Shrinks each tree's contribution; smaller values usually need more trees, so it must be "
            "tuned together with n_estimators."
        ),
        "effect_if_increased": (
            "Each tree has a larger effect: the model learns faster but can become unstable or "
            "overfit, especially with deep trees."
        ),
        "risk": (
            "A high rate can make validation error jump between neighbours in the search; a very low "
            "rate needs many trees and long runtimes."
        ),
    },
    {
        "parameter": "model__max_depth",
        "distribution": "randint", "low": 3, "high": 11,
        "note": "integers from 3 to 10 (upper bound is exclusive)",
        "why_tuned": (
            "Controls how many splits a tree can make on a path, which sets how complex the "
            "interactions between features can be."
        ),
        "effect_if_increased": (
            "The model can capture more detailed interactions, but each tree is larger and more "
            "likely to fit training noise."
        ),
        "risk": (
            "Deep trees overfit fast on small groups and make training slower and the model harder "
            "to explain."
        ),
    },
    {
        "parameter": "model__min_child_weight",
        "distribution": "randint", "low": 1, "high": 11,
        "note": "integers from 1 to 10 (upper bound is exclusive)",
        "why_tuned": (
            "Sets the minimum total instance weight needed to make a split; it acts as a guard "
            "against splits supported by very few bookings."
        ),
        "effect_if_increased": (
            "Trees become more conservative and split less, which can reduce overfitting but can "
            "also underfit."
        ),
        "risk": (
            "A high value can block useful splits for rare categories, such as uncommon agents or "
            "countries."
        ),
    },
    {
        "parameter": "model__subsample",
        "distribution": "uniform", "low": 0.6, "high": 1.0,
        "note": "uniform(loc=0.6, scale=0.4)",
        "why_tuned": (
            "The share of training rows used for each tree; lower values add randomness that can "
            "reduce overfitting."
        ),
        "effect_if_increased": (
            "Each tree sees more rows, so fits are more stable but closer to the full-data fit and "
            "less regularised by sampling noise."
        ),
        "risk": (
            "A low share can make the model noisy and less accurate; the full share removes this "
            "source of randomness."
        ),
    },
    {
        "parameter": "model__colsample_bytree",
        "distribution": "uniform", "low": 0.5, "high": 1.0,
        "note": "uniform(loc=0.5, scale=0.5)",
        "why_tuned": (
            "The share of input columns considered for each tree; it controls how diverse the trees "
            "are and how much they rely on a few features."
        ),
        "effect_if_increased": (
            "Each tree can use more features, which often improves fit but can increase overfitting "
            "and make trees more alike."
        ),
        "risk": (
            "A low share can hide important features from many trees and weaken the model; the full "
            "share removes this regularisation."
        ),
    },
    {
        "parameter": "model__reg_lambda",
        "distribution": "loguniform", "low": 0.1, "high": 10.0,
        "note": "log-uniform between 0.1 and 10",
        "why_tuned": (
            "L2 regularisation on leaf weights; it shrinks leaf values towards zero and is tuned to "
            "balance fit against complexity."
        ),
        "effect_if_increased": (
            "Leaf weights are pushed more strongly towards zero, so the model becomes smoother and "
            "more conservative."
        ),
        "risk": (
            "Too much regularisation underfits and can make the effect of useful features too small."
        ),
    },
    {
        "parameter": "model__reg_alpha",
        "distribution": "loguniform", "low": 0.001, "high": 1.0,
        "note": "log-uniform between 0.001 and 1",
        "why_tuned": (
            "L1 regularisation on leaf weights; it encourages sparse leaf weights and is tuned "
            "together with reg_lambda."
        ),
        "effect_if_increased": (
            "More leaf weights are pushed to zero, which can simplify the model and help remove "
            "weak splits."
        ),
        "risk": (
            "Too much can remove useful signal and cause underfitting; very small values leave the "
            "regularisation mostly to reg_lambda."
        ),
    },
)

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
        "Agent": "240.0",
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
TABLE_FEATURE_IMPORTANCE = "11_feature_importance.csv"
TABLE_TIMINGS = "12_timings.csv"
TABLE_TEST_RESIDUAL_SUMMARY = "13_test_residual_summary.csv"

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
    TABLE_FEATURE_IMPORTANCE,
    TABLE_TIMINGS,
    TABLE_TEST_RESIDUAL_SUMMARY,
)

PREDICTIONS_TEST = "test_predictions.csv"
PREDICTIONS_OOF = "oof_predictions.csv"
PREDICTIONS_PREFIX = "predictions_"

FIGURE_DPI = 150
FIGURE_ACTUAL_VS_PREDICTED_OOF = "01_actual_vs_predicted_oof.png"
FIGURE_ACTUAL_VS_PREDICTED_TEST = "02_actual_vs_predicted_test.png"
FIGURE_RESIDUAL_HISTOGRAM = "03_residual_histogram.png"
FIGURE_RESIDUAL_VS_PREDICTED = "04_residual_vs_predicted.png"
FIGURE_ERROR_BY_MONTH = "05_error_by_month.png"
FIGURE_BASELINE_VS_TUNED = "06_baseline_vs_tuned.png"
FIGURE_SEARCH_LEARNING_RATE = "07_search_val_rmse_vs_learning_rate.png"
FIGURE_SEARCH_MAX_DEPTH = "08_search_val_rmse_vs_max_depth.png"
FIGURE_FEATURE_IMPORTANCE = "09_feature_importance.png"
FIGURE_CV_TRAIN_VS_VALIDATION = "10_cv_train_vs_validation.png"
FIGURE_CV_METRICS = "11_cv_metrics_baseline_vs_tuned.png"
FIGURE_SEARCH_RANKED_CANDIDATES = "12_search_ranked_candidates.png"
FIGURE_TEST_RESIDUAL_HISTOGRAM = "13_test_residual_histogram.png"

FIGURES: tuple[str, ...] = (
    FIGURE_ACTUAL_VS_PREDICTED_OOF,
    FIGURE_ACTUAL_VS_PREDICTED_TEST,
    FIGURE_RESIDUAL_HISTOGRAM,
    FIGURE_RESIDUAL_VS_PREDICTED,
    FIGURE_ERROR_BY_MONTH,
    FIGURE_BASELINE_VS_TUNED,
    FIGURE_SEARCH_LEARNING_RATE,
    FIGURE_SEARCH_MAX_DEPTH,
    FIGURE_FEATURE_IMPORTANCE,
    FIGURE_CV_TRAIN_VS_VALIDATION,
    FIGURE_CV_METRICS,
    FIGURE_SEARCH_RANKED_CANDIDATES,
    FIGURE_TEST_RESIDUAL_HISTOGRAM,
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
class XgbPaths:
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
    def preprocessor_template_path(self) -> Path:
        return self.data_dir / "preprocessor_tree.joblib"

    @property
    def preprocessing_config_path(self) -> Path:
        return self.data_dir / "preprocessing_config.json"

    @property
    def column_decisions_path(self) -> Path:
        return self.data_dir / "column_decisions.csv"

    @property
    def baseline_pipeline_path(self) -> Path:
        return self.artifacts_dir / "baseline_pipeline.joblib"

    @property
    def tuned_pipeline_path(self) -> Path:
        return self.artifacts_dir / "tuned_pipeline.joblib"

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
        return self.project_root / "docs" / "regression" / "xgboost" / "results"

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
) -> XgbPaths:
    """Build paths. Relative overrides are resolved against the project root."""
    root = Path(project_root).resolve() if project_root is not None else find_project_root()
    return XgbPaths(
        project_root=root,
        data_dir=_resolve_path(data_dir, root / "data" / "processed" / "linreg", root),
        artifacts_dir=_resolve_path(artifacts_dir, root / "artifacts" / "regression" / "xgboost", root),
        out_dir=_resolve_path(out_dir, root / "outputs" / "regression" / "xgboost", root),
    )


def ensure_output_dirs(paths: XgbPaths) -> None:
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


def tune_output_paths(paths: XgbPaths, n_iter: int, overwrite: bool = False) -> XgbPaths:
    """Return output paths for a tune run.

    A partial search (n_iter different from N_ITER_DEFAULT) goes to
    artifacts/.../smoke_n<n_iter>/ and outputs/.../smoke_n<n_iter>/ unless
    overwrite is True. A full search or overwrite uses the given paths.
    """
    value = int(n_iter)
    if overwrite or value == N_ITER_DEFAULT:
        return paths
    subfolder = Path(f"smoke_n{value}")
    return XgbPaths(
        project_root=paths.project_root,
        data_dir=paths.data_dir,
        artifacts_dir=paths.artifacts_dir / subfolder,
        out_dir=paths.out_dir / subfolder,
    )