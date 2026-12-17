"""Reporting: out-of-fold predictions, diagnostic tables, figures and publishing."""

from __future__ import annotations

import logging
import math
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from .config import (
    DEFAULT_VARIANT,
    FIGURE_ALPHA_CURVE,
    FIGURE_ACTUAL_VS_PREDICTED_OOF,
    FIGURE_ACTUAL_VS_PREDICTED_TEST,
    FIGURE_COEFFICIENTS,
    FIGURE_CV_BASELINE_VS_TUNED,
    FIGURE_CV_TRAIN_VS_VALIDATION,
    FIGURE_DPI,
    FIGURE_ERROR_BY_MONTH,
    FIGURE_N_COMPONENTS_CURVE,
    FIGURE_PCA_SCREE_CUMULATIVE,
    FIGURE_RANKED_CANDIDATES,
    FIGURE_RESIDUALS_VS_PREDICTED,
    FIGURE_TEST_RESIDUAL_HISTOGRAM,
    GROUP_COLUMN,
    LARGE_ERROR_THRESHOLDS,
    MODEL_FEATURES,
    MODEL_KINDS,
    N_ADR_BANDS,
    PCA_INPUT_FEATURES,
    PREDICTIONS_OOF,
    PREDICTIONS_TEST,
    TABLE_COEFFICIENTS,
    TABLE_CV_COMPARISON,
    TABLE_DIAGNOSTICS,
    TABLE_ERROR_BY_SLICE,
    TABLE_PCA_EXPLAINED_VARIANCE,
    TABLE_SEARCH_RESULTS,
    TABLE_TEST_RESIDUAL_SUMMARY,
    TABLE_TIMINGS,
    TARGET_COLUMN,
    VARIANTS,
    RidgePaths,
    ensure_output_dirs,
)
from .data import (
    load_test_raw,
    load_train_raw,
    make_group_kfold,
    split_features_target,
)
from .evaluation import compute_metrics, upsert_timings_table, write_table
from .logging_utils import (
    append_run_manifest,
    get_git_sha,
    get_logger,
    get_versions,
    iso_now,
    log_table,
    read_json,
    relative_display,
    write_json,
)

CV_TITLE_PREFIX = "CV (5 group folds, validation):"
TEST_TITLE_PREFIX = "TEST (diagnostic, not used for selection):"
FULL_TRAIN_TITLE_PREFIX = "FULL-TRAIN MODEL:"
PCA_TITLE_PREFIX = "PCA (train split):"
PCA_ORIGINAL_FEATURE = "PCA(numeric)"

COEFFICIENT_COLUMNS: tuple[str, ...] = (
    "variant",
    "model",
    "term_type",
    "feature",
    "original_feature",
    "coefficient",
    "abs_coefficient",
)

SLICE_COLUMNS: tuple[str, ...] = (
    "variant",
    "model",
    "dimension",
    "slice",
    "n_rows",
    "mae",
    "rmse",
    "bias",
)


def _require_columns(table: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")


def _require_file(path: Path, hint: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}. {hint}")


def _to_float_or_none(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _as_float_array(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=float).ravel()


def _threshold_label(threshold: Any) -> str:
    value = float(threshold)
    if value.is_integer():
        return str(int(value))
    return str(value)


def _number_text_order(value: Any) -> tuple[int, Any]:
    text = str(value).strip()
    try:
        return (0, float(text))
    except ValueError:
        return (1, text)


def _component_order(value: Any) -> int:
    text = str(value)
    digits = "".join(character for character in text if character.isdigit())
    return int(digits) if digits else 10**9


# ---------------------------------------------------------------------------
# Prediction tables
# ---------------------------------------------------------------------------


def build_oof_predictions_table(
    fold_numbers: Sequence[int],
    adr_actual: Sequence[float],
    dup_group: Sequence[Any],
    model_predictions: Mapping[tuple[str, str], Sequence[float]],
) -> pd.DataFrame:
    """OOF prediction rows: row_id, fold, dup_group, adr_actual, then pred/error per model."""
    folds = np.asarray(fold_numbers, dtype=int)
    actual = np.asarray(adr_actual, dtype=float)
    n_rows = len(actual)
    if n_rows == 0:
        raise ValueError("OOF predictions must not be empty.")
    if len(folds) != n_rows or len(dup_group) != n_rows:
        raise ValueError("fold_numbers, adr_actual and dup_group must have the same length.")
    if not np.isfinite(actual).all():
        raise ValueError("adr_actual contains missing or non-finite values.")

    data: dict[str, Any] = {
        "row_id": np.arange(1, n_rows + 1),
        "fold": folds,
        "dup_group": pd.Series(dup_group).to_numpy(),
        "adr_actual": actual,
    }
    for variant in VARIANTS:
        for model_name in MODEL_KINDS:
            key = (variant, model_name)
            if key not in model_predictions:
                raise KeyError(f"Missing OOF predictions for {variant} {model_name}.")
            predicted = np.asarray(model_predictions[key], dtype=float)
            if predicted.shape != actual.shape:
                raise ValueError(f"OOF predictions for {variant} {model_name} have the wrong length.")
            if not np.isfinite(predicted).all():
                raise ValueError(f"OOF predictions for {variant} {model_name} contain non-finite values.")
            data[f"{variant}_{model_name}_pred"] = predicted
            data[f"{variant}_{model_name}_error"] = predicted - actual
    return pd.DataFrame(data)


def build_test_predictions_table(
    test: pd.DataFrame,
    model_predictions: Mapping[tuple[str, str], Sequence[float]],
) -> pd.DataFrame:
    """Extended test prediction table with booking slice columns and all 4 model columns."""
    _require_columns(
        test,
        ["arrival_month", "ArrivalDateYear", "MarketSegment", "CustomerType", TARGET_COLUMN],
        "test data",
    )
    n_rows = len(test)
    if n_rows == 0:
        raise ValueError("Test data must not be empty.")
    actual = test[TARGET_COLUMN].astype(float).to_numpy()
    if not np.isfinite(actual).all():
        raise ValueError("adr_actual contains missing or non-finite values.")

    data: dict[str, Any] = {
        "row_id": np.arange(1, n_rows + 1),
        "arrival_month": test["arrival_month"].astype(str).to_numpy(),
        "ArrivalDateYear": test["ArrivalDateYear"].to_numpy(),
        "MarketSegment": test["MarketSegment"].astype(str).to_numpy(),
        "CustomerType": test["CustomerType"].astype(str).to_numpy(),
        "adr_actual": actual,
    }
    for variant in VARIANTS:
        for model_name in MODEL_KINDS:
            key = (variant, model_name)
            if key not in model_predictions:
                raise KeyError(f"Missing test predictions for {variant} {model_name}.")
            predicted = np.asarray(model_predictions[key], dtype=float)
            if predicted.shape != actual.shape:
                raise ValueError(f"Test predictions for {variant} {model_name} have the wrong length.")
            if not np.isfinite(predicted).all():
                raise ValueError(f"Test predictions for {variant} {model_name} contain non-finite values.")
            data[f"{variant}_{model_name}_pred"] = predicted
            data[f"{variant}_{model_name}_error"] = predicted - actual
    return pd.DataFrame(data)


def compute_saved_oof_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    pipelines: Mapping[tuple[str, str], Any],
    logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """Refit clones of the saved pipelines on the shared GroupKFold folds for OOF predictions."""
    active_logger = logger or get_logger()
    cv = make_group_kfold()
    splits = list(cv.split(X, y, groups=groups))
    n_rows = len(X)
    fold_numbers = np.zeros(n_rows, dtype=int)
    predictions = {
        (variant, model_name): np.full(n_rows, np.nan, dtype=float)
        for variant in VARIANTS
        for model_name in MODEL_KINDS
    }

    for fold_number, (train_index, val_index) in enumerate(splits, start=1):
        X_fold_train = X.iloc[train_index]
        y_fold_train = y.iloc[train_index]
        X_fold_val = X.iloc[val_index]
        for variant in VARIANTS:
            for model_name in MODEL_KINDS:
                key = (variant, model_name)
                if key not in pipelines:
                    raise KeyError(f"Missing saved pipeline for {variant} {model_name}.")
                estimator = clone(pipelines[key])
                estimator.fit(X_fold_train, y_fold_train)
                predictions[key][val_index] = np.asarray(estimator.predict(X_fold_val), dtype=float)
        fold_numbers[val_index] = fold_number
        active_logger.info(
            f"OOF fold {fold_number}/{len(splits)}: fitted baseline and tuned for both variants "
            f"on {len(train_index)} rows and predicted {len(val_index)} rows"
        )

    if (fold_numbers == 0).any():
        raise RuntimeError("Out-of-fold fold numbers are incomplete; check the GroupKFold splits.")
    for key, values in predictions.items():
        if not np.isfinite(values).all():
            raise RuntimeError(f"Out-of-fold predictions for {key[0]} {key[1]} are incomplete.")
    return build_oof_predictions_table(fold_numbers, np.asarray(y, dtype=float), groups, predictions)


# ---------------------------------------------------------------------------
# Diagnostic tables
# ---------------------------------------------------------------------------


def _slice_stats(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    metrics = compute_metrics(actual, predicted)
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    return {
        "n_rows": int(actual_array.size),
        "mae": float(metrics["mae"]),
        "rmse": float(metrics["rmse"]),
        "bias": float(np.mean(predicted_array - actual_array)),
    }


def build_error_by_slice_table(oof_table: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """OOF MAE, RMSE and bias (predicted - actual) by month, segment, year and ADR band."""
    if len(oof_table) != len(train):
        raise ValueError("oof_table and train must have the same number of rows.")
    required_predictions = ["adr_actual"] + [
        f"{variant}_{model_name}_pred"
        for variant in VARIANTS
        for model_name in MODEL_KINDS
    ]
    _require_columns(oof_table, required_predictions, "OOF predictions table")
    _require_columns(train, ["arrival_month", "MarketSegment", "ArrivalDateYear"], "train data")

    actual_all = pd.to_numeric(oof_table["adr_actual"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(actual_all).all():
        raise ValueError("oof_table adr_actual contains missing or non-finite values.")
    months = train["arrival_month"].astype(str).to_numpy()
    segments = train["MarketSegment"].astype(str).to_numpy()
    years = train["ArrivalDateYear"].astype(str).to_numpy()

    try:
        bands = pd.qcut(actual_all, q=N_ADR_BANDS, duplicates="drop")
    except ValueError:
        bands = pd.Categorical(["all"] * len(actual_all))
    band_codes = np.asarray(bands.codes)
    band_labels = [str(category) for category in bands.categories]

    rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for model_name in MODEL_KINDS:
            predicted_all = pd.to_numeric(
                oof_table[f"{variant}_{model_name}_pred"], errors="coerce"
            ).to_numpy(dtype=float)
            if not np.isfinite(predicted_all).all():
                raise ValueError(
                    f"OOF predictions for {variant} {model_name} contain missing or non-finite values."
                )

            def add(dimension: str, label: Any, mask: np.ndarray) -> None:
                if int(mask.sum()) == 0:
                    return
                stats = _slice_stats(actual_all[mask], predicted_all[mask])
                rows.append({
                    "variant": variant,
                    "model": model_name,
                    "dimension": dimension,
                    "slice": str(label),
                    **stats,
                })

            month_values = sorted(pd.unique(months), key=_number_text_order)
            for value in month_values:
                add("arrival_month", value, months == value)
            for value in sorted(pd.unique(segments)):
                add("market_segment", value, segments == value)
            year_values = sorted(pd.unique(years), key=_number_text_order)
            for value in year_values:
                add("arrival_year", value, years == value)
            for code, label in enumerate(band_labels):
                add("adr_band", label, band_codes == code)

    return pd.DataFrame(rows, columns=list(SLICE_COLUMNS))


def build_test_residual_summary(test_predictions: pd.DataFrame) -> pd.DataFrame:
    """Per-model test residual summary and large-error counts (diagnostic only)."""
    error_columns = {
        (variant, model_name): f"{variant}_{model_name}_error"
        for variant in VARIANTS
        for model_name in MODEL_KINDS
    }
    _require_columns(
        test_predictions,
        list(error_columns.values()),
        "test predictions table",
    )
    rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for model_name in MODEL_KINDS:
            column = error_columns[(variant, model_name)]
            errors = pd.to_numeric(test_predictions[column], errors="coerce").to_numpy(dtype=float)
            if errors.size == 0:
                raise ValueError("test predictions table must not be empty.")
            if not np.isfinite(errors).all():
                raise ValueError(f"Column {column!r} contains missing or non-finite values.")
            absolute = np.abs(errors)
            row: dict[str, Any] = {
                "variant": variant,
                "model": model_name,
                "n": int(errors.size),
                "mean_error": float(np.mean(errors)),
                "std_error": float(np.std(errors, ddof=0)),
                "min": float(np.min(errors)),
                "q1": float(np.quantile(errors, 0.25)),
                "median": float(np.quantile(errors, 0.50)),
                "q3": float(np.quantile(errors, 0.75)),
                "max": float(np.max(errors)),
                "mae": float(np.mean(absolute)),
                "rmse": float(math.sqrt(float(np.mean(np.square(errors))))),
            }
            for threshold in LARGE_ERROR_THRESHOLDS:
                label = _threshold_label(threshold)
                mask = absolute > float(threshold)
                row[f"n_abs_error_gt_{label}"] = int(mask.sum())
                row[f"share_abs_error_gt_{label}"] = float(mask.mean())
            rows.append(row)
    return pd.DataFrame(rows, columns=list(rows[0].keys()))


# ---------------------------------------------------------------------------
# Coefficients
# ---------------------------------------------------------------------------


def _unwrap_pipeline(pipeline: Any) -> tuple[Any, Any]:
    """Return the fitted preprocessor and Ridge model from a saved TTR or Pipeline."""
    if hasattr(pipeline, "regressor_"):
        inner = pipeline.regressor_
    elif hasattr(pipeline, "regressor"):
        inner = pipeline.regressor
    else:
        inner = pipeline
    if not isinstance(inner, Pipeline) and not hasattr(inner, "named_steps"):
        raise TypeError(f"Expected a Pipeline inside the saved estimator, got {type(inner).__name__}.")
    named_steps = inner.named_steps
    if "preprocessor" not in named_steps or "model" not in named_steps:
        raise ValueError("Saved pipeline must have steps named 'preprocessor' and 'model'.")
    return named_steps["preprocessor"], named_steps["model"]


def _block_columns(spec_columns: Any) -> list[str]:
    if spec_columns is None:
        return []
    if isinstance(spec_columns, str):
        return [spec_columns]
    return [str(column) for column in spec_columns]


def _block_local_names(transformer: Any, columns: Sequence[str]) -> list[str]:
    if transformer is None or isinstance(transformer, str):
        if isinstance(transformer, str) and transformer == "drop":
            return []
        return list(columns)
    if hasattr(transformer, "get_feature_names_out"):
        try:
            names = transformer.get_feature_names_out(list(columns))
        except TypeError:
            names = transformer.get_feature_names_out()
        return [str(name) for name in names]
    return list(columns)


def _find_pca_step(transformer: Any) -> Optional[PCA]:
    if isinstance(transformer, PCA):
        return transformer
    if isinstance(transformer, Pipeline):
        for _, step in transformer.steps:
            if isinstance(step, PCA):
                return step
            if hasattr(step, "components_") and hasattr(step, "explained_variance_ratio_"):
                return step
    return None


def _preprocessor_output_names(preprocessor: Any) -> list[str]:
    """Real encoded output names of a fitted ColumnTransformer (no assumptions on prefixes)."""
    if not hasattr(preprocessor, "get_feature_names_out"):
        return []
    try:
        names = preprocessor.get_feature_names_out()
    except Exception:
        try:
            names = preprocessor.get_feature_names_out(list(MODEL_FEATURES))
        except Exception:
            return []
    return [str(name) for name in names]


def _preprocessor_blocks(preprocessor: Any) -> list[dict[str, Any]]:
    transformers = getattr(preprocessor, "transformers_", None)
    if transformers is None:
        transformers = getattr(preprocessor, "transformers", [])
    blocks: list[dict[str, Any]] = []
    offset = 0
    for name, transformer, spec_columns in transformers:
        if spec_columns is None:
            continue
        if isinstance(transformer, str) and transformer == "drop":
            continue
        columns = _block_columns(spec_columns)
        if not columns:
            continue
        local_names = _block_local_names(transformer, columns)
        width = len(local_names)
        if width == 0:
            continue
        blocks.append({
            "name": str(name),
            "transformer": transformer,
            "columns": columns,
            "local_names": local_names,
            "offset": offset,
            "width": width,
        })
        offset += width

    output_names = _preprocessor_output_names(preprocessor)
    use_actual_names = len(output_names) == offset
    for block in blocks:
        if use_actual_names:
            start = int(block["offset"])
            end = start + int(block["width"])
            block["names"] = output_names[start:end]
        else:
            block["names"] = [
                f"{block['name']}__{local_name}" for local_name in block["local_names"]
            ]
    return blocks


def _match_original_feature(local_name: str, columns: Sequence[str]) -> Optional[str]:
    sorted_columns = sorted((str(column) for column in columns), key=len, reverse=True)
    for column in sorted_columns:
        if local_name == column or local_name.startswith(column + "_"):
            return column
    return None


def build_coefficients_table(tuned_pipelines: Mapping[str, Any]) -> pd.DataFrame:
    """Ridge coefficients on encoded features plus implied numeric coefficients per variant."""
    rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        if variant not in tuned_pipelines:
            raise ValueError(f"Missing tuned pipeline for {variant}.")
        preprocessor, model = _unwrap_pipeline(tuned_pipelines[variant])
        coefficients = np.asarray(model.coef_, dtype=float).ravel()
        blocks = _preprocessor_blocks(preprocessor)
        total_width = sum(int(block["width"]) for block in blocks)
        if total_width != len(coefficients):
            raise ValueError(
                f"Ridge has {len(coefficients)} coefficients but the {variant} preprocessor "
                f"has {total_width} output columns."
            )

        encoded_rows: list[dict[str, Any]] = []
        direct_numeric: dict[str, float] = {}
        pca_info: Optional[dict[str, Any]] = None

        for block in blocks:
            start = int(block["offset"])
            width = int(block["width"])
            columns = list(block["columns"])
            local_names = list(block["local_names"])
            block_names = list(block["names"])
            block_coefficients = coefficients[start:start + width]
            pca_step = _find_pca_step(block["transformer"])
            if pca_step is not None:
                pca_info = {
                    "coefficients": block_coefficients.copy(),
                    "components": np.asarray(pca_step.components_, dtype=float),
                    "columns": columns,
                }
            for local_index, local_name in enumerate(local_names):
                if pca_step is not None:
                    original_feature = PCA_ORIGINAL_FEATURE
                else:
                    matched = _match_original_feature(local_name, columns)
                    if matched is None and width == len(columns):
                        matched = columns[local_index]
                    original_feature = matched or ""
                coefficient = float(block_coefficients[local_index])
                encoded_rows.append({
                    "variant": variant,
                    "model": "tuned",
                    "term_type": "encoded",
                    "feature": block_names[local_index],
                    "original_feature": original_feature,
                    "coefficient": coefficient,
                    "abs_coefficient": abs(coefficient),
                })
                if pca_step is None and original_feature in PCA_INPUT_FEATURES:
                    direct_numeric[original_feature] = (
                        direct_numeric.get(original_feature, 0.0) + coefficient
                    )

        numeric_values: dict[str, float] = {}
        if variant == "linear_pca" and pca_info is None:
            raise ValueError("linear_pca tuned pipeline has no PCA step in its preprocessor.")
        if variant == "linear_pca" and pca_info is not None:
            component_coefficients = pca_info["coefficients"]
            components = pca_info["components"]
            pca_columns = pca_info["columns"]
            if components.ndim != 2:
                raise ValueError("PCA components must be a 2D array.")
            if components.shape[0] != len(component_coefficients):
                raise ValueError(
                    "PCA component count does not match the number of component coefficients."
                )
            if components.shape[1] != len(pca_columns):
                raise ValueError("PCA loading count does not match the number of PCA input columns.")
            implied = components.T @ component_coefficients
            for index, column in enumerate(pca_columns):
                numeric_values[column] = float(implied[index])
        else:
            numeric_values = dict(direct_numeric)

        missing_numeric = [
            feature for feature in PCA_INPUT_FEATURES if feature not in numeric_values
        ]
        if missing_numeric:
            raise ValueError(
                f"Cannot compute implied numeric coefficients for {variant}; missing: {missing_numeric}"
            )

        rows.extend(encoded_rows)
        for feature in PCA_INPUT_FEATURES:
            coefficient = float(numeric_values[feature])
            rows.append({
                "variant": variant,
                "model": "tuned",
                "term_type": "implied_numeric",
                "feature": feature,
                "original_feature": feature,
                "coefficient": coefficient,
                "abs_coefficient": abs(coefficient),
            })

    return pd.DataFrame(rows, columns=list(COEFFICIENT_COLUMNS))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _save_figure(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_alpha_curve(
    search_results: pd.DataFrame,
    path: Path,
    one_se_alphas: Optional[Mapping[str, float]] = None,
    title: Optional[str] = None,
) -> Path:
    """Validation RMSE +/- fold std vs alpha on a log axis, one line per variant."""
    _require_columns(
        search_results,
        ["variant", "alpha", "val_rmse", "val_rmse_std"],
        "search results table",
    )
    data = search_results.copy()
    data["variant"] = data["variant"].astype(str)
    data["alpha"] = pd.to_numeric(data["alpha"], errors="coerce")
    data["val_rmse"] = pd.to_numeric(data["val_rmse"], errors="coerce")
    data["val_rmse_std"] = pd.to_numeric(data["val_rmse_std"], errors="coerce").fillna(0.0)
    if "n_components" in data.columns:
        data["n_components"] = pd.to_numeric(data["n_components"], errors="coerce")
    data = data.dropna(subset=["alpha", "val_rmse"])
    if len(data) == 0:
        raise ValueError("Search results table has no alpha and validation RMSE values.")

    colors = {"linear": "#4c72b0", "linear_pca": "#dd8452"}
    present = [variant for variant in VARIANTS if variant in set(data["variant"])]
    if not present:
        present = list(dict.fromkeys(data["variant"]))

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for variant in present:
        subset = data.loc[data["variant"] == variant].copy()
        if variant == "linear_pca" and "n_components" in subset.columns:
            subset = subset.dropna(subset=["n_components"])
            if len(subset) > 0:
                best_row = subset.loc[subset["val_rmse"].idxmin()]
                subset = subset.loc[subset["n_components"] == best_row["n_components"]]
        subset = subset.sort_values("alpha", kind="mergesort")
        if len(subset) == 0:
            continue
        color = colors.get(variant, "#4c72b0")
        ax.errorbar(
            subset["alpha"],
            subset["val_rmse"],
            yerr=subset["val_rmse_std"],
            fmt="-o",
            markersize=4,
            capsize=2,
            linewidth=1.2,
            color=color,
            label=f"{variant} (validation RMSE +/- fold std)",
        )
        best_index = subset["val_rmse"].idxmin()
        best_alpha = float(subset.loc[best_index, "alpha"])
        best_rmse = float(subset.loc[best_index, "val_rmse"])
        ax.scatter([best_alpha], [best_rmse], marker="*", s=140, color=color,
                   edgecolor="black", zorder=5)
        ax.annotate(
            f"best {variant}: alpha={best_alpha:.4g}",
            xy=(best_alpha, best_rmse),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )
        if one_se_alphas is not None and variant in one_se_alphas:
            one_se_alpha = _to_float_or_none(one_se_alphas[variant])
            if one_se_alpha is not None:
                ax.axvline(
                    one_se_alpha,
                    color=color,
                    linestyle=":",
                    linewidth=1.2,
                    label=f"{variant} one-SE alpha={one_se_alpha:.4g}",
                )
    ax.set_xscale("log")
    ax.set_xlabel("Ridge alpha (log scale)")
    ax.set_ylabel("Validation RMSE (ADR units)")
    ax.set_title(title or f"{CV_TITLE_PREFIX} validation RMSE vs alpha (error bars = fold std)")
    ax.legend(fontsize=8)
    return _save_figure(fig, path)


def plot_n_components_curve(
    search_results: pd.DataFrame,
    path: Path,
    title: Optional[str] = None,
) -> Path:
    """Validation RMSE vs n_components at the best alpha for linear_pca."""
    _require_columns(
        search_results,
        ["variant", "alpha", "n_components", "val_rmse", "val_rmse_std"],
        "search results table",
    )
    data = search_results.copy()
    data["variant"] = data["variant"].astype(str)
    data = data.loc[data["variant"] == "linear_pca"].copy()
    for column in ("alpha", "n_components", "val_rmse", "val_rmse_std"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["alpha", "n_components", "val_rmse"])
    if len(data) == 0:
        raise ValueError("Search results table has no linear_pca rows with n_components values.")

    best_row = data.loc[data["val_rmse"].idxmin()]
    best_alpha = float(best_row["alpha"])
    subset = data.loc[np.isclose(data["alpha"], best_alpha, rtol=1e-9, atol=0.0)].copy()
    if len(subset) == 0:
        subset = data.loc[data["alpha"] == best_alpha].copy()
    subset = subset.sort_values("n_components", kind="mergesort")

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.errorbar(
        subset["n_components"],
        subset["val_rmse"],
        yerr=subset["val_rmse_std"].fillna(0.0),
        fmt="-o",
        markersize=5,
        capsize=3,
        color="#dd8452",
        label="Validation RMSE +/- fold std",
    )
    best_subset_index = subset["val_rmse"].idxmin()
    ax.scatter(
        [float(subset.loc[best_subset_index, "n_components"])],
        [float(subset.loc[best_subset_index, "val_rmse"])],
        marker="*",
        s=140,
        color="#c44e52",
        edgecolor="black",
        zorder=5,
        label="Best configuration",
    )
    ax.set_xticks(sorted(subset["n_components"].astype(int).unique()))
    ax.set_xlabel("Number of PCA components (linear_pca)")
    ax.set_ylabel("Validation RMSE (ADR units)")
    ax.set_title(
        title or f"{CV_TITLE_PREFIX} linear_pca validation RMSE vs n_components at the best alpha"
    )
    ax.legend(fontsize=8)
    return _save_figure(fig, path)


def plot_cv_baseline_vs_tuned(
    cv_comparison: pd.DataFrame,
    path: Path,
    title: Optional[str] = None,
) -> Path:
    """CV baseline-vs-tuned bars: validation MAE, RMSE and R2 with fold std."""
    metrics = (
        ("mae", "Validation MAE (ADR units)"),
        ("rmse", "Validation RMSE (ADR units)"),
        ("r2", "Validation R2 (unitless)"),
    )
    required = ["variant", "model"]
    for metric, _ in metrics:
        required.extend([f"val_{metric}_mean", f"val_{metric}_std"])
    _require_columns(cv_comparison, required, "CV comparison table")

    data = cv_comparison.copy()
    data["variant"] = data["variant"].astype(str)
    data["model"] = data["model"].astype(str)
    present = [variant for variant in VARIANTS if variant in set(data["variant"])]
    if not present:
        present = list(dict.fromkeys(data["variant"]))
    if not present:
        raise ValueError("CV comparison table has no variants.")

    positions = np.arange(len(present))
    width = 0.35
    colors = {"baseline": "#4c72b0", "tuned": "#dd8452"}
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2))
    for ax, (metric, y_label) in zip(axes, metrics):
        for offset, model_name in zip((-width / 2, width / 2), MODEL_KINDS):
            values: list[float] = []
            stds: list[float] = []
            any_value = False
            for variant in present:
                subset = data.loc[
                    (data["variant"] == variant) & (data["model"] == model_name)
                ]
                if len(subset) == 0:
                    values.append(0.0)
                    stds.append(0.0)
                    continue
                any_value = True
                row = subset.iloc[0]
                values.append(float(row[f"val_{metric}_mean"]))
                stds.append(float(row[f"val_{metric}_std"]))
            if any_value:
                ax.bar(
                    positions + offset,
                    values,
                    width,
                    yerr=stds,
                    capsize=4,
                    label=model_name.capitalize(),
                    color=colors.get(model_name, "#4c72b0"),
                )
        ax.set_xticks(positions)
        ax.set_xticklabels(present)
        ax.set_ylabel(y_label)
        if metric == "mae":
            ax.legend(fontsize=8)
    fig.suptitle(title or f"{CV_TITLE_PREFIX} baseline vs tuned mean CV metrics (fold mean +/- std)")
    return _save_figure(fig, path)


def plot_cv_train_vs_validation(
    cv_comparison: pd.DataFrame,
    path: Path,
    title: Optional[str] = None,
) -> Path:
    """CV train-vs-validation RMSE bars with fold std and annotated gaps."""
    _require_columns(
        cv_comparison,
        [
            "variant",
            "model",
            "train_rmse_mean",
            "train_rmse_std",
            "val_rmse_mean",
            "val_rmse_std",
        ],
        "CV comparison table",
    )
    data = cv_comparison.copy()
    data["variant"] = data["variant"].astype(str)
    data["model"] = data["model"].astype(str)

    groups: list[tuple[str, str]] = []
    for variant in VARIANTS:
        for model_name in MODEL_KINDS:
            subset = data.loc[
                (data["variant"] == variant) & (data["model"] == model_name)
            ]
            if len(subset) > 0:
                groups.append((variant, model_name))
    if not groups:
        for _, row in data.iterrows():
            groups.append((str(row["variant"]), str(row["model"])))
    if not groups:
        raise ValueError("CV comparison table has no rows.")

    labels: list[str] = []
    train_values: list[float] = []
    train_stds: list[float] = []
    val_values: list[float] = []
    val_stds: list[float] = []
    for variant, model_name in groups:
        row = data.loc[
            (data["variant"] == variant) & (data["model"] == model_name)
        ].iloc[0]
        labels.append(f"{variant}\n{model_name}")
        train_values.append(float(row["train_rmse_mean"]))
        train_stds.append(float(row["train_rmse_std"]))
        val_values.append(float(row["val_rmse_mean"]))
        val_stds.append(float(row["val_rmse_std"]))

    positions = np.arange(len(groups))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.bar(
        positions - width / 2,
        train_values,
        width,
        yerr=train_stds,
        capsize=4,
        label="Train RMSE (fold mean +/- std)",
        color="#4c72b0",
    )
    ax.bar(
        positions + width / 2,
        val_values,
        width,
        yerr=val_stds,
        capsize=4,
        label="Validation RMSE (fold mean +/- std)",
        color="#dd8452",
    )
    for position, train_value, val_value, train_std, val_std in zip(
        positions, train_values, val_values, train_stds, val_stds
    ):
        top = max(train_value + train_std, val_value + val_std)
        gap = val_value - train_value
        ax.annotate(
            f"gap (val - train) = {gap:.4f}",
            xy=(float(position), float(top)),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("RMSE (ADR units)")
    ax.set_title(title or f"{CV_TITLE_PREFIX} train vs validation RMSE (fold mean +/- std)")
    ax.margins(y=0.15)
    ax.legend(fontsize=8)
    return _save_figure(fig, path)


def plot_ranked_candidates(
    search_results: pd.DataFrame,
    path: Path,
    baseline_val_rmse: Optional[Any] = None,
    title: Optional[str] = None,
) -> Path:
    """All searched candidates ranked by validation RMSE per variant, best and baseline marked."""
    _require_columns(
        search_results,
        ["variant", "val_rmse", "val_rmse_std"],
        "search results table",
    )
    data = search_results.copy()
    data["variant"] = data["variant"].astype(str)
    data["val_rmse"] = pd.to_numeric(data["val_rmse"], errors="coerce")
    data["val_rmse_std"] = pd.to_numeric(data["val_rmse_std"], errors="coerce").fillna(0.0)
    data = data.dropna(subset=["val_rmse"])
    if len(data) == 0:
        raise ValueError("Search results table has no validation RMSE values.")

    present = [variant for variant in VARIANTS if variant in set(data["variant"])]
    if not present:
        present = list(dict.fromkeys(data["variant"]))

    fig, axes = plt.subplots(1, len(present), figsize=(6.4 * len(present), 4.6), squeeze=False)
    axes_list = axes[0]
    for ax, variant in zip(axes_list, present):
        subset = data.loc[data["variant"] == variant].copy()
        subset = subset.sort_values("val_rmse", kind="mergesort").reset_index(drop=True)
        if len(subset) == 0:
            continue
        positions = np.arange(1, len(subset) + 1)
        std_values = subset["val_rmse_std"].to_numpy(dtype=float)
        ax.errorbar(
            positions,
            subset["val_rmse"].to_numpy(dtype=float),
            yerr=std_values,
            fmt="o",
            markersize=4,
            capsize=2,
            color="#4c72b0",
            label=f"{variant} candidates (n={len(subset)})",
        )
        ax.errorbar(
            [1],
            [float(subset.loc[0, "val_rmse"])],
            yerr=[float(std_values[0])],
            fmt="*",
            markersize=12,
            capsize=3,
            color="#c44e52",
            label="Best configuration",
        )
        baseline_value: Optional[float] = None
        if baseline_val_rmse is not None:
            if isinstance(baseline_val_rmse, Mapping):
                baseline_value = _to_float_or_none(baseline_val_rmse.get(variant))
            else:
                baseline_value = _to_float_or_none(baseline_val_rmse)
        if baseline_value is not None:
            ax.axhline(
                baseline_value,
                color="black",
                linestyle="--",
                linewidth=1.0,
                label="Baseline validation RMSE",
            )
        ax.set_xlabel("Candidate rank (1 = best validation RMSE)")
        ax.set_ylabel("Validation RMSE (ADR units)")
        ax.set_title(f"{variant}: ranked candidates")
        ax.legend(fontsize=8)
    fig.suptitle(title or f"{CV_TITLE_PREFIX} search results ranked by validation RMSE")
    return _save_figure(fig, path)


def plot_pca_scree_cumulative(
    pca_table: pd.DataFrame,
    path: Path,
    title: Optional[str] = None,
) -> Path:
    """PCA scree and cumulative explained variance from 15_pca_explained_variance.csv."""
    _require_columns(
        pca_table,
        ["component", "explained_variance_ratio", "cumulative_explained_variance"],
        "PCA explained variance table",
    )
    data = pca_table.copy()
    if "row_type" in data.columns:
        data = data.loc[data["row_type"].astype(str) == "explained_variance"].copy()
    if len(data) == 0:
        raise ValueError("PCA explained variance table has no explained_variance rows.")
    data["component"] = data["component"].astype(str)
    for column in ("explained_variance_ratio", "cumulative_explained_variance"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["explained_variance_ratio"])
    if len(data) == 0:
        raise ValueError("PCA explained variance table has no numeric explained variance values.")
    if data["cumulative_explained_variance"].isna().all():
        data["cumulative_explained_variance"] = data["explained_variance_ratio"].cumsum()
    data["_order"] = [_component_order(value) for value in data["component"]]
    data = data.sort_values("_order", kind="mergesort")

    labels = data["component"].tolist()
    ratios = data["explained_variance_ratio"].to_numpy(dtype=float)
    cumulative = data["cumulative_explained_variance"].to_numpy(dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    axes[0].bar(labels, ratios, color="#4c72b0")
    axes[0].set_title("Explained variance ratio (scree)")
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Explained variance ratio (unitless)")
    axes[1].plot(labels, cumulative, marker="o", color="#dd8452", linewidth=1.4)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Cumulative explained variance")
    axes[1].set_xlabel("Principal component")
    axes[1].set_ylabel("Cumulative explained variance (unitless)")
    fig.suptitle(title or f"{PCA_TITLE_PREFIX} explained variance and cumulative variance")
    return _save_figure(fig, path)


def _plot_actual_vs_predicted(actual: Any, predicted: Any, path: Path, title: str) -> Path:
    actual_array = _as_float_array(actual)
    predicted_array = _as_float_array(predicted)
    if actual_array.size == 0 or actual_array.shape != predicted_array.shape:
        raise ValueError("actual and predicted must be non-empty arrays of the same shape.")
    if not (np.isfinite(actual_array).all() and np.isfinite(predicted_array).all()):
        raise ValueError("actual and predicted must contain only finite values.")
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.scatter(
        actual_array,
        predicted_array,
        s=7,
        alpha=0.35,
        edgecolors="none",
        color="#4c72b0",
    )
    low = float(min(actual_array.min(), predicted_array.min()))
    high = float(max(actual_array.max(), predicted_array.max()))
    if low == high:
        low -= 1.0
        high += 1.0
    ax.plot([low, high], [low, high], color="black", linewidth=1.0, label="Perfect prediction (y = x)")
    ax.set_title(title)
    ax.set_xlabel("Actual ADR (price units)")
    ax.set_ylabel("Predicted ADR (price units)")
    ax.legend(loc="upper left", fontsize=8)
    return _save_figure(fig, path)


def plot_actual_vs_predicted_oof(
    actual: Any,
    predicted: Any,
    path: Path,
    title: Optional[str] = None,
) -> Path:
    """Out-of-fold actual vs predicted ADR scatter (CV figure)."""
    return _plot_actual_vs_predicted(
        actual,
        predicted,
        path,
        title or f"{CV_TITLE_PREFIX} out-of-fold actual vs predicted ADR",
    )


def plot_actual_vs_predicted_test(
    actual: Any,
    predicted: Any,
    path: Path,
    title: Optional[str] = None,
) -> Path:
    """Test actual vs predicted ADR scatter (TEST figure)."""
    return _plot_actual_vs_predicted(
        actual,
        predicted,
        path,
        title or f"{TEST_TITLE_PREFIX} actual vs predicted ADR",
    )


def plot_test_residual_histogram(
    errors: Any,
    path: Path,
    title: Optional[str] = None,
) -> Path:
    """Histogram of test residuals (predicted - actual)."""
    residuals = _as_float_array(errors)
    if residuals.size == 0:
        raise ValueError("errors must not be empty.")
    if not np.isfinite(residuals).all():
        raise ValueError("errors must contain only finite values.")
    mean_error = float(np.mean(residuals))
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.hist(residuals, bins=60, color="#4c72b0", edgecolor="white")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, label="Zero error")
    ax.axvline(
        mean_error,
        color="#c44e52",
        linestyle=":",
        linewidth=1.2,
        label=f"Mean error = {mean_error:.3f}",
    )
    ax.set_title(title or f"{TEST_TITLE_PREFIX} residual distribution (test)")
    ax.set_xlabel("Residual = predicted - actual ADR (price units)")
    ax.set_ylabel("Number of bookings")
    ax.legend(fontsize=8)
    return _save_figure(fig, path)


def plot_residuals_vs_predicted(
    predicted: Any,
    residuals: Any,
    path: Path,
    title: Optional[str] = None,
) -> Path:
    """Residuals vs predicted ADR scatter (TEST figure)."""
    predicted_array = _as_float_array(predicted)
    residual_array = _as_float_array(residuals)
    if predicted_array.size == 0 or predicted_array.shape != residual_array.shape:
        raise ValueError("predicted and residuals must be non-empty arrays of the same shape.")
    if not (np.isfinite(predicted_array).all() and np.isfinite(residual_array).all()):
        raise ValueError("predicted and residuals must contain only finite values.")
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.scatter(
        predicted_array,
        residual_array,
        s=7,
        alpha=0.35,
        edgecolors="none",
        color="#4c72b0",
    )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title(title or f"{TEST_TITLE_PREFIX} residuals vs predicted ADR")
    ax.set_xlabel("Predicted ADR (price units)")
    ax.set_ylabel("Residual = predicted - actual ADR (price units)")
    return _save_figure(fig, path)


def plot_error_by_month(
    slice_table: pd.DataFrame,
    path: Path,
    variant: Optional[str] = None,
    model: Optional[str] = None,
    title: Optional[str] = None,
) -> Path:
    """Out-of-fold MAE by arrival month from 10_error_by_slice.csv (CV figure)."""
    _require_columns(slice_table, ["dimension", "slice", "mae"], "error by slice table")
    data = slice_table.copy()
    if variant is not None and "variant" in data.columns:
        data = data.loc[data["variant"].astype(str) == str(variant)].copy()
    if model is not None and "model" in data.columns:
        data = data.loc[data["model"].astype(str) == str(model)].copy()
    months = data.loc[data["dimension"].astype(str) == "arrival_month"].copy()
    if len(months) == 0:
        raise ValueError("Error by slice table has no arrival_month rows.")
    months["mae"] = pd.to_numeric(months["mae"], errors="coerce")
    months = months.dropna(subset=["mae"])
    months["_order"] = [_number_text_order(value) for value in months["slice"]]
    months = months.sort_values("_order", kind="mergesort")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(months["slice"].astype(str), months["mae"].astype(float), color="#4c72b0")
    ax.set_title(title or f"{CV_TITLE_PREFIX} out-of-fold MAE by arrival month")
    ax.set_xlabel("Arrival month (1 = January ... 12 = December)")
    ax.set_ylabel("Out-of-fold MAE (ADR units)")
    return _save_figure(fig, path)


def plot_coefficient_bars(
    coefficient_table: pd.DataFrame,
    path: Path,
    variant: Optional[str] = None,
    model: Optional[str] = None,
    term_type: Optional[str] = "encoded",
    top_n: int = 15,
    title: Optional[str] = None,
) -> Path:
    """Top Ridge coefficients by absolute value (FULL-TRAIN MODEL figure)."""
    _require_columns(
        coefficient_table,
        ["feature", "coefficient", "abs_coefficient"],
        "coefficients table",
    )
    top_n = int(top_n)
    if top_n <= 0:
        raise ValueError("top_n must be a positive integer.")
    data = coefficient_table.copy()
    if variant is not None and "variant" in data.columns:
        data = data.loc[data["variant"].astype(str) == str(variant)].copy()
    if model is not None and "model" in data.columns:
        data = data.loc[data["model"].astype(str) == str(model)].copy()
    if term_type is not None and "term_type" in data.columns:
        data = data.loc[data["term_type"].astype(str) == str(term_type)].copy()
    data["feature"] = data["feature"].astype(str)
    data["coefficient"] = pd.to_numeric(data["coefficient"], errors="coerce")
    data["abs_coefficient"] = pd.to_numeric(data["abs_coefficient"], errors="coerce")
    data = data.dropna(subset=["coefficient", "abs_coefficient"])
    if len(data) == 0:
        raise ValueError("Coefficients table has no rows for the requested selection.")
    data = data.sort_values("abs_coefficient", ascending=False, kind="mergesort").head(top_n)
    data = data.sort_values("abs_coefficient", ascending=True, kind="mergesort")
    fig, ax = plt.subplots(figsize=(8.5, max(4.0, 0.35 * len(data) + 1.5)))
    colors = ["#4c72b0" if value >= 0 else "#c44e52" for value in data["coefficient"]]
    ax.barh(data["feature"], data["coefficient"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_title(
        title
        or f"{FULL_TRAIN_TITLE_PREFIX} top {min(top_n, len(data))} tuned Ridge coefficients by absolute value"
    )
    ax.set_xlabel("Ridge coefficient (sqrt(ADR) target scale)")
    ax.set_ylabel("Encoded feature")
    return _save_figure(fig, path)


# ---------------------------------------------------------------------------
# Report command
# ---------------------------------------------------------------------------


def _load_saved_pipelines(paths: RidgePaths) -> dict[tuple[str, str], Any]:
    pipelines: dict[tuple[str, str], Any] = {}
    for variant in VARIANTS:
        for model_name in MODEL_KINDS:
            path = paths.pipeline_path(variant, model_name)
            if not path.is_file():
                command = "baseline" if model_name == "baseline" else "tune"
                raise FileNotFoundError(
                    f"Saved pipeline not found: {path}. "
                    f"Run 'python -m src.regression.ridge {command}' first."
                )
            pipelines[(variant, model_name)] = joblib.load(path)
    return pipelines


def _one_se_alphas(metadata: Mapping[str, Any], diagnostics: Optional[pd.DataFrame]) -> dict[str, float]:
    result: dict[str, float] = {}
    tuning = metadata.get("tuning")
    if isinstance(tuning, Mapping):
        for variant in VARIANTS:
            entry = tuning.get(variant)
            if isinstance(entry, Mapping):
                value = _to_float_or_none(entry.get("one_se_alpha"))
                if value is not None:
                    result[variant] = value
    if diagnostics is not None and len(diagnostics) > 0:
        required = ["variant", "model", "diagnostic", "value"]
        if all(column in diagnostics.columns for column in required):
            subset = diagnostics.loc[
                diagnostics["variant"].astype(str).isin(VARIANTS)
                & (diagnostics["model"].astype(str) == "tuned")
                & (diagnostics["diagnostic"].astype(str) == "one_se_alpha")
            ]
            for _, row in subset.iterrows():
                value = _to_float_or_none(row["value"])
                if value is not None:
                    result[str(row["variant"])] = value
    return result


def _baseline_val_rmse(cv_comparison: pd.DataFrame) -> dict[str, float]:
    result: dict[str, float] = {}
    if "model" not in cv_comparison.columns or "variant" not in cv_comparison.columns:
        return result
    subset = cv_comparison.loc[cv_comparison["model"].astype(str) == "baseline"]
    for _, row in subset.iterrows():
        value = _to_float_or_none(row.get("val_rmse_mean"))
        if value is not None:
            result[str(row["variant"])] = value
    return result


def run_report(paths: RidgePaths, logger: Optional[logging.Logger] = None) -> dict[str, Any]:
    """Regenerate OOF and extended test predictions, tables 10/11/16 and all 12 figures."""
    logger = logger or get_logger()
    ensure_output_dirs(paths)
    started = time.perf_counter()

    search_results_path = paths.table(TABLE_SEARCH_RESULTS)
    cv_comparison_path = paths.table(TABLE_CV_COMPARISON)
    pca_table_path = paths.table(TABLE_PCA_EXPLAINED_VARIANCE)
    for table_path, hint in (
        (search_results_path, "Run 'python -m src.regression.ridge tune' first."),
        (cv_comparison_path, "Run 'python -m src.regression.ridge baseline' and 'tune' first."),
        (pca_table_path, "Run 'python -m src.regression.ridge tune' first."),
    ):
        _require_file(table_path, hint)
    pipelines = _load_saved_pipelines(paths)

    metadata_raw = read_json(paths.metadata_path, default={})
    metadata: dict[str, Any] = metadata_raw if isinstance(metadata_raw, dict) else {}
    deployment = metadata.get("deployment")
    deployed_variant = DEFAULT_VARIANT
    if isinstance(deployment, Mapping):
        candidate = str(deployment.get("variant", DEFAULT_VARIANT))
        if candidate in VARIANTS:
            deployed_variant = candidate
    logger.info(
        f"Report uses {deployed_variant} tuned as the deployed model for single-model figures."
    )

    train = load_train_raw(paths)
    test = load_test_raw(paths)  # Test targets are read by evaluate and report only.
    X_train, y_train = split_features_target(train)
    groups = train[GROUP_COLUMN]
    X_test = test.loc[:, list(MODEL_FEATURES)].copy()

    logger.info("Computing out-of-fold predictions from clones of the saved pipelines...")
    oof_start = time.perf_counter()
    oof_table = compute_saved_oof_predictions(X_train, y_train, groups, pipelines, logger=logger)
    oof_seconds = time.perf_counter() - oof_start
    oof_path = paths.prediction_file(PREDICTIONS_OOF)
    write_table(oof_table, oof_path)
    logger.info(
        f"OOF predictions written: {relative_display(oof_path, paths.project_root)} "
        f"({len(oof_table)} rows)"
    )

    oof_metric_rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for model_name in MODEL_KINDS:
            metrics = compute_metrics(
                oof_table["adr_actual"],
                oof_table[f"{variant}_{model_name}_pred"],
            )
            oof_metric_rows.append({
                "variant": variant,
                "model": model_name,
                "oof_mae": metrics["mae"],
                "oof_rmse": metrics["rmse"],
                "oof_r2": metrics["r2"],
            })
    log_table(
        logger,
        pd.DataFrame(oof_metric_rows),
        title="Out-of-fold metrics (diagnostic, not used for selection):",
    )

    test_start = time.perf_counter()
    test_predictions_map: dict[tuple[str, str], np.ndarray] = {}
    for variant in VARIANTS:
        for model_name in MODEL_KINDS:
            pipeline = pipelines[(variant, model_name)]
            test_predictions_map[(variant, model_name)] = np.asarray(
                pipeline.predict(X_test), dtype=float
            )
    test_predictions = build_test_predictions_table(test, test_predictions_map)
    test_seconds = time.perf_counter() - test_start
    test_path = paths.prediction_file(PREDICTIONS_TEST)
    write_table(test_predictions, test_path)
    logger.info(
        f"Test predictions written (extended with booking slice columns): "
        f"{relative_display(test_path, paths.project_root)} ({len(test_predictions)} rows)"
    )

    test_metric_rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for model_name in MODEL_KINDS:
            metrics = compute_metrics(
                test_predictions["adr_actual"],
                test_predictions[f"{variant}_{model_name}_pred"],
            )
            test_metric_rows.append({
                "variant": variant,
                "model": model_name,
                "test_mae": metrics["mae"],
                "test_rmse": metrics["rmse"],
                "test_r2": metrics["r2"],
            })
    log_table(
        logger,
        pd.DataFrame(test_metric_rows),
        title="Test metrics recomputed from saved pipelines (reporting only, not used for selection):",
    )

    error_by_slice_path = paths.table(TABLE_ERROR_BY_SLICE)
    error_slice_table = build_error_by_slice_table(oof_table, train)
    write_table(error_slice_table, error_by_slice_path)
    log_table(
        logger,
        error_slice_table,
        title="Out-of-fold error by slice (diagnostic only; bias = mean(predicted - actual)):",
        max_rows=20,
    )

    coefficients_path = paths.table(TABLE_COEFFICIENTS)
    tuned_pipelines = {variant: pipelines[(variant, "tuned")] for variant in VARIANTS}
    coefficients_table = build_coefficients_table(tuned_pipelines)
    write_table(coefficients_table, coefficients_path)
    logger.info(
        f"Coefficients table written: {relative_display(coefficients_path, paths.project_root)} "
        f"({len(coefficients_table)} rows)"
    )

    residual_summary_path = paths.table(TABLE_TEST_RESIDUAL_SUMMARY)
    residual_summary = build_test_residual_summary(test_predictions)
    write_table(residual_summary, residual_summary_path)
    log_table(
        logger,
        residual_summary,
        title="Test residual summary (diagnostic only; error = predicted - actual):",
    )

    # Figures read only saved files: tables and prediction CSVs written above or by earlier commands.
    search_results = pd.read_csv(search_results_path)
    cv_comparison = pd.read_csv(cv_comparison_path)
    pca_table = pd.read_csv(pca_table_path)
    oof_saved = pd.read_csv(oof_path)
    test_saved = pd.read_csv(test_path)
    error_slice_saved = pd.read_csv(error_by_slice_path)
    coefficients_saved = pd.read_csv(coefficients_path)
    diagnostics_path = paths.table(TABLE_DIAGNOSTICS)
    diagnostics = pd.read_csv(diagnostics_path) if diagnostics_path.is_file() else None
    one_se_alphas = _one_se_alphas(metadata, diagnostics)
    baseline_rmse = _baseline_val_rmse(cv_comparison)

    figures_start = time.perf_counter()
    figure_paths = [
        plot_alpha_curve(
            search_results,
            paths.figure(FIGURE_ALPHA_CURVE),
            one_se_alphas=one_se_alphas,
            title=f"{CV_TITLE_PREFIX} validation RMSE vs alpha (error bars = fold std)",
        ),
        plot_n_components_curve(
            search_results,
            paths.figure(FIGURE_N_COMPONENTS_CURVE),
            title=f"{CV_TITLE_PREFIX} linear_pca validation RMSE vs n_components at the best alpha",
        ),
        plot_cv_baseline_vs_tuned(
            cv_comparison,
            paths.figure(FIGURE_CV_BASELINE_VS_TUNED),
            title=f"{CV_TITLE_PREFIX} baseline vs tuned mean CV metrics (fold mean +/- std)",
        ),
        plot_cv_train_vs_validation(
            cv_comparison,
            paths.figure(FIGURE_CV_TRAIN_VS_VALIDATION),
            title=f"{CV_TITLE_PREFIX} train vs validation RMSE (fold mean +/- std)",
        ),
        plot_ranked_candidates(
            search_results,
            paths.figure(FIGURE_RANKED_CANDIDATES),
            baseline_val_rmse=baseline_rmse,
            title=f"{CV_TITLE_PREFIX} search results ranked by validation RMSE",
        ),
        plot_pca_scree_cumulative(
            pca_table,
            paths.figure(FIGURE_PCA_SCREE_CUMULATIVE),
        ),
        plot_actual_vs_predicted_oof(
            oof_saved["adr_actual"],
            oof_saved[f"{deployed_variant}_tuned_pred"],
            paths.figure(FIGURE_ACTUAL_VS_PREDICTED_OOF),
            title=f"{CV_TITLE_PREFIX} out-of-fold actual vs predicted ADR ({deployed_variant} tuned)",
        ),
        plot_actual_vs_predicted_test(
            test_saved["adr_actual"],
            test_saved[f"{deployed_variant}_tuned_pred"],
            paths.figure(FIGURE_ACTUAL_VS_PREDICTED_TEST),
            title=f"{TEST_TITLE_PREFIX} actual vs predicted ADR ({deployed_variant} tuned)",
        ),
        plot_test_residual_histogram(
            test_saved[f"{deployed_variant}_tuned_error"],
            paths.figure(FIGURE_TEST_RESIDUAL_HISTOGRAM),
            title=f"{TEST_TITLE_PREFIX} residual distribution ({deployed_variant} tuned)",
        ),
        plot_residuals_vs_predicted(
            test_saved[f"{deployed_variant}_tuned_pred"],
            test_saved[f"{deployed_variant}_tuned_error"],
            paths.figure(FIGURE_RESIDUALS_VS_PREDICTED),
            title=f"{TEST_TITLE_PREFIX} residuals vs predicted ADR ({deployed_variant} tuned)",
        ),
        plot_error_by_month(
            error_slice_saved,
            paths.figure(FIGURE_ERROR_BY_MONTH),
            variant=deployed_variant,
            model="tuned",
            title=f"{CV_TITLE_PREFIX} out-of-fold MAE by arrival month ({deployed_variant} tuned)",
        ),
        plot_coefficient_bars(
            coefficients_saved,
            paths.figure(FIGURE_COEFFICIENTS),
            variant=deployed_variant,
            model="tuned",
            term_type="encoded",
            top_n=15,
            title=(
                f"{FULL_TRAIN_TITLE_PREFIX} top 15 tuned Ridge coefficients by absolute value "
                f"({deployed_variant})"
            ),
        ),
    ]
    figures_seconds = time.perf_counter() - figures_start
    logger.info(
        f"Figures written: {len(figure_paths)} PNG files at {FIGURE_DPI} dpi in "
        f"{relative_display(paths.figures_dir, paths.project_root)}"
    )
    for figure_path in figure_paths:
        logger.info(f"  {relative_display(figure_path, paths.project_root)}")

    elapsed = time.perf_counter() - started
    metadata["report"] = {
        "generated_at": iso_now(),
        "deployed_variant": deployed_variant,
        "oof_rows": int(len(oof_table)),
        "test_rows": int(len(test)),
        "oof_refits_seconds": oof_seconds,
        "test_predict_seconds": test_seconds,
        "figures_seconds": figures_seconds,
        "oof_predictions_path": relative_display(oof_path, paths.project_root),
        "test_predictions_path": relative_display(test_path, paths.project_root),
        "tables": [
            relative_display(error_by_slice_path, paths.project_root),
            relative_display(coefficients_path, paths.project_root),
            relative_display(residual_summary_path, paths.project_root),
        ],
        "figures": [relative_display(figure_path, paths.project_root) for figure_path in figure_paths],
        "note": (
            "OOF predictions use the shared GroupKFold folds; each train row is predicted by a cloned "
            "saved pipeline that did not train on it (5 folds x 2 variants x 2 models). Tables 10, 11 "
            "and 16 and all figures are diagnostic only. The test set is read by evaluate and report "
            "only and is never used for model selection."
        ),
    }
    write_json(paths.metadata_path, metadata)

    timings = upsert_timings_table(
        paths.table(TABLE_TIMINGS),
        "report",
        [
            ("oof_refits_seconds", oof_seconds),
            ("test_predict_seconds", test_seconds),
            ("figures_seconds", figures_seconds),
            ("total_seconds", elapsed),
        ],
    )
    log_table(logger, timings, title="Timings:")

    outputs = [
        relative_display(oof_path, paths.project_root),
        relative_display(test_path, paths.project_root),
        relative_display(error_by_slice_path, paths.project_root),
        relative_display(coefficients_path, paths.project_root),
        relative_display(residual_summary_path, paths.project_root),
        relative_display(paths.metadata_path, paths.project_root),
    ] + [relative_display(figure_path, paths.project_root) for figure_path in figure_paths]
    append_run_manifest(paths.run_manifest_path, {
        "command": "report",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "oof_rows": int(len(oof_table)),
        },
        "settings": {"deployed_variant": deployed_variant},
        "fit_times_seconds": {"oof_refits_seconds": oof_seconds},
        "predict_seconds": test_seconds,
        "duration_seconds": elapsed,
        "outputs": outputs,
    })
    return {
        "oof_predictions_path": oof_path,
        "test_predictions_path": test_path,
        "error_by_slice_path": error_by_slice_path,
        "coefficients_path": coefficients_path,
        "test_residual_summary_path": residual_summary_path,
        "figure_paths": figure_paths,
    }


# ---------------------------------------------------------------------------
# Publish command
# ---------------------------------------------------------------------------


def run_publish(paths: RidgePaths, logger: Optional[logging.Logger] = None) -> dict[str, Any]:
    """Copy tables/*.csv and figures/*.png into docs/regression/ridge/results/."""
    logger = logger or get_logger()
    ensure_output_dirs(paths)
    started = time.perf_counter()

    tables = sorted(paths.tables_dir.glob("*.csv")) if paths.tables_dir.is_dir() else []
    figures = sorted(paths.figures_dir.glob("*.png")) if paths.figures_dir.is_dir() else []
    if not tables and not figures:
        raise FileNotFoundError(
            "No tables or figures found to publish. Run the pipeline (check, baseline, tune, "
            "evaluate, report) before 'publish'."
        )

    paths.docs_results_tables_dir.mkdir(parents=True, exist_ok=True)
    paths.docs_results_figures_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for source in tables:
        target = paths.docs_results_tables_dir / source.name
        shutil.copy2(source, target)
        rows.append({
            "kind": "table",
            "source": relative_display(source, paths.project_root),
            "target": relative_display(target, paths.project_root),
        })
    for source in figures:
        target = paths.docs_results_figures_dir / source.name
        shutil.copy2(source, target)
        rows.append({
            "kind": "figure",
            "source": relative_display(source, paths.project_root),
            "target": relative_display(target, paths.project_root),
        })

    published = pd.DataFrame(rows, columns=["kind", "source", "target"])
    log_table(logger, published, title="Published files (prediction files are not copied):")
    if not figures:
        logger.warning(
            "No PNG figures found. Run 'python -m src.regression.ridge report' before "
            "'publish' to copy figures."
        )

    elapsed = time.perf_counter() - started
    timings = upsert_timings_table(
        paths.table(TABLE_TIMINGS),
        "publish",
        [("publish_seconds", elapsed)],
    )
    log_table(logger, timings, title="Timings:")
    append_run_manifest(paths.run_manifest_path, {
        "command": "publish",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {"tables": len(tables), "figures": len(figures)},
        "fit_times_seconds": {},
        "duration_seconds": elapsed,
        "outputs": [row["target"] for row in rows],
    })
    return {
        "tables": [
            relative_display(paths.docs_results_tables_dir / source.name, paths.project_root)
            for source in tables
        ],
        "figures": [
            relative_display(paths.docs_results_figures_dir / source.name, paths.project_root)
            for source in figures
        ],
    }