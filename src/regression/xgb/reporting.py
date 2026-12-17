"""Out-of-fold predictions, diagnostics, figures, publishing and the full pipeline."""

from __future__ import annotations

import logging
import math
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from .config import (
    FIGURE_ACTUAL_VS_PREDICTED_OOF,
    FIGURE_ACTUAL_VS_PREDICTED_TEST,
    FIGURE_BASELINE_VS_TUNED,
    FIGURE_DPI,
    FIGURE_ERROR_BY_MONTH,
    FIGURE_FEATURE_IMPORTANCE,
    FIGURE_RESIDUAL_HISTOGRAM,
    FIGURE_RESIDUAL_VS_PREDICTED,
    FIGURE_SEARCH_LEARNING_RATE,
    FIGURE_SEARCH_MAX_DEPTH,
    GROUP_COLUMN,
    LARGE_ERROR_THRESHOLDS,
    MODEL_FEATURES,
    N_ADR_BANDS,
    N_ITER_DEFAULT,
    N_SPLITS,
    PREDICTIONS_OOF,
    PREDICTIONS_TEST,
    TABLE_CV_COMPARISON,
    TABLE_ERROR_BY_SLICE,
    TABLE_FEATURE_IMPORTANCE,
    TABLE_SEARCH_RESULTS,
    TABLE_TEST_RESIDUAL_SUMMARY,
    TABLE_TIMINGS,
    TARGET_COLUMN,
    XgbPaths,
    ensure_output_dirs,
)
from .data import (
    load_preprocessor_template,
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
)
from .training import (
    build_pipeline,
    build_test_predictions_frame,
    load_metadata,
    make_baseline_model,
    run_baseline,
    run_check,
    run_evaluate,
    run_tune,
    save_metadata,
)

CV_TITLE_PREFIX = "CV (5 group folds, validation):"
TEST_TITLE_PREFIX = "TEST (diagnostic, not used for selection):"
FULL_TRAIN_TITLE_PREFIX = "FULL-TRAIN MODEL:"

FIGURE_CV_TRAIN_VS_VALIDATION = "10_cv_train_vs_validation.png"
FIGURE_CV_METRICS_BASELINE_VS_TUNED = "11_cv_metrics_baseline_vs_tuned.png"
FIGURE_SEARCH_RANKED_CANDIDATES = "12_search_ranked_candidates.png"
FIGURE_TEST_RESIDUAL_HISTOGRAM = "13_test_residual_histogram.png"


def _to_int_or_none(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def read_search_status(paths: XgbPaths) -> tuple[Optional[bool], Optional[int]]:
    """Read whether the recorded tuning run was the full search.

    Returns (search_is_full, n_iter). Missing or old metadata is handled without
    crashing: the flag is derived from the recorded n_iter, the last tune entry
    in run_manifest.json, or the row count of 06_search_results.csv. If nothing
    is known, returns (None, None).
    """
    n_iter: Optional[int] = None
    flag: Optional[bool] = None

    metadata = load_metadata(paths.metadata_path)
    if metadata:
        tuning = metadata.get("tuning") if isinstance(metadata.get("tuning"), dict) else {}
        n_iter = _to_int_or_none(tuning.get("n_iter", metadata.get("n_iter")))
        raw_flag = tuning.get("search_is_full", metadata.get("search_is_full"))
        if isinstance(raw_flag, bool):
            flag = raw_flag

    if n_iter is None or flag is None:
        manifest = read_json(paths.run_manifest_path, default=None)
        if isinstance(manifest, dict) and isinstance(manifest.get("runs"), list):
            for entry in reversed(manifest["runs"]):
                if not isinstance(entry, dict) or entry.get("command") != "tune":
                    continue
                settings = entry.get("settings") if isinstance(entry.get("settings"), dict) else {}
                if n_iter is None:
                    n_iter = _to_int_or_none(entry.get("n_iter", settings.get("n_iter")))
                if flag is None:
                    raw_flag = entry.get("search_is_full", settings.get("search_is_full"))
                    if isinstance(raw_flag, bool):
                        flag = raw_flag
                break

    search_path = paths.table(TABLE_SEARCH_RESULTS)
    row_count: Optional[int] = None
    if search_path.is_file():
        try:
            row_count = int(len(pd.read_csv(search_path)))
        except Exception:
            row_count = None

    if n_iter is None and row_count is not None:
        n_iter = row_count
    if flag is None:
        if n_iter is not None:
            flag = int(n_iter) == N_ITER_DEFAULT
        elif row_count is not None:
            flag = row_count == N_ITER_DEFAULT
    if flag is None and n_iter is None:
        return None, None
    if n_iter is None and flag is True:
        n_iter = N_ITER_DEFAULT
    if flag is not None and n_iter is not None:
        flag = int(n_iter) == N_ITER_DEFAULT
    return flag, n_iter


def _search_guard(
    command: str,
    paths: XgbPaths,
    allow_partial_search: bool,
    logger: logging.Logger,
) -> tuple[str, Optional[bool], Optional[int]]:
    status, n_iter = read_search_status(paths)
    if status is False:
        recorded = f"n_iter={n_iter}" if n_iter is not None else "n_iter unknown"
        if not allow_partial_search:
            raise RuntimeError(
                f"{command} stopped: metadata records a partial search ({recorded}; "
                f"the full search uses n_iter={N_ITER_DEFAULT}). "
                "Run 'python -m src.regression.xgb tune' (full search) first, or pass "
                "--allow-partial-search to continue with diagnostic output only."
            )
        logger.warning(
            f"PARTIAL SEARCH: {command} continues with --allow-partial-search "
            f"({recorded} of {N_ITER_DEFAULT})."
        )
        return f" [PARTIAL SEARCH: {recorded} of {N_ITER_DEFAULT}]", status, n_iter
    return "", status, n_iter


def _require_columns(table: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")


def make_tuned_model_from_best_params(best_params: Mapping[str, Any]) -> XGBRegressor:
    """Build a fresh tuned XGBRegressor from metadata best params (model__ prefix allowed)."""
    if not best_params:
        raise ValueError("best_params is empty. Run 'python -m src.regression.xgb tune' first.")
    params: dict[str, Any] = make_baseline_model().get_params()
    for key, value in best_params.items():
        name = key[len("model__"):] if str(key).startswith("model__") else str(key)
        params[name] = value
    return XGBRegressor(**params)


def compute_oof_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    template: ColumnTransformer,
    best_params: Mapping[str, Any],
    logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """Out-of-fold baseline and tuned predictions with the shared GroupKFold folds.

    Returns one row per train row (original order) with columns:
    fold, adr_actual, pred_baseline, pred_tuned.
    Each row is predicted by models fitted on the other folds only.
    """
    active_logger = logger or get_logger()
    cv = make_group_kfold()
    splits = list(cv.split(X, y, groups=groups))
    n_rows = len(X)
    fold_numbers = np.zeros(n_rows, dtype=int)
    pred_baseline = np.full(n_rows, np.nan, dtype=float)
    pred_tuned = np.full(n_rows, np.nan, dtype=float)
    for fold_number, (train_idx, val_idx) in enumerate(splits, start=1):
        start = time.perf_counter()
        X_fold_train = X.iloc[train_idx]
        y_fold_train = y.iloc[train_idx]
        X_fold_val = X.iloc[val_idx]

        baseline_pipeline = build_pipeline(template, make_baseline_model())
        baseline_pipeline.fit(X_fold_train, y_fold_train)
        pred_baseline[val_idx] = np.asarray(baseline_pipeline.predict(X_fold_val), dtype=float)

        tuned_pipeline = build_pipeline(template, make_tuned_model_from_best_params(best_params))
        tuned_pipeline.fit(X_fold_train, y_fold_train)
        pred_tuned[val_idx] = np.asarray(tuned_pipeline.predict(X_fold_val), dtype=float)
        fold_numbers[val_idx] = fold_number
        active_logger.info(
            f"OOF fold {fold_number}/{len(splits)}: train={len(train_idx)} rows, "
            f"val={len(val_idx)} rows, {time.perf_counter() - start:.2f} s"
        )
    if np.isnan(pred_baseline).any() or np.isnan(pred_tuned).any() or (fold_numbers == 0).any():
        raise RuntimeError("Out-of-fold predictions are incomplete; check the GroupKFold splits.")
    return pd.DataFrame({
        "fold": fold_numbers,
        "adr_actual": np.asarray(y, dtype=float),
        "pred_baseline": pred_baseline,
        "pred_tuned": pred_tuned,
    })


def build_oof_predictions_table(oof: pd.DataFrame, dup_group: pd.Series) -> pd.DataFrame:
    """Add row_id, group and error columns to the out-of-fold prediction rows."""
    if len(oof) != len(dup_group):
        raise ValueError("oof and dup_group must have the same number of rows.")
    actual = oof["adr_actual"].astype(float).to_numpy()
    baseline = oof["pred_baseline"].astype(float).to_numpy()
    tuned = oof["pred_tuned"].astype(float).to_numpy()
    return pd.DataFrame({
        "row_id": np.arange(1, len(oof) + 1),
        "fold": oof["fold"].astype(int).to_numpy(),
        "dup_group": pd.Series(dup_group).to_numpy(),
        "adr_actual": actual,
        "pred_baseline": baseline,
        "pred_tuned": tuned,
        "error_baseline": baseline - actual,
        "error_tuned": tuned - actual,
        "abs_error_baseline": np.abs(baseline - actual),
        "abs_error_tuned": np.abs(tuned - actual),
    })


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


def build_error_by_slice_table(oof: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """MAE, RMSE and bias (pred - actual) of tuned OOF predictions by slice.

    Diagnostic only: this table is never used to choose or tune a model.
    """
    if len(oof) != len(train):
        raise ValueError("oof and train must have the same number of rows.")
    frame = pd.DataFrame({
        "adr_actual": oof["adr_actual"].astype(float).to_numpy(),
        "pred_tuned": oof["pred_tuned"].astype(float).to_numpy(),
        "arrival_month": train["arrival_month"].astype(str).to_numpy(),
        "market_segment": train["MarketSegment"].astype(str).to_numpy(),
        "arrival_year": train["ArrivalDateYear"].astype(str).to_numpy(),
    })
    rows: list[dict[str, Any]] = []

    def add(dimension: str, label: str, mask: pd.Series) -> None:
        if int(mask.sum()) == 0:
            return
        actual = frame.loc[mask, "adr_actual"].to_numpy()
        predicted = frame.loc[mask, "pred_tuned"].to_numpy()
        rows.append({"dimension": dimension, "slice": str(label), **_slice_stats(actual, predicted)})

    months = pd.unique(frame["arrival_month"])
    for value in sorted(months, key=lambda v: (0, int(v)) if str(v).isdigit() else (1, str(v))):
        add("arrival_month", str(value), frame["arrival_month"] == value)
    for value in sorted(pd.unique(frame["market_segment"])):
        add("market_segment", str(value), frame["market_segment"] == value)
    years = pd.unique(frame["arrival_year"])
    for value in sorted(years, key=lambda v: (0, int(v)) if str(v).isdigit() else (1, str(v))):
        add("arrival_year", str(value), frame["arrival_year"] == value)
    bands = pd.qcut(frame["adr_actual"], q=N_ADR_BANDS, duplicates="drop")
    band_codes = bands.cat.codes
    for code, category in enumerate(bands.cat.categories):
        add("adr_band", str(category), band_codes == code)
    return pd.DataFrame(rows, columns=["dimension", "slice", "n_rows", "mae", "rmse", "bias"])


def build_test_residual_summary(test_predictions: pd.DataFrame) -> pd.DataFrame:
    """Per-model test residual summary and large-error counts (diagnostic only).

    Errors are predicted - actual. Counts and shares use strict "> threshold".
    """
    _require_columns(
        test_predictions,
        ["error_baseline", "error_tuned"],
        "test predictions table",
    )
    rows: list[dict[str, Any]] = []
    for model_name, column in (("baseline", "error_baseline"), ("tuned", "error_tuned")):
        errors = pd.to_numeric(test_predictions[column], errors="coerce").to_numpy(dtype=float)
        if errors.size == 0:
            raise ValueError("test predictions table must not be empty.")
        if not np.isfinite(errors).all():
            raise ValueError(f"Column {column!r} contains missing or non-finite values.")
        absolute = np.abs(errors)
        row: dict[str, Any] = {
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
            label = str(int(threshold)) if float(threshold).is_integer() else str(threshold)
            mask = absolute > float(threshold)
            row[f"n_abs_error_gt_{label}"] = int(mask.sum())
            row[f"share_abs_error_gt_{label}"] = float(mask.mean())
        rows.append(row)
    return pd.DataFrame(rows, columns=list(rows[0].keys()))


def map_encoded_to_original(preprocessor: ColumnTransformer, encoded_names: Sequence[str]) -> list[str]:
    """Map each preprocessor output column to its original model input name."""
    mapping: list[str] = []
    position = 0
    for _, transformer, columns in preprocessor.transformers_:
        if columns is None:
            continue
        if isinstance(transformer, str) and transformer == "drop":
            continue
        cols = [columns] if isinstance(columns, str) else list(columns)
        if len(cols) == 0:
            continue
        if transformer is None or (isinstance(transformer, str) and transformer == "passthrough"):
            transformer_names = [str(col) for col in cols]
            mapping.extend(str(col) for col in cols)
        else:
            if not hasattr(transformer, "get_feature_names_out"):
                raise ValueError(
                    f"Transformer {type(transformer).__name__} does not support get_feature_names_out; "
                    "cannot map encoded importance back to original features."
                )
            transformer_names = [str(name) for name in transformer.get_feature_names_out(cols)]
            sorted_cols = sorted((str(col) for col in cols), key=len, reverse=True)
            for output_name in transformer_names:
                match = next(
                    (col for col in sorted_cols if output_name == col or output_name.startswith(col + "_")),
                    None,
                )
                if match is None:
                    raise ValueError(f"Cannot map encoded feature {output_name!r} back to an original feature.")
                mapping.append(match)
        position += len(transformer_names)
    if position != len(encoded_names):
        raise ValueError(
            f"Encoded names ({len(encoded_names)}) do not match the preprocessor output count ({position})."
        )
    unknown = sorted({name for name in mapping if name not in MODEL_FEATURES})
    if unknown:
        raise ValueError(f"Encoded columns map to features outside MODEL_FEATURES: {unknown}")
    return mapping


def _extract_encoded_gain(pipeline: Pipeline) -> tuple[list[str], np.ndarray]:
    """Read raw gain importance per encoded column of a fitted tuned pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    encoded_names = [str(name) for name in preprocessor.get_feature_names_out()]
    booster = model.get_booster()
    score = booster.get_score(importance_type="gain")
    if not score:
        raise ValueError("The tuned model has no gain importance values (the model may have no splits).")
    gains = np.zeros(len(encoded_names), dtype=float)

    def add_fallback_keys() -> None:
        for key, value in score.items():
            text = str(key)
            if text.startswith("f") and text[1:].isdigit():
                index = int(text[1:])
                if 0 <= index < len(encoded_names):
                    gains[index] += float(value)
            elif text in encoded_names:
                gains[encoded_names.index(text)] += float(value)
            else:
                raise ValueError(f"Cannot map booster feature {text!r} to an encoded preprocessor column.")

    names = booster.feature_names
    if names is not None and len(names) == len(encoded_names):
        for index, name in enumerate(names):
            gains[index] = float(score.get(str(name), 0.0))
        if gains.sum() == 0:
            add_fallback_keys()
    else:
        add_fallback_keys()
    if gains.sum() <= 0:
        raise ValueError("Gain importance sums to zero; cannot build the importance table.")
    return encoded_names, gains


def build_feature_importance_table(
    encoded_names: Sequence[str],
    original_names: Sequence[str],
    gains: Sequence[float],
) -> pd.DataFrame:
    """Aggregated (19 original features) and encoded-column gain importance rows."""
    if not (len(encoded_names) == len(original_names) == len(gains)):
        raise ValueError("encoded_names, original_names and gains must have the same length.")
    gain_array = np.asarray(gains, dtype=float)
    if (gain_array < 0).any():
        raise ValueError("Gain values must not be negative.")
    total_gain = float(gain_array.sum())
    rows: list[dict[str, Any]] = []

    aggregated: dict[str, float] = {name: 0.0 for name in MODEL_FEATURES}
    for original_name, gain in zip(original_names, gain_array):
        name = str(original_name)
        if name not in aggregated:
            raise ValueError(f"Unknown original feature {name!r}.")
        aggregated[name] += float(gain)
    for rank, (name, gain) in enumerate(
        sorted(aggregated.items(), key=lambda item: -item[1]), start=1
    ):
        rows.append({
            "level": "aggregated",
            "rank": rank,
            "feature": name,
            "original_feature": name,
            "gain": float(gain),
            "importance_share": float(gain) / total_gain if total_gain > 0 else 0.0,
        })

    order = sorted(range(len(encoded_names)), key=lambda i: (-float(gain_array[i]), i))
    for rank, index in enumerate(order, start=1):
        gain = float(gain_array[index])
        rows.append({
            "level": "encoded",
            "rank": rank,
            "feature": str(encoded_names[index]),
            "original_feature": str(original_names[index]),
            "gain": gain,
            "importance_share": gain / total_gain if total_gain > 0 else 0.0,
        })
    return pd.DataFrame(
        rows,
        columns=["level", "rank", "feature", "original_feature", "gain", "importance_share"],
    )


def build_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """Gain importance of the fitted tuned pipeline, aggregated back to MODEL_FEATURES."""
    preprocessor = pipeline.named_steps["preprocessor"]
    encoded_names, gains = _extract_encoded_gain(pipeline)
    original_names = map_encoded_to_original(preprocessor, encoded_names)
    return build_feature_importance_table(encoded_names, original_names, gains)


def _as_float_array(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=float).ravel()


def _save_figure(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_actual_vs_predicted(actual: Any, predicted: Any, path: Path, title: str) -> Path:
    actual_array = _as_float_array(actual)
    predicted_array = _as_float_array(predicted)
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.scatter(actual_array, predicted_array, s=7, alpha=0.35, edgecolors="none", color="#4c72b0")
    low = float(min(actual_array.min(), predicted_array.min()))
    high = float(max(actual_array.max(), predicted_array.max()))
    ax.plot([low, high], [low, high], color="black", linewidth=1.0, label="Perfect prediction (y = x)")
    ax.set_title(title)
    ax.set_xlabel("Actual ADR (price units)")
    ax.set_ylabel("Predicted ADR (price units)")
    ax.legend(loc="upper left")
    return _save_figure(fig, path)


def plot_residual_histogram(residuals: Any, path: Path, title: str) -> Path:
    residual_array = _as_float_array(residuals)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.hist(residual_array, bins=60, color="#4c72b0", edgecolor="white")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, label="Zero error")
    ax.set_title(title)
    ax.set_xlabel("Residual = predicted - actual ADR (price units)")
    ax.set_ylabel("Number of bookings")
    ax.legend()
    return _save_figure(fig, path)


def plot_residual_vs_predicted(predicted: Any, residuals: Any, path: Path, title: str) -> Path:
    predicted_array = _as_float_array(predicted)
    residual_array = _as_float_array(residuals)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.scatter(predicted_array, residual_array, s=7, alpha=0.35, edgecolors="none", color="#4c72b0")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title(title)
    ax.set_xlabel("Predicted ADR (price units)")
    ax.set_ylabel("Residual = predicted - actual (price units)")
    return _save_figure(fig, path)


def plot_error_by_month(slice_table: pd.DataFrame, path: Path, title: str) -> Path:
    months = slice_table.loc[slice_table["dimension"] == "arrival_month"].copy()
    months["month_number"] = pd.to_numeric(months["slice"], errors="coerce")
    months = months.sort_values("month_number", kind="mergesort")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(months["slice"].astype(str), months["mae"].astype(float), color="#4c72b0")
    ax.set_title(title)
    ax.set_xlabel("Arrival month (1 = January ... 12 = December)")
    ax.set_ylabel("Out-of-fold MAE (price units)")
    return _save_figure(fig, path)


def plot_baseline_vs_tuned_bars(
    baseline_metrics: Mapping[str, float],
    tuned_metrics: Mapping[str, float],
    path: Path,
    title: Optional[str] = None,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.5))
    positions = np.arange(2)
    width = 0.35
    baseline_errors = [float(baseline_metrics["mae"]), float(baseline_metrics["rmse"])]
    tuned_errors = [float(tuned_metrics["mae"]), float(tuned_metrics["rmse"])]
    axes[0].bar(positions - width / 2, baseline_errors, width, label="Baseline", color="#4c72b0")
    axes[0].bar(positions + width / 2, tuned_errors, width, label="Tuned", color="#dd8452")
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(["MAE", "RMSE"])
    axes[0].set_ylabel("Error (price units)")
    axes[0].legend()
    axes[1].bar(
        ["Baseline", "Tuned"],
        [float(baseline_metrics["r2"]), float(tuned_metrics["r2"])],
        color=["#4c72b0", "#dd8452"],
    )
    axes[1].set_ylabel("R2 (unitless)")
    fig.suptitle(title or f"{TEST_TITLE_PREFIX} baseline vs tuned model on the test set")
    return _save_figure(fig, path)


def plot_search_scatter(
    results_table: pd.DataFrame,
    x_column: str,
    x_label: str,
    path: Path,
    title: str,
) -> Path:
    data = pd.DataFrame({
        "x": pd.to_numeric(results_table[x_column], errors="coerce"),
        "val_rmse": pd.to_numeric(results_table["val_rmse"], errors="coerce"),
    }).dropna()
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.scatter(data["x"], data["val_rmse"], s=30, alpha=0.7, color="#4c72b0", label="Sampled configuration")
    if len(data) > 0:
        best = data.sort_values("val_rmse", kind="mergesort").iloc[0]
        ax.scatter([best["x"]], [best["val_rmse"]], s=120, marker="*", color="#c44e52", label="Best configuration")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Validation RMSE (price units)")
    ax.legend()
    return _save_figure(fig, path)


def plot_feature_importance(
    importance_table: pd.DataFrame,
    path: Path,
    title: Optional[str] = None,
) -> Path:
    aggregated = (
        importance_table.loc[importance_table["level"] == "aggregated"]
        .sort_values("gain", ascending=True, kind="mergesort")
    )
    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    ax.barh(aggregated["feature"].astype(str), aggregated["gain"].astype(float), color="#4c72b0")
    ax.set_title(title or f"{FULL_TRAIN_TITLE_PREFIX} tuned model gain importance aggregated to original features")
    ax.set_xlabel("Total gain (sum of encoded-column gain, unitless)")
    ax.set_ylabel("Original feature")
    return _save_figure(fig, path)


def plot_cv_train_vs_validation(cv_table: pd.DataFrame, path: Path, title: str) -> Path:
    """Train vs validation mean RMSE bars per model with std error bars and gap notes."""
    _require_columns(
        cv_table,
        [
            "model",
            "train_rmse_mean",
            "train_rmse_std",
            "val_rmse_mean",
            "val_rmse_std",
            "gap_rmse",
        ],
        "CV comparison table",
    )
    indexed = cv_table.assign(model=cv_table["model"].astype(str)).set_index("model")
    models = [model for model in ("baseline", "tuned") if model in indexed.index]
    if len(models) != 2:
        raise ValueError("CV comparison table must have baseline and tuned rows.")
    train_values = [float(indexed.loc[model, "train_rmse_mean"]) for model in models]
    train_std = [float(indexed.loc[model, "train_rmse_std"]) for model in models]
    val_values = [float(indexed.loc[model, "val_rmse_mean"]) for model in models]
    val_std = [float(indexed.loc[model, "val_rmse_std"]) for model in models]
    gaps = [float(indexed.loc[model, "gap_rmse"]) for model in models]

    positions = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.bar(
        positions - width / 2,
        train_values,
        width,
        yerr=train_std,
        capsize=4,
        label="Train RMSE (mean +/- std)",
        color="#4c72b0",
    )
    ax.bar(
        positions + width / 2,
        val_values,
        width,
        yerr=val_std,
        capsize=4,
        label="Validation RMSE (mean +/- std)",
        color="#dd8452",
    )
    for position, train_value, val_value, train_sd, val_sd, gap in zip(
        positions, train_values, val_values, train_std, val_std, gaps
    ):
        top = max(train_value + train_sd, val_value + val_sd)
        ax.annotate(
            f"gap (val - train) = {gap:.4f}",
            xy=(float(position), float(top)),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels([model.capitalize() for model in models])
    ax.set_ylabel("RMSE (price units)")
    ax.set_title(title)
    ax.margins(y=0.15)
    ax.legend()
    return _save_figure(fig, path)


def plot_cv_metrics_baseline_vs_tuned(cv_table: pd.DataFrame, path: Path, title: str) -> Path:
    """Three validation panels (MAE, RMSE, R2) with fold mean +/- std per model."""
    metrics = (
        ("mae", "Validation MAE (price units)"),
        ("rmse", "Validation RMSE (price units)"),
        ("r2", "Validation R2 (unitless)"),
    )
    required = ["model"]
    for metric, _ in metrics:
        required.extend([f"val_{metric}_mean", f"val_{metric}_std"])
    _require_columns(cv_table, required, "CV comparison table")
    indexed = cv_table.assign(model=cv_table["model"].astype(str)).set_index("model")
    models = [model for model in ("baseline", "tuned") if model in indexed.index]
    if len(models) != 2:
        raise ValueError("CV comparison table must have baseline and tuned rows.")

    positions = np.arange(len(models))
    colors = ["#4c72b0", "#dd8452"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2))
    for ax, (metric, y_label) in zip(axes, metrics):
        means = [float(indexed.loc[model, f"val_{metric}_mean"]) for model in models]
        stds = [float(indexed.loc[model, f"val_{metric}_std"]) for model in models]
        ax.bar(positions, means, width=0.6, yerr=stds, capsize=4, color=colors[: len(models)])
        ax.set_xticks(positions)
        ax.set_xticklabels([model.capitalize() for model in models])
        ax.set_ylabel(y_label)
    fig.suptitle(title)
    return _save_figure(fig, path)


def plot_search_ranked_candidates(
    search_table: pd.DataFrame,
    baseline_val_rmse: float,
    path: Path,
    title: str,
) -> Path:
    """All searched candidates ranked by validation RMSE, with std error bars."""
    _require_columns(search_table, ["val_rmse", "val_rmse_std"], "search results table")
    data = pd.DataFrame({
        "val_rmse": pd.to_numeric(search_table["val_rmse"], errors="coerce"),
        "val_rmse_std": pd.to_numeric(search_table["val_rmse_std"], errors="coerce"),
    }).dropna(subset=["val_rmse"])
    if len(data) == 0:
        raise ValueError("Search results table has no validation RMSE values.")
    data = data.sort_values("val_rmse", kind="mergesort").reset_index(drop=True)
    std_values = data["val_rmse_std"].fillna(0.0).to_numpy(dtype=float)
    positions = np.arange(1, len(data) + 1)

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.errorbar(
        positions,
        data["val_rmse"].to_numpy(dtype=float),
        yerr=std_values,
        fmt="o",
        markersize=5,
        capsize=2,
        color="#4c72b0",
        label="Sampled configuration (mean +/- std)",
    )
    ax.errorbar(
        [1],
        [float(data.loc[0, "val_rmse"])],
        yerr=[float(std_values[0])],
        fmt="*",
        markersize=14,
        capsize=3,
        color="#c44e52",
        label="Best configuration",
    )
    ax.axhline(
        float(baseline_val_rmse),
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="Baseline validation RMSE",
    )
    ax.set_xlabel("Candidate rank (1 = best validation RMSE)")
    ax.set_ylabel("Validation RMSE (price units)")
    ax.set_title(f"{title} (n = {len(data)} candidates)")
    ax.legend()
    return _save_figure(fig, path)


def plot_test_residual_histogram(test_predictions: pd.DataFrame, path: Path, title: str) -> Path:
    """Overlaid test residual histograms (baseline and tuned) with zero and mean lines."""
    _require_columns(
        test_predictions,
        ["error_baseline", "error_tuned"],
        "test predictions table",
    )
    baseline_errors = pd.to_numeric(test_predictions["error_baseline"], errors="coerce").to_numpy(dtype=float)
    tuned_errors = pd.to_numeric(test_predictions["error_tuned"], errors="coerce").to_numpy(dtype=float)
    if baseline_errors.size == 0 or tuned_errors.size == 0:
        raise ValueError("test predictions table must not be empty.")
    if not (np.isfinite(baseline_errors).all() and np.isfinite(tuned_errors).all()):
        raise ValueError("test prediction residuals contain missing or non-finite values.")
    baseline_mean = float(np.mean(baseline_errors))
    tuned_mean = float(np.mean(tuned_errors))

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.hist(
        [baseline_errors, tuned_errors],
        bins=60,
        label=["Baseline residuals", "Tuned residuals"],
        color=["#4c72b0", "#dd8452"],
        alpha=0.55,
        edgecolor="white",
    )
    ax.axvline(0.0, color="black", linestyle=":", linewidth=1.2, label="Zero error")
    ax.axvline(baseline_mean, color="#4c72b0", linestyle="--", linewidth=1.2, label=f"Baseline mean = {baseline_mean:.3f}")
    ax.axvline(tuned_mean, color="#dd8452", linestyle="--", linewidth=1.2, label=f"Tuned mean = {tuned_mean:.3f}")
    ax.set_title(title)
    ax.set_xlabel("Residual = predicted - actual ADR (price units)")
    ax.set_ylabel("Number of bookings")
    ax.legend()
    return _save_figure(fig, path)


def run_report(
    paths: XgbPaths,
    logger: Optional[logging.Logger] = None,
    allow_partial_search: bool = False,
) -> dict[str, Any]:
    """Regenerate OOF/test predictions, diagnostic tables and figures from saved artifacts.

    Reads the tuned pipeline and best params from metadata.json. OOF predictions use
    five cheap refits per model on the shared GroupKFold folds. Test targets are read
    here and in evaluate only; the test set is not used for any decision.
    """
    logger = logger or get_logger()
    ensure_output_dirs(paths)
    title_suffix, search_is_full, search_n_iter = _search_guard(
        "report", paths, allow_partial_search, logger
    )
    if not paths.baseline_pipeline_path.is_file():
        raise FileNotFoundError("Baseline pipeline is missing. Run 'python -m src.regression.xgb baseline' first.")
    if not paths.tuned_pipeline_path.is_file():
        raise FileNotFoundError("Tuned pipeline is missing. Run 'python -m src.regression.xgb tune' first.")
    metadata = load_metadata(paths.metadata_path)
    tuning = metadata.get("tuning")
    best_params = tuning.get("best_params") if isinstance(tuning, dict) else None
    if not isinstance(best_params, dict) or not best_params:
        raise FileNotFoundError(
            "Best params are missing from metadata.json. Run 'python -m src.regression.xgb tune' first."
        )
    search_results_path = paths.table(TABLE_SEARCH_RESULTS)
    if not search_results_path.is_file():
        raise FileNotFoundError("Search results table is missing. Run 'python -m src.regression.xgb tune' first.")
    cv_comparison_path = paths.table(TABLE_CV_COMPARISON)
    if not cv_comparison_path.is_file():
        raise FileNotFoundError("CV comparison table is missing. Run 'python -m src.regression.xgb tune' first.")

    started = time.perf_counter()
    train = load_train_raw(paths)
    test = load_test_raw(paths)  # Test targets: read here and in evaluate only.
    template = load_preprocessor_template(paths, logger)
    baseline_pipeline = joblib.load(paths.baseline_pipeline_path)
    tuned_pipeline = joblib.load(paths.tuned_pipeline_path)
    X_train, y_train = split_features_target(train)
    groups = train[GROUP_COLUMN]

    logger.info(
        f"Computing out-of-fold predictions with GroupKFold({N_SPLITS}): "
        "baseline and tuned refit on each fold train part..."
    )
    oof_start = time.perf_counter()
    oof_raw = compute_oof_predictions(X_train, y_train, groups, template, best_params, logger=logger)
    oof_table = build_oof_predictions_table(oof_raw, train[GROUP_COLUMN])
    oof_seconds = time.perf_counter() - oof_start
    oof_path = paths.prediction_file(PREDICTIONS_OOF)
    write_table(oof_table, oof_path)
    logger.info(f"OOF predictions written: {relative_display(oof_path, paths.project_root)} ({len(oof_table)} rows)")

    X_test = test.loc[:, list(MODEL_FEATURES)].copy()
    y_test = test.loc[:, TARGET_COLUMN].astype(float).to_numpy()
    test_start = time.perf_counter()
    baseline_test_pred = np.asarray(baseline_pipeline.predict(X_test), dtype=float)
    tuned_test_pred = np.asarray(tuned_pipeline.predict(X_test), dtype=float)
    test_predict_seconds = time.perf_counter() - test_start
    test_predictions = build_test_predictions_frame(X_test, y_test, baseline_test_pred, tuned_test_pred)
    test_path = paths.prediction_file(PREDICTIONS_TEST)
    write_table(test_predictions, test_path)
    logger.info(
        f"Test predictions written: {relative_display(test_path, paths.project_root)} ({len(test_predictions)} rows)"
    )
    baseline_metrics = compute_metrics(y_test, baseline_test_pred)
    tuned_metrics = compute_metrics(y_test, tuned_test_pred)
    logger.info(
        "Test metrics recomputed from saved pipelines: "
        f"baseline MAE={baseline_metrics['mae']:.4f} RMSE={baseline_metrics['rmse']:.4f} "
        f"R2={baseline_metrics['r2']:.4f} | tuned MAE={tuned_metrics['mae']:.4f} "
        f"RMSE={tuned_metrics['rmse']:.4f} R2={tuned_metrics['r2']:.4f}"
    )

    saved_test_predictions = pd.read_csv(test_path)
    residual_summary = build_test_residual_summary(saved_test_predictions)
    residual_summary_path = paths.table(TABLE_TEST_RESIDUAL_SUMMARY)
    write_table(residual_summary, residual_summary_path)
    log_table(
        logger,
        residual_summary,
        title="Test residual summary (diagnostic only; error = predicted - actual):",
    )

    error_slice_table = build_error_by_slice_table(oof_table, train)
    error_slice_path = paths.table(TABLE_ERROR_BY_SLICE)
    write_table(error_slice_table, error_slice_path)
    log_table(
        logger,
        error_slice_table,
        title="Out-of-fold error by slice (tuned model; diagnostic only, never used for tuning):",
    )

    importance_table = build_feature_importance(tuned_pipeline)
    importance_path = paths.table(TABLE_FEATURE_IMPORTANCE)
    write_table(importance_table, importance_path)
    aggregated_importance = importance_table.loc[importance_table["level"] == "aggregated"]
    log_table(
        logger,
        aggregated_importance.loc[:, ["rank", "feature", "gain", "importance_share"]],
        title="Tuned model gain importance aggregated to the 19 original features:",
    )

    search_results = pd.read_csv(search_results_path)
    cv_comparison = pd.read_csv(cv_comparison_path)
    baseline_rows = cv_comparison.loc[
        cv_comparison["model"].astype(str) == "baseline", "val_rmse_mean"
    ]
    if len(baseline_rows) == 0:
        raise ValueError("CV comparison table has no baseline row; cannot draw the baseline line.")
    baseline_val_rmse = float(baseline_rows.iloc[0])

    figures_start = time.perf_counter()
    actual_oof = oof_table["adr_actual"].to_numpy(dtype=float)
    pred_oof = oof_table["pred_tuned"].to_numpy(dtype=float)
    residual_oof = pred_oof - actual_oof
    figure_paths = [
        plot_actual_vs_predicted(
            actual_oof,
            pred_oof,
            paths.figure(FIGURE_ACTUAL_VS_PREDICTED_OOF),
            f"{CV_TITLE_PREFIX} out-of-fold actual vs predicted ADR (tuned model){title_suffix}",
        ),
        plot_actual_vs_predicted(
            y_test,
            tuned_test_pred,
            paths.figure(FIGURE_ACTUAL_VS_PREDICTED_TEST),
            f"{TEST_TITLE_PREFIX} actual vs predicted ADR (tuned model){title_suffix}",
        ),
        plot_residual_histogram(
            residual_oof,
            paths.figure(FIGURE_RESIDUAL_HISTOGRAM),
            f"{CV_TITLE_PREFIX} out-of-fold residual distribution (tuned model){title_suffix}",
        ),
        plot_residual_vs_predicted(
            pred_oof,
            residual_oof,
            paths.figure(FIGURE_RESIDUAL_VS_PREDICTED),
            f"{CV_TITLE_PREFIX} out-of-fold residuals vs predicted ADR (tuned model){title_suffix}",
        ),
        plot_error_by_month(
            error_slice_table,
            paths.figure(FIGURE_ERROR_BY_MONTH),
            f"{CV_TITLE_PREFIX} out-of-fold MAE by arrival month (tuned model){title_suffix}",
        ),
        plot_baseline_vs_tuned_bars(
            baseline_metrics,
            tuned_metrics,
            paths.figure(FIGURE_BASELINE_VS_TUNED),
            title=f"{TEST_TITLE_PREFIX} baseline vs tuned model on the test set{title_suffix}",
        ),
        plot_search_scatter(
            search_results,
            "model__learning_rate",
            "Learning rate (model__learning_rate)",
            paths.figure(FIGURE_SEARCH_LEARNING_RATE),
            f"{CV_TITLE_PREFIX} search results: validation RMSE vs learning rate{title_suffix}",
        ),
        plot_search_scatter(
            search_results,
            "model__max_depth",
            "Max depth (model__max_depth)",
            paths.figure(FIGURE_SEARCH_MAX_DEPTH),
            f"{CV_TITLE_PREFIX} search results: validation RMSE vs max depth{title_suffix}",
        ),
        plot_feature_importance(
            importance_table,
            paths.figure(FIGURE_FEATURE_IMPORTANCE),
            f"{FULL_TRAIN_TITLE_PREFIX} tuned model gain importance aggregated to original features{title_suffix}",
        ),
        plot_cv_train_vs_validation(
            cv_comparison,
            paths.figure(FIGURE_CV_TRAIN_VS_VALIDATION),
            f"{CV_TITLE_PREFIX} train vs validation RMSE (baseline and tuned){title_suffix}",
        ),
        plot_cv_metrics_baseline_vs_tuned(
            cv_comparison,
            paths.figure(FIGURE_CV_METRICS_BASELINE_VS_TUNED),
            f"{CV_TITLE_PREFIX} validation MAE, RMSE and R2 (baseline vs tuned){title_suffix}",
        ),
        plot_search_ranked_candidates(
            search_results,
            baseline_val_rmse,
            paths.figure(FIGURE_SEARCH_RANKED_CANDIDATES),
            f"{CV_TITLE_PREFIX} search results ranked by validation RMSE{title_suffix}",
        ),
        plot_test_residual_histogram(
            saved_test_predictions,
            paths.figure(FIGURE_TEST_RESIDUAL_HISTOGRAM),
            f"{TEST_TITLE_PREFIX} residual distribution (baseline and tuned){title_suffix}",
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
        "oof_rows": int(len(oof_table)),
        "test_rows": int(len(test)),
        "oof_refits_seconds": oof_seconds,
        "test_predict_seconds": test_predict_seconds,
        "figures_seconds": figures_seconds,
        "search_is_full": search_is_full,
        "n_iter": search_n_iter,
        "partial_search_output": bool(search_is_full is False),
        "figures": [relative_display(figure_path, paths.project_root) for figure_path in figure_paths],
        "note": (
            "OOF predictions use the shared GroupKFold folds; each train row is predicted by a model "
            f"that did not train on it ({N_SPLITS} baseline refits + {N_SPLITS} tuned refits from "
            "metadata.json best_params). Error-by-slice, residual-summary and importance tables are "
            "diagnostic only. Test targets are read by evaluate and report only."
        ),
    }
    save_metadata(paths.metadata_path, metadata)

    timings = upsert_timings_table(
        paths.table(TABLE_TIMINGS),
        "report",
        [
            ("oof_refits_seconds", oof_seconds),
            ("test_predict_seconds", test_predict_seconds),
            ("figures_seconds", figures_seconds),
        ],
    )
    log_table(logger, timings, title="Timings:")

    outputs = [
        relative_display(oof_path, paths.project_root),
        relative_display(test_path, paths.project_root),
        relative_display(residual_summary_path, paths.project_root),
        relative_display(error_slice_path, paths.project_root),
        relative_display(importance_path, paths.project_root),
        relative_display(paths.metadata_path, paths.project_root),
    ] + [relative_display(figure_path, paths.project_root) for figure_path in figure_paths]
    append_run_manifest(paths.run_manifest_path, {
        "command": "report",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {"train_rows": int(len(train)), "test_rows": int(len(test)), "oof_rows": int(len(oof_table))},
        "settings": {
            "allow_partial_search": bool(allow_partial_search),
            "search_is_full": search_is_full,
            "n_iter": search_n_iter,
        },
        "fit_times_seconds": {"oof_refits_seconds": oof_seconds},
        "predict_seconds": test_predict_seconds,
        "duration_seconds": elapsed,
        "outputs": outputs,
    })
    return {
        "oof_path": oof_path,
        "test_predictions_path": test_path,
        "test_residual_summary_path": residual_summary_path,
        "error_by_slice_path": error_slice_path,
        "feature_importance_path": importance_path,
        "figure_paths": figure_paths,
        "test_metrics": {"baseline": baseline_metrics, "tuned": tuned_metrics},
    }


def run_publish(
    paths: XgbPaths,
    logger: Optional[logging.Logger] = None,
    allow_partial_search: bool = False,
) -> dict[str, Any]:
    """Copy tables/*.csv and figures/*.png into docs/regression/xgboost/results/.

    Prediction files are never copied. Existing files with the same name are replaced.
    """
    logger = logger or get_logger()
    ensure_output_dirs(paths)
    _title_suffix, search_is_full, search_n_iter = _search_guard(
        "publish", paths, allow_partial_search, logger
    )
    started = time.perf_counter()
    tables = sorted(paths.tables_dir.glob("*.csv")) if paths.tables_dir.is_dir() else []
    figures = sorted(paths.figures_dir.glob("*.png")) if paths.figures_dir.is_dir() else []
    if not tables and not figures:
        raise FileNotFoundError(
            "No tables or figures found to publish. Run the pipeline (check, report) before 'publish'."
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
        logger.warning("No PNG figures found. Run 'report' before 'publish' to copy figures.")
    elapsed = time.perf_counter() - started
    timings = upsert_timings_table(paths.table(TABLE_TIMINGS), "publish", [("publish_seconds", elapsed)])
    log_table(logger, timings, title="Timings:")
    append_run_manifest(paths.run_manifest_path, {
        "command": "publish",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {"tables": len(tables), "figures": len(figures)},
        "settings": {
            "allow_partial_search": bool(allow_partial_search),
            "search_is_full": search_is_full,
            "n_iter": search_n_iter,
        },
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


def run_all(
    paths: XgbPaths,
    n_iter: int = N_ITER_DEFAULT,
    logger: Optional[logging.Logger] = None,
) -> dict[str, Any]:
    """Run check, baseline, tune, evaluate, report and publish in this order."""
    logger = logger or get_logger()
    if int(n_iter) != N_ITER_DEFAULT:
        raise ValueError(
            f"'all' needs the full search (n_iter={N_ITER_DEFAULT}); got n_iter={n_iter}. "
            "Run 'tune --n-iter N' alone for a smoke test, or omit --n-iter for the full pipeline."
        )
    logger.info("=== all: check ===")
    run_check(paths, logger)
    logger.info("=== all: baseline ===")
    run_baseline(paths, logger)
    logger.info("=== all: tune ===")
    run_tune(paths, n_iter=n_iter, logger=logger)
    logger.info("=== all: evaluate ===")
    run_evaluate(paths, logger)
    logger.info("=== all: report ===")
    report_result = run_report(paths, logger)
    logger.info("=== all: publish ===")
    publish_result = run_publish(paths, logger)
    return {"n_iter": int(n_iter), "report": report_result, "publish": publish_result}