"""Metrics, CV tables and CSV writers for the XGBoost ADR package."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import SEARCH_SPACE_SPEC

SCORING: dict[str, str] = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

METRIC_NAMES: tuple[str, ...] = ("mae", "rmse", "r2")
NEGATED_METRICS: tuple[str, ...] = ("mae", "rmse")
FOLD_COLUMNS: tuple[str, ...] = (
    "fold",
    "train_mae", "train_rmse", "train_r2",
    "val_mae", "val_rmse", "val_r2",
)
TIMINGS_COLUMNS: tuple[str, ...] = ("command", "step", "seconds")


def compute_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    """MAE, RMSE (sqrt of MSE) and R2 on the original ADR scale."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    if actual.size == 0:
        raise ValueError("y_true and y_pred must not be empty.")
    residuals = actual - predicted
    mae = float(np.mean(np.abs(residuals)))
    mse = float(np.mean(np.square(residuals)))
    rmse = float(math.sqrt(mse))
    ss_res = float(np.sum(np.square(residuals)))
    ss_tot = float(np.sum(np.square(actual - actual.mean())))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2}


def fold_scores_to_table(
    train_scores: Mapping[str, Sequence[float]],
    val_scores: Mapping[str, Sequence[float]],
) -> pd.DataFrame:
    """Fold rows + mean + std (ddof=0) for train and validation."""
    lengths = {len(val_scores.get(metric, [])) for metric in METRIC_NAMES}
    lengths.update(len(train_scores.get(metric, [])) for metric in METRIC_NAMES)
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("All fold score lists must be non-empty and have the same length.")
    n_folds = lengths.pop()
    rows: list[dict[str, Any]] = []
    for index in range(n_folds):
        row: dict[str, Any] = {"fold": index + 1}
        for metric in METRIC_NAMES:
            row[f"train_{metric}"] = float(train_scores[metric][index])
        for metric in METRIC_NAMES:
            row[f"val_{metric}"] = float(val_scores[metric][index])
        rows.append(row)
    for label in ("mean", "std"):
        row = {"fold": label}
        for metric in METRIC_NAMES:
            train_values = np.asarray(train_scores[metric], dtype=float)
            val_values = np.asarray(val_scores[metric], dtype=float)
            if label == "mean":
                row[f"train_{metric}"] = float(np.mean(train_values))
                row[f"val_{metric}"] = float(np.mean(val_values))
            else:
                row[f"train_{metric}"] = float(np.std(train_values, ddof=0))
                row[f"val_{metric}"] = float(np.std(val_values, ddof=0))
        rows.append(row)
    return pd.DataFrame(rows, columns=list(FOLD_COLUMNS))


def cross_validate_to_fold_table(cv_result: Mapping[str, Any]) -> pd.DataFrame:
    """Convert cross_validate output (sklearn score names) to a fold table with positive scores."""
    train_scores: dict[str, np.ndarray] = {}
    val_scores: dict[str, np.ndarray] = {}
    for metric in METRIC_NAMES:
        sign = -1.0 if metric in NEGATED_METRICS else 1.0
        train_scores[metric] = sign * np.asarray(cv_result[f"train_{metric}"], dtype=float)
        val_scores[metric] = sign * np.asarray(cv_result[f"test_{metric}"], dtype=float)
    return fold_scores_to_table(train_scores, val_scores)


def summarize_fold_table(table: pd.DataFrame) -> dict[str, float]:
    """Mean and std (ddof=0) over the fold rows only."""
    fold_rows = table[pd.to_numeric(table["fold"], errors="coerce").notna()]
    if len(fold_rows) == 0:
        raise ValueError("Fold table has no fold rows.")
    summary: dict[str, float] = {}
    for split in ("train", "val"):
        for metric in METRIC_NAMES:
            values = pd.to_numeric(fold_rows[f"{split}_{metric}"], errors="coerce").dropna().to_numpy(dtype=float)
            summary[f"{split}_{metric}_mean"] = float(np.mean(values))
            summary[f"{split}_{metric}_std"] = float(np.std(values, ddof=0))
    return summary


def build_cv_comparison_table(baseline_table: pd.DataFrame, tuned_table: pd.DataFrame) -> pd.DataFrame:
    """Compare baseline and tuned CV results; gaps are val - train for errors and train - val for R2."""
    rows: list[dict[str, Any]] = []
    summary_columns = [
        "train_mae_mean", "train_mae_std", "val_mae_mean", "val_mae_std",
        "train_rmse_mean", "train_rmse_std", "val_rmse_mean", "val_rmse_std",
        "train_r2_mean", "train_r2_std", "val_r2_mean", "val_r2_std",
    ]
    for model_name, table in (("baseline", baseline_table), ("tuned", tuned_table)):
        summary = summarize_fold_table(table)
        row: dict[str, Any] = {"model": model_name}
        for column in summary_columns:
            row[column] = summary[column]
        row["gap_mae"] = summary["val_mae_mean"] - summary["train_mae_mean"]
        row["gap_rmse"] = summary["val_rmse_mean"] - summary["train_rmse_mean"]
        row["gap_r2"] = summary["train_r2_mean"] - summary["val_r2_mean"]
        rows.append(row)
    return pd.DataFrame(rows)


def search_space_table() -> pd.DataFrame:
    rows = [
        {
            "parameter": spec["parameter"],
            "distribution": spec["distribution"],
            "low": spec["low"],
            "high": spec["high"],
            "note": spec["note"],
            "why_tuned": spec["why_tuned"],
            "effect_if_increased": spec["effect_if_increased"],
            "risk": spec["risk"],
        }
        for spec in SEARCH_SPACE_SPEC
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "parameter", "distribution", "low", "high", "note",
            "why_tuned", "effect_if_increased", "risk",
        ],
    )


def search_results_to_table(cv_results: Mapping[str, Any]) -> pd.DataFrame:
    """All searched configurations with positive scores, sorted by validation RMSE."""
    param_names = [spec["parameter"] for spec in SEARCH_SPACE_SPEC]
    params_list = list(cv_results["params"])
    rows: list[dict[str, Any]] = []
    for index, params in enumerate(params_list):
        row: dict[str, Any] = {}
        for name in param_names:
            row[name] = params.get(name)
        for metric in METRIC_NAMES:
            sign = -1.0 if metric in NEGATED_METRICS else 1.0
            row[f"train_{metric}"] = sign * float(cv_results[f"mean_train_{metric}"][index])
            row[f"train_{metric}_std"] = float(cv_results[f"std_train_{metric}"][index])
            row[f"val_{metric}"] = sign * float(cv_results[f"mean_test_{metric}"][index])
            row[f"val_{metric}_std"] = float(cv_results[f"std_test_{metric}"][index])
        row["mean_fit_seconds"] = float(cv_results["mean_fit_time"][index])
        row["mean_score_seconds"] = float(cv_results["mean_score_time"][index])
        rows.append(row)
    table = pd.DataFrame(rows)
    table = table.sort_values("val_rmse", kind="mergesort").reset_index(drop=True)
    table.insert(0, "rank", range(1, len(table) + 1))
    columns = ["rank"] + param_names + [
        "train_mae", "train_mae_std", "train_rmse", "train_rmse_std", "train_r2", "train_r2_std",
        "val_mae", "val_mae_std", "val_rmse", "val_rmse_std", "val_r2", "val_r2_std",
        "mean_fit_seconds", "mean_score_seconds",
    ]
    return table.loc[:, columns]


def build_test_metrics_table(results: Mapping[str, Mapping[str, float]]) -> pd.DataFrame:
    rows = [
        {
            "model": model_name,
            "test_mae": float(metrics["mae"]),
            "test_rmse": float(metrics["rmse"]),
            "test_r2": float(metrics["r2"]),
        }
        for model_name, metrics in results.items()
    ]
    return pd.DataFrame(rows, columns=["model", "test_mae", "test_rmse", "test_r2"])


def write_table(table: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8")
    return path


def upsert_timings_table(path: Path, command: str, rows: Sequence[tuple[str, float]]) -> pd.DataFrame:
    """Replace the timing rows of one command and keep rows of other commands."""
    if path.is_file():
        existing = pd.read_csv(path, keep_default_na=False)
        if "command" in existing.columns:
            existing = existing.loc[existing["command"].astype(str) != command]
        else:
            existing = pd.DataFrame(columns=list(TIMINGS_COLUMNS))
    else:
        existing = pd.DataFrame(columns=list(TIMINGS_COLUMNS))
    new_rows = [
        {"command": command, "step": step, "seconds": float(seconds)}
        for step, seconds in rows
    ]
    new_table = pd.DataFrame(new_rows, columns=list(TIMINGS_COLUMNS))
    combined = pd.concat([existing.loc[:, list(TIMINGS_COLUMNS)], new_table], ignore_index=True)
    combined["seconds"] = pd.to_numeric(combined["seconds"], errors="coerce")
    write_table(combined, path)
    return combined