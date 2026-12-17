"""Metrics, CV tables and CSV writers for the Ridge ADR package."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

SCORING: dict[str, str] = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

METRIC_NAMES: tuple[str, ...] = ("mae", "rmse", "r2")
NEGATED_METRICS: tuple[str, ...] = ("mae", "rmse")

FOLD_COLUMNS: tuple[str, ...] = (
    "variant",
    "fold",
    "train_mae", "train_rmse", "train_r2",
    "val_mae", "val_rmse", "val_r2",
)

TIMINGS_COLUMNS: tuple[str, ...] = ("command", "step", "seconds")

DIAGNOSTICS_COLUMNS: tuple[str, ...] = (
    "variant",
    "model",
    "diagnostic",
    "value",
    "detail",
)

PCA_EQUIVALENCE_COLUMNS: tuple[str, ...] = (
    "comparison",
    "max_abs_diff_sqrt",
    "max_abs_diff_adr",
    "tolerance",
    "passed",
    "detail",
)

SUMMARY_COLUMNS: tuple[str, ...] = (
    "train_mae_mean", "train_mae_std",
    "val_mae_mean", "val_mae_std",
    "train_rmse_mean", "train_rmse_std",
    "val_rmse_mean", "val_rmse_std",
    "train_r2_mean", "train_r2_std",
    "val_r2_mean", "val_r2_std",
)


def compute_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    """MAE, RMSE and R2 on the original ADR scale."""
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
    variant: str = "",
) -> pd.DataFrame:
    """Fold rows plus mean and std (ddof=0), with a variant column."""
    lengths = {len(val_scores.get(metric, [])) for metric in METRIC_NAMES}
    lengths.update(len(train_scores.get(metric, [])) for metric in METRIC_NAMES)
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("All fold score lists must be non-empty and have the same length.")
    n_folds = lengths.pop()

    rows: list[dict[str, Any]] = []
    for index in range(n_folds):
        row: dict[str, Any] = {"variant": variant, "fold": index + 1}
        for metric in METRIC_NAMES:
            row[f"train_{metric}"] = float(train_scores[metric][index])
        for metric in METRIC_NAMES:
            row[f"val_{metric}"] = float(val_scores[metric][index])
        rows.append(row)

    for label in ("mean", "std"):
        row = {"variant": variant, "fold": label}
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


def cross_validate_to_fold_table(cv_result: Mapping[str, Any], variant: str = "") -> pd.DataFrame:
    """Convert cross_validate output to a fold table with positive scores."""
    train_scores: dict[str, np.ndarray] = {}
    val_scores: dict[str, np.ndarray] = {}
    for metric in METRIC_NAMES:
        sign = -1.0 if metric in NEGATED_METRICS else 1.0
        train_scores[metric] = sign * np.asarray(cv_result[f"train_{metric}"], dtype=float)
        val_scores[metric] = sign * np.asarray(cv_result[f"test_{metric}"], dtype=float)
    return fold_scores_to_table(train_scores, val_scores, variant=variant)


def summarize_fold_table(table: pd.DataFrame, variant: str | None = None) -> dict[str, float]:
    """Mean and std (ddof=0) over the fold rows of one variant."""
    working = table.copy()
    if "variant" not in working.columns:
        working["variant"] = ""

    if variant is not None:
        working = working.loc[working["variant"].astype(str) == str(variant)]
    else:
        variants = [str(value) for value in working["variant"].dropna().unique()]
        if len(variants) > 1:
            raise ValueError("summarize_fold_table needs a variant when the table has several variants.")

    fold_rows = working[pd.to_numeric(working["fold"], errors="coerce").notna()]
    if len(fold_rows) == 0:
        raise ValueError("Fold table has no fold rows for the requested variant.")

    summary: dict[str, float] = {}
    for metric in METRIC_NAMES:
        train_values = pd.to_numeric(fold_rows[f"train_{metric}"], errors="coerce").dropna().to_numpy(dtype=float)
        val_values = pd.to_numeric(fold_rows[f"val_{metric}"], errors="coerce").dropna().to_numpy(dtype=float)
        summary[f"train_{metric}_mean"] = float(np.mean(train_values))
        summary[f"train_{metric}_std"] = float(np.std(train_values, ddof=0))
        summary[f"val_{metric}_mean"] = float(np.mean(val_values))
        summary[f"val_{metric}_std"] = float(np.std(val_values, ddof=0))
    return summary


def build_cv_comparison_table(baseline_table: pd.DataFrame, tuned_table: pd.DataFrame) -> pd.DataFrame:
    """Compare baseline and tuned CV results for every variant."""
    working = baseline_table.copy()
    if "variant" not in working.columns:
        working["variant"] = ""
    variant_order = list(dict.fromkeys(str(value) for value in working["variant"].tolist()))

    rows: list[dict[str, Any]] = []
    for variant in variant_order:
        for model_name, table in (("baseline", baseline_table), ("tuned", tuned_table)):
            summary = summarize_fold_table(table, variant=variant)
            row: dict[str, Any] = {"variant": variant, "model": model_name}
            for column in SUMMARY_COLUMNS:
                row[column] = summary[column]
            row["gap_mae"] = summary["val_mae_mean"] - summary["train_mae_mean"]
            row["gap_rmse"] = summary["val_rmse_mean"] - summary["train_rmse_mean"]
            row["gap_r2"] = summary["train_r2_mean"] - summary["val_r2_mean"]
            rows.append(row)

    columns = ["variant", "model", *SUMMARY_COLUMNS, "gap_mae", "gap_rmse", "gap_r2"]
    return pd.DataFrame(rows, columns=columns)


def search_space_table() -> pd.DataFrame:
    """Table 05 from config.search_space_rows()."""
    from .config import search_space_rows

    rows = [dict(row) for row in search_space_rows()]
    columns = ["variant", "parameter", "values", "meaning", "why_tuned"]
    return pd.DataFrame(rows, columns=columns)


def _extract_param(params: Mapping[str, Any], suffix: str) -> Any:
    for key, value in params.items():
        if key == suffix or key.endswith(suffix):
            return value
    return None


def search_results_to_table(cv_results: Mapping[str, Any], variant: str) -> pd.DataFrame:
    """All GridSearchCV configurations for one variant, sorted by validation RMSE."""
    params_list = list(cv_results["params"])
    rows: list[dict[str, Any]] = []

    for index, params in enumerate(params_list):
        row: dict[str, Any] = {
            "variant": variant,
            "alpha": _extract_param(params, "alpha"),
            "n_components": _extract_param(params, "n_components"),
        }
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
    table.insert(1, "rank", range(1, len(table) + 1))

    columns = [
        "variant", "rank", "alpha", "n_components",
        "train_mae", "train_mae_std", "train_rmse", "train_rmse_std", "train_r2", "train_r2_std",
        "val_mae", "val_mae_std", "val_rmse", "val_rmse_std", "val_r2", "val_r2_std",
        "mean_fit_seconds", "mean_score_seconds",
    ]
    return table.loc[:, columns]


def build_test_metrics_table(results: Mapping[Any, Mapping[str, float]]) -> pd.DataFrame:
    """Table 09 from a mapping like {(variant, model): metrics} or {model: metrics}."""
    rows: list[dict[str, Any]] = []
    for key, metrics in results.items():
        if isinstance(key, tuple) and len(key) == 2:
            variant, model_name = key
        else:
            variant, model_name = "", key
        rows.append({
            "variant": variant,
            "model": model_name,
            "test_mae": float(metrics["mae"]),
            "test_rmse": float(metrics["rmse"]),
            "test_r2": float(metrics["r2"]),
        })
    return pd.DataFrame(rows, columns=["variant", "model", "test_mae", "test_rmse", "test_r2"])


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


def upsert_diagnostics_table(path: Path, entries: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Replace diagnostic rows for each (variant, model) key and keep other rows."""
    if path.is_file():
        existing = pd.read_csv(path, keep_default_na=False)
        for column in DIAGNOSTICS_COLUMNS:
            if column not in existing.columns:
                existing[column] = ""
        existing = existing.loc[:, list(DIAGNOSTICS_COLUMNS)]
    else:
        existing = pd.DataFrame(columns=list(DIAGNOSTICS_COLUMNS))

    new_rows = [
        {
            "variant": str(row.get("variant", "")),
            "model": str(row.get("model", "")),
            "diagnostic": str(row.get("diagnostic", "")),
            "value": row.get("value", ""),
            "detail": str(row.get("detail", "")),
        }
        for row in entries
    ]
    new_table = pd.DataFrame(new_rows, columns=list(DIAGNOSTICS_COLUMNS))
    keys = {(row["variant"], row["model"]) for row in new_rows}

    if len(existing) > 0:
        keep_mask = ~existing.apply(
            lambda row: (str(row["variant"]), str(row["model"])) in keys,
            axis=1,
        )
        existing = existing.loc[keep_mask]

    combined = pd.concat([existing, new_table], ignore_index=True)
    write_table(combined, path)
    return combined


def build_pca_equivalence_table(
    comparison: str,
    max_abs_diff_sqrt: float,
    max_abs_diff_adr: float,
    tolerance: float,
    passed: bool,
    detail: str,
) -> pd.DataFrame:
    row = {
        "comparison": comparison,
        "max_abs_diff_sqrt": float(max_abs_diff_sqrt),
        "max_abs_diff_adr": float(max_abs_diff_adr),
        "tolerance": float(tolerance),
        "passed": "yes" if passed else "no",
        "detail": detail,
    }
    return pd.DataFrame([row], columns=list(PCA_EQUIVALENCE_COLUMNS))