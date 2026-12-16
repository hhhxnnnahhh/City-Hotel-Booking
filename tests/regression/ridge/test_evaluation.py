"""Tests for metrics, CV tables and small CSV helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.regression.ridge.evaluation import (
    DIAGNOSTICS_COLUMNS,
    FOLD_COLUMNS,
    PCA_EQUIVALENCE_COLUMNS,
    build_cv_comparison_table,
    build_pca_equivalence_table,
    build_test_metrics_table,
    compute_metrics,
    cross_validate_to_fold_table,
    fold_scores_to_table,
    search_results_to_table,
    summarize_fold_table,
    upsert_diagnostics_table,
    upsert_timings_table,
)


def _fold_scores():
    train = {
        "mae": [1.0, 1.1, 1.2, 1.3, 1.4],
        "rmse": [2.0, 2.1, 2.2, 2.3, 2.4],
        "r2": [0.80, 0.81, 0.82, 0.83, 0.84],
    }
    val = {
        "mae": [2.0, 2.1, 2.2, 2.3, 2.4],
        "rmse": [4.0, 4.1, 4.2, 4.3, 4.4],
        "r2": [0.60, 0.61, 0.62, 0.63, 0.64],
    }
    return train, val


def test_compute_metrics_basic():
    metrics = compute_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["r2"] == pytest.approx(1.0)


def test_fold_table_has_variant_and_summary_rows():
    train, val = _fold_scores()
    table = fold_scores_to_table(train, val, variant="linear")
    assert list(table.columns) == list(FOLD_COLUMNS)
    assert list(table["variant"]) == ["linear"] * 7
    assert [str(value) for value in table["fold"]] == ["1", "2", "3", "4", "5", "mean", "std"]
    assert float(table.loc[5, "val_rmse"]) == pytest.approx(np.mean(val["rmse"]))
    assert float(table.loc[6, "val_rmse"]) == pytest.approx(np.std(val["rmse"], ddof=0))


def test_cross_validate_negated_scores_flip():
    cv_result = {
        "train_mae": [-1.0, -1.2],
        "test_mae": [-2.0, -2.2],
        "train_rmse": [-3.0, -3.2],
        "test_rmse": [-4.0, -4.2],
        "train_r2": [0.8, 0.7],
        "test_r2": [0.6, 0.5],
    }
    table = cross_validate_to_fold_table(cv_result, variant="linear_pca")
    assert float(table.loc[0, "train_mae"]) == pytest.approx(1.0)
    assert float(table.loc[0, "val_mae"]) == pytest.approx(2.0)
    assert float(table.loc[0, "val_rmse"]) == pytest.approx(4.0)
    assert float(table.loc[0, "val_r2"]) == pytest.approx(0.6)


def test_summarize_requires_variant_for_multi_variant_table():
    train, val = _fold_scores()
    table = pd.concat(
        [
            fold_scores_to_table(train, val, variant="linear"),
            fold_scores_to_table(train, val, variant="linear_pca"),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError):
        summarize_fold_table(table)
    summary = summarize_fold_table(table, variant="linear")
    assert summary["val_rmse_mean"] == pytest.approx(np.mean(val["rmse"]))
    assert summary["val_rmse_std"] == pytest.approx(np.std(val["rmse"], ddof=0))


def test_cv_comparison_rows_per_variant_and_model():
    train, val = _fold_scores()
    baseline = pd.concat(
        [
            fold_scores_to_table(train, val, variant="linear"),
            fold_scores_to_table(train, val, variant="linear_pca"),
        ],
        ignore_index=True,
    )
    tuned = baseline.copy()
    comparison = build_cv_comparison_table(baseline, tuned)
    assert list(comparison["variant"]) == ["linear", "linear", "linear_pca", "linear_pca"]
    assert list(comparison["model"]) == ["baseline", "tuned", "baseline", "tuned"]
    assert "gap_rmse" in comparison.columns


def test_search_results_to_table_rank_and_params():
    cv_results = {
        "params": [
            {
                "regressor__model__alpha": 0.1,
                "regressor__preprocessor__pca__pca__n_components": 3,
            },
            {
                "regressor__model__alpha": 1.0,
                "regressor__preprocessor__pca__pca__n_components": 3,
            },
        ],
        "mean_train_mae": [-1.0, -1.1],
        "std_train_mae": [0.01, 0.02],
        "mean_train_rmse": [-2.0, -2.1],
        "std_train_rmse": [0.03, 0.04],
        "mean_train_r2": [0.8, 0.82],
        "std_train_r2": [0.01, 0.01],
        "mean_test_mae": [-2.0, -1.8],
        "std_test_mae": [0.05, 0.06],
        "mean_test_rmse": [-4.0, -3.5],
        "std_test_rmse": [0.07, 0.08],
        "mean_test_r2": [0.6, 0.65],
        "std_test_r2": [0.02, 0.02],
        "mean_fit_time": [0.1, 0.2],
        "mean_score_time": [0.01, 0.02],
    }
    table = search_results_to_table(cv_results, variant="linear_pca")
    assert list(table["rank"]) == [1, 2]
    assert float(table.loc[0, "alpha"]) == pytest.approx(1.0)
    assert int(table.loc[0, "n_components"]) == 3
    assert float(table.loc[0, "val_rmse"]) == pytest.approx(3.5)


def test_build_test_metrics_table():
    table = build_test_metrics_table({
        ("linear", "baseline"): {"mae": 1.0, "rmse": 2.0, "r2": 0.5},
        ("linear", "tuned"): {"mae": 0.9, "rmse": 1.8, "r2": 0.6},
    })
    assert list(table.columns) == ["variant", "model", "test_mae", "test_rmse", "test_r2"]
    assert len(table) == 2


def test_timings_upsert_replaces_only_one_command(tmp_path):
    path = tmp_path / "timings.csv"
    upsert_timings_table(path, "baseline", [("cv_seconds", 1.0)])
    upsert_timings_table(path, "tune", [("search_seconds", 2.0)])
    table = upsert_timings_table(path, "baseline", [("cv_seconds", 3.0)])
    assert set(table["command"]) == {"baseline", "tune"}
    baseline_rows = table[table["command"] == "baseline"]
    assert len(baseline_rows) == 1
    assert float(baseline_rows["seconds"].iloc[0]) == pytest.approx(3.0)


def test_diagnostics_upsert_replaces_key(tmp_path):
    path = tmp_path / "diagnostics.csv"
    upsert_diagnostics_table(path, [
        {"variant": "linear", "model": "baseline", "diagnostic": "old", "value": 1, "detail": "x"},
        {"variant": "linear_pca", "model": "baseline", "diagnostic": "keep", "value": 2, "detail": "y"},
    ])
    table = upsert_diagnostics_table(path, [
        {"variant": "linear", "model": "baseline", "diagnostic": "new", "value": 3, "detail": "z"},
    ])
    assert list(table.columns) == list(DIAGNOSTICS_COLUMNS)
    linear_rows = table[table["variant"] == "linear"]
    assert len(linear_rows) == 1
    assert linear_rows["diagnostic"].iloc[0] == "new"
    assert len(table[table["variant"] == "linear_pca"]) == 1


def test_pca_equivalence_table_columns():
    table = build_pca_equivalence_table(
        comparison="test",
        max_abs_diff_sqrt=0.0,
        max_abs_diff_adr=0.0,
        tolerance=1e-6,
        passed=True,
        detail="synthetic",
    )
    assert list(table.columns) == list(PCA_EQUIVALENCE_COLUMNS)
    assert table["passed"].iloc[0] == "yes"