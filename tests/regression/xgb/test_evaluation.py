"""Tests for metrics, CV tables and timings helpers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.regression.xgb.config import SEARCH_SPACE_SPEC
from src.regression.xgb.evaluation import (
    build_cv_comparison_table,
    compute_metrics,
    cross_validate_to_fold_table,
    fold_scores_to_table,
    search_results_to_table,
    build_test_metrics_table,
    upsert_timings_table,
)


def _make_fold_table(train_mae, val_mae, train_rmse, val_rmse, train_r2, val_r2):
    return fold_scores_to_table(
        {"mae": train_mae, "rmse": train_rmse, "r2": train_r2},
        {"mae": val_mae, "rmse": val_rmse, "r2": val_r2},
    )


def test_compute_metrics_toy():
    metrics = compute_metrics([100.0, 200.0, 300.0], [110.0, 190.0, 300.0])
    assert metrics["mae"] == pytest.approx(20.0 / 3.0)
    assert metrics["rmse"] == pytest.approx(math.sqrt(200.0 / 3.0))
    assert metrics["r2"] == pytest.approx(0.99)


def test_compute_metrics_rejects_bad_input():
    with pytest.raises(ValueError):
        compute_metrics([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        compute_metrics([], [])


def test_fold_scores_to_table_mean_std_ddof0():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    table = _make_fold_table(values, values, values, values, [0.8] * 5, [0.6] * 5)
    assert list(table.columns) == ["fold", "train_mae", "train_rmse", "train_r2", "val_mae", "val_rmse", "val_r2"]
    assert [str(value) for value in table["fold"].tolist()] == ["1", "2", "3", "4", "5", "mean", "std"]
    assert float(table.loc[5, "train_mae"]) == pytest.approx(3.0)
    assert float(table.loc[6, "train_mae"]) == pytest.approx(math.sqrt(2.0))


def test_cross_validate_to_fold_table_flips_signs():
    cv_result = {
        "train_mae": np.array([-10.0, -20.0]),
        "test_mae": np.array([-12.0, -22.0]),
        "train_rmse": np.array([-15.0, -25.0]),
        "test_rmse": np.array([-17.0, -27.0]),
        "train_r2": np.array([0.8, 0.9]),
        "test_r2": np.array([0.7, 0.8]),
    }
    table = cross_validate_to_fold_table(cv_result)
    assert float(table.loc[0, "train_mae"]) == pytest.approx(10.0)
    assert float(table.loc[0, "val_mae"]) == pytest.approx(12.0)
    assert float(table.loc[0, "val_rmse"]) == pytest.approx(17.0)
    assert float(table.loc[0, "val_r2"]) == pytest.approx(0.7)


def test_cv_comparison_gaps():
    baseline = _make_fold_table(
        [1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0, 6.0],
        [5.0] * 5, [6.0] * 5,
        [0.9] * 5, [0.7] * 5,
    )
    tuned = _make_fold_table(
        [1.0] * 5, [1.0] * 5,
        [5.0] * 5, [5.0] * 5,
        [0.9] * 5, [0.9] * 5,
    )
    table = build_cv_comparison_table(baseline, tuned)
    assert list(table["model"]) == ["baseline", "tuned"]
    assert float(table.loc[0, "gap_mae"]) == pytest.approx(1.0)
    assert float(table.loc[0, "gap_rmse"]) == pytest.approx(1.0)
    assert float(table.loc[0, "gap_r2"]) == pytest.approx(0.2)
    assert float(table.loc[1, "gap_mae"]) == pytest.approx(0.0)
    assert float(table.loc[1, "gap_r2"]) == pytest.approx(0.0)
    assert "val_rmse_mean" in table.columns and "val_rmse_std" in table.columns


def test_search_results_to_table_positive_and_sorted():
    param_names = [spec["parameter"] for spec in SEARCH_SPACE_SPEC]
    cv_results = {
        "params": [{name: 1 for name in param_names}, {name: 2 for name in param_names}],
        "mean_fit_time": np.array([1.0, 2.0]),
        "mean_score_time": np.array([0.1, 0.2]),
        "mean_train_mae": np.array([-8.0, -10.0]), "std_train_mae": np.array([0.5, 0.6]),
        "mean_test_mae": np.array([-9.0, -11.0]), "std_test_mae": np.array([0.7, 0.8]),
        "mean_train_rmse": np.array([-12.0, -13.0]), "std_train_rmse": np.array([0.9, 1.0]),
        "mean_test_rmse": np.array([-15.0, -14.0]), "std_test_rmse": np.array([1.1, 1.2]),
        "mean_train_r2": np.array([0.8, 0.7]), "std_train_r2": np.array([0.01, 0.02]),
        "mean_test_r2": np.array([0.6, 0.65]), "std_test_r2": np.array([0.03, 0.04]),
    }
    table = search_results_to_table(cv_results)
    assert list(table["rank"]) == [1, 2]
    assert float(table.loc[0, "val_rmse"]) == pytest.approx(14.0)
    assert float(table.loc[1, "val_mae"]) == pytest.approx(9.0)
    assert (table["val_mae"] > 0).all()
    assert (table["val_rmse"] > 0).all()
    for name in param_names:
        assert name in table.columns
    assert float(table.loc[0, "model__n_estimators"]) == 2.0


def test_test_metrics_table():
    table = build_test_metrics_table({
        "baseline": {"mae": 1.0, "rmse": 2.0, "r2": 0.5},
        "tuned": {"mae": 0.5, "rmse": 1.0, "r2": 0.75},
    })
    assert list(table.columns) == ["model", "test_mae", "test_rmse", "test_r2"]
    assert list(table["model"]) == ["baseline", "tuned"]
    assert float(table.loc[1, "test_r2"]) == pytest.approx(0.75)


def test_upsert_timings_table(tmp_path):
    path = tmp_path / "12_timings.csv"
    upsert_timings_table(path, "baseline", [("cv_seconds", 1.5), ("final_fit_seconds", 0.5)])
    upsert_timings_table(path, "tune", [("search_seconds", 10.0)])
    table = upsert_timings_table(path, "baseline", [("cv_seconds", 2.0)])
    assert list(table.columns) == ["command", "step", "seconds"]
    assert set(table["command"]) == {"baseline", "tune"}
    assert len(table) == 2
    baseline_row = table[(table["command"] == "baseline") & (table["step"] == "cv_seconds")]
    assert float(baseline_row["seconds"].iloc[0]) == pytest.approx(2.0)
    reread = pd.read_csv(path)
    assert list(reread.columns) == ["command", "step", "seconds"]