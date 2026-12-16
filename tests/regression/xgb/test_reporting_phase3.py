"""Phase 3 tests: residual summary, new figures and partial-search guard."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from src.regression.xgb.config import (
    LARGE_ERROR_THRESHOLDS,
    TABLE_SEARCH_RESULTS,
    make_paths,
)
from src.regression.xgb.reporting import (
    build_test_residual_summary,
    plot_cv_metrics_baseline_vs_tuned,
    plot_cv_train_vs_validation,
    plot_search_ranked_candidates,
    plot_test_residual_histogram,
    read_search_status,
    run_all,
    run_publish,
    run_report,
)


def _paths_for(tmp_path: Path):
    return make_paths(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        out_dir=tmp_path / "outputs",
        project_root=tmp_path,
    )


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _assert_png(path: Path) -> None:
    assert path.is_file()
    assert path.stat().st_size > 0
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_residual_summary_toy() -> None:
    test_predictions = pd.DataFrame({
        "error_baseline": [-10.0, 0.0, 25.0, 60.0],
        "error_tuned": [5.0, -5.0, 35.0, -65.0],
    })
    summary = build_test_residual_summary(test_predictions)

    expected_columns = [
        "model", "n", "mean_error", "std_error", "min", "q1", "median", "q3", "max",
        "mae", "rmse",
    ]
    for threshold in LARGE_ERROR_THRESHOLDS:
        label = str(int(threshold)) if float(threshold).is_integer() else str(threshold)
        expected_columns.extend([f"n_abs_error_gt_{label}", f"share_abs_error_gt_{label}"])
    assert list(summary.columns) == expected_columns
    assert list(summary["model"]) == ["baseline", "tuned"]

    baseline = summary.set_index("model").loc["baseline"]
    assert int(baseline["n"]) == 4
    assert float(baseline["mean_error"]) == pytest.approx(18.75)
    assert float(baseline["std_error"]) == pytest.approx(pd.Series([-10.0, 0.0, 25.0, 60.0]).std(ddof=0))
    assert float(baseline["min"]) == pytest.approx(-10.0)
    assert float(baseline["max"]) == pytest.approx(60.0)
    assert float(baseline["mae"]) == pytest.approx(23.75)
    assert float(baseline["rmse"]) == pytest.approx(math.sqrt(1081.25))
    assert int(baseline["n_abs_error_gt_20"]) == 2
    assert float(baseline["share_abs_error_gt_20"]) == pytest.approx(0.5)
    assert int(baseline["n_abs_error_gt_50"]) == 1
    assert float(baseline["share_abs_error_gt_50"]) == pytest.approx(0.25)

    tuned = summary.set_index("model").loc["tuned"]
    assert float(tuned["mean_error"]) == pytest.approx(-7.5)
    assert float(tuned["mae"]) == pytest.approx(27.5)
    assert int(tuned["n_abs_error_gt_20"]) == 2
    assert int(tuned["n_abs_error_gt_50"]) == 1


def test_new_figure_functions_write_png_from_synthetic_csv(tmp_path: Path) -> None:
    cv_table = pd.DataFrame([
        {
            "model": "baseline",
            "train_mae_mean": 8.0, "val_mae_mean": 10.0, "val_mae_std": 0.4,
            "train_rmse_mean": 12.0, "train_rmse_std": 0.5,
            "val_rmse_mean": 16.0, "val_rmse_std": 0.7,
            "gap_rmse": 4.0,
            "val_r2_mean": 0.82, "val_r2_std": 0.02,
        },
        {
            "model": "tuned",
            "train_mae_mean": 4.0, "val_mae_mean": 9.0, "val_mae_std": 0.3,
            "train_rmse_mean": 6.0, "train_rmse_std": 0.2,
            "val_rmse_mean": 15.0, "val_rmse_std": 0.5,
            "gap_rmse": 9.0,
            "val_r2_mean": 0.85, "val_r2_std": 0.02,
        },
    ])
    search_table = pd.DataFrame([
        {"rank": 1, "val_rmse": 14.8, "val_rmse_std": 0.7},
        {"rank": 2, "val_rmse": 15.1, "val_rmse_std": 0.6},
        {"rank": 3, "val_rmse": 15.9, "val_rmse_std": 0.8},
    ])
    test_predictions = pd.DataFrame({
        "error_baseline": [-22.0, -5.0, 0.0, 8.0, 55.0],
        "error_tuned": [-18.0, -4.0, 1.0, 7.0, 48.0],
    })

    cv_path = tmp_path / "08_cv_comparison.csv"
    search_path = tmp_path / "06_search_results.csv"
    pred_path = tmp_path / "test_predictions.csv"
    cv_table.to_csv(cv_path, index=False)
    search_table.to_csv(search_path, index=False)
    test_predictions.to_csv(pred_path, index=False)

    cv_loaded = pd.read_csv(cv_path)
    search_loaded = pd.read_csv(search_path)
    predictions_loaded = pd.read_csv(pred_path)

    p10 = plot_cv_train_vs_validation(
        cv_loaded,
        tmp_path / "10_cv_train_vs_validation.png",
        "CV (5 group folds, validation): train vs validation RMSE",
    )
    p11 = plot_cv_metrics_baseline_vs_tuned(
        cv_loaded,
        tmp_path / "11_cv_metrics_baseline_vs_tuned.png",
        "CV (5 group folds, validation): validation metrics",
    )
    p12 = plot_search_ranked_candidates(
        search_loaded,
        baseline_val_rmse=16.0,
        path=tmp_path / "12_search_ranked_candidates.png",
        title="CV (5 group folds, validation): ranked candidates",
    )
    p13 = plot_test_residual_histogram(
        predictions_loaded,
        tmp_path / "13_test_residual_histogram.png",
        "TEST (diagnostic, not used for selection): residual distribution",
    )

    for path in (p10, p11, p12, p13):
        _assert_png(path)


def test_read_search_status_derivations(tmp_path: Path) -> None:
    no_info = _paths_for(tmp_path / "no_info")
    assert read_search_status(no_info) == (None, None)

    partial_rows = _paths_for(tmp_path / "partial_rows")
    partial_rows.table(TABLE_SEARCH_RESULTS).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"val_rmse": [1.0, 2.0, 3.0]}).to_csv(
        partial_rows.table(TABLE_SEARCH_RESULTS), index=False
    )
    assert read_search_status(partial_rows) == (False, 3)

    full_old = _paths_for(tmp_path / "full_old")
    _write_json(full_old.metadata_path, {"tuning": {"n_iter": 40}})
    full_old.table(TABLE_SEARCH_RESULTS).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"val_rmse": [1.0] * 40}).to_csv(
        full_old.table(TABLE_SEARCH_RESULTS), index=False
    )
    assert read_search_status(full_old) == (True, 40)

    partial_old = _paths_for(tmp_path / "partial_old")
    _write_json(partial_old.metadata_path, {"tuning": {"n_iter": 2}})
    assert read_search_status(partial_old) == (False, 2)

    manifest_only = _paths_for(tmp_path / "manifest_only")
    _write_json(manifest_only.run_manifest_path, {
        "runs": [{
            "command": "tune",
            "n_iter": 2,
            "search_is_full": False,
            "settings": {"n_iter": 2, "search_is_full": False},
        }]
    })
    assert read_search_status(manifest_only) == (False, 2)


def test_report_and_publish_block_partial_search(tmp_path: Path) -> None:
    paths = _paths_for(tmp_path)
    _write_json(paths.metadata_path, {"tuning": {"n_iter": 2, "search_is_full": False}})

    with pytest.raises(RuntimeError, match="partial search"):
        run_report(paths)
    with pytest.raises(RuntimeError, match="partial search"):
        run_publish(paths)


def test_publish_allows_partial_search_with_flag(tmp_path: Path) -> None:
    paths = _paths_for(tmp_path)
    _write_json(paths.metadata_path, {"tuning": {"n_iter": 2, "search_is_full": False}})
    paths.tables_dir.mkdir(parents=True, exist_ok=True)
    (paths.tables_dir / "01_data_checks.csv").write_text("check,value\nrows,1\n", encoding="utf-8")

    result = run_publish(paths, allow_partial_search=True)
    assert len(result["tables"]) == 1
    assert (paths.docs_results_tables_dir / "01_data_checks.csv").is_file()


def test_run_all_rejects_partial_n_iter(tmp_path: Path) -> None:
    paths = _paths_for(tmp_path)
    with pytest.raises(ValueError, match="full search"):
        run_all(paths, n_iter=2)