"""Tests for the Phase 2 report tables, prediction builders and figure functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.regression.ridge.config import (
    BINARY,
    CAT,
    FIGURE_DPI,
    FIGURES,
    LARGE_ERROR_THRESHOLDS,
    MODEL_FEATURES,
    MODEL_KINDS,
    NUM_LOG,
    NUM_RAW,
    PCA_INPUT_FEATURES,
    PREDICTIONS_OOF,
    TABLE_COEFFICIENTS,
    TABLE_ERROR_BY_SLICE,
    TABLE_TEST_RESIDUAL_SUMMARY,
    TABLE_TIMINGS,
    TARGET_COLUMN,
    VARIANTS,
    RidgePaths,
)
from src.regression.ridge.reporting import (
    build_coefficients_table,
    build_error_by_slice_table,
    build_oof_predictions_table,
    build_test_predictions_table,
    build_test_residual_summary,
    plot_actual_vs_predicted_oof,
    plot_actual_vs_predicted_test,
    plot_alpha_curve,
    plot_coefficient_bars,
    plot_cv_baseline_vs_tuned,
    plot_cv_train_vs_validation,
    plot_error_by_month,
    plot_n_components_curve,
    plot_pca_scree_cumulative,
    plot_ranked_candidates,
    plot_residuals_vs_predicted,
    plot_test_residual_histogram,
    run_publish,
)


def _assert_png(path) -> None:
    assert path.is_file()
    payload = path.read_bytes()
    assert len(payload) > 100
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")


def _prediction_model_columns() -> list[str]:
    return [
        column
        for variant in VARIANTS
        for model_name in MODEL_KINDS
        for column in (f"{variant}_{model_name}_pred", f"{variant}_{model_name}_error")
    ]


def _search_results() -> pd.DataFrame:
    rows = []
    for index, alpha in enumerate((0.1, 1.0, 10.0)):
        rows.append(
            {
                "variant": "linear",
                "alpha": alpha,
                "n_components": np.nan,
                "val_rmse": 10.0 - index * 0.4,
                "val_rmse_std": 0.2,
            }
        )
    for index, alpha in enumerate((0.1, 1.0, 10.0)):
        for n_index, n_components in enumerate((3, 4, 5, 6)):
            rows.append(
                {
                    "variant": "linear_pca",
                    "alpha": alpha,
                    "n_components": n_components,
                    "val_rmse": 10.0 - index * 0.3 - n_index * 0.1,
                    "val_rmse_std": 0.15,
                }
            )
    return pd.DataFrame(rows)


def _cv_comparison() -> pd.DataFrame:
    summary = {
        "train_mae_mean": 6.0,
        "train_mae_std": 0.1,
        "val_mae_mean": 8.0,
        "val_mae_std": 0.2,
        "train_rmse_mean": 12.0,
        "train_rmse_std": 0.2,
        "val_rmse_mean": 14.0,
        "val_rmse_std": 0.3,
        "train_r2_mean": 0.7,
        "train_r2_std": 0.01,
        "val_r2_mean": 0.5,
        "val_r2_std": 0.02,
    }
    rows = []
    for variant in VARIANTS:
        for model_name in MODEL_KINDS:
            row = {"variant": variant, "model": model_name}
            row.update(summary)
            row["gap_mae"] = 2.0
            row["gap_rmse"] = 2.0
            row["gap_r2"] = 0.2
            rows.append(row)
    return pd.DataFrame(rows)


def _synthetic_pipelines():
    rng = np.random.default_rng(42)
    n_rows = 80
    frame = pd.DataFrame(
        {
            "LeadTime": rng.integers(1, 100, size=n_rows),
            "total_nights": rng.integers(1, 10, size=n_rows),
            "Adults": rng.integers(1, 4, size=n_rows),
            "Children": rng.integers(0, 3, size=n_rows),
            "Babies": rng.integers(0, 2, size=n_rows),
            "ArrivalDateYear": rng.choice([2015, 2016, 2017], size=n_rows),
            "IsRepeatedGuest": rng.integers(0, 2, size=n_rows),
            "has_previous_cancellations": rng.integers(0, 2, size=n_rows),
            "has_company": rng.integers(0, 2, size=n_rows),
        }
    )
    for column in CAT:
        frame[column] = ["A" if index % 2 == 0 else "B" for index in range(n_rows)]
    frame = frame.loc[:, list(MODEL_FEATURES)]
    target = pd.Series(
        100.0 + 0.4 * frame["LeadTime"] + rng.normal(0.0, 5.0, size=n_rows),
        name=TARGET_COLUMN,
    )

    def make_encoder() -> OneHotEncoder:
        return OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)

    linear_preprocessor = ColumnTransformer(
        transformers=[
            ("log", StandardScaler(), list(NUM_LOG)),
            ("num", StandardScaler(), list(NUM_RAW)),
            ("bin", "passthrough", list(BINARY)),
            ("cat", make_encoder(), list(CAT)),
        ],
        remainder="drop",
    )
    pca_pipeline = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=6, random_state=42)),
        ]
    )
    pca_preprocessor = ColumnTransformer(
        transformers=[
            ("pca", pca_pipeline, list(PCA_INPUT_FEATURES)),
            ("bin", "passthrough", list(BINARY)),
            ("cat", make_encoder(), list(CAT)),
        ],
        remainder="drop",
    )

    def fit_ttr(preprocessor) -> TransformedTargetRegressor:
        inner = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", Ridge(alpha=1.0, solver="cholesky")),
            ]
        )
        estimator = TransformedTargetRegressor(
            regressor=inner,
            func=np.sqrt,
            inverse_func=np.square,
            check_inverse=False,
        )
        estimator.fit(frame, target)
        return estimator

    return frame, target, fit_ttr(linear_preprocessor), fit_ttr(pca_preprocessor)


def test_config_lists_phase2_outputs():
    assert len(FIGURES) == 12
    assert FIGURE_DPI == 150
    assert tuple(LARGE_ERROR_THRESHOLDS) == (20, 50)
    assert PREDICTIONS_OOF == "oof_predictions.csv"
    assert TABLE_ERROR_BY_SLICE == "10_error_by_slice.csv"
    assert TABLE_COEFFICIENTS == "11_coefficients.csv"
    assert TABLE_TEST_RESIDUAL_SUMMARY == "16_test_residual_summary.csv"


def test_build_oof_predictions_table_columns_and_errors():
    folds = [1, 1, 2, 2, 3, 3]
    actual = np.array([100.0, 120.0, 80.0, 90.0, 110.0, 130.0])
    dup_group = [10, 10, 20, 20, 30, 30]
    predictions = {}
    for variant in VARIANTS:
        for model_name, offset in zip(MODEL_KINDS, (1.0, 2.0)):
            predictions[(variant, model_name)] = actual + offset
    table = build_oof_predictions_table(folds, actual, dup_group, predictions)
    assert list(table.columns) == ["row_id", "fold", "dup_group", "adr_actual", *_prediction_model_columns()]
    assert list(table["row_id"]) == [1, 2, 3, 4, 5, 6]
    assert list(table["fold"]) == folds
    assert list(table["dup_group"]) == dup_group
    for variant in VARIANTS:
        for model_name in MODEL_KINDS:
            np.testing.assert_allclose(
                table[f"{variant}_{model_name}_error"],
                table[f"{variant}_{model_name}_pred"] - table["adr_actual"],
            )


def test_build_test_predictions_table_extends_columns():
    test = pd.DataFrame(
        {
            "arrival_month": ["1", "2", "3"],
            "ArrivalDateYear": [2015, 2016, 2017],
            "MarketSegment": ["Direct", "Online TA", "Groups"],
            "CustomerType": ["Transient", "Transient", "Contract"],
            "ADR": [100.0, 120.0, 90.0],
        }
    )
    predictions = {
        (variant, model_name): test["ADR"].to_numpy(dtype=float) + 2.0
        for variant in VARIANTS
        for model_name in MODEL_KINDS
    }
    table = build_test_predictions_table(test, predictions)
    assert list(table.columns) == [
        "row_id",
        "arrival_month",
        "ArrivalDateYear",
        "MarketSegment",
        "CustomerType",
        "adr_actual",
        *_prediction_model_columns(),
    ]
    assert list(table["arrival_month"]) == ["1", "2", "3"]
    assert list(table["ArrivalDateYear"]) == [2015, 2016, 2017]
    assert list(table["MarketSegment"]) == ["Direct", "Online TA", "Groups"]
    assert list(table["CustomerType"]) == ["Transient", "Transient", "Contract"]
    np.testing.assert_allclose(table["linear_tuned_error"], 2.0)


def test_build_error_by_slice_table_dimensions_and_metrics():
    n_rows = 24
    actual = np.linspace(50.0, 300.0, n_rows)
    train = pd.DataFrame(
        {
            "arrival_month": [str((index % 12) + 1) for index in range(n_rows)],
            "MarketSegment": ["Direct" if index % 2 == 0 else "Online TA" for index in range(n_rows)],
            "ArrivalDateYear": [2015 + (index % 3) for index in range(n_rows)],
            "ADR": actual,
        }
    )
    oof = pd.DataFrame({"adr_actual": actual})
    for variant in VARIANTS:
        for model_name, offset in zip(MODEL_KINDS, (1.0, 2.0)):
            oof[f"{variant}_{model_name}_pred"] = actual + offset
    table = build_error_by_slice_table(oof, train)
    assert list(table.columns) == ["variant", "model", "dimension", "slice", "n_rows", "mae", "rmse", "bias"]
    assert set(table["dimension"]) == {"arrival_month", "market_segment", "arrival_year", "adr_band"}
    assert set(table["variant"]) == set(VARIANTS)
    assert set(table["model"]) == set(MODEL_KINDS)
    for variant in VARIANTS:
        for model_name in MODEL_KINDS:
            subset = table[(table["variant"] == variant) & (table["model"] == model_name)]
            expected_offset = 1.0 if model_name == "baseline" else 2.0
            for dimension in ("arrival_month", "market_segment", "arrival_year", "adr_band"):
                dimension_rows = subset[subset["dimension"] == dimension]
                assert len(dimension_rows) > 0
                assert int(dimension_rows["n_rows"].sum()) == n_rows
                assert np.allclose(dimension_rows["mae"], expected_offset)
                assert np.allclose(dimension_rows["rmse"], expected_offset)
                assert np.allclose(dimension_rows["bias"], expected_offset)


def test_build_test_residual_summary_counts_and_stats():
    n_rows = 4
    errors_by_model = {
        ("linear", "baseline"): np.array([-25.0, -1.0, 30.0, 60.0]),
        ("linear", "tuned"): np.array([2.0, 4.0, 6.0, 8.0]),
        ("linear_pca", "baseline"): np.array([-2.0, 0.0, 2.0, 4.0]),
        ("linear_pca", "tuned"): np.array([-60.0, -1.0, 25.0, 50.0]),
    }
    frame = pd.DataFrame({"adr_actual": np.zeros(n_rows)})
    for (variant, model_name), errors in errors_by_model.items():
        frame[f"{variant}_{model_name}_error"] = errors
    table = build_test_residual_summary(frame)
    assert list(table["variant"]) == ["linear", "linear", "linear_pca", "linear_pca"]
    assert list(table["model"]) == ["baseline", "tuned", "baseline", "tuned"]
    expected_columns = [
        "variant",
        "model",
        "n",
        "mean_error",
        "std_error",
        "min",
        "q1",
        "median",
        "q3",
        "max",
        "mae",
        "rmse",
    ]
    for threshold in LARGE_ERROR_THRESHOLDS:
        label = str(int(threshold))
        expected_columns.extend([f"n_abs_error_gt_{label}", f"share_abs_error_gt_{label}"])
    assert list(table.columns) == expected_columns

    row = table[(table["variant"] == "linear") & (table["model"] == "baseline")].iloc[0]
    errors = errors_by_model[("linear", "baseline")]
    assert int(row["n"]) == n_rows
    assert float(row["mean_error"]) == pytest.approx(float(np.mean(errors)))
    assert float(row["std_error"]) == pytest.approx(float(np.std(errors, ddof=0)))
    assert float(row["min"]) == pytest.approx(-25.0)
    assert float(row["q1"]) == pytest.approx(float(np.quantile(errors, 0.25)))
    assert float(row["median"]) == pytest.approx(float(np.quantile(errors, 0.50)))
    assert float(row["q3"]) == pytest.approx(float(np.quantile(errors, 0.75)))
    assert float(row["max"]) == pytest.approx(60.0)
    assert float(row["mae"]) == pytest.approx(float(np.mean(np.abs(errors))))
    assert float(row["rmse"]) == pytest.approx(float(np.sqrt(np.mean(np.square(errors)))))
    assert int(row["n_abs_error_gt_20"]) == 3
    assert float(row["share_abs_error_gt_20"]) == pytest.approx(0.75)
    assert int(row["n_abs_error_gt_50"]) == 1
    assert float(row["share_abs_error_gt_50"]) == pytest.approx(0.25)


def test_build_coefficients_table_maps_encoded_and_implied_numeric():
    _frame, _target, linear_ttr, pca_ttr = _synthetic_pipelines()
    table = build_coefficients_table({"linear": linear_ttr, "linear_pca": pca_ttr})
    assert list(table.columns) == [
        "variant",
        "model",
        "term_type",
        "feature",
        "original_feature",
        "coefficient",
        "abs_coefficient",
    ]
    assert set(table["variant"]) == {"linear", "linear_pca"}
    assert set(table["model"]) == {"tuned"}

    for variant, ttr in (("linear", linear_ttr), ("linear_pca", pca_ttr)):
        inner = ttr.regressor_
        model = inner.named_steps["model"]
        coefficients = np.asarray(model.coef_, dtype=float).ravel()
        encoded = table[(table["variant"] == variant) & (table["term_type"] == "encoded")]
        assert len(encoded) == len(coefficients)
        np.testing.assert_allclose(encoded["coefficient"].to_numpy(dtype=float), coefficients)
        np.testing.assert_allclose(encoded["abs_coefficient"].to_numpy(dtype=float), np.abs(coefficients))
        implied = table[(table["variant"] == variant) & (table["term_type"] == "implied_numeric")]
        assert list(implied["feature"]) == list(PCA_INPUT_FEATURES)

    linear_encoded = table[(table["variant"] == "linear") & (table["term_type"] == "encoded")].set_index("feature")[
        "coefficient"
    ]
    linear_implied = table[(table["variant"] == "linear") & (table["term_type"] == "implied_numeric")].set_index(
        "feature"
    )["coefficient"]
    assert float(linear_implied["LeadTime"]) == pytest.approx(float(linear_encoded["log__LeadTime"]))
    assert float(linear_implied["Adults"]) == pytest.approx(float(linear_encoded["num__Adults"]))

    pca_implied = table[(table["variant"] == "linear_pca") & (table["term_type"] == "implied_numeric")].set_index(
        "feature"
    )["coefficient"]
    inner = pca_ttr.regressor_
    preprocessor = inner.named_steps["preprocessor"]
    pca_step = preprocessor.named_transformers_["pca"].named_steps["pca"]
    components = np.asarray(pca_step.components_, dtype=float)
    encoded_pca = table[
        (table["variant"] == "linear_pca")
        & (table["term_type"] == "encoded")
        & (table["original_feature"] == "PCA(numeric)")
    ]
    component_coefficients = encoded_pca["coefficient"].to_numpy(dtype=float)
    expected = components.T @ component_coefficients
    actual = pca_implied.loc[list(PCA_INPUT_FEATURES)].to_numpy(dtype=float)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)

    linear_numeric = linear_implied.loc[list(PCA_INPUT_FEATURES)].to_numpy(dtype=float)
    np.testing.assert_allclose(actual, linear_numeric, rtol=1e-6, atol=1e-6)


def test_plot_alpha_curve(tmp_path):
    path = tmp_path / "01_alpha_curve.png"
    plot_alpha_curve(
        _search_results(),
        path,
        one_se_alphas={"linear": 1.0, "linear_pca": 1.0},
        title="CV (5 group folds, validation): test alpha curve",
    )
    _assert_png(path)


def test_plot_n_components_curve(tmp_path):
    path = tmp_path / "02_n_components_curve.png"
    plot_n_components_curve(
        _search_results(),
        path,
        title="CV (5 group folds, validation): test n_components curve",
    )
    _assert_png(path)


def test_plot_cv_baseline_vs_tuned(tmp_path):
    path = tmp_path / "03_cv_baseline_vs_tuned.png"
    plot_cv_baseline_vs_tuned(
        _cv_comparison(),
        path,
        title="CV (5 group folds, validation): test baseline vs tuned",
    )
    _assert_png(path)


def test_plot_cv_train_vs_validation(tmp_path):
    path = tmp_path / "04_cv_train_vs_validation.png"
    plot_cv_train_vs_validation(
        _cv_comparison(),
        path,
        title="CV (5 group folds, validation): test train vs validation",
    )
    _assert_png(path)


def test_plot_ranked_candidates(tmp_path):
    path = tmp_path / "05_ranked_candidates.png"
    plot_ranked_candidates(
        _search_results(),
        path,
        baseline_val_rmse={"linear": 9.5, "linear_pca": 9.5},
        title="CV (5 group folds, validation): test ranked candidates",
    )
    _assert_png(path)


def test_plot_pca_scree_cumulative(tmp_path):
    pca_table = pd.DataFrame(
        {
            "row_type": [
                "explained_variance",
                "explained_variance",
                "explained_variance",
                "cv_global_best_alpha",
            ],
            "component": ["pca0", "pca1", "pca2", ""],
            "explained_variance_ratio": [0.5, 0.3, 0.2, ""],
            "cumulative_explained_variance": [0.5, 0.8, 1.0, ""],
        }
    )
    path = tmp_path / "06_pca_scree_cumulative.png"
    plot_pca_scree_cumulative(pca_table, path)
    _assert_png(path)


def test_plot_actual_vs_predicted_oof(tmp_path):
    path = tmp_path / "07_actual_vs_predicted_oof.png"
    plot_actual_vs_predicted_oof(
        [10.0, 20.0, 30.0, 40.0],
        [11.0, 19.0, 31.0, 39.0],
        path,
        title="CV (5 group folds, validation): test actual vs predicted OOF",
    )
    _assert_png(path)


def test_plot_actual_vs_predicted_test(tmp_path):
    path = tmp_path / "08_actual_vs_predicted_test.png"
    plot_actual_vs_predicted_test(
        np.array([10.0, 20.0, 30.0, 40.0]),
        np.array([11.0, 19.0, 31.0, 39.0]),
        path,
        title="TEST (diagnostic, not used for selection): test actual vs predicted",
    )
    _assert_png(path)


def test_plot_test_residual_histogram(tmp_path):
    path = tmp_path / "09_test_residual_histogram.png"
    plot_test_residual_histogram(
        np.array([-5.0, -1.0, 0.0, 2.0, 7.0]),
        path,
        title="TEST (diagnostic, not used for selection): test residual histogram",
    )
    _assert_png(path)


def test_plot_residuals_vs_predicted(tmp_path):
    path = tmp_path / "10_residuals_vs_predicted.png"
    plot_residuals_vs_predicted(
        np.array([10.0, 20.0, 30.0, 40.0]),
        np.array([1.0, -1.0, 2.0, -2.0]),
        path,
        title="TEST (diagnostic, not used for selection): test residuals vs predicted",
    )
    _assert_png(path)


def test_plot_error_by_month(tmp_path):
    slice_table = pd.DataFrame(
        {
            "variant": ["linear"] * 12,
            "model": ["tuned"] * 12,
            "dimension": ["arrival_month"] * 12,
            "slice": [str(month) for month in range(1, 13)],
            "n_rows": [10] * 12,
            "mae": np.linspace(5.0, 8.0, 12),
            "rmse": [9.0] * 12,
            "bias": [0.1] * 12,
        }
    )
    path = tmp_path / "11_error_by_month.png"
    plot_error_by_month(
        slice_table,
        path,
        variant="linear",
        model="tuned",
        title="CV (5 group folds, validation): test error by month",
    )
    _assert_png(path)


def test_plot_coefficient_bars(tmp_path):
    raw = np.linspace(-10.0, 10.0, 20)
    coefficient_table = pd.DataFrame(
        {
            "variant": ["linear"] * 20,
            "model": ["tuned"] * 20,
            "term_type": ["encoded"] * 20,
            "feature": [f"feature_{index}" for index in range(20)],
            "original_feature": ["LeadTime"] * 20,
            "coefficient": raw,
            "abs_coefficient": np.abs(raw),
        }
    )
    path = tmp_path / "12_coefficients.png"
    plot_coefficient_bars(
        coefficient_table,
        path,
        variant="linear",
        model="tuned",
        term_type="encoded",
        top_n=15,
        title="FULL-TRAIN MODEL: test coefficient bars",
    )
    _assert_png(path)


def test_run_publish_copies_tables_and_figures_not_predictions(tmp_path):
    paths = RidgePaths(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        out_dir=tmp_path / "outputs",
    )
    paths.tables_dir.mkdir(parents=True)
    paths.figures_dir.mkdir(parents=True)
    paths.predictions_dir.mkdir(parents=True)
    (paths.tables_dir / "01_data_checks.csv").write_text("check,value\nx,1\n", encoding="utf-8")
    (paths.figures_dir / "01_alpha_curve.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 50)
    (paths.predictions_dir / "oof_predictions.csv").write_text("row_id,fold\n1,1\n", encoding="utf-8")
    result = run_publish(paths, logger=None)
    assert (paths.docs_results_tables_dir / "01_data_checks.csv").is_file()
    assert (paths.docs_results_figures_dir / "01_alpha_curve.png").is_file()
    assert not list(paths.docs_results_dir.rglob("oof_predictions.csv"))
    assert (paths.tables_dir / TABLE_TIMINGS).is_file()
    assert paths.run_manifest_path.is_file()
    assert result["tables"]
    assert result["figures"]