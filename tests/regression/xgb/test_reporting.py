"""Tests for out-of-fold predictions, slice diagnostics, importance and publish."""

from __future__ import annotations
from src.regression.xgb.data import make_group_kfold

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from src.regression.xgb.config import (
    FIGURE_ACTUAL_VS_PREDICTED_OOF,
    GROUP_COLUMN,
    MODEL_FEATURES,
    PREDICTIONS_OOF,
    PREDICTIONS_TEST,
    make_paths,
)
from src.regression.xgb.reporting import (
    build_error_by_slice_table,
    build_feature_importance_table,
    build_oof_predictions_table,
    compute_oof_predictions,
    map_encoded_to_original,
    run_publish,
)


def test_build_oof_predictions_table_columns_and_errors():
    raw = pd.DataFrame({
        "fold": [1, 2, 3],
        "adr_actual": [100.0, 50.0, 80.0],
        "pred_baseline": [110.0, 45.0, 80.0],
        "pred_tuned": [105.0, 55.0, 70.0],
    })
    table = build_oof_predictions_table(raw, pd.Series([7, 7, 8]))
    assert list(table.columns) == [
        "row_id", "fold", "dup_group", "adr_actual", "pred_baseline", "pred_tuned",
        "error_baseline", "error_tuned", "abs_error_baseline", "abs_error_tuned",
    ]
    assert list(table["row_id"]) == [1, 2, 3]
    assert table.loc[0, "error_tuned"] == pytest.approx(5.0)
    assert table.loc[1, "error_tuned"] == pytest.approx(5.0)
    assert table.loc[2, "error_tuned"] == pytest.approx(-10.0)
    assert table.loc[2, "abs_error_tuned"] == pytest.approx(10.0)
    assert table.loc[1, "error_baseline"] == pytest.approx(-5.0)
    assert table.loc[0, "abs_error_baseline"] == pytest.approx(10.0)
    with pytest.raises(ValueError):
        build_oof_predictions_table(raw, pd.Series([1, 2]))


def test_build_error_by_slice_toy():
    train = pd.DataFrame({
        "arrival_month": ["10", "2", "2", "10"],
        "MarketSegment": ["Direct", "Online TA", "Online TA", "Direct"],
        "ArrivalDateYear": [2016, 2015, 2015, 2017],
    })
    oof = pd.DataFrame({
        "adr_actual": [100.0, 50.0, 70.0, 80.0],
        "pred_tuned": [110.0, 55.0, 65.0, 90.0],
    })
    table = build_error_by_slice_table(oof, train)
    assert list(table.columns) == ["dimension", "slice", "n_rows", "mae", "rmse", "bias"]

    months = table[table["dimension"] == "arrival_month"]
    assert list(months["slice"]) == ["2", "10"]
    month_two = months[months["slice"] == "2"].iloc[0]
    assert int(month_two["n_rows"]) == 2
    assert float(month_two["mae"]) == pytest.approx(5.0)
    assert float(month_two["rmse"]) == pytest.approx(5.0)
    assert float(month_two["bias"]) == pytest.approx(0.0)
    month_ten = months[months["slice"] == "10"].iloc[0]
    assert float(month_ten["mae"]) == pytest.approx(10.0)
    assert float(month_ten["bias"]) == pytest.approx(10.0)

    segments = table[table["dimension"] == "market_segment"]
    assert set(segments["slice"]) == {"Direct", "Online TA"}
    assert int(segments["n_rows"].sum()) == 4
    years = table[table["dimension"] == "arrival_year"]
    assert list(years["slice"]) == ["2015", "2016", "2017"]
    bands = table[table["dimension"] == "adr_band"]
    assert len(bands) >= 1
    assert int(bands["n_rows"].sum()) == 4


def test_map_encoded_to_original_toy():
    frame = pd.DataFrame({
        "arrival_month": ["1", "2", "1", "3"],
        "Agent": ["9", "10", "9", "11"],
        "LeadTime": [1.0, 2.0, 3.0, 4.0],
    })
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", ["LeadTime"]),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["arrival_month", "Agent"]),
        ],
        verbose_feature_names_out=False,
    )
    preprocessor.fit(frame)
    encoded_names = [str(name) for name in preprocessor.get_feature_names_out()]
    mapping = map_encoded_to_original(preprocessor, encoded_names)
    assert len(mapping) == len(encoded_names)
    for name, original in zip(encoded_names, mapping):
        assert name == original or name.startswith(original + "_")
    assert mapping.count("LeadTime") == 1
    assert mapping.count("arrival_month") == 3
    assert mapping.count("Agent") == 3


def test_build_feature_importance_table_toy():
    table = build_feature_importance_table(
        ["arrival_month_1", "arrival_month_2", "LeadTime"],
        ["arrival_month", "arrival_month", "LeadTime"],
        [1.0, 3.0, 2.0],
    )
    assert list(table.columns) == ["level", "rank", "feature", "original_feature", "gain", "importance_share"]
    aggregated = table[table["level"] == "aggregated"]
    assert len(aggregated) == len(MODEL_FEATURES)
    by_feature = aggregated.set_index("feature")
    assert float(by_feature.loc["arrival_month", "gain"]) == pytest.approx(4.0)
    assert float(by_feature.loc["LeadTime", "gain"]) == pytest.approx(2.0)
    assert float(by_feature.loc["Country", "gain"]) == pytest.approx(0.0)
    assert int(by_feature.loc["arrival_month", "rank"]) == 1
    assert int(by_feature.loc["LeadTime", "rank"]) == 2
    assert float(aggregated["importance_share"].sum()) == pytest.approx(1.0)
    encoded = table[table["level"] == "encoded"]
    assert list(encoded["feature"]) == ["arrival_month_2", "LeadTime", "arrival_month_1"]
    assert float(encoded["importance_share"].sum()) == pytest.approx(1.0)


def test_compute_oof_predictions_uses_shared_folds(default_paths, train_sample):
    from src.regression.xgb.data import load_preprocessor_template, split_features_target

    template = load_preprocessor_template(default_paths)
    X, y = split_features_target(train_sample)
    groups = train_sample[GROUP_COLUMN]
    oof = compute_oof_predictions(X, y, groups, template, {"model__n_estimators": 5})
    assert len(oof) == len(train_sample)
    assert list(oof.columns) == ["fold", "adr_actual", "pred_baseline", "pred_tuned"]
    assert sorted(oof["fold"].unique().tolist()) == [1, 2, 3, 4, 5]
    assert not oof[["adr_actual", "pred_baseline", "pred_tuned"]].isna().any().any()
    assert np.isfinite(oof["pred_tuned"].to_numpy()).all()
    expected_folds = np.zeros(len(train_sample), dtype=int)
    cv = make_group_kfold()
    for fold_number, (_, val_idx) in enumerate(cv.split(X, y, groups=groups), start=1):
        expected_folds[val_idx] = fold_number
    assert oof["fold"].to_numpy().tolist() == expected_folds.tolist()
    np.testing.assert_allclose(oof["adr_actual"].to_numpy(), y.to_numpy(dtype=float))


def test_publish_copies_tables_and_figures_only(tmp_path):
    paths = make_paths(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        out_dir=tmp_path / "outputs",
        project_root=tmp_path,
    )
    paths.tables_dir.mkdir(parents=True)
    paths.figures_dir.mkdir(parents=True)
    paths.predictions_dir.mkdir(parents=True)
    (paths.tables_dir / "01_data_checks.csv").write_text("check,value\nrows,1\n", encoding="utf-8")
    (paths.figures_dir / FIGURE_ACTUAL_VS_PREDICTED_OOF).write_bytes(b"png")
    (paths.predictions_dir / PREDICTIONS_OOF).write_text("row_id\n1\n", encoding="utf-8")
    (paths.predictions_dir / PREDICTIONS_TEST).write_text("row_id\n1\n", encoding="utf-8")
    result = run_publish(paths)
    assert (paths.docs_results_tables_dir / "01_data_checks.csv").is_file()
    assert (paths.docs_results_figures_dir / FIGURE_ACTUAL_VS_PREDICTED_OOF).is_file()
    published_names = {path.name for path in paths.docs_results_dir.rglob("*") if path.is_file()}
    assert PREDICTIONS_OOF not in published_names
    assert PREDICTIONS_TEST not in published_names
    assert len(result["tables"]) == 1
    assert len(result["figures"]) == 1