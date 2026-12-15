"""Tiny end-to-end baseline run on 500 sampled train rows."""

from __future__ import annotations

import json

import joblib
import pandas as pd
import pytest

from src.regression.xgb.config import (
    EXAMPLE_RECORDS,
    TABLE_BASELINE_CV_FOLDS,
    TABLE_MODEL_CONFIGS,
    TABLE_TIMINGS,
    make_paths,
)
from src.regression.xgb.data import prepare_inputs
from src.regression.xgb.logging_utils import close_logging, setup_logging
from src.regression.xgb.training import predict_adr, run_baseline


def _prepare_tmp_project(tmp_path, default_paths, train_sample):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train_sample.to_csv(data_dir / "train_raw_features.csv", index=False, encoding="utf-8")
    (data_dir / "preprocessor_tree.joblib").write_bytes(
        default_paths.preprocessor_template_path.read_bytes()
    )
    if default_paths.preprocessing_config_path.is_file():
        (data_dir / "preprocessing_config.json").write_bytes(
            default_paths.preprocessing_config_path.read_bytes()
        )
    return make_paths(
        data_dir=data_dir,
        artifacts_dir=tmp_path / "artifacts",
        out_dir=tmp_path / "outputs",
        project_root=tmp_path,
    )


def test_baseline_end_to_end(tmp_path, default_paths, train_sample):
    paths = _prepare_tmp_project(tmp_path, default_paths, train_sample)
    logger, log_path = setup_logging("baseline", paths.logs_dir)
    try:
        run_baseline(paths, logger=logger)
    finally:
        close_logging(logger)

    assert paths.baseline_pipeline_path.is_file()
    assert paths.metadata_path.is_file()
    assert paths.run_manifest_path.is_file()
    assert log_path.is_file()
    assert log_path.read_text(encoding="utf-8").strip() != ""

    for table_name in (TABLE_MODEL_CONFIGS, TABLE_BASELINE_CV_FOLDS, TABLE_TIMINGS):
        assert paths.table(table_name).is_file()

    folds = pd.read_csv(paths.table(TABLE_BASELINE_CV_FOLDS))
    assert list(folds.columns) == [
        "fold", "train_mae", "train_rmse", "train_r2", "val_mae", "val_rmse", "val_r2",
    ]
    fold_values = [str(value) for value in folds["fold"].tolist()]
    assert fold_values[:5] == ["1", "2", "3", "4", "5"]
    assert fold_values[5:] == ["mean", "std"]

    metadata = json.loads(paths.metadata_path.read_text(encoding="utf-8"))
    assert metadata["seed"] == 42
    assert metadata["cv_scheme"]["type"] == "GroupKFold"
    assert "baseline" in metadata

    manifest = json.loads(paths.run_manifest_path.read_text(encoding="utf-8"))
    assert manifest["runs"][-1]["command"] == "baseline"

    pipeline = joblib.load(paths.baseline_pipeline_path)
    records = [dict(record) for record in EXAMPLE_RECORDS]
    expected = pipeline.predict(prepare_inputs(records))
    actual = predict_adr(records, paths=paths)
    assert len(actual) == len(EXAMPLE_RECORDS)
    for got, want in zip(actual, expected):
        assert float(got) == pytest.approx(float(want))