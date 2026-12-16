"""Tiny end-to-end baseline run on 500 sampled train rows."""

from __future__ import annotations

import json

import joblib
import pandas as pd
import pytest

from src.regression.ridge.config import (
    EXAMPLE_RECORDS,
    TABLE_BASELINE_CV_FOLDS,
    TABLE_DIAGNOSTICS,
    TABLE_MODEL_CONFIGS,
    TABLE_PCA_EQUIVALENCE,
    TABLE_TIMINGS,
    make_paths,
)
from src.regression.ridge.data import prepare_inputs
from src.regression.ridge.logging_utils import close_logging, setup_logging
from src.regression.ridge.training import predict_adr, run_baseline


def _prepare_tmp_project(tmp_path, default_paths, train_sample):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train_sample.to_csv(data_dir / "train_raw_features.csv", index=False, encoding="utf-8")

    for name in ("preprocessor_linear.joblib", "preprocessor_linear_pca.joblib"):
        (data_dir / name).write_bytes((default_paths.data_dir / name).read_bytes())

    for name in ("preprocessing_config.json", "pca_preprocessing_config.json"):
        source = default_paths.data_dir / name
        if source.is_file():
            (data_dir / name).write_bytes(source.read_bytes())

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

    for variant in ("linear", "linear_pca"):
        assert (paths.artifacts_dir / f"{variant}_baseline_pipeline.joblib").is_file()

    assert paths.metadata_path.is_file()
    assert paths.run_manifest_path.is_file()
    assert log_path.is_file()
    assert log_path.read_text(encoding="utf-8").strip() != ""

    for table_name in (
        TABLE_MODEL_CONFIGS,
        TABLE_BASELINE_CV_FOLDS,
        TABLE_TIMINGS,
        TABLE_PCA_EQUIVALENCE,
        TABLE_DIAGNOSTICS,
    ):
        assert paths.table(table_name).is_file()

    folds = pd.read_csv(paths.table(TABLE_BASELINE_CV_FOLDS))
    assert list(folds.columns) == [
        "variant",
        "fold",
        "train_mae", "train_rmse", "train_r2",
        "val_mae", "val_rmse", "val_r2",
    ]
    fold_values = [str(value) for value in folds["fold"].tolist()]
    assert fold_values == ["1", "2", "3", "4", "5", "mean", "std"] * 2
    assert list(folds["variant"].unique()) == ["linear", "linear_pca"]

    pca_table = pd.read_csv(paths.table(TABLE_PCA_EQUIVALENCE))
    assert list(pca_table["passed"]) == ["yes"]

    metadata = json.loads(paths.metadata_path.read_text(encoding="utf-8"))
    assert metadata["seed"] == 42
    assert metadata["cv_scheme"]["type"] == "GroupKFold"
    assert set(metadata["baseline"].keys()) == {"linear", "linear_pca"}
    assert metadata["pca_equivalence"]["passed"] is True

    manifest = json.loads(paths.run_manifest_path.read_text(encoding="utf-8"))
    assert manifest["runs"][-1]["command"] == "baseline"

    records = [dict(record) for record in EXAMPLE_RECORDS]
    for variant in ("linear", "linear_pca"):
        pipeline_path = paths.artifacts_dir / f"{variant}_baseline_pipeline.joblib"
        pipeline = joblib.load(pipeline_path)
        expected = pipeline.predict(prepare_inputs(records))
        actual = predict_adr(
            records,
            paths=paths,
            variant=variant,
            model_name="baseline",
        )
        assert len(actual) == len(EXAMPLE_RECORDS)
        for got, want in zip(actual, expected):
            assert float(got) == pytest.approx(float(want))