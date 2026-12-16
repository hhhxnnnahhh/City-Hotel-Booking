"""Training, tuning, evaluation and inference commands for the XGBoost ADR package."""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from .config import (
    ALLOWED_ARRIVAL_YEAR_MAX,
    ALLOWED_ARRIVAL_YEAR_MIN,
    EXAMPLE_RECORDS,
    GROUP_COLUMN,
    MODEL_FEATURES,
    N_ITER_DEFAULT,
    N_SPLITS,
    PREDICTIONS_PREFIX,
    PREDICTIONS_TEST,
    SEED,
    SEARCH_SPACE_SPEC,
    TABLE_BASELINE_CV_FOLDS,
    TABLE_CV_COMPARISON,
    TABLE_DATA_CHECKS,
    TABLE_FEATURE_INVENTORY,
    TABLE_MODEL_CONFIGS,
    TABLE_SEARCH_RESULTS,
    TABLE_SEARCH_SPACE,
    TABLE_TEST_METRICS,
    TABLE_TIMINGS,
    TABLE_TUNED_CV_FOLDS,
    TARGET_COLUMN,
    XgbPaths,
    ensure_output_dirs,
    make_paths,
    tune_output_paths,
)
from .data import (
    build_feature_inventory,
    get_preprocessor_feature_columns,
    load_preprocessing_config,
    load_preprocessor_template,
    load_test_raw,
    load_train_raw,
    make_group_kfold,
    prepare_inputs,
    split_features_target,
)
from .evaluation import (
    SCORING,
    build_cv_comparison_table,
    compute_metrics,
    cross_validate_to_fold_table,
    search_results_to_table,
    search_space_table,
    summarize_fold_table,
    build_test_metrics_table,
    upsert_timings_table,
    write_table,
)
from .logging_utils import (
    append_run_manifest,
    capture_stdout_to_logger,
    get_git_sha,
    get_logger,
    get_versions,
    iso_now,
    log_table,
    read_json,
    relative_display,
    timestamp_now,
    write_json,
)


def make_baseline_model() -> XGBRegressor:
    """Baseline model: hist tree method, seed 42, all cores; all other defaults."""
    return XGBRegressor(tree_method="hist", random_state=SEED, n_jobs=-1)


def build_pipeline(preprocessor_template: ColumnTransformer, model: XGBRegressor) -> Pipeline:
    """Clone the unfitted preprocessor template into a fresh pipeline."""
    return Pipeline(steps=[("preprocessor", clone(preprocessor_template)), ("model", model)])


def make_search_space() -> dict[str, Any]:
    from scipy.stats import loguniform, randint, uniform

    space: dict[str, Any] = {}
    for spec in SEARCH_SPACE_SPEC:
        name = spec["parameter"]
        distribution = spec["distribution"]
        low = float(spec["low"])
        high = float(spec["high"])
        if distribution == "randint":
            space[name] = randint(int(low), int(high))
        elif distribution == "loguniform":
            space[name] = loguniform(low, high)
        elif distribution == "uniform":
            space[name] = uniform(loc=low, scale=high - low)
        else:
            raise ValueError(f"Unsupported distribution {distribution!r} for {name}.")
    return space


def load_metadata(path: Path) -> dict[str, Any]:
    existing = read_json(path, default=None)
    return existing if isinstance(existing, dict) else {}


def save_metadata(path: Path, metadata: dict[str, Any]) -> None:
    write_json(path, metadata)


def _params_for_json(params: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, float) and math.isnan(value):
            cleaned[key] = "nan"
        elif isinstance(value, float) and math.isinf(value):
            cleaned[key] = str(value)
        else:
            cleaned[key] = value
    return cleaned


def _base_metadata(
    paths: XgbPaths,
    template: ColumnTransformer,
    preprocessing_config: dict[str, Any],
    train_rows: int,
) -> dict[str, Any]:
    return {
        "seed": SEED,
        "target": TARGET_COLUMN,
        "prediction_point": "booking creation",
        "model_features": list(MODEL_FEATURES),
        "n_model_features": len(MODEL_FEATURES),
        "train_rows": int(train_rows),
        "cv_scheme": {"type": "GroupKFold", "n_splits": N_SPLITS, "groups": GROUP_COLUMN, "shuffle": False},
        "preprocessing": {
            "config_path": relative_display(paths.preprocessing_config_path, paths.project_root),
            "config": preprocessing_config,
            "template_path": relative_display(paths.preprocessor_template_path, paths.project_root),
            "template_class": type(template).__name__,
            "input_columns": get_preprocessor_feature_columns(template),
        },
    }


def _model_params_row(model_label: str, model: XGBRegressor) -> dict[str, Any]:
    row: dict[str, Any] = {"model": model_label}
    params = model.get_params()
    for key in sorted(params):
        value = params[key]
        row[f"model__{key}"] = "" if value is None else value
    return row


def write_model_configs_table(paths: XgbPaths, tuned_model: Optional[XGBRegressor] = None) -> pd.DataFrame:
    rows = [_model_params_row("baseline", make_baseline_model())]
    if tuned_model is not None:
        rows.append(_model_params_row("tuned", tuned_model))
    table = pd.DataFrame(rows)
    write_table(table, paths.table(TABLE_MODEL_CONFIGS))
    return table


def build_test_predictions_frame(
    X_test: pd.DataFrame,
    y_test: Any,
    baseline_pred: Any,
    tuned_pred: Any,
) -> pd.DataFrame:
    """Test prediction table, extended with booking slice columns for report diagnostics."""
    actual = np.asarray(y_test, dtype=float)
    baseline = np.asarray(baseline_pred, dtype=float)
    tuned = np.asarray(tuned_pred, dtype=float)
    return pd.DataFrame({
        "row_id": np.arange(1, len(actual) + 1),
        "arrival_month": X_test["arrival_month"].astype(str).to_numpy(),
        "ArrivalDateYear": X_test["ArrivalDateYear"].to_numpy(),
        "MarketSegment": X_test["MarketSegment"].astype(str).to_numpy(),
        "CustomerType": X_test["CustomerType"].astype(str).to_numpy(),
        "adr_actual": actual,
        "pred_baseline": baseline,
        "pred_tuned": tuned,
        "error_baseline": baseline - actual,
        "error_tuned": tuned - actual,
    })


def run_check(paths: XgbPaths, logger: Optional[logging.Logger] = None) -> dict[str, Any]:
    logger = logger or get_logger()
    ensure_output_dirs(paths)
    started = time.perf_counter()
    train = load_train_raw(paths)
    preprocessing_config = load_preprocessing_config(paths)
    template = load_preprocessor_template(paths, logger)

    expected_columns = list(MODEL_FEATURES)
    template_columns = get_preprocessor_feature_columns(template)
    missing_in_template = [c for c in expected_columns if c not in template_columns]
    extra_in_template = [c for c in template_columns if c not in expected_columns]
    columns_match = template_columns == expected_columns

    train_missing = train.isna().sum()
    train_missing_total = int(train_missing.sum())
    missing_detail = ", ".join(f"{col}={int(cnt)}" for col, cnt in train_missing.items() if cnt > 0)

    test_header = pd.read_csv(paths.test_path, nrows=0, keep_default_na=False)
    test_columns = list(test_header.columns)
    test_columns_ok = (GROUP_COLUMN not in test_columns) and all(
        column in test_columns for column in expected_columns + [TARGET_COLUMN]
    )

    transform_ok = True
    transform_detail = ""
    try:
        sample = train.loc[:, expected_columns].head(5)
        transformed = template.transform(sample)
        transformed_frame = transformed if isinstance(transformed, pd.DataFrame) else pd.DataFrame(transformed)
        transformed_nan = int(transformed_frame.isna().sum().sum())
        transform_detail = (
            f"{transformed_frame.shape[0]} rows -> {transformed_frame.shape[1]} columns, "
            f"missing values after transform={transformed_nan}"
        )
    except Exception as exc:
        transform_ok = False
        transform_detail = f"{type(exc).__name__}: {exc}"

    rows = [
        {"check": "train_rows", "value": int(len(train)),
         "detail": relative_display(paths.train_path, paths.project_root)},
        {"check": "train_columns", "value": int(len(train.columns)),
         "detail": f"expected {len(expected_columns) + 2}: model features + {TARGET_COLUMN} + {GROUP_COLUMN}"},
        {"check": "train_missing_cells", "value": train_missing_total, "detail": missing_detail or "none"},
        {"check": "duplicate_groups", "value": int(train[GROUP_COLUMN].nunique()),
         "detail": f"unique values of {GROUP_COLUMN}"},
        {"check": "adr_min", "value": float(train[TARGET_COLUMN].min()), "detail": "train only"},
        {"check": "adr_max", "value": float(train[TARGET_COLUMN].max()), "detail": "train only"},
        {"check": "adr_mean", "value": float(train[TARGET_COLUMN].mean()), "detail": "train only"},
        {"check": "arrival_year_min", "value": int(pd.to_numeric(train["ArrivalDateYear"]).min()),
         "detail": f"allowed range starts at {ALLOWED_ARRIVAL_YEAR_MIN}"},
        {"check": "arrival_year_max", "value": int(pd.to_numeric(train["ArrivalDateYear"]).max()),
         "detail": f"allowed range ends at {ALLOWED_ARRIVAL_YEAR_MAX}"},
        {"check": "preprocessor_class", "value": type(template).__name__,
         "detail": relative_display(paths.preprocessor_template_path, paths.project_root)},
        {"check": "preprocessor_columns_match", "value": "yes" if columns_match else "no",
         "detail": f"missing={missing_in_template}; extra={extra_in_template}"},
        {"check": "preprocessor_transform_head", "value": "ok" if transform_ok else "failed",
         "detail": transform_detail},
        {"check": "test_file_header_ok", "value": "yes" if test_columns_ok else "no",
         "detail": f"header only, no target values read; columns={len(test_columns)}"},
        {"check": "preprocessing_config_loaded", "value": "yes" if preprocessing_config else "no",
         "detail": relative_display(paths.preprocessing_config_path, paths.project_root)},
    ]
    checks_table = pd.DataFrame(rows, columns=["check", "value", "detail"])
    write_table(checks_table, paths.table(TABLE_DATA_CHECKS))
    log_table(logger, checks_table, title="Data checks:")

    inventory = build_feature_inventory(template)
    write_table(inventory, paths.table(TABLE_FEATURE_INVENTORY))
    logger.info(f"Feature inventory written: {relative_display(paths.table(TABLE_FEATURE_INVENTORY), paths.project_root)}")
    logger.info(f"Feature inventory rows: {len(inventory)}")

    metadata = load_metadata(paths.metadata_path)
    metadata.update(_base_metadata(paths, template, preprocessing_config, len(train)))
    metadata["check"] = {
        "checked_at": iso_now(),
        "preprocessor_columns_match": bool(columns_match),
        "preprocessor_transform_ok": bool(transform_ok),
        "test_file_header_ok": bool(test_columns_ok),
    }
    save_metadata(paths.metadata_path, metadata)

    elapsed = time.perf_counter() - started
    append_run_manifest(paths.run_manifest_path, {
        "command": "check",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {"train_rows": int(len(train)), "n_features": len(expected_columns), "test_columns": len(test_columns)},
        "fit_times_seconds": {},
        "duration_seconds": elapsed,
        "outputs": [
            relative_display(paths.table(TABLE_DATA_CHECKS), paths.project_root),
            relative_display(paths.table(TABLE_FEATURE_INVENTORY), paths.project_root),
            relative_display(paths.metadata_path, paths.project_root),
        ],
    })
    if not columns_match:
        raise ValueError(
            "The preprocessor input columns do not match MODEL_FEATURES. "
            f"Missing in preprocessor: {missing_in_template}; extra in preprocessor: {extra_in_template}."
        )
    logger.info("Check passed.")
    return {"checks": checks_table, "inventory": inventory}


def _log_summary(logger: logging.Logger, title: str, summary: dict[str, float]) -> None:
    logger.info(title)
    logger.info(
        f"  train: MAE={summary['train_mae_mean']:.4f} +/- {summary['train_mae_std']:.4f} | "
        f"RMSE={summary['train_rmse_mean']:.4f} +/- {summary['train_rmse_std']:.4f} | "
        f"R2={summary['train_r2_mean']:.4f} +/- {summary['train_r2_std']:.4f}"
    )
    logger.info(
        f"  val:   MAE={summary['val_mae_mean']:.4f} +/- {summary['val_mae_std']:.4f} | "
        f"RMSE={summary['val_rmse_mean']:.4f} +/- {summary['val_rmse_std']:.4f} | "
        f"R2={summary['val_r2_mean']:.4f} +/- {summary['val_r2_std']:.4f}"
    )


def run_baseline(paths: XgbPaths, logger: Optional[logging.Logger] = None) -> dict[str, Any]:
    logger = logger or get_logger()
    ensure_output_dirs(paths)
    train = load_train_raw(paths)
    preprocessing_config = load_preprocessing_config(paths)
    template = load_preprocessor_template(paths, logger)
    template_columns = get_preprocessor_feature_columns(template)
    if template_columns != list(MODEL_FEATURES):
        raise ValueError("Preprocessor columns do not match MODEL_FEATURES. Run 'check' to see the details.")

    X, y = split_features_target(train)
    groups = train[GROUP_COLUMN]
    cv = make_group_kfold()

    pipeline = build_pipeline(template, make_baseline_model())
    logger.info(f"Running baseline GroupKFold CV ({N_SPLITS} folds, {len(train)} train rows)...")
    start = time.perf_counter()
    cv_result = cross_validate(
        pipeline, X, y, groups=groups, cv=cv, scoring=SCORING,
        return_train_score=True, n_jobs=1,
    )
    cv_seconds = time.perf_counter() - start

    fold_table = cross_validate_to_fold_table(cv_result)
    write_table(fold_table, paths.table(TABLE_BASELINE_CV_FOLDS))
    summary = summarize_fold_table(fold_table)
    log_table(logger, fold_table, title="Baseline CV folds:")
    _log_summary(logger, "Baseline CV summary (fold mean +/- std, ddof=0):", summary)

    final_pipeline = build_pipeline(template, make_baseline_model())
    logger.info(f"Fitting baseline on the full train set ({len(train)} rows)...")
    start = time.perf_counter()
    final_pipeline.fit(X, y)
    final_fit_seconds = time.perf_counter() - start
    joblib.dump(final_pipeline, paths.baseline_pipeline_path, compress=3)
    logger.info(f"Baseline pipeline saved: {relative_display(paths.baseline_pipeline_path, paths.project_root)}")

    write_model_configs_table(paths)
    logger.info(f"Model configurations written: {relative_display(paths.table(TABLE_MODEL_CONFIGS), paths.project_root)}")

    metadata = load_metadata(paths.metadata_path)
    metadata.update(_base_metadata(paths, template, preprocessing_config, len(train)))
    metadata["baseline"] = {
        "model_class": "XGBRegressor",
        "params": _params_for_json(final_pipeline.named_steps["model"].get_params()),
        "cv_summary": summary,
        "cv_seconds": cv_seconds,
        "final_fit_seconds": final_fit_seconds,
        "pipeline_path": relative_display(paths.baseline_pipeline_path, paths.project_root),
    }
    save_metadata(paths.metadata_path, metadata)

    timings = upsert_timings_table(
        paths.table(TABLE_TIMINGS),
        "baseline",
        [("cv_seconds", cv_seconds), ("final_fit_seconds", final_fit_seconds)],
    )
    log_table(logger, timings, title="Timings:")

    append_run_manifest(paths.run_manifest_path, {
        "command": "baseline",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {"train_rows": int(len(train)), "n_features": len(MODEL_FEATURES)},
        "fit_times_seconds": {"cv_seconds": cv_seconds, "final_fit_seconds": final_fit_seconds},
        "outputs": [
            relative_display(paths.table(TABLE_BASELINE_CV_FOLDS), paths.project_root),
            relative_display(paths.table(TABLE_MODEL_CONFIGS), paths.project_root),
            relative_display(paths.baseline_pipeline_path, paths.project_root),
            relative_display(paths.metadata_path, paths.project_root),
        ],
    })
    return metadata["baseline"]


def run_tune(
    paths: XgbPaths,
    n_iter: int = N_ITER_DEFAULT,
    overwrite: bool = False,
    logger: Optional[logging.Logger] = None,
) -> dict[str, Any]:
    logger = logger or get_logger()
    if int(n_iter) < 1:
        raise ValueError("--n-iter must be at least 1.")
    base_paths = paths
    paths = tune_output_paths(base_paths, n_iter, overwrite=overwrite)
    ensure_output_dirs(paths)
    search_is_full = int(n_iter) == N_ITER_DEFAULT
    if not search_is_full:
        mode = "main folders because --overwrite was given" if overwrite else "smoke subfolder"
        logger.info(
            f"Partial search: n_iter={int(n_iter)} (default {N_ITER_DEFAULT}); "
            f"artifacts go to {relative_display(paths.artifacts_dir, paths.project_root)}, "
            f"tables go to {relative_display(paths.out_dir, paths.project_root)} [{mode}]."
        )

    baseline_table_path = paths.table(TABLE_BASELINE_CV_FOLDS)
    if not baseline_table_path.is_file():
        baseline_table_path = base_paths.table(TABLE_BASELINE_CV_FOLDS)
    if not baseline_table_path.is_file():
        raise FileNotFoundError("Baseline CV results are missing. Run 'python -m src.regression.xgb baseline' first.")

    train = load_train_raw(paths)
    preprocessing_config = load_preprocessing_config(paths)
    template = load_preprocessor_template(paths, logger)
    if get_preprocessor_feature_columns(template) != list(MODEL_FEATURES):
        raise ValueError("Preprocessor columns do not match MODEL_FEATURES. Run 'check' to see the details.")

    X, y = split_features_target(train)
    groups = train[GROUP_COLUMN]
    cv = make_group_kfold()
    search_space = make_search_space()

    space_table = search_space_table()
    write_table(space_table, paths.table(TABLE_SEARCH_SPACE))
    log_table(logger, space_table, title="Search space:")

    estimator = build_pipeline(template, make_baseline_model())
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=search_space,
        n_iter=int(n_iter),
        scoring=SCORING,
        refit="rmse",
        cv=cv,
        n_jobs=1,
        random_state=SEED,
        return_train_score=True,
        verbose=2,
    )
    logger.info(
        f"Starting RandomizedSearchCV: n_iter={n_iter}, cv=GroupKFold({N_SPLITS}), "
        f"scoring={list(SCORING)}, refit='rmse'"
    )
    start = time.perf_counter()
    with capture_stdout_to_logger(logger):
        search.fit(X, y, groups=groups)
    search_seconds = time.perf_counter() - start
    best_pipeline = search.best_estimator_
    logger.info(f"Search finished in {search_seconds:.2f} s (includes the refit on the full train set).")

    joblib.dump(best_pipeline, paths.tuned_pipeline_path, compress=3)
    logger.info(f"Tuned pipeline saved: {relative_display(paths.tuned_pipeline_path, paths.project_root)}")

    results_table = search_results_to_table(search.cv_results_)
    write_table(results_table, paths.table(TABLE_SEARCH_RESULTS))
    compact_columns = [
        "rank", "model__n_estimators", "model__learning_rate", "model__max_depth",
        "model__min_child_weight", "model__subsample", "model__colsample_bytree",
        "model__reg_lambda", "model__reg_alpha", "val_mae", "val_rmse", "val_r2",
    ]
    log_table(
        logger,
        results_table.loc[:, compact_columns],
        title=f"Search results (top {min(10, len(results_table))} of {len(results_table)}, sorted by val RMSE):",
        max_rows=10,
    )
    logger.info(f"Best validation RMSE: {float(results_table.loc[0, 'val_rmse']):.4f}")
    logger.info(f"Best params: {search.best_params_}")

    logger.info("Re-running GroupKFold CV on the best configuration to get per-fold train/val scores...")
    start = time.perf_counter()
    tuned_cv_result = cross_validate(
        clone(best_pipeline), X, y, groups=groups, cv=cv, scoring=SCORING,
        return_train_score=True, n_jobs=1,
    )
    tuned_cv_seconds = time.perf_counter() - start
    tuned_fold_table = cross_validate_to_fold_table(tuned_cv_result)
    write_table(tuned_fold_table, paths.table(TABLE_TUNED_CV_FOLDS))
    tuned_summary = summarize_fold_table(tuned_fold_table)
    log_table(logger, tuned_fold_table, title="Tuned CV folds:")
    _log_summary(logger, "Tuned CV summary (fold mean +/- std, ddof=0):", tuned_summary)

    baseline_fold_table = pd.read_csv(baseline_table_path)
    comparison = build_cv_comparison_table(baseline_fold_table, tuned_fold_table)
    write_table(comparison, paths.table(TABLE_CV_COMPARISON))
    log_table(logger, comparison, title="CV comparison (baseline vs tuned):")

    write_model_configs_table(paths, tuned_model=best_pipeline.named_steps["model"])
    logger.info(f"Model configurations written: {relative_display(paths.table(TABLE_MODEL_CONFIGS), paths.project_root)}")

    timings = upsert_timings_table(
        paths.table(TABLE_TIMINGS),
        "tune",
        [("search_seconds", search_seconds), ("tuned_cv_seconds", tuned_cv_seconds)],
    )
    log_table(logger, timings, title="Timings:")

    metadata = load_metadata(paths.metadata_path)
    metadata.update(_base_metadata(paths, template, preprocessing_config, len(train)))
    metadata["n_iter"] = int(n_iter)
    metadata["search_is_full"] = bool(search_is_full)
    metadata["search_space"] = [dict(spec) for spec in SEARCH_SPACE_SPEC]
    metadata["tuning"] = {
        "search_type": "RandomizedSearchCV",
        "n_iter": int(n_iter),
        "search_is_full": bool(search_is_full),
        "random_state": SEED,
        "optimisation_metric": "rmse",
        "sklearn_scoring": dict(SCORING),
        "refit": "rmse",
        "best_params": dict(search.best_params_),
        "best_cv_val_rmse": float(results_table.loc[0, "val_rmse"]),
        "cv_summary": tuned_summary,
        "search_seconds": search_seconds,
        "tuned_cv_seconds": tuned_cv_seconds,
        "tuned_pipeline_path": relative_display(paths.tuned_pipeline_path, paths.project_root),
        "note": "best_estimator_ is already fitted on the full train set and is saved without another fit.",
    }
    save_metadata(paths.metadata_path, metadata)

    append_run_manifest(paths.run_manifest_path, {
        "command": "tune",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {"train_rows": int(len(train)), "n_features": len(MODEL_FEATURES)},
        "n_iter": int(n_iter),
        "search_is_full": bool(search_is_full),
        "settings": {
            "n_iter": int(n_iter),
            "search_is_full": bool(search_is_full),
            "refit": "rmse",
            "random_state": SEED,
        },
        "fit_times_seconds": {"search_seconds": search_seconds, "tuned_cv_seconds": tuned_cv_seconds},
        "outputs": [
            relative_display(paths.table(TABLE_SEARCH_SPACE), paths.project_root),
            relative_display(paths.table(TABLE_SEARCH_RESULTS), paths.project_root),
            relative_display(paths.table(TABLE_TUNED_CV_FOLDS), paths.project_root),
            relative_display(paths.table(TABLE_CV_COMPARISON), paths.project_root),
            relative_display(paths.tuned_pipeline_path, paths.project_root),
            relative_display(paths.metadata_path, paths.project_root),
        ],
    })
    return metadata["tuning"]


def run_evaluate(paths: XgbPaths, logger: Optional[logging.Logger] = None) -> dict[str, Any]:
    logger = logger or get_logger()
    ensure_output_dirs(paths)
    if not paths.baseline_pipeline_path.is_file():
        raise FileNotFoundError("Baseline pipeline is missing. Run 'python -m src.regression.xgb baseline' first.")
    if not paths.tuned_pipeline_path.is_file():
        raise FileNotFoundError("Tuned pipeline is missing. Run 'python -m src.regression.xgb tune' first.")

    train = load_train_raw(paths)
    test = load_test_raw(paths)
    template = load_preprocessor_template(paths, logger)
    X_train, y_train = split_features_target(train)
    X_test = test.loc[:, list(MODEL_FEATURES)].copy()
    y_test = test.loc[:, TARGET_COLUMN].astype(float).to_numpy()

    logger.info(f"Refitting baseline (fresh clone) on the full train set ({len(train)} rows)...")
    baseline_pipeline = build_pipeline(template, make_baseline_model())
    start = time.perf_counter()
    baseline_pipeline.fit(X_train, y_train)
    baseline_refit_seconds = time.perf_counter() - start

    logger.info(f"Loading tuned pipeline: {relative_display(paths.tuned_pipeline_path, paths.project_root)}")
    tuned_pipeline = joblib.load(paths.tuned_pipeline_path)

    start = time.perf_counter()
    baseline_pred = np.asarray(baseline_pipeline.predict(X_test), dtype=float)
    tuned_pred = np.asarray(tuned_pipeline.predict(X_test), dtype=float)
    predict_seconds = time.perf_counter() - start

    baseline_metrics = compute_metrics(y_test, baseline_pred)
    tuned_metrics = compute_metrics(y_test, tuned_pred)
    metrics_table = build_test_metrics_table({"baseline": baseline_metrics, "tuned": tuned_metrics})
    write_table(metrics_table, paths.table(TABLE_TEST_METRICS))
    log_table(logger, metrics_table, title="Final test metrics (test scored once, after all selection):")

    predictions = build_test_predictions_frame(X_test, y_test, baseline_pred, tuned_pred)
    predictions_path = paths.prediction_file(PREDICTIONS_TEST)
    write_table(predictions, predictions_path)
    logger.info(f"Test predictions written: {relative_display(predictions_path, paths.project_root)}")

    metadata = load_metadata(paths.metadata_path)
    metadata.update(_base_metadata(paths, template, load_preprocessing_config(paths), len(train)))
    metadata["test_results"] = {
        "test_rows": int(len(test)),
        "metrics": {"baseline": baseline_metrics, "tuned": tuned_metrics},
        "baseline_refit_seconds": baseline_refit_seconds,
        "predict_seconds": predict_seconds,
        "predictions_path": relative_display(predictions_path, paths.project_root),
        "evaluated_at": iso_now(),
        "note": "The test set is scored once here, after all model selection, and is not used for any decision.",
    }
    save_metadata(paths.metadata_path, metadata)

    timings = upsert_timings_table(
        paths.table(TABLE_TIMINGS),
        "evaluate",
        [("baseline_refit_seconds", baseline_refit_seconds), ("predict_seconds", predict_seconds)],
    )
    log_table(logger, timings, title="Timings:")

    append_run_manifest(paths.run_manifest_path, {
        "command": "evaluate",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {"train_rows": int(len(train)), "test_rows": int(len(test)), "n_features": len(MODEL_FEATURES)},
        "fit_times_seconds": {"baseline_refit_seconds": baseline_refit_seconds},
        "predict_seconds": predict_seconds,
        "outputs": [
            relative_display(paths.table(TABLE_TEST_METRICS), paths.project_root),
            relative_display(predictions_path, paths.project_root),
            relative_display(paths.metadata_path, paths.project_root),
        ],
    })
    return metadata["test_results"]


def load_inference_pipeline(
    paths: XgbPaths,
    logger: Optional[logging.Logger] = None,
) -> tuple[Pipeline, str]:
    """Load the tuned pipeline when it exists, otherwise the baseline pipeline."""
    logger = logger or get_logger()
    if paths.tuned_pipeline_path.is_file():
        path = paths.tuned_pipeline_path
        name = "tuned"
    elif paths.baseline_pipeline_path.is_file():
        path = paths.baseline_pipeline_path
        name = "baseline"
    else:
        raise FileNotFoundError(
            "No saved pipeline found. Run 'python -m src.regression.xgb baseline' (or 'tune') first."
        )
    pipeline = joblib.load(path)
    logger.info(f"Loaded {name} pipeline: {relative_display(path, paths.project_root)}")
    return pipeline, name


def predict_adr(
    records: list[dict[str, Any]],
    paths: Optional[XgbPaths] = None,
    logger: Optional[logging.Logger] = None,
    pipeline: Optional[Pipeline] = None,
) -> list[float]:
    """Predict ADR for records using a saved pipeline (tuned if available, else baseline)."""
    resolved_paths = paths if paths is not None else make_paths()
    if pipeline is None:
        pipeline, _ = load_inference_pipeline(resolved_paths, logger)
    features = prepare_inputs(records)
    predictions = np.asarray(pipeline.predict(features), dtype=float)
    return [float(value) for value in predictions.tolist()]


def _read_prediction_records(input_path: Path) -> list[dict[str, Any]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input JSON file not found: {input_path}")
    with input_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict) and "records" in payload:
        payload = payload["records"]
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list) or len(payload) == 0:
        raise ValueError(
            "Input JSON must be one object, a list of objects, or {'records': [...]} with at least one record."
        )
    for index, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Record {index} in {input_path} is not a JSON object.")
    return payload


def run_predict(
    paths: XgbPaths,
    example: bool = False,
    input_path: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
) -> dict[str, Any]:
    logger = logger or get_logger()
    ensure_output_dirs(paths)
    if example:
        records = [dict(record) for record in EXAMPLE_RECORDS]
        source = "EXAMPLE_RECORDS from config.py"
    else:
        if input_path is None:
            raise ValueError("Provide --example or --input <file.json>.")
        records = _read_prediction_records(Path(input_path))
        source = str(input_path)

    pipeline, model_name = load_inference_pipeline(paths, logger)
    features = prepare_inputs(records)
    start = time.perf_counter()
    predictions = np.asarray(pipeline.predict(features), dtype=float)
    predict_seconds = time.perf_counter() - start

    output_rows = [
        {"record_id": index, "predicted_adr": float(value)}
        for index, value in enumerate(predictions.tolist(), start=1)
    ]
    pipeline_path = paths.tuned_pipeline_path if model_name == "tuned" else paths.baseline_pipeline_path
    payload = {
        "timestamp": iso_now(),
        "model": model_name,
        "pipeline": relative_display(pipeline_path, paths.project_root),
        "source": source,
        "n_records": len(records),
        "records": records,
        "predictions": output_rows,
    }
    output_path = paths.prediction_file(f"{PREDICTIONS_PREFIX}{timestamp_now()}.json")
    write_json(output_path, payload)
    log_table(
        logger,
        pd.DataFrame({
            "record_id": [row["record_id"] for row in output_rows],
            "predicted_adr": [row["predicted_adr"] for row in output_rows],
        }),
        title=f"Predictions ({model_name} pipeline):",
    )
    logger.info(f"Predictions written: {relative_display(output_path, paths.project_root)}")

    upsert_timings_table(paths.table(TABLE_TIMINGS), "predict", [("predict_seconds", predict_seconds)])
    append_run_manifest(paths.run_manifest_path, {
        "command": "predict",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {"n_records": len(records)},
        "fit_times_seconds": {},
        "predict_seconds": predict_seconds,
        "outputs": [relative_display(output_path, paths.project_root)],
    })
    return payload