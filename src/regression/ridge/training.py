"""Training, tuning, evaluation and inference commands for the Ridge ADR package."""

from __future__ import annotations

import inspect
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
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from . import config as config_module
from .config import (
    EXAMPLE_RECORDS,
    GROUP_COLUMN,
    MODEL_FEATURES,
    N_SPLITS,
    SEED,
    TARGET_COLUMN,
    RidgePaths,
    ensure_output_dirs,
    make_alpha_grid,
    make_paths,
    search_space_rows,
)
from .data import (
    build_feature_inventory,
    get_preprocessor_feature_columns,
    load_pca_config,
    load_preprocessing_config,
    load_preprocessor_template,
    load_test_raw,
    load_train_raw,
    make_group_kfold,
    prepare_inputs,
    split_features_target,
)
from .evaluation import (
    DIAGNOSTICS_COLUMNS,
    FOLD_COLUMNS,
    METRIC_NAMES,
    NEGATED_METRICS,
    PCA_EQUIVALENCE_COLUMNS,
    SCORING,
    build_cv_comparison_table,
    build_pca_equivalence_table,
    build_test_metrics_table,
    compute_metrics,
    cross_validate_to_fold_table,
    search_results_to_table,
    search_space_table,
    summarize_fold_table,
    upsert_diagnostics_table,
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

VARIANTS: tuple[str, ...] = tuple(
    getattr(config_module, "VARIANTS", ("linear", "linear_pca"))
)

BASELINE_ALPHA = float(getattr(config_module, "BASELINE_ALPHA", 1.0))
BASELINE_SOLVER = str(getattr(config_module, "BASELINE_SOLVER", "cholesky"))
BASELINE_PCA_COMPONENTS = int(
    getattr(
        config_module,
        "BASELINE_PCA_COMPONENTS",
        getattr(config_module, "PCA_DEFAULT_COMPONENTS", 6),
    )
)

SOLVER_CHECK_TOLERANCE = float(getattr(config_module, "SOLVER_CHECK_TOLERANCE", 1e-6))
PCA_EQUIVALENCE_TOLERANCE = float(getattr(config_module, "PCA_EQUIVALENCE_TOLERANCE", 1e-6))
DEPLOY_TIE_TOLERANCE = float(getattr(config_module, "DEPLOY_TIE_TOLERANCE", 1e-9))
PCA_COMPONENT_OPTIONS: tuple[int, ...] = tuple(
    int(value) for value in getattr(config_module, "PCA_COMPONENT_OPTIONS", (3, 4, 5, 6))
)

TABLE_DATA_CHECKS = getattr(config_module, "TABLE_DATA_CHECKS", "01_data_checks.csv")
TABLE_FEATURE_INVENTORY = getattr(config_module, "TABLE_FEATURE_INVENTORY", "02_feature_inventory.csv")
TABLE_MODEL_CONFIGS = getattr(config_module, "TABLE_MODEL_CONFIGS", "03_model_configs.csv")
TABLE_BASELINE_CV_FOLDS = getattr(config_module, "TABLE_BASELINE_CV_FOLDS", "04_baseline_cv_folds.csv")
TABLE_SEARCH_SPACE = getattr(config_module, "TABLE_SEARCH_SPACE", "05_search_space.csv")
TABLE_SEARCH_RESULTS = getattr(config_module, "TABLE_SEARCH_RESULTS", "06_search_results.csv")
TABLE_TUNED_CV_FOLDS = getattr(config_module, "TABLE_TUNED_CV_FOLDS", "07_tuned_cv_folds.csv")
TABLE_CV_COMPARISON = getattr(config_module, "TABLE_CV_COMPARISON", "08_cv_comparison.csv")
TABLE_TEST_METRICS = getattr(config_module, "TABLE_TEST_METRICS", "09_test_metrics.csv")
TABLE_TIMINGS = getattr(config_module, "TABLE_TIMINGS", "12_timings.csv")
TABLE_PCA_EQUIVALENCE = getattr(config_module, "TABLE_PCA_EQUIVALENCE", "13_pca_equivalence.csv")
TABLE_DIAGNOSTICS = getattr(config_module, "TABLE_DIAGNOSTICS", "14_diagnostics.csv")
TABLE_PCA_EXPLAINED_VARIANCE = getattr(
    config_module, "TABLE_PCA_EXPLAINED_VARIANCE", "15_pca_explained_variance.csv"
)

PREDICTIONS_TEST = getattr(config_module, "PREDICTIONS_TEST", "test_predictions.csv")
PREDICTIONS_PREFIX = getattr(config_module, "PREDICTIONS_PREFIX", "predictions_")

ALPHA_PARAMETER = "regressor__model__alpha"
PCA_COMPONENTS_PARAMETER = "regressor__preprocessor__pca__pca__n_components"
DEFAULT_VARIANT = "linear"
DEFAULT_MODEL = "tuned"

PCA_EXPLAINED_VARIANCE_COLUMNS: tuple[str, ...] = (
    "row_type",
    "component",
    "explained_variance_ratio",
    "cumulative_explained_variance",
    "loading_LeadTime",
    "loading_total_nights",
    "loading_Adults",
    "loading_Children",
    "loading_Babies",
    "loading_ArrivalDateYear",
    "alpha",
    "n_components",
    "val_mae",
    "val_rmse",
    "val_r2",
    "detail",
)


def _pipeline_path(paths: RidgePaths, variant: str, model_name: str) -> Path:
    return paths.artifacts_dir / f"{variant}_{model_name}_pipeline.joblib"


def _load_templates(
    paths: RidgePaths,
    logger: logging.Logger,
) -> dict[str, Any]:
    return {
        variant: load_preprocessor_template(paths, variant, logger=logger)
        for variant in VARIANTS
    }


def _build_feature_inventory(templates: dict[str, Any]) -> pd.DataFrame:
    """Call data.build_feature_inventory with either supported signature."""
    parameters = list(inspect.signature(build_feature_inventory).parameters)
    if len(parameters) >= 2:
        return build_feature_inventory(templates["linear"], templates["linear_pca"])
    return build_feature_inventory(templates)


def _make_estimator(
    template: Any,
    variant: str,
    alpha: float = BASELINE_ALPHA,
    solver: str = BASELINE_SOLVER,
    n_components: Optional[int] = None,
) -> TransformedTargetRegressor:
    inner = Pipeline(steps=[
        ("preprocessor", clone(template)),
        ("model", Ridge(alpha=float(alpha), solver=solver)),
    ])
    estimator = TransformedTargetRegressor(
        regressor=inner,
        func=np.sqrt,
        inverse_func=np.square,
        check_inverse=False,
    )
    if variant == "linear_pca":
        components = BASELINE_PCA_COMPONENTS if n_components is None else int(n_components)
        estimator.set_params(**{PCA_COMPONENTS_PARAMETER: components})
    return estimator


def make_baseline_estimator(template: Any, variant: str) -> TransformedTargetRegressor:
    """Baseline estimator: Ridge(alpha=1.0, solver='cholesky')."""
    return _make_estimator(
        template,
        variant,
        alpha=BASELINE_ALPHA,
        solver=BASELINE_SOLVER,
        n_components=BASELINE_PCA_COMPONENTS if variant == "linear_pca" else None,
    )


def _make_search_grid(variant: str) -> dict[str, list[Any]]:
    alphas = [float(value) for value in make_alpha_grid()]
    if variant == "linear":
        return {ALPHA_PARAMETER: alphas}
    if variant == "linear_pca":
        return {
            ALPHA_PARAMETER: alphas,
            PCA_COMPONENTS_PARAMETER: list(PCA_COMPONENT_OPTIONS),
        }
    raise ValueError(f"Unknown variant: {variant}")


def _extract_param(params: dict[str, Any], suffix: str) -> Any:
    for key, value in params.items():
        if key == suffix or key.endswith(suffix):
            return value
    return None


def _params_for_json(params: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, float) and math.isnan(value):
            cleaned[key] = "nan"
        elif isinstance(value, float) and math.isinf(value):
            cleaned[key] = str(value)
        elif callable(value):
            cleaned[key] = getattr(value, "__name__", str(value))
        else:
            cleaned[key] = value
    return cleaned


def _base_metadata(
    paths: RidgePaths,
    templates: dict[str, Any],
    preprocessing_config: dict[str, Any],
    pca_config: dict[str, Any],
    train_rows: int,
) -> dict[str, Any]:
    template_info: dict[str, Any] = {}
    for variant in VARIANTS:
        template = templates[variant]
        template_path = paths.data_dir / f"preprocessor_{variant}.joblib"
        template_info[variant] = {
            "path": relative_display(template_path, paths.project_root),
            "template_class": type(template).__name__,
            "input_columns": get_preprocessor_feature_columns(template),
        }

    return {
        "seed": int(SEED),
        "target": TARGET_COLUMN,
        "prediction_point": "booking creation",
        "variants": list(VARIANTS),
        "model_features": list(MODEL_FEATURES),
        "n_model_features": len(MODEL_FEATURES),
        "train_rows": int(train_rows),
        "cv_scheme": {
            "type": "GroupKFold",
            "n_splits": int(N_SPLITS),
            "groups": GROUP_COLUMN,
            "shuffle": False,
        },
        "preprocessing": {
            "config_path": relative_display(
                paths.data_dir / "preprocessing_config.json", paths.project_root
            ),
            "config": preprocessing_config,
            "pca_config_path": relative_display(
                paths.data_dir / "pca_preprocessing_config.json", paths.project_root
            ),
            "pca_config": pca_config,
            "templates": template_info,
        },
    }


def _model_params_row(variant: str, model_label: str, estimator: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"variant": variant, "model": model_label}
    params = estimator.get_params()
    for key in sorted(params):
        value = params[key]
        if callable(value):
            value = getattr(value, "__name__", str(value))
        elif value is None:
            value = ""
        row[key] = value
    return row


def write_model_configs_table(
    paths: RidgePaths,
    templates: dict[str, Any],
    tuned_estimators: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        rows.append(_model_params_row(variant, "baseline", make_baseline_estimator(templates[variant], variant)))
    if tuned_estimators is not None:
        for variant in VARIANTS:
            rows.append(_model_params_row(variant, "tuned", tuned_estimators[variant]))

    table = pd.DataFrame(rows)
    preferred = ["variant", "model"]
    other_columns = [column for column in table.columns if column not in preferred]
    table = table.loc[:, preferred + other_columns]
    write_table(table, paths.table(TABLE_MODEL_CONFIGS))
    return table


def _load_metadata(path: Path) -> dict[str, Any]:
    existing = read_json(path, default=None)
    return existing if isinstance(existing, dict) else {}


def _save_metadata(path: Path, metadata: dict[str, Any]) -> None:
    write_json(path, metadata)


def predict_sqrt_scale(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    """Predict on the sqrt(ADR) scale used inside TransformedTargetRegressor."""
    if hasattr(estimator, "regressor_"):
        inner = estimator.regressor_
        preprocessor = inner.named_steps["preprocessor"]
        model = inner.named_steps["model"]
        transformed = preprocessor.transform(X)
        return np.asarray(model.predict(transformed), dtype=float)
    predicted = np.asarray(estimator.predict(X), dtype=float)
    return np.sqrt(np.maximum(predicted, 0.0))


def _collect_oof_predictions(
    estimators: list[Any],
    X: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    oof_adr = np.full(len(X), np.nan, dtype=float)
    oof_sqrt = np.full(len(X), np.nan, dtype=float)
    for estimator, (_, val_indices) in zip(estimators, splits):
        X_val = X.iloc[val_indices]
        oof_adr[val_indices] = np.asarray(estimator.predict(X_val), dtype=float)
        oof_sqrt[val_indices] = predict_sqrt_scale(estimator, X_val)
    if np.isnan(oof_adr).any() or np.isnan(oof_sqrt).any():
        raise ValueError("OOF predictions contain missing values.")
    return oof_adr, oof_sqrt


def _run_cv(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cv: Any,
) -> dict[str, Any]:
    return cross_validate(
        estimator,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=SCORING,
        return_train_score=True,
        return_estimator=True,
        n_jobs=1,
    )


def _try_transform(template: Any, X: pd.DataFrame) -> tuple[bool, str]:
    try:
        sample = X.head(min(500, len(X))).copy()
        transformed = clone(template).fit_transform(sample)
        shape = getattr(transformed, "shape", "unknown")
        return True, f"fit_transform ok, output shape={shape}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def run_check(paths: RidgePaths, logger: Optional[logging.Logger] = None) -> dict[str, Any]:
    logger = logger or get_logger()
    ensure_output_dirs(paths)
    started = time.perf_counter()

    train = load_train_raw(paths)
    preprocessing_config = load_preprocessing_config(paths)
    pca_config = load_pca_config(paths)
    templates = _load_templates(paths, logger)

    expected_columns = list(MODEL_FEATURES)
    template_columns: dict[str, list[str]] = {}
    columns_match: dict[str, bool] = {}
    missing_in_template: dict[str, list[str]] = {}
    extra_in_template: dict[str, list[str]] = {}

    for variant in VARIANTS:
        columns = get_preprocessor_feature_columns(templates[variant])
        template_columns[variant] = columns
        missing_in_template[variant] = [name for name in expected_columns if name not in columns]
        extra_in_template[variant] = [name for name in columns if name not in expected_columns]
        columns_match[variant] = columns == expected_columns

    train_missing = train.isna().sum()
    train_missing_total = int(train_missing.sum())
    missing_detail = ", ".join(
        f"{column}={int(count)}" for column, count in train_missing.items() if count > 0
    )

    test_header = pd.read_csv(paths.test_path, nrows=0, keep_default_na=False)
    test_columns = list(test_header.columns)
    test_columns_ok = (GROUP_COLUMN not in test_columns) and all(
        column in test_columns for column in list(MODEL_FEATURES) + [TARGET_COLUMN]
    )

    rows: list[dict[str, Any]] = [
        {
            "check": "train_rows",
            "variant": "",
            "value": int(len(train)),
            "detail": relative_display(paths.train_path, paths.project_root),
        },
        {
            "check": "train_columns",
            "variant": "",
            "value": int(len(train.columns)),
            "detail": f"expected {len(expected_columns) + 2}: model features + {TARGET_COLUMN} + {GROUP_COLUMN}",
        },
        {
            "check": "train_missing_cells",
            "variant": "",
            "value": train_missing_total,
            "detail": missing_detail or "none",
        },
        {
            "check": "duplicate_groups",
            "variant": "",
            "value": int(train[GROUP_COLUMN].nunique()),
            "detail": f"unique values of {GROUP_COLUMN}",
        },
        {
            "check": "adr_min",
            "variant": "",
            "value": float(train[TARGET_COLUMN].min()),
            "detail": "train only",
        },
        {
            "check": "adr_max",
            "variant": "",
            "value": float(train[TARGET_COLUMN].max()),
            "detail": "train only",
        },
        {
            "check": "adr_mean",
            "variant": "",
            "value": float(train[TARGET_COLUMN].mean()),
            "detail": "train only",
        },
        {
            "check": "test_file_header_ok",
            "variant": "",
            "value": "yes" if test_columns_ok else "no",
            "detail": f"header only, no target values read; columns={len(test_columns)}",
        },
        {
            "check": "preprocessing_config_loaded",
            "variant": "",
            "value": "yes" if preprocessing_config else "no",
            "detail": relative_display(
                paths.data_dir / "preprocessing_config.json", paths.project_root
            ),
        },
        {
            "check": "pca_config_loaded",
            "variant": "",
            "value": "yes" if pca_config else "no",
            "detail": relative_display(
                paths.data_dir / "pca_preprocessing_config.json", paths.project_root
            ),
        },
    ]

    X, _ = split_features_target(train)
    transform_ok: dict[str, bool] = {}
    transform_detail: dict[str, str] = {}

    for variant in VARIANTS:
        template = templates[variant]
        ok, detail = _try_transform(template, X)
        transform_ok[variant] = ok
        transform_detail[variant] = detail
        rows.append({
            "check": "preprocessor_columns_match",
            "variant": variant,
            "value": "yes" if columns_match[variant] else "no",
            "detail": (
                f"template_columns={len(template_columns[variant])}; "
                f"missing={missing_in_template[variant]}; extra={extra_in_template[variant]}"
            ),
        })
        rows.append({
            "check": "preprocessor_transform_head",
            "variant": variant,
            "value": "ok" if ok else "failed",
            "detail": detail,
        })

    checks_table = pd.DataFrame(rows, columns=["check", "variant", "value", "detail"])
    write_table(checks_table, paths.table(TABLE_DATA_CHECKS))
    log_table(logger, checks_table, title="Data checks:")

    inventory = _build_feature_inventory(templates)
    write_table(inventory, paths.table(TABLE_FEATURE_INVENTORY))
    logger.info(
        f"Feature inventory written: "
        f"{relative_display(paths.table(TABLE_FEATURE_INVENTORY), paths.project_root)}"
    )
    logger.info(f"Feature inventory rows: {len(inventory)}")

    metadata = _load_metadata(paths.metadata_path)
    metadata.update(_base_metadata(paths, templates, preprocessing_config, pca_config, len(train)))
    metadata["check"] = {
        "checked_at": iso_now(),
        "preprocessor_columns_match": columns_match,
        "preprocessor_transform_ok": transform_ok,
        "test_file_header_ok": bool(test_columns_ok),
    }
    _save_metadata(paths.metadata_path, metadata)

    elapsed = time.perf_counter() - started
    append_run_manifest(paths.run_manifest_path, {
        "command": "check",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {
            "train_rows": int(len(train)),
            "n_features": len(expected_columns),
            "test_columns": len(test_columns),
        },
        "fit_times_seconds": {},
        "duration_seconds": elapsed,
        "outputs": [
            relative_display(paths.table(TABLE_DATA_CHECKS), paths.project_root),
            relative_display(paths.table(TABLE_FEATURE_INVENTORY), paths.project_root),
            relative_display(paths.metadata_path, paths.project_root),
        ],
    })

    mismatched = [variant for variant in VARIANTS if not columns_match[variant]]
    if mismatched:
        details = "; ".join(
            f"{variant}: missing={missing_in_template[variant]}, extra={extra_in_template[variant]}"
            for variant in mismatched
        )
        raise ValueError(
            "The preprocessor input columns do not match MODEL_FEATURES. " + details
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


def run_baseline(paths: RidgePaths, logger: Optional[logging.Logger] = None) -> dict[str, Any]:
    logger = logger or get_logger()
    ensure_output_dirs(paths)

    train = load_train_raw(paths)
    preprocessing_config = load_preprocessing_config(paths)
    pca_config = load_pca_config(paths)
    templates = _load_templates(paths, logger)

    for variant in VARIANTS:
        if get_preprocessor_feature_columns(templates[variant]) != list(MODEL_FEATURES):
            raise ValueError(
                f"Preprocessor columns for {variant} do not match MODEL_FEATURES. "
                "Run 'check' to see the details."
            )

    X, y = split_features_target(train)
    groups = train[GROUP_COLUMN]
    cv = make_group_kfold()
    splits = list(cv.split(X, y, groups))

    fold_tables: list[pd.DataFrame] = []
    summaries: dict[str, dict[str, float]] = {}
    diagnostics: list[dict[str, Any]] = []
    oof_adr: dict[str, np.ndarray] = {}
    oof_sqrt: dict[str, np.ndarray] = {}
    cv_seconds: dict[str, float] = {}
    solver_check_seconds = 0.0
    solver_failures: list[str] = []

    logger.info(f"Running baseline GroupKFold CV ({N_SPLITS} folds, {len(train)} train rows)...")

    for variant in VARIANTS:
        estimator = make_baseline_estimator(templates[variant], variant)
        start = time.perf_counter()
        cv_result = _run_cv(estimator, X, y, groups, cv)
        cv_seconds[variant] = time.perf_counter() - start

        fold_table = cross_validate_to_fold_table(cv_result, variant=variant)
        fold_tables.append(fold_table)
        summary = summarize_fold_table(fold_table, variant=variant)
        summaries[variant] = summary
        log_table(logger, fold_table, title=f"Baseline CV folds ({variant}):")
        _log_summary(
            logger,
            f"Baseline CV summary ({variant}, fold mean +/- std, ddof=0):",
            summary,
        )

        estimators = list(cv_result["estimator"])
        adr_pred, sqrt_pred = _collect_oof_predictions(estimators, X, splits)
        oof_adr[variant] = adr_pred
        oof_sqrt[variant] = sqrt_pred

        start = time.perf_counter()
        fold_train_indices, fold_val_indices = splits[0]
        X_fold_train = X.iloc[fold_train_indices]
        y_fold_train = y.iloc[fold_train_indices]
        X_fold_val = X.iloc[fold_val_indices]

        cholesky_estimator = estimators[0]
        svd_estimator = _make_estimator(
            templates[variant],
            variant,
            alpha=BASELINE_ALPHA,
            solver="svd",
            n_components=BASELINE_PCA_COMPONENTS if variant == "linear_pca" else None,
        )
        svd_estimator.fit(X_fold_train, y_fold_train)

        chol_adr = np.asarray(cholesky_estimator.predict(X_fold_val), dtype=float)
        svd_adr = np.asarray(svd_estimator.predict(X_fold_val), dtype=float)
        chol_sqrt = predict_sqrt_scale(cholesky_estimator, X_fold_val)
        svd_sqrt = predict_sqrt_scale(svd_estimator, X_fold_val)
        max_diff_sqrt = float(np.max(np.abs(chol_sqrt - svd_sqrt)))
        max_diff_adr = float(np.max(np.abs(chol_adr - svd_adr)))
        solver_check_seconds += time.perf_counter() - start

        solver_passed = (
            max_diff_sqrt <= SOLVER_CHECK_TOLERANCE
            and max_diff_adr <= SOLVER_CHECK_TOLERANCE
        )
        if not solver_passed:
            solver_failures.append(
                f"{variant}: sqrt max diff={max_diff_sqrt:.3e}, "
                f"ADR max diff={max_diff_adr:.3e}, tolerance={SOLVER_CHECK_TOLERANCE:.3e}"
            )

        diagnostics.extend([
            {
                "variant": variant,
                "model": "baseline",
                "diagnostic": "solver_cholesky_vs_svd_fold1_max_abs_diff_sqrt",
                "value": max_diff_sqrt,
                "detail": f"fold 1 validation rows; tolerance={SOLVER_CHECK_TOLERANCE:.3e}",
            },
            {
                "variant": variant,
                "model": "baseline",
                "diagnostic": "solver_cholesky_vs_svd_fold1_max_abs_diff_adr",
                "value": max_diff_adr,
                "detail": f"fold 1 validation rows; tolerance={SOLVER_CHECK_TOLERANCE:.3e}",
            },
            {
                "variant": variant,
                "model": "baseline",
                "diagnostic": "solver_check_passed",
                "value": "yes" if solver_passed else "no",
                "detail": "cholesky baseline fold 1 compared with a fresh svd refit on the same fold",
            },
        ])

    baseline_folds = pd.concat(fold_tables, ignore_index=True)
    write_table(baseline_folds, paths.table(TABLE_BASELINE_CV_FOLDS))
    log_table(logger, baseline_folds, title="Baseline CV folds (all variants):")

    start = time.perf_counter()
    pca_diff_sqrt = float(np.max(np.abs(oof_sqrt["linear"] - oof_sqrt["linear_pca"])))
    pca_diff_adr = float(np.max(np.abs(oof_adr["linear"] - oof_adr["linear_pca"])))
    pca_passed = (
        pca_diff_sqrt <= PCA_EQUIVALENCE_TOLERANCE
        and pca_diff_adr <= PCA_EQUIVALENCE_TOLERANCE
    )
    pca_check_seconds = time.perf_counter() - start

    pca_table = build_pca_equivalence_table(
        comparison="linear_vs_linear_pca_train_oof",
        max_abs_diff_sqrt=pca_diff_sqrt,
        max_abs_diff_adr=pca_diff_adr,
        tolerance=PCA_EQUIVALENCE_TOLERANCE,
        passed=pca_passed,
        detail=(
            f"alpha={BASELINE_ALPHA}, solver={BASELINE_SOLVER}, "
            f"n_components={BASELINE_PCA_COMPONENTS}; train-only OOF predictions"
        ),
    )
    write_table(pca_table, paths.table(TABLE_PCA_EQUIVALENCE))
    log_table(logger, pca_table, title="PCA equivalence check:")

    diagnostics.extend([
        {
            "variant": "linear_vs_linear_pca",
            "model": "baseline",
            "diagnostic": "pca_equivalence_max_abs_diff_sqrt",
            "value": pca_diff_sqrt,
            "detail": f"train-only OOF; tolerance={PCA_EQUIVALENCE_TOLERANCE:.3e}",
        },
        {
            "variant": "linear_vs_linear_pca",
            "model": "baseline",
            "diagnostic": "pca_equivalence_max_abs_diff_adr",
            "value": pca_diff_adr,
            "detail": f"train-only OOF; tolerance={PCA_EQUIVALENCE_TOLERANCE:.3e}",
        },
        {
            "variant": "linear_vs_linear_pca",
            "model": "baseline",
            "diagnostic": "pca_equivalence_passed",
            "value": "yes" if pca_passed else "no",
            "detail": "ridge with PCA(6) compared with ridge without PCA on the same folds",
        },
    ])
    diagnostics_table = upsert_diagnostics_table(paths.table(TABLE_DIAGNOSTICS), diagnostics)
    log_table(logger, diagnostics_table, title="Diagnostics:")

    failures: list[str] = []
    failures.extend(solver_failures)
    if not pca_passed:
        failures.append(
            f"PCA equivalence: sqrt max diff={pca_diff_sqrt:.3e}, "
            f"ADR max diff={pca_diff_adr:.3e}, tolerance={PCA_EQUIVALENCE_TOLERANCE:.3e}"
        )
    if failures:
        raise ValueError("Baseline diagnostic check failed: " + "; ".join(failures))

    final_fit_seconds: dict[str, float] = {}

    for variant in VARIANTS:
        final_pipeline = make_baseline_estimator(templates[variant], variant)
        logger.info(f"Fitting baseline on the full train set ({len(train)} rows, {variant})...")
        start = time.perf_counter()
        final_pipeline.fit(X, y)
        final_fit_seconds[variant] = time.perf_counter() - start
        target_path = _pipeline_path(paths, variant, "baseline")
        joblib.dump(final_pipeline, target_path, compress=3)
        logger.info(
            f"Baseline pipeline saved ({variant}): "
            f"{relative_display(target_path, paths.project_root)}"
        )

    write_model_configs_table(paths, templates)
    logger.info(
        f"Model configurations written: "
        f"{relative_display(paths.table(TABLE_MODEL_CONFIGS), paths.project_root)}"
    )

    metadata = _load_metadata(paths.metadata_path)
    metadata.update(_base_metadata(paths, templates, preprocessing_config, pca_config, len(train)))
    metadata["baseline"] = {
        variant: {
            "model_class": "Ridge",
            "alpha": BASELINE_ALPHA,
            "solver": BASELINE_SOLVER,
            "n_components": BASELINE_PCA_COMPONENTS if variant == "linear_pca" else None,
            "cv_summary": summaries[variant],
            "cv_seconds": cv_seconds[variant],
            "final_fit_seconds": final_fit_seconds[variant],
            "pipeline_path": relative_display(
                _pipeline_path(paths, variant, "baseline"), paths.project_root
            ),
            "solver_check_passed": all(
                row["value"] == "yes"
                for row in diagnostics
                if row["variant"] == variant and row["diagnostic"] == "solver_check_passed"
            ),
        }
        for variant in VARIANTS
    }
    metadata["pca_equivalence"] = {
        "passed": bool(pca_passed),
        "max_abs_diff_sqrt": pca_diff_sqrt,
        "max_abs_diff_adr": pca_diff_adr,
        "tolerance": PCA_EQUIVALENCE_TOLERANCE,
    }
    _save_metadata(paths.metadata_path, metadata)

    timing_rows: list[tuple[str, float]] = []
    for variant in VARIANTS:
        timing_rows.append((f"{variant}_cv_seconds", cv_seconds[variant]))
        timing_rows.append((f"{variant}_final_fit_seconds", final_fit_seconds[variant]))
    timing_rows.append(("solver_check_seconds", solver_check_seconds))
    timing_rows.append(("pca_equivalence_seconds", pca_check_seconds))
    timings = upsert_timings_table(paths.table(TABLE_TIMINGS), "baseline", timing_rows)
    log_table(logger, timings, title="Timings:")

    append_run_manifest(paths.run_manifest_path, {
        "command": "baseline",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {
            "train_rows": int(len(train)),
            "n_features": len(MODEL_FEATURES),
            "variants": list(VARIANTS),
        },
        "fit_times_seconds": {
            **{f"{variant}_cv_seconds": cv_seconds[variant] for variant in VARIANTS},
            **{
                f"{variant}_final_fit_seconds": final_fit_seconds[variant]
                for variant in VARIANTS
            },
        },
        "outputs": [
            relative_display(paths.table(TABLE_BASELINE_CV_FOLDS), paths.project_root),
            relative_display(paths.table(TABLE_MODEL_CONFIGS), paths.project_root),
            relative_display(paths.table(TABLE_PCA_EQUIVALENCE), paths.project_root),
            relative_display(paths.table(TABLE_DIAGNOSTICS), paths.project_root),
            *[
                relative_display(_pipeline_path(paths, variant, "baseline"), paths.project_root)
                for variant in VARIANTS
            ],
            relative_display(paths.metadata_path, paths.project_root),
        ],
    })
    return metadata["baseline"]


def _one_se_alpha(cv_results: dict[str, Any], variant: str) -> dict[str, Any]:
    """Diagnostic one-SE rule: largest alpha within one SE of the best validation RMSE."""
    params_list = list(cv_results["params"])
    mean_rmse = -np.asarray(cv_results["mean_test_rmse"], dtype=float)
    std_rmse = np.asarray(cv_results["std_test_rmse"], dtype=float)
    alphas = np.asarray(
        [float(_extract_param(params, "alpha")) for params in params_list],
        dtype=float,
    )

    best_index = int(np.argmin(mean_rmse))
    best_rmse = float(mean_rmse[best_index])
    se = float(std_rmse[best_index] / math.sqrt(N_SPLITS))

    best_n_components: Optional[int] = None
    if variant == "linear_pca":
        value = _extract_param(params_list[best_index], "n_components")
        best_n_components = int(value)
        mask = np.asarray(
            [int(_extract_param(params, "n_components")) == best_n_components for params in params_list],
            dtype=bool,
        )
    else:
        mask = np.ones(len(params_list), dtype=bool)

    threshold = best_rmse + se
    candidates = np.where(mask & (mean_rmse <= threshold))[0]
    if len(candidates) == 0:
        chosen_index = best_index
    else:
        chosen_index = int(candidates[np.argmax(alphas[candidates])])

    return {
        "alpha": float(alphas[chosen_index]),
        "best_alpha": float(alphas[best_index]),
        "best_rmse": best_rmse,
        "se": se,
        "threshold": float(threshold),
        "best_n_components": best_n_components,
        "n_configurations": int(len(params_list)),
    }


def build_pca_explained_variance_table(paths: RidgePaths, search_results: pd.DataFrame) -> pd.DataFrame:
    """Original PCA explained-variance rows plus CV rows for linear_pca."""
    source_path = paths.data_dir / "pca_explained_variance.csv"
    if source_path.is_file():
        original = pd.read_csv(source_path)
    else:
        original = pd.DataFrame(columns=list(PCA_EXPLAINED_VARIANCE_COLUMNS[1:10]))

    for column in PCA_EXPLAINED_VARIANCE_COLUMNS:
        if column not in original.columns:
            original[column] = ""

    explained_rows: list[dict[str, Any]] = []
    for _, source_row in original.iterrows():
        row = {column: source_row[column] for column in PCA_EXPLAINED_VARIANCE_COLUMNS}
        row["row_type"] = "explained_variance"
        row["detail"] = "from pca_explained_variance.csv"
        explained_rows.append(row)

    pca_results = search_results.loc[search_results["variant"].astype(str) == "linear_pca"].copy()
    if len(pca_results) == 0:
        return pd.DataFrame(explained_rows, columns=list(PCA_EXPLAINED_VARIANCE_COLUMNS))

    pca_results["alpha"] = pd.to_numeric(pca_results["alpha"], errors="coerce")
    pca_results["n_components"] = pd.to_numeric(pca_results["n_components"], errors="coerce")
    pca_results["val_rmse"] = pd.to_numeric(pca_results["val_rmse"], errors="coerce")

    cv_rows: list[dict[str, Any]] = []
    best_overall = pca_results.sort_values("val_rmse", kind="mergesort").iloc[0]
    cv_rows.append({
        "row_type": "cv_global_best_alpha",
        "component": "",
        "explained_variance_ratio": "",
        "cumulative_explained_variance": "",
        "loading_LeadTime": "",
        "loading_total_nights": "",
        "loading_Adults": "",
        "loading_Children": "",
        "loading_Babies": "",
        "loading_ArrivalDateYear": "",
        "alpha": float(best_overall["alpha"]),
        "n_components": int(best_overall["n_components"]),
        "val_mae": float(best_overall["val_mae"]),
        "val_rmse": float(best_overall["val_rmse"]),
        "val_r2": float(best_overall["val_r2"]),
        "detail": "best overall linear_pca configuration (lowest validation RMSE)",
    })

    for component_count in PCA_COMPONENT_OPTIONS:
        subset = pca_results.loc[pca_results["n_components"] == int(component_count)]
        if len(subset) == 0:
            continue
        best_for_k = subset.sort_values("val_rmse", kind="mergesort").iloc[0]
        cv_rows.append({
            "row_type": "cv_best_alpha_for_k",
            "component": "",
            "explained_variance_ratio": "",
            "cumulative_explained_variance": "",
            "loading_LeadTime": "",
            "loading_total_nights": "",
            "loading_Adults": "",
            "loading_Children": "",
            "loading_Babies": "",
            "loading_ArrivalDateYear": "",
            "alpha": float(best_for_k["alpha"]),
            "n_components": int(component_count),
            "val_mae": float(best_for_k["val_mae"]),
            "val_rmse": float(best_for_k["val_rmse"]),
            "val_r2": float(best_for_k["val_r2"]),
            "detail": f"best alpha for fixed n_components={component_count}",
        })

    return pd.DataFrame(explained_rows + cv_rows, columns=list(PCA_EXPLAINED_VARIANCE_COLUMNS))


def run_tune(paths: RidgePaths, logger: Optional[logging.Logger] = None) -> dict[str, Any]:
    logger = logger or get_logger()
    ensure_output_dirs(paths)

    baseline_table_path = paths.table(TABLE_BASELINE_CV_FOLDS)
    if not baseline_table_path.is_file():
        raise FileNotFoundError(
            "Baseline CV results are missing. Run 'python -m src.regression.ridge baseline' first."
        )

    train = load_train_raw(paths)
    preprocessing_config = load_preprocessing_config(paths)
    pca_config = load_pca_config(paths)
    templates = _load_templates(paths, logger)

    for variant in VARIANTS:
        if get_preprocessor_feature_columns(templates[variant]) != list(MODEL_FEATURES):
            raise ValueError(
                f"Preprocessor columns for {variant} do not match MODEL_FEATURES. "
                "Run 'check' to see the details."
            )

    X, y = split_features_target(train)
    groups = train[GROUP_COLUMN]
    cv = make_group_kfold()

    space_rows = [dict(row) for row in search_space_rows()]
    space_table = search_space_table()
    write_table(space_table, paths.table(TABLE_SEARCH_SPACE))
    log_table(logger, space_table, title="Search space:")

    results_tables: list[pd.DataFrame] = []
    tuned_fold_tables: list[pd.DataFrame] = []
    summaries: dict[str, dict[str, float]] = {}
    tuning_info: dict[str, dict[str, Any]] = {}
    diagnostics: list[dict[str, Any]] = []
    search_seconds: dict[str, float] = {}
    tuned_cv_seconds: dict[str, float] = {}
    tuned_estimators: dict[str, Any] = {}

    for variant in VARIANTS:
        param_grid = _make_search_grid(variant)
        n_configurations = int(np.prod([len(values) for values in param_grid.values()]))
        estimator = make_baseline_estimator(templates[variant], variant)

        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            scoring=SCORING,
            refit="rmse",
            cv=cv,
            n_jobs=1,
            return_train_score=True,
            verbose=2,
        )
        logger.info(
            f"Starting GridSearchCV for {variant}: {n_configurations} configurations, "
            f"cv=GroupKFold({N_SPLITS}), scoring={list(SCORING)}, refit='rmse'"
        )
        start = time.perf_counter()
        with capture_stdout_to_logger(logger):
            search.fit(X, y, groups=groups)
        search_seconds[variant] = time.perf_counter() - start
        logger.info(
            f"Search finished for {variant} in {search_seconds[variant]:.2f} s "
            "(includes the refit on the full train set)."
        )

        best_pipeline = search.best_estimator_
        tuned_estimators[variant] = best_pipeline
        target_path = _pipeline_path(paths, variant, "tuned")
        joblib.dump(best_pipeline, target_path, compress=3)
        logger.info(
            f"Tuned pipeline saved ({variant}): "
            f"{relative_display(target_path, paths.project_root)}"
        )

        results_table = search_results_to_table(search.cv_results_, variant)
        results_tables.append(results_table)
        compact_columns = [
            "variant", "rank", "alpha", "n_components",
            "val_mae", "val_rmse", "val_r2",
        ]
        log_table(
            logger,
            results_table.loc[:, compact_columns],
            title=(
                f"Search results for {variant} "
                f"(top {min(10, len(results_table))} of {len(results_table)}, sorted by val RMSE):"
            ),
            max_rows=10,
        )

        logger.info(
            f"Best validation RMSE for {variant}: "
            f"{float(results_table.loc[0, 'val_rmse']):.4f}"
        )
        logger.info(f"Best params for {variant}: {search.best_params_}")

        logger.info(f"Re-running GroupKFold CV on the best {variant} configuration...")
        start = time.perf_counter()
        tuned_cv_result = cross_validate(
            clone(best_pipeline),
            X,
            y,
            groups=groups,
            cv=cv,
            scoring=SCORING,
            return_train_score=True,
            n_jobs=1,
        )
        tuned_cv_seconds[variant] = time.perf_counter() - start

        tuned_fold_table = cross_validate_to_fold_table(tuned_cv_result, variant=variant)
        tuned_fold_tables.append(tuned_fold_table)
        summary = summarize_fold_table(tuned_fold_table, variant=variant)
        summaries[variant] = summary
        log_table(logger, tuned_fold_table, title=f"Tuned CV folds ({variant}):")
        _log_summary(
            logger,
            f"Tuned CV summary ({variant}, fold mean +/- std, ddof=0):",
            summary,
        )

        one_se = _one_se_alpha(search.cv_results_, variant)
        best_params = dict(search.best_params_)
        best_alpha = float(_extract_param(best_params, "alpha"))
        best_n_components: Optional[int] = None
        if variant == "linear_pca":
            best_n_components = int(_extract_param(best_params, "n_components"))

        tuning_info[variant] = {
            "search_type": "GridSearchCV",
            "n_configurations": n_configurations,
            "optimisation_metric": "rmse",
            "sklearn_scoring": dict(SCORING),
            "refit": "rmse",
            "best_params": best_params,
            "best_alpha": best_alpha,
            "best_n_components": best_n_components,
            "best_cv_val_rmse": float(results_table.loc[0, "val_rmse"]),
            "one_se_alpha": one_se["alpha"],
            "one_se_rmse_threshold": one_se["threshold"],
            "one_se_se": one_se["se"],
            "one_se_note": (
                "Diagnostic only. The one-SE rule uses SE = fold std of validation RMSE / sqrt(5). "
                "For linear_pca it is fixed at the best n_components."
            ),
            "cv_summary": summary,
            "search_seconds": search_seconds[variant],
            "tuned_cv_seconds": tuned_cv_seconds[variant],
            "tuned_pipeline_path": relative_display(target_path, paths.project_root),
            "note": "best_estimator_ is already fitted on the full train set and is saved without another fit.",
        }

        diagnostics.extend([
            {
                "variant": variant,
                "model": "tuned",
                "diagnostic": "best_alpha",
                "value": best_alpha,
                "detail": f"selected by lowest mean validation RMSE ({tuning_info[variant]['best_cv_val_rmse']:.6f})",
            },
            {
                "variant": variant,
                "model": "tuned",
                "diagnostic": "best_cv_val_rmse",
                "value": tuning_info[variant]["best_cv_val_rmse"],
                "detail": "mean validation RMSE over the 5 GroupKFold folds",
            },
            {
                "variant": variant,
                "model": "tuned",
                "diagnostic": "one_se_alpha",
                "value": one_se["alpha"],
                "detail": (
                    f"diagnostic only; SE={one_se['se']:.6f}, "
                    f"threshold={one_se['threshold']:.6f}"
                ),
            },
        ])
        if variant == "linear_pca":
            diagnostics.extend([
                {
                    "variant": variant,
                    "model": "tuned",
                    "diagnostic": "best_n_components",
                    "value": int(best_n_components),
                    "detail": f"selected from {list(PCA_COMPONENT_OPTIONS)}",
                },
                {
                    "variant": variant,
                    "model": "tuned",
                    "diagnostic": "one_se_alpha_n_components",
                    "value": int(one_se["best_n_components"]),
                    "detail": "n_components fixed at the best configuration for the one-SE diagnostic",
                },
            ])

    search_results_all = pd.concat(results_tables, ignore_index=True)
    write_table(search_results_all, paths.table(TABLE_SEARCH_RESULTS))
    logger.info(
        f"Search results written: "
        f"{relative_display(paths.table(TABLE_SEARCH_RESULTS), paths.project_root)}"
    )

    tuned_folds = pd.concat(tuned_fold_tables, ignore_index=True)
    write_table(tuned_folds, paths.table(TABLE_TUNED_CV_FOLDS))
    log_table(logger, tuned_folds, title="Tuned CV folds (all variants):")

    baseline_fold_table = pd.read_csv(baseline_table_path)
    comparison = build_cv_comparison_table(baseline_fold_table, tuned_folds)
    write_table(comparison, paths.table(TABLE_CV_COMPARISON))
    log_table(logger, comparison, title="CV comparison (baseline vs tuned, all variants):")

    write_model_configs_table(paths, templates, tuned_estimators=tuned_estimators)
    logger.info(
        f"Model configurations written: "
        f"{relative_display(paths.table(TABLE_MODEL_CONFIGS), paths.project_root)}"
    )

    pca_explained_table = build_pca_explained_variance_table(paths, search_results_all)
    write_table(pca_explained_table, paths.table(TABLE_PCA_EXPLAINED_VARIANCE))
    logger.info(
        f"PCA explained variance table written: "
        f"{relative_display(paths.table(TABLE_PCA_EXPLAINED_VARIANCE), paths.project_root)}"
    )

    diagnostics_table = upsert_diagnostics_table(paths.table(TABLE_DIAGNOSTICS), diagnostics)
    log_table(logger, diagnostics_table, title="Diagnostics:")

    tuned_rmse = {
        variant: float(summaries[variant]["val_rmse_mean"])
        for variant in VARIANTS
    }
    best_variant = min(VARIANTS, key=lambda variant: tuned_rmse[variant])
    if "linear" in VARIANTS and "linear_pca" in VARIANTS:
        if abs(tuned_rmse["linear"] - tuned_rmse["linear_pca"]) <= DEPLOY_TIE_TOLERANCE:
            deployed_variant = "linear"
            deployment_reason = (
                "linear and linear_pca tuned CV RMSE are numerically equivalent; linear is preferred"
            )
        else:
            deployed_variant = best_variant
            deployment_reason = "lowest tuned CV validation RMSE"
    else:
        deployed_variant = best_variant
        deployment_reason = "lowest tuned CV validation RMSE"

    metadata = _load_metadata(paths.metadata_path)
    metadata.update(_base_metadata(paths, templates, preprocessing_config, pca_config, len(train)))
    metadata["search_space"] = space_rows
    metadata["tuning"] = tuning_info
    metadata["deployment"] = {
        "variant": deployed_variant,
        "model": "tuned",
        "metric": "cv_val_rmse_mean",
        "values": tuned_rmse,
        "tie_tolerance": DEPLOY_TIE_TOLERANCE,
        "reason": deployment_reason,
        "note": "Selection uses CV results only; the test set is not read here.",
    }
    _save_metadata(paths.metadata_path, metadata)

    timing_rows: list[tuple[str, float]] = []
    for variant in VARIANTS:
        timing_rows.append((f"{variant}_search_seconds", search_seconds[variant]))
        timing_rows.append((f"{variant}_tuned_cv_seconds", tuned_cv_seconds[variant]))
    timings = upsert_timings_table(paths.table(TABLE_TIMINGS), "tune", timing_rows)
    log_table(logger, timings, title="Timings:")

    append_run_manifest(paths.run_manifest_path, {
        "command": "tune",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {
            "train_rows": int(len(train)),
            "n_features": len(MODEL_FEATURES),
            "variants": list(VARIANTS),
        },
        "settings": {
            "search_type": "GridSearchCV",
            "refit": "rmse",
            "n_jobs": 1,
            "n_configurations": {
                variant: int(tuning_info[variant]["n_configurations"])
                for variant in VARIANTS
            },
        },
        "fit_times_seconds": {
            **{
                f"{variant}_search_seconds": search_seconds[variant]
                for variant in VARIANTS
            },
            **{
                f"{variant}_tuned_cv_seconds": tuned_cv_seconds[variant]
                for variant in VARIANTS
            },
        },
        "outputs": [
            relative_display(paths.table(TABLE_SEARCH_SPACE), paths.project_root),
            relative_display(paths.table(TABLE_SEARCH_RESULTS), paths.project_root),
            relative_display(paths.table(TABLE_TUNED_CV_FOLDS), paths.project_root),
            relative_display(paths.table(TABLE_CV_COMPARISON), paths.project_root),
            relative_display(paths.table(TABLE_PCA_EXPLAINED_VARIANCE), paths.project_root),
            relative_display(paths.table(TABLE_DIAGNOSTICS), paths.project_root),
            *[
                relative_display(_pipeline_path(paths, variant, "tuned"), paths.project_root)
                for variant in VARIANTS
            ],
            relative_display(paths.metadata_path, paths.project_root),
        ],
    })
    return metadata["tuning"]


def run_evaluate(paths: RidgePaths, logger: Optional[logging.Logger] = None) -> dict[str, Any]:
    logger = logger or get_logger()
    ensure_output_dirs(paths)

    for variant in VARIANTS:
        for model_name in ("baseline", "tuned"):
            path = _pipeline_path(paths, variant, model_name)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Pipeline missing: {path}. Run 'python -m src.regression.ridge "
                    f"{'baseline' if model_name == 'baseline' else 'tune'}' first."
                )

    train = load_train_raw(paths)
    test = load_test_raw(paths)
    preprocessing_config = load_preprocessing_config(paths)
    pca_config = load_pca_config(paths)
    templates = _load_templates(paths, logger)

    X_test = test.loc[:, list(MODEL_FEATURES)].copy()
    y_test = test.loc[:, TARGET_COLUMN].astype(float).to_numpy()

    logger.info(f"Scoring {len(test)} test rows with 4 saved pipelines.")
    predictions_frame = pd.DataFrame({
        "row_id": np.arange(1, len(test) + 1),
        "adr_actual": y_test,
    })

    metric_rows: list[dict[str, Any]] = []
    test_metrics: dict[str, dict[str, dict[str, float]]] = {}
    predict_start = time.perf_counter()

    for variant in VARIANTS:
        test_metrics[variant] = {}
        for model_name in ("baseline", "tuned"):
            pipeline_path = _pipeline_path(paths, variant, model_name)
            logger.info(
                f"Loading {variant} {model_name} pipeline: "
                f"{relative_display(pipeline_path, paths.project_root)}"
            )
            pipeline = joblib.load(pipeline_path)
            predicted = np.asarray(pipeline.predict(X_test), dtype=float)
            metrics = compute_metrics(y_test, predicted)
            test_metrics[variant][model_name] = metrics
            metric_rows.append({
                "variant": variant,
                "model": model_name,
                "test_mae": metrics["mae"],
                "test_rmse": metrics["rmse"],
                "test_r2": metrics["r2"],
            })
            predictions_frame[f"{variant}_{model_name}_pred"] = predicted
            predictions_frame[f"{variant}_{model_name}_error"] = predicted - y_test

    predict_seconds = time.perf_counter() - predict_start

    metrics_table = pd.DataFrame(
        metric_rows,
        columns=["variant", "model", "test_mae", "test_rmse", "test_r2"],
    )
    write_table(metrics_table, paths.table(TABLE_TEST_METRICS))
    log_table(
        logger,
        metrics_table,
        title="Final test metrics (test scored once, after all selection):",
    )

    predictions_path = paths.prediction_file(PREDICTIONS_TEST)
    write_table(predictions_frame, predictions_path)
    logger.info(
        f"Test predictions written: "
        f"{relative_display(predictions_path, paths.project_root)}"
    )

    metadata = _load_metadata(paths.metadata_path)
    metadata.update(_base_metadata(paths, templates, preprocessing_config, pca_config, len(train)))
    metadata["test_results"] = {
        "test_rows": int(len(test)),
        "metrics": test_metrics,
        "predict_seconds": predict_seconds,
        "predictions_path": relative_display(predictions_path, paths.project_root),
        "evaluated_at": iso_now(),
        "note": "The test set is scored once here, after all model selection, and is not used for any decision.",
    }
    _save_metadata(paths.metadata_path, metadata)

    timings = upsert_timings_table(
        paths.table(TABLE_TIMINGS),
        "evaluate",
        [("predict_seconds", predict_seconds)],
    )
    log_table(logger, timings, title="Timings:")

    append_run_manifest(paths.run_manifest_path, {
        "command": "evaluate",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "n_features": len(MODEL_FEATURES),
            "variants": list(VARIANTS),
        },
        "fit_times_seconds": {},
        "predict_seconds": predict_seconds,
        "outputs": [
            relative_display(paths.table(TABLE_TEST_METRICS), paths.project_root),
            relative_display(predictions_path, paths.project_root),
            relative_display(paths.metadata_path, paths.project_root),
        ],
    })
    return metadata["test_results"]


def load_inference_pipeline(
    paths: RidgePaths,
    variant: str = DEFAULT_VARIANT,
    model_name: str = DEFAULT_MODEL,
    logger: Optional[logging.Logger] = None,
) -> tuple[Any, Path]:
    logger = logger or get_logger()
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}. Choose from {list(VARIANTS)}.")
    if model_name not in ("baseline", "tuned"):
        raise ValueError("model_name must be 'baseline' or 'tuned'.")
    path = _pipeline_path(paths, variant, model_name)
    if not path.is_file():
        raise FileNotFoundError(
            f"Saved pipeline not found: {path}. Run 'python -m src.regression.ridge baseline' "
            "or 'tune' first."
        )
    pipeline = joblib.load(path)
    logger.info(f"Loaded {variant} {model_name} pipeline: {relative_display(path, paths.project_root)}")
    return pipeline, path


def predict_adr(
    records: list[dict[str, Any]],
    paths: Optional[RidgePaths] = None,
    variant: str = DEFAULT_VARIANT,
    model_name: str = DEFAULT_MODEL,
    logger: Optional[logging.Logger] = None,
    pipeline: Optional[Any] = None,
) -> list[float]:
    """Predict ADR for records using a saved pipeline."""
    resolved_paths = paths if paths is not None else make_paths()
    if pipeline is None:
        pipeline, _ = load_inference_pipeline(
            resolved_paths, variant=variant, model_name=model_name, logger=logger
        )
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
    paths: RidgePaths,
    example: bool = False,
    input_path: Optional[str] = None,
    variant: str = DEFAULT_VARIANT,
    model_name: str = DEFAULT_MODEL,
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

    pipeline, pipeline_path = load_inference_pipeline(
        paths, variant=variant, model_name=model_name, logger=logger
    )
    features = prepare_inputs(records)
    start = time.perf_counter()
    predictions = np.asarray(pipeline.predict(features), dtype=float)
    predict_seconds = time.perf_counter() - start

    output_rows = [
        {"record_id": index, "predicted_adr": float(value)}
        for index, value in enumerate(predictions.tolist(), start=1)
    ]
    payload = {
        "timestamp": iso_now(),
        "variant": variant,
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
        title=f"Predictions ({variant} {model_name} pipeline):",
    )
    logger.info(f"Predictions written: {relative_display(output_path, paths.project_root)}")

    upsert_timings_table(paths.table(TABLE_TIMINGS), "predict", [("predict_seconds", predict_seconds)])
    append_run_manifest(paths.run_manifest_path, {
        "command": "predict",
        "timestamp": iso_now(),
        "git_sha": get_git_sha(paths.project_root),
        "versions": get_versions(),
        "data": {
            "n_records": len(records),
            "variant": variant,
            "model": model_name,
        },
        "fit_times_seconds": {},
        "predict_seconds": predict_seconds,
        "outputs": [relative_display(output_path, paths.project_root)],
    })
    return payload