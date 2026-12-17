# %% [markdown]
# # XGBoost ADR regression: guided walkthrough
#
# This notebook script reads the saved outputs of the `src.regression.xgb` package.
# It does not train by default. All tables and figures come from saved files.
#
# How to use it:
# 1. Run the pipeline from the repository root. See `src/regression/xgb/README.md`.
# 2. Convert this script to a notebook: `jupytext --to notebook src/regression/xgb/notebooks/walkthrough.py`.
# 3. Open the notebook in Jupyter. With `RUN_TRAINING = False` it only displays saved outputs.
# 4. Set `RUN_TRAINING = True` in the setup cell to run the full pipeline first.
#
# Title prefixes used in the figures:
# - `CV (5 group folds, validation):` marks cross-validation results.
# - `TEST (diagnostic, not used for selection):` marks final test diagnostics.
# - `FULL-TRAIN MODEL:` marks feature importance of the full-train tuned model.

# %%
"""Guided walkthrough for the XGBoost ADR regression package.

Run as a percent-format Python script, or convert it to a notebook with jupytext.
The default path only reads saved outputs; set RUN_TRAINING to True to run the pipeline.
"""

import sys
from pathlib import Path


def _find_repository_root() -> Path:
    """Find the repository root from the current folder or this script."""
    candidates = [Path.cwd().resolve()]
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parent)
    for base in candidates:
        for folder in (base, *base.parents):
            if (folder / "src" / "regression" / "xgb" / "config.py").is_file():
                return folder
    raise FileNotFoundError(
        "Could not find the repository root. Start Jupyter or run this script from inside the repository."
    )


REPO_ROOT = _find_repository_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
from IPython.display import Image, display

from src.regression.xgb.config import (
    EXAMPLE_RECORDS,
    LARGE_ERROR_THRESHOLDS,
    N_ITER_DEFAULT,
    make_paths,
    tune_output_paths,
)

# Set to True to run check, baseline, full tune, evaluate, report and publish before showing outputs.
RUN_TRAINING = False

# Set to an integer N to view a smoke run in `smoke_n<N>` folders (for example 2).
# Use None for the full-run folders.
VIEW_SMOKE_N_ITER = None

BASE_PATHS = make_paths(project_root=REPO_ROOT)
if VIEW_SMOKE_N_ITER is None:
    paths = BASE_PATHS
else:
    paths = tune_output_paths(BASE_PATHS, n_iter=VIEW_SMOKE_N_ITER)

pd.set_option("display.max_rows", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 180)

# %% [markdown]
# ## Setup and optional training
#
# `RUN_TRAINING` is `False` by default, so no model is fitted.
# The next cell calls the package functions in the same order as the CLI.
# It always uses `BASE_PATHS`, so it writes to the full-run folders.
# A smoke search is a separate CLI action: `tune --n-iter N`.

# %%
if RUN_TRAINING:
    from src.regression.xgb.logging_utils import close_logging, setup_logging
    from src.regression.xgb.reporting import run_publish, run_report
    from src.regression.xgb.training import (
        run_baseline,
        run_check,
        run_evaluate,
        run_tune,
    )

    logger, log_path = setup_logging("walkthrough", BASE_PATHS.logs_dir)
    try:
        print(f"Log file: {log_path.as_posix()}")
        run_check(BASE_PATHS, logger=logger)
        run_baseline(BASE_PATHS, logger=logger)
        run_tune(BASE_PATHS, n_iter=N_ITER_DEFAULT, logger=logger)
        run_evaluate(BASE_PATHS, logger=logger)
        run_report(BASE_PATHS, logger=logger)
        run_publish(BASE_PATHS, logger=logger)
    finally:
        close_logging(logger)
else:
    print("RUN_TRAINING is False: nothing is trained in this run.")
    print(f"Full search iterations: {N_ITER_DEFAULT}")
    print(f"Showing: {paths.out_dir.as_posix()}")

# %% [markdown]
# ## Display helpers
#
# These helpers read a saved CSV or image. They never fit a model.

# %%
def show_table(name: str, max_rows=None) -> None:
    """Display a saved table from the active output folder."""
    path = paths.table(name)
    if not path.is_file():
        print(f"Missing table: {path.as_posix()}")
        return
    frame = pd.read_csv(path)
    print(f"{path.as_posix()} ({len(frame)} rows, {len(frame.columns)} columns)")
    display(frame if max_rows is None else frame.head(max_rows))


def show_figure(name: str) -> None:
    """Display a saved PNG figure from the active output folder."""
    path = paths.figure(name)
    if not path.is_file():
        print(f"Missing figure: {path.as_posix()}")
        return
    print(path.as_posix())
    display(Image(filename=str(path), width=950))


# %% [markdown]
# ## 1. Data checks and feature inventory
#
# - `01_data_checks.csv`: row counts, missing cells, target range and template checks.
# - `02_feature_inventory.csv`: the 19 model inputs, target and CV group, with the reason each input is known at booking creation.
# - `03_model_configs.csv`: full parameters of the baseline model and, after `tune`, the tuned model.

# %%
show_table("01_data_checks.csv")
show_table("02_feature_inventory.csv")
show_table("03_model_configs.csv")

# %% [markdown]
# ## 2. Baseline cross-validation
#
# `04_baseline_cv_folds.csv` holds the five GroupKFold fold scores for the baseline model.
# The fold mean and standard deviation use ddof=0.

# %%
show_table("04_baseline_cv_folds.csv")

# %% [markdown]
# ## 3. Hyperparameter search
#
# - `05_search_space.csv`: the eight tuned parameters, their ranges and why each is tuned.
# - `06_search_results.csv`: every searched configuration with positive validation scores, sorted by validation RMSE.
# - Figure 12 ranks all candidates by validation RMSE.
#   Its title states the real number of candidates, and its dashed line is the baseline validation RMSE from table 08.

# %%
show_table("05_search_space.csv")
show_table("06_search_results.csv")
show_figure("07_search_val_rmse_vs_learning_rate.png")
show_figure("08_search_val_rmse_vs_max_depth.png")
show_figure("12_search_ranked_candidates.png")

# %% [markdown]
# ## 4. Baseline vs tuned on the same folds
#
# - `07_tuned_cv_folds.csv`: tuned model fold scores.
# - `08_cv_comparison.csv`: baseline vs tuned mean and standard deviation, plus train-vs-validation gaps.
# - Figure 10 shows train and validation mean RMSE with standard-deviation error bars and the gap.
# - Figure 11 shows validation MAE, RMSE and R2 (three panels) with standard-deviation error bars for both models.

# %%
show_table("07_tuned_cv_folds.csv")
show_table("08_cv_comparison.csv")
show_figure("10_cv_train_vs_validation.png")
show_figure("11_cv_metrics_baseline_vs_tuned.png")

# %% [markdown]
# ## 5. Final test metrics
#
# - `09_test_metrics.csv`: test MAE, RMSE and R2 for baseline and tuned.
#   The test set is scored once after all selection.
# - Figures with the `TEST (diagnostic, not used for selection):` prefix are not used to choose a model.
# - Figure 02 shows actual vs predicted on test. Figure 06 shows baseline vs tuned test bars.

# %%
show_table("09_test_metrics.csv")
show_figure("02_actual_vs_predicted_test.png")
show_figure("06_baseline_vs_tuned.png")

# %% [markdown]
# ## 6. Error analysis and residuals
#
# - `10_error_by_slice.csv`: out-of-fold tuned error by arrival month, market segment, arrival year and ADR band. Diagnostic only.
# - `13_test_residual_summary.csv`: test residual statistics and large-error counts and shares for baseline and tuned. Diagnostic only.
# - Residual = prediction minus actual. A positive mean error means over-prediction on average.
# - Large-error thresholds come from `config.py`.
#   A row is counted when the absolute error is strictly greater than the threshold.
# - Out-of-fold figures (01, 03, 04, 05) use the `CV (5 group folds, validation):` prefix.

# %%
print("Large-error thresholds from config.py:", LARGE_ERROR_THRESHOLDS)
show_table("10_error_by_slice.csv")
show_table("13_test_residual_summary.csv")
show_figure("01_actual_vs_predicted_oof.png")
show_figure("03_residual_histogram.png")
show_figure("04_residual_vs_predicted.png")
show_figure("05_error_by_month.png")
show_figure("13_test_residual_histogram.png")

# %% [markdown]
# ## 7. Feature importance
#
# - `11_feature_importance.csv`: tuned model gain importance.
#   It has `aggregated` rows for the 19 original features and `encoded` rows per encoded column.
# - Figure 09 uses the `FULL-TRAIN MODEL:` title prefix.
# - Feature importance is diagnostic. It describes how the model uses inputs, not cause and effect.

# %%
show_table("11_feature_importance.csv")
show_figure("09_feature_importance.png")

# %% [markdown]
# ## 8. Timings and search status
#
# - `12_timings.csv`: seconds recorded for each pipeline step. Values depend on the machine.
# - `metadata.json` records `n_iter` and `search_is_full`.
#   A full search uses exactly `N_ITER_DEFAULT` iterations.

# %%
show_table("12_timings.csv")

from src.regression.xgb.logging_utils import read_json

metadata = read_json(paths.metadata_path, default=None)
if not isinstance(metadata, dict):
    print(f"Missing metadata: {paths.metadata_path.as_posix()}")
else:
    rows = {
        "seed": metadata.get("seed"),
        "target": metadata.get("target"),
        "prediction_point": metadata.get("prediction_point"),
        "n_iter": metadata.get("n_iter"),
        "search_is_full": metadata.get("search_is_full"),
    }
    display(pd.Series(rows, name="value").to_frame())
    tuning = metadata.get("tuning")
    if isinstance(tuning, dict):
        tuning_rows = {
            "n_iter": tuning.get("n_iter"),
            "search_is_full": tuning.get("search_is_full"),
            "optimisation_metric": tuning.get("optimisation_metric"),
            "refit": tuning.get("refit"),
            "random_state": tuning.get("random_state"),
        }
        display(pd.Series(tuning_rows, name="value").to_frame())

# %% [markdown]
# ## 9. Inference example
#
# `predict_adr` loads the tuned pipeline when it exists, otherwise the baseline pipeline.
# Input records can use the 19 model columns or the source labels.
# Arrival years must be 2015-2017. The model does not extrapolate to other years.

# %%
from src.regression.xgb.training import predict_adr

has_pipeline = paths.tuned_pipeline_path.is_file() or paths.baseline_pipeline_path.is_file()
if not has_pipeline:
    print("No saved pipeline yet. Run `baseline` or `tune` first.")
else:
    records = [dict(record) for record in EXAMPLE_RECORDS]
    predicted_adr = predict_adr(records, paths=paths)
    prediction_frame = pd.DataFrame({
        "record_id": range(1, len(predicted_adr) + 1),
        "predicted_adr": predicted_adr,
    })
    display(prediction_frame)

# %% [markdown]
# ## 10. Where to read more
#
# - Methodology: `docs/regression/xgboost/XGBoost_ADR_Methodology.md`.
# - Methods and result links: `docs/regression/xgboost/README.md`.
# - Package README and commands: `src/regression/xgb/README.md`.
# - To regenerate published copies, run `report` and `publish` from the CLI after a full `tune`.
