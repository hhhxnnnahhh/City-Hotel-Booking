# Ridge ADR regression package

This package predicts the City Hotel booking `ADR` (Average Daily Rate) with Ridge regression. It uses the shared linear-regression feature files in `data/processed/linreg/` and the two saved preprocessing templates in the same folder.

The package does not import from or edit `src/regression/xgb/`. It follows the same general command, logging and table conventions.

## Scope of Phase 1

Commands:

- `check`: check the train data, both preprocessor templates and the test file header. Write tables 01 and 02.
- `baseline`: run 5-fold `GroupKFold` CV for both variants, check the Ridge solver and the PCA equivalence, refit both variants on all train rows and save both baseline pipelines.
- `tune`: run `GridSearchCV` with `GroupKFold` for both variants. Save the best pipeline for each variant and write all CV and search tables.
- `evaluate`: score all 4 saved pipelines once on the test set. Write test metrics and test predictions.
- `predict`: predict `ADR` for `EXAMPLE_RECORDS` or for records in a JSON file.

The test set is read only in `evaluate`. `check` reads only the test header with `nrows=0`.

## Data and features

Input files:

- `train_raw_features.csv`: 62,662 rows, 19 model features, `ADR` and `dup_group`.
- `test_raw_features.csv`: 15,903 rows, 19 model features and `ADR`. No `dup_group`.
- `preprocessing_config.json`
- `pca_preprocessing_config.json`
- `pca_explained_variance.csv`
- `preprocessor_linear.joblib`
- `preprocessor_linear_pca.joblib`

The 19 model features are:

- Log-transformed numeric: `LeadTime`, `total_nights`.
- Raw numeric: `Adults`, `Children`, `Babies`, `ArrivalDateYear`.
- Binary: `IsRepeatedGuest`, `has_previous_cancellations`, `has_company`.
- Categorical: `arrival_month`, `arrival_dow`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `CustomerType`, `Agent`.

`ADR` is the target. `dup_group` is used only as the CV group and is never given to the model.

The preprocessor templates are treated as read-only templates. A fresh clone is fitted in each CV fold and for the final fit. The package does not change the saved template files.

## Two variants

- `linear`: Ridge on the `preprocessor_linear.joblib` features.
- `linear_pca`: Ridge on the `preprocessor_linear_pca.joblib` features. This template has a PCA branch. The default retained component count from `pca_preprocessing_config.json` is 6. The profile output dimensions are 129 for `linear_pca` and 139 for `scaled_pca`.

The target is transformed inside `TransformedTargetRegressor`:

- `func=np.sqrt`
- `inverse_func=np.square`
- `check_inverse=False`

So all reported metrics are on the original `ADR` scale.

## Cross-validation and metrics

- `GroupKFold` with 5 splits.
- Groups: `dup_group`.
- Seed: 42.
- One shared CV object is used for both variants.
- Scoring: MAE, RMSE and R2 on the `ADR` scale.

Fold tables have these columns:

`variant`, `fold`, `train_mae`, `train_rmse`, `train_r2`, `val_mae`, `val_rmse`, `val_r2`.

Each variant has 5 fold rows plus `mean` and `std` rows. Standard deviation uses `ddof=0`.

## Baseline checks

The baseline uses `alpha=1.0` and `solver="cholesky"` for both variants. For `linear_pca`, `n_components=6` is set explicitly.

Two checks must pass before baseline pipelines are saved:

1. Solver check on fold 1. The fitted Cholesky pipeline is compared with a fresh refit with `solver="svd"` on the same fold. The maximum absolute difference must be at most `1e-6` on both the sqrt scale and the `ADR` scale.
2. PCA equivalence. Train-only out-of-fold predictions from `linear` and `linear_pca` with `n_components=6` are compared. The maximum absolute difference must be at most `1e-6` on both the sqrt scale and the `ADR` scale.

The results are written to tables 13 and 14. If a check fails, the command fails with a `ValueError`.

## Tuning

For each variant, `GridSearchCV` uses:

- `scoring` with MAE, RMSE and R2.
- `refit="rmse"`.
- The shared 5-fold `GroupKFold`.
- `n_jobs=1`.
- `return_train_score=True`.
- `groups` passed to `fit`.

Search spaces:

- `linear`: `alpha` from `np.logspace(-3, 3, 25)`. There are 25 configurations, 125 CV fits plus 1 refit.
- `linear_pca`: the same 25 alphas times `n_components` in `[3, 4, 5, 6]`. There are 100 configurations, 500 CV fits plus 1 refit.

The parameter paths are:

- `regressor__model__alpha`
- `regressor__preprocessor__pca__pca__n_components`

Selection uses the lowest mean validation RMSE. The one-SE alpha is a diagnostic only. It uses `SE = fold std of validation RMSE / sqrt(5)`. For `linear_pca`, the one-SE diagnostic is fixed at the best `n_components`.

The deployed variant in metadata is the one with the lowest tuned CV validation RMSE. If the two variants are numerically equivalent within `1e-9`, `linear` is preferred. The test set is not used for this decision.

The `predict` defaults stay `--variant linear --model tuned`.

## Commands

Run from the project root.

```bash
python -m src.regression.ridge check
python -m src.regression.ridge baseline
python -m src.regression.ridge tune
python -m src.regression.ridge evaluate
python -m src.regression.ridge predict --example
python -m src.regression.ridge predict --example --variant linear_pca --model baseline
python -m src.regression.ridge predict --input path/to/records.json --variant linear --model tuned
```

All commands accept these options:

- `--data-dir`
- `--artifacts-dir`
- `--out-dir`

Relative paths resolve against the project root. The project root is found by searching upward for `data/processed/linreg/train_raw_features.csv`.

## Output files

Tables are written to `outputs/regression/ridge/tables/`:

- `01_data_checks.csv`
- `02_feature_inventory.csv`
- `03_model_configs.csv`
- `04_baseline_cv_folds.csv`
- `05_search_space.csv`
- `06_search_results.csv`
- `07_tuned_cv_folds.csv`
- `08_cv_comparison.csv`
- `09_test_metrics.csv`
- `12_timings.csv`
- `13_pca_equivalence.csv`
- `14_diagnostics.csv`
- `15_pca_explained_variance.csv`

Other outputs:

- `outputs/regression/ridge/predictions/test_predictions.csv`
- `outputs/regression/ridge/predictions/predictions_<timestamp>.json`
- `outputs/regression/ridge/logs/<command>_<timestamp>.log`
- `outputs/regression/ridge/run_manifest.json`
- `artifacts/regression/ridge/linear_baseline_pipeline.joblib`
- `artifacts/regression/ridge/linear_pca_baseline_pipeline.joblib`
- `artifacts/regression/ridge/linear_tuned_pipeline.joblib`
- `artifacts/regression/ridge/linear_pca_tuned_pipeline.joblib`
- `artifacts/regression/ridge/metadata.json`

`test_predictions.csv` has these columns:

`row_id`, `adr_actual`, then for all 4 models:

- `<variant>_<model>_pred`
- `<variant>_<model>_error`

The error is `prediction - actual`.

## Table 15

Table 15 starts with the original rows from `pca_explained_variance.csv`. It then adds CV rows:

- `cv_global_best_alpha`: the best overall `linear_pca` configuration.
- `cv_best_alpha_for_k`: the best alpha for each fixed `n_components` value.

Columns are:

`row_type`, `component`, `explained_variance_ratio`, `cumulative_explained_variance`, `loading_LeadTime`, `loading_total_nights`, `loading_Adults`, `loading_Children`, `loading_Babies`, `loading_ArrivalDateYear`, `alpha`, `n_components`, `val_mae`, `val_rmse`, `val_r2`, `detail`.

## Logging and metadata

Each command writes the same messages to the console and to a UTF-8 log file under `outputs/regression/ridge/logs/`.

`metadata.json` stores seed, target, features, CV scheme, preprocessing config, baseline results, tuning results, diagnostics and test results. Each command also appends a record to `run_manifest.json`.

Timings and diagnostics are upserted:

- Timings rows are replaced per command.
- Diagnostics rows are replaced per `(variant, model)` key.

## Tests

```bash
python -m pytest tests/regression/ridge -q
```

Test files:

- `tests/regression/ridge/conftest.py`
- `tests/regression/ridge/test_data.py`
- `tests/regression/ridge/test_evaluation.py`
- `tests/regression/ridge/test_e2e_baseline.py`

The end-to-end test uses 500 sampled train rows. It copies both templates and config files to a temporary folder and runs baseline for both variants.

## Requirements

No new packages are needed. The existing `requirements.txt` already includes pandas, numpy, scikit-learn, scipy, joblib and pytest.

The template sklearn version is checked on load. A mismatch gives a warning, not an error.

## Limits

- Phase 1 has no `report`, `publish` or `all` command.
- No figures are produced in Phase 1.
- Table 11 (feature importance) is not part of Phase 1.
- The package does not write to `src/regression/xgb/`.
- The package does not use hard-coded absolute paths. It uses `pathlib`, UTF-8 and plain ASCII text.