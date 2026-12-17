# Ridge ADR regression package

This package predicts the City Hotel booking `ADR` (Average Daily Rate) with Ridge regression. It uses the shared feature files in `data/processed/linreg/` and the two saved preprocessing templates in that folder. It does not import from or edit `src/regression/xgb/`; it follows the same general command, logging and table conventions.

## Commands

- `check`: check train data, both templates and the test header; write tables 01 and 02.
- `baseline`: 5-fold `GroupKFold` CV for both variants, solver and PCA checks, refit on all train rows, save both baseline pipelines.
- `tune`: `GridSearchCV` with `GroupKFold` for both variants; save best pipelines and CV/search tables.
- `evaluate`: score all 4 saved pipelines once on the test set; write test metrics and predictions.
- `predict`: predict `ADR` for `EXAMPLE_RECORDS` or a JSON file.
- `report`: regenerate OOF and extended test predictions, tables 10, 11 and 16, and all 12 figures from saved artifacts and tables. No search re-run.
- `publish`: copy `tables/*.csv` and `figures/*.png` into `docs/regression/ridge/results/`.

Out of scope: no `all` command, no markdown report document, no notebooks or `walkthrough.py`.

The test set is read only in `evaluate` and `report`. `check` reads only the test header with `nrows=0`. The test set is never used for model selection.

## Data and features

Input files: `train_raw_features.csv` (62,662 rows, 19 features, `ADR`, `dup_group`), `test_raw_features.csv` (15,903 rows, 19 features, `ADR`, no `dup_group`), `preprocessing_config.json`, `pca_preprocessing_config.json`, `pca_explained_variance.csv`, `preprocessor_linear.joblib`, `preprocessor_linear_pca.joblib`.

- Log-transformed numeric: `LeadTime`, `total_nights`.
- Raw numeric: `Adults`, `Children`, `Babies`, `ArrivalDateYear`.
- Binary: `IsRepeatedGuest`, `has_previous_cancellations`, `has_company`.
- Categorical: `arrival_month`, `arrival_dow`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `CustomerType`, `Agent`.

`ADR` is the target. `dup_group` is only the CV group and is never given to the model. Templates are read-only and cloned unfitted for every fold and final fit.

## Two variants

- `linear`: Ridge on `preprocessor_linear.joblib` features.
- `linear_pca`: Ridge on `preprocessor_linear_pca.joblib` features. The default retained count is 6, tuned over `[3, 4, 5, 6]`. PCA applies only to the 6 scaled numeric columns.

The target is wrapped in `TransformedTargetRegressor(regressor=Pipeline([("preprocessor", clone(template)), ("model", Ridge(...))]), func=np.sqrt, inverse_func=np.square, check_inverse=False)`. Metrics are on the ADR scale. Ridge coefficients in table 11 are on the sqrt(ADR) target scale.

## Cross-validation, baseline and tuning

- `GroupKFold(5)`, groups = `dup_group`, seed 42, one shared CV object.
- Scoring: `mae` (neg_mean_absolute_error), `rmse` (neg_root_mean_squared_error), `r2`; negated signs are flipped.
- Fold tables have `variant`, `fold`, `train_*`, `val_*` columns plus `mean` and `std` (ddof=0).
- Baseline: `alpha=1.0`, `solver="cholesky"`; `linear_pca` sets `n_components=6` explicitly. Fold 1 Cholesky is compared with a fresh `svd` refit; train OOF `linear` vs `linear_pca(6)` predictions are compared. Both checks raise above `1e-6` on sqrt and ADR scales and write tables 13 and 14.
- Tuning: `GridSearchCV`, `scoring` dict, `refit="rmse"`, shared CV, `n_jobs=1`, `return_train_score=True`, `groups` passed to fit. `linear`: `alpha=np.logspace(-3, 3, 25)` (126 fits). `linear_pca`: same alphas x `n_components` in `[3, 4, 5, 6]` (501 fits).
- Parameter paths: `regressor__model__alpha`, `regressor__preprocessor__pca__pca__n_components`.
- Selection: lowest mean validation RMSE. One-SE alpha is a diagnostic only (`SE = fold std / sqrt(5)`, fixed at best `n_components` for `linear_pca`).
- Deployment: lowest tuned CV validation RMSE; if within `1e-9`, `linear` wins. `predict` defaults stay `--variant linear --model tuned`.

## Report

`report` reads saved pipelines, `metadata.json`, train and test feature files and tables 06, 08, 14 (if present), 15. It does not re-run the search and does not overwrite pipelines. It updates `metadata.json` and `run_manifest.json`.

### OOF predictions

`predictions/oof_predictions.csv` has one row per train row in train order: `row_id`, `fold`, `dup_group`, `adr_actual`, then for `variant` in `linear`, `linear_pca` and `model` in `baseline`, `tuned`: `<variant>_<model>_pred` and `<variant>_<model>_error`.

Folds are the same shared 5 `GroupKFold` folds. In each fold, clones of the saved baseline and tuned pipelines for both variants are fitted on the fold train part only and predict the fold validation part. This is 5 folds x 2 variants x 2 models = 20 cheap Ridge fits. Each train row is predicted by a model that did not train on it. Error = `prediction - actual`.

### Extended test predictions

`evaluate` keeps writing `predictions/test_predictions.csv` with `row_id`, `adr_actual` and the 4 model prediction/error pairs. `report` rewrites it from the saved pipelines and adds `arrival_month`, `ArrivalDateYear`, `MarketSegment`, `CustomerType`.

Column order written by `report`: `row_id`, `arrival_month`, `ArrivalDateYear`, `MarketSegment`, `CustomerType`, `adr_actual`, then for `linear`, `linear_pca` and `baseline`, `tuned`: `<variant>_<model>_pred`, `<variant>_<model>_error`. Error = `prediction - actual`. `report` logs recomputed test metrics.

### Diagnostic tables (never used for selection)

- `10_error_by_slice.csv`: columns `variant`, `model`, `dimension`, `slice`, `n_rows`, `mae`, `rmse`, `bias`. All 4 models and 4 dimensions of out-of-fold predictions: `arrival_month` (`slice` 1..12), `market_segment`, `arrival_year`, `adr_band` (5 quantile bands of actual OOF ADR). `bias = mean(predicted - actual)`.
- `11_coefficients.csv`: columns `variant`, `model`, `term_type`, `feature`, `original_feature`, `coefficient`, `abs_coefficient`. Tuned pipeline per variant. `term_type=encoded`: one row per Ridge coefficient on encoded preprocessor output columns; `feature` is the real `preprocessor.get_feature_names_out()` name (templates use `verbose_feature_names_out=False`, so no branch prefix); `original_feature` is the source feature (`PCA(numeric)` for PCA columns). `term_type=implied_numeric`: one row per scaled numeric input (`LeadTime`, `total_nights`, `Adults`, `Children`, `Babies`, `ArrivalDateYear`); direct coefficient for `linear`; component coefficient times PCA loadings (`sum_k coef_k * loading_k,j`, from the tuned pipeline's fitted PCA `components_`) for `linear_pca`, shown next to the `linear` values. Coefficients are on the sqrt(ADR) target scale.
- `16_test_residual_summary.csv`: one row per model. Columns `variant`, `model`, `n`, `mean_error`, `std_error`, `min`, `q1`, `median`, `q3`, `max`, `mae`, `rmse`, plus for each value in `LARGE_ERROR_THRESHOLDS = (20, 50)` in `config.py`: `n_abs_error_gt_<threshold>` and `share_abs_error_gt_<threshold>`. Error = `predicted - actual`; counts use strict `abs(error) > threshold`; `std_error` uses ddof=0; quartiles use numpy's default linear method.

### Figures (PNG, 150 dpi, from saved files only, never refitting)

All 12 are written to `outputs/regression/ridge/figures/`. CV figures start with `CV (5 group folds, validation):`; test figures start with `TEST (diagnostic, not used for selection):`; the PCA figure starts with `PCA (train split):`; the coefficient figure starts with `FULL-TRAIN MODEL:` (full-train tuned model, not a CV score). Single-model figures use `metadata.json` `deployment.variant` (fallback `linear`) and its tuned pipeline.

1. `01_alpha_curve.png`: validation RMSE +/- fold std vs alpha (log axis), one line per variant, best and one-SE alpha marked; `linear_pca` at its best `n_components`; one-SE from table 14 or metadata.
2. `02_n_components_curve.png`: `linear_pca` validation RMSE vs `n_components` at the best alpha.
3. `03_cv_baseline_vs_tuned.png`: validation MAE, RMSE and R2 bars for baseline vs tuned per variant, fold std error bars.
4. `04_cv_train_vs_validation.png`: train vs validation RMSE bars per variant and model, fold std, gap annotated.
5. `05_ranked_candidates.png`: all searched candidates per variant ranked by validation RMSE, best star, baseline dashed.
6. `06_pca_scree_cumulative.png`: scree and cumulative explained variance from the `explained_variance` rows of table 15.
7. `07_actual_vs_predicted_oof.png`: OOF actual vs predicted ADR, deployed tuned model, y = x line.
8. `08_actual_vs_predicted_test.png`: test actual vs predicted ADR, deployed tuned model, y = x line.
9. `09_test_residual_histogram.png`: test residual histogram, deployed tuned model, zero and mean lines.
10. `10_residuals_vs_predicted.png`: test residuals vs predicted ADR, deployed tuned model.
11. `11_error_by_month.png`: OOF MAE by arrival month, deployed tuned model, from table 10.
12. `12_coefficients.png`: top 15 encoded Ridge coefficients by absolute value, deployed tuned model, from table 11.

### Publish

Copies `outputs/regression/ridge/tables/*.csv` to `docs/regression/ridge/results/tables/` and `figures/*.png` to `docs/regression/ridge/results/figures/`. Prediction files are never copied. Creates missing folders and replaces same-name files. `docs/` is tracked; `outputs/` and `artifacts/` are git-ignored.

## Commands

```bash
python -m pytest tests/regression/ridge -q
python -m src.regression.ridge check
python -m src.regression.ridge baseline
python -m src.regression.ridge tune
python -m src.regression.ridge evaluate
python -m src.regression.ridge predict --example
python -m src.regression.ridge report
python -m src.regression.ridge publish
```

Other `predict` forms: `--example --variant linear_pca --model baseline` or `--input path/to/records.json --variant linear --model tuned`.

All commands accept `--data-dir`, `--artifacts-dir`, `--out-dir`; relative paths resolve against the project root. The root is found by searching upward for `data/processed/linreg/train_raw_features.csv`.

## Output files

Paths are relative to the project root; names come from `config.py`.

| Path | Contents | Creating command |
| --- | --- | --- |
| `outputs/regression/ridge/tables/01_data_checks.csv` | Train checks, header-only test check, config load, template columns and fit_transform check | check |
| `outputs/regression/ridge/tables/02_feature_inventory.csv` | 19 features + target + group: type, encoding per variant, role, booking-time reason | check |
| `outputs/regression/ridge/tables/03_model_configs.csv` | Full `get_params()` per `(variant, model)` for baseline and tuned | baseline, tune |
| `outputs/regression/ridge/tables/04_baseline_cv_folds.csv` | Baseline fold rows + mean/std (ddof=0) for both variants | baseline |
| `outputs/regression/ridge/tables/05_search_space.csv` | Variant, parameter, values, meaning, why tuned | tune |
| `outputs/regression/ridge/tables/06_search_results.csv` | All searched configurations with train/val metrics, std, timings; sorted by val RMSE per variant | tune |
| `outputs/regression/ridge/tables/07_tuned_cv_folds.csv` | Tuned fold rows + mean/std for both variants | tune |
| `outputs/regression/ridge/tables/08_cv_comparison.csv` | Variant x baseline/tuned fold mean/std and gaps | tune |
| `outputs/regression/ridge/tables/09_test_metrics.csv` | Test MAE/RMSE/R2 for all 4 saved pipelines | evaluate |
| `outputs/regression/ridge/tables/10_error_by_slice.csv` | OOF MAE/RMSE/bias by month, segment, year, ADR band for all 4 models; diagnostic only | report |
| `outputs/regression/ridge/tables/11_coefficients.csv` | Ridge coefficients on encoded features + implied numeric coefficients; diagnostic only | report |
| `outputs/regression/ridge/tables/12_timings.csv` | Step seconds, upserted per command | baseline, tune, evaluate, predict, report, publish |
| `outputs/regression/ridge/tables/13_pca_equivalence.csv` | Train OOF linear vs linear_pca max abs diff (sqrt, ADR), tolerance, passed | baseline |
| `outputs/regression/ridge/tables/14_diagnostics.csv` | Solver agreement, PCA equivalence, negative sqrt share, one-SE alpha, params; upserted per `(variant, model)` | baseline, tune |
| `outputs/regression/ridge/tables/15_pca_explained_variance.csv` | Explained-variance rows + linear_pca CV rows (best overall, best alpha per fixed `n_components`) | tune |
| `outputs/regression/ridge/tables/16_test_residual_summary.csv` | Per-model test residual summary and large-error counts/shares above 20 and 50; diagnostic only | report |
| `outputs/regression/ridge/predictions/oof_predictions.csv` | Train OOF predictions and errors for all 4 models | report |
| `outputs/regression/ridge/predictions/test_predictions.csv` | Test predictions; evaluate base columns, report rewrites extended with booking slice columns | evaluate, report |
| `outputs/regression/ridge/predictions/predictions_<timestamp>.json` | Predict request records and predicted ADR | predict |
| `outputs/regression/ridge/figures/01_alpha_curve.png` | CV figure: validation RMSE +/- std vs alpha | report |
| `outputs/regression/ridge/figures/02_n_components_curve.png` | CV figure: `linear_pca` validation RMSE vs `n_components` | report |
| `outputs/regression/ridge/figures/03_cv_baseline_vs_tuned.png` | CV figure: validation MAE/RMSE/R2 bars, baseline vs tuned | report |
| `outputs/regression/ridge/figures/04_cv_train_vs_validation.png` | CV figure: train vs validation RMSE bars with fold std | report |
| `outputs/regression/ridge/figures/05_ranked_candidates.png` | CV figure: ranked candidates, best and baseline marked | report |
| `outputs/regression/ridge/figures/06_pca_scree_cumulative.png` | PCA figure: scree and cumulative variance from table 15 | report |
| `outputs/regression/ridge/figures/07_actual_vs_predicted_oof.png` | CV figure: OOF actual vs predicted ADR | report |
| `outputs/regression/ridge/figures/08_actual_vs_predicted_test.png` | TEST figure: test actual vs predicted ADR | report |
| `outputs/regression/ridge/figures/09_test_residual_histogram.png` | TEST figure: test residual histogram | report |
| `outputs/regression/ridge/figures/10_residuals_vs_predicted.png` | TEST figure: test residuals vs predicted | report |
| `outputs/regression/ridge/figures/11_error_by_month.png` | CV figure: OOF MAE by arrival month | report |
| `outputs/regression/ridge/figures/12_coefficients.png` | FULL-TRAIN figure: top 15 encoded coefficients by absolute value | report |
| `outputs/regression/ridge/logs/<command>_<timestamp>.log` | Console output copy | every CLI command |
| `outputs/regression/ridge/run_manifest.json` | Appended run records: command, timestamp, git SHA, versions, data shapes, timings, outputs | every CLI command |
| `artifacts/regression/ridge/linear_baseline_pipeline.joblib` | Fitted linear baseline `TransformedTargetRegressor` | baseline |
| `artifacts/regression/ridge/linear_pca_baseline_pipeline.joblib` | Fitted linear_pca baseline `TransformedTargetRegressor` | baseline |
| `artifacts/regression/ridge/linear_tuned_pipeline.joblib` | Fitted linear tuned `TransformedTargetRegressor` | tune |
| `artifacts/regression/ridge/linear_pca_tuned_pipeline.joblib` | Fitted linear_pca tuned `TransformedTargetRegressor` | tune |
| `artifacts/regression/ridge/metadata.json` | Seed, features, CV, preprocessing, baseline, tuning, deployment, test results, report record | all commands update |
| `docs/regression/ridge/results/tables/*.csv` | Copies of `tables/*.csv` (prediction files not copied) | publish |
| `docs/regression/ridge/results/figures/*.png` | Copies of `figures/*.png` | publish |

## Logging and metadata

Each command writes the same text to the console and to a UTF-8 log file under `outputs/regression/ridge/logs/`. `metadata.json` stores seed, target, features, CV scheme, preprocessing config, baseline results, tuning results, diagnostics, test results and (after `report`) report paths/timings. Each command appends to `run_manifest.json`. Timings are upserted per command; diagnostics per `(variant, model)`. `report` and `publish` upsert timings under their own command names.

## Tests

```bash
python -m pytest tests/regression/ridge -q
```

Files: `conftest.py`, `test_data.py`, `test_evaluation.py`, `test_e2e_baseline.py`, `test_reporting.py`. `test_e2e_baseline.py` uses 500 sampled train rows and temporary copies of templates and configs. `test_reporting.py` covers config constants, OOF and extended test prediction builders, tables 10, 11 and 16 on small synthetic inputs, every figure function (non-empty PNG with PNG signature), and `publish` copying tables/figures but not prediction files.

## Requirements

No new packages. `matplotlib` is already in `requirements.txt`; figures use the `Agg` backend. Template sklearn version mismatch warns, never fails.

## Limits and troubleshooting

- No `all` command, no markdown report document, no notebooks or `walkthrough.py`.
- Tables 10, 11 and 16 and all figures are diagnostic or interpretation aids; never used for selection.
- `report` refits only saved configurations for OOF predictions; no search re-run; pipelines are not overwritten; `metadata.json` is updated with a `report` record.
- `publish` copies all `tables/*.csv` and `figures/*.png` present; never prediction files.
- No hard-coded absolute paths; `pathlib`, UTF-8, plain ASCII.
- If `report` says "Required file not found" or "Saved pipeline not found", run `baseline`, `tune`, `evaluate` first. If a table lacks a column, re-run `tune` so tables 06, 08 and 15 match the saved pipelines. If a display error appears, start a fresh Python process; `Agg` is set before `pyplot`.

