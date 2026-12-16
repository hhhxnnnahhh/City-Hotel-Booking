# XGBoost ADR regression

Predicts the Average Daily Rate (ADR) of a city hotel booking at the prediction point **booking creation**.
The model is an `XGBRegressor` inside a pipeline with the cloned `preprocessor_tree.joblib` template.
Model selection uses `GroupKFold(5)` on `dup_group`; the test set is scored only by `evaluate` and re-read by `report`.

## Prerequisites

Run every command from the repository root (the folder that contains `data/processed/linreg/train_raw_features.csv`).
Windows install line: `py -m pip install xgboost scipy joblib matplotlib pytest`
Other shells: `python -m pip install xgboost scipy joblib matplotlib pytest`
The template was pickled with a fixed scikit-learn version. A different version only logs a warning.

## Commands, in run order

```bash
py -m pytest tests/regression/xgb -q
py -m src.regression.xgb check
py -m src.regression.xgb baseline
py -m src.regression.xgb tune
py -m src.regression.xgb evaluate
py -m src.regression.xgb report
py -m src.regression.xgb publish
py -m src.regression.xgb predict --example
py -m src.regression.xgb predict --input my_records.json
```

`tune` without `--n-iter` runs the full search (`N_ITER_DEFAULT = 40` configurations).
A smoke test with a different count, for example `py -m src.regression.xgb tune --n-iter 2`, writes to
`artifacts/regression/xgboost/smoke_n2/` and `outputs/regression/xgboost/smoke_n2/` instead of the normal
folders, unless you also pass `--overwrite`.
`report` and `publish` stop with a clear error when the recorded search is partial (`search_is_full` is false)
unless you pass `--allow-partial-search`. A figure or table from a partial search prints the real `n_iter`
in titles as `[PARTIAL SEARCH: n_iter=<n> of 40]`.
Old metadata without `search_is_full` is handled safely: the flag is derived from the recorded `n_iter`,
the last tune entry in `run_manifest.json`, or the row count of `06_search_results.csv`.

Or run the whole pipeline in one command: `py -m src.regression.xgb all`
`all` runs check, baseline, tune, evaluate, report and publish in this order and logs to one `logs/all_<timestamp>.log`.
`all` accepts only the full search: `--n-iter` must equal `N_ITER_DEFAULT` (omit it for the default).

Runtime estimates (not measured by the author; see `12_timings.csv` for real values):
`check` under a minute; `baseline` a few minutes; `tune` with 40 configurations (40 x 5 fits + 1 refit) from about 15 minutes to an hour;
`evaluate`, `predict` and `publish` under a minute; `report` refits baseline and tuned on each of the 5 folds (10 refits), a few minutes.
Use `tune --n-iter 2` for a quick smoke test. `evaluate` scores the test set, so run it once after your final tune.
Common options on every subcommand: `--data-dir`, `--artifacts-dir`, `--out-dir` (relative paths resolve against the project root).
`predict` accepts the 19 model columns or the source labels (`ArrivalDateMonth`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Company`, `PreviousCancellations`).
Input JSON can be one record, a list of records, or `{"records": [...]}`. `predict` uses the tuned pipeline if it exists, otherwise the baseline pipeline.

`report` uses the saved tuned pipeline and the best params in `metadata.json`; it does 5 baseline refits and 5 tuned refits on the shared folds to get out-of-fold predictions, one per train row, where each row is predicted by models that did not train on it.
`report` regenerates `test_predictions.csv` from the saved pipelines. Test targets are read only by `evaluate` and `report`.
`report` writes `13_test_residual_summary.csv` from the saved `test_predictions.csv`.
`publish` copies `tables/*.csv` and `figures/*.png` (never prediction files) into `docs/regression/xgboost/results/tables/` and `docs/regression/xgboost/results/figures/`.

Figure titles start with `CV (5 group folds, validation):` for cross-validation figures and with
`TEST (diagnostic, not used for selection):` for test figures. The feature importance figure is labelled
`FULL-TRAIN MODEL:` because it describes the pipeline fitted on all train rows.

## Output files

| path | contents | creating command |
|---|---|---|
| `outputs/regression/xgboost/tables/01_data_checks.csv` | data checks: rows, columns, missing cells, target range, template columns | check |
| `outputs/regression/xgboost/tables/02_feature_inventory.csv` | 19 predictors + target + group: type, encoding, role, why known at booking creation | check |
| `outputs/regression/xgboost/tables/03_model_configs.csv` | full `get_params` of baseline (and tuned after `tune`) | baseline, tune |
| `outputs/regression/xgboost/tables/04_baseline_cv_folds.csv` | baseline 5 fold scores + mean + std (ddof=0) for train and validation | baseline |
| `outputs/regression/xgboost/tables/05_search_space.csv` | search space parameters, ranges, notes, and plain-language columns `why_tuned`, `effect_if_increased`, `risk` | tune |
| `outputs/regression/xgboost/tables/06_search_results.csv` | all searched configurations, positive scores, sorted by validation RMSE | tune |
| `outputs/regression/xgboost/tables/07_tuned_cv_folds.csv` | tuned 5 fold scores + mean + std (ddof=0) for train and validation | tune |
| `outputs/regression/xgboost/tables/08_cv_comparison.csv` | baseline vs tuned mean/std and train-vs-validation gaps | tune |
| `outputs/regression/xgboost/tables/09_test_metrics.csv` | one row per model: test MAE, RMSE, R2 | evaluate |
| `outputs/regression/xgboost/tables/10_error_by_slice.csv` | tuned out-of-fold MAE, RMSE and bias (pred - actual) by arrival month, market segment, arrival year and ADR band; diagnostic only, never used for tuning | report |
| `outputs/regression/xgboost/tables/11_feature_importance.csv` | tuned model gain importance: `aggregated` rows for the 19 original features and `encoded` rows per encoded column, with rank, gain and share | report |
| `outputs/regression/xgboost/tables/12_timings.csv` | command, step, seconds | baseline, tune, evaluate, predict, report, publish |
| `outputs/regression/xgboost/tables/13_test_residual_summary.csv` | test residual summary per model: n, mean_error (bias, pred - actual), std_error, min, q1, median, q3, max, mae, rmse, and count/share of abs error above each `LARGE_ERROR_THRESHOLDS` value; diagnostic only | report |
| `outputs/regression/xgboost/predictions/test_predictions.csv` | row_id, arrival_month, ArrivalDateYear, MarketSegment, CustomerType, adr_actual, pred_baseline, pred_tuned, error_baseline, error_tuned | evaluate, report |
| `outputs/regression/xgboost/predictions/oof_predictions.csv` | one row per train row: row_id, fold, dup_group, adr_actual, pred_baseline, pred_tuned, error_baseline, error_tuned, abs_error_baseline, abs_error_tuned (out-of-fold) | report |
| `outputs/regression/xgboost/predictions/predictions_<timestamp>.json` | input records and predicted ADR per record | predict |
| `outputs/regression/xgboost/figures/01_actual_vs_predicted_oof.png` | CV figure: out-of-fold actual vs predicted ADR, tuned model, with the y = x line | report |
| `outputs/regression/xgboost/figures/02_actual_vs_predicted_test.png` | TEST figure: test actual vs predicted ADR, tuned model, with the y = x line | report |
| `outputs/regression/xgboost/figures/03_residual_histogram.png` | CV figure: histogram of out-of-fold tuned residuals (predicted - actual) | report |
| `outputs/regression/xgboost/figures/04_residual_vs_predicted.png` | CV figure: out-of-fold tuned residuals vs predicted ADR | report |
| `outputs/regression/xgboost/figures/05_error_by_month.png` | CV figure: out-of-fold tuned MAE by arrival month | report |
| `outputs/regression/xgboost/figures/06_baseline_vs_tuned.png` | TEST figure: test MAE, RMSE and R2 bars for baseline vs tuned | report |
| `outputs/regression/xgboost/figures/07_search_val_rmse_vs_learning_rate.png` | CV figure: search configurations validation RMSE vs `model__learning_rate`, best marked | report |
| `outputs/regression/xgboost/figures/08_search_val_rmse_vs_max_depth.png` | CV figure: search configurations validation RMSE vs `model__max_depth`, best marked | report |
| `outputs/regression/xgboost/figures/09_feature_importance.png` | FULL-TRAIN figure: tuned model gain importance bars aggregated to the 19 original features | report |
| `outputs/regression/xgboost/figures/10_cv_train_vs_validation.png` | CV figure: train and validation mean RMSE bars for baseline and tuned, std error bars, gap annotated | report |
| `outputs/regression/xgboost/figures/11_cv_metrics_baseline_vs_tuned.png` | CV figure: three validation panels (MAE, RMSE, R2), mean +/- std across folds | report |
| `outputs/regression/xgboost/figures/12_search_ranked_candidates.png` | CV figure: all searched candidates ranked by validation RMSE +/- std, best highlighted, dashed line for baseline validation RMSE, title with candidate count | report |
| `outputs/regression/xgboost/figures/13_test_residual_histogram.png` | TEST figure: overlaid baseline and tuned test residual histograms, zero line and mean line for each model | report |
| `outputs/regression/xgboost/logs/<command>_<timestamp>.log` | exactly the console text of that run, tables included | every command |
| `outputs/regression/xgboost/run_manifest.json` | list of runs: command, timestamp, git SHA, versions, data shapes, fit times; tune entries also record `n_iter` and `search_is_full` | every command |
| `artifacts/regression/xgboost/baseline_pipeline.joblib` | fitted baseline pipeline (preprocessor + XGBRegressor) | baseline |
| `artifacts/regression/xgboost/tuned_pipeline.joblib` | fitted tuned pipeline from `best_estimator_` | tune |
| `artifacts/regression/xgboost/metadata.json` | seed, preprocessing config, CV scheme, baseline params, search space, best params, tuning `n_iter` and `search_is_full`, test results, report info | check, baseline, tune, evaluate, report |
| `artifacts/regression/xgboost/smoke_n<N>/` | smoke-run pipelines, metadata and tables/figures when `tune --n-iter N` with N != 40 and no `--overwrite` | tune |
| `outputs/regression/xgboost/smoke_n<N>/` | smoke-run tables, figures, logs and manifest when `tune --n-iter N` with N != 40 and no `--overwrite` | tune |
| `docs/regression/xgboost/results/tables/*.csv` | copies of `tables/*.csv` for GitHub links (not prediction files) | publish |
| `docs/regression/xgboost/results/figures/*.png` | copies of `figures/*.png` for GitHub links (not prediction files) | publish |
| `docs/regression/xgboost/README.md` | methods, protocol and links to the published tables and figures (tracked in git) | tracked manually |

## Troubleshooting

1. **Wrong working directory:** run from the repository root. Else you get "Could not find the project root". Or pass `--data-dir`, `--artifacts-dir`, `--out-dir`.
2. **Missing xgboost:** run the pip install line above with the same Python you use for `python -m`.
3. **Windows `py` vs `python`:** use `py -m ...` when `python` is not recognised. Both call the same modules.
4. **Partial search error from `report` or `publish`:** run the full `py -m src.regression.xgb tune` first. Use `--allow-partial-search` only for a smoke test; those outputs are diagnostic only.