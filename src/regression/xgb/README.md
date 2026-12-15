# XGBoost ADR regression

Predicts the Average Daily Rate (ADR) of a city hotel booking at the prediction point **booking creation**.
The model is an `XGBRegressor` inside a pipeline with the cloned `preprocessor_tree.joblib` template.
Model selection uses `GroupKFold(5)` on `dup_group`; the test set is scored only by `evaluate`.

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
py -m src.regression.xgb tune --n-iter 40
py -m src.regression.xgb evaluate
py -m src.regression.xgb predict --example
py -m src.regression.xgb predict --input my_records.json
```

Runtime estimates (not measured by the author; see `12_timings.csv` for real values):
`check` under a minute; `baseline` a few minutes; `tune` with 40 configurations (40 x 5 fits + 1 refit) from about 15 minutes to an hour; `evaluate` and `predict` under a minute.
Use `tune --n-iter 2` for a quick smoke test. `evaluate` scores the test set, so run it once after your final tune.

Common options on every subcommand: `--data-dir`, `--artifacts-dir`, `--out-dir` (relative paths resolve against the project root).
`predict` accepts the 19 model columns or the source labels (`ArrivalDateMonth`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Company`, `PreviousCancellations`).
Input JSON can be one record, a list of records, or `{"records": [...]}`. `predict` uses the tuned pipeline if it exists, otherwise the baseline pipeline.

## Output files

| path | contents | creating command |
|---|---|---|
| `outputs/regression/xgboost/tables/01_data_checks.csv` | data checks: rows, columns, missing cells, target range, template columns | check |
| `outputs/regression/xgboost/tables/02_feature_inventory.csv` | 19 predictors + target + group: type, encoding, role, why known at booking creation | check |
| `outputs/regression/xgboost/tables/03_model_configs.csv` | full `get_params` of baseline (and tuned after `tune`) | baseline, tune |
| `outputs/regression/xgboost/tables/04_baseline_cv_folds.csv` | baseline 5 fold scores + mean + std (ddof=0) for train and validation | baseline |
| `outputs/regression/xgboost/tables/05_search_space.csv` | search space parameters and ranges | tune |
| `outputs/regression/xgboost/tables/06_search_results.csv` | all searched configurations, positive scores, sorted by validation RMSE | tune |
| `outputs/regression/xgboost/tables/07_tuned_cv_folds.csv` | tuned 5 fold scores + mean + std (ddof=0) for train and validation | tune |
| `outputs/regression/xgboost/tables/08_cv_comparison.csv` | baseline vs tuned mean/std and train-vs-validation gaps | tune |
| `outputs/regression/xgboost/tables/09_test_metrics.csv` | one row per model: test MAE, RMSE, R2 | evaluate |
| `outputs/regression/xgboost/tables/12_timings.csv` | command, step, seconds | baseline, tune, evaluate, predict |
| `outputs/regression/xgboost/predictions/test_predictions.csv` | row_id, adr_actual, pred_baseline, pred_tuned, error_baseline, error_tuned | evaluate |
| `outputs/regression/xgboost/predictions/predictions_<timestamp>.json` | input records and predicted ADR per record | predict |
| `outputs/regression/xgboost/logs/<command>_<timestamp>.log` | exactly the console text of that run, tables included | every command |
| `outputs/regression/xgboost/run_manifest.json` | list of runs: command, timestamp, git SHA, versions, data shapes, fit times | every command |
| `outputs/regression/xgboost/figures/` | empty folder in this phase (figures come with `report`) | check |
| `artifacts/regression/xgboost/baseline_pipeline.joblib` | fitted baseline pipeline (preprocessor + XGBRegressor) | baseline |
| `artifacts/regression/xgboost/tuned_pipeline.joblib` | fitted tuned pipeline from `best_estimator_` | tune |
| `artifacts/regression/xgboost/metadata.json` | seed, preprocessing config, CV scheme, baseline params, search space, best params, test results | check, baseline, tune, evaluate |

## Troubleshooting

1. **Wrong working directory:** run from the repository root. Else you get "Could not find the project root". Or pass `--data-dir`, `--artifacts-dir`, `--out-dir`.
2. **Missing xgboost:** run the pip install line above with the same Python you use for `python -m`.
3. **Windows `py` vs `python`:** use `py -m ...` when `python` is not recognised. Both call the same modules.