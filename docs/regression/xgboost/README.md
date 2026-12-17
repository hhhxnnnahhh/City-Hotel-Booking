# XGBoost ADR regression: methods and results

Predicts the Average Daily Rate (ADR) of a city hotel booking at the prediction point **booking creation**.
The model is an `XGBRegressor` in a scikit-learn `Pipeline` with a clone of `preprocessor_tree.joblib`.
The files linked below are copies made by `publish` from `outputs/regression/xgboost/`; the prediction files stay in `outputs/` and are not published.

Full method, leakage audit, protocol and design notes: [XGBoost ADR Methodology](XGBoost_ADR_Methodology.md).

## How to regenerate

Run from the repository root:

```bash
py -m src.regression.xgb check
py -m src.regression.xgb baseline
py -m src.regression.xgb tune
py -m src.regression.xgb evaluate
py -m src.regression.xgb report
py -m src.regression.xgb publish
```

`report` rebuilds the out-of-fold predictions, diagnostics and figures from the saved pipelines and best params in `metadata.json`.
`publish` copies `tables/*.csv` and `figures/*.png` into this `results/` folder.
`tune` without `--n-iter` runs the full search (`n_iter = 40`). A smoke run with another `--n-iter` writes to `smoke_n<N>/` folders unless `--overwrite` is given.
`report` and `publish` stop on a partial search unless `--allow-partial-search` is passed.

## Protocol

- Target: raw ADR, no target transform. Metrics: MAE, RMSE (square root of MSE) and R2 on the original scale.
- Features: 19 booked-at-creation inputs. `ADR` and `dup_group` are never model inputs. See the feature inventory for each decision.
- Preprocessing: the saved `ColumnTransformer` template is cloned (unfitted) into the pipeline and refitted inside every CV fold.
- Cross-validation: `GroupKFold` with `dup_group` as the group, one shared deterministic `cv` object for baseline and search.
- Baseline: `XGBRegressor(tree_method="hist", random_state=42, n_jobs=-1)` with all other defaults.
- Tuning: `RandomizedSearchCV`; optimisation metric is validation RMSE; the search space is in the search space table.
- Test set: scored once by `evaluate` after all model selection; never used for any decision.
- `report` uses the same folds and refits baseline and tuned per fold for out-of-fold predictions.
- Error by slice, residual summary and feature importance are diagnostic only and are never used for tuning or selection.
- Figure titles start with `CV (5 group folds, validation):` for cross-validation figures and `TEST (diagnostic, not used for selection):` for test figures.
- A figure or table from a partial search prints the real `n_iter` in titles (`[PARTIAL SEARCH: n_iter=<n> of 40]`).

## Tables

- [Data checks](results/tables/01_data_checks.csv)
- [Feature inventory](results/tables/02_feature_inventory.csv)
- [Model configurations](results/tables/03_model_configs.csv)
- [Baseline CV folds](results/tables/04_baseline_cv_folds.csv)
- [Search space](results/tables/05_search_space.csv)
- [Search results](results/tables/06_search_results.csv)
- [Tuned CV folds](results/tables/07_tuned_cv_folds.csv)
- [CV comparison](results/tables/08_cv_comparison.csv)
- [Test metrics](results/tables/09_test_metrics.csv)
- [Error by slice (diagnostic)](results/tables/10_error_by_slice.csv)
- [Feature importance (gain, encoded and aggregated)](results/tables/11_feature_importance.csv)
- [Timings](results/tables/12_timings.csv)
- [Test residual summary (diagnostic)](results/tables/13_test_residual_summary.csv)

## Figures

- [Actual vs predicted, out-of-fold](results/figures/01_actual_vs_predicted_oof.png)
- [Actual vs predicted, test](results/figures/02_actual_vs_predicted_test.png)
- [Residual histogram, out-of-fold](results/figures/03_residual_histogram.png)
- [Residual vs predicted, out-of-fold](results/figures/04_residual_vs_predicted.png)
- [Error by arrival month, out-of-fold](results/figures/05_error_by_month.png)
- [Baseline vs tuned bars, test](results/figures/06_baseline_vs_tuned.png)
- [Search results: validation RMSE vs learning rate](results/figures/07_search_val_rmse_vs_learning_rate.png)
- [Search results: validation RMSE vs max depth](results/figures/08_search_val_rmse_vs_max_depth.png)
- [Gain importance bars, aggregated](results/figures/09_feature_importance.png)
- [CV train vs validation RMSE](results/figures/10_cv_train_vs_validation.png)
- [CV metrics, baseline vs tuned](results/figures/11_cv_metrics_baseline_vs_tuned.png)
- [Search candidates ranked by validation RMSE](results/figures/12_search_ranked_candidates.png)
- [Test residual histogram, baseline and tuned](results/figures/13_test_residual_histogram.png)