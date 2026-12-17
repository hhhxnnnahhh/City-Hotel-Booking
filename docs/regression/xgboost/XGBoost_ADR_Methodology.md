# XGBoost ADR Regression: Methodology

This document explains how the XGBoost ADR regression package works and why it is built this way.
It is written for a reader who is new to the package.

Companion files:

- [Methods and published results](README.md)
- [Package README and commands](../../../src/regression/xgb/README.md)
- [Guided walkthrough notebook script](../../../src/regression/xgb/notebooks/walkthrough.py)
- [Published tables and figures](results/)

This document gives no result values, no best parameters, no timings, and no performance conclusions.
Those belong to the published results and to section 13, which contains placeholders only.

## Contents

- [1. Purpose and scope](#1-purpose-and-scope)
- [2. Data and split design](#2-data-and-split-design)
- [3. Prediction point and leakage audit](#3-prediction-point-and-leakage-audit)
- [4. Preprocessing for tree models](#4-preprocessing-for-tree-models)
- [5. How XGBoost works in plain language](#5-how-xgboost-works-in-plain-language)
- [6. Experimental protocol](#6-experimental-protocol)
- [7. Hyperparameter search design](#7-hyperparameter-search-design)
- [8. Software design](#8-software-design)
- [9. Inference](#9-inference)
- [10. Reproducibility](#10-reproducibility)
- [11. How to read the figures and tables](#11-how-to-read-the-figures-and-tables)
- [12. Assumptions and limitations of the design](#12-assumptions-and-limitations-of-the-design)
- [13. Results: placeholders only](#13-results-placeholders-only)
  - [13.1 Baseline CV](#131-baseline-cv)
  - [13.2 Overfitting check](#132-overfitting-check)
  - [13.3 Tuning outcome](#133-tuning-outcome)
  - [13.4 Final test](#134-final-test)
  - [13.5 Test residuals and error analysis](#135-test-residuals-and-error-analysis)
  - [13.6 Feature importance](#136-feature-importance)
  - [13.7 Discussion](#137-discussion)
- [14. Glossary](#14-glossary)
- [15. File map](#15-file-map)

## 1. Purpose and scope

The package predicts the Average Daily Rate (ADR) of a city hotel booking with an `XGBRegressor`.
The prediction point is **booking creation**: the model uses only information that exists when the booking is created.

The scope of this document is the design of the package:

- the data split and the leakage controls;
- the preprocessing reused from the shared regression preparation;
- the cross-validation protocol and the metric definitions;
- the hyperparameter search and its safety guard;
- the software layout, outputs, inference contract and reproducibility rules;
- how to read each table and figure;
- the places where result values must be written later.

The scope does not include quoting or interpreting result values.
Read [the methods and results page](README.md) and the files in `results/` for values after a full run.

### Traceability

The requirement text below paraphrases `XGB_SPEC.md` so this document can be read alone.
`XGB_SPEC.md` is the source of truth.

| Requirement (paraphrased from `XGB_SPEC.md`) | Where it is met | Main files |
|---|---|---|
| Predict raw ADR as a regression task with `XGBRegressor`. | Sections 2, 5, 6 | `config.py`, `training.py` |
| Predict at booking creation and use only inputs known at that point. | Sections 3, 4 | `data.py`, `config.py`, table 02 |
| Reuse the shared train/test split and the tree preprocessing template; create no new split. | Sections 2, 4 | `config.py`, `data.py` |
| Respect near-duplicate rows: grouped 5-fold CV on `dup_group`, no shuffle, same folds for baseline and tuned, test set never used for a decision. | Sections 2, 6 | `data.py`, `training.py` |
| Define a clear baseline and compare it with the tuned model on CV, with mean, standard deviation and train-vs-validation gaps. | Sections 5, 6 | `training.py`, `evaluation.py` |
| Tune with `RandomizedSearchCV`, seed 42, 40 iterations, optimise validation RMSE, and explain the search space. | Section 7 | `config.py`, `evaluation.py`, `training.py` |
| Save fitted baseline and tuned pipelines and metadata; save the tuned pipeline from `best_estimator_` without another fit. | Sections 8, 10 | `training.py`, `config.py` |
| Score the test set once after all selection and report MAE, RMSE and R2 for both models; test diagnostics are diagnostic only. | Sections 6, 11 | `training.py`, `reporting.py` |
| Provide inference through `predict_adr` and the `predict` command, accept the agreed input forms, and reject arrival years outside 2015-2017. | Section 9 | `data.py`, `training.py`, `cli.py` |
| Write tables, figures, logs and a run manifest; publish copies of tables and figures to the docs folder. | Sections 8, 11 | `reporting.py`, `cli.py`, `logging_utils.py` |
| Make runs reproducible with seed 42, root discovery and recorded versions, and cover Phase 3 behavior with tests. | Sections 10, 15 | `config.py`, `tests/regression/xgb/test_reporting_phase3.py` |
| Phase 3 additions: large-error thresholds, search-space explanations, test residual summary, figures 10-13, CV/TEST title labels, partial-search guard. | Sections 7, 8, 11, 13 | `config.py`, `reporting.py`, `cli.py`, `evaluation.py` |

## 2. Data and split design

The package does not create a new split. It reuses the split made by the shared linear-regression preparation under `data/processed/linreg/`.

| File | Content | Role |
|---|---|---|
| [`train_raw_features.csv`](../../../data/processed/linreg/train_raw_features.csv) | 62,662 rows: 19 model features + `ADR` + `dup_group` | Training and cross-validation |
| [`test_raw_features.csv`](../../../data/processed/linreg/test_raw_features.csv) | 15,903 rows: 19 model features + `ADR`; no `dup_group` | One-time final test evaluation |
| [`preprocessor_tree.joblib`](../../../data/processed/linreg/preprocessor_tree.joblib) | Unfitted scikit-learn `ColumnTransformer` template | Cloned into each pipeline |
| [`preprocessing_config.json`](../../../data/processed/linreg/preprocessing_config.json) | Feature lists and CV settings | Provenance |
| [`column_decisions.csv`](../../../data/processed/linreg/column_decisions.csv) | Keep/drop decisions and reasons | Leakage audit |

The two files share the same feature definition.
There are 19 model features and 0 missing cells.
Arrival years in the data are 2015-2017.

`dup_group` identifies sets of identical rows in the train file.
There are 39,587 unique groups.
Identical rows are not independent, so all rows of one group stay together.
`GroupKFold(5)` splits the train rows on `dup_group`.
No shuffle is used, so the folds are deterministic.
The same fold object is shared by the baseline CV, the hyperparameter search, the tuned CV and the out-of-fold reporting.
`dup_group` is a group key only and is never a model input.
`ADR` is the target and is never a model input.

The test set is a holdout.
`evaluate` reads its targets once, after all model selection.
`report` re-reads the saved test predictions and saved pipelines for diagnostics.
No command uses the test targets to choose a feature, a hyperparameter or a model.

The project root is found by searching upward for `data/processed/linreg/train_raw_features.csv`.
No absolute paths are hard-coded.

## 3. Prediction point and leakage audit

The prediction point is booking creation.
A feature is allowed only if its value is known when the booking is created.

The audit starts from the shared column decisions.
The full list is in [`column_decisions.csv`](../../../data/processed/linreg/column_decisions.csv).
Each kept feature has a reason in `02_feature_inventory.csv`, column `why_known_at_booking_creation`.

Columns removed for leakage or non-availability:

| Group | Columns | Reason |
|---|---|---|
| Outcome and after-stay fields | `ReservationStatus`, `ReservationStatusDate`, `IsCanceled` | Known only after the stay or the cancellation; direct target leakage. |
| Fields recorded after booking creation | `AssignedRoomType`, `room_changed`, `BookingChanges`, `has_booking_changes`, `TotalOfSpecialRequests`, `RequiredCarParkingSpaces`, `requires_parking`, `DaysInWaitingList`, `has_waiting_list`, `waiting_lead_ratio` | Can change between booking creation and arrival. |
| Identifiers and raw dates | `arrival_date`, `ArrivalDateDayOfMonth`, `ArrivalDateWeekNumber`, `ArrivalDateMonth` as text | Replaced by `arrival_month` and `arrival_dow`, which are derived from the arrival date chosen at booking. |
| Redundant copies | `total_guests`, `has_children`, `StaysInWeekendNights`, `StaysInWeekNights`, `has_history`, `has_past_stays`, previous-stay counts, `has_agent`, `Company` | Replaced by one compact feature: `total_nights`, `has_previous_cancellations`, `has_company`, and so on. |
| Never a model input | `ADR`, `dup_group` | `ADR` is the target; `dup_group` is only a CV group key. |

The 19 allowed features are:

- numeric: `LeadTime`, `total_nights`, `Adults`, `Children`, `Babies`, `ArrivalDateYear`;
- binary: `IsRepeatedGuest`, `has_previous_cancellations`, `has_company`;
- categorical: `arrival_month`, `arrival_dow`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `CustomerType`, `Agent`.

Code-level safeguards:

- `data.load_train_raw` and `data.load_test_raw` accept only the required columns.
- `training.run_check` reads only the header of the test file (`nrows=0`). It does not read test target values.
- `evaluate` and `report` are the only commands that use test targets.
- `training.make_search_space` and `build_pipeline` expose only the pipeline step `model__...`; the preprocessor input list is checked against `MODEL_FEATURES`.
- `data.prepare_inputs` builds the 19 model columns from raw records at inference time.

## 4. Preprocessing for tree models

The package clones the saved `preprocessor_tree.joblib` template into a scikit-learn `Pipeline` with two steps: `preprocessor` and `model`.
The template is unfitted. It is fitted inside every CV fold, inside the search, and on the full train set for saved pipelines.
This keeps fold information out of the fitted encoder.

The `ColumnTransformer` has these groups:

| Column group | Columns | Treatment |
|---|---|---|
| Numeric | `LeadTime`, `total_nights`, `Adults`, `Children`, `Babies`, `ArrivalDateYear` | Passthrough, no scaling |
| Binary | `IsRepeatedGuest`, `has_previous_cancellations`, `has_company` | Passthrough |
| Categorical | `arrival_month`, `arrival_dow`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `CustomerType`, `Agent` | `OneHotEncoder` |

`OneHotEncoder` settings: `drop=None`, `min_frequency=100`, `handle_unknown="infrequent_if_exist"`, `sparse_output=False`.
The output is a dense numeric matrix.
Categories with fewer than 100 rows in the fitting fold are grouped into an infrequent bucket.
A category never seen during fitting is mapped to the infrequent bucket at inference instead of raising an error.
The encoder is fitted inside each fold, so the frequency count uses only training rows.

Why this is right for trees:

- Trees split on thresholds. Scaling and log transforms of a single feature keep the order of values, so they add no useful information for a tree. Tree models also do not need standardization for numeric stability.
- One-hot encoding turns nominal values into numeric columns that a tree can split on.
- The target stays as raw ADR. No log transform is applied. Errors and metrics therefore stay in ADR units, and no inverse transform is needed at prediction time.
- The template is shared with the tree preprocessing of the shared regression stage, so the model pipeline stays compatible with the project.

String handling:

- CSV files are read with `keep_default_na=False` and `na_values=[""]`, so the literal category `"None"` is not turned into a missing value.
- `arrival_month` is stored as `"1"` to `"12"`.
- `arrival_dow` is stored as `"0"` (Monday) to `"6"` (Sunday).
- `Agent` is stored as a string; a trailing `.0` is removed, and a missing agent becomes `"None"`.
- The template was pickled with scikit-learn 1.9.1. Loading a different version logs a warning and continues. The warning is not silent because preprocessor behavior can differ between versions.

The templates and fit behavior are checked by:

- `01_data_checks.csv`: template class, input columns, transform of the first five train rows, missing values after transform;
- `02_feature_inventory.csv`: type and encoding of every feature;
- `03_model_configs.csv`: full `get_params()` of the models.

## 5. How XGBoost works in plain language

A decision tree asks a series of yes/no questions about features, such as "is `LeadTime` above 30?".
Each answer leads to a smaller group of bookings, until a leaf gives a predicted ADR.
One tree alone tends to be either too simple or too fitted to the training rows.

Boosting builds many small trees one after another.
Each new tree is trained to reduce the errors that the earlier trees still make.
The final prediction is the sum of all tree contributions, scaled by the learning rate, plus a starting score.
This lets the model learn smooth curves and interactions between features.

The main controls are:

- `n_estimators`: how many trees are added;
- `learning_rate`: how much each tree moves the prediction;
- `max_depth`: how many questions a tree may ask in a row;
- `min_child_weight`: the minimum weight needed to make a new leaf;
- `subsample` and `colsample_bytree`: the share of rows and features sampled for each tree;
- `reg_alpha` and `reg_lambda`: penalties on leaf weights.

`tree_method="hist"` builds the trees from feature histograms.
It is fast for tabular data and is the chosen method for both baseline and tuned models.

Why this model was chosen:

- ADR depends on nonlinear effects and interactions, such as stay length with season and market segment. Trees handle these naturally.
- The data mixes numeric, binary and categorical features. Trees need no scaling and work well after one-hot encoding.
- XGBoost has built-in regularization and handles many rows well with histogram trees.
- The project already has a matching tree preprocessing template.
- The model can be seeded and run deterministically on fixed folds.
- Gain importance is available for diagnostics.

This document does not claim that XGBoost is the best model for this dataset.
That would need a comparison with other model families, which is outside this package.

### Baseline definition

The baseline is:

```python
XGBRegressor(tree_method="hist", random_state=42, n_jobs=-1)
```

Every other parameter stays at the xgboost default.
The baseline is a real XGBoost model, not a dummy mean predictor.
It is the reference that shows what tuning adds.
The tuned model uses the same class, the same seed, the same tree method, the same target and the same folds.
Only the eight searched hyperparameters can differ.

## 6. Experimental protocol

### Cross-validation

`GroupKFold` with 5 splits is applied to the train rows, grouped by `dup_group`.
No shuffle is used.
The folds are deterministic and are shared by all steps:

- `baseline`: baseline CV;
- `tune`: `RandomizedSearchCV` and the per-fold tuned CV;
- `report`: out-of-fold predictions for both models.

```mermaid
flowchart TD
    A["Train rows with dup_group"] --> B["GroupKFold(n_splits=5), no shuffle"]
    B --> C1["Fold 1: fit on 4/5 of groups, score on 1/5"]
    B --> C2["Fold 2: fit on 4/5 of groups, score on 1/5"]
    B --> C3["Fold 3 ... Fold 5: same rule"]
    C1 --> D["Per-fold train and validation MAE, RMSE, R2"]
    C2 --> D
    C3 --> D
    D --> E["Mean and std across the 5 folds (ddof=0)"]
```

Each fold clones the unfitted preprocessor and a fresh `XGBRegressor`.
For each fold, scikit-learn stores scores on the fold training rows and on the held-out validation rows.
Tables 04 and 07 hold the fold rows.
The summary uses the mean and standard deviation across the five folds with `ddof=0`.
The standard deviation is therefore a population value over the five folds, not a sample estimate.

### Metrics

The scoring dictionary is:

```python
SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}
```

For each fold:

- `MAE = mean(abs(prediction - actual))`
- `RMSE = sqrt(mean((prediction - actual) ** 2))`
- `R2 = 1 - sum((actual - prediction) ** 2) / sum((actual - mean(actual)) ** 2)`

MAE is the average error size in ADR units.
RMSE is also in ADR units, but squaring gives large errors more weight.
R2 is unitless: 1 is a perfect fit, 0 is no better than predicting the mean, and negative values are possible.

The residual is `prediction - actual`.
A positive residual means the model predicted too high.
A positive mean residual means the model over-predicts on average.
This sign convention is used in the prediction files, the residual summary and the figures.

### Sign flipping

`cross_validate` and `RandomizedSearchCV` use scikit-learn's scorer names that begin with `neg_`.
Their raw scores for MAE and RMSE are negative, so higher is better internally.
`evaluation.py` multiplies those two scores by -1 before writing tables or plotting.
R2 is not flipped.
All reported errors are positive, so lower is better for MAE and RMSE.

### Refit logic and fit counts

| Command | What it fits | Count |
|---|---|---|
| `baseline` | 5 CV fits, then 1 full-train fit saved as `baseline_pipeline.joblib` | 6 fits |
| `tune` | `RandomizedSearchCV` with 40 configurations and 5 folds = 200 fits; `refit="rmse"` adds 1 full-train refit of the best configuration; saved as `tuned_pipeline.joblib` | 201 fits |
| `tune` (after search) | 5 CV fits of a clone of the best configuration for table 07 | 5 fits |
| `evaluate` | 1 fresh full-train baseline refit; the tuned pipeline is loaded from disk | 1 fit |
| `report` | 5 baseline fold refits + 5 tuned fold refits for out-of-fold predictions | 10 fits |

The tuned pipeline is saved from `search.best_estimator_`.
That estimator is already fitted on the full train set by `refit`, so it is not fitted again.
No early stopping is used anywhere.
`n_estimators` is fixed by the configuration rather than chosen by an early-stopping round.

The search total is 201 fits because:
`40 configurations × 5 folds = 200`, plus `1 refit = 201`.

### Fair baseline and tuned comparison

- Both models use the same train rows, the same `GroupKFold(5)` folds and the same metric definitions.
- Both pipelines clone the same preprocessor template and fit it inside each fold.
- Both models predict raw ADR.
- The baseline used in `evaluate` is a fresh clone refitted on the full train set, not a stale saved object.
- Tuning decisions use validation folds only.
- `reference` labels: baseline and tuned are compared on validation mean ± std in table 08 and figures 10 and 11.
- Train-vs-validation gaps in table 08 use validation minus train for errors, and train minus validation for R2.
  A positive gap means the model does better on its training rows than on validation rows.
- The test set is scored once by `evaluate`, only after selection.
- `report` uses the same folds again to get one out-of-fold prediction per train row.
  Each train row is predicted by a model that did not train on that row or on its duplicate group.

## 7. Hyperparameter search design

The search is `RandomizedSearchCV` over eight parameters of the `model` step.
The full machine-readable table is `05_search_space.csv` with columns `parameter`, `distribution`, `low`, `high`, `note`, `why_tuned`, `effect_if_increased`, `risk`.

| Parameter | Range | Why tuned | Effect if increased | Risk |
|---|---|---|---|---|
| `model__n_estimators` | `randint`: 200 to 999, upper bound 1000 exclusive | Number of trees; controls the bias-variance balance and fit time | More trees can reduce bias; validation error often falls and then flattens; fit time grows | Slow tuning and training; little gain beyond a plateau; more memory |
| `model__learning_rate` | `loguniform`: 0.02 to 0.2 | Step size of each tree; interacts with the number of trees and tree depth | Larger steps fit the train signal faster and can lower bias, but can overfit and become unstable | Overfitting; validation scores depend more on the exact number of trees |
| `model__max_depth` | `randint`: 3 to 10, upper bound 11 exclusive | Tree depth; main control of interaction order and model complexity | Deeper trees capture more interactions but also fit noise; fit time grows | Overfitting; slower fits |
| `model__min_child_weight` | `randint`: 1 to 10, upper bound 11 exclusive | Minimum weight in a leaf; regularizes leaf size | Larger values make trees more conservative and can reduce variance, but can underfit | Underfitting; weak fit on small market segments |
| `model__subsample` | `uniform`: 0.6 to 1.0 | Share of train rows sampled for each tree; adds randomness that can reduce variance | More rows per tree; less randomness; less regularization by sampling | Overfitting; loses part of the sampling benefit |
| `model__colsample_bytree` | `uniform`: 0.5 to 1.0 | Share of features sampled for each tree; decorrelates trees | More features per tree; uses the strongest features more often; less regularization | Overfitting; slower fits |
| `model__reg_lambda` | `loguniform`: 0.1 to 10 | L2 penalty on leaf weights; shrinks large leaf values | Stronger shrinkage and smoother predictions; can underfit if too large | Underfitting when too high |
| `model__reg_alpha` | `loguniform`: 0.001 to 1 | L1 penalty on leaf weights; drives some weights to zero | More sparsity and more conservative splits; can underfit if too large | Underfitting when too high |

The parameter prefix `model__` is the pipeline step name.
For `randint`, the upper bound is exclusive.
`loguniform` gives equal probability to each order of magnitude.

Search settings:

- optimisation metric: validation RMSE, through `scoring=SCORING` and `refit="rmse"`;
- `n_iter`: 40 by default (`N_ITER_DEFAULT`);
- `cv`: the shared `GroupKFold(5)` object;
- `n_jobs=1` inside the search so configurations run in a fixed order;
- `random_state=42`;
- `return_train_score=True`;
- `verbose=2`, captured into the command log;
- results are sorted by validation RMSE and stored with positive scores in `06_search_results.csv`.

Why random search:

- The space has eight parameters with integer, uniform and log-uniform distributions. An exhaustive grid would need many combinations.
- Random search visits more distinct values per parameter for the same number of fits.
- With a fixed seed, the sampled configurations are reproducible.
- The search is not claimed to find the global optimum. It is a fixed-budget search whose result is conditional on the sample.

Why 40 iterations:

- 40 configurations × 5 folds + 1 refit = 201 fits. This is long enough to explore all eight parameters and still practical for a local run.
- A full search is defined as `n_iter == N_ITER_DEFAULT` (40). Any other value is treated as partial.

### Partial-search guard

A short search is useful for smoke tests, but its results must not be mistaken for the full experiment.

- `tune --n-iter N` with `N != 40` writes artifacts and tables under `smoke_n<N>/` inside the artifacts and outputs folders, unless `--overwrite` is given.
- `metadata.json` and the tune entry in `run_manifest.json` record `n_iter` and `search_is_full` (`n_iter == N_ITER_DEFAULT`).
- `report` and `publish` stop with a clear error when `search_is_full` is false, unless `--allow-partial-search` is given.
- With `--allow-partial-search`, a warning is logged and every figure title gets the suffix `[PARTIAL SEARCH: n_iter=<n> of <40>]` with the real iteration count.
- `run_all` rejects a non-default `n_iter`; the one-command pipeline is reserved for a full search.
- When old metadata has no `search_is_full`, `report` derives it from the recorded `n_iter` or from the row count of `06_search_results.csv`. It does not crash on old outputs.
- `--overwrite` writes a partial run to the normal folders, but `search_is_full` stays false, so the report and publish guard still applies.
- A smoke tune reads `04_baseline_cv_folds.csv` from the base folder when the smoke folder does not have its own copy.

## 8. Software design

### Layout

```text
src/regression/xgb/
├── README.md
├── __init__.py
├── __main__.py
├── cli.py
├── config.py
├── data.py
├── evaluation.py
├── logging_utils.py
├── reporting.py
├── training.py
└── notebooks/
    └── walkthrough.py

tests/regression/xgb/
├── conftest.py
├── test_data.py
├── test_e2e_baseline.py
├── test_evaluation.py
├── test_reporting.py
└── test_reporting_phase3.py

docs/regression/xgboost/
├── README.md
├── XGBoost_ADR_Methodology.md
└── results/
    ├── tables/
    └── figures/
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Constants, seed, feature specs, search space, paths (`XgbPaths`, `make_paths`, `find_project_root`, `ensure_output_dirs`, `tune_output_paths`), table and figure names, `LARGE_ERROR_THRESHOLDS` |
| `data.py` | CSV reading that keeps `"None"`, column checks, feature/target split, `GroupKFold`, template loading with version warning, input normalization and `prepare_inputs` |
| `evaluation.py` | Scoring dictionary, metric computation, fold tables, fold summaries, search-space and search-result tables with the Phase 3 text columns, CV comparison, test metrics, timings, CSV writing |
| `training.py` | `run_check`, `run_baseline`, `run_tune`, `run_evaluate`, `load_inference_pipeline`, `predict_adr`, `run_predict` |
| `reporting.py` | `run_report`, `run_publish`, `run_all`, title prefixes, search-status guard, test residual summary, figures 01-13 |
| `logging_utils.py` | Per-command logger and log file, stdout capture for the search, JSON read/write, run manifest append, git SHA, versions, timestamps, table logging |
| `cli.py`, `__main__.py`, `__init__.py` | Argument parser, subcommands and flags, dispatch, exit code |
| `notebooks/walkthrough.py` | Percent-format notebook script that reads saved tables and figures; training is behind `RUN_TRAINING = False` |

### Data flow

```mermaid
flowchart LR
    D["data/processed/linreg"] --> C["check: tables 01-02, metadata"]
    D --> B["baseline: table 04, baseline pipeline"]
    B --> T["tune: tables 05-08, tuned pipeline, metadata"]
    T --> E["evaluate: table 09, test_predictions.csv"]
    E --> R["report: OOF predictions, tables 10-13, figures 01-13"]
    R --> P["publish: copies of tables and figures to docs/regression/xgboost/results"]
    T --> R
```

### Commands

Run every command from the repository root.

```bash
py -m src.regression.xgb check
py -m src.regression.xgb baseline
py -m src.regression.xgb tune
py -m src.regression.xgb evaluate
py -m src.regression.xgb report
py -m src.regression.xgb publish
```

`tune` without `--n-iter` runs the full 40-iteration search.
Optional commands and flags:

- `py -m src.regression.xgb tune --n-iter N`: smoke search in `smoke_n<N>` folders;
- `py -m src.regression.xgb tune --n-iter N --overwrite`: smoke search in the normal folders, still marked not full;
- `py -m src.regression.xgb report --allow-partial-search`: allow report on a partial search, with the warning suffix in figure titles;
- `py -m src.regression.xgb publish --allow-partial-search`: allow publish on a partial search;
- `py -m src.regression.xgb predict --example`;
- `py -m src.regression.xgb predict --input my_records.json`;
- `py -m src.regression.xgb all`: check, baseline, tune, evaluate, report, publish with the default full search;
- common path flags: `--data-dir`, `--artifacts-dir`, `--out-dir`; relative values resolve against the project root.

### Logging, manifest and artifacts

- Every command creates `outputs/regression/xgboost/logs/<command>_<timestamp>.log`.
  The log holds the console text of that run, including logged tables.
- The `RandomizedSearchCV` console output is captured into the tune log.
- `outputs/regression/xgboost/run_manifest.json` is a list of run records.
  Each record holds the command, timestamp, git SHA, library versions, data shapes, fit times and output paths.
  A tune record also holds `n_iter` and `search_is_full`, both at the top level and inside `settings`.
- `artifacts/regression/xgboost/metadata.json` is merged across commands.
  It holds seed, target, prediction point, CV scheme, preprocessing provenance, baseline parameters, search space, tuning results, test results and report information.
  A tune adds `n_iter` and `search_is_full` at the top level and inside `tuning`.
- `artifacts/regression/xgboost/baseline_pipeline.joblib` and `tuned_pipeline.joblib` are joblib files with `compress=3`.
  Each file holds the fitted preprocessor and the fitted `XGBRegressor`.
- `outputs/regression/xgboost/tables/` holds tables 01-13; `figures/` holds figures 01-13; `predictions/` holds `test_predictions.csv`, `oof_predictions.csv` and `predictions_<timestamp>.json`.
- `publish` copies `tables/*.csv` and `figures/*.png` into `docs/regression/xgboost/results/`. It never copies prediction files.
- Smoke runs keep their own artifacts and outputs under `smoke_n<N>/`.

### Tests

Tests live in `tests/regression/xgb/`.
Run them with:

```bash
py -m pytest tests/regression/xgb -q
```

`test_reporting_phase3.py` covers the Phase 3 additions:

- the test residual summary on toy data, including the threshold columns;
- each new figure function (`10` to `13`) writes a non-empty PNG from small synthetic CSVs;
- the search-status derivation and the partial-search guard for `report`, `publish` and `run_all`.

Older tests keep their behavior. In particular, `publish` still works for outputs that have no metadata and no `06_search_results.csv`.

## 9. Inference

The public functions are `training.predict_adr` and the CLI command `predict`.

```python
from src.regression.xgb.config import EXAMPLE_RECORDS, make_paths
from src.regression.xgb.training import predict_adr

paths = make_paths()
records = [dict(record) for record in EXAMPLE_RECORDS]
predicted_adr = predict_adr(records, paths=paths)
```

`predict_adr(records, paths=None, logger=None, pipeline=None)` returns a list of floats in the same order as the input records.
If `pipeline` is not given, it loads the tuned pipeline when it exists, otherwise the baseline pipeline.
If neither file exists, it raises `FileNotFoundError`.

CLI forms:

- `py -m src.regression.xgb predict --example` uses `EXAMPLE_RECORDS` from `config.py`.
- `py -m src.regression.xgb predict --input my_records.json` reads a file with one object, a list of objects, or `{"records": [...]}`.
- The command writes `outputs/regression/xgboost/predictions/predictions_<timestamp>.json` with the input records and one predicted ADR per record.
  Prediction files are not copied by `publish`.

Accepted record fields:

| Model field | Direct input | Alternative from source labels |
|---|---|---|
| `LeadTime` | required | - |
| `total_nights` | optional | `StaysInWeekendNights` + `StaysInWeekNights` |
| `Adults` | required | - |
| `Children` | optional, default 0 | - |
| `Babies` | optional, default 0 | - |
| `ArrivalDateYear` | required, integer 2015-2017 | - |
| `IsRepeatedGuest` | required | - |
| `has_previous_cancellations` | optional | `PreviousCancellations` (`> 0` becomes 1) |
| `has_company` | optional | `Company` (present and not `"None"` becomes 1) |
| `arrival_month` | optional | `ArrivalDateMonth` (name such as `"July"` or number 1-12) |
| `arrival_dow` | optional | `ArrivalDateDayOfMonth` with the year and month (weekday computed from the date) |
| `Meal`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `CustomerType` | required | - |
| `Country` | optional | missing becomes `"Unknown"` |
| `Agent` | optional | missing becomes `"None"`; a trailing `.0` is removed |

`arrival_dow` accepts a weekday name such as `"Friday"` or a number 0-6 with Monday = 0.

Year constraint:

`ArrivalDateYear` must be an integer from 2015 to 2017 inclusive.
A value outside this range raises `ValueError`.
The training data covers only these years, so the model is not allowed to extrapolate to other years.

Saved-pipeline contract:

- The pipeline expects a DataFrame with the 19 model columns in `MODEL_FEATURES` order.
  `prepare_inputs` builds that frame and performs the field checks.
- The pipeline clones the saved preprocessor template and applies its fitted encoder to the input.
- No target is needed at inference, and no prediction file is published.
- The output is raw ADR on the original scale.

## 10. Reproducibility

- Seed 42 is used for the baseline `XGBRegressor`, for `RandomizedSearchCV`, and for the tuned model parameters stored in metadata.
- `GroupKFold(5)` has no shuffle, so fold membership depends only on `dup_group`.
- Cross-validation and the search use `n_jobs=1` to keep the order of fits fixed.
  The model itself uses `n_jobs=-1` for speed.
- The preprocessor template is unfitted; every fit uses a fresh clone.
- `random_state=42`, the sampled search space and the full search size (40) define the complete experiment.
- The template was pickled with scikit-learn 1.9.1.
  A different version logs a warning and continues; exact last-digit agreement across library versions is not guaranteed.
- The run manifest records the git SHA, library versions and data shapes for each run.
- Library versions and CPU threads can change the last decimal places of scores and fitted trees.
  Treat small differences as expected across machines.
- The project root is found from the marker file, so commands work from any shell whose current folder is the repository root or a child of it.
  No absolute paths are stored in code or metadata.
- Full runs always write to the base folders.
  Partial searches write to `smoke_n<N>/` unless `--overwrite` is given, and downstream commands refuse them unless `--allow-partial-search` is given.
- To reproduce the published outputs, run the full sequence in order:
  `check`, `baseline`, `tune` (no `--n-iter`), `evaluate`, `report`, `publish`.
  Run `evaluate` and `report` again after the final full tune.
  A full report run removes the partial-search title suffix and refreshes table 13 and figures 10-13.
- `outputs/` and `artifacts/` are ignored by git.
  Code, docs, the methodology, the notebook script and tests are tracked.
  Published copies in `docs/regression/xgboost/results/` are tracked.
- The notebook script is plain percent-format Python.
  Convert it with `jupytext --to notebook src/regression/xgb/notebooks/walkthrough.py` and open the result in Jupyter.
  It reads saved outputs by default; `RUN_TRAINING = True` reruns the full pipeline first.

## 11. How to read the figures and tables

All figures have a title prefix that states their role:

- `CV (5 group folds, validation):` for cross-validation results and out-of-fold diagnostics;
- `TEST (diagnostic, not used for selection):` for test-set figures;
- `FULL-TRAIN MODEL:` for feature importance of the full-train tuned model.

When `report` runs with `--allow-partial-search`, every figure title also gets the suffix `[PARTIAL SEARCH: n_iter=<n> of <40>]`.
The figure titles never hide a partial search.

The published copies are in `results/tables/` and `results/figures/`.
The source files are in `outputs/regression/xgboost/`.
Prediction files stay in `outputs/` and are not published.

### Tables

| File | What it shows | Role |
|---|---|---|
| [01_data_checks.csv](results/tables/01_data_checks.csv) | Row counts, missing cells, target range, template columns, transform check, test header check | Data check |
| [02_feature_inventory.csv](results/tables/02_feature_inventory.csv) | 19 inputs, target, CV group: type, encoding, role, why known at booking creation | Audit |
| [03_model_configs.csv](results/tables/03_model_configs.csv) | Full `get_params()` of baseline and tuned models | Configuration |
| [04_baseline_cv_folds.csv](results/tables/04_baseline_cv_folds.csv) | Baseline fold scores for train and validation, with mean and std (ddof=0) | CV |
| [05_search_space.csv](results/tables/05_search_space.csv) | Eight parameters, distributions, ranges, why tuned, effect if increased, risk | Search design |
| [06_search_results.csv](results/tables/06_search_results.csv) | All searched configurations with positive scores, sorted by validation RMSE | CV search |
| [07_tuned_cv_folds.csv](results/tables/07_tuned_cv_folds.csv) | Tuned fold scores for train and validation, with mean and std (ddof=0) | CV |
| [08_cv_comparison.csv](results/tables/08_cv_comparison.csv) | Baseline vs tuned mean and std, and train-vs-validation gaps | CV |
| [09_test_metrics.csv](results/tables/09_test_metrics.csv) | Test MAE, RMSE and R2 for baseline and tuned | TEST, one-time |
| [10_error_by_slice.csv](results/tables/10_error_by_slice.csv) | Tuned out-of-fold MAE, RMSE and bias (pred - actual) by arrival month, market segment, arrival year and ADR band | CV, diagnostic only |
| [11_feature_importance.csv](results/tables/11_feature_importance.csv) | Tuned gain importance: aggregated per original feature and per encoded column, with rank and share | Diagnostic only |
| [12_timings.csv](results/tables/12_timings.csv) | Command, step, seconds | Operations |
| [13_test_residual_summary.csv](results/tables/13_test_residual_summary.csv) | Test residual statistics and large-error counts and shares for baseline and tuned | TEST, diagnostic only |

Table 13 is created by `report` from the saved `test_predictions.csv`.
For each model it has:

`model`, `n`, `mean_error`, `std_error`, `min`, `q1`, `median`, `q3`, `max`, `mae`, `rmse`, then for each threshold in `LARGE_ERROR_THRESHOLDS` one count column and one share column.

Details:

- `model` is `baseline` or `tuned`.
- Residuals use the prediction error `prediction - actual` from the saved prediction file.
- `std_error` uses `ddof=0`.
- Quantiles use linear interpolation between order statistics.
- `LARGE_ERROR_THRESHOLDS = (20, 50)` in `config.py`.
  A row is counted when `abs(error)` is strictly greater than the threshold.
  The count columns are named `n_abs_error_gt_<t>` and the share columns `share_abs_error_gt_<t>`.
- If thresholds are changed in `config.py`, rerun `report` so the table gets the new columns.
- Table 13 does not refit any model. It reads saved predictions only.

### Figures

| File | What it shows | Label |
|---|---|---|
| [01_actual_vs_predicted_oof.png](results/figures/01_actual_vs_predicted_oof.png) | Out-of-fold tuned actual vs predicted ADR, with y = x line | CV |
| [02_actual_vs_predicted_test.png](results/figures/02_actual_vs_predicted_test.png) | Test actual vs predicted ADR, with y = x line | TEST, diagnostic |
| [03_residual_histogram.png](results/figures/03_residual_histogram.png) | Histogram of out-of-fold tuned residuals | CV |
| [04_residual_vs_predicted.png](results/figures/04_residual_vs_predicted.png) | Out-of-fold tuned residuals vs predicted ADR | CV |
| [05_error_by_month.png](results/figures/05_error_by_month.png) | Out-of-fold tuned MAE by arrival month | CV |
| [06_baseline_vs_tuned.png](results/figures/06_baseline_vs_tuned.png) | Test MAE, RMSE and R2 bars for baseline vs tuned | TEST, diagnostic |
| [07_search_val_rmse_vs_learning_rate.png](results/figures/07_search_val_rmse_vs_learning_rate.png) | Search candidates: validation RMSE vs `model__learning_rate`, best marked | CV |
| [08_search_val_rmse_vs_max_depth.png](results/figures/08_search_val_rmse_vs_max_depth.png) | Search candidates: validation RMSE vs `model__max_depth`, best marked | CV |
| [09_feature_importance.png](results/figures/09_feature_importance.png) | Tuned gain importance bars aggregated to the 19 original features | FULL-TRAIN MODEL |
| [10_cv_train_vs_validation.png](results/figures/10_cv_train_vs_validation.png) | Mean RMSE bars for train and validation, baseline vs tuned, with std error bars and the gap annotated | CV |
| [11_cv_metrics_baseline_vs_tuned.png](results/figures/11_cv_metrics_baseline_vs_tuned.png) | Validation MAE, RMSE and R2 (three panels), mean ± std, baseline vs tuned | CV |
| [12_search_ranked_candidates.png](results/figures/12_search_ranked_candidates.png) | All candidates ranked by validation RMSE ± std, best highlighted, dashed line at baseline validation RMSE from table 08; title states the real candidate count | CV |
| [13_test_residual_histogram.png](results/figures/13_test_residual_histogram.png) | Test residual histograms for baseline and tuned, line at zero, line at each mean | TEST, diagnostic |

Rules for reading them:

- Three figures (02, 06, 13) carry the `TEST (...)` prefix.
  They are diagnostic. They are never used to choose a model, a feature or a hyperparameter.
- Tables 10, 11 and 13 are diagnostic only.
  They help explain errors and model behavior after the model is chosen.
- Figures 10-13 are built from saved CSVs only.
  `report` never refits a model to draw them.
  Figure 12 uses `06_search_results.csv` and the baseline validation RMSE from `08_cv_comparison.csv`.
- The dashed line in figure 12 is the baseline reference.
  A bar below it is better than the baseline on validation RMSE.
- In figure 13, a mean line to the right of zero means average over-prediction; a line to the left means average under-prediction.

## 12. Assumptions and limitations of the design

These are watch items for interpretation, not results.

- **Inherited split.** The train/test split comes from the shared linear-regression preparation.
  The package does not re-split. Any limitation of that split applies here too.
- **Grouped rows.** `dup_group` keeps identical rows in one fold or in one side of the split.
  This is conservative and protects against duplicate leakage.
  It also means the validation score is measured on unique groups, not on independent bookings.
- **Time coverage.** Arrival years are 2015-2017. The model does not extrapolate to later years, and inference rejects other years.
- **Fold variability.** Five folds give a mean and a standard deviation across only five numbers.
  A small difference between models can be within fold-to-fold spread; read tables 07, 08 and figures 10, 11 together.
- **Random search budget.** Forty sampled configurations explore the space but do not guarantee the best configuration.
  Another seed or a larger budget could find a different point.
- **Fixed ranges.** The search ranges were chosen in advance. A better configuration outside the ranges cannot be found.
- **One optimisation metric.** RMSE weights large errors more than MAE. Optimising RMSE may not match a later business cost that treats large errors differently.
- **Baseline is not a dummy.** The baseline is a default XGBoost model. The comparison shows the value of tuning this model, not the value of XGBoost against other model families.
- **No target transform.** The target is raw ADR. High-ADR bookings have larger absolute errors. Watch the residual plots and the large-error shares.
- **No prediction intervals.** The package outputs point predictions only. It does not measure uncertainty per booking.
- **Category coverage.** Categories with fewer than 100 rows are grouped at fit time, and unseen categories go to the infrequent bucket at inference. Rare categories therefore lose part of their identity.
- **Feature scope.** Only booking-creation fields are used. Information recorded after booking is excluded on purpose, even if it might be available in some operational setting.
- **No early stopping.** The number of trees is a searched parameter. There is no separate validation-based stopping rule.
- **Version sensitivity.** The preprocessor template is tied to scikit-learn 1.9.1, and multi-threaded fitting can shift the last digits across machines.
- **Diagnostic thresholds.** `LARGE_ERROR_THRESHOLDS = (20, 50)` are conventions for reading table 13. They are not service targets.
- **Partial search.** A smoke run is only for checking the pipeline. It writes to its own folders and should not be quoted as the full experiment.
- **No causal claims.** Gain importance and slices show how the fitted model behaves. They do not prove that a feature causes a higher or lower ADR.

## 13. Results: placeholders only

This section is deliberately empty.
Do not fill it from a smoke run or a partial search.
After a full `tune`, `evaluate`, `report` and `publish`, write the interpretation below and link the published files.
The files in `results/` hold the values; this methodology keeps the definitions only.

### 13.1 Baseline CV

**TODO:** Write the baseline validation mean ± std for MAE, RMSE and R2 across the five folds from table 04.
State the fold spread and name the main metric for this task.

**Files:**

- [04_baseline_cv_folds.csv](results/tables/04_baseline_cv_folds.csv)
- [03_model_configs.csv](results/tables/03_model_configs.csv)

**Questions to answer:**

- What is the typical error size in ADR units (MAE and RMSE)?
- How wide is the spread across the five folds relative to the mean?
- Is the train score better than the validation score, and by how much?

### 13.2 Overfitting check

**TODO:** Write the train-vs-validation gaps from table 08 for baseline and tuned.
Use figure 10 to say whether validation error is much larger than train error and whether the tuned model changes the gap.

**Files:**

- [08_cv_comparison.csv](results/tables/08_cv_comparison.csv)
- [04_baseline_cv_folds.csv](results/tables/04_baseline_cv_folds.csv)
- [07_tuned_cv_folds.csv](results/tables/07_tuned_cv_folds.csv)
- [10_cv_train_vs_validation.png](results/figures/10_cv_train_vs_validation.png)

**Questions to answer:**

- Are validation errors clearly larger than training errors for either model?
- Does tuning increase or reduce the gap?
- Is the gap larger than the fold-to-fold spread, or about the same size?
- Is there evidence of overfitting, underfitting, or neither?

### 13.3 Tuning outcome

**TODO:** Write the selected configuration and its validation scores from table 06 and `metadata.json`.
Compare tuned with baseline on validation using table 08 and figure 11.
Rank the candidates with figure 12 and describe the search pattern with figures 07 and 08.
State the real `n_iter` and whether the search was full.

**Files:**

- [05_search_space.csv](results/tables/05_search_space.csv)
- [06_search_results.csv](results/tables/06_search_results.csv)
- [07_tuned_cv_folds.csv](results/tables/07_tuned_cv_folds.csv)
- [08_cv_comparison.csv](results/tables/08_cv_comparison.csv)
- [11_cv_metrics_baseline_vs_tuned.png](results/figures/11_cv_metrics_baseline_vs_tuned.png)
- [12_search_ranked_candidates.png](results/figures/12_search_ranked_candidates.png)
- [07_search_val_rmse_vs_learning_rate.png](results/figures/07_search_val_rmse_vs_learning_rate.png)
- [08_search_val_rmse_vs_max_depth.png](results/figures/08_search_val_rmse_vs_max_depth.png)

**Questions to answer:**

- How much does tuned improve over baseline on validation MAE, RMSE and R2?
- Is the best candidate clearly ahead of the others, or within the spread of candidates?
- Does the improvement survive the fold-to-fold spread?
- Which parameters vary among the better candidates?
- Is the search full (40 iterations), and do the figure titles confirm it?

### 13.4 Final test

**TODO:** Write the test MAE, RMSE and R2 for baseline and tuned from table 09.
State that the test set was scored once after all selection.
Compare the test result with the CV result without using it to change the model.

**Files:**

- [09_test_metrics.csv](results/tables/09_test_metrics.csv)
- [06_baseline_vs_tuned.png](results/figures/06_baseline_vs_tuned.png)
- [02_actual_vs_predicted_test.png](results/figures/02_actual_vs_predicted_test.png)

**Questions to answer:**

- Is tuned better than baseline on test, and by how much?
- How close are the test metrics to the validation metrics?
- Does the test result support the choice made on CV?
- Is there any sign that the test set behaves differently from the CV folds?

### 13.5 Test residuals and error analysis

**TODO:** Write the residual summary from table 13: mean, standard deviation, quantiles and the large-error counts and shares at each threshold.
Use figures 02, 03, 04, 05 and 13 and table 10.
State that residuals are `prediction - actual`.
Keep all of this as diagnostic only.

**Files:**

- [13_test_residual_summary.csv](results/tables/13_test_residual_summary.csv)
- [10_error_by_slice.csv](results/tables/10_error_by_slice.csv)
- [03_residual_histogram.png](results/figures/03_residual_histogram.png)
- [04_residual_vs_predicted.png](results/figures/04_residual_vs_predicted.png)
- [05_error_by_month.png](results/figures/05_error_by_month.png)
- [13_test_residual_histogram.png](results/figures/13_test_residual_histogram.png)
- [02_actual_vs_predicted_test.png](results/figures/02_actual_vs_predicted_test.png)
- [01_actual_vs_predicted_oof.png](results/figures/01_actual_vs_predicted_oof.png)

**Questions to answer:**

- Is the mean residual near zero, or is there a clear bias?
- Are residuals symmetric, or is there a long tail on one side?
- What share of test bookings has absolute error above each threshold in `LARGE_ERROR_THRESHOLDS`?
- Which arrival months, market segments, years or ADR bands have the largest errors?
- Are the largest errors tied to high-ADR bookings or to low-ADR bookings?
- Do baseline and tuned differ mainly in average error or in the tail?

### 13.6 Feature importance

**TODO:** Write the top features from table 11, using gain importance.
Use both the aggregated view and the encoded view.
Use figure 09 and comment on how the importance fits known booking logic.

**Files:**

- [11_feature_importance.csv](results/tables/11_feature_importance.csv)
- [09_feature_importance.png](results/figures/09_feature_importance.png)
- [02_feature_inventory.csv](results/tables/02_feature_inventory.csv)

**Questions to answer:**

- Which features contribute the most gain?
- How much importance is concentrated in a few features, and how much is spread across encoded categories?
- Are the important features plausible for ADR at booking creation?
- Is any unexpected feature high in the list, and does it need a leakage review?
- Does the gain share help explain the error slices, without claiming cause?

### 13.7 Discussion

**TODO:** Answer the decision questions for the project.
Say whether the tuned model is preferred over the baseline, on what evidence, and under which limits.
List the main limitations that apply after seeing the results, link back to section 12, and state the conditions for a full run.

**Files:** all files in `results/tables/` and `results/figures/`, plus [08_cv_comparison.csv](results/tables/08_cv_comparison.csv), [09_test_metrics.csv](results/tables/09_test_metrics.csv) and [13_test_residual_summary.csv](results/tables/13_test_residual_summary.csv).

**Questions to answer:**

- Is the tuned model better than the baseline on the agreed evidence, and by how much?
- Which limitations in section 12 matter most for this decision?
- Do the residual and slice diagnostics change how the model should be used?
- What would be the next useful step: more search iterations, other features, a different metric, or a different model family?
- Were the outputs produced by a full search with 40 iterations, and are the figures free of the partial-search suffix?

## 14. Glossary

| Term | Meaning |
|---|---|
| ADR | Average Daily Rate; the target value to predict, in ADR units. |
| Prediction point | The moment when the inputs are known. Here it is booking creation. |
| `dup_group` | Identifier of identical-row sets in the train file; used only for grouping CV folds. |
| GroupKFold | Cross-validation that keeps all rows of one group in the same fold. |
| Fold | One train/validation split of the CV. |
| Out-of-fold (OOF) | Prediction for a train row made by a model that did not train on that row or its group. |
| Pipeline | A scikit-learn object with a fitted preprocessor followed by a fitted model. |
| Preprocessor template | The unfitted `ColumnTransformer` stored in `preprocessor_tree.joblib`. |
| One-hot encoding | Conversion of each category into a 0/1 column. |
| Infrequent bucket | Group for categories below `min_frequency` or never seen at fit time. |
| XGBRegressor | The xgboost gradient-boosted tree regressor used for baseline and tuned models. |
| Baseline | `XGBRegressor(tree_method="hist", random_state=42, n_jobs=-1)` with default hyperparameters. |
| Tuned model | The model with the best searched configuration, saved from `best_estimator_`. |
| Hyperparameter | A model setting chosen before fitting, such as `max_depth`. |
| RandomizedSearchCV | Search that samples configurations from distributions and scores them with CV. |
| `n_iter` | Number of sampled configurations; 40 by default. |
| Full search | A search with `n_iter == 40`, so `search_is_full` is true. |
| Partial search | Any search with a different `n_iter`; guarded and marked in figures. |
| Smoke run | Short run to check the pipeline, not for results. |
| Overfitting | Model fits training rows much better than unseen rows. |
| Underfitting | Model misses patterns that are present in the data. |
| Residual | `prediction - actual`. Positive means the prediction is too high. |
| MAE | Mean absolute error: average size of the error. |
| RMSE | Root mean squared error: error measure that penalizes large errors more. |
| R2 | Share of target variance explained; 1 is perfect, 0 is the mean predictor. |
| Train/validation gap | Validation minus train for errors, train minus validation for R2. |
| `ddof=0` | Standard deviation divides by the number of folds, not one less. |
| Gain importance | Total reduction in loss attributed to a feature when it is used in splits. |
| Bias (slice table) | Mean of `prediction - actual` for a slice; same sign rule as the residual. |
| Metadata | `metadata.json`: shared run facts and parameters for the artifacts. |
| Run manifest | `run_manifest.json`: list of run records with versions, times and outputs. |
| Artifact | Saved fitted pipeline or metadata file. |
| Publish | Copy tables and figures from `outputs/` to `docs/regression/xgboost/results/`. |
| `LARGE_ERROR_THRESHOLDS` | Tuple `(20, 50)` in `config.py`; thresholds for large-error counts in table 13. |
| Guard | The check that stops `report` and `publish` on a partial search. |

## 15. File map

```text
City-Hotel-Booking/
├── data/processed/linreg/
│   ├── train_raw_features.csv        # 19 features + ADR + dup_group
│   ├── test_raw_features.csv         # 19 features + ADR; no dup_group
│   ├── preprocessor_tree.joblib      # unfitted ColumnTransformer template
│   ├── preprocessing_config.json     # shared feature and CV settings
│   └── column_decisions.csv          # keep/drop decisions and reasons
├── src/regression/xgb/
│   ├── README.md                     # commands, outputs, flags
│   ├── __init__.py
│   ├── __main__.py                   # python -m src.regression.xgb
│   ├── cli.py                        # subcommands and flags
│   ├── config.py                     # constants, paths, search space, thresholds
│   ├── data.py                       # loading, checks, folds, input preparation
│   ├── evaluation.py                 # metrics and tables
│   ├── logging_utils.py              # logs, manifest, JSON helpers
│   ├── reporting.py                  # report, publish, all, figures
│   ├── training.py                   # baseline, tune, evaluate, predict
│   └── notebooks/
│       └── walkthrough.py            # percent-format notebook script
├── tests/regression/xgb/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_e2e_baseline.py
│   ├── test_evaluation.py
│   ├── test_reporting.py
│   └── test_reporting_phase3.py
├── docs/regression/xgboost/
│   ├── README.md                     # methods and results links
│   ├── XGBoost_ADR_Methodology.md    # this document
│   └── results/
│       ├── tables/                   # published tables 01-13
│       └── figures/                  # published figures 01-13
├── artifacts/regression/xgboost/     # generated, ignored by git
│   ├── baseline_pipeline.joblib
│   ├── tuned_pipeline.joblib
│   ├── metadata.json
│   └── smoke_n<N>/                   # partial tune artifacts
└── outputs/regression/xgboost/       # generated, ignored by git
    ├── tables/                       # tables 01-13
    ├── figures/                      # figures 01-13
    ├── predictions/                  # test, OOF and predict JSON files
    ├── logs/                         # one log per command
    ├── run_manifest.json
    └── smoke_n<N>/                   # partial tune outputs
```

Key links:

- [Package README](../../../src/regression/xgb/README.md)
- [Guided walkthrough](../../../src/regression/xgb/notebooks/walkthrough.py)
- [Phase 3 tests](../../../tests/regression/xgb/test_reporting_phase3.py)
- [Preprocessing configuration](../../../data/processed/linreg/preprocessing_config.json)
- [Column decisions](../../../data/processed/linreg/column_decisions.csv)