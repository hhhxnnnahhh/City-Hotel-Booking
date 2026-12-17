# Ridge ADR Regression: Methodology

This document explains how the Ridge ADR regression package works and why it is built this way.
It is written for a reader who is new to the package.

Companion files:

- [Package README and commands](../../../src/regression/ridge/README.md)
- [Guided walkthrough notebook script](../../../src/regression/ridge/notebooks/walkthrough.py)
- [Published tables and figures](results/)
- [Shared linear preprocessing notebook](../../../src/regression/03_linreg_preprocessing.ipynb)
- [Shared PCA preprocessing notebook](../../../src/regression/04_pca_preprocessing.ipynb)

This document describes the work, not the results. It gives no metric values, no best parameters, no timings and no performance conclusions. Those belong to the files in `results/` and to section 14, which contains placeholders only.

A combined `all` command is planned for a later phase, but it is not built in the repository yet. This document documents only the commands that exist now.

## Contents

- [1. Purpose and scope](#1-purpose-and-scope)
- [2. Data and split design](#2-data-and-split-design)
- [3. Prediction point and leakage audit](#3-prediction-point-and-leakage-audit)
- [4. Preprocessing profiles](#4-preprocessing-profiles)
- [5. Ridge in plain language](#5-ridge-in-plain-language)
- [6. PCA design](#6-pca-design)
- [7. Experimental protocol](#7-experimental-protocol)
- [8. Search design](#8-search-design)
- [9. Software design](#9-software-design)
- [10. Inference](#10-inference)
- [11. Reproducibility](#11-reproducibility)
- [12. How to read the figures and tables](#12-how-to-read-the-figures-and-tables)
- [13. Assumptions and limitations of the design](#13-assumptions-and-limitations-of-the-design)
- [14. Results: placeholders only](#14-results-placeholders-only)
  - [14.1 Baseline CV](#141-baseline-cv)
  - [14.2 Tuning outcome](#142-tuning-outcome)
  - [14.3 PCA with and without comparison](#143-pca-with-and-without-comparison)
  - [14.4 Final test](#144-final-test)
  - [14.5 Error analysis](#145-error-analysis)
  - [14.6 Coefficients](#146-coefficients)
  - [14.7 Discussion](#147-discussion)
- [15. Glossary](#15-glossary)
- [16. File map](#16-file-map)

## 1. Purpose and scope

The package predicts the Average Daily Rate (ADR) of a city hotel booking with Ridge regression. The prediction point is **booking creation**: the model may use only information that exists when the booking is created.

The package has two Ridge variants:

- `linear`: Ridge on the shared linear preprocessing profile.
- `linear_pca`: Ridge on the shared PCA preprocessing profile, where PCA is applied to the six scaled numeric columns only.

The two variants are the package's with/without-PCA comparison for the linear model family.

The scope of this document is the design of the package:

- the data files, the inherited split and the leakage audit;
- the two preprocessing profiles and the sqrt target transform;
- Ridge in plain language and the role of the L2 penalty;
- the PCA design and the invariance argument for `PCA(6)`;
- the cross-validation protocol, metric definitions and fit counts;
- the search space, optimisation metric and one-SE diagnostic;
- the software layout, commands, logging, artifacts, tests and inference contract;
- how to read the tables and figures;
- assumptions and limitations of the design;
- the placeholders where result interpretation is written later.

The package does not create a new split, does not import from or edit `src/regression/xgb/`, and does not provide a markdown report generator. This file is a static document maintained by hand. There is also no separate `docs/regression/ridge/README.md` methods page in the repository at present; the package README under `src/regression/ridge/README.md` is the command and output reference.

### Traceability

The table below paraphrases each regression requirement from the project specification, including the PCA requirements. The specification is not stored in this repository, so the table quotes the requirement text here and points to the section or file that addresses it.

| Requirement (paraphrased from the specification) | Where it is met | Main files |
|---|---|---|
| Target `ADR`; state the prediction point. | Sections 2, 3, 4 | `config.py`, table 02 |
| Do not assume every column is a valid predictor; document each feature decision. | Sections 2, 3 | `data.py`, table 02, `data/processed/linreg/column_decisions.csv` |
| Evaluate a baseline and a tuned configuration. | Sections 5, 7, 8 | `training.py`, tables 04, 06, 07, 08 |
| Report MAE, MSE and/or RMSE, and R2. | Section 7 | `evaluation.py`, tables 04, 07, 08, 09; MSE is computed inside RMSE and is not a separate column |
| Use cross-validation for model selection and report final test results. | Sections 7, 12 | `training.py`, tables 04, 07, 08, 09 |
| Avoid direct and indirect leakage. | Sections 2, 3 | `data.py`, `run_check` header-only test read, `load_test_raw` usage |
| Document the search space and optimisation metric. | Section 8 | `config.py`, `training.py`, table 05 |
| Never use the test set for repeated selection. | Sections 2, 3, 7, 11 | `training.py`, `reporting.py`; test targets are read only in `evaluate` and `report` |
| Store the best configuration. | Sections 7, 8, 9 | `training.py`, `metadata.json`, table 03, tuned pipeline artifacts |
| Record preprocessing config and feature representation. | Sections 2, 4, 9 | `preprocessing_config.json`, `pca_preprocessing_config.json`, table 02, `metadata.json` |
| Record hyperparameters, CV results, test results and training time. | Sections 7, 8, 9 | Tables 03, 04, 06, 07, 08, 09, 12; `metadata.json`, `run_manifest.json` |
| PCA: report explained variance. | Section 6 | Notebook 04, `pca_explained_variance.csv`, table 15, figure 06 |
| PCA: justify the number of retained components. | Sections 6, 8 | Notebook 04, table 15, table 06, `metadata.json` |
| PCA: compare at least two supervised models with and without PCA. | Sections 6, 7, 14.3 | `linear` vs `linear_pca` Ridge variants, tables 08, 09, 13, 15; the second model family comparison is outside this package |
| PCA: integrate fitted transformations inside the pipeline. | Sections 4, 6, 7 | `data.py`, `training.py`; cloned template and PCA step are fitted inside each pipeline fit |
| Inference must load saved pipelines; no hard-coded predictions. | Section 10 | `training.py`, `data.py`, `cli.py` |
| Use two variants from saved `ColumnTransformer` templates used only as templates; clone unfitted for every fit; read input columns from the `transformers` spec. | Sections 2, 4, 7 | `data.py`, `training.py`, `config.py` |
| Keep binary and categorical columns outside PCA; PCA on the six scaled numeric columns only. | Sections 4, 6 | Notebook 04, `pca_preprocessing_config.json`, tables 02, 11, 15 |
| Protocol: `GroupKFold(5)`, groups = `dup_group`, one deterministic shared CV object; fold tables with train and validation rows plus mean and std (ddof=0). | Section 7 | `data.py`, `evaluation.py`, tables 04, 07 |
| Baseline: fixed `Ridge(alpha=1.0, solver="cholesky")`; `linear_pca` sets `n_components=6` explicitly; do not tune the solver; cross-check fold 1 with `svd` and raise above `1e-6`. | Sections 5, 7, 8 | `config.py`, `training.py`, table 14 |
| Tuning: `GridSearchCV`, shared CV, scoring dictionary, `refit="rmse"`, `n_jobs=1`, `return_train_score=True`, `groups` passed to fit; select lowest mean validation RMSE; one-SE alpha is diagnostic only. | Sections 7, 8 | `config.py`, `training.py`, tables 05, 06, 07, 14 |
| Equivalence check inside `baseline`: `linear` vs `linear_pca(6)` train-only out-of-fold predictions; save max absolute difference and raise above `1e-6`. | Sections 6, 7 | `training.py`, table 13, table 14 |
| Target transform: `TransformedTargetRegressor` with `func=np.sqrt`, `inverse_func=np.square`, `check_inverse=False`, keep `np.square` without clipping; metrics on the ADR scale. | Section 4 | `training.py`, `config.py`, figures 07-10 |
| Log the share of negative sqrt-scale predictions as a diagnostic. | **Gap in current code** (see sections 4 and 13) | `predict_sqrt_scale` exists for solver and PCA checks; no negative-share row is written to table 14 |
| Verify parameter paths `regressor__model__alpha` and `regressor__preprocessor__pca__pca__n_components` with `get_params().keys()` in a test. | **Partial:** paths are defined and used (section 8); no dedicated `get_params().keys()` test exists in the current test files | `config.py`, `training.py`; tests under `tests/regression/ridge/` |
| Final test: baseline fitted on full train with a fresh clone; tuned saved from `best_estimator_` without another fit; both predict the same `X_test` once. | Section 7 | `training.py`: full-train baseline is fitted in `baseline`; `tune` saves `best_estimator_`; `evaluate` loads the saved pipelines and predicts once |
| Deployment selection stored in metadata: lowest tuned CV RMSE; if equivalent deploy `linear`; `predict` defaults `--variant linear --model tuned`. | Section 7 | `training.py`, `config.py`, `metadata.json`; actual tie tolerance is `1e-9` in code (see final report) |
| Inference accepts the 19 model columns or source labels; derived features follow the agreed rules; reject `ArrivalDateYear` outside 2015-2017. | Section 10 | `data.py` (`prepare_inputs`), `training.py`, `cli.py`; code also accepts month and weekday names as aliases and normalizes them to digit strings |
| Logging, run manifest, metadata, numbered tables, figures, report, publish, tests and walkthrough. | Sections 9, 11, 12, 16 | `logging_utils.py`, `reporting.py`, `cli.py`, `tests/regression/ridge/`, `notebooks/walkthrough.py` |

## 2. Data and split design

The package does not create a new split. It reuses the split made by the shared linear-regression preparation under `data/processed/linreg/`.

| File | Content | Role |
|---|---|---|
| [`train_raw_features.csv`](../../../data/processed/linreg/train_raw_features.csv) | 62,662 rows: 19 model features + `ADR` + `dup_group` | Training and cross-validation |
| [`test_raw_features.csv`](../../../data/processed/linreg/test_raw_features.csv) | 15,903 rows: 19 model features + `ADR`; no `dup_group` | One-time final test and diagnostics |
| [`preprocessing_config.json`](../../../data/processed/linreg/preprocessing_config.json) | Feature groups, OHE setting, CV description, target transform decision | Provenance |
| [`pca_preprocessing_config.json`](../../../data/processed/linreg/pca_preprocessing_config.json) | PCA feature groups, threshold checks, loadings, output dimensions, profiles | Provenance |
| [`pca_explained_variance.csv`](../../../data/processed/linreg/pca_explained_variance.csv) | Per-component explained variance, cumulative variance and loadings | Source for table 15 and figure 06 |
| [`column_decisions.csv`](../../../data/processed/linreg/column_decisions.csv) | Keep/drop decisions and reasons | Leakage audit |
| `preprocessor_linear.joblib` | Unfitted scikit-learn `ColumnTransformer` template for `linear` | Cloned into each pipeline |
| `preprocessor_linear_pca.joblib` | Template for `linear_pca` | Cloned into each pipeline; **not present in the committed repository snapshot I read** (see final report) |
| `linreg_sqrt_pipeline.joblib` | Older saved pipeline with old column names | Not used by this package |

The shared preparation in [`03_linreg_preprocessing.ipynb`](../../../src/regression/03_linreg_preprocessing.ipynb) starts from the cleaned file, removes 325 zero-ADR rows that are not `Complementary`, and keeps 78,565 modelling rows. It builds `dup_group` by grouping rows on the 19 feature columns, then makes a group-aware 20% test split with `GroupShuffleSplit(test_size=0.2, random_state=42)`. The result is 62,662 train rows and 15,903 test rows, with no duplicate group shared across the split. Notebook 04 re-derives the split read-only and asserts that it is unchanged.

There are 19 model features:

- numeric: `LeadTime`, `total_nights`, `Adults`, `Children`, `Babies`, `ArrivalDateYear`;
- binary: `IsRepeatedGuest`, `has_previous_cancellations`, `has_company`;
- categorical: `arrival_month`, `arrival_dow`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `CustomerType`, `Agent`.

`ADR` is the target and is never a model input. `dup_group` is only a CV group key and is never a model input. The test file has no `dup_group`. The feature matrices have no missing cells (notebook 04 asserts this for train and test). Arrival years are 2015-2017.

`dup_group` groups rows with identical values of the 19 model features; it is not an ID from the original hotel system. All rows of one group stay in the same CV fold and in the same side of the train/test split. `GroupKFold(5)` with the shared `dup_group` column defines the folds; no shuffle is used, so the folds are deterministic.

CSV files are read with `pd.read_csv(..., keep_default_na=False, na_values=[""], dtype=str for the 10 categorical columns)`. This keeps the literal category `"None"` as a string instead of turning it into a missing value, which matters for `Agent` and `Company`. `arrival_month` is stored as a numeric string `"1"` to `"12"`, and `arrival_dow` as a numeric string `"0"` (Monday) to `"6"` (Sunday). The package's `data.read_raw_csv` applies these rules.

The project root is found by searching upward from the current directory and the package location for `data/processed/linreg/train_raw_features.csv`. No absolute paths are hard-coded. Relative `--data-dir`, `--artifacts-dir` and `--out-dir` overrides resolve against the project root.

## 3. Prediction point and leakage audit

The prediction point is **booking creation**: the moment the booking is entered in the property management system. A feature is allowed only if its value exists in the form used when the booking is created. Values that accumulate or resolve later in the booking's life are dropped, even when they would help a score.

The full shared decision list is in [`column_decisions.csv`](../../../data/processed/linreg/column_decisions.csv). Each kept feature also has a reason in `02_feature_inventory.csv`, column `why_known_at_booking_creation`.

### Kept features and why

| Feature group | Features | Why it is known at booking creation |
|---|---|---|
| Booking timing | `LeadTime`, `ArrivalDateYear`, `arrival_month`, `arrival_dow` | The booking creation date and the planned arrival date are set when the booking is created. `LeadTime` is the gap between the two. |
| Stay and party | `total_nights`, `Adults`, `Children`, `Babies` | The requested stay length and party size are part of the booking request. `total_nights` is weekend nights plus week nights. |
| Guest history | `IsRepeatedGuest`, `has_previous_cancellations` (from `PreviousCancellations > 0`) | Previous stays and cancellations exist before this booking is created. |
| Booking choices | `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `CustomerType`, `Agent`, `has_company` | These are chosen or recorded when the booking is made. `has_company` is 1 when `Company` is present and not `"None"`; company identifiers are dropped. |

### Excluded columns

| Group | Columns | Reason |
|---|---|---|
| Outcome fields | `ReservationStatus`, `ReservationStatusDate`, `IsCanceled` | The final result of the booking is known only after the stay or the cancellation; direct target leakage. |
| Fields record after creation | `AssignedRoomType`, `room_changed`, `BookingChanges`, `has_booking_changes`, `DaysInWaitingList`, `has_waiting_list`, `waiting_lead_ratio` | Room assignment happens at check-in; amendments happen after creation; the waiting list is resolved at confirmation. |
| Fields that accumulate | `TotalOfSpecialRequests`, `RequiredCarParkingSpaces`, `requires_parking` | Requests grow over the life of the booking. |
| Redundant copies | `total_guests`, `has_children`, `StaysInWeekendNights`, `StaysInWeekNights`, `has_history`, `has_past_stays`, previous-stay counts, `has_agent` | Exact or near combinations of kept columns; `total_nights` already combines the two stay-night columns. |
| Raw date parts | `ArrivalDateWeekNumber`, `ArrivalDateMonth` as text, `ArrivalDateDayOfMonth`, `arrival_date` | Covered by `arrival_month`, `arrival_dow` and `ArrivalDateYear`. |
| Company identifiers | Company ID columns | Replaced by the `has_company` flag. |
| Never a model input | `ADR`, `dup_group` | `ADR` is the target; `dup_group` is only a CV group key. |

### Leakage controls in the code

- `data.split_features_target` selects only the 19 columns in `MODEL_FEATURES`; `ADR` and `dup_group` cannot enter a model.
- `data.load_train_raw` requires the feature columns, `ADR` and `dup_group`; `data.load_test_raw` requires the feature columns and `ADR`. `load_test_raw` is called only by `evaluate` and `report`.
- `run_check` reads only the header of the test file with `nrows=0`. It does not read test target values.
- Per-fold preprocessing and PCA refit: `training._make_estimator` wraps `clone(template)` inside a `Pipeline`. The template is cloned unfitted for every CV fold, every search candidate and the final fit. The scalers, the one-hot encoder and the PCA step are therefore fitted on the training rows of each fold only and never see validation rows, the other folds or the test set.
- Group folds: `GroupKFold(5)` on `dup_group` keeps all rows of one duplicate group in the same fold. Baseline CV, the search, the tuned CV and the out-of-fold reporting use the same shared fold rule (`make_group_kfold()` with no shuffle and no random split).
- Tuning on train only: `GridSearchCV.fit(X, y, groups=groups)` runs on the train features and train target only. The search space is fixed in `config.py` and does not depend on the test set.
- Test lock: `evaluate` is the first command that reads test targets after all model selection. `report` re-reads the test features and targets to rebuild the diagnostic test prediction file, residual summary and test figures; it never uses them to choose a feature, a hyperparameter or a model. No command other than `evaluate` and `report` calls `load_test_raw`.
- Tests include `test_test_file_has_no_dup_group` and `test_loader_dtypes`; `test_data.py` also checks that `MODEL_FEATURES` excludes `ADR` and `dup_group`.

## 4. Preprocessing profiles

The `.joblib` templates are binary. This section is based on the definitions in [`03_linreg_preprocessing.ipynb`](../../../src/regression/03_linreg_preprocessing.ipynb) and [`04_pca_preprocessing.ipynb`](../../../src/regression/04_pca_preprocessing.ipynb), [`preprocessing_config.json`](../../../data/processed/linreg/preprocessing_config.json), [`pca_preprocessing_config.json`](../../../data/processed/linreg/pca_preprocessing_config.json), `config.py` and the `data.py` function `describe_preprocessor_encoding`. The pickled objects were not opened for this document. At run time, `run_check` loads each template and `data.describe_preprocessor_encoding` reads its actual transformers; table 02 records that runtime description.

### Verification status of the binary templates

- Notebook 03 defines the `linear` profile and saves `preprocessor_linear.joblib`; notebook 04 defines `linear_pca` and saves `preprocessor_linear_pca.joblib`. Whether the pickle bytes in a local working copy match the notebook code exactly is **unverified** from the files used for this document.
- Notebook 04 builds its PCA branch with `PCA(n_components=0.95, random_state=42)` by default. `pca_preprocessing_config.json` records that all thresholds 90%, 95% and 99% keep 6 components on the train split and records 6 as the default retained count. Whether the pickle stores `0.95` or `6` in its `n_components` parameter is **unverified**; the Ridge package sets the component count explicitly through the parameter path for every fit. `PCA` in the notebook uses `random_state=42`; the package does not tune `random_state`.
- The committed repository snapshot I read did not contain `data/processed/linreg/preprocessor_linear_pca.joblib`, even though notebook 04, `config.py`, `data.py` and the tests refer to it. Its presence in a local working copy is **unverified**.
- The templates are loaded without custom classes. `data.load_preprocessor_template` only checks that the object is a `ColumnTransformer`. `config.py` records `TEMPLATE_SKLEARN_VERSION = "1.7.2"`; `load_preprocessor_template` logs a warning when the current scikit-learn version differs and continues. The version stored inside a pickle is not inspected, so the exact pickle provenance in a given checkout is **unverified**.

### Shared feature groups

| Group | Columns | Count |
|---|---|---|
| `NUM_LOG` | `LeadTime`, `total_nights` | 2 |
| `NUM_RAW` | `Adults`, `Children`, `Babies`, `ArrivalDateYear` | 4 |
| `BINARY` | `IsRepeatedGuest`, `has_previous_cancellations`, `has_company` | 3 |
| `CAT` | `arrival_month`, `arrival_dow`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `CustomerType`, `Agent` | 10 |
| `PCA_INPUT_FEATURES` | `NUM_LOG + NUM_RAW` | 6 |

### `linear` profile

Notebook 03's `build_preprocessor("linear", ...)` defines a `ColumnTransformer` with these branches, `verbose_feature_names_out=False` and pandas output:

| Branch | Transformer | Columns | Effect |
|---|---|---|---|
| `log` | `Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("scale", StandardScaler())])` | `LeadTime`, `total_nights` | `log1p`, then standardise |
| `num` | `StandardScaler()` | `Adults`, `Children`, `Babies`, `ArrivalDateYear` | Standardise |
| `bin` | `"passthrough"` | `IsRepeatedGuest`, `has_previous_cancellations`, `has_company` | Keep the three 0/1 columns unchanged |
| `cat` | `OneHotEncoder(drop="first", min_frequency=100, handle_unknown="infrequent_if_exist", sparse_output=False)` | 10 categorical columns | Drop one reference level per category, pool rare levels, return a dense matrix |

`StandardScaler()` uses scikit-learn defaults (`with_mean=True`, `with_std=True`). `FunctionTransformer(np.log1p, feature_names_out="one-to-one")` is used because `total_nights` can be zero and `log1p(0) = 0`; `log` would be undefined at zero and the kept zero-ADR `Complementary` rows make a plain log target impossible. `OneHotEncoder` with `min_frequency=100` groups categories with fewer than 100 training rows into an infrequent bucket; `handle_unknown="infrequent_if_exist"` maps unseen categories at transform time to that bucket instead of raising an error. Because the encoder is fitted inside each fold, the frequency counts come from the training rows of that fold only.

The notebook code covers all 19 model columns in these four branches. The `remainder` setting of `ColumnTransformer` is not specified in the notebook code; scikit-learn's default is `"drop"`, but whether the pickle stores a different remainder setting is **unverified**.

### `linear_pca` profile

Notebook 04's `build_preprocessor("linear_pca", ...)` defines a `ColumnTransformer` with three branches, `verbose_feature_names_out=False` and pandas output:

| Branch | Transformer | Columns | Effect |
|---|---|---|---|
| `pca` | `Pipeline([("num_prep", numeric ColumnTransformer), ("pca", PCA(n_components=..., random_state=42))])` | `LeadTime`, `total_nights`, `Adults`, `Children`, `Babies`, `ArrivalDateYear` (6) | `NUM_LOG`: `log1p` then `StandardScaler`; `NUM_RAW`: `StandardScaler`; then PCA on the six scaled columns |
| `bin` | `"passthrough"` | `IsRepeatedGuest`, `has_previous_cancellations`, `has_company` | Keep the three 0/1 columns unchanged, outside PCA |
| `cat` | `OneHotEncoder(drop="first", min_frequency=100, handle_unknown="infrequent_if_exist", sparse_output=False)` | 10 categorical columns | Same encoder settings as `linear`, outside PCA |

The inner `num_prep` is itself a `ColumnTransformer` with the exact `log` and `num` branches of notebook 03. Notebook 04 builds the `pca` step with `PCA_VARIANCE_TARGET = 0.95` by default and records that this resolves to 6 fitted components; `pca_preprocessing_config.json` lists `retained_components_default = 6`, components `pca0` to `pca5`, `pca_input_dim = 6`, `pca_output_dim = 6` and `output_dim = 129` for `linear_pca`. Notebook 04 also states that the six numeric columns are replaced one-for-one by six PCA components, so the output width is the same as the `linear` profile (129 columns). The output order is `[pca0 ... pca5, binary columns, one-hot categorical columns]`.

Notebook 04 keeps binary columns and one-hot categorical columns outside PCA on purpose: PCA is a linear rotation of scaled numeric inputs; binary and dummy columns are discrete 0/1 indicators, and their scale and interpretation should stay intact. Only the six scaled numeric columns enter the PCA branch.

The Ridge package overrides only the PCA component count through `regressor__preprocessor__pca__pca__n_components`: the baseline sets `n_components=6` explicitly, and tuning searches `3, 4, 5, 6`. The rest of the preprocessing stays inside the cloned template and is refitted in every pipeline fit.

### `describe_preprocessor_encoding` and table 02

`data.describe_preprocessor_encoding` walks the fitted `ColumnTransformer.transformers` tuple. For a nested `ColumnTransformer` or `Pipeline` it builds a readable description:

- a `Pipeline` whose last step is named `pca` is reported as the previous scaling step followed by `PCA(retained_components=<n_components_ or n_components>)`;
- a `Pipeline` with step names `["log", "scale"]` is reported as `log1p -> StandardScaler`;
- a `OneHotEncoder` is reported with its `drop`, `min_frequency`, `handle_unknown` and `sparse_output` parameters;
- passthrough and other transformers are reported by name.

`build_feature_inventory` calls this function for both variants. `run_check` writes `02_feature_inventory.csv` with columns `feature`, `type`, `encoding_linear`, `encoding_linear_pca`, `role`, `why_known_at_booking_creation` for the 19 features plus `ADR` and `dup_group`. Table 02 is the runtime record of what the loaded templates actually do; this document does not invent settings beyond the notebooks, configs and code above.

### `drop="first"` for a linear model

The categorical branch uses `drop="first"`. With an intercept, a full set of one-hot dummies for a categorical feature sums to a column of ones, which is an exact linear combination of the intercept and the other dummies. That is the dummy variable trap: the design matrix is rank-deficient and individual coefficients are not identified. Dropping one reference level per categorical feature removes the exact collinearity, gives a full-rank design and makes each remaining dummy coefficient a comparison with the dropped reference level. Ridge can still fit a rank-deficient design because of its penalty, but the notebook's linear profile keeps `drop="first"` for a clean, interpretable linear design. The `scaled` profile used by distance-based models keeps all levels because their geometry differs; this package uses only the `linear` and `linear_pca` profiles, both with `drop="first"`.

### Target transform: `sqrt(ADR)` and metrics on the ADR scale

Both variants wrap the inner `Pipeline([("preprocessor", clone(template)), ("model", Ridge(...))])` in a `TransformedTargetRegressor`:

```python
TransformedTargetRegressor(
    regressor=Pipeline([("preprocessor", clone(template)), ("model", Ridge(...))]),
    func=np.sqrt,
    inverse_func=np.square,
    check_inverse=False,
)
```

`ADR` is non-negative in the modelling data; the kept zero-ADR `Complementary` rows have `sqrt(0) = 0`. The target transform was an existing decision for the linear model family recorded in `preprocessing_config.json` as `target_transform_linear_family: "sqrt"`; notebook 03 compared candidate transforms on train CV (raw, sqrt, log1p) and chose sqrt for the linear family. Plain `log(0)` is not possible because zero-ADR rows are kept. Fitting happens on the sqrt-ADR scale; `predict` applies `np.square` and returns values on the original ADR scale. The team convention keeps `np.square` without clipping, so a negative sqrt-scale prediction becomes a positive ADR prediction after squaring.

All scorers and metrics run on the ADR scale because scikit-learn calls `TransformedTargetRegressor.predict`, which already applies the inverse transform. `evaluation.compute_metrics` receives actual ADR and predicted ADR. MAE and RMSE are therefore in ADR price units, and R2 is unitless. Comparisons between variants, models and baselines are on the same scale. Tables 10 and 16 and figures 07-11 also use ADR-scale predictions and residuals.

**Known gap:** the specification asks to log the share of negative sqrt-scale predictions as a diagnostic. `training.predict_sqrt_scale` computes sqrt-scale predictions for the solver and PCA equivalence checks, but the current code does not write a negative-share row to `14_diagnostics.csv`, although the package README mentions it. This is a documentation and code gap in the current snapshot, not fixed in this phase.

## 5. Ridge in plain language

Linear regression predicts a numeric target as a weighted sum of input features:

```text
prediction = intercept + w1 * x1 + w2 * x2 + ... + wk * xk
```

Ordinary least squares chooses the weights that minimise the sum of squared errors on the training rows. With many correlated features, OLS weights can be large and unstable. Ridge regression adds an L2 penalty on the feature weights:

```text
minimise sum_i (y_i - prediction_i)^2 + alpha * sum_j w_j^2
```

The intercept is normally not penalised. The penalty term `alpha * sum(w_j^2)` shrinks the weights toward zero. This is the bias-variance trade-off:

- `alpha = 0` gives ordinary least squares (no shrinkage).
- Small `alpha` keeps most of the data-driven coefficients; the model can fit noise in correlated columns.
- Large `alpha` shrinks the coefficients strongly; the model becomes smoother and can underfit.

`alpha` is the main Ridge hyperparameter. Its best value depends on the data, the feature scaling and the noise level, so it is tuned by cross-validation instead of fixed in advance. The baseline uses a fixed `alpha = 1.0` as a transparent reference; the tuned model searches a log-spaced grid of alphas.

### The L2 penalty

The L2 penalty penalises the squared coefficient size. Unlike an L1 (Lasso) penalty, it shrinks coefficients smoothly and keeps them usually non-zero. With correlated features, Ridge shares weight among them instead of choosing one arbitrarily. The penalty is invariant to an orthogonal rotation of the feature space when all coefficients in the rotated block are penalised equally; section 6 uses this property for `PCA(6)`.

### Why standardised inputs matter

The penalty charges the same amount for the same coefficient magnitude, regardless of the feature's original units. If one feature is measured in thousands and another is 0 or 1, a small weight on the large-unit feature can have a large effect while a large weight on the small-unit feature has a small effect; the penalty would then treat the features unevenly. The `linear` profile therefore:

- applies `log1p` and `StandardScaler` to the skewed numeric features `LeadTime` and `total_nights`;
- applies `StandardScaler` to `Adults`, `Children`, `Babies`, `ArrivalDateYear`;
- passes the 0/1 binary features through unchanged (their scale is already bounded);
- one-hot encodes the categorical features into 0/1 dummy columns (also bounded).

The scaling parameters are fitted inside each fold, not on all train rows or on the test set. Because the numeric features are standardised, `alpha` has a comparable meaning across the two variants and across folds. The one-hot dummy columns remain 0/1; this is why the spec explicitly rejects iterative solvers such as `sag` and `saga`, which can be inefficient or sensitive on unscaled dummy designs.

### The closed-form Cholesky solver

For a dense design matrix `X` with `n` rows and `k` columns, Ridge has a closed-form solution for the weights:

```text
(X^T X + alpha * I) w = X^T y
```

The matrix `X^T X + alpha * I` is symmetric and positive definite when `alpha > 0` (and `X` has full column rank after one-hot drop-first, or positive definite even if a dummy is constant). The Cholesky decomposition solves this system directly in `O(k^3 / 3 + n k^2)` time. For this package `k` is small (the shared profile has 129 output columns) and the design is dense, so the Cholesky solver is exact and fast. `solver="cholesky"` is the fixed solver for baseline and tuning.

### Why the solver is not tuned

The solver is a numerical method for the same Ridge objective, not a model hyperparameter that changes the intended optimum. On this dense, well-conditioned problem, `cholesky`, `svd` and other exact solvers should agree to numerical precision; choosing among them is an implementation detail, not a source of predictive gain. The package therefore keeps `solver="cholesky"` fixed and does not include it in the search grid. To verify the numerical claim, `baseline` compares the fold-1 Cholesky validation predictions with a fresh `svd` refit on the same fold for each variant; it records the maximum absolute difference on the sqrt scale and the ADR scale in `14_diagnostics.csv` and raises when the difference exceeds `1e-6`.

## 6. PCA design

The PCA design is already fixed by [`04_pca_preprocessing.ipynb`](../../../src/regression/04_pca_preprocessing.ipynb). This package does not redesign it; it reuses the saved `preprocessor_linear_pca.joblib` template as a template and tunes only the number of retained components inside the pipeline.

### Why numeric-only

PCA is a linear method that finds orthogonal directions of maximum variance in scaled continuous inputs. The six numeric features (`LeadTime`, `total_nights`, `Adults`, `Children`, `Babies`, `ArrivalDateYear`) are scaled to comparable units (`log1p` then `StandardScaler` for `NUM_LOG`; `StandardScaler` for `NUM_RAW`). PCA runs on those six scaled columns only.

### Why binary and one-hot columns stay outside PCA

The three binary columns are already 0/1 indicators, and the ten categorical columns become 0/1 one-hot dummies. Putting sparse dummy columns into PCA would mix discrete category indicators into variance-maximising components:

- the components would be harder to interpret as category effects;
- rare categories and reference levels could be blended into numeric components;
- a rotation of dummy columns would destroy the direct link between a dummy and its category;
- PCA is meant to address correlation among the scaled numeric features, not to compress the categorical encoding.

Notebook 04 therefore keeps `BINARY` in the `bin` passthrough branch and `CAT` in the `cat` one-hot branch, both outside the `pca` branch. The output layout is `[pca components, binary passthrough, one-hot categorical columns]`.

### Choosing the number of components

The choice has two stages.

1. **Explained variance on the train split.** Notebook 04 fits PCA on the six scaled numeric columns and reports the explained variance ratio and cumulative explained variance per component in `pca_explained_variance.csv` and `pca_preprocessing_config.json`. It also investigates the thresholds 90%, 95% and 99%. On this train split, all three thresholds keep all six components: the six scaled numeric features are nearly uncorrelated, each component explains close to one sixth of the variance, and the cumulative variance reaches 100% only at component 6. So `PCA(6)` here is an orthogonal rotation of the six scaled features, not dimension reduction. The default `PCA_VARIANCE_TARGET = 0.95` in notebook 04 also resolves to six components.
2. **Cross-validation over `n_components`.** Because explained variance alone does not select a smaller number (all thresholds keep six), the Ridge tuning grid searches `n_components` in `[3, 4, 5, 6]` together with the same 25-point `alpha` grid. `GridSearchCV` with `GroupKFold(5)` selects the configuration with the lowest mean validation RMSE. `15_pca_explained_variance.csv` puts the original explained-variance rows next to the CV rows (`cv_global_best_alpha` and `cv_best_alpha_for_k` for each fixed component count) so the reader can compare explained variance with CV performance. `02_n_components_curve.png` plots validation RMSE against `n_components` at the best alpha. The CV grid is the justification for the retained component count; explained variance is reported next to it, as required.

### Why `PCA(6)` is a rotation, and why Ridge is invariant to it

With six input columns and `n_components=6`, PCA computes an orthogonal `6 x 6` matrix `Q` (the rows of `components_`, stacked as columns in the transformation) and maps scaled input `z` to scores `z @ Q`. Because the input is already standardised, centering is a small shift; the linear map is a rotation (possibly with sign flips of individual axes). It keeps all six dimensions and only changes the basis.

Consider the Ridge fit on the sqrt-ADR target with numeric block `Z`, binary block `B`, categorical block `C` and coefficients `w_z`, `w_b`, `w_c`. Replacing `Z` by `Z' = Z Q` and writing `w'_z = Q^T w_z` gives the same linear predictions because `Z' w'_z = Z Q Q^T w_z = Z w_z` when `Q` is orthogonal. The L2 penalty is the same because `||w'_z||^2 = w_z^T Q Q^T w_z = ||w_z||^2`; the binary and categorical blocks are not rotated and keep the same penalty. The intercept is unchanged. Therefore Ridge with `PCA(6)` should match Ridge without PCA numerically, up to solver precision and sign choices of the components. This is an expectation from linear algebra, not an assumption that may be skipped.

### How the equivalence is verified

`run_baseline` checks the expectation on the train split only:

- both variants use fixed `alpha = 1.0`, `solver = "cholesky"` and the same five shared `GroupKFold` folds;
- `linear_pca` sets `n_components = 6` explicitly;
- each fold's fitted model predicts its held-out fold rows, giving out-of-fold predictions for every train row;
- the code computes the maximum absolute difference between `linear` and `linear_pca` out-of-fold predictions on both the sqrt-ADR scale and the ADR scale;
- it writes `13_pca_equivalence.csv` with columns `comparison`, `max_abs_diff_sqrt`, `max_abs_diff_adr`, `tolerance`, `passed`, `detail`;
- it writes corresponding rows to `14_diagnostics.csv` and raises `ValueError` when either maximum difference exceeds `1e-6`.

The actual difference values belong to the results table (`results/tables/13_pca_equivalence.csv`) and are not quoted in this methodology. The check is a real runtime guard, not a claim. The equivalence check covers the baseline configuration (alpha 1.0, `n_components=6`); it does not by itself check every tuned alpha or every component count below six.

## 7. Experimental protocol

### Cross-validation

`GroupKFold(n_splits=5)` is applied to the train rows with groups from `dup_group`. No shuffle is used. The same `make_group_kfold()` rule is used by:

- `baseline` for the baseline CV;
- `tune` for the `GridSearchCV` search and the post-search tuned CV;
- `report` for the out-of-fold predictions in `predictions/oof_predictions.csv`.

```mermaid
flowchart TD
    A["Train rows with dup_group"] --> B["GroupKFold(n_splits=5), no shuffle"]
    B --> C1["Fold 1: fit on 4/5 of groups, validate on 1/5"]
    B --> C2["Fold 2: fit on 4/5 of groups, validate on 1/5"]
    B --> C3["Fold 3 ... Fold 5: same rule"]
    C1 --> D["Per-fold train and validation MAE, RMSE, R2"]
    C2 --> D
    C3 --> D
    D --> E["Mean and std across the 5 folds (ddof=0)"]
```

Each fold clones the unfitted preprocessor template and fits a fresh Ridge pipeline on that fold's training groups only. The validation groups are held out; their rows do not influence the scalers, the one-hot encoder, PCA or the Ridge weights. Tables 04 and 07 hold the fold rows: columns `variant`, `fold`, `train_mae`, `train_rmse`, `train_r2`, `val_mae`, `val_rmse`, `val_r2`, where `fold` holds `1` to `5` plus `mean` and `std` rows. The summary standard deviation uses `ddof=0` (population standard deviation over the five folds).

### Metric definitions and sign flipping

`evaluation.SCORING` is:

```python
SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}
```

For actual ADR `y` and prediction `p`:

- `MAE = mean(abs(p - y))` (ADR units);
- `MSE = mean((p - y)^2)`, and `RMSE = sqrt(MSE)` (ADR units);
- `R2 = 1 - sum((y - p)^2) / sum((y - mean(y))^2)` (unitless; 1 is perfect, 0 is the mean predictor, negative is possible).

MSE is computed inside RMSE: `evaluation.compute_metrics` returns MAE, RMSE and R2, and MSE is not stored as a separate CSV column. That satisfies the requirement of MAE, MSE and/or RMSE, and R2; RMSE = sqrt(MSE) is the reported squared-error metric. All three metrics are computed on the original ADR scale because `TransformedTargetRegressor.predict` returns ADR-scale values.

The residual convention in prediction files, tables 10 and 16 and residual figures is `error = prediction - actual`. A positive error means the model predicted too high; a positive mean error means average over-prediction; a positive slice bias means average over-prediction in that slice. (Inside `compute_metrics`, `residuals = actual - predicted` is used only for squares and absolute values, where the sign cancels; it does not change MAE, RMSE or R2.)

Sign flipping for scikit-learn:

- scikit-learn's `neg_mean_absolute_error` and `neg_root_mean_squared_error` return negative values, so higher is better inside `cross_validate` and `GridSearchCV`.
- `evaluation.cross_validate_to_fold_table` multiplies MAE and RMSE by `-1` before writing fold tables; `search_results_to_table` also flips train and validation MAE/RMSE.
- R2 is not flipped.
- After flipping, every reported MAE and RMSE is positive and lower is better; R2 is higher-is-better.

### Refit logic and fit counts

| Step | What it fits | `linear` fits | `linear_pca` fits |
|---|---|---|---|
| `baseline` CV | `cross_validate` with 5 folds per variant | 5 | 5 |
| `baseline` solver cross-check | fresh `solver="svd"` refit on fold 1 train for each variant | 1 | 1 |
| `baseline` final fit | fresh baseline estimator fitted on all train rows and saved | 1 | 1 |
| `tune` `GridSearchCV` search | all grid configurations x 5 folds + 1 refit of the best configuration on all train rows | `25 x 5 + 1 = 126` | `25 x 4 x 5 + 1 = 501` |
| `tune` post-search tuned CV | `cross_validate(clone(best_pipeline))` on the same 5 folds for table 07 | 5 | 5 |
| `evaluate` | no fit; loads the 4 saved pipelines and predicts on `X_test` once | 0 | 0 |
| `report` out-of-fold refits | clones of saved baseline and tuned pipelines fitted on each of the 5 folds | `5 x 2 = 10` | `5 x 2 = 10` |

The search counts required by the protocol are `25 x 5 + 1 = 126` for `linear` and `25 x 4 x 5 + 1 = 501` for `linear_pca`. The `+ 1` in each is the `refit="rmse"` full-train fit of the selected configuration. The tuned pipeline is saved from `search.best_estimator_`; it is already fitted on the full train set and is not fitted again when saved. The extra 5 CV fits per variant after the search produce the tuned fold table 07; they are not part of the search count. `report` does not re-run the search; it clones the saved pipelines for the 5 folds x 2 variants x 2 models = 20 refits that create the out-of-fold prediction file. The test predictions in `report` use the already saved pipelines, with no fit.

### Fair baseline-versus-tuned comparison

- Both models use the same train rows, the same `GroupKFold(5)` folds, the same preprocessor template cloned per fit, the same sqrt target transform and the same metric definitions.
- The baseline is fixed, not tuned: `Ridge(alpha=1.0, solver="cholesky")`; `linear_pca` sets `n_components=6` explicitly. It is a real Ridge model and a reference for what tuning adds within the model family.
- Tuned models keep the same solver and target; only `alpha` (both variants) and `n_components` (`linear_pca` only) are searched by `GridSearchCV`.
- Tuning decisions use validation folds only. The test set is not read during `baseline`, `tune` or the selection inside them.
- `08_cv_comparison.csv` reports, for each variant and model, train and validation mean and std (ddof=0) for MAE, RMSE and R2, plus gaps: `gap_mae = val_mae_mean - train_mae_mean`, `gap_rmse = val_rmse_mean - train_rmse_mean`, `gap_r2 = train_r2_mean - val_r2_mean`. A positive MAE or RMSE gap means validation error is larger than training error (the usual overfitting direction); a positive R2 gap means training R2 is larger than validation R2.
- Tables 04 and 07 give the fold-level values; table 08 is the side-by-side baseline-versus-tuned summary; figures 03 and 04 show the same comparison graphically.
- The tuned CV in table 07 uses the same folds and a fresh clone of the best pipeline, so it is directly comparable with the baseline CV table 04. `search.cv_results_` supplies the search table 06.

### With-PCA versus without-PCA comparison design

The package compares `linear` (Ridge without PCA) and `linear_pca` (Ridge with PCA):

- both variants share the same folds, target transform, solver, scoring, metric definitions and one-hot drop-first setting;
- both use the same alpha grid in the search; `linear_pca` additionally searches `n_components` in `[3, 4, 5, 6]`;
- the baseline comparison uses the fixed baseline configuration for both variants (`alpha=1.0`, `solver="cholesky"`, `linear_pca` `n_components=6`), and `baseline` verifies the numerical equivalence of the two variants at `n_components=6` in `13_pca_equivalence.csv`;
- the tuned comparison compares the best CV validation RMSE of the two variants and reports both in tables 06, 07 and 08; `evaluate` reports both tuned and baseline test metrics for both variants in table 09;
- `15_pca_explained_variance.csv` pairs the explained-variance table with the CV result for each `n_components` at its best alpha (and the best overall configuration), so the retained count is justified by CV next to the variance analysis;
- the project-level comparison with a second supervised model family (SVR) is outside `src/regression/ridge/`; within this package the comparison is the Ridge with/without-PCA pair.

### Deployment rule

`tune` selects the deployment variant after both variants have been searched and evaluated on the same CV folds:

- compute the tuned mean validation RMSE for each variant from table 07;
- deploy the tuned variant with the lower mean validation RMSE;
- if the absolute difference between the two tuned mean validation RMSEs is within the implementation tie tolerance (`1e-9` in `training.py`), deploy `linear` because it is the simpler variant;
- record the choice in `metadata.json` under `deployment` with the variant, model (`tuned`), metric (`cv_val_rmse_mean`), values, tie tolerance, reason and a note that selection uses CV results only;
- `predict` defaults to `--variant linear --model tuned`; this default does not change when the other variant is deployed; callers can pass `--variant linear_pca` explicitly.

The deployment rule never uses test metrics. `report` reads the deployed variant from `metadata.json` `deployment.variant` (fallback `linear`) to choose the single-model figures; it does not change the deployment choice.

## 8. Search design

The search is an exhaustive `GridSearchCV` over a fixed, small parameter space for each variant. `05_search_space.csv` records `variant`, `parameter`, `values`, `meaning` and `why_tuned`. The table below adds the interpretation of increasing each parameter and its risk, as required for the methodology.

| Parameter | Values | Why tuned | Effect if increased | Risk |
|---|---|---|---|---|
| `regressor__model__alpha` (`linear` and `linear_pca`) | `np.logspace(-3, 3, 25)`: 25 log-spaced values from `1e-3` to `1e3` | The L2 penalty strength controls the bias-variance trade-off. Its best value depends on the data, the feature scaling and the noise, so it is not fixed by theory. The baseline `alpha=1.0` is only a reference. | Stronger shrinkage of all feature coefficients; the model moves toward the intercept-only prediction, training and validation errors can rise, and variance falls. | Too large: underfitting and poor validation error. Too small: closer to OLS, more sensitivity to noise and correlated dummy columns, less shrinkage. |
| `regressor__preprocessor__pca__pca__n_components` (`linear_pca` only) | `3, 4, 5, 6` | The explained-variance thresholds in notebook 04 all keep all six components, so CV over component counts is the justification for the retained count. The baseline sets 6 explicitly; the grid also tests dimension reduction at 3, 4 and 5. | Keeps more PCA components: more of the numeric variance and dimensions, moving from a compressed numeric representation toward the full six-component rotation. | Below 6: discards numeric directions and can lose signal; at 6: rotation only, so it should match `linear` numerically when alpha matches; any difference is solver precision or a different alpha. |

The parameter paths are verified names from the saved pipeline structure:

- `regressor__model__alpha`: the `alpha` parameter of the `Ridge` step inside the `TransformedTargetRegressor` regressor pipeline.
- `regressor__preprocessor__pca__pca__n_components`: the `n_components` parameter of the `PCA` step inside the `pca` branch pipeline of the `linear_pca` preprocessor.

`training.py` defines these as `ALPHA_PARAMETER` and `PCA_COMPONENTS_PARAMETER`; `config.py` uses the same paths in `PARAM_ALPHA` and `PARAM_N_COMPONENTS`. The search grid is built by `_make_search_grid`:

- `linear`: one parameter, `alpha`, with 25 values;
- `linear_pca`: the same 25 alphas crossed with `n_components` in `[3, 4, 5, 6]`, i.e. 100 configurations.

### Optimisation metric

The optimisation metric is **validation RMSE**:

- `GridSearchCV` receives `scoring=SCORING`, which contains MAE, RMSE and R2; `refit="rmse"` tells scikit-learn to rank configurations and refit the best one by root mean squared error.
- `06_search_results.csv` contains every configuration per variant with positive train and validation MAE, RMSE and R2 (mean and std), mean fit time and mean score time, sorted by validation RMSE within variant; `rank` is assigned in that order. `search_results_to_table` flips the negative negated scores before writing.
- `search.best_params_` stores the selected configuration for each variant in `metadata.json` (`tuning[variant].best_params`, `best_alpha`, `best_n_components`) and `write_model_configs_table` records the full tuned `get_params()` in `03_model_configs.csv`.
- The selected tuned pipeline is saved from `search.best_estimator_` as `artifacts/regression/ridge/{variant}_tuned_pipeline.joblib` with `compress=3`.

RMSE is the optimisation metric because it is in ADR units, penalises large errors more than MAE, and is the main error scale for the project. MAE and R2 are still recorded and shown in figures 03 and 04 and table 08; they do not drive selection.

### Why `GridSearchCV`

The search space is tiny (25 configurations for `linear`, 100 for `linear_pca`), the model fits are cheap dense Ridge solves, and the parameter grids are one-dimensional or two-dimensional with clear ranges. An exhaustive grid is therefore feasible and deterministic: every combination in the stated range is evaluated on the same shared `GroupKFold(5)` folds. Random search would only sample a subset of a space that can be fully covered. `n_jobs=1` keeps the order of fits deterministic; `return_train_score=True` supplies the train-side scores for tables 06 and 08; `groups=groups` passes `dup_group` to the shared CV object. The grid ranges are fixed in advance; a better configuration outside the ranges cannot be found.

### One-standard-error diagnostic

The one-standard-error (one-SE) rule is a diagnostic only and is never used for selection:

- from `search.cv_results_`, take the validation RMSE mean and std of every configuration;
- find the best configuration with the lowest mean validation RMSE;
- compute `SE = std_of_best_validation_RMSE / sqrt(N_SPLITS)` with `N_SPLITS = 5`;
- the threshold is `best_mean_validation_RMSE + SE`;
- for `linear`, among all alphas whose mean validation RMSE is at or below the threshold, take the largest alpha;
- for `linear_pca`, fix `n_components` at the best configuration's component count, then take the largest alpha at that fixed component count within the threshold;
- record the one-SE alpha and its supporting values in `metadata.json` (`tuning[variant]` fields such as `one_se_alpha`, `one_se_rmse_threshold`, `one_se_se`) and as `one_se_alpha` rows in `14_diagnostics.csv`.

The one-SE alpha is a common parsimony diagnostic: it suggests a simpler (stronger-shrinkage) alpha that is still within fold noise of the best validation score. It is reported in metadata, table 14 and marked on figure 01, but the selected tuned model always uses the lowest mean validation RMSE. The deployment rule also uses the selected configuration, not the one-SE alpha.

## 9. Software design

### Layout

```text
src/regression/ridge/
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

tests/regression/ridge/
├── conftest.py
├── test_data.py
├── test_e2e_baseline.py
├── test_evaluation.py
└── test_reporting.py

docs/regression/ridge/
├── Ridge_ADR_Methodology.md
└── results/
    ├── tables/
    └── figures/
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Constants, seed, feature groups and notes, search-space rows, example records, table and figure names, `RidgePaths`, `find_project_root`, `make_paths`, `ensure_output_dirs`, and path properties for artifacts, outputs and docs results. |
| `data.py` | Safe CSV reading (`keep_default_na=False`, string dtypes), train/test loaders, feature-target split, `GroupKFold` factory, preprocessing and PCA config loaders, template loading with sklearn version warning, template input-column reading, feature inventory and `describe_preprocessor_encoding`, input normalisation and `prepare_inputs`. |
| `evaluation.py` | `SCORING`, metric computation on the ADR scale, fold tables with mean/std (ddof=0), CV comparison table, search-space and search-result tables, test metrics table, CSV writing, timings and diagnostics upserts, PCA equivalence table. |
| `training.py` | `run_check`, `run_baseline`, `run_tune`, `run_evaluate`, `load_inference_pipeline`, `predict_adr`, `run_predict`; pipeline construction, baseline CV and solver/PCA checks, GridSearchCV, one-SE diagnostic, metadata, manifest and artifact writes. |
| `reporting.py` | `run_report` and `run_publish`; out-of-fold refits, extended test predictions, tables 10, 11 and 16, all 12 figures, metadata report record, timings and manifest, copying published tables and figures. |
| `logging_utils.py` | Console/file logger setup and close, plain-text table logging, stdout capture for the search, version collection, git SHA lookup, JSON read/write, run manifest append, relative path display, timestamps. |
| `cli.py`, `__main__.py`, `__init__.py` | Argument parser and subcommands, dispatch, exit codes, package exports. |
| `notebooks/walkthrough.py` | Percent-format notebook script that reads saved tables and figures and optionally calls the package commands behind `RUN_TRAINING = False`. |

### Data flow

```mermaid
flowchart LR
    D["data/processed/linreg"] --> C["check: tables 01-02, metadata"]
    D --> B["baseline: tables 03, 04, 13, 14, 12, baseline pipelines"]
    B --> T["tune: tables 03, 05-08, 14, 15, 12, tuned pipelines"]
    T --> E["evaluate: table 09, test_predictions.csv, metadata"]
    E --> R["report: OOF predictions, tables 10, 11, 16, figures 01-12"]
    T --> R
    R --> P["publish: copies of tables and figures to docs/regression/ridge/results"]
    T --> P
```

`check` validates data and templates; `baseline` runs fixed baseline CV and the solver/PCA checks; `tune` runs the searches and saves tuned pipelines; `evaluate` scores the four saved pipelines once on test; `report` reads saved artifacts and tables to build predictions, diagnostics and figures; `publish` copies tables and figures to the tracked docs results folder. Prediction files stay in `outputs/regression/ridge/predictions/` and are never published.

### Commands

Run commands from the repository root:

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

`predict` also accepts `--input path/to/records.json`, `--variant linear|linear_pca`, and `--model baseline|tuned`. All commands accept `--data-dir`, `--artifacts-dir` and `--out-dir`; relative paths resolve against the project root. `report` requires tables 06, 08 and 15 and saved pipelines; `publish` requires tables or figures; `evaluate` requires the four saved pipelines. The package README has the complete output table.

### Logging, manifest and artifacts

- Every CLI command calls `setup_logging(command, paths.logs_dir)` and writes the same text to the console and to `outputs/regression/ridge/logs/<command>_<timestamp>.log`. The tune search wraps `GridSearchCV.fit` in `capture_stdout_to_logger`, so the `verbose=2` search output is also in the tune log.
- `outputs/regression/ridge/run_manifest.json` is a JSON object with a `"runs"` list. Each record holds the command, timestamp, git SHA (or `"unavailable"`), library versions, data shapes, fit times where applicable, settings where applicable and output paths. Every CLI command appends a record.
- `artifacts/regression/ridge/metadata.json` is merged across `check`, `baseline`, `tune`, `evaluate` and `report`. It stores seed, target, prediction point, variants, model features, CV scheme, preprocessing provenance and templates, baseline summaries and diagnostics, search space, tuning results and one-SE alpha, deployment choice and reason, test results and the `report` record. `predict` and `publish` do not update metadata.
- Saved pipelines are `artifacts/regression/ridge/{linear,linear_pca}_{baseline,tuned}_pipeline.joblib`, each a fitted `TransformedTargetRegressor` written with `joblib.dump(..., compress=3)`. The baseline files are full-train fits from `baseline`; the tuned files are full-train fits from `search.best_estimator_` in `tune`.
- Outputs are under `outputs/regression/ridge/`: `tables/` holds tables 01-16, `predictions/` holds `oof_predictions.csv`, `test_predictions.csv` and `predictions_<timestamp>.json`, `figures/` holds figures 01-12, `logs/` holds command logs, and `run_manifest.json` holds run records.
- `publish` copies `tables/*.csv` to `docs/regression/ridge/results/tables/` and `figures/*.png` to `docs/regression/ridge/results/figures/`, creating missing folders and replacing same-name files. It never copies prediction files.
- `outputs/` and `artifacts/` are git-ignored; `docs/`, code and tests are tracked.

### Tests

Tests live in `tests/regression/ridge/` and use fixtures in `conftest.py` (project root, default paths, loaded train frame and a 500-row train sample with seed 42).

- `test_data.py`: loader dtypes (string categorical columns, no NaN, digit-string months/weekdays), feature list excludes `ADR` and `dup_group`, template input columns for both variants match `MODEL_FEATURES`, feature inventory roles and columns, `prepare_inputs` source-label and model-column equivalence, derived values, year guard outside 2015-2017, missing required fields, empty records, normalisers, and test file has no `dup_group`.
- `test_evaluation.py`: metric calculation on a toy case, fold tables with `variant` and mean/std rows, sign flipping of negated scores, variant handling in summaries, CV comparison rows per variant and model, search results table rank/params/positive scores, test metrics table, timings upsert per command, diagnostics upsert per `(variant, model)`, PCA equivalence table columns.
- `test_e2e_baseline.py`: tiny end-to-end baseline on 500 sampled train rows with temporary copies of templates and configs; checks both variant pipelines, metadata, manifest, log file, tables 03/04/12/13/14, fold table columns and rows, PCA equivalence pass, and `predict_adr` matches direct pipeline predictions for both variants.
- `test_reporting.py`: Phase 2 config constants, OOF and extended test prediction builders, tables 10, 11 and 16 on synthetic inputs, every figure function writes a non-empty PNG with a PNG signature, and `publish` copies tables and figures but not prediction files.

Run them with `python -m pytest tests/regression/ridge -q`. The walkthrough script is not a test and does not fit by default.

### Current snapshot notes and gaps

These are mismatches or unverified items noticed in the current repository snapshot. They are reported here and in the final report of this phase; they are not fixed in this static documentation phase.

- The committed repository snapshot I read did not contain `data/processed/linreg/preprocessor_linear_pca.joblib`; `config.py`, `data.py`, `test_data.py`, `test_e2e_baseline.py` and `test_reporting.py` expect it. Confirm it exists in the local data folder before running commands or tests.
- The negative sqrt-scale prediction share diagnostic required by the specification is not computed or written to `14_diagnostics.csv` in the current code, although the package README lists it. `predict_sqrt_scale` is used for the solver and PCA checks.
- No dedicated `get_params().keys()` test for the two parameter paths exists in the current test files; the paths are defined in `config.py` and used by `training.py`.
- `evaluate` loads all four saved pipelines and predicts on the test set once; it does not refit the baseline. The fresh full-train baseline fit happens in `baseline`, and the tuned pipeline is saved from `best_estimator_` in `tune`.
- `config.DEPLOYMENT_RULE` text mentions equivalence within `1e-6`, while `training.py` uses a tie tolerance of `1e-9` (`DEPLOY_TIE_TOLERANCE` fallback). The actual code threshold is `1e-9`; deployment metadata records that tolerance.
- `training.py` reads an optional `PCA_COMPONENT_OPTIONS` attribute with fallback `(3, 4, 5, 6)`; `config.py` defines `PCA_N_COMPONENTS_GRID = (3, 4, 5, 6)`. The values match today, but the attribute names differ.
- The package README still says there is no walkthrough script and describes a negative sqrt share row; this Phase 3 adds the walkthrough and the README has not been changed here.
- The templates are binary; whether the pickled files exactly match the notebook definitions, the stored PCA `n_components` value, and the stored remainder setting are unverified from these files. Table 02 records the actual runtime encoding after loading.

## 10. Inference

The public inference functions are `training.predict_adr` and the CLI command `predict`.

```python
from src.regression.ridge.config import EXAMPLE_RECORDS, make_paths
from src.regression.ridge.training import predict_adr

paths = make_paths()
records = [dict(record) for record in EXAMPLE_RECORDS]
predicted_adr = predict_adr(
    records,
    paths=paths,
    variant="linear",
    model_name="tuned",
)
```

Signature: `predict_adr(records, paths=None, variant=DEFAULT_VARIANT, model_name=DEFAULT_MODEL, logger=None, pipeline=None) -> list[float]`.

- `records` is a non-empty list or tuple of dictionaries.
- If `pipeline` is `None`, `predict_adr` calls `load_inference_pipeline(paths, variant, model_name)` which validates the variant and model name, checks that the saved `.joblib` file exists, and loads it with `joblib.load`. If neither file exists, it raises `FileNotFoundError`.
- If `pipeline` is given, that fitted pipeline is used instead of loading a file.
- `prepare_inputs(records)` builds the 19-column `MODEL_FEATURES` frame in the right order and validates every record. The pipeline predicts ADR values on the original ADR scale because it is a `TransformedTargetRegressor` with `inverse_func=np.square`.
- The return value is a Python list of floats in the same order as the input records. No prediction is hard-coded; every value comes from the loaded fitted pipeline.

CLI forms:

- `python -m src.regression.ridge predict --example` uses `EXAMPLE_RECORDS` from `config.py`.
- `python -m src.regression.ridge predict --input my_records.json` reads one object, a list of objects, or `{"records": [...]}` from a JSON file; the file must contain at least one record and every record must be a JSON object.
- Optional flags: `--variant linear|linear_pca` (default `linear`), `--model tuned|baseline` (default `tuned`).
- `run_predict` writes `outputs/regression/ridge/predictions/predictions_<timestamp>.json` with timestamp, variant, model, pipeline path, source, record count, input records and a `predictions` list of `record_id` and `predicted_adr` rows. It logs the predictions table, upserts the `predict` timing row and appends to the run manifest. Prediction files are never copied by `publish`.

Accepted record fields:

| Model field | Direct input | Alternative from source labels |
|---|---|---|
| `LeadTime` | Required, integer-coerced | - |
| `total_nights` | Optional, integer-coerced | `StaysInWeekendNights` + `StaysInWeekNights` (both required, integers) |
| `Adults` | Required, integer-coerced | - |
| `Children` | Optional, default 0 | - |
| `Babies` | Optional, default 0 | - |
| `ArrivalDateYear` | Required, integer 2015-2017 inclusive | - |
| `IsRepeatedGuest` | Required, integer-coerced | - |
| `has_previous_cancellations` | Optional, integer 0/1 | `PreviousCancellations` (`> 0` becomes 1) |
| `has_company` | Optional, integer 0/1 | `Company` present and not `"None"` becomes 1 |
| `arrival_month` | Optional; accepts digit string `"1"` to `"12"`, integer/whole number 1-12, or a month name such as `"July"` | `ArrivalDateMonth` (name or number 1-12) |
| `arrival_dow` | Optional; accepts digit string `"0"` to `"6"`, integer/whole number 0-6, or a weekday name such as `"Friday"` | `ArrivalDateYear`, month and `ArrivalDateDayOfMonth` (weekday computed with Monday=0) |
| `Meal` | Required, non-empty text | - |
| `Country` | Optional; missing/empty/`nan` becomes `"Unknown"` | - |
| `MarketSegment` | Required, non-empty text | - |
| `DistributionChannel` | Required, non-empty text | - |
| `ReservedRoomType` | Required, non-empty text | - |
| `DepositType` | Required, non-empty text | - |
| `CustomerType` | Required, non-empty text | - |
| `Agent` | Optional; missing/empty/`"None"`/`nan` becomes `"None"`; trailing `".0"` is removed; integer-like numbers become digit strings | - |

Notes on input preparation:

- If a direct model field and its source alternative are both present, the direct model field is used (`total_nights`, `arrival_month`, `arrival_dow`, `has_previous_cancellations`, `has_company`).
- The pipeline always receives digit-string `arrival_month` (`"1"` to `"12"`) and digit-string `arrival_dow` (`"0"` Monday to `"6"` Sunday). Month names and weekday names are accepted as input aliases and converted before the pipeline; the pipeline itself does not accept month names. `test_normalizers` covers these conversions.
- `arrival_dow` derived from `ArrivalDateDayOfMonth` uses a real calendar date; an invalid date raises `ValueError`.
- `Agent` as `240.0`, `"240.0"`, `240` or `"240"` becomes `"240"`; `"None"` and missing become `"None"`. This preserves the training data convention where `"None"` is a category, not a missing value.
- Required categorical fields (`Meal`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `CustomerType`) must be present and non-empty. Missing required numeric fields raise `ValueError` with the record position and field name.
- Numeric fields must be finite; `_coerce_int` rejects non-integer values such as `2.5`.

Year constraint:

`ArrivalDateYear` must be an integer from 2015 to 2017 inclusive. A value outside this range raises `ValueError` before the record is passed to the pipeline. The training data covers only these years, so the model is not allowed to extrapolate to other years.

Saved-pipeline contract:

- The pipeline expects a DataFrame with the 19 model columns in `MODEL_FEATURES` order. `prepare_inputs` builds that frame and performs field checks.
- The pipeline clones the saved preprocessor template and applies its fitted encoder to the input. No target is needed at inference, and no prediction file is published.
- The output is ADR on the original price scale; `np.square` is applied without clipping, as in training.

## 11. Reproducibility

- Seed 42 is defined in `config.py` (`SEED = 42`) and used for data preparation in notebook 03, for PCA in notebook 04 (`random_state=42`) and for reproducibility of the project. `GroupKFold(5)` has no shuffle, so fold membership depends only on `dup_group`; `baseline`, `tune` and `report` all call `make_group_kfold()` with the same `N_SPLITS = 5`.
- `n_jobs=1` is used in `cross_validate`, `GridSearchCV` and the post-search tuned CV to keep the order of fits fixed. The pipeline clones the unfitted template for every fit; no fitted preprocessor state is shared across folds.
- The search is deterministic: fixed `np.logspace(-3, 3, 25)` alpha grid, fixed `n_components` grid `[3, 4, 5, 6]`, fixed `GridSearchCV` with `refit="rmse"`, shared CV object and no random sampling. The one-SE alpha is a deterministic diagnostic from `cv_results_`.
- `TransformedTargetRegressor` uses `func=np.sqrt`, `inverse_func=np.square` and `check_inverse=False`; the target transform is part of every fitted pipeline. The team convention does not clip squared predictions; any diagnostic difference from negative sqrt-scale predictions is a known gap (section 4).
- The template scikit-learn version is recorded in `config.py` as `TEMPLATE_SKLEARN_VERSION = "1.7.2"`. Loading a template with a different installed scikit-learn version logs a warning and continues; it does not fail. Exact last-digit agreement across library versions is not guaranteed; the template provenance in a local pickle is unverified.
- Each run records the git SHA (`get_git_sha`, or `"unavailable"` if git is missing or the folder is not a repository), Python and package versions (`python`, `scikit-learn`, `pandas`, `numpy`, `joblib`, `scipy`), data shapes, fit times and output paths in `run_manifest.json`. `metadata.json` stores the merged run facts and parameters for the artifacts.
- Project root discovery searches upward for `data/processed/linreg/train_raw_features.csv`; relative path flags resolve against the project root. No absolute paths are stored in code or metadata.
- To reproduce the published outputs, run the commands in order: `check`, `baseline`, `tune`, `evaluate`, `report`, `publish`. After any rerun of `tune`, rerun `evaluate`, `report` and `publish` so test metrics, diagnostics, figures and published copies match the saved pipelines. `report` reads tables 06, 08 and 15 produced by earlier commands; it does not re-run the search.
- `outputs/` and `artifacts/` are ignored by git; code, tests, docs, the methodology, the walkthrough and published copies in `docs/regression/ridge/results/` are intended to be tracked.
- The methodology document is static and maintained by hand; it has no generator and is not written by any command. The walkthrough script is plain percent-format Python (`# %%` cells). It can be run as a script or converted to a notebook with jupytext if jupytext is installed:

```bash
jupytext --to notebook src/regression/ridge/notebooks/walkthrough.py
```

The default `RUN_TRAINING = False` only reads saved outputs; setting it to `True` calls the package functions in CLI order. The walkthrough does not duplicate training logic.

## 12. How to read the figures and tables

All figures have a title prefix that states their role:

- `CV (5 group folds, validation):` for cross-validation results and out-of-fold diagnostics;
- `TEST (diagnostic, not used for selection):` for test-set figures;
- `PCA (train split):` for the PCA explained-variance figure;
- `FULL-TRAIN MODEL:` for the coefficient figure of the full-train tuned model.

Rule for reading: CV figures come from cross-validation folds or out-of-fold predictions. TEST figures are diagnostic only and are never used to choose a model, a feature, a hyperparameter or a slice rule. Tables 10, 11 and 16 are also diagnostic only. All figures in `report` are built from saved CSV files and prediction files, never by refitting a model for the drawing; the out-of-fold prediction file itself is produced by refitting clones of the saved pipelines on the shared folds before the figures are drawn. Single-model figures use `metadata.json` `deployment.variant` (fallback `linear`) and its tuned pipeline.

Published copies are in `results/tables/` and `results/figures/`. Source files are under `outputs/regression/ridge/`; prediction files stay in `outputs/` and are not published.

### Tables

| File | What it shows | Role |
|---|---|---|
| [01_data_checks.csv](results/tables/01_data_checks.csv) | Train rows, columns, missing cells, duplicate groups, ADR range, header-only test check, config load, template column match and transform check | Data check |
| [02_feature_inventory.csv](results/tables/02_feature_inventory.csv) | 19 features, `ADR` and `dup_group`: type, encoding per variant, role, why known at booking creation | Audit |
| [03_model_configs.csv](results/tables/03_model_configs.csv) | Full `get_params()` per `(variant, model)` for baseline and tuned models | Configuration |
| [04_baseline_cv_folds.csv](results/tables/04_baseline_cv_folds.csv) | Baseline fold rows 1-5 plus mean and std (ddof=0) for train and validation MAE, RMSE, R2 | CV |
| [05_search_space.csv](results/tables/05_search_space.csv) | Variant, parameter, values, meaning and why tuned for the search parameters | Search design |
| [06_search_results.csv](results/tables/06_search_results.csv) | All searched configurations per variant with rank, alpha, n_components, train and validation metrics (mean/std), mean fit and score seconds; sorted by validation RMSE within variant | CV search |
| [07_tuned_cv_folds.csv](results/tables/07_tuned_cv_folds.csv) | Tuned fold rows 1-5 plus mean and std (ddof=0) for train and validation MAE, RMSE, R2 | CV |
| [08_cv_comparison.csv](results/tables/08_cv_comparison.csv) | Variant x baseline/tuned train and validation mean/std plus train-validation gaps | CV |
| [09_test_metrics.csv](results/tables/09_test_metrics.csv) | Test MAE, RMSE and R2 for all four saved pipelines | TEST, one-time |
| [10_error_by_slice.csv](results/tables/10_error_by_slice.csv) | Out-of-fold MAE, RMSE and bias (`predicted - actual`) by month, market segment, arrival year and ADR band for all four models | CV, diagnostic only |
| [11_coefficients.csv](results/tables/11_coefficients.csv) | Tuned Ridge coefficients on encoded features and implied numeric coefficients per variant; coefficients are on the sqrt(ADR) target scale | Diagnostic only |
| [12_timings.csv](results/tables/12_timings.csv) | Command, step and seconds; upserted per command | Operations |
| [13_pca_equivalence.csv](results/tables/13_pca_equivalence.csv) | Train-only out-of-fold `linear` vs `linear_pca(6)` max absolute differences on sqrt and ADR scales, tolerance and passed flag | Gate check |
| [14_diagnostics.csv](results/tables/14_diagnostics.csv) | Solver Cholesky-vs-SVD differences, solver check flag, PCA equivalence differences and flag, best alpha, best CV validation RMSE, one-SE alpha, best n_components and one-SE n_components | Diagnostics |
| [15_pca_explained_variance.csv](results/tables/15_pca_explained_variance.csv) | Explained-variance and loading rows from `pca_explained_variance.csv` plus `cv_global_best_alpha` and `cv_best_alpha_for_k` rows for `linear_pca` | PCA analysis |
| [16_test_residual_summary.csv](results/tables/16_test_residual_summary.csv) | Per-model test residual summary (`n`, mean, std, min, q1, median, q3, max, MAE, RMSE) and large-error counts and shares at each threshold | TEST, diagnostic only |

Notes on table columns:

- Table 04 and table 07 share the same fold columns: `variant`, `fold`, `train_mae`, `train_rmse`, `train_r2`, `val_mae`, `val_rmse`, `val_r2`.
- Table 06 contains positive scores after sign flipping; `val_rmse` is the sorting and selection metric. `n_components` is empty for `linear` rows because PCA is not used in that variant.
- Table 10 has columns `variant`, `model`, `dimension`, `slice`, `n_rows`, `mae`, `rmse`, `bias`; `dimension` values are `arrival_month`, `market_segment`, `arrival_year` and `adr_band`. `bias` is the mean of `predicted - actual`; a positive bias means over-prediction on average. ADR bands are five quantile bands of actual out-of-fold ADR (`N_ADR_BANDS = 5` in `config.py`).
- Table 11 has columns `variant`, `model`, `term_type`, `feature`, `original_feature`, `coefficient`, `abs_coefficient`. It contains tuned models only. `term_type="encoded"` has one row per Ridge coefficient on the encoded preprocessor output; `feature` uses the real `preprocessor.get_feature_names_out()` name (the templates use `verbose_feature_names_out=False`, so branch prefixes are absent), and `original_feature` is the source feature (`PCA(numeric)` for PCA outputs). `term_type="implied_numeric"` has one row per one of the six scaled numeric input features: the direct coefficient for `linear`, and the component coefficients multiplied by the fitted PCA loadings (`components_.T @ component_coefficients`) for `linear_pca`. These implied coefficients let the reader compare the two variants on the original numeric features, next to each other. Coefficients are on the sqrt(ADR) target scale, not the ADR scale.
- Table 13 columns: `comparison`, `max_abs_diff_sqrt`, `max_abs_diff_adr`, `tolerance`, `passed`, `detail`. `passed` is `yes`/`no`; `baseline` raises when the check fails.
- Table 14 columns: `variant`, `model`, `diagnostic`, `value`, `detail`; rows are upserted per `(variant, model)`. Current diagnostics include solver differences, solver check flag, PCA equivalence differences and flag, best alpha, best CV validation RMSE, one-SE alpha, best `n_components` and one-SE `n_components`. The negative sqrt share row required by the specification is not present in current code (gap).
- Table 15 `row_type` is `explained_variance` for the six PCA rows copied from `data/processed/linreg/pca_explained_variance.csv`, `cv_global_best_alpha` for the best overall `linear_pca` configuration, and `cv_best_alpha_for_k` for the best alpha at each fixed `n_components` in `[3, 4, 5, 6]`. Columns include `component`, `explained_variance_ratio`, `cumulative_explained_variance`, loadings `loading_*`, `alpha`, `n_components`, `val_mae`, `val_rmse`, `val_r2` and `detail`.
- Table 16 columns: `variant`, `model`, `n`, `mean_error`, `std_error`, `min`, `q1`, `median`, `q3`, `max`, `mae`, `rmse`, then for each threshold in `LARGE_ERROR_THRESHOLDS = (20, 50)` in `config.py`: `n_abs_error_gt_<t>` and `share_abs_error_gt_<t>`. Error is `predicted - actual`; `std_error` uses ddof=0; quantiles use numpy's default linear interpolation; a row is counted when `abs(error)` is strictly greater than the threshold. These thresholds are diagnostic conventions, not service targets.

### Figures

| File | What it shows | Prefix |
|---|---|---|
| [01_alpha_curve.png](results/figures/01_alpha_curve.png) | Validation RMSE plus/minus fold std vs alpha on a log x-axis, one line per variant, best and one-SE alpha marked; `linear_pca` uses its best `n_components`; one-SE comes from table 14 or metadata | CV |
| [02_n_components_curve.png](results/figures/02_n_components_curve.png) | `linear_pca` validation RMSE vs `n_components` at the best alpha, with fold std error bars and the best configuration marked | CV |
| [03_cv_baseline_vs_tuned.png](results/figures/03_cv_baseline_vs_tuned.png) | Three panels: validation MAE, RMSE and R2 bars for baseline vs tuned per variant, with fold std error bars | CV |
| [04_cv_train_vs_validation.png](results/figures/04_cv_train_vs_validation.png) | Train and validation mean RMSE bars per variant and model, with fold std error bars and the gap annotated | CV |
| [05_ranked_candidates.png](results/figures/05_ranked_candidates.png) | All searched candidates per variant ranked by validation RMSE, best star and dashed baseline validation RMSE line | CV |
| [06_pca_scree_cumulative.png](results/figures/06_pca_scree_cumulative.png) | Scree bars and cumulative explained-variance line from the `explained_variance` rows of table 15 | PCA (train split) |
| [07_actual_vs_predicted_oof.png](results/figures/07_actual_vs_predicted_oof.png) | Out-of-fold actual vs predicted ADR for the deployed tuned model, with y = x line | CV |
| [08_actual_vs_predicted_test.png](results/figures/08_actual_vs_predicted_test.png) | Test actual vs predicted ADR for the deployed tuned model, with y = x line | TEST, diagnostic |
| [09_test_residual_histogram.png](results/figures/09_test_residual_histogram.png) | Test residual histogram for the deployed tuned model, with zero and mean lines; residual = predicted - actual | TEST, diagnostic |
| [10_residuals_vs_predicted.png](results/figures/10_residuals_vs_predicted.png) | Test residuals vs predicted ADR for the deployed tuned model, with zero line | TEST, diagnostic |
| [11_error_by_month.png](results/figures/11_error_by_month.png) | Out-of-fold MAE by arrival month for the deployed tuned model, from table 10 | CV |
| [12_coefficients.png](results/figures/12_coefficients.png) | Top 15 encoded Ridge coefficients by absolute value for the deployed tuned model, from table 11; positive and negative bars have different colours | FULL-TRAIN MODEL |

Reading rules:

- Figures 08, 09 and 10 carry the `TEST (...)` prefix. They are diagnostic and are never used to choose a model, a feature or a hyperparameter.
- Tables 10, 11 and 16 and figure 11 are diagnostic or interpretation aids; they describe errors and model behavior after the model is chosen, not selection inputs.
- A positive residual or bias means over-prediction. A mean line right of zero in figure 09 means average over-prediction; a line left of zero means average under-prediction.
- Figure 01 marks the best validation configuration and the one-SE alpha with a dotted vertical line. The one-SE line is a diagnostic reference, not a deployment change.
- Figure 02 shows the CV choice of `n_components` at the best alpha. Figure 06 shows explained variance; together they show the CV justification next to the variance analysis.
- Figure 05 ranks all candidates; a point below the dashed baseline line is better than the baseline on validation RMSE.
- Figure 12 uses the full-train tuned model, not a CV score; coefficients are on the sqrt(ADR) target scale and encoded dummies are relative to the dropped reference levels, so magnitudes are not directly comparable across feature types without care.

## 13. Assumptions and limitations of the design

These are watch items for interpretation, not results.

- **Inherited split.** The train/test split comes from the shared linear-regression preparation. The package does not re-split. Any limitation of that split applies here too. The test set has no `dup_group` and is never used for model selection.
- **Duplicate groups.** `dup_group` groups rows with identical values of the 19 model features, not rows drawn independently from the hotel. Group folds are conservative against duplicate leakage but the validation score measures unique-feature groups, not independent bookings.
- **Time coverage.** Arrival years are 2015-2017. The model does not extrapolate to later years, and inference rejects `ArrivalDateYear` outside 2015-2017.
- **Feature scope.** Only booking-creation fields are used. Columns recorded after booking, outcome fields and accumulating requests are excluded on purpose, even if they might be available in some operational setting. Feature decisions are shared with notebook 03 and are not revisited per model.
- **Feature engineering fixed.** Feature groups, the `log1p` treatment of `LeadTime` and `total_nights`, scaling of the four raw numeric features, one-hot drop-first and `min_frequency=100` are fixed by the shared preprocessing notebooks. This package tunes only Ridge alpha and, for `linear_pca`, the PCA component count. A different feature representation is outside this package.
- **Rare categories.** Categories with fewer than 100 training rows in a fold are grouped into an infrequent bucket, and unseen categories map to that bucket at inference. Rare categories therefore lose part of their identity. Because the encoder is fitted per fold, category grouping can vary slightly across folds.
- **Linear model family.** Ridge is an additive linear model on the transformed features. It captures no explicit nonlinear interactions unless they are represented by the encoding; the linear family is the project's linear benchmark, not a universal best model. The comparison with a second supervised model family is outside this package.
- **Sqrt target transform.** The target is fitted on the sqrt(ADR) scale and predictions are squared back to ADR. `np.square` is kept without clipping per team convention; a negative sqrt-scale prediction becomes a positive ADR prediction. The required negative-sqrt share diagnostic is not implemented in the current code (section 4 gap).
- **PCA design fixed.** PCA applies to the six scaled numeric columns only; binary and one-hot columns stay outside. The design is fixed by notebook 04. Explained-variance thresholds of 90%, 95% and 99% all keep six components on the train split, so PCA(6) is a rotation, not a dimension reduction. The CV grid `[3, 4, 5, 6]` is the justification for the retained component count, but a component count outside that grid is not tested.
- **PCA equivalence scope.** The numerical equivalence check in `baseline` covers the baseline configuration (`alpha=1.0`, `solver="cholesky"`, `n_components=6`). It does not by itself check every tuned alpha or component counts below six. Solver and linear algebra differences can produce tiny numerical deviations; the tolerance is `1e-6`.
- **Fixed search ranges.** The alpha grid is fixed at 25 log-spaced values from `1e-3` to `1e3`; the `n_components` grid is `[3, 4, 5, 6]`. A better configuration outside these ranges cannot be found. `GridSearchCV` is exhaustive within the ranges, not a global optimiser over all possible Ridge models.
- **No nested CV.** Hyperparameters are selected on the same five CV folds that produce the tuned validation scores in table 07 and the figures. Those validation scores are therefore selection-aware; the test set is kept untouched for the final check. The out-of-fold predictions in `report` refit the already selected configurations on the same folds, so they are diagnostic and not a nested-CV estimate.
- **One optimisation metric.** RMSE weights large errors more than MAE. Optimising RMSE may not match a later business cost that treats large errors differently. MAE and R2 are reported for context but do not drive selection.
- **One-SE diagnostic.** The one-SE alpha is a diagnostic only. It is not used for deployment; the deployment rule uses the tuned configuration selected by lowest mean validation RMSE.
- **Fold variability.** Five folds give a mean and a standard deviation across only five numbers. A small difference between models can be within fold-to-fold spread; read tables 04, 07, 08 and figures 01-05 together. The standard deviation uses ddof=0.
- **Single seed and finite run.** Seed 42 is fixed for the shared preparation; the CV split is deterministic. The results are conditional on this split, these feature decisions and this fixed grid.
- **Baseline is not a dummy.** The baseline is a real fixed Ridge model with `alpha=1.0` and `solver="cholesky"`. The baseline-versus-tuned comparison shows the value of tuning within Ridge, not the value of Ridge against other model families.
- **Solver check scope.** The solver Cholesky-versus-SVD cross-check runs on fold 1 only and for the baseline configuration for both variants. It is a numerical guard, not a full solver benchmark for every tuned configuration. The code compares both sqrt-scale and ADR-scale differences against `1e-6`.
- **Template provenance.** The `.joblib` templates are binary and tied to the recorded scikit-learn version `1.7.2`; loading a different version logs a warning and continues. Exact last-digit agreement across library versions and CPU/BLAS implementations is not guaranteed. Whether a local pickle exactly matches the notebook code, the stored PCA `n_components` value and the remainder setting are unverified from the files used here.
- **Missing committed PCA template.** The repository snapshot I read did not contain `preprocessor_linear_pca.joblib`, although the code and tests expect it. The PCA variant cannot run without that file in the local data folder.
- **Missing negative-sqrt diagnostic.** Current code does not write the share of negative sqrt-scale predictions to table 14, although the requirement and package README mention it.
- **Deployment threshold wording.** `config.DEPLOYMENT_RULE` text says equivalence within `1e-6`; the actual code tie tolerance in `training.py` is `1e-9`. The implementation threshold is the one that runs.
- **Test diagnostics.** `evaluate` scores the test set once after selection; `report` re-reads test features and targets to rebuild diagnostic test predictions, residual summaries and test figures. These diagnostics are never used to change the model, features, hyperparameters or deployment choice. Test residuals and slice errors are descriptive, not causal.
- **No prediction intervals.** The package outputs point predictions only. It does not measure uncertainty per booking.
- **Category coverage and coefficients.** `DistributionChannel` is kept despite overlap with `MarketSegment`; no VIF-based feature drop is applied. Ridge L2 shares weight among correlated dummies, so individual dummy coefficients and their signs should be read with care and not as causal effects. Coefficients in table 11 are on the sqrt(ADR) target scale.
- **Diagnostic thresholds.** `LARGE_ERROR_THRESHOLDS = (20, 50)` are conventions for reading table 16. They are not service targets and not used for selection.
- **No single-command orchestration.** The commands are run in a documented order; no combined orchestration command exists yet. `report` does not re-run the search, and `publish` only copies existing tables and figures.

## 14. Results: placeholders only

This section is deliberately empty. It contains no result values, no best parameters, no timings and no performance conclusions. After a full run of `baseline`, `tune`, `evaluate`, `report` and `publish`, fill each subsection by hand from the published files in `docs/regression/ridge/results/`. The source files in `outputs/regression/ridge/` hold the same tables and figures; prediction files stay in `outputs/` and are not published. Do not fill this section from a partial or smoke run.

### 14.1 Baseline CV

**TODO:** Write the baseline validation mean and standard deviation for MAE, RMSE and R2 across the five folds from table 04, and the train-versus-validation gaps from table 08. State the fold spread and name the main metric for this task. Keep this descriptive; no selection decision is made here.

**Files:**

- [04_baseline_cv_folds.csv](results/tables/04_baseline_cv_folds.csv)
- [08_cv_comparison.csv](results/tables/08_cv_comparison.csv)
- [03_model_configs.csv](results/tables/03_model_configs.csv)
- [03_cv_baseline_vs_tuned.png](results/figures/03_cv_baseline_vs_tuned.png)
- [04_cv_train_vs_validation.png](results/figures/04_cv_train_vs_validation.png)

**Questions to answer:**

- What is the typical error size in ADR units for MAE and RMSE?
- How wide is the spread across the five folds relative to the mean?
- Is the train score better than the validation score for the baseline, and by how much?
- How do the two variants compare for the fixed baseline configuration?

### 14.2 Tuning outcome

**TODO:** Write which configuration `GridSearchCV` selected for each variant from `metadata.json` and table 06, and state the tuned validation mean and standard deviation from table 07. Compare tuned with baseline on validation using table 08 and figures 01-05. Describe the one-SE diagnostic from table 14 without presenting it as the selected configuration.

**Files:**

- [05_search_space.csv](results/tables/05_search_space.csv)
- [06_search_results.csv](results/tables/06_search_results.csv)
- [07_tuned_cv_folds.csv](results/tables/07_tuned_cv_folds.csv)
- [08_cv_comparison.csv](results/tables/08_cv_comparison.csv)
- [14_diagnostics.csv](results/tables/14_diagnostics.csv)
- [01_alpha_curve.png](results/figures/01_alpha_curve.png)
- [02_n_components_curve.png](results/figures/02_n_components_curve.png)
- [05_ranked_candidates.png](results/figures/05_ranked_candidates.png)
- [03_cv_baseline_vs_tuned.png](results/figures/03_cv_baseline_vs_tuned.png)
- [04_cv_train_vs_validation.png](results/figures/04_cv_train_vs_validation.png)

**Questions to answer:**

- How much does the tuned model change validation MAE, RMSE and R2 compared with the baseline for each variant?
- Is the best candidate clearly ahead of the others, or within the spread of candidates?
- Does any improvement survive the fold-to-fold spread?
- Where do the selected alpha and `n_components` sit on the alpha and component curves?
- What does the one-SE diagnostic suggest, and why is it not the selected model?
- Does tuning increase or reduce the train-validation gap?

### 14.3 PCA with and without comparison

**TODO:** Write the explained variance and cumulative variance per component from table 15 and figure 06, state how many components the notebook 04 thresholds retained, and give the CV justification for the selected `n_components` from tables 06 and 15. Report the `linear` versus `linear_pca` comparison on CV and test from tables 08, 09 and 13. State whether the `PCA(6)` equivalence check passed and what that means for the two variants. Do not treat PCA as dimension reduction if all six components are retained.

**Files:**

- [13_pca_equivalence.csv](results/tables/13_pca_equivalence.csv)
- [15_pca_explained_variance.csv](results/tables/15_pca_explained_variance.csv)
- [06_search_results.csv](results/tables/06_search_results.csv)
- [08_cv_comparison.csv](results/tables/08_cv_comparison.csv)
- [09_test_metrics.csv](results/tables/09_test_metrics.csv)
- [14_diagnostics.csv](results/tables/14_diagnostics.csv)
- [06_pca_scree_cumulative.png](results/figures/06_pca_scree_cumulative.png)
- [02_n_components_curve.png](results/figures/02_n_components_curve.png)

**Questions to answer:**

- What share of variance does each component explain, and how does cumulative variance grow?
- Why do the 90%, 95% and 99% thresholds keep all six components on this data?
- What does CV say about `n_components` in `[3, 4, 5, 6]`, and how does that sit next to the explained-variance table?
- Do `linear` and `linear_pca(6)` agree in the baseline equivalence check, and within what tolerance?
- How do `linear` and `linear_pca` compare on tuned CV and on the test set?
- Is the with-PCA difference large enough to matter, and is it larger than fold spread?

### 14.4 Final test

**TODO:** Write the test MAE, RMSE and R2 for the four saved pipelines from table 09 and describe figures 08-10. State that the test set was scored once after all selection and that test figures are diagnostic only. Compare test results with validation results without using the test set to change any model.

**Files:**

- [09_test_metrics.csv](results/tables/09_test_metrics.csv)
- [08_actual_vs_predicted_test.png](results/figures/08_actual_vs_predicted_test.png)
- [09_test_residual_histogram.png](results/figures/09_test_residual_histogram.png)
- [10_residuals_vs_predicted.png](results/figures/10_residuals_vs_predicted.png)

**Questions to answer:**

- What are test MAE, RMSE and R2 for baseline and tuned, for each variant?
- How close are the test metrics to the validation metrics?
- Does the test result support the choice made on CV?
- Is there any sign that the test set behaves differently from the CV folds?
- Which pipeline is deployed according to the CV-only deployment rule, and how does it perform on test?

### 14.5 Error analysis

**TODO:** Write the per-model test residual summary from table 16: mean error, standard deviation, quantiles and the large-error counts and shares at each threshold. Use table 10 and figures 07-11 to describe errors by month, market segment, year and ADR band and the out-of-fold versus test behavior. State that residuals are `predicted - actual` and that everything here is diagnostic only.

**Files:**

- [10_error_by_slice.csv](results/tables/10_error_by_slice.csv)
- [16_test_residual_summary.csv](results/tables/16_test_residual_summary.csv)
- [15_pca_explained_variance.csv](results/tables/15_pca_explained_variance.csv)
- [07_actual_vs_predicted_oof.png](results/figures/07_actual_vs_predicted_oof.png)
- [08_actual_vs_predicted_test.png](results/figures/08_actual_vs_predicted_test.png)
- [09_test_residual_histogram.png](results/figures/09_test_residual_histogram.png)
- [10_residuals_vs_predicted.png](results/figures/10_residuals_vs_predicted.png)
- [11_error_by_month.png](results/figures/11_error_by_month.png)

**Questions to answer:**

- Is the mean residual near zero, or is there a clear bias?
- Are residuals symmetric, or is there a long tail on one side?
- What share of test bookings has absolute error above each threshold in `LARGE_ERROR_THRESHOLDS`?
- Which arrival months, market segments, years or ADR bands have the largest MAE, RMSE or bias?
- Are the largest errors tied to high-ADR or low-ADR bookings?
- Do baseline and tuned differ mainly in average error or in the tail?
- Do out-of-fold and test error patterns agree?

### 14.6 Coefficients

**TODO:** Write the top encoded coefficients by absolute value from table 11 and figure 12 for the deployed tuned model. Describe the signs and relative magnitudes on the sqrt(ADR) target scale, and compare the implied numeric coefficients of `linear` and `linear_pca` for the six scaled numeric features. Use table 02 to map encoded names back to original features.

**Files:**

- [11_coefficients.csv](results/tables/11_coefficients.csv)
- [02_feature_inventory.csv](results/tables/02_feature_inventory.csv)
- [12_coefficients.png](results/figures/12_coefficients.png)

**Questions to answer:**

- Which encoded features have the largest absolute Ridge coefficients?
- What do the signs and sizes suggest on the sqrt(ADR) target scale?
- Do the implied numeric coefficients agree between `linear` and `linear_pca`?
- Do the important features fit known booking logic?
- Is any unexpected feature high in the list and in need of a leakage review?
- How do dropped reference levels affect the reading of encoded dummy coefficients?

### 14.7 Discussion

**TODO:** Answer the project decision questions. State which variant and model are preferred on the agreed CV evidence and on the one-time test result, and under which limits. Recall the main limitations from section 13 that apply after seeing the results, link back to the relevant sections, and state the conditions for a full run.

**Files:**

- All files in `results/tables/` and `results/figures/`, in particular [08_cv_comparison.csv](results/tables/08_cv_comparison.csv), [09_test_metrics.csv](results/tables/09_test_metrics.csv), [13_pca_equivalence.csv](results/tables/13_pca_equivalence.csv), [14_diagnostics.csv](results/tables/14_diagnostics.csv), [15_pca_explained_variance.csv](results/tables/15_pca_explained_variance.csv) and [16_test_residual_summary.csv](results/tables/16_test_residual_summary.csv).

**Questions to answer:**

- Is the tuned model better than the baseline on the agreed evidence, and by how much?
- How does `linear_pca` compare with `linear`, and is the PCA rotation-only result consistent with the equivalence check?
- Which limitations in section 13 matter most for this decision?
- Do the residual and slice diagnostics change how the model should be used?
- What is the next useful step: wider search range, other features, a different metric, or a different model family?
- Were the outputs produced by a complete run of all commands, and do the published tables and figures match the saved artifacts?

## 15. Glossary

| Term | Meaning |
|---|---|
| ADR | Average Daily Rate; the target value to predict, in price units per night. |
| Prediction point | The moment when the inputs are known. Here it is booking creation. |
| Feature | One input column given to the model. |
| Baseline | Fixed Ridge configuration (`alpha=1.0`, `solver="cholesky"`, `linear_pca` `n_components=6`) used as the reference. |
| Tuned model | Ridge configuration selected by `GridSearchCV` on validation RMSE. |
| `linear` | Ridge variant on the shared linear preprocessing profile. |
| `linear_pca` | Ridge variant on the shared PCA preprocessing profile (numeric PCA only). |
| Ridge regression | Linear regression with an L2 penalty on the feature weights. |
| L2 penalty | Penalty equal to `alpha` times the sum of squared coefficients. |
| `alpha` | Strength of the Ridge L2 penalty; larger values shrink coefficients more. |
| Intercept | The constant term added to the linear prediction; not penalised in Ridge. |
| Shrinkage | Reduction of coefficient magnitudes caused by the penalty. |
| `dup_group` | Identifier for sets of rows with identical model-feature values; used only to group CV folds and the split. |
| GroupKFold | Cross-validation that keeps all rows of one group in the same fold. |
| Fold | One train/validation split of the cross-validation. |
| Out-of-fold (OOF) | Prediction for a train row made by a model that did not train on that row or its duplicate group. |
| Shared CV object | The deterministic `GroupKFold(5)` rule reused by baseline, tune and report. |
| `GridSearchCV` | Exhaustive search over a fixed parameter grid using cross-validation. |
| Search space | The fixed set of parameter values evaluated by `GridSearchCV`. |
| Optimisation metric | The metric used to rank configurations and refit the best: validation RMSE. |
| Refit | Fitting the selected best configuration on all train rows inside `GridSearchCV` or a command. |
| One-SE alpha | Largest alpha within one standard error of the best mean validation RMSE; diagnostic only. |
| Validation | The held-out fold rows used to score CV fits. |
| Test set | The locked 15,903 holdout rows scored once after selection; used for diagnostics only after that. |
| MAE | Mean absolute error: average size of the error in ADR units. |
| MSE | Mean squared error; the square of RMSE. |
| RMSE | Root mean squared error: error measure that penalises large errors more. |
| R2 | Share of target variance explained; 1 is perfect, 0 is the mean predictor. |
| Residual / error | `prediction - actual`. Positive means the prediction is too high. |
| Bias (slice table) | Mean of `prediction - actual` for a slice; same sign rule as the residual. |
| `ddof=0` | Standard deviation divides by the number of values, not one less. |
| PCA | Principal Component Analysis: orthogonal linear transformation of scaled numeric features. |
| Component | One principal direction of the fitted PCA; named `pca0`, `pca1`, and so on. |
| Loading | Weight of an input feature in a principal component; rows of PCA `components_`. |
| Explained variance ratio | Share of total variance explained by one component. |
| Cumulative explained variance | Running sum of explained variance ratios. |
| Rotation | An orthogonal linear change of basis that keeps all dimensions; `PCA(6)` on six inputs is a rotation. |
| `n_components` | Number of PCA components retained. |
| One-hot encoding | Conversion of each category into 0/1 dummy columns. |
| Dummy variable trap | Exact collinearity from using all one-hot dummies together with an intercept. |
| Reference level | The category dropped by `drop="first"`; remaining dummy coefficients compare with it. |
| `drop="first"` | One-hot setting that drops one reference category per categorical feature. |
| `min_frequency=100` | One-hot setting that pools categories with fewer than 100 rows into an infrequent bucket. |
| `infrequent_if_exist` | One-hot unknown handling that maps unseen categories to the infrequent bucket. |
| `StandardScaler` | Transformer that centers and scales columns to mean 0 and standard deviation 1. |
| `log1p` | Natural log of `1 + x`; safe at zero. |
| Sqrt target | Target transform `np.sqrt` used in the linear family; inverse is `np.square`. |
| `TransformedTargetRegressor` | scikit-learn wrapper that transforms the target for fitting and inverse-transforms predictions. |
| Pipeline | A scikit-learn object chaining a fitted preprocessor and a fitted model. |
| Preprocessor template | The unfitted `ColumnTransformer` stored in a `.joblib` file. |
| Clone | scikit-learn `clone`: an unfitted copy of an estimator with the same parameters. |
| Cholesky solver | Closed-form Ridge linear algebra solver using the Cholesky decomposition. |
| SVD solver | Alternative exact Ridge solver used only for the fold-1 numerical cross-check. |
| One-hot profile | The `linear` / `linear_pca` preprocessing branch settings in notebook 03/04. |
| Diagnostic | A table, figure or value that explains behavior and is never used for selection. |
| Metadata | `metadata.json`: shared run facts, parameters and summary records for the artifacts. |
| Run manifest | `run_manifest.json`: list under `"runs"` of run records with versions, times and outputs. |
| Artifact | Saved fitted pipeline or metadata file under `artifacts/regression/ridge/`. |
| Publish | Copy tables and figures from `outputs/` to `docs/regression/ridge/results/`; never prediction files. |
| `report` | Command that builds OOF and extended test predictions, tables 10, 11 and 16, and figures 01-12 from saved files. |
| `LARGE_ERROR_THRESHOLDS` | Tuple `(20, 50)` in `config.py`; thresholds for large-error counts and shares in table 16. |
| Static document | A document maintained by hand with no generator; this methodology is static. |
| Percent-format script | Python script with `# %%` cell markers that can be run directly or converted to a notebook. |

## 16. File map

```text
City-Hotel-Booking/
├── data/processed/linreg/
│   ├── train_raw_features.csv        # 19 features + ADR + dup_group
│   ├── test_raw_features.csv         # 19 features + ADR; no dup_group
│   ├── preprocessing_config.json     # feature groups, OHE setting, CV description, target transform
│   ├── pca_preprocessing_config.json # PCA settings, thresholds, loadings, output dimensions
│   ├── pca_explained_variance.csv    # per-component explained variance and loadings
│   ├── column_decisions.csv          # keep/drop decisions and reasons
│   ├── preprocessor_linear.joblib    # linear ColumnTransformer template
│   ├── preprocessor_linear_pca.joblib # expected PCA template; not in committed snapshot I read
│   ├── preprocessor_scaled.joblib    # shared scaled template; not used by this package
│   ├── preprocessor_tree.joblib      # shared tree template; not used by this package
│   ├── linreg_sqrt_pipeline.joblib   # stale; not used by this package
│   └── split_indices.csv             # shared split record; not rewritten here
├── src/regression/
│   ├── 03_linreg_preprocessing.ipynb  # shared linear preprocessing
│   ├── 04_pca_preprocessing.ipynb    # shared PCA preprocessing
│   └── ridge/
│       ├── README.md                 # commands, outputs, troubleshooting
│       ├── __init__.py               # package exports
│       ├── __main__.py               # python -m src.regression.ridge
│       ├── cli.py                    # subcommands and flags
│       ├── config.py                 # constants, paths, table and figure names
│       ├── data.py                   # loaders, templates, input preparation
│       ├── evaluation.py             # metrics and table builders
│       ├── logging_utils.py          # logs, manifest, JSON helpers
│       ├── reporting.py              # report and publish
│       ├── training.py               # check, baseline, tune, evaluate, predict
│       └── notebooks/
│           └── walkthrough.py        # percent-format guided walkthrough
├── tests/regression/ridge/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_e2e_baseline.py
│   ├── test_evaluation.py
│   └── test_reporting.py
├── docs/regression/ridge/
│   ├── Ridge_ADR_Methodology.md      # this document
│   └── results/
│       ├── tables/                   # published tables 01-16
│       └── figures/                  # published figures 01-12
├── artifacts/regression/ridge/       # generated, ignored by git
│   ├── linear_baseline_pipeline.joblib
│   ├── linear_tuned_pipeline.joblib
│   ├── linear_pca_baseline_pipeline.joblib
│   ├── linear_pca_tuned_pipeline.joblib
│   └── metadata.json
└── outputs/regression/ridge/         # generated, ignored by git
    ├── tables/                       # tables 01-16
    ├── predictions/                  # oof_predictions.csv, test_predictions.csv, predict JSON files
    ├── figures/                      # figures 01-12
    ├── logs/                         # one log per command
    └── run_manifest.json             # appended run records
```

Key links:

- [Package README](../../../src/regression/ridge/README.md)
- [Guided walkthrough notebook script](../../../src/regression/ridge/notebooks/walkthrough.py)
- [Published tables and figures](results/)
- [Shared linear preprocessing notebook](../../../src/regression/03_linreg_preprocessing.ipynb)
- [Shared PCA preprocessing notebook](../../../src/regression/04_pca_preprocessing.ipynb)
- [Preprocessing configuration](../../../data/processed/linreg/preprocessing_config.json)
- [PCA preprocessing configuration](../../../data/processed/linreg/pca_preprocessing_config.json)
- [Column decisions](../../../data/processed/linreg/column_decisions.csv)
- [Ridge tests](../../../tests/regression/ridge/test_reporting.py)