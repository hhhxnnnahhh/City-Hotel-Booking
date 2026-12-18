# Converted from 04a_random_forest_baseline.ipynb (code cells copied as they are; markdown cells kept as comments)


# %% [markdown] cell 0
# # 04a ·  Random Forest baseline
#
# Target: `ADR`. Task: regression. 
#
# This notebook continues from notebook 03. It uses the files that 03 saved:
# - `data/processed/linreg/train_raw_features.csv` – 19 features + `ADR` + `dup_group`
# - `data/processed/linreg/test_raw_features.csv` – 19 features + `ADR` (no `dup_group`)
# - `data/processed/linreg/preprocessor_tree.joblib` – the tree-profile preprocessor, fitted on train only in 03
#
# Work here: the **baseline** Random Forest, measured with 5-fold `GroupKFold` cross-validation on the train split, then saved for the report.
#
# The tuning, the one-time test evaluation and the tuned pipeline are in `04b_random_forest_tuned.ipynb`. Run this notebook first: 04b reads `outputs/regression/rf_baseline_cv.csv`.

# %% [markdown] cell 1
# ## 1 · Rules 
#
# - `ADR` is the target. It is never an input feature.
# - `dup_group` is used only as the CV grouping column, never as a feature.
# - The test set is **not** used to fit, tune or select a model here. This notebook prints test ADR summary statistics (§4) and predicts 5 test rows in a display demo (§9); nothing depends on those values. The single test score is computed in `04b`, after the model is final.
# - Baseline hyperparameters are the scikit-learn defaults and are not changed. Tuning happens in `04b`, and is not changed after the test results are seen.
# - Preprocessing is part of the pipeline and is refitted inside every CV fold. Outside CV, the pipeline starts from a `clone()` of the preprocessor saved by 03.
# - Notebook 03 and its artifacts stay unchanged. Outputs go to `outputs/regression/`, models to `Models/regression/`.

# %% [markdown] cell 2
# ## 2 · Setup: imports, seed, and the project root

# %% cell 3
from pathlib import Path
import json, time, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, cross_validate, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# rare Country/Agent levels outside the training set are mapped to the "infrequent" level on purpose
warnings.filterwarnings("ignore", message="Found unknown categories")
pd.set_option("display.width", 150, "display.max_columns", 60, "display.max_colwidth", 90)

SEED = 42

# If this notebook is NOT inside the project folder, set the project root by hand, e.g.
# PROJECT_ROOT = Path(r"D:\fall 2027\ML\City-Hotel-Booking")
PROJECT_ROOT = None


def find_root():
    if PROJECT_ROOT is not None:
        return Path(PROJECT_ROOT)
    marker = Path("data") / "processed" / "linreg" / "train_raw_features.csv"
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / marker).exists():
            return p
    raise FileNotFoundError("Could not find data/processed/linreg/train_raw_features.csv. Move this notebook into the project or set PROJECT_ROOT.")


ROOT = find_root()
LINREG_DIR = ROOT / "data" / "processed" / "linreg"
OUT_DIR = ROOT / "outputs" / "regression"
ART_DIR = ROOT / "artifacts" / "regression"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

print("project root:", ROOT)
print("results  ->", OUT_DIR.relative_to(ROOT))
print("models   ->", ART_DIR.relative_to(ROOT))

# the saved preprocessor was pickled with scikit-learn 1.9.1
import sklearn
if sklearn.__version__ != "1.9.1":
    print(f"\nWARNING: this notebook was built with scikit-learn 1.9.1, but {sklearn.__version__} is installed.")
    print("Install 1.9.1 to get identical results and no unpickling warning.")

# %% [markdown] cell 4
# ## 3 · Load the data with the dtype-safe read
#
# The categorical columns are stored as text in the CSVs. Some of them look numeric (`arrival_month`, `arrival_dow`, `Agent`), and `Agent` contains the literal string `"None"` (no agent).
#
# A plain `pd.read_csv` turns `"None"` into a missing value and reads the numeric-looking categories as numbers. The saved encoder was fitted on strings such as `"7"`, so a plain read makes the transform fail with `TypeError: '<' not supported between instances of 'str' and 'int'`.
#
# Fix: read the categorical columns as `str`, and keep the same missing-value rule as notebook 03 (`keep_default_na=False`, `na_values=[""]`).

# %% cell 5
TARGET = "ADR"
GROUP = "dup_group"
CAT = ["arrival_month", "arrival_dow", "Meal", "Country", "MarketSegment",
       "DistributionChannel", "ReservedRoomType", "DepositType", "CustomerType", "Agent"]
CAT_DTYPES = {c: str for c in CAT}

train = pd.read_csv(LINREG_DIR / "train_raw_features.csv",
                    keep_default_na=False, na_values=[""], dtype=CAT_DTYPES)
test = pd.read_csv(LINREG_DIR / "test_raw_features.csv",
                   keep_default_na=False, na_values=[""], dtype=CAT_DTYPES)

print(f"train {train.shape} | test {test.shape}")
print("test has dup_group:", GROUP in test.columns)
print(train[["arrival_month", "arrival_dow", "Agent"]].head(3).to_string())

# %% [markdown] cell 6
# ## 4 · Data and feature checks
#
# Checks before any model is fitted:
# - the feature list comes from the training file and excludes `ADR` and `dup_group`,
# - both files have the same 19 features in the same order,
# - the categorical columns are read as text,
# - no feature value is missing in either file,
# - every test row's duplicate group is absent from train.

# %% cell 7
FEATURES = [c for c in train.columns if c not in (TARGET, GROUP)]
X_train, y_train = train[FEATURES].copy(), train[TARGET].to_numpy()
groups = train[GROUP].to_numpy()
X_test, y_test = test[FEATURES].copy(), test[TARGET].to_numpy()

assert list(test.columns) == [c for c in train.columns if c != GROUP], "feature columns differ between the files"
assert len(FEATURES) == 19 and TARGET not in FEATURES and GROUP not in FEATURES
assert all(pd.api.types.is_string_dtype(X_train[c].dtype) for c in CAT)
assert all(pd.api.types.is_string_dtype(X_test[c].dtype) for c in CAT)
assert not X_train.isna().any().any() and not X_test.isna().any().any()
assert "None" in set(X_train["Agent"]), "Agent string 'None' was lost in the read step"
assert GROUP not in test.columns, "the test file must not carry the grouping column"

print("features:", len(FEATURES))
print("train rows:", len(X_train), "| unique dup groups:", len(np.unique(groups)))
print("ADR  train: min %.1f  max %.1f  mean %.2f" % (y_train.min(), y_train.max(), y_train.mean()))
print("ADR  test : min %.1f  max %.1f  mean %.2f" % (y_test.min(), y_test.max(), y_test.mean()))

# %% [markdown] cell 8
# ## 5 · Load the saved preprocessing step
#
# `preprocessor_tree.joblib` was fitted on the training split only in notebook 03. The tree profile keeps the numeric columns unchanged (no log transform, no scaling), keeps the binary flags as 0/1, and one-hot encodes the 10 categorical columns with `min_frequency=100` (`handle_unknown="infrequent_if_exist"`). It gives 139 output columns from 19 input columns.
#
# Every pipeline below starts with `clone(preprocessor_tree)`, so the encoder is fitted again on each fitting set. The saved object is never modified.

# %% cell 9
preprocessor_tree = joblib.load(LINREG_DIR / "preprocessor_tree.joblib")
_n_out = preprocessor_tree.transform(X_train.head(5)).shape[1]
assert _n_out == 139, _n_out
print("preprocessor:", type(preprocessor_tree).__name__, "| input 19 -> output", _n_out)

# %% [markdown] cell 10
# ## 6 · Baseline model: default Random Forest
#
# Protocol: 5-fold `GroupKFold` on the **train** split, groups = `dup_group`, so identical rows never sit on both sides of a fold. Metrics are on the original ADR scale. RMSE is the selection metric, so the CV scores are stored as negative values by scikit-learn and shown negated here.
#
# The baseline uses the scikit-learn defaults (`n_estimators=100`, `max_features=1.0`, no depth limit), except `n_jobs=-1` to use all cores.

# %% cell 11
SCORING = {"rmse": "neg_root_mean_squared_error",
           "mae": "neg_mean_absolute_error",
           "r2": "r2"}
CV = GroupKFold(n_splits=5)

baseline_pipe = Pipeline([
    ("prep", clone(preprocessor_tree)),
    ("model", RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)),
])

t0 = time.time()
baseline_cv = cross_validate(baseline_pipe, X_train, y_train, groups=groups, cv=CV,
                             scoring=SCORING, return_train_score=True, n_jobs=1)
baseline_seconds = time.time() - t0
print(f"baseline CV finished in {baseline_seconds/60:.1f} min")

# %% [markdown] cell 12
# ## 7 · Baseline results
#
# Each row is one fold. RMSE and MAE are shown positive (scikit-learn reports them negated).

# %% cell 13
def cv_table(cv_res, label):
    rows = []
    for i in range(len(cv_res["test_rmse"])):
        rows.append({
            "fold": i + 1,
            "train_RMSE": -cv_res["train_rmse"][i],
            "val_RMSE": -cv_res["test_rmse"][i],
            "val_MAE": -cv_res["test_mae"][i],
            "val_R2": cv_res["test_r2"][i],
        })
    rows.append({"fold": "mean",
                 "train_RMSE": -cv_res["train_rmse"].mean(),
                 "val_RMSE": -cv_res["test_rmse"].mean(),
                 "val_MAE": -cv_res["test_mae"].mean(),
                 "val_R2": cv_res["test_r2"].mean()})
    rows.append({"fold": "std",
                 "train_RMSE": cv_res["train_rmse"].std(),
                 "val_RMSE": cv_res["test_rmse"].std(),
                 "val_MAE": cv_res["test_mae"].std(),
                 "val_R2": cv_res["test_r2"].std()})
    df = pd.DataFrame(rows).set_index("fold").round(4)
    df.columns = [f"{label}_{c}" for c in df.columns]
    return df

baseline_table = cv_table(baseline_cv, "baseline")
baseline_table

# %% [markdown] cell 14
# A large gap between `train_RMSE` and `val_RMSE` is expected for an unlimited-depth forest: the trees fit the training rows almost perfectly. The validation numbers are the ones that count.
#
# The per-fold spread matters too. Some rows share identical features but carry different prices, which puts a floor under RMSE. In the training file those rows differ by only about 4 ADR on average, so this is a small floor, not the main source of error. A small fold-to-fold change is a sign of a stable protocol.
#
# These CV numbers are the reference line for the tuned model in `04b`.

# %% [markdown] cell 15
# ## 8 · Save the baseline pipeline and the CV scores
#
# Files written:
# - `Models/regression/rf_baseline_pipeline.joblib` – cloned preprocessor + default forest, fitted on the full train split
# - `Models/regression/rf_baseline_metadata.json` – CV scores and library versions
# - `outputs/regression/rf_baseline_cv.csv` – one row: mean CV scores (read by `04b`)
# - `outputs/regression/rf_baseline_cv_folds.csv` – one row per fold
#
# No file from notebook 03 is touched.

# %% cell 16
import sklearn

rf_baseline_full = clone(baseline_pipe).fit(X_train, y_train)
joblib.dump(rf_baseline_full, ART_DIR / "rf_baseline_pipeline.joblib")

baseline_summary = pd.DataFrame([{
    "model": "random_forest_baseline",
    "train_rmse": float(-baseline_cv["train_rmse"].mean()),
    "cv_rmse": float(-baseline_cv["test_rmse"].mean()),
    "cv_mae": float(-baseline_cv["test_mae"].mean()),
    "cv_r2": float(baseline_cv["test_r2"].mean()),
    "cv_rmse_std": float(baseline_cv["test_rmse"].std()),
}])
baseline_summary.to_csv(OUT_DIR / "rf_baseline_cv.csv", index=False)
baseline_table.to_csv(OUT_DIR / "rf_baseline_cv_folds.csv")

baseline_meta = baseline_summary.iloc[0].to_dict() | {
    "notebook": "src/regression/04a_random_forest_baseline.ipynb",
    "seed": SEED,
    "cv": "GroupKFold(5) on train, groups = dup_group",
    "scoring": list(SCORING),
    "params": {"n_estimators": 100, "max_features": 1.0, "max_depth": None},
    "n_features": len(FEATURES),
    "cv_seconds": round(baseline_seconds, 1),
    "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
}
(ART_DIR / "rf_baseline_metadata.json").write_text(json.dumps(baseline_meta, indent=2, default=str))

print("models :", sorted(p.name for p in ART_DIR.iterdir()))
print("outputs  :", sorted(p.name for p in OUT_DIR.iterdir()))

# %% [markdown] cell 17
# ## 9 · Load-and-predict demo
#
# The saved pipeline takes the 19 raw feature columns, exactly as they come out of the CSVs, and returns ADR in currency units. This is what a report or an API would use.

# %% cell 18
baseline_loaded = joblib.load(ART_DIR / "rf_baseline_pipeline.joblib")
sample = X_test.head(5)
print(pd.DataFrame({
    "predicted_ADR": baseline_loaded.predict(sample).round(2),
    "actual_ADR": y_test[:5],
}, index=sample.index).to_string())

# %% [markdown] cell 19
# ## 10 · Decision log and summary
#
# **What this notebook did**
# 1. Loaded the split files from notebook 03 with a dtype-safe read, so the saved encoder sees the same string categories it was fitted on.
# 2. Measured a default Random Forest with `GroupKFold(5)`: CV RMSE, MAE and R² on the train split.
# 3. Fitted the same pipeline on the full train split and saved it.
# 4. Wrote the CV scores to CSV for `04b` and the report.
#
# **Why `GroupKFold` on `dup_group`**: the data keeps duplicate rows. Grouping makes sure a booking and its copies are always in the same fold, so the validation score is not inflated by memorised duplicates.
#
#
#
# **Limits**
# - The baseline uses scikit-learn defaults (`n_estimators=100`, `max_features=1.0`, no depth limit), so it overfits the training rows. The tuned notebook `04b` tries to close that gap.
# - The test set is not used to fit, tune or select anything here. The only contact is printed ADR summary statistics and a 5-row predict demo, both for display only; the single test score is reported in `04b`.
