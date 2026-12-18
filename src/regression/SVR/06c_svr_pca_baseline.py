# Converted from 06c_svr_pca_baseline.ipynb (code cells copied as they are; markdown cells kept as comments)


# %% [markdown] cell 0
# # 06c · SVR baseline (PCA profile)
#
# Target: `ADR`. Task: regression.
# This notebook continues from notebook `03_linreg_preprocessing.ipynb` and, for the PCA profile, from `04_pca_preprocessing.ipynb`. It uses the saved files:
# - `data/processed/linreg/train_raw_features.csv` – 19 raw features + `ADR` + `dup_group`
# - `data/processed/linreg/test_raw_features.csv` – 19 raw features + `ADR` (no `dup_group`)
# - `data/processed/linreg/preprocessor_scaled_pca.joblib` – the saved SVR-profile preprocessor, fitted on train only
#
# Work here: the **baseline** SVR. The main baseline is Nystroem RBF features followed by `LinearSVR` with the target transform `sqrt(ADR)`, measured with 5-fold `GroupKFold` cross-validation on the train split, then saved for the report.
#
# The tuning, the one-time test evaluation and the final SVR pipeline are in `06d_svr_pca_tuned.ipynb`. Run this notebook first: the tuned notebook reads `outputs/regression/svr_pca_baseline_cv.csv`.

# %% [markdown] cell 1
# ## 1 · Rules
#
# - `ADR` is the target. It is never an input feature.
# - `dup_group` is used only as the CV grouping column, never as a feature.
# - The test set is **not** used to fit, tune or select a model here. This notebook prints test ADR summary statistics (§4) and predicts 5 test rows in a display demo (§14); nothing depends on those values. The single test score is computed in the tuned notebook, after the model is final.
# - Baseline hyperparameters are fixed and documented, never tuned. Tuning happens in the tuned notebook, and is not changed after the test results are seen.
# - Preprocessing is part of the pipeline and is refitted inside every CV fold. Outside CV, the pipeline starts from a `clone()` of the preprocessor saved by notebook 03 (or 04 for PCA).
# - Notebook 03, notebook 04 (if used), and their artifacts stay unchanged. Outputs go to `outputs/regression/`, pipelines and metadata to `artifacts/regression/`.
# - The target transform is `sqrt(ADR)`: `TransformedTargetRegressor` applies `np.sqrt` before fitting and `np.square` to predictions. All metrics are on the original ADR scale. `C` and `epsilon` live in sqrt-ADR units.

# %% [markdown] cell 2
# ## 2 · Setup: imports, seed, and the project root

# %% cell 3
from pathlib import Path
import json, time, warnings
import numpy as np
import pandas as pd
import joblib
import optuna
import sklearn
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.svm import LinearSVR, SVR
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error

# Rare Country/Agent levels outside the training set are mapped to the "infrequent" level on purpose.
warnings.filterwarnings("ignore", message="Found unknown categories")
pd.set_option("display.width", 160, "display.max_columns", 80, "display.max_colwidth", 100)

SEED = 42
PREFIX = "svr_pca_"
PROFILE = "PCA"
SMOKE_TEST = False   # set True only in a scratch copy for a quick run: 2,000-row subset + 100 Nystroem components
N_COMPONENTS_B1 = 100 if SMOKE_TEST else 1000

# Peak-memory observation is available on Linux/macOS; it returns None when the resource module is unavailable (Windows).
try:
    import resource

    def peak_memory_mb():
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(raw / (1024.0 * 1024.0 if raw > 10**7 else 1024.0), 1)
except ImportError:
    def peak_memory_mb():
        return None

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
FIG_DIR = OUT_DIR / "figures"
for _dir in (OUT_DIR, ART_DIR, FIG_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

print("project root:", ROOT)
print("results  ->", OUT_DIR.relative_to(ROOT))
print("models   ->", ART_DIR.relative_to(ROOT))
print("figures  ->", FIG_DIR.relative_to(ROOT))

# The saved preprocessor was pickled with scikit-learn 1.9.1; Optuna is printed for the tuned notebooks too.
print("scikit-learn", sklearn.__version__, "| optuna", optuna.__version__)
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
# - `Agent` still contains the string `"None"`,
# - the test file has no `dup_group`,
# - `ADR` is raw ADR, so `sqrt` is applied only once by the target wrapper.

# %% cell 7
FEATURES = [c for c in train.columns if c not in (TARGET, GROUP)]
X_train, y_train = train[FEATURES].copy(), train[TARGET].to_numpy()
groups = train[GROUP].to_numpy()
X_test, y_test = test[FEATURES].copy(), test[TARGET].to_numpy()

# Same checks as the Random Forest notebooks, on the full CSV files.
assert list(test.columns) == [c for c in train.columns if c != GROUP], "feature columns differ between the files"
assert len(FEATURES) == 19 and TARGET not in FEATURES and GROUP not in FEATURES
assert all(pd.api.types.is_string_dtype(X_train[c].dtype) for c in CAT)
assert all(pd.api.types.is_string_dtype(X_test[c].dtype) for c in CAT)
assert not X_train.isna().any().any() and not X_test.isna().any().any()
assert "None" in set(X_train["Agent"]), "Agent string 'None' was lost in the read step"
assert GROUP not in test.columns, "the test file must not carry the grouping column"

print("features:", len(FEATURES))
print("full train rows:", len(X_train), "| unique dup groups:", len(np.unique(groups)))

# Smoke-test only: use a deterministic 2,000-row subset of train. The real run keeps SMOKE_TEST=False.
if SMOKE_TEST:
    train = train.sample(n=min(2000, len(train)), random_state=SEED).reset_index(drop=True)
    X_train = train[FEATURES].copy()
    y_train = train[TARGET].to_numpy()
    groups = train[GROUP].to_numpy()
    print("SMOKE_TEST=True: train subset", X_train.shape, "| unique dup groups:", len(np.unique(groups)))

# The saved CSVs carry raw ADR. These guards make it impossible to wrap sqrt(ADR) twice by mistake.
assert float(y_train.mean()) > 50, "train ADR mean is too small: target looks transformed already"
assert float(y_train.max()) > 100, "train ADR max is too small: target looks transformed already"

print("ADR  train: min %.1f  max %.1f  mean %.2f" % (y_train.min(), y_train.max(), y_train.mean()))
print("ADR  test : min %.1f  max %.1f  mean %.2f" % (y_test.min(), y_test.max(), y_test.mean()))

# %% [markdown] cell 8
# ## 5 · Load the saved preprocessing step
#
# `preprocessor_scaled_pca.joblib` was fitted on the training split only in notebook `04_pca_preprocessing.ipynb`. The `scaled_pca` profile keeps the notebook-03 scaled branch and applies PCA to the six numerical features only, with One-Hot `drop=None` for the remaining categorical columns. The saved PCA step used the variance target 0.95. This notebook clones the saved artifact, overrides PCA to the integer 6 with `set_params(pca__pca__n_components=6)`, and asserts `n_components_ == 6` in every fitted fold. Six components is a pure rotation of the scaled numeric block, so no other component count is tested.
#
# Every pipeline below starts with `clone_preprocessor()`, so the encoder, scaler and PCA (when present) are fitted again on each fitting set. The loaded object is never modified.

# %% cell 9
PREPROCESSOR_NAME = "preprocessor_scaled_pca.joblib"
PREPROCESSOR_PATH = LINREG_DIR / PREPROCESSOR_NAME
if not PREPROCESSOR_PATH.exists():
    raise FileNotFoundError(
        f"Missing {PREPROCESSOR_PATH}. Run src/regression/04_pca_preprocessing.ipynb first "
        "to create data/processed/linreg/preprocessor_scaled_pca.joblib. "
        "This notebook never substitutes another preprocessor."
    )
preprocessor = joblib.load(PREPROCESSOR_PATH)

# Confirm the output width without fitting anything here.
_n_out = preprocessor.transform(X_train.head(5)).shape[1]
assert _n_out == 139, _n_out
_ohe = dict((name, trans) for name, trans, _ in preprocessor.transformers)["cat"]
assert _ohe.drop is None, _ohe.drop
_pca_loaded = preprocessor.named_transformers_["pca"].named_steps["pca"]
assert getattr(_pca_loaded, "n_components_", None) == 6, getattr(_pca_loaded, "n_components_", None)


def clone_preprocessor():
    # Clone the saved artifact, then fix PCA to the integer 6 components (a pure rotation).
    pre = clone(preprocessor)
    pre.set_params(pca__pca__n_components=6)
    return pre


# Confirm the override on a clone without fitting it.
assert clone_preprocessor().get_params()["pca__pca__n_components"] == 6
print("preprocessor:", type(preprocessor).__name__, "| input 19 -> output", _n_out)
print("OHE drop:", _ohe.drop, "| PCA n_components fixed to integer 6 on every clone; saved target was", _pca_loaded.n_components)

# %% [markdown] cell 10
# ## 6 · Baseline model design (fixed, not tuned)
#
# All models use `TransformedTargetRegressor(..., func=np.sqrt, inverse_func=np.square, check_inverse=False)`: `y` is fitted as `sqrt(ADR)` and predictions are squared back to ADR before metrics are computed. Therefore `C` and `epsilon` are in sqrt-ADR units, while every reported metric is on the original ADR scale.
#
# | model | pipeline | role |
# |---|---|---|
# | **B1 primary baseline** | `prep` -> `Nystroem(kernel="rbf", n_components=1000, gamma=0.065, random_state=42)` -> `LinearSVR(loss="squared_epsilon_insensitive", dual=False, fit_intercept=True, intercept_scaling=chosen, C=1.0, epsilon=0.0, random_state=42, max_iter=2000)` | main baseline, full train split, 5-fold `GroupKFold` |
# | **B2 linear reference** | `prep` -> `LinearSVR` with the same loss and settings, **no Nystroem** | shows what the nonlinear Nystroem approximation adds |
# | **B3 limited reference** (toggle `RUN_RBF_REFERENCE=True`) | `prep` -> standard `sklearn.svm.SVR(kernel="rbf")` with defaults `C=1.0`, `epsilon=0.1`, `gamma="scale"` | reference on a fixed group-preserving ~10,000-row subset only, **not comparable to full-data CV** |
#
# - `gamma=0.065` is the value of `gamma="scale"` on the scaled train matrix, about `0.0649`. It is fixed and documented for B1/B2; it is never tuned in the baseline notebooks.
# - B2 is **Ridge-like**, not identical to Ridge: `LinearSVR` with `epsilon=0` and `squared_epsilon_insensitive` loss is a squared-loss linear model, but liblinear also penalizes the intercept unless `intercept_scaling` is large. The intercept_scaling check accounts for this.
# - B3 runs B1, B2 and the default RBF SVR on the same subset with the same `GroupKFold(5)`. Every B3 row is labelled `reference on 10k subset, not comparable to full-data CV`.
# - Earlier pilot results (quoted here, **not recomputed**): standard RBF SVR fit times were about **0.5 s at 2,500 rows, 1.8 s at 5,000 rows, 9.2 s at 10,000 rows, and 214 s at 20,000 rows**. This notebook never runs standard RBF SVR above 10,000 rows; the runtime benchmark only measures n = 2,500, 5,000 and 10,000.
# - Per-fold tables include train and validation RMSE/MAE/R², `gap_RMSE = val_RMSE - train_RMSE`, fit time and separately measured prediction time. The `mean` and `std` rows use population standard deviation (`ddof=0`).

# %% [markdown] cell 11
# ## 7 · intercept_scaling from the Original 06a baseline
#
# The `intercept_scaling` check is run only in `06a_svr_baseline.ipynb`. This PCA notebook reads the chosen value from `artifacts/regression/svr_baseline_metadata.json` and defaults to 10 if that file is missing. No check is repeated here.

# %% cell 12
SCORING = {"rmse": "neg_root_mean_squared_error",
           "mae": "neg_mean_absolute_error",
           "r2": "r2"}
CV = GroupKFold(n_splits=5)
SPLITS = list(CV.split(X_train, y_train, groups=groups))
RUN_RBF_REFERENCE = True   # switch off to skip B3 and the runtime benchmark


def build_svr_pipeline(preprocessor_clone, n_components=1000, gamma=0.065, C=1.0,
                       epsilon=0.0, intercept_scaling=1.0, use_nystroem=True):
    # All cloned preprocessors are refitted inside the pipeline on each fitting fold.
    steps = [("prep", preprocessor_clone)]
    if use_nystroem:
        steps.append(("nystroem", Nystroem(kernel="rbf", n_components=n_components,
                                          gamma=gamma, random_state=SEED)))
    steps.append(("svr", LinearSVR(loss="squared_epsilon_insensitive", dual=False,
                                   fit_intercept=True, intercept_scaling=intercept_scaling,
                                   random_state=SEED, max_iter=2000, C=C, epsilon=epsilon)))
    return TransformedTargetRegressor(
        regressor=Pipeline(steps),
        func=np.sqrt,
        inverse_func=np.square,
        check_inverse=False,
    )


def cv_folds_with_timings(cv_res, X, y, splits):
    # Build one row per fold and time prediction separately on each validation fold.
    rows = []
    for i, (tr_idx, val_idx) in enumerate(splits):
        est = cv_res["estimator"][i]
        X_val = X.iloc[val_idx]
        t_pred = time.perf_counter()
        _ = est.predict(X_val)
        pred_s = time.perf_counter() - t_pred
        train_rmse = -float(cv_res["train_rmse"][i])
        val_rmse = -float(cv_res["test_rmse"][i])
        rows.append({
            "fold": i + 1,
            "train_RMSE": train_rmse,
            "train_MAE": -float(cv_res["train_mae"][i]),
            "train_R2": float(cv_res["train_r2"][i]),
            "val_RMSE": val_rmse,
            "val_MAE": -float(cv_res["test_mae"][i]),
            "val_R2": float(cv_res["test_r2"][i]),
            "gap_RMSE": val_rmse - train_rmse,
            "fit_time_s": float(cv_res["fit_time"][i]),
            "predict_time_s": float(pred_s),
        })
    fold_df = pd.DataFrame(rows)
    numeric_cols = [c for c in fold_df.columns if c != "fold"]
    mean_row = {"fold": "mean"}
    std_row = {"fold": "std"}
    for col in numeric_cols:
        # ddof=0 is the population standard deviation, as in the Random Forest notebooks.
        mean_row[col] = float(fold_df[col].mean())
        std_row[col] = float(fold_df[col].std(ddof=0))
    return pd.concat([fold_df, pd.DataFrame([mean_row, std_row])], ignore_index=True)


def summary_from_folds(fold_df, model_name, extra):
    mean_row = fold_df[fold_df["fold"] == "mean"].iloc[0]
    std_row = fold_df[fold_df["fold"] == "std"].iloc[0]
    row = {
        "model": model_name,
        "profile": PROFILE,
        "preprocessor": PREPROCESSOR_NAME,
        "train_rmse": float(mean_row["train_RMSE"]),
        "train_mae": float(mean_row["train_MAE"]),
        "train_r2": float(mean_row["train_R2"]),
        "cv_rmse": float(mean_row["val_RMSE"]),
        "cv_mae": float(mean_row["val_MAE"]),
        "cv_r2": float(mean_row["val_R2"]),
        "cv_rmse_std": float(std_row["val_RMSE"]),
        "cv_mae_std": float(std_row["val_MAE"]),
        "cv_r2_std": float(std_row["val_R2"]),
        "fit_time_mean_s": float(mean_row["fit_time_s"]),
        "predict_time_mean_s": float(mean_row["predict_time_s"]),
    }
    row.update(extra)
    return row


def assert_pca_fitted(pipe, label):
    # In every fitted fold the cloned PCA step must have the integer 6 components.
    fitted_pca = pipe.regressor_.named_steps["prep"].named_transformers_["pca"].named_steps["pca"]
    assert fitted_pca.n_components_ == 6, f"{label}: PCA n_components_={fitted_pca.n_components_}, expected 6"


def assert_pca_in_cv(cv_res, label):
    for i, est in enumerate(cv_res["estimator"]):
        assert_pca_fitted(est, f"{label} fold {i + 1}")
    print(f"{label}: PCA n_components_ == 6 in all {len(cv_res['estimator'])} fitted folds")


# Read the intercept_scaling chosen by 06a; default to 10 when the metadata is absent.
baseline_meta_path = ART_DIR / "svr_baseline_metadata.json"
if baseline_meta_path.exists():
    _baseline_meta = json.loads(baseline_meta_path.read_text(encoding="utf-8"))
    INTERCEPT_SCALING = int(_baseline_meta.get("intercept_scaling", 10))
    print("intercept_scaling read from 06a metadata:", INTERCEPT_SCALING)
else:
    INTERCEPT_SCALING = 10
    print("svr_baseline_metadata.json not found; using intercept_scaling=10")
intercept_check = None

# %% [markdown] cell 13
# ## 8 · B1 primary baseline: Nystroem RBF + LinearSVR
#
# B1 is fitted on the full train split with the shared `GroupKFold(5)` (no shuffle), `groups=dup_group`. The pipeline starts from `clone_preprocessor()`, so preprocessing is refitted inside every training fold. `cross_validate` uses train and validation RMSE, MAE and R², returns the fitted fold estimators, and runs with `n_jobs=1`. Prediction time is measured separately on each validation fold with its returned estimator in the next cell.

# %% cell 14
B1_PARAMS = {
    "n_components": N_COMPONENTS_B1,
    "gamma": 0.065,
    "C": 1.0,
    "epsilon": 0.0,
    "intercept_scaling": INTERCEPT_SCALING,
    "use_nystroem": True,
}
baseline_pipe = build_svr_pipeline(clone_preprocessor(), **B1_PARAMS)

t0 = time.perf_counter()
baseline_cv = cross_validate(
    baseline_pipe, X_train, y_train, groups=groups, cv=CV, scoring=SCORING,
    return_train_score=True, return_estimator=True, n_jobs=1,
)
baseline_seconds = time.perf_counter() - t0
assert_pca_in_cv(baseline_cv, "B1 primary baseline")
baseline_folds = cv_folds_with_timings(baseline_cv, X_train, y_train, SPLITS)
peak_after_b1 = peak_memory_mb()
print(f"B1 primary baseline CV finished in {baseline_seconds:.1f} s")
print("peak memory MB (observed where available):", peak_after_b1)

# %% [markdown] cell 15
# ## 9 · B1 baseline results
#
# Each fold row is one validation fold. RMSE and MAE are shown positive (scikit-learn reports them negated). The `gap_RMSE` column is validation minus train RMSE. The `mean` and `std` rows use `ddof=0`.

# %% cell 16
baseline_folds.round(4)

# %% [markdown] cell 17
# ## 10 · B2 linear reference: LinearSVR without Nystroem
#
# B2 keeps the same `prep` clone, target transform, loss, `C=1.0`, `epsilon=0.0`, `intercept_scaling`, seed and `max_iter`, but removes Nystroem. It is a **Ridge-like** squared-loss linear model, not identical to Ridge because liblinear still penalizes the intercept unless `intercept_scaling` is large. Comparing B1 with B2 shows what the nonlinear Nystroem approximation adds.

# %% cell 18
linear_pipe = build_svr_pipeline(
    clone_preprocessor(), n_components=N_COMPONENTS_B1, gamma=0.065, C=1.0,
    epsilon=0.0, intercept_scaling=INTERCEPT_SCALING, use_nystroem=False,
)

t0 = time.perf_counter()
linear_cv = cross_validate(
    linear_pipe, X_train, y_train, groups=groups, cv=CV, scoring=SCORING,
    return_train_score=True, return_estimator=True, n_jobs=1,
)
linear_seconds = time.perf_counter() - t0
assert_pca_in_cv(linear_cv, "B2 linear reference")
linear_folds = cv_folds_with_timings(linear_cv, X_train, y_train, SPLITS)
linear_summary = pd.DataFrame([summary_from_folds(
    linear_folds,
    f"{PREFIX}baseline_linear_reference",
    {"n_components": None, "gamma": None, "C": 1.0, "epsilon": 0.0,
     "intercept_scaling": INTERCEPT_SCALING,
     "description": "LinearSVR without Nystroem (Ridge-like, not identical to Ridge)"},
)])
print(f"B2 linear reference CV finished in {linear_seconds:.1f} s")
linear_summary.round(4)

# %% [markdown] cell 19
# ## 11 · B3 limited RBF reference and runtime benchmark (not full-data CV)
#
# When `RUN_RBF_REFERENCE=True`, a fixed group-preserving subset of about 10,000 train rows is sampled by taking whole `dup_group` groups in a seeded random order. The hard cap is 10,000 rows, so standard `SVR(kernel="rbf")` is never fitted on more than 10,000 rows. B1, B2 and the default RBF SVR are all evaluated on the same subset with the same `GroupKFold(5)`.
#
# **Label:** every row below is `reference on 10k subset, not comparable to full-data CV`.
#
# A small fit-time scaling benchmark fits standard RBF SVR at n = 2,500, 5,000 and 10,000. The earlier pilot numbers (0.5, 1.8, 9.2 and 214 s at 2.5k, 5k, 10k and 20k rows) are labelled pilot results only and are not recomputed here.

# %% cell 20
reference_rows = []
rbf_reference_table = pd.DataFrame()
runtime_benchmark = pd.DataFrame()

if RUN_RBF_REFERENCE:
    def sample_group_subset(X, y, g, target_rows=10000, seed=SEED):
        # Sample whole duplicate groups with a seeded rng until the target is reached,
        # then keep the subset at or below the hard 10,000-row cap.
        rng = np.random.default_rng(seed)
        unique_groups = np.unique(g)
        order = rng.permutation(unique_groups)
        group_sizes = {grp: int(np.sum(g == grp)) for grp in unique_groups}
        chosen = []
        n_rows = 0
        for grp in order:
            chosen.append(grp)
            n_rows += group_sizes[grp]
            if n_rows >= target_rows:
                break
        if n_rows > target_rows:
            last = chosen.pop()
            n_rows -= group_sizes[last]
            chosen_set = set(chosen)
            for grp in order:
                if grp in chosen_set:
                    continue
                if n_rows + group_sizes[grp] <= target_rows:
                    chosen.append(grp)
                    chosen_set.add(grp)
                    n_rows += group_sizes[grp]
                    if n_rows == target_rows:
                        break
        mask = np.isin(g, chosen)
        return X.iloc[mask].reset_index(drop=True), y[mask], g[mask], int(mask.sum()), len(chosen)

    X_ref, y_ref, g_ref, n_ref, n_groups_ref = sample_group_subset(
        X_train, y_train, groups, target_rows=10000, seed=SEED,
    )
    print("reference subset:", n_ref, "rows |", n_groups_ref, "duplicate groups | reference on 10k subset, not comparable to full-data CV")
    ref_cv = GroupKFold(n_splits=5)

    reference_specs = [
        ("B1: Nystroem(1000) + LinearSVR", build_svr_pipeline(
            clone_preprocessor(), n_components=N_COMPONENTS_B1, gamma=0.065, C=1.0,
            epsilon=0.0, intercept_scaling=INTERCEPT_SCALING, use_nystroem=True)),
        ("B2: LinearSVR without Nystroem", build_svr_pipeline(
            clone_preprocessor(), n_components=N_COMPONENTS_B1, gamma=0.065, C=1.0,
            epsilon=0.0, intercept_scaling=INTERCEPT_SCALING, use_nystroem=False)),
        ("B3: sklearn SVR(kernel='rbf') defaults", TransformedTargetRegressor(
            regressor=Pipeline([
                ("prep", clone_preprocessor()),
                ("svr", SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")),
            ]), func=np.sqrt, inverse_func=np.square, check_inverse=False)),
    ]
    for label, ref_pipe in reference_specs:
        r = cross_validate(
            ref_pipe, X_ref, y_ref, groups=g_ref, cv=ref_cv, scoring=SCORING,
            return_train_score=True, return_estimator=True, n_jobs=1,
        )
        for est in r["estimator"]:
            assert_pca_fitted(est, label)
        reference_rows.append({
            "reference": "reference on 10k subset, not comparable to full-data CV",
            "model": label,
            "n_rows": int(n_ref),
            "n_groups": int(n_groups_ref),
            "train_RMSE": float(-np.mean(r["train_rmse"])),
            "val_RMSE": float(-np.mean(r["test_rmse"])),
            "val_RMSE_std": float(np.std(-np.asarray(r["test_rmse"]), ddof=0)),
            "val_MAE": float(-np.mean(r["test_mae"])),
            "val_R2": float(np.mean(r["test_r2"])),
            "fit_time_mean_s": float(np.mean(r["fit_time"])),
        })
    rbf_reference_table = pd.DataFrame(reference_rows)
    rbf_reference_table.to_csv(OUT_DIR / f"{PREFIX}baseline_rbf_reference_10k.csv", index=False)

    # Fit-time scaling benchmark for standard RBF SVR. Never run above 10,000 rows.
    if SMOKE_TEST:
        benchmark_sizes = [500, 1000, min(2000, len(X_train))]
    else:
        benchmark_sizes = [2500, 5000, 10000]
    benchmark_rows = []
    for n_bench in benchmark_sizes:
        if n_bench > 10000 or n_bench > len(X_train):
            continue
        X_bench = X_train.iloc[:n_bench]
        y_bench = y_train[:n_bench]
        bench_pipe = TransformedTargetRegressor(
            regressor=Pipeline([
                ("prep", clone_preprocessor()),
                ("svr", SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")),
            ]), func=np.sqrt, inverse_func=np.square, check_inverse=False,
        )
        t_bench = time.perf_counter()
        bench_pipe.fit(X_bench, y_bench)
        fit_s = time.perf_counter() - t_bench
        benchmark_rows.append({
            "n_rows": int(n_bench), "fit_time_s": float(fit_s),
            "C": 1.0, "epsilon": 0.1, "gamma": "scale",
            "model": "sklearn SVR(kernel='rbf') defaults",
        })
        print(f"runtime benchmark n={n_bench}: fit {fit_s:.2f} s")
    runtime_benchmark = pd.DataFrame(benchmark_rows)
    runtime_benchmark.to_csv(OUT_DIR / f"{PREFIX}runtime_benchmark.csv", index=False)

    print(rbf_reference_table.round(4).to_string(index=False))
else:
    print("RUN_RBF_REFERENCE=False: skipped B3 limited reference and runtime benchmark.")

# %% [markdown] cell 21
# ## 12 · Baseline figures
#
# The only baseline figure is the standard-RBF runtime-scaling plot from the benchmark (`svr_pca_runtime_scaling.png`). This PCA notebook also plots the scree and cumulative explained variance of the fitted PCA step from the saved `scaled_pca` artifact (`svr_pca_fig_pca_explained_variance.png`).

# %% cell 22
import matplotlib.pyplot as plt

# ---- Runtime-scaling plot: standard RBF SVR fit time against n ----------------
if RUN_RBF_REFERENCE and len(runtime_benchmark) > 0:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(runtime_benchmark["n_rows"], runtime_benchmark["fit_time_s"],
            "o-", color="#1f77b4", label="standard RBF SVR fit")
    for _, row in runtime_benchmark.iterrows():
        ax.annotate(f"{row['fit_time_s']:.2f}s", (row["n_rows"], row["fit_time_s"]),
                    textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xlabel("training rows (n)")
    ax.set_ylabel("fit time (s)")
    ax.set_title("Standard sklearn SVR (RBF): fit-time scaling")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{PREFIX}runtime_scaling.png", dpi=150, bbox_inches="tight")
    plt.show()
else:
    print("No runtime benchmark available to plot.")

# ---- PCA explained variance from the saved fitted artifact -------------------
# The saved scaled_pca artifact was fitted on the train split only; nothing is refitted here.
pca_step = preprocessor.named_transformers_["pca"].named_steps["pca"]
evr = np.asarray(pca_step.explained_variance_ratio_, dtype=float)
cumev = np.cumsum(evr)
components = [f"pca{i}" for i in range(len(evr))]

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(components, evr, color="#4c72b0", alpha=0.85, label="individual explained variance")
ax.plot(components, cumev, "o-", color="#c44e52", label="cumulative explained variance")
for thr in (0.90, 0.95, 0.99):
    ax.axhline(thr, color="grey", linestyle=":", linewidth=1)
ax.set_ylim(0, 1.05)
ax.set_xlabel("PCA component (6 numerical features)")
ax.set_ylabel("share of variance")
ax.set_title("Saved scaled_pca preprocessor: PCA explained variance")
ax.grid(axis="y", alpha=0.25)
ax.legend(fontsize=8, loc="center right")
fig.tight_layout()
fig.savefig(FIG_DIR / f"{PREFIX}fig_pca_explained_variance.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown] cell 23
# ## 13 · Save the baseline pipeline, CV tables and metadata
#
# Files written:
# - `artifacts/regression/svr_pca_baseline_pipeline.joblib` – B1 cloned preprocessor + Nystroem + LinearSVR, fitted on the full train split
# - `artifacts/regression/svr_pca_baseline_metadata.json` – CV scores, parameters, target transform, preprocessor name, intercept_scaling, seed, CV text, timings, peak memory (where measurable), library versions
# - `outputs/regression/svr_pca_baseline_cv.csv` – one row: mean CV scores of B1 (read by the tuned notebook)
# - `outputs/regression/svr_pca_baseline_cv_folds.csv` – per-fold B1 table with mean and std (`ddof=0`)
# - `outputs/regression/svr_pca_baseline_linear_reference_cv.csv` – one row: B2 linear reference
# - `outputs/regression/svr_pca_baseline_rbf_reference_10k.csv` – B1/B2/B3 on the limited subset (`reference on 10k subset, not comparable to full-data CV`)
# - `outputs/regression/svr_pca_runtime_benchmark.csv` – standard RBF SVR fit time at n = 2,500 / 5,000 / 10,000
#
# No file from notebook 03 or 04 is touched.

# %% cell 24
# Fit B1 on the full train split and save it. The preprocessor is cloned and refitted here.
baseline_full = clone(baseline_pipe).fit(X_train, y_train)
assert_pca_fitted(baseline_full, "B1 full-train pipeline")
joblib.dump(baseline_full, ART_DIR / f"{PREFIX}baseline_pipeline.joblib")

# One-row primary baseline summary with the core columns used by the tuned notebook.
baseline_summary = pd.DataFrame([summary_from_folds(
    baseline_folds,
    f"{PREFIX}baseline",
    {"n_components": N_COMPONENTS_B1, "gamma": 0.065, "C": 1.0, "epsilon": 0.0,
     "intercept_scaling": INTERCEPT_SCALING},
)])
baseline_summary.to_csv(OUT_DIR / f"{PREFIX}baseline_cv.csv", index=False)
baseline_folds.to_csv(OUT_DIR / f"{PREFIX}baseline_cv_folds.csv", index=False)
linear_summary.to_csv(OUT_DIR / f"{PREFIX}baseline_linear_reference_cv.csv", index=False)

_summary_row = baseline_summary.iloc[0]
intercept_check_records = intercept_check.to_dict(orient="records") if intercept_check is not None else None
baseline_meta = {
    "notebook": "src/regression/Models/06c_svr_pca_baseline",
    "preprocessor": PREPROCESSOR_NAME,
    "profile": PROFILE,
    "pca_components": 6 if PROFILE == "PCA" else None,
    "target": TARGET,
    "target_transform": {
        "func": "np.sqrt",
        "inverse_func": "np.square",
        "check_inverse": False,
        "units_note": "C and epsilon are in sqrt-ADR units; all metrics are on the original ADR scale via inverse_func",
    },
    "seed": SEED,
    "cv": "GroupKFold(5) on train, groups = dup_group (no shuffle)",
    "scoring": list(SCORING),
    "intercept_scaling": int(INTERCEPT_SCALING),
    "intercept_scaling_check": intercept_check_records,
    "primary_baseline_params": {
        "n_components": N_COMPONENTS_B1,
        "gamma": 0.065,
        "gamma_note": "gamma=0.065 is the gamma='scale' value on the scaled train matrix (about 0.0649)",
        "C": 1.0,
        "epsilon": 0.0,
        "loss": "squared_epsilon_insensitive",
        "dual": False,
        "fit_intercept": True,
        "intercept_scaling": int(INTERCEPT_SCALING),
        "max_iter": 2000,
        "use_nystroem": True,
    },
    "cv_scores": {
        "train_rmse": float(_summary_row["train_rmse"]),
        "train_mae": float(_summary_row["train_mae"]),
        "train_r2": float(_summary_row["train_r2"]),
        "cv_rmse": float(_summary_row["cv_rmse"]),
        "cv_mae": float(_summary_row["cv_mae"]),
        "cv_r2": float(_summary_row["cv_r2"]),
        "cv_rmse_std": float(_summary_row["cv_rmse_std"]),
        "cv_mae_std": float(_summary_row["cv_mae_std"]),
        "cv_r2_std": float(_summary_row["cv_r2_std"]),
        "fit_time_mean_s": float(_summary_row["fit_time_mean_s"]),
        "predict_time_mean_s": float(_summary_row["predict_time_mean_s"]),
    },
    "linear_reference": {
        "cv_rmse": float(linear_summary.iloc[0]["cv_rmse"]),
        "cv_mae": float(linear_summary.iloc[0]["cv_mae"]),
        "cv_r2": float(linear_summary.iloc[0]["cv_r2"]),
        "note": "LinearSVR with epsilon=0 and squared_epsilon_insensitive loss, no Nystroem; Ridge-like, not identical to Ridge",
    },
    "reference_rbf_10k": {
        "run": bool(RUN_RBF_REFERENCE),
        "path": f"outputs/regression/{PREFIX}baseline_rbf_reference_10k.csv" if RUN_RBF_REFERENCE else None,
        "label": "reference on 10k subset, not comparable to full-data CV",
    },
    "runtime_benchmark_path": f"outputs/regression/{PREFIX}runtime_benchmark.csv" if RUN_RBF_REFERENCE else None,
    "timings": {
        "b1_cv_seconds": round(float(baseline_seconds), 2),
        "b2_cv_seconds": round(float(linear_seconds), 2),
    },
    "peak_memory_mb_after_b1": peak_after_b1,
    "library_versions": {
        "scikit-learn": sklearn.__version__,
        "optuna": optuna.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    },
    "smoke_test": bool(SMOKE_TEST),
}
(ART_DIR / f"{PREFIX}baseline_metadata.json").write_text(
    json.dumps(baseline_meta, indent=2, default=str), encoding="utf-8"
)

print("artifacts:", sorted(p.name for p in ART_DIR.glob(f"{PREFIX}*")))
print("outputs  :", sorted(p.name for p in OUT_DIR.glob(f"{PREFIX}*")))

# %% [markdown] cell 25
# ## 14 · Load-and-predict demo
#
# The saved B1 pipeline takes the 19 raw feature columns, exactly as they come out of the CSVs, and returns ADR on the original scale. This is what a report or an API would use; the 5 rows are for display only and are not a test score.

# %% cell 26
baseline_loaded = joblib.load(ART_DIR / "svr_pca_baseline_pipeline.joblib")
sample = X_test.head(5)
print(pd.DataFrame({
    "predicted_ADR": baseline_loaded.predict(sample).round(2),
    "actual_ADR": y_test[:5],
}, index=sample.index).to_string())

# %% [markdown] cell 27
# ## 15 · Decision log and summary
#
# **What this notebook did**
# 1. Loaded the split files from notebook 03 with the dtype-safe read, so the saved encoder sees the same string categories it was fitted on.
# 2. Loaded `preprocessor_scaled_pca.joblib` and checked 139 output columns and One-Hot `drop=None`.
# 3. Measured fixed baselines with `GroupKFold(5)` on the train split: B1 (Nystroem RBF + LinearSVR) on full train, B2 (LinearSVR without Nystroem) on full train, and B3 (standard RBF SVR defaults) on a group-preserving ~10k subset only, labelled `reference on 10k subset, not comparable to full-data CV`.
# 4. Benchmarked standard RBF SVR fit time at n = 2,500, 5,000 and 10,000 only, and plotted fit time against n.
# 5. Fitted B1 on the full train split and saved the pipeline, metadata and CV tables for the tuned notebook.
#
# **Why `GroupKFold` on `dup_group`**: the data keeps duplicate rows. Grouping makes sure a booking and its copies are always in the same fold, so the validation score is not inflated by memorised duplicates.
#
# **Why `sqrt(ADR)`**: the target transform comes from notebook 03. `TransformedTargetRegressor` fits on `sqrt(ADR)` and maps predictions back with `np.square`; `C` and `epsilon` are therefore in sqrt-ADR units. The raw-ADR assertions before wrapping prevent applying `sqrt` twice.
#
# **Fixed baseline choices (06a)**: On the PCA profile (06c), `intercept_scaling` is read from `svr_baseline_metadata.json` (default 10), the saved `preprocessor_scaled_pca.joblib` is never replaced, and its cloned PCA step is fixed to the integer 6 components and checked in every fold. B1 uses `gamma=0.065` (the `gamma="scale"` value on the scaled train matrix, about 0.0649), `C=1.0`, `epsilon=0.0` and 1,000 Nystroem components. Nothing is tuned here.
#
# **Limits**
# - B3 is a limited reference on about 10,000 rows and is not comparable to full-data CV; standard RBF SVR is not fitted above 10,000 rows.
# - The test set is not used to fit, tune or select anything here. The only contact is printed ADR summary statistics and a 5-row predict demo, both for display only; the single test score is reported in the tuned notebook.
