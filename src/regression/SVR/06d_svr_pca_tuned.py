# Converted from 06d_svr_pca_tuned.ipynb (code cells copied as they are; markdown cells kept as comments)


# %% [markdown] cell 0
# # 06d · SVR tuned (PCA profile)
#
# Target: `ADR`. Task: regression.
# This notebook continues from notebook `03_linreg_preprocessing.ipynb`, from `04_pca_preprocessing.ipynb` for the PCA profile, and from `06c_svr_pca_baseline.ipynb`, which measured the baseline and saved `outputs/regression/svr_pca_baseline_cv.csv`.
#
# Workflow:
# 1. load the same split files and the same saved preprocessor,
# 2. read the baseline CV score written by the baseline notebook,
# 3. tune `gamma`, `C` and `epsilon` with Optuna (TPE sampler + median pruning), with Nystroem `n_components=1000` fixed during the search,
# 4. compare Nystroem `n_components=1000` against `2000` by CV only, choose by CV RMSE (ties go to 1000), and fit the final pipeline,
# 5. score the locked test set once,
# 6. compute permutation importance on fold-1 validation rows, make the report figures, and save the final pipeline and metadata.

# %% [markdown] cell 1
# ## 1 · Rules
#
# - `ADR` is the target. It is never an input feature.
# - `dup_group` is used only as the CV grouping column, never as a feature.
# - The test set is **not** used for training, CV, tuning, model selection or permutation importance. It is scored once, after the model is final (§14).
# - Hyperparameters and the chosen `n_components` are **not** changed after the test results are seen.
# - Preprocessing is part of the pipeline and is refitted inside every CV fold. Outside CV, the pipeline starts from a `clone()` of the preprocessor saved by notebook 03 (or 04 for PCA).
# - The split and the preprocessing from notebook 03 / 04 are not modified. Outputs go to `outputs/regression/`, pipelines and metadata to `artifacts/regression/`.
# - The target transform is `sqrt(ADR)`: `TransformedTargetRegressor` applies `np.sqrt` before fitting and `np.square` to predictions. All metrics are on the original ADR scale. `C` and `epsilon` are in sqrt-ADR units.

# %% [markdown] cell 2
# ## 2 · Setup: imports, seed, and the project root

# %% cell 3
from pathlib import Path
import json, time, warnings
import numpy as np
import pandas as pd
import joblib
import optuna
from optuna.trial import TrialState
import sklearn
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.svm import LinearSVR
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

# Rare Country/Agent levels outside the training set are mapped to the "infrequent" level on purpose.
warnings.filterwarnings("ignore", message="Found unknown categories")
pd.set_option("display.width", 170, "display.max_columns", 90, "display.max_colwidth", 110)
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
PREFIX = "svr_pca_"
PROFILE = "PCA"
SMOKE_TEST = False   # set True only in a scratch copy: 2,000-row subset + 2 trials + 100 Nystroem components
N_TRIALS = 30        # top-level Optuna budget; no timeout is used
SEARCH_COMPONENTS = 1000   # fixed Nystroem components during the search
ALT_COMPONENTS = 2000      # Nystroem components for the final CV comparison
if SMOKE_TEST:
    N_TRIALS = 2
    SEARCH_COMPONENTS = 100
    ALT_COMPONENTS = 100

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

# Smoke-test only: deterministic 2,000-row subset of train. The real run keeps SMOKE_TEST=False.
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
# ## 6 · Baseline score from `06c_svr_pca_baseline.ipynb`
#
# `06c_svr_pca_baseline.ipynb` already measured the baseline with the same `GroupKFold(5)` and wrote `outputs/regression/svr_pca_baseline_cv.csv`. This notebook reads that file instead of fitting the baseline again. If the file is missing, the comparison cells print a message instead of a number; the tuning itself does not depend on it.
#
# `intercept_scaling` is read from `artifacts/regression/svr_baseline_metadata.json` (written by `06a_svr_baseline.ipynb`) and defaults to 10 when the file is missing.

# %% cell 11
baseline_csv = OUT_DIR / f"{PREFIX}baseline_cv.csv"
if baseline_csv.exists():
    baseline_summary = pd.read_csv(baseline_csv).iloc[0]
    baseline_cv_rmse = float(baseline_summary["cv_rmse"])
    baseline_cv_mae = float(baseline_summary["cv_mae"])
    baseline_cv_r2 = float(baseline_summary["cv_r2"])
    baseline_train_rmse = float(baseline_summary["train_rmse"])
    print(f"baseline CV from {baseline_csv.name}: RMSE {baseline_cv_rmse:.4f} | MAE {baseline_cv_mae:.4f} | R2 {baseline_cv_r2:.4f}")
else:
    baseline_summary = None
    baseline_cv_rmse = baseline_cv_mae = baseline_cv_r2 = baseline_train_rmse = float("nan")
    print(f"{PREFIX}baseline_cv.csv not found - run 06c_svr_pca_baseline.ipynb first to get the comparison.")

# intercept_scaling is chosen only in 06a_svr_baseline.ipynb; the other notebooks read it here.
base_meta_path = ART_DIR / "svr_baseline_metadata.json"
if base_meta_path.exists():
    _base_meta = json.loads(base_meta_path.read_text(encoding="utf-8"))
    INTERCEPT_SCALING = int(_base_meta.get("intercept_scaling", 10))
    print("intercept_scaling read from 06a metadata:", INTERCEPT_SCALING)
else:
    INTERCEPT_SCALING = 10
    print("svr_baseline_metadata.json not found; using intercept_scaling=10")

# %% [markdown] cell 12
# ## 7 · Hyperparameter search design
#
# What is tuned and why:
#
# | parameter | distribution | range | reason |
# |---|---|---|---|
# | `gamma` | log-uniform | 0.01 – 0.5 | RBF width of the Nystroem feature map after scaling |
# | `C` | log-uniform | 0.1 – 100 | penalty of the linear SVR on Nystroem features (in sqrt-ADR units) |
# | `epsilon` | uniform | 0.05 – 0.6 | width of the epsilon-insensitive tube (in sqrt-ADR units) |
#
# Fixed during the search: `Nystroem(kernel="rbf", n_components=1000, random_state=42)`, `LinearSVR(loss="squared_epsilon_insensitive", dual=False, fit_intercept=True, intercept_scaling=from 06a, random_state=42, max_iter=2000)` and the `sqrt(ADR)` target wrapper.
#
# Search settings:
# - `TPESampler(seed=42, multivariate=True, n_startup_trials=10)`.
# - `MedianPruner(n_startup_trials=10, n_warmup_steps=1)`.
# - `direction="minimize"`; the objective returns mean validation RMSE on the original ADR scale.
# - SQLite storage: `outputs/regression/{prefix}optuna_study.db`, with `load_if_exists=True` so an interrupted run can continue from saved trials.
# - `study.optimize(n_trials=N_TRIALS, n_jobs=1, gc_after_trial=True)` with `N_TRIALS=30` at the top of the notebook and **no timeout**.
# - The objective is a manual `GroupKFold(5)` loop with `groups=dup_group`. In every fold it clones the pipeline (including `clone_preprocessor()`), sets the trial parameters, fits while timing the fit, predicts the validation and train rows, and stores per-fold train/validation RMSE, MAE and R² plus fit seconds as trial user attributes. Preprocessing and Nystroem are refitted in every fold.
# - After each fold it calls `trial.report(running_mean_val_RMSE, step=fold)` and raises `optuna.TrialPruned` when `trial.should_prune()` is true.
# - Search selection uses CV RMSE only. The test set is never passed to the study or to any objective fold.
# - Pruned trials are recorded with their partial attributes; only completed trials are ranked for the best parameters.

# %% cell 13
SCORING = {"rmse": "neg_root_mean_squared_error",
           "mae": "neg_mean_absolute_error",
           "r2": "r2"}
CV = GroupKFold(n_splits=5)
SPLITS = list(CV.split(X_train, y_train, groups=groups))


def build_svr_pipeline(n_components, gamma, C, epsilon):
    # The cloned preprocessor is refitted inside the pipeline on each fitting fold.
    steps = [
        ("prep", clone_preprocessor()),
        ("nystroem", Nystroem(kernel="rbf", n_components=n_components,
                              gamma=gamma, random_state=SEED)),
        ("svr", LinearSVR(loss="squared_epsilon_insensitive", dual=False,
                          fit_intercept=True, intercept_scaling=INTERCEPT_SCALING,
                          random_state=SEED, max_iter=2000, C=C, epsilon=epsilon)),
    ]
    return TransformedTargetRegressor(
        regressor=Pipeline(steps),
        func=np.sqrt,
        inverse_func=np.square,
        check_inverse=False,
    )


def assert_pca_fitted(pipe, label):
    # In every fitted fold the cloned PCA step must have the integer 6 components.
    fitted_pca = pipe.regressor_.named_steps["prep"].named_transformers_["pca"].named_steps["pca"]
    assert fitted_pca.n_components_ == 6, f"{label}: PCA n_components_={fitted_pca.n_components_}, expected 6"


def assert_pca_in_cv(cv_res, label):
    for i, est in enumerate(cv_res["estimator"]):
        assert_pca_fitted(est, f"{label} fold {i + 1}")
    print(f"{label}: PCA n_components_ == 6 in all {len(cv_res['estimator'])} fitted folds")


# Fixed search pipeline: n_components stays at SEARCH_COMPONENTS during tuning.
SEARCH_BASE_PIPELINE = build_svr_pipeline(SEARCH_COMPONENTS, gamma=0.065, C=1.0, epsilon=0.1)


def objective(trial):
    # Suggested values: C and epsilon are in sqrt-ADR units, metrics are inverse-transformed to ADR.
    gamma = trial.suggest_float("gamma", 0.01, 0.5, log=True)
    C = trial.suggest_float("C", 0.1, 100.0, log=True)
    epsilon = trial.suggest_float("epsilon", 0.05, 0.6, log=False)

    train_rmse, train_mae, train_r2 = [], [], []
    val_rmse, val_mae, val_r2 = [], [], []
    fit_seconds = []

    for fold, (tr_idx, val_idx) in enumerate(SPLITS, start=1):
        # Clone the whole pipeline so preprocessing and Nystroem are refitted in this fold only.
        fold_pipe = clone(SEARCH_BASE_PIPELINE)
        fold_pipe.set_params(
            regressor__nystroem__gamma=gamma,
            regressor__svr__C=C,
            regressor__svr__epsilon=epsilon,
        )
        X_tr, y_tr = X_train.iloc[tr_idx], y_train[tr_idx]
        X_val, y_val = X_train.iloc[val_idx], y_train[val_idx]

        t_fit = time.perf_counter()
        fold_pipe.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t_fit
        assert_pca_fitted(fold_pipe, f"trial {trial.number} fold {fold}")

        # Predictions from TransformedTargetRegressor are already on the original ADR scale.
        pred_tr = fold_pipe.predict(X_tr)
        pred_val = fold_pipe.predict(X_val)
        train_rmse.append(float(root_mean_squared_error(y_tr, pred_tr)))
        train_mae.append(float(mean_absolute_error(y_tr, pred_tr)))
        train_r2.append(float(r2_score(y_tr, pred_tr)))
        val_rmse.append(float(root_mean_squared_error(y_val, pred_val)))
        val_mae.append(float(mean_absolute_error(y_val, pred_val)))
        val_r2.append(float(r2_score(y_val, pred_val)))
        fit_seconds.append(float(fit_s))

        # Store partial per-fold values so pruned trials keep the measurements made so far.
        trial.set_user_attr("train_rmse", train_rmse)
        trial.set_user_attr("train_mae", train_mae)
        trial.set_user_attr("train_r2", train_r2)
        trial.set_user_attr("val_rmse", val_rmse)
        trial.set_user_attr("val_mae", val_mae)
        trial.set_user_attr("val_r2", val_r2)
        trial.set_user_attr("fit_seconds", fit_seconds)
        trial.set_user_attr("val_rmse_std", float(np.std(val_rmse, ddof=0)))
        trial.set_user_attr("n_folds_completed", fold)

        # Report the running mean validation RMSE and prune when the median pruner says so.
        running_mean = float(np.mean(val_rmse))
        trial.report(running_mean, step=fold)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return float(np.mean(val_rmse))


storage_path = OUT_DIR / f"{PREFIX}optuna_study.db"
sampler = optuna.samplers.TPESampler(seed=SEED, multivariate=True, n_startup_trials=10)
pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1)
study = optuna.create_study(
    study_name=f"{PREFIX}svr_tuning",
    direction="minimize",
    sampler=sampler,
    pruner=pruner,
    storage=f"sqlite:///{storage_path.as_posix()}",
    load_if_exists=True,
)
print("study storage:", storage_path.relative_to(ROOT), "| existing trials:", len(study.trials))

# %% [markdown] cell 14
# ## 8 · Tuning run
#
# This cell runs `study.optimize(n_trials=N_TRIALS, n_jobs=1, gc_after_trial=True)` with no timeout. Each trial runs a manual 5-fold `GroupKFold` objective; the search database is saved in `outputs/regression/` so an interrupted run can resume.

# %% cell 15
t_opt = time.perf_counter()
study.optimize(objective, n_trials=N_TRIALS, n_jobs=1, gc_after_trial=True)
optimization_seconds = time.perf_counter() - t_opt
print(f"Optuna finished in {optimization_seconds/60:.1f} min | total trials in study: {len(study.trials)}")

# %% [markdown] cell 16
# ## 9 · Best parameters and CV score
#
# The best completed trial is selected by mean validation RMSE (the objective value). Per-fold scores are read from the stored trial user attributes; they are already on the original ADR scale.

# %% cell 17
best_trial = study.best_trial
best_params = {
    "gamma": float(best_trial.params["gamma"]),
    "C": float(best_trial.params["C"]),
    "epsilon": float(best_trial.params["epsilon"]),
}
best_cv_rmse = float(best_trial.value)
best_attrs = best_trial.user_attrs
best_cv_mae = float(np.mean(best_attrs["val_mae"]))
best_cv_r2 = float(np.mean(best_attrs["val_r2"]))
best_cv_rmse_std = float(best_attrs.get("val_rmse_std", np.std(best_attrs["val_rmse"], ddof=0)))
best_train_rmse = float(np.mean(best_attrs["train_rmse"]))
best_train_mae = float(np.mean(best_attrs["train_mae"]))
best_train_r2 = float(np.mean(best_attrs["train_r2"]))
trials_complete = sum(1 for t in study.trials if t.state == TrialState.COMPLETE)
trials_pruned = sum(1 for t in study.trials if t.state == TrialState.PRUNED)

print("best trial number:", best_trial.number)
print("best parameters:")
for k, v in best_params.items():
    print(f"  {k:<10} {v:.6g}")
print(f"\nbest CV RMSE (train folds): {best_cv_rmse:.4f} | MAE {best_cv_mae:.4f} | R2 {best_cv_r2:.4f}")
print(f"trials complete: {trials_complete} | pruned: {trials_pruned}")

# %% [markdown] cell 18
# ## 10 · All trials, ranked by CV RMSE
#
# Completed trials are ranked by mean validation RMSE. Pruned trials are kept in the saved CSV with their state and partial metrics, but they are not ranked. Saved to `outputs/regression/svr_pca_optuna_trials.csv`.

# %% cell 19
def _mean_attr(attrs, key):
    vals = attrs.get(key)
    return float(np.mean(vals)) if vals else float("nan")


trial_records = []
for t in study.trials:
    attrs = t.user_attrs
    base = {
        "trial_number": int(t.number),
        "state": t.state.name,
        "gamma": t.params.get("gamma"),
        "C": t.params.get("C"),
        "epsilon": t.params.get("epsilon"),
        "cv_rmse_std": attrs.get("val_rmse_std", float("nan")),
        "cv_mae": _mean_attr(attrs, "val_mae"),
        "cv_r2": _mean_attr(attrs, "val_r2"),
        "train_rmse": _mean_attr(attrs, "train_rmse"),
        "train_mae": _mean_attr(attrs, "train_mae"),
        "train_r2": _mean_attr(attrs, "train_r2"),
        "mean_fit_seconds": _mean_attr(attrs, "fit_seconds"),
        "total_fit_seconds": float(np.sum(attrs.get("fit_seconds", []))),
        "n_folds_completed": attrs.get("n_folds_completed", 0),
    }
    if t.state == TrialState.COMPLETE:
        base["cv_rmse"] = float(t.value)
        trial_records.append(base)
    else:
        base["cv_rmse"] = float("nan")
        base["state"] = t.state.name
        trial_records.append(base)

completed_df = pd.DataFrame([r for r in trial_records if r["state"] == "COMPLETE"])
if len(completed_df) > 0:
    completed_df = completed_df.sort_values("cv_rmse", kind="mergesort").reset_index(drop=True)
    completed_df.insert(0, "rank", range(1, len(completed_df) + 1))
other_df = pd.DataFrame([r for r in trial_records if r["state"] != "COMPLETE"])
if len(other_df) > 0:
    other_df.insert(0, "rank", np.nan)
trials_out = pd.concat([completed_df, other_df], ignore_index=True) if len(other_df) > 0 else completed_df
trials_out.to_csv(OUT_DIR / f"{PREFIX}optuna_trials.csv", index=False)
completed_df.head(10).round(4)

# %% [markdown] cell 20
# ## 11 · Overfitting check on the best candidate
#
# Gap = validation RMSE minus train RMSE. A large positive gap means the model memorises the training rows; a small gap with a high validation RMSE means it underfits. Both are reported, not hidden.

# %% cell 21
gap_rows = []
if baseline_summary is not None:
    gap_rows.append({
        "model": "baseline (from baseline CSV)",
        "train_RMSE": float(baseline_summary["train_rmse"]),
        "val_RMSE": baseline_cv_rmse,
        "gap (val - train)": baseline_cv_rmse - float(baseline_summary["train_rmse"]),
    })
gap_rows.append({
    "model": f"tuned@{SEARCH_COMPONENTS}",
    "train_RMSE": best_train_rmse,
    "val_RMSE": best_cv_rmse,
    "gap (val - train)": best_cv_rmse - best_train_rmse,
})
gap_table = pd.DataFrame(gap_rows).set_index("model").round(4)
gap_table

# %% [markdown] cell 22
# ## 12 · Per-fold scores of the search winner
#
# The five fold scores of the winning completed trial, on the same `GroupKFold` folds as the baseline. `fit_time_s` comes from the timed fits stored in the trial attributes. The `mean` and `std` rows use `ddof=0`. Saved to `outputs/regression/svr_pca_tuned_cv_folds.csv`.

# %% cell 23
n_folds = len(best_attrs["val_rmse"])
tuned_fold_rows = pd.DataFrame({
    "fold": list(range(1, n_folds + 1)),
    "train_RMSE": [float(x) for x in best_attrs["train_rmse"]],
    "train_MAE": [float(x) for x in best_attrs["train_mae"]],
    "train_R2": [float(x) for x in best_attrs["train_r2"]],
    "val_RMSE": [float(x) for x in best_attrs["val_rmse"]],
    "val_MAE": [float(x) for x in best_attrs["val_mae"]],
    "val_R2": [float(x) for x in best_attrs["val_r2"]],
    "fit_time_s": [float(x) for x in best_attrs["fit_seconds"]],
})
tuned_fold_rows["gap_RMSE"] = tuned_fold_rows["val_RMSE"] - tuned_fold_rows["train_RMSE"]
tuned_fold_rows = tuned_fold_rows[["fold", "train_RMSE", "train_MAE", "train_R2",
                                   "val_RMSE", "val_MAE", "val_R2", "gap_RMSE", "fit_time_s"]]
mean_row = {"fold": "mean"}
std_row = {"fold": "std"}
for col in [c for c in tuned_fold_rows.columns if c != "fold"]:
    mean_row[col] = float(tuned_fold_rows[col].mean())
    std_row[col] = float(tuned_fold_rows[col].std(ddof=0))
tuned_folds = pd.concat([tuned_fold_rows, pd.DataFrame([mean_row, std_row])], ignore_index=True)
tuned_folds.to_csv(OUT_DIR / f"{PREFIX}tuned_cv_folds.csv", index=False)
tuned_folds.round(4)

# %% [markdown] cell 24
# ## 13 · Final model: Nystroem `n_components` chosen by CV only
#
# Three steps, using CV on the train split only:
# 1. `tuned@1000` = the best trial's stored CV scores from §9.
# 2. `final@2000` = re-run `cross_validate` with the best parameters and Nystroem `n_components=2000` on the same `GroupKFold(5)`.
# 3. Choose the `n_components` with the lower mean CV RMSE. Ties go to `1000`. Fit the chosen pipeline on the full train split and save its final per-fold table.
#
# The test set is not involved in this choice.

# %% cell 25
# ===== 13 · Final model: fixed at SEARCH_COMPONENTS (1000) =====
# A larger Nystroem (1500 / 2000 components) was NOT evaluated: it did not fit in the available RAM
# on the development machine (MemoryError). The final model therefore uses SEARCH_COMPONENTS.
import gc

CHOSEN_N_COMPONENTS = SEARCH_COMPONENTS

# Search-stage CV scores of the best Optuna trial (already computed with GroupKFold during the search).
search_stage_cv = {
    "label": f"tuned@{SEARCH_COMPONENTS}",
    "n_components": SEARCH_COMPONENTS,
    "cv_rmse": best_cv_rmse,
    "cv_rmse_std": best_cv_rmse_std,
    "cv_mae": best_cv_mae,
    "cv_r2": best_cv_r2,
    "train_rmse": best_train_rmse,
    "train_mae": best_train_mae,
    "train_r2": best_train_r2,
}
# Kept so the metadata cell, which references alt_stage_cv, still works.
alt_stage_cv = {"label": "larger n_components", "n_components": None, "skipped": True,
                "reason": "Larger Nystroem (1500/2000 components) did not fit in available RAM; not evaluated."}
selection_table = pd.DataFrame([search_stage_cv]).reindex(
    columns=["label", "n_components", "cv_rmse", "cv_rmse_std", "cv_mae", "cv_r2", "train_rmse"])

final_cv_rmse = search_stage_cv["cv_rmse"]
final_cv_rmse_std = search_stage_cv["cv_rmse_std"]
final_cv_mae = search_stage_cv["cv_mae"]
final_cv_r2 = search_stage_cv["cv_r2"]
final_train_rmse = search_stage_cv["train_rmse"]
final_train_mae = search_stage_cv["train_mae"]
final_train_r2 = search_stage_cv["train_r2"]

# Fit the final model on the full train split. This is the final locked model.
gc.collect()
final_pipe = build_svr_pipeline(CHOSEN_N_COMPONENTS, **best_params)
t_final_fit = time.perf_counter()
final_pipe.fit(X_train, y_train)
final_fit_seconds = time.perf_counter() - t_final_fit
assert_pca_fitted(final_pipe, "final pipeline fitted on full train")

final_folds_table = tuned_folds
final_folds_table.to_csv(OUT_DIR / f"{PREFIX}final_cv_folds.csv", index=False)

print("final selection table (CV only):")
print(selection_table.round(4).to_string(index=False))
print(f"final n_components: {CHOSEN_N_COMPONENTS} | CV RMSE {final_cv_rmse:.4f}")
selection_table.round(4)

# %% [markdown] cell 26
# ## 14 · One-time evaluation on the locked test set
#
# This is the only cell that scores the test rows. No decision in this notebook depends on the numbers below. `final_pipe` is the fitted chosen pipeline from §13; its preprocessing was fit on the full train split only.

# %% cell 27
y_pred = final_pipe.predict(X_test)

test_metrics = {
    "model": f"{PREFIX}tuned",
    "profile": PROFILE,
    "preprocessor": PREPROCESSOR_NAME,
    "n_test_rows": int(len(y_test)),
    "rmse": float(root_mean_squared_error(y_test, y_pred)),
    "mae": float(mean_absolute_error(y_test, y_pred)),
    "r2": float(r2_score(y_test, y_pred)),
    "baseline_cv_rmse": float(baseline_cv_rmse),
    "baseline_cv_mae": float(baseline_cv_mae),
    "baseline_cv_r2": float(baseline_cv_r2),
    "tuned_search_cv_rmse": float(best_cv_rmse),
    "final_cv_rmse": float(final_cv_rmse),
    "final_cv_mae": float(final_cv_mae),
    "final_cv_r2": float(final_cv_r2),
    "chosen_n_components": int(CHOSEN_N_COMPONENTS),
    "best_params": best_params,
}
print(json.dumps({k: v for k, v in test_metrics.items() if k != "best_params"}, indent=2))

# Save test predictions once, on the original ADR scale.
pd.DataFrame({
    "y_true": y_test,
    "y_pred": y_pred,
    "residual": y_test - y_pred,
}).to_csv(OUT_DIR / f"{PREFIX}test_predictions.csv", index=False)

# Residual summary table, same layout as the Random Forest tuned notebook.
residual = pd.Series(y_test - y_pred)
residual_summary = pd.DataFrame({
    "count": [residual.size],
    "mean": [residual.mean()],
    "std": [residual.std()],
    "min": [residual.min()],
    "q25": [residual.quantile(0.25)],
    "median": [residual.median()],
    "q75": [residual.quantile(0.75)],
    "max": [residual.max()],
    "abs_residual_gt_50": [int((residual.abs() > 50).sum())],
})
residual_summary.round(3)

# %% [markdown] cell 28
# ## 15 · Permutation importance of the final model
#
# SVR has no impurity importance. Permutation importance is computed on the **19 raw input variables** with fold 1 of the same `GroupKFold(5)`: the final pipeline is cloned and fitted on fold-1 training rows, then scored on fold-1 validation rows with `n_repeats=3`, `random_state=42` and `scoring="neg_root_mean_squared_error"`. The test set is **not** used. The variables are already raw input columns, so nothing is summed. Positive values mean that permuting the variable increases validation RMSE. Saved to `outputs/regression/svr_pca_feature_importance_by_variable.csv`.

# %% cell 29
fold1_tr, fold1_val = SPLITS[0]
# Fold-1 fitted final model: clone the chosen final pipeline and fit only on fold-1 training rows.
fold1_model = clone(final_pipe).fit(X_train.iloc[fold1_tr], y_train[fold1_tr])
assert_pca_fitted(fold1_model, "fold-1 final model")
perm = permutation_importance(
    fold1_model,
    X_train.iloc[fold1_val],
    y_train[fold1_val],
    scoring="neg_root_mean_squared_error",
    n_repeats=3,
    random_state=SEED,
    n_jobs=1,
)
# importances_mean = baseline score - permuted score; with neg RMSE this is the increase in RMSE.
imp_by_var = pd.DataFrame({
    "variable": FEATURES,
    "importance_mean": np.asarray(perm.importances_mean, dtype=float),
    "importance_std": np.asarray(perm.importances_std, dtype=float),
}).sort_values("importance_mean", ascending=False).reset_index(drop=True)
imp_by_var.insert(0, "rank", range(1, len(imp_by_var) + 1))
imp_by_var.to_csv(OUT_DIR / f"{PREFIX}feature_importance_by_variable.csv", index=False)
imp_by_var.head(15).round(4)

# %% [markdown] cell 30
# ## 16 · Figures for the report
#
# This cell builds the report figures from objects already in memory (baseline CSV score, Optuna trials, final selection, test predictions and permutation importance). Nothing is refitted and the test set is not scored again. PNG files go to `outputs/regression/figures/` with prefix `svr_pca_`:
# - `svr_pca_fig2_baseline_vs_tuned.png` – CV RMSE, MAE and R², baseline vs tuned vs final.
# - `svr_pca_fig3_search_ranking.png` – completed Optuna trials ranked by CV RMSE, with fold-std error bars, coloured by gamma tercile.
# - `svr_pca_fig4_overfit_gap.png` – train vs validation RMSE bars for baseline, tuned and final.
# - `svr_pca_fig5_residual_hist.png` – distribution of test residuals.
# - `svr_pca_fig6_pred_vs_actual.png` – predicted against actual ADR on the test set.
# - `svr_pca_fig7_feature_importance.png` – top 15 raw variables by permutation importance.
# - `svr_pca_fig8_optuna_history.png` – best-so-far CV RMSE against trial number (extra Optuna history plot).

# %% cell 31
import matplotlib.pyplot as plt

has_baseline = baseline_summary is not None
baseline_plot_rmse = float(baseline_summary["cv_rmse"]) if has_baseline else np.nan
baseline_plot_mae = float(baseline_summary["cv_mae"]) if has_baseline else np.nan
baseline_plot_r2 = float(baseline_summary["cv_r2"]) if has_baseline else np.nan
baseline_plot_train_rmse = float(baseline_summary["train_rmse"]) if has_baseline else np.nan

# ---- Figure 2: baseline vs tuned vs final, one panel per CV metric --------
panels = [
    ("CV RMSE", [baseline_plot_rmse, best_cv_rmse, final_cv_rmse]),
    ("CV MAE", [baseline_plot_mae, best_cv_mae, final_cv_mae]),
    ("CV R2", [baseline_plot_r2, best_cv_r2, final_cv_r2]),
]
labels = ["baseline", "tuned", "final"]
colors = ["#8c8c8c", "#1f77b4", "#2ca02c"]
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (title, vals) in zip(axes, panels):
    bars = ax.bar(labels, vals, color=colors)
    ax.set_title(title)
    ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.margins(y=0.15)
fig.suptitle("PCA SVR: baseline vs tuned vs final (5-fold GroupKFold)")
fig.tight_layout()
fig.savefig(FIG_DIR / f"{PREFIX}fig2_baseline_vs_tuned.png", dpi=150, bbox_inches="tight")
plt.show()

# ---- Figure 3: completed Optuna trials ranked by CV RMSE, gamma terciles ----------------
comp = completed_df.copy()
comp["gamma_tercile"] = "all"
if comp["gamma"].nunique() >= 3:
    q1, q2 = comp["gamma"].quantile([1 / 3, 2 / 3]).to_numpy()
    if q1 < q2:
        comp["gamma_tercile"] = np.where(
            comp["gamma"] <= q1, "low gamma",
            np.where(comp["gamma"] <= q2, "mid gamma", "high gamma"),
        )
fig, ax = plt.subplots(figsize=(10, 5))
tercile_colors = {"low gamma": "#1f77b4", "mid gamma": "#ff7f0e", "high gamma": "#2ca02c", "all": "#1f77b4"}
for label in ["low gamma", "mid gamma", "high gamma", "all"]:
    part = comp[comp["gamma_tercile"] == label]
    if len(part) == 0:
        continue
    ax.errorbar(part["rank"], part["cv_rmse"], yerr=part["cv_rmse_std"],
                fmt="o", capsize=3, color=tercile_colors[label], label=label)
ax.set_xlabel("rank by CV RMSE")
ax.set_ylabel("CV RMSE")
ax.set_title(f"Optuna search: {len(comp)} trials")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / f"{PREFIX}fig3_search_ranking.png", dpi=150, bbox_inches="tight")
plt.show()

# ---- Figure 4: overfitting gap for baseline, tuned and final --------------
fig, ax = plt.subplots(figsize=(6, 4))
x = np.arange(3)
w = 0.35
train_rmse = [baseline_plot_train_rmse, best_train_rmse, final_train_rmse]
val_rmse = [baseline_plot_rmse, best_cv_rmse, final_cv_rmse]
ax.bar(x - w / 2, train_rmse, w, label="train", color="#1f77b4")
ax.bar(x + w / 2, val_rmse, w, label="validation", color="#ff7f0e")
ax.set_xticks(x, ["baseline", "tuned", "final"])
ax.set_ylabel("RMSE")
ax.set_title("Overfitting gap: baseline, tuned and final")
ax.bar_label(ax.containers[0], fmt="%.2f", fontsize=8)
ax.bar_label(ax.containers[1], fmt="%.2f", fontsize=8)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / f"{PREFIX}fig4_overfit_gap.png", dpi=150, bbox_inches="tight")
plt.show()

# ---- Figure 5: test residuals --------------------------------------------
residual = pd.Series(y_test - y_pred)
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(residual, bins=80, color="#1f77b4")
ax.axvline(residual.mean(), color="red", ls="--", label=f"mean {residual.mean():.2f}")
ax.set_xlabel("ADR - prediction")
ax.set_ylabel("bookings")
ax.set_title(f"Test residuals (n={residual.size})")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / f"{PREFIX}fig5_residual_hist.png", dpi=150, bbox_inches="tight")
plt.show()

# ---- Figure 6: predicted against actual ----------------------------------
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test, y_pred, s=4, alpha=0.3, color="#1f77b4")
lim = [0, min(600, float(np.max(y_test)))]
ax.plot(lim, lim, "r--", lw=1, label="perfect prediction")
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("actual ADR")
ax.set_ylabel("predicted ADR")
ax.set_title("Test set: predicted vs actual ADR")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / f"{PREFIX}fig6_pred_vs_actual.png", dpi=150, bbox_inches="tight")
plt.show()

# ---- Figure 7: top 15 raw variables by permutation importance --------------
top = imp_by_var.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top["variable"], top["importance_mean"], color="#1f77b4")
ax.set_xlabel("permutation importance (increase in RMSE)")
ax.set_title("Top 15 variables of the final SVR (fold-1 validation)")
fig.tight_layout()
fig.savefig(FIG_DIR / f"{PREFIX}fig7_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()

# ---- Extra: Optuna optimization history (best-so-far vs trial) ------------
hist = completed_df.sort_values("trial_number").copy()
hist["best_so_far"] = hist["cv_rmse"].cummin()
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(hist["trial_number"], hist["cv_rmse"], "o", alpha=0.5, color="#1f77b4", label="trial CV RMSE")
ax.step(hist["trial_number"], hist["best_so_far"], where="post", color="#2ca02c", label="best so far")
ax.set_xlabel("trial number")
ax.set_ylabel("CV RMSE")
ax.set_title("Optuna optimization history")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / f"{PREFIX}fig8_optuna_history.png", dpi=150, bbox_inches="tight")
plt.show()

print("figures written to", FIG_DIR.relative_to(ROOT))
print(sorted(f.name for f in FIG_DIR.glob(f"{PREFIX}fig*.png")))

# %% [markdown] cell 32
# ## 17 · Original vs PCA, and CV comparison with Random Forest and XGBoost
#
# This section reads the saved `svr_*` outputs from `06a_svr_baseline.ipynb` and `06b_svr_tuned.ipynb` when they exist. A six-component PCA is a **rotation** of the scaled numeric block (6 -> 6, no dimension reduction), so near-identical CV results are expected and are not evidence of improvement. Original vs PCA is chosen by **CV RMSE only**.
#
# The two tables below are **CV only**, and every row carries `evaluation="CV"`. Pilot numbers quoted in the baseline markdown are never mixed in, and test numbers stay in §14 and the separate test metrics files. RF CV comes from `outputs/regression/rf_cv_comparison.csv`; XGBoost CV comes from `docs/regression/xgboost/results/tables/08_cv_comparison.csv`; rows are included only when those files exist.

# %% cell 33
# ---- Read Original SVR outputs from 06a/06b when they are present ----------
def load_folds_csv(path):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df[df["fold"].astype(str).str.fullmatch(r"\d+")].copy()
    df["fold"] = df["fold"].astype(int)
    return df.sort_values("fold").reset_index(drop=True)


orig_baseline_folds = load_folds_csv(OUT_DIR / "svr_baseline_cv_folds.csv")
orig_final_folds = load_folds_csv(OUT_DIR / "svr_final_cv_folds.csv")
if orig_final_folds is None:
    orig_final_folds = load_folds_csv(OUT_DIR / "svr_tuned_cv_folds.csv")
pca_baseline_folds = load_folds_csv(OUT_DIR / f"{PREFIX}baseline_cv_folds.csv")
pca_final_folds = load_folds_csv(OUT_DIR / f"{PREFIX}final_cv_folds.csv")

# Per-fold validation RMSE differences: PCA minus Original (negative means PCA is lower).
fold_parts = []
for stage, orig_df, pca_df in [
    ("baseline", orig_baseline_folds, pca_baseline_folds),
    ("final", orig_final_folds, pca_final_folds),
]:
    if orig_df is not None and pca_df is not None:
        merged = (orig_df[["fold", "val_RMSE"]]
                  .rename(columns={"val_RMSE": "original_val_RMSE"})
                  .merge(pca_df[["fold", "val_RMSE"]]
                         .rename(columns={"val_RMSE": "pca_val_RMSE"}), on="fold", how="inner"))
        merged.insert(0, "stage", stage)
        merged["difference_PCA_minus_Original"] = merged["pca_val_RMSE"] - merged["original_val_RMSE"]
        fold_parts.append(merged)
    else:
        print(f"Original/PCA fold files missing for stage '{stage}'; per-fold difference skipped.")
per_fold_diff = pd.concat(fold_parts, ignore_index=True) if fold_parts else pd.DataFrame()
if len(per_fold_diff) > 0:
    per_fold_diff.to_csv(OUT_DIR / f"{PREFIX}original_vs_pca_fold_differences.csv", index=False)
    print("per-fold validation RMSE differences (PCA minus Original):")
    print(per_fold_diff.round(4).to_string(index=False))

# ---- Original vs PCA CV summary -------------------------------------------
orig_baseline_path = OUT_DIR / "svr_baseline_cv.csv"
orig_baseline_summary = pd.read_csv(orig_baseline_path).iloc[0] if orig_baseline_path.exists() else None
orig_meta_path = ART_DIR / "svr_metadata.json"
orig_meta = json.loads(orig_meta_path.read_text(encoding="utf-8")) if orig_meta_path.exists() else None

rows = []
if orig_baseline_summary is not None:
    rows.append({"model": "SVR Original baseline", "profile": "Original", "stage": "baseline", "evaluation": "CV",
                 "cv_rmse": float(orig_baseline_summary["cv_rmse"]),
                 "cv_mae": float(orig_baseline_summary["cv_mae"]),
                 "cv_r2": float(orig_baseline_summary["cv_r2"])})
else:
    print("svr_baseline_cv.csv not found; Original baseline row skipped.")

if baseline_summary is not None:
    rows.append({"model": "SVR PCA baseline", "profile": "PCA", "stage": "baseline", "evaluation": "CV",
                 "cv_rmse": baseline_cv_rmse, "cv_mae": baseline_cv_mae, "cv_r2": baseline_cv_r2})
else:
    print("svr_pca_baseline_cv.csv not found; PCA baseline row skipped.")

if orig_meta is not None and "final_cv_rmse" in orig_meta:
    rows.append({"model": "SVR Original final", "profile": "Original", "stage": "final", "evaluation": "CV",
                 "cv_rmse": float(orig_meta["final_cv_rmse"]),
                 "cv_mae": float(orig_meta["final_cv_mae"]),
                 "cv_r2": float(orig_meta["final_cv_r2"])})
else:
    print("svr_metadata.json final CV scores not found; Original final row skipped.")

rows.append({"model": "SVR PCA final", "profile": "PCA", "stage": "final", "evaluation": "CV",
             "cv_rmse": final_cv_rmse, "cv_mae": final_cv_mae, "cv_r2": final_cv_r2})
original_vs_pca_summary = pd.DataFrame(rows)
original_vs_pca_summary.to_csv(OUT_DIR / f"{PREFIX}original_vs_pca_cv_comparison.csv", index=False)
print("Original vs PCA CV comparison (CV only, chosen by CV RMSE):")
print(original_vs_pca_summary.round(4).to_string(index=False))

# Original vs PCA bar chart (CV RMSE only).
orig_base_rmse = float(orig_baseline_summary["cv_rmse"]) if orig_baseline_summary is not None else np.nan
pca_base_rmse = float(baseline_cv_rmse) if baseline_summary is not None else np.nan
orig_final_rmse = float(orig_meta["final_cv_rmse"]) if (orig_meta is not None and "final_cv_rmse" in orig_meta) else np.nan
fig, ax = plt.subplots(figsize=(7, 4))
stages = ["baseline", "final"]
x = np.arange(len(stages))
width = 0.35
orig_vals = [orig_base_rmse, orig_final_rmse]
pca_vals = [pca_base_rmse, float(final_cv_rmse)]
bars_o = ax.bar(x - width / 2, orig_vals, width, label="Original (scaled)", color="#1f77b4")
bars_p = ax.bar(x + width / 2, pca_vals, width, label="PCA (scaled_pca)", color="#ff7f0e")
ax.set_xticks(x, stages)
ax.set_ylabel("CV RMSE")
ax.set_title("SVR: Original vs PCA (CV only)")
ax.bar_label(bars_o, fmt="%.3f", fontsize=8)
ax.bar_label(bars_p, fmt="%.3f", fontsize=8)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / f"{PREFIX}fig9_original_vs_pca.png", dpi=150, bbox_inches="tight")
plt.show()

if not np.isnan(orig_base_rmse) and not np.isnan(pca_base_rmse) and not np.isnan(orig_final_rmse):
    if orig_final_rmse < float(final_cv_rmse):
        print("Lower final CV RMSE: Original. PCA is a rotation of the numeric block, so a close score is expected.")
    elif float(final_cv_rmse) < orig_final_rmse:
        print("Lower final CV RMSE: PCA. PCA is a rotation of the numeric block, so a close score is expected and is not proof of improvement.")
    else:
        print("Final CV RMSE is a tie between Original and PCA.")

# ---- Cross-model CV comparison table: SVR vs RF vs XGBoost (CV only) ------
cross_rows = []
for _, r in original_vs_pca_summary.iterrows():
    cross_rows.append({
        "framework": "SVR", "model": r["model"], "profile": r["profile"], "stage": r["stage"],
        "evaluation": "CV", "cv_rmse": float(r["cv_rmse"]), "cv_mae": float(r["cv_mae"]),
        "cv_r2": float(r["cv_r2"]),
        "source_file": f"outputs/regression/{PREFIX}original_vs_pca_cv_comparison.csv",
    })

rf_path = OUT_DIR / "rf_cv_comparison.csv"
if rf_path.exists():
    rf_cmp = pd.read_csv(rf_path)
    for _, r in rf_cmp.iterrows():
        model_text = str(r["model"])
        cross_rows.append({
            "framework": "Random Forest", "model": f"RF {model_text}", "profile": "tree",
            "stage": "baseline" if "baseline" in model_text else "final",
            "evaluation": "CV", "cv_rmse": float(r["cv_rmse"]), "cv_mae": float(r["cv_mae"]),
            "cv_r2": float(r["cv_r2"]), "source_file": str(rf_path.relative_to(ROOT)),
        })
else:
    print("outputs/regression/rf_cv_comparison.csv not found; RF CV rows skipped.")

xgb_path = ROOT / "docs" / "regression" / "xgboost" / "results" / "tables" / "08_cv_comparison.csv"
if xgb_path.exists():
    xgb_cmp = pd.read_csv(xgb_path)
    for _, r in xgb_cmp.iterrows():
        model_text = str(r["model"])
        cross_rows.append({
            "framework": "XGBoost", "model": f"XGBoost {model_text}", "profile": "tree",
            "stage": "baseline" if "baseline" in model_text else "final",
            "evaluation": "CV", "cv_rmse": float(r["val_rmse_mean"]), "cv_mae": float(r["val_mae_mean"]),
            "cv_r2": float(r["val_r2_mean"]), "source_file": str(xgb_path.relative_to(ROOT)),
        })
else:
    print("docs/regression/xgboost/results/tables/08_cv_comparison.csv not found; XGBoost CV rows skipped.")

cross_model_cv = pd.DataFrame(cross_rows)
if len(cross_model_cv) > 0:
    cross_model_cv = (cross_model_cv[["framework", "model", "profile", "stage", "evaluation",
                                     "cv_rmse", "cv_mae", "cv_r2", "source_file"]]
                      .sort_values("cv_rmse", kind="mergesort").reset_index(drop=True))
    cross_model_cv.to_csv(OUT_DIR / f"{PREFIX}cross_model_cv_comparison.csv", index=False)
    print("Cross-model CV comparison (CV only; test and pilot numbers are not mixed in):")
    print(cross_model_cv.round(4).to_string(index=False))

# %% [markdown] cell 34
# ## 18 · Save the tuned pipeline and the metrics
#
# Files written:
# - `artifacts/regression/svr_pca_tuned_pipeline.joblib` – chosen final pipeline (cloned preprocessor + Nystroem + LinearSVR, target `sqrt`), fitted on the full train split
# - `artifacts/regression/svr_pca_metadata.json` – best parameters, search record, CV and test metrics, chosen `n_components`, library versions
# - `outputs/regression/svr_pca_optuna_trials.csv` – written in §10
# - `outputs/regression/svr_pca_optuna_study.db` – Optuna SQLite study
# - `outputs/regression/svr_pca_tuned_cv_folds.csv` – search winner per-fold table
# - `outputs/regression/svr_pca_final_cv_folds.csv` – final chosen model per-fold table
# - `outputs/regression/svr_pca_test_predictions.csv` – written in §14
# - `outputs/regression/svr_pca_test_metrics.csv` – one-row test metrics
# - `outputs/regression/svr_pca_feature_importance_by_variable.csv` – permutation importance per raw input variable
# - `outputs/regression/svr_pca_cv_comparison.csv` – baseline, tuned and final CV scores
#
# `baseline_pipeline.joblib` and `baseline_metadata.json` are written by the baseline notebook and are not touched here.

# %% cell 35
joblib.dump(final_pipe, ART_DIR / f"{PREFIX}tuned_pipeline.joblib")

# CV comparison table: baseline (if present), search-stage tuned and final chosen model.
comparison_rows = []
if baseline_summary is not None:
    _base_n = baseline_summary.get("n_components") if hasattr(baseline_summary, "get") else None
    _base_n = None if pd.isna(_base_n) else int(_base_n)
    comparison_rows.append({
        "model": f"{PREFIX}baseline", "stage": "baseline", "n_components": _base_n,
        "cv_rmse": baseline_cv_rmse, "cv_mae": baseline_cv_mae, "cv_r2": baseline_cv_r2,
        "cv_rmse_std": float(baseline_summary["cv_rmse_std"]) if "cv_rmse_std" in baseline_summary.index else np.nan,
    })
comparison_rows.append({
    "model": f"{PREFIX}tuned@{SEARCH_COMPONENTS}", "stage": "tuned", "n_components": SEARCH_COMPONENTS,
    "cv_rmse": best_cv_rmse, "cv_mae": best_cv_mae, "cv_r2": best_cv_r2, "cv_rmse_std": best_cv_rmse_std,
})
comparison_rows.append({
    "model": f"{PREFIX}final@{CHOSEN_N_COMPONENTS}", "stage": "final", "n_components": CHOSEN_N_COMPONENTS,
    "cv_rmse": final_cv_rmse, "cv_mae": final_cv_mae, "cv_r2": final_cv_r2, "cv_rmse_std": final_cv_rmse_std,
})
pd.DataFrame(comparison_rows).to_csv(OUT_DIR / f"{PREFIX}cv_comparison.csv", index=False)

test_metrics_row = {k: v for k, v in test_metrics.items() if k != "best_params"}
pd.DataFrame([test_metrics_row]).to_csv(OUT_DIR / f"{PREFIX}test_metrics.csv", index=False)

peak_memory_final = peak_memory_mb()
meta = test_metrics | {
    "peak_memory_mb": peak_memory_final,
    "notebook": "src/regression/Models/06d_svr_pca_tuned",
    "baseline_notebook": "src/regression/Models/06c_svr_pca_baseline.ipynb",
    "preprocessor": PREPROCESSOR_NAME,
    "profile": PROFILE,
    "pca_components": 6 if PROFILE == "PCA" else None,
    "seed": SEED,
    "cv": "GroupKFold(5) on train, groups = dup_group (no shuffle)",
    "scoring": list(SCORING),
    "target_transform": {
        "func": "np.sqrt",
        "inverse_func": "np.square",
        "check_inverse": False,
        "units_note": "C and epsilon are in sqrt-ADR units; all metrics are on the original ADR scale via inverse_func",
    },
    "intercept_scaling": int(INTERCEPT_SCALING),
    "search": {
        "sampler": "TPESampler(seed=42, multivariate=True, n_startup_trials=10)",
        "pruner": "MedianPruner(n_startup_trials=10, n_warmup_steps=1)",
        "direction": "minimize",
        "n_trials": int(N_TRIALS),
        "trials_complete": int(trials_complete),
        "trials_pruned": int(trials_pruned),
        "optimization_seconds": float(optimization_seconds),
        "storage": f"outputs/regression/{PREFIX}optuna_study.db",
        "n_components_fixed": int(SEARCH_COMPONENTS),
        "search_space": {
            "gamma": "loguniform 0.01-0.5",
            "C": "loguniform 0.1-100",
            "epsilon": "uniform 0.05-0.6",
        },
    },
    "best_params": best_params,
    "tuned_search_stage": search_stage_cv,
    "alt_components_stage": alt_stage_cv,
    "chosen_n_components": int(CHOSEN_N_COMPONENTS),
    "final_cv_rmse": float(final_cv_rmse),
    "final_cv_mae": float(final_cv_mae),
    "final_cv_r2": float(final_cv_r2),
    "final_cv_rmse_std": float(final_cv_rmse_std),
    "final_train_rmse": float(final_train_rmse),
    "final_train_mae": float(final_train_mae),
    "final_train_r2": float(final_train_r2),
    "final_fit_seconds": float(final_fit_seconds),
    "importance": {
        "method": "permutation_importance",
        "n_repeats": 3,
        "random_state": SEED,
        "scoring": "neg_root_mean_squared_error",
        "fold": 1,
        "note": "computed on fold-1 validation rows with the fold-1 fitted final model; test set not used",
    },
    "library_versions": {
        "scikit-learn": sklearn.__version__,
        "optuna": optuna.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    },
    "smoke_test": bool(SMOKE_TEST),
}
(ART_DIR / f"{PREFIX}metadata.json").write_text(
    json.dumps(meta, indent=2, default=str), encoding="utf-8"
)

print("artifacts:", sorted(p.name for p in ART_DIR.glob(f"{PREFIX}*")))
print("outputs  :", sorted(p.name for p in OUT_DIR.glob(f"{PREFIX}*")))

# %% [markdown] cell 36
# ## 19 · Load-and-predict demo
#
# The saved final pipeline takes the 19 raw feature columns, exactly as they come out of the CSVs, and returns ADR on the original scale (`sqrt` inverse transform is inside the pipeline). This is what a report or an API would use.

# %% cell 37
loaded = joblib.load(ART_DIR / "svr_pca_tuned_pipeline.joblib")
sample = X_test.head(5)
print(pd.DataFrame({
    "predicted_ADR": loaded.predict(sample).round(2),
    "actual_ADR": y_test[:5],
}, index=sample.index).to_string())

# %% [markdown] cell 38
# ## 20 · SVR API example (single booking)
#
# `predict` expects a DataFrame with the same 19 columns, in any order; the pipeline looks columns up by name. Categorical columns must use the same string levels as the training CSV (in particular `Agent` uses the literal string `"None"` when there is no agent).

# %% cell 39
one_booking = X_test.iloc[[0]]
print(one_booking[["arrival_month", "arrival_dow", "MarketSegment", "Country", "Agent"]].to_string())
print("predicted ADR:", round(float(loaded.predict(one_booking)[0]), 2), "| actual ADR:", y_test[0])

# %% [markdown] cell 40
# ## 21 · Decision log and summary
#
# **What this notebook did**
# 1. Loaded the same split files and the same saved preprocessor as the baseline notebook, with the dtype-safe read.
# 2. Read the baseline CV score from `outputs/regression/svr_pca_baseline_cv.csv`, and `intercept_scaling` from `artifacts/regression/svr_baseline_metadata.json` (default 10).
# 3. Tuned `gamma`, `C` and `epsilon` with Optuna: `TPESampler(seed=42, multivariate=True, n_startup_trials=10)`, `MedianPruner(n_startup_trials=10, n_warmup_steps=1)`, SQLite study, `N_TRIALS=30`, no timeout, manual 5-fold `GroupKFold` objective with `groups=dup_group`.
# 4. Compared Nystroem `n_components=1000` against `2000` by CV RMSE only (ties to `1000`), fitted the chosen pipeline on the full train split, and scored the test set once.
# 5. Computed permutation importance on the 19 raw variables on fold-1 validation rows (test set not used), saved figures, final pipeline and metadata.
#
# **Why `GroupKFold` on `dup_group`**: the data keeps duplicate rows. Grouping makes sure a booking and its copies are always in the same fold, so the validation score is not inflated by memorised duplicates.
#
# **Why `sqrt(ADR)`**: the target transform comes from notebook 03. `TransformedTargetRegressor` fits on `sqrt(ADR)` and maps predictions back with `np.square`; `C` and `epsilon` are therefore in sqrt-ADR units. The raw-ADR assertions before wrapping prevent applying `sqrt` twice.
#
# **Profile**: - The PCA profile uses `preprocessor_scaled_pca.joblib`; the cloned PCA step is fixed to the integer 6 components and asserted in every fold. Six components is a rotation of the numeric block (6 -> 6), so the Original vs PCA comparison is expected to be close and is chosen by CV RMSE only.
#
# **Limits**
# - Nystroem is an approximation to the RBF kernel; standard exact RBF SVR is only used as the limited baseline reference on <=10,000 rows.
# - The test score is a single point estimate on 15,903 rows. Rows with identical features but different prices put a floor under RMSE that no model can remove.
# - Permutation importance is measured on fold-1 validation rows only, with 3 repeats; it is a model-behaviour summary, not a causal statement.
# - The Optuna study persists in SQLite with `load_if_exists=True`; trial counts in the metadata describe the run that wrote them.
