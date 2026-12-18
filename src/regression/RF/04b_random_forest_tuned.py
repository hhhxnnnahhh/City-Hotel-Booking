# Converted from 04b_random_forest_tuned.ipynb (code cells copied as they are; markdown cells kept as comments)


# %% [markdown] cell 0
# # 04b · Random Forest tuned
#
# Target: `ADR`. Task: regression.
# This notebook continues from notebook 03 and from `04a_random_forest_baseline.ipynb`, which measured the baseline and saved `outputs/regression/rf_baseline_cv.csv`.
#
# Workflow:
# 1. load the same split files and the same saved preprocessor,
# 2. read the baseline CV score written by `04a`,
# 3. tune the forest with `RandomizedSearchCV` (multi-metric, `refit="rmse"`),
# 4. score the locked test set once,
# 5. save the tuned pipeline.

# %% [markdown] cell 1
# ## 1 · Rules 
#
# - `ADR` is the target. It is never an input feature.
# - `dup_group` is used only as the CV grouping column, never as a feature.
# - The test set is **not** used for training, CV, tuning or model selection. It is scored once, after the model is final (§13).
# - Hyperparameters are **not** changed after the test results are seen.
# - Preprocessing is part of the pipeline and is refitted inside every CV fold. Outside CV, the pipeline starts from a `clone()` of the preprocessor saved by 03.
# - The split and the preprocessing from notebook 03 are not modified. Outputs go to `outputs/regression/`, models to `Models/regression/`.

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
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")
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
# ## 6 · Baseline score from `04a`
#
# The comparison needs the baseline CV score. `04a_random_forest_baseline.ipynb` already measured it with the same `GroupKFold(5)` and wrote `outputs/regression/rf_baseline_cv.csv`, so this notebook reads that file instead of fitting the baseline again.
#
# If the file is missing, run `04a` first. The comparison cells then print a message instead of a number; the tuning itself does not depend on it.

# %% cell 11
baseline_csv = OUT_DIR / "rf_baseline_cv.csv"
if baseline_csv.exists():
    baseline_summary = pd.read_csv(baseline_csv).iloc[0]
    baseline_cv_rmse = float(baseline_summary["cv_rmse"])
    baseline_cv_mae = float(baseline_summary["cv_mae"])
    baseline_cv_r2 = float(baseline_summary["cv_r2"])
    print(f"baseline CV from 04a: RMSE {baseline_cv_rmse:.4f} | MAE {baseline_cv_mae:.4f} | R2 {baseline_cv_r2:.4f}")
else:
    baseline_cv_rmse = baseline_cv_mae = baseline_cv_r2 = float("nan")
    print("rf_baseline_cv.csv not found - run 04a_random_forest_baseline.ipynb first to get the comparison.")

# %% [markdown] cell 12
# ## 7 · Hyperparameter search design
#
# What is tuned and why:
#
# | parameter | values | reason |
# |---|---|---|
# | `max_features` | `"sqrt"`, `0.3`, `0.5`, `1.0` | controls how different the trees are; 139 encoded columns makes this the strongest lever |
# | `max_depth` | `None`, `20`, `30`, `40` | limits tree depth; the main defence against overfitting |
# | `min_samples_split` | `2`, `5`, `10` | stops splits on very small samples |
# | `min_samples_leaf` | `1`, `2`, `4` | smooths the leaves; larger leaves help with noisy duplicates |
# | `max_samples` | `None`, `0.7` | row subsampling per tree, another variance reducer |
# | `n_estimators` | `100`, `200`, `300` | more trees reduce variance, but cost linear time |
#
# Search settings:
# - `RandomizedSearchCV`, `n_iter=20`, `random_state=42` – a fixed, reproducible sample of the 864 possible combinations.
# - `scoring` = RMSE, MAE and R², `refit="rmse"` – the best model is chosen by CV RMSE only.
# - `cv` = the same `GroupKFold(5)` used for the baseline, so the comparison is fair.
# - `n_jobs=1` on the search (each forest already uses all cores with `n_jobs=-1`), `verbose=2`, `return_train_score=True`.
# - The test set is not passed to the search in any form.

# %% cell 13
# the CV protocol is the same as in 04a: 5 grouped folds, RMSE is the selection metric
SCORING = {"rmse": "neg_root_mean_squared_error",
           "mae": "neg_mean_absolute_error",
           "r2": "r2"}
CV = GroupKFold(n_splits=5)

PARAM_DIST = {
    "model__n_estimators": [100, 200, 300],
    "model__max_features": ["sqrt", 0.3, 0.5, 1.0],
    "model__max_depth": [None, 20, 30, 40],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_samples": [None, 0.7],
}

search_pipe = Pipeline([
    ("prep", clone(preprocessor_tree)),
    ("model", RandomForestRegressor(random_state=SEED, n_jobs=-1)),
])

search = RandomizedSearchCV(
    search_pipe,
    param_distributions=PARAM_DIST,
    n_iter=20,
    scoring=SCORING,
    refit="rmse",
    cv=CV,
    random_state=SEED,
    n_jobs=1,
    verbose=2,
    return_train_score=True,
)


# %% [markdown] cell 14
# ## 8 · Tuning run
#
# This cell is the long one (roughly 40–70 min on 2 cores). It fits each candidate on 4 folds and evaluates on the 5th, for all 20 candidates (20 × 5 = 100 fits), then refits the best candidate once on the full training split (101 fits in total).

# %% cell 15
t0 = time.time()
search.fit(X_train, y_train, groups=groups)
tuning_minutes = (time.time() - t0) / 60
print(f"search finished in {tuning_minutes:.1f} min")

# %% [markdown] cell 16
# ## 9 · Best parameters and CV score
#
# `best_score_` is the mean CV score of the refitted best candidate. With `refit="rmse"` the score is negative (scikit-learn maximises), so it is negated for reporting.

# %% cell 17
best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
best_cv_rmse = -search.best_score_

print("best parameters:")
for k, v in best_params.items():
    print(f"  {k:<20} {v}")
print(f"\nbest CV RMSE (train folds): {best_cv_rmse:.4f}")

# %% [markdown] cell 18
# ## 10 · All candidates, ranked by CV RMSE
#
# Saved to `outputs/regression/rf_random_search_results.csv` for the report. The `rank_test_rmse` column comes from the search itself. Train columns are kept to show the overfitting gap of every candidate.

# %% cell 19
res = pd.DataFrame(search.cv_results_)
res_out = pd.DataFrame({
    "rank": res["rank_test_rmse"],
    "cv_rmse": -res["mean_test_rmse"],
    "cv_rmse_std": res["std_test_rmse"],
    "cv_mae": -res["mean_test_mae"],
    "cv_r2": res["mean_test_r2"],
    "train_rmse": -res["mean_train_rmse"],
    "train_r2": res["mean_train_r2"],
    "fit_seconds": res["mean_fit_time"],
    "n_estimators": res["param_model__n_estimators"],
    "max_features": res["param_model__max_features"],
    "max_depth": res["param_model__max_depth"],
    "min_samples_split": res["param_model__min_samples_split"],
    "min_samples_leaf": res["param_model__min_samples_leaf"],
    "max_samples": res["param_model__max_samples"],
}).sort_values("rank").reset_index(drop=True)
res_out.to_csv(OUT_DIR / "rf_random_search_results.csv", index=False)
res_out.head(10).round(4)

# %% [markdown] cell 20
# ## 11 · Overfitting check on the best candidate
#
# The gap between train and validation RMSE of the winning candidate, compared with the baseline. A gap that stays large means the forest memorises the training rows; a small gap with a high validation RMSE means it underfits. Both are reported, not hidden.

# %% cell 21
best_row = int(res["rank_test_rmse"].argmin())
rows = [{
    "model": "tuned",
    "train_RMSE": -res.loc[best_row, "mean_train_rmse"],
    "val_RMSE": -res.loc[best_row, "mean_test_rmse"],
    "gap (val - train)": -res.loc[best_row, "mean_train_rmse"] + res.loc[best_row, "mean_test_rmse"],
}]
if not np.isnan(baseline_cv_rmse):
    rows.insert(0, {
        "model": "baseline (04a)",
        "train_RMSE": float(baseline_summary["train_rmse"]),
        "val_RMSE": baseline_cv_rmse,
        "gap (val - train)": float(baseline_cv_rmse) - float(baseline_summary["train_rmse"]),
    })
gap_table = pd.DataFrame(rows).set_index("model").round(4)
gap_table

# %% [markdown] cell 22
# ### Per-fold scores of the tuned model
#
# The five fold scores of the winning candidate, on the same `GroupKFold` folds as `04a`. Saved to `outputs/regression/rf_tuned_cv_folds.csv`, with the same columns as `rf_baseline_cv_folds.csv`, so the two models can be compared fold by fold.
#
# The earlier saved results do not include this file, because the first run of `04b` did not write it. Run `04b` again to create it.

# %% cell 23
tuned_folds = pd.DataFrame({
    "fold": [1, 2, 3, 4, 5],
    "train_RMSE": [-res.loc[best_row, f"split{i}_train_rmse"] for i in range(5)],
    "val_RMSE": [-res.loc[best_row, f"split{i}_test_rmse"] for i in range(5)],
    "val_MAE": [-res.loc[best_row, f"split{i}_test_mae"] for i in range(5)],
    "val_R2": [res.loc[best_row, f"split{i}_test_r2"] for i in range(5)],
}).set_index("fold")
mean_row = tuned_folds.mean()
std_row = tuned_folds.std()
tuned_folds.loc["mean"] = mean_row
tuned_folds.loc["std"] = std_row
tuned_folds.to_csv(OUT_DIR / "rf_tuned_cv_folds.csv")
tuned_folds.round(4)

# %% [markdown] cell 24
# ## 12 · Final model
#
# The refitted best estimator from the search is the final model. Its preprocessing step was fitted on the full training split only. Nothing is changed after this point.

# %% cell 25
final_pipe = search.best_estimator_
assert isinstance(final_pipe.named_steps["model"], RandomForestRegressor)
print("final pipeline steps:", [name for name, _ in final_pipe.steps])
print("trees in final model:", final_pipe.named_steps["model"].n_estimators)

# %% [markdown] cell 26
# ## 13 · One-time evaluation on the locked test set
#
# This is the only cell that scores the test rows. No decision in this notebook depends on the numbers below.

# %% cell 27
y_pred = final_pipe.predict(X_test)

test_metrics = {
    "model": "random_forest_tuned",
    "n_test_rows": int(len(y_test)),
    "rmse": float(root_mean_squared_error(y_test, y_pred)),
    "mae": float(mean_absolute_error(y_test, y_pred)),
    "r2": float(r2_score(y_test, y_pred)),
    "baseline_cv_rmse": float(baseline_cv_rmse),
    "baseline_cv_mae": float(baseline_cv_mae),
    "baseline_cv_r2": float(baseline_cv_r2),
    "tuned_cv_rmse": float(best_cv_rmse),
    "best_params": best_params,
}
print(json.dumps({k: v for k, v in test_metrics.items() if k != "best_params"}, indent=2))

pd.DataFrame({
    "y_true": y_test,
    "y_pred": y_pred,
    "residual": y_test - y_pred,
}).to_csv(OUT_DIR / "rf_test_predictions.csv", index=False)

residual = pd.Series(y_test - y_pred)
pd.DataFrame({
    "count": [residual.size],
    "mean": [residual.mean()],
    "std": [residual.std()],
    "min": [residual.min()],
    "q25": [residual.quantile(0.25)],
    "median": [residual.median()],
    "q75": [residual.quantile(0.75)],
    "max": [residual.max()],
    "abs_residual_gt_50": [int((residual.abs() > 50).sum())],
}).round(3)

# %% [markdown] cell 28
# ## 14 · Feature importance of the final model
#
# The encoded columns are mapped back to readable names with `get_feature_names_out()`.
#
# `importance` keeps the 139 encoded columns separately (one row per one-hot level). `imp_by_var` sums those rows per input variable, so `ReservedRoomType`, `arrival_month`, `Agent` and the other original columns appear once each. It is saved as a separate CSV for the report.

# %% cell 29
enc_names = final_pipe.named_steps["prep"].get_feature_names_out()
enc_names = [n.split("__", 1)[-1] for n in enc_names]
imp = pd.Series(final_pipe.named_steps["model"].feature_importances_, index=enc_names)

importance = imp.sort_values(ascending=False).rename("importance").to_frame()
importance["share_%"] = (100 * importance["importance"]).round(2)


def base_feature(enc_name):
    # encoded names are the raw column (numeric/binary) or "<cat>_<level>"
    matches = [f for f in FEATURES if enc_name == f or enc_name.startswith(f + "_")]
    return max(matches, key=len) if matches else enc_name


importance["variable"] = [base_feature(n) for n in importance.index]
imp_by_var = (importance.groupby("variable")["importance"].sum()
              .sort_values(ascending=False).rename("importance").to_frame())
imp_by_var["share_%"] = (100 * imp_by_var["importance"]).round(2)
imp_by_var.head(15).round(4)

# %% [markdown] cell 30
# ## 15 · Figures for the report
#
# This cell builds the report figures from the objects already in memory (the search results, the test predictions and the feature importances). Nothing is refitted and the test set is not scored again. The PNG files go to `outputs/regression/figures/`.
#
# Figures produced:
# - `fig2_baseline_vs_tuned.png` – CV RMSE, MAE and R², baseline against tuned.
# - `fig3_search_ranking.png` – all 20 candidates by CV RMSE, with the fold spread.
# - `fig4_overfit_gap.png` – train against validation RMSE, before and after tuning.
# - `fig5_residual_hist.png` – distribution of the test residuals.
# - `fig6_pred_vs_actual.png` – predicted against actual ADR on the test set.
# - `fig7_feature_importance.png` – top 15 features of the final forest.
#
# Not produced here: the pipeline diagram (draw it by hand) and the optional parallel-coordinates plot. The captions for all of them are in `documentation/Random_Forest_ADR_Model.md`, §12.

# %% cell 31
import matplotlib.pyplot as plt

FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

has_baseline = not np.isnan(baseline_cv_rmse)

# ---- Figure 2: baseline against tuned, one panel per metric ----------------
panels = [
    ("CV RMSE", [float(baseline_summary["cv_rmse"]) if has_baseline else np.nan, best_cv_rmse]),
    ("CV MAE", [float(baseline_summary["cv_mae"]) if has_baseline else np.nan,
                float(-res.loc[best_row, "mean_test_mae"])]),
    ("CV R2", [float(baseline_summary["cv_r2"]) if has_baseline else np.nan,
               float(res.loc[best_row, "mean_test_r2"])]),
]
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (title, vals) in zip(axes, panels):
    bars = ax.bar(["baseline", "tuned"], vals, color=["#8c8c8c", "#1f77b4"])
    ax.set_title(title)
    ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.margins(y=0.15)
fig.suptitle("Random Forest: baseline vs tuned (5-fold GroupKFold)")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig2_baseline_vs_tuned.png", dpi=150, bbox_inches="tight")
plt.show()

# ---- Figure 3: all candidates, coloured by max_features --------------------
fig, ax = plt.subplots(figsize=(10, 5))
for mf, part in res.groupby("param_model__max_features", sort=False, dropna=False):
    ax.errorbar(part["rank_test_rmse"], -part["mean_test_rmse"], yerr=part["std_test_rmse"],
                fmt="o", capsize=3, label=f"max_features={mf}")
ax.set_xlabel("rank by CV RMSE")
ax.set_ylabel("CV RMSE")
ax.set_title("Randomized search: 20 candidates out of 864")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "fig3_search_ranking.png", dpi=150, bbox_inches="tight")
plt.show()

# ---- Figure 4: overfitting gap -------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4))
x = np.arange(2)
w = 0.35
train_rmse = [float(baseline_summary["train_rmse"]) if has_baseline else np.nan,
              float(-res.loc[best_row, "mean_train_rmse"])]
val_rmse = [float(baseline_summary["cv_rmse"]) if has_baseline else np.nan, best_cv_rmse]
ax.bar(x - w / 2, train_rmse, w, label="train", color="#1f77b4")
ax.bar(x + w / 2, val_rmse, w, label="validation", color="#ff7f0e")
ax.set_xticks(x, ["baseline", "tuned"])
ax.set_ylabel("RMSE")
ax.set_title("Overfitting gap before and after tuning")
ax.bar_label(ax.containers[0], fmt="%.2f", fontsize=8)
ax.bar_label(ax.containers[1], fmt="%.2f", fontsize=8)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "fig4_overfit_gap.png", dpi=150, bbox_inches="tight")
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
fig.savefig(FIG_DIR / "fig5_residual_hist.png", dpi=150, bbox_inches="tight")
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
fig.savefig(FIG_DIR / "fig6_pred_vs_actual.png", dpi=150, bbox_inches="tight")
plt.show()

# ---- Figure 7: top 15 input variables (one-hot levels summed) ------------
top = imp_by_var.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top.index, top["importance"], color="#1f77b4")
ax.set_xlabel("impurity importance")
ax.set_title("Top 15 features of the tuned forest")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig7_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()

print("figures written to", FIG_DIR.relative_to(ROOT))
print(sorted(f.name for f in FIG_DIR.glob("*.png")))

# %% [markdown] cell 32
# The images are saved and shown above. Put each one in the report with the caption from `documentation/Random_Forest_ADR_Model.md`, §12. Figure 3 is the one to show when the search is questioned: `max_features="sqrt"` sits at the bottom of the ranking.

# %% [markdown] cell 33
# ## 16 · Save the tuned pipeline and the metrics
#
# Files written:
# - `Models/regression/rf_tuned_pipeline.joblib` – cloned preprocessor + tuned forest, fitted on the full train split
# - `Models/regression/rf_metadata.json` – best parameters, CV and test metrics, library versions
# - `outputs/regression/rf_random_search_results.csv` – written in §10
# - `outputs/regression/rf_test_predictions.csv` – written in §13
# - `outputs/regression/rf_cv_comparison.csv`, `rf_test_metrics.csv`, `rf_feature_importance.csv` (encoded columns), `rf_feature_importance_by_variable.csv` (one row per input variable)
# - `outputs/regression/rf_tuned_cv_folds.csv` – tuned winner score per fold, same columns as `rf_baseline_cv_folds.csv`
#
# The baseline artifact (`rf_baseline_pipeline.joblib`) is written by `04a` and is not touched here.

# %% cell 34
import sklearn

joblib.dump(final_pipe, ART_DIR / "rf_tuned_pipeline.joblib")

comparison = [{
    "model": "random_forest_tuned",
    "cv_rmse": float(best_cv_rmse),
    "cv_mae": float(-res.loc[best_row, "mean_test_mae"]),
    "cv_r2": float(res.loc[best_row, "mean_test_r2"]),
}]
if not np.isnan(baseline_cv_rmse):
    comparison.insert(0, {
        "model": "random_forest_baseline",
        "cv_rmse": baseline_cv_rmse,
        "cv_mae": baseline_cv_mae,
        "cv_r2": baseline_cv_r2,
    })
pd.DataFrame(comparison).to_csv(OUT_DIR / "rf_cv_comparison.csv", index=False)

pd.DataFrame([{k: v for k, v in test_metrics.items() if k != "best_params"}]).to_csv(
    OUT_DIR / "rf_test_metrics.csv", index=False)
importance.reset_index(names="feature").to_csv(OUT_DIR / "rf_feature_importance.csv", index=False)
imp_by_var.reset_index(names="variable").to_csv(OUT_DIR / "rf_feature_importance_by_variable.csv", index=False)

meta = test_metrics | {
    "notebook": "src/regression/04b_random_forest_tuned.ipynb",
    "baseline_notebook": "src/regression/04a_random_forest_baseline.ipynb",
    "seed": SEED,
    "cv": "GroupKFold(5) on train, groups = dup_group",
    "scoring": list(SCORING),
    "refit": "rmse",
    "n_iter": 20,
    "n_features": len(FEATURES),
    "n_encoded_features": len(enc_names),
    "tuning_minutes": round(tuning_minutes, 1),
    "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
}
(ART_DIR / "rf_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

print("models   :", sorted(p.name for p in ART_DIR.iterdir()))
print("outputs  :", sorted(p.name for p in OUT_DIR.iterdir()))

# %% [markdown] cell 35
# ## 17 · Load-and-predict demo
#
# The saved pipeline takes the 19 raw feature columns, exactly as they come out of the CSVs, and returns ADR in currency units. This is what a report or an API would use.

# %% cell 36
loaded = joblib.load(ART_DIR / "rf_tuned_pipeline.joblib")
sample = X_test.head(5)
print(pd.DataFrame({
    "predicted_ADR": loaded.predict(sample).round(2),
    "actual_ADR": y_test[:5],
}, index=sample.index).to_string())

# %% [markdown] cell 37
# ## 18 · Random Forest API example (single booking)
#
# `predict` expects a DataFrame with the same 19 columns, in any order; the pipeline looks columns up by name.

# %% cell 38
one_booking = X_test.iloc[[0]]
print(one_booking[["arrival_month", "arrival_dow", "MarketSegment", "Country", "Agent"]].to_string())
print("predicted ADR:", round(float(loaded.predict(one_booking)[0]), 2), "| actual ADR:", y_test[0])

# %% [markdown] cell 39
# ## 19 · Decision log and summary
#
# **What this notebook did**
# 1. Loaded the same split files and the same saved preprocessor as `04a`, with the dtype-safe read.
# 2. Read the baseline CV score from `outputs/regression/rf_baseline_cv.csv`.
# 3. Tuned `max_features`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_samples` and `n_estimators` with `RandomizedSearchCV` (20 candidates, 5 folds, `refit="rmse"`), choosing by CV RMSE only.
# 4. Refitted the winner on the full train split and scored the test set once (§13).
# 5. Saved the tuned pipeline and the metric files.
#
# **Why `GroupKFold` on `dup_group`**: the data keeps duplicate rows. Grouping makes sure a booking and its copies are always in the same fold, so the validation score is not inflated by memorised duplicates.
#
# **Limits**
# - `n_estimators` is capped at 300 in the search space because of the runtime measured on this machine; values above 300 give a small gain for a large cost on this data size.
# - The test score is a single point estimate on 15,903 rows. Rows with identical features but different prices put a floor under RMSE that no forest can remove. In the training file those rows differ by only about 4 ADR on average, so this floor is small next to the test RMSE of 15.4.
#
