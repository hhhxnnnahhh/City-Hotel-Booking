"""XGBoost Regressor for ADR (City Hotel H2) - baseline, tuning, test evaluation, inference.

One file, two uses:

* import it     ->  from src.regression.xgboost_model import run_baseline, run_tune, run_evaluate, predict_adr
* run it (CLI)  ->  python -m src.regression.xgboost_model <command>      (from the project root)
                    python src/regression/xgboost_model.py <command>

Commands (run in this order):
    check      pre-flight checks on the saved preprocessing artifacts (never reads test targets)
    baseline   5-fold GroupKFold CV of the untuned model, then fit it on the full train set
    tune       RandomizedSearchCV (multi-metric, refit="rmse"), tuned CV tables, baseline-vs-tuned CV table
    evaluate   the ONLY step that reads test targets: scores both fitted pipelines on the locked test set
    predict    predict ADR for one booking with a saved pipeline (--example or --input booking.json)
    all        check -> baseline -> tune -> evaluate

Protocol (same as the rest of the regression work):
    * prediction point = booking creation; features come from preprocessing_config.json / preprocessor_tree.joblib
    * profile "tree": no scaling, no log, one-hot keeping all levels, raw ADR target (no target transform)
    * the saved preprocessor is only a TEMPLATE: it is cloned (unfitted) so it is re-fitted inside every CV fold
    * GroupKFold(5), groups = dup_group (identical-row sets); the same CV object is used for every model
    * metrics are on the original ADR scale: MAE, RMSE, R2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", message="Found unknown categories")

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
SEED = 42
MODEL_NAME = "xgboost"
TARGET = "ADR"
GROUP_COL = "dup_group"
# Stored as numbers in the CSV but treated as categories by the preprocessor (see preprocessing notebook, section 4)
STR_COLS = ["arrival_month", "arrival_dow", "Agent"]
YEAR_RANGE = (2015, 2017)  # ArrivalDateYear is a feature (price trend): trees cannot extrapolate outside it

ROOT = Path(__file__).resolve().parents[2]
METRICS = ["MAE", "RMSE", "R2"]
_SK = {"MAE": "mae", "RMSE": "rmse", "R2": "r2"}  # scorer keys used by scikit-learn
SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
_SIGN = {"mae": -1, "rmse": -1, "r2": 1}  # neg_* scorers are flipped back to positive values

# Search space (parameter names carry the "model__" prefix = the Pipeline step name)
SEARCH_SPACE = {
    "model__n_estimators": randint(200, 1000),          # 200..999 boosting rounds
    "model__learning_rate": loguniform(0.02, 0.2),       # shrinkage; trades off against n_estimators
    "model__max_depth": randint(3, 11),                  # 3..10 tree depth
    "model__min_child_weight": randint(1, 11),           # 1..10 minimum hessian per leaf (regularises)
    "model__subsample": uniform(0.6, 0.4),               # 0.6..1.0 row sampling per tree
    "model__colsample_bytree": uniform(0.5, 0.5),        # 0.5..1.0 column sampling per tree
    "model__reg_lambda": loguniform(0.1, 10),            # L2 penalty
    "model__reg_alpha": loguniform(1e-3, 1),             # L1 penalty
}
SEARCH_SPACE_TEXT = {
    "model__n_estimators": "randint(200, 1000)",
    "model__learning_rate": "loguniform(0.02, 0.2)",
    "model__max_depth": "randint(3, 11)",
    "model__min_child_weight": "randint(1, 11)",
    "model__subsample": "uniform(0.6, 1.0)",
    "model__colsample_bytree": "uniform(0.5, 1.0)",
    "model__reg_lambda": "loguniform(0.1, 10)",
    "model__reg_alpha": "loguniform(1e-3, 1)",
}

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}


# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
@dataclass
class Paths:
    data_dir: Path = ROOT / "data" / "processed" / "linreg"
    artifacts_dir: Path = ROOT / "artifacts" / "regression"
    out_dir: Path = ROOT / "outputs" / "regression"

    def __post_init__(self):
        self.data_dir, self.artifacts_dir, self.out_dir = map(Path, (self.data_dir, self.artifacts_dir, self.out_dir))

    train_csv = property(lambda s: s.data_dir / "train_raw_features.csv")
    test_csv = property(lambda s: s.data_dir / "test_raw_features.csv")
    template = property(lambda s: s.data_dir / "preprocessor_tree.joblib")
    prep_config = property(lambda s: s.data_dir / "preprocessing_config.json")
    baseline_pipe = property(lambda s: s.artifacts_dir / f"{MODEL_NAME}_baseline_pipeline.joblib")
    tuned_pipe = property(lambda s: s.artifacts_dir / f"{MODEL_NAME}_tuned_pipeline.joblib")
    baseline_cv = property(lambda s: s.out_dir / f"{MODEL_NAME}_baseline_cv.csv")
    tuned_cv = property(lambda s: s.out_dir / f"{MODEL_NAME}_tuned_cv.csv")
    cv_comparison = property(lambda s: s.out_dir / f"{MODEL_NAME}_cv_comparison.csv")
    search_results = property(lambda s: s.out_dir / f"{MODEL_NAME}_randomized_search_results.csv")
    tuned_config = property(lambda s: s.out_dir / f"{MODEL_NAME}_tuned_config.json")
    test_comparison = property(lambda s: s.out_dir / f"{MODEL_NAME}_test_comparison.csv")
    run_info = property(lambda s: s.out_dir / f"{MODEL_NAME}_run_info.json")

    def make_dirs(self):
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------
def load_split(path) -> pd.DataFrame:
    """Read a saved split exactly like the preprocessing notebook did.

    keep_default_na=False: otherwise the string "None" (no agent) becomes NaN and Agent turns into a float.
    arrival_month / arrival_dow / Agent are cast back to str because the preprocessor treats them as categories.
    """
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    for c in STR_COLS:
        df[c] = df[c].astype(str)
    return df


def load_template(paths: Paths) -> Pipeline | object:
    """Return an UNFITTED copy of preprocessor_tree (configuration only; it is re-fitted inside every fold)."""
    return clone(joblib.load(paths.template))


def feature_columns(prep) -> list[str]:
    """Model input columns. A fitted preprocessor knows them; an unfitted clone does not, so read its spec."""
    if hasattr(prep, "feature_names_in_"):
        return list(prep.feature_names_in_)
    cols: list[str] = []
    for _, _, c in prep.transformers:
        cols += [c] if isinstance(c, str) else list(c)
    return cols


def load_train(paths: Paths, template):
    df = load_split(paths.train_csv)
    cols = feature_columns(template)
    return df[cols], df[TARGET], df[GROUP_COL]


def make_cv() -> GroupKFold:
    """GroupKFold is deterministic (no shuffle), so every model sees exactly the same folds."""
    return GroupKFold(n_splits=5)


def build_pipeline(template, **model_params) -> Pipeline:
    model = xgboost.XGBRegressor(tree_method="hist", random_state=SEED, n_jobs=-1, **model_params)
    return Pipeline([("preprocessor", clone(template)), ("model", model)])


# --------------------------------------------------------------------------------------
# Metrics / tables
# --------------------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def cv_table(val: dict, train: dict, fit_time=None, score_time=None,
             mean_fit_time=None, mean_score_time=None) -> pd.DataFrame:
    """Fold rows + mean + std (std uses ddof=0, like the preprocessing notebook)."""
    n = len(val["MAE"])
    data = {f"val_{m}": val[m] for m in METRICS}
    data.update({f"train_{m}": train[m] for m in METRICS})
    data["fit_time_s"] = list(fit_time) if fit_time is not None else [np.nan] * n
    data["score_time_s"] = list(score_time) if score_time is not None else [np.nan] * n
    df = pd.DataFrame(data, index=[f"fold_{i + 1}" for i in range(n)])
    mean, std = df.mean(), df.std(ddof=0)
    if mean_fit_time is not None:   # RandomizedSearchCV only stores mean times
        mean["fit_time_s"], mean["score_time_s"] = mean_fit_time, mean_score_time
    df.loc["mean"], df.loc["std"] = mean, std
    return df.rename_axis("fold").reset_index()


def _update_run_info(paths: Paths, section: str, info: dict):
    paths.make_dirs()
    cur = json.loads(paths.run_info.read_text()) if paths.run_info.exists() else {}
    cur[section] = info
    cur["versions"] = {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}
    paths.run_info.write_text(json.dumps(cur, indent=2, default=_py))


def _py(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _show(title: str, df: pd.DataFrame):
    print(f"\n{title}")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


# --------------------------------------------------------------------------------------
# Stage 0 - pre-flight check (does not read test targets)
# --------------------------------------------------------------------------------------
def run_check(paths: Paths) -> None:
    for p in (paths.train_csv, paths.test_csv, paths.template):
        assert p.exists(), f"missing file: {p}"
    template = load_template(paths)
    cols = feature_columns(template)
    train = load_split(paths.train_csv)
    test_cols = list(pd.read_csv(paths.test_csv, nrows=0).columns)  # header only: no test targets are read
    assert TARGET in train.columns and GROUP_COL in train.columns, "train file needs ADR and dup_group"
    assert GROUP_COL not in test_cols, "test file must not carry dup_group"
    assert not {TARGET, GROUP_COL} & set(cols), "ADR / dup_group must not be model inputs"
    assert set(cols) <= set(train.columns) and set(cols) <= set(test_cols), "feature columns missing from a split"
    assert train[cols].isna().sum().sum() == 0, "NaNs in train features (was the file read with keep_default_na=False?)"
    print(f"train {train.shape} | {len(cols)} model inputs | groups: {train[GROUP_COL].nunique()} "
          f"(largest {train[GROUP_COL].value_counts().iloc[0]} rows)")
    print(f"preprocessor: {type(template).__name__} (cloned, unfitted) | scikit-learn {sklearn.__version__} | "
          f"xgboost {xgboost.__version__}")
    print("inputs:", cols)
    print("OK - ADR and dup_group are excluded from the features; the test file was not read beyond its header.")


# --------------------------------------------------------------------------------------
# Stage 1 - baseline: CV, then fit on the full train set
# --------------------------------------------------------------------------------------
def run_baseline(paths: Paths) -> pd.DataFrame:
    paths.make_dirs()
    template = load_template(paths)
    X, y, g = load_train(paths, template)
    pipe = build_pipeline(template)

    res = cross_validate(pipe, X, y, groups=g, cv=make_cv(), scoring=SCORING,
                         return_train_score=True, n_jobs=1)
    val = {m: list(_SIGN[_SK[m]] * res[f"test_{_SK[m]}"]) for m in METRICS}
    trn = {m: list(_SIGN[_SK[m]] * res[f"train_{_SK[m]}"]) for m in METRICS}
    table = cv_table(val, trn, res["fit_time"], res["score_time"])
    table.round(4).to_csv(paths.baseline_cv, index=False)
    _show("Baseline XGBoost - GroupKFold(5) CV", table)

    final = clone(pipe)  # cross_validate fits clones, so the original is still unfitted
    t0 = time.perf_counter()
    final.fit(X, y)
    fit_s = time.perf_counter() - t0
    joblib.dump(final, paths.baseline_pipe, compress=3)
    _update_run_info(paths, "baseline", {"full_train_fit_s": fit_s, "cv_mean_fit_s": float(np.mean(res["fit_time"])),
                                         "params": "library defaults (tree_method=hist, random_state=42)"})
    print(f"\nBaseline fitted on the full train set in {fit_s:.1f}s -> {paths.baseline_pipe}")
    return table


# --------------------------------------------------------------------------------------
# Stage 2 - tuning
# --------------------------------------------------------------------------------------
def run_tune(paths: Paths, n_iter: int = 40, verbose: int = 2) -> RandomizedSearchCV:
    paths.make_dirs()
    if not paths.baseline_cv.exists():
        print("No baseline CV table found - running the baseline first.")
        run_baseline(paths)
    template = load_template(paths)
    X, y, g = load_train(paths, template)
    cv = make_cv()
    k = cv.get_n_splits()

    search = RandomizedSearchCV(
        estimator=build_pipeline(template), param_distributions=SEARCH_SPACE, n_iter=n_iter,
        scoring=SCORING, refit="rmse", cv=cv, n_jobs=1, verbose=verbose,
        random_state=SEED, return_train_score=True)
    print(f"{n_iter} configurations x {k} folds = {n_iter * k} CV fits + 1 refit = {n_iter * k + 1} fits")
    t0 = time.perf_counter()
    search.fit(X, y, groups=g)  # refit=True -> best_estimator_ is already fitted on the full train set
    total_s = time.perf_counter() - t0

    cvr, i = search.cv_results_, search.best_index_
    pick = lambda split, m: [_SIGN[_SK[m]] * cvr[f"split{f}_{split}_{_SK[m]}"][i] for f in range(k)]
    val = {m: pick("test", m) for m in METRICS}
    trn = {m: pick("train", m) for m in METRICS}
    table = cv_table(val, trn, mean_fit_time=cvr["mean_fit_time"][i], mean_score_time=cvr["mean_score_time"][i])
    table.round(4).to_csv(paths.tuned_cv, index=False)
    _show("Tuned XGBoost (best configuration) - GroupKFold(5) CV", table)

    # all configurations, best first (scores flipped to positive)
    res = pd.DataFrame(cvr)
    for m in METRICS:
        res[f"val_{m}"] = _SIGN[_SK[m]] * res[f"mean_test_{_SK[m]}"]
        res[f"train_{m}"] = _SIGN[_SK[m]] * res[f"mean_train_{_SK[m]}"]
    res.sort_values("val_RMSE").round(5).to_csv(paths.search_results, index=False)

    # baseline vs tuned, validation + train means, all three metrics
    base = pd.read_csv(paths.baseline_cv).set_index("fold")
    tuned = table.set_index("fold")
    comp = pd.DataFrame({
        "baseline_val_mean": [base.loc["mean", f"val_{m}"] for m in METRICS],
        "baseline_val_std": [base.loc["std", f"val_{m}"] for m in METRICS],
        "tuned_val_mean": [tuned.loc["mean", f"val_{m}"] for m in METRICS],
        "tuned_val_std": [tuned.loc["std", f"val_{m}"] for m in METRICS],
        "baseline_train_mean": [base.loc["mean", f"train_{m}"] for m in METRICS],
        "tuned_train_mean": [tuned.loc["mean", f"train_{m}"] for m in METRICS],
    }, index=METRICS)
    comp["val_change"] = comp["tuned_val_mean"] - comp["baseline_val_mean"]
    comp.rename_axis("metric").reset_index().round(4).to_csv(paths.cv_comparison, index=False)
    _show("CV comparison: baseline vs tuned (validation folds; lower MAE/RMSE and higher R2 are better)",
          comp.rename_axis("metric").reset_index())
    print("\nNote: the tuned configuration was chosen on these same folds, so its CV score is slightly optimistic. "
          "The untouched test set gives the independent comparison.")

    joblib.dump(search.best_estimator_, paths.tuned_pipe, compress=3)
    prep_cfg = json.loads(paths.prep_config.read_text()) if paths.prep_config.exists() else {}
    paths.tuned_config.write_text(json.dumps({
        "model": "XGBRegressor", "preprocessing_profile": "tree", "preprocessing_config": prep_cfg,
        "cv": "GroupKFold(5), groups = dup_group", "optimisation_metric": "mean validation RMSE (refit='rmse')",
        "n_iter": n_iter, "search_space": SEARCH_SPACE_TEXT, "best_index": int(i),
        "best_params": search.best_params_, "best_cv_rmse": float(-search.best_score_), "seed": SEED,
    }, indent=2, default=_py))
    _update_run_info(paths, "tuned", {"search_total_s": total_s, "refit_s": float(search.refit_time_),
                                      "mean_cv_fit_s_best_config": float(cvr["mean_fit_time"][i]),
                                      "n_fits": n_iter * k + 1})
    print(f"\nBest params: {json.dumps(search.best_params_, default=_py)}")
    print(f"Search took {total_s / 60:.1f} min; refit {search.refit_time_:.1f}s -> {paths.tuned_pipe}")
    return search


# --------------------------------------------------------------------------------------
# Stage 3 - final test evaluation (the only place the test targets are read)
# --------------------------------------------------------------------------------------
def run_evaluate(paths: Paths) -> pd.DataFrame:
    for p in (paths.baseline_pipe, paths.tuned_pipe):
        assert p.exists(), f"{p} not found - run 'baseline' and 'tune' first"
    paths.make_dirs()
    baseline, tuned = joblib.load(paths.baseline_pipe), joblib.load(paths.tuned_pipe)
    cols = feature_columns(baseline.named_steps["preprocessor"])
    test = load_split(paths.test_csv)
    X_test, y_test = test[cols], test[TARGET]
    assert TARGET not in X_test.columns

    rows = []
    for name, pipe in [("Baseline XGBoost", baseline), ("Tuned XGBoost", tuned)]:
        pred = pipe.predict(X_test)  # raw features in -> fitted preprocessor -> fitted model; no fitting here
        rows.append({"model": name, **regression_metrics(y_test, pred), "n_test": len(y_test)})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(paths.test_comparison, index=False)
    _show("Final test-set comparison (same X_test for both models)", out)
    print("\nMAE: mean absolute error in ADR units (lower is better) | RMSE: penalises large misses more "
          "(lower is better) | R2: share of ADR variance explained (higher is better).")
    print("Tuning is not guaranteed to improve every metric. Do not change hyperparameters based on these numbers.")
    return out


# --------------------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------------------
def prepare_inputs(raw: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Turn booking fields into the model inputs. Accepts model features directly, or original source labels
    (ArrivalDateMonth, ArrivalDateDayOfMonth, StaysIn*Nights, Company, PreviousCancellations) from which the five
    derived columns are built with the same formulas as derive_features() in 03_linreg_preprocessing.ipynb."""
    df = raw.copy()
    if "arrival_month" not in df and "ArrivalDateMonth" in df:
        df["arrival_month"] = df["ArrivalDateMonth"].map(MONTHS)
    if "arrival_dow" not in df and {"ArrivalDateYear", "arrival_month", "ArrivalDateDayOfMonth"} <= set(df.columns):
        df["arrival_dow"] = pd.to_datetime(dict(year=df["ArrivalDateYear"], month=df["arrival_month"].astype(int),
                                                day=df["ArrivalDateDayOfMonth"])).dt.day_of_week
    if "total_nights" not in df and {"StaysInWeekendNights", "StaysInWeekNights"} <= set(df.columns):
        df["total_nights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    if "has_company" not in df and "Company" in df:
        df["has_company"] = (df["Company"].astype(str) != "None").astype(int)
    if "has_previous_cancellations" not in df and "PreviousCancellations" in df:
        df["has_previous_cancellations"] = (df["PreviousCancellations"] > 0).astype(int)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing booking fields: {missing}")
    df = df[cols].copy()
    for c in STR_COLS:
        df[c] = df[c].astype(str).str.replace(r"\.0$", "", regex=True)  # 9.0 -> "9"
    bad = df[~df["ArrivalDateYear"].between(*YEAR_RANGE)]
    if len(bad):
        raise ValueError(f"ArrivalDateYear must be within {YEAR_RANGE[0]}-{YEAR_RANGE[1]} (the training range)")
    return df


def load_pipeline(which: str = "tuned", paths: Paths | None = None):
    paths = paths or Paths()
    path = paths.tuned_pipe if which == "tuned" else paths.baseline_pipe
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run the 'baseline' / 'tune' commands first")
    return joblib.load(path)


def predict_adr(records, which: str = "tuned", paths: Paths | None = None) -> np.ndarray:
    """records: dict, list of dicts, or DataFrame of booking fields. Loads the saved pipeline (never retrains)."""
    pipe = load_pipeline(which, paths)
    df = pd.DataFrame([records]) if isinstance(records, dict) else pd.DataFrame(records)
    X = prepare_inputs(df, feature_columns(pipe.named_steps["preprocessor"]))
    return pipe.predict(X)


def run_predict(paths: Paths, which: str, example: bool, input_file: str | None) -> None:
    if example:
        template = load_template(paths)
        row = load_split(paths.train_csv)[feature_columns(template)].iloc[[0]]  # a TRAIN row, never a test row
        records = row.to_dict("records")[0]
    elif input_file:
        records = json.loads(Path(input_file).read_text())
    else:
        sys.exit("predict needs --example or --input booking.json")
    pred = predict_adr(records, which, paths)
    print("booking:", records)
    print(f"predicted ADR ({which} model): {pred[0]:.2f}")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    d = Paths()
    common.add_argument("--data-dir", default=d.data_dir, help="folder with the saved split + preprocessor")
    common.add_argument("--artifacts-dir", default=d.artifacts_dir, help="where fitted pipelines are saved")
    common.add_argument("--out-dir", default=d.out_dir, help="where result tables are saved")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check", parents=[common], help="pre-flight checks")
    sub.add_parser("baseline", parents=[common], help="baseline CV + full-train fit")
    t = sub.add_parser("tune", parents=[common], help="RandomizedSearchCV + tuned CV tables")
    t.add_argument("--n-iter", type=int, default=40)
    t.add_argument("--verbose", type=int, default=2)
    sub.add_parser("evaluate", parents=[common], help="final test-set evaluation (reads test targets)")
    p = sub.add_parser("predict", parents=[common], help="predict ADR for one booking")
    p.add_argument("--model", choices=["tuned", "baseline"], default="tuned")
    p.add_argument("--example", action="store_true", help="use the first training row")
    p.add_argument("--input", help="JSON file with one booking's fields")
    a = sub.add_parser("all", parents=[common], help="check -> baseline -> tune -> evaluate")
    a.add_argument("--n-iter", type=int, default=40)
    a.add_argument("--verbose", type=int, default=2)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    paths = Paths(args.data_dir, args.artifacts_dir, args.out_dir)
    if args.command == "check":
        run_check(paths)
    elif args.command == "baseline":
        run_baseline(paths)
    elif args.command == "tune":
        run_tune(paths, args.n_iter, args.verbose)
    elif args.command == "evaluate":
        run_evaluate(paths)
    elif args.command == "predict":
        run_predict(paths, args.model, args.example, args.input)
    elif args.command == "all":
        run_check(paths)
        run_baseline(paths)
        run_tune(paths, args.n_iter, args.verbose)
        run_evaluate(paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
