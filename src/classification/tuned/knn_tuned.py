from pathlib import Path
import sys
import time

import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification.preprocessing import (
    prepare_classification_data,
    linear_preprocessor,
)

ARTIFACT_DIR = ROOT / "artifacts" / "classification"
OUTPUT_DIR = ROOT / "outputs" / "classification" / "knn" / "tuned"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def train_tuned_knn():

    # load the data, split into train and test
    X_train, X_test, y_train, y_test = prepare_classification_data()

    # preprocessing + model together, so cross-validation doesn't leak
    pipeline = Pipeline([
        ("preprocessor", linear_preprocessor()),
        ("classifier", KNeighborsClassifier()),
    ])

    # settings to try (knn has no class_weight option)
    param_grid = {
        "classifier__n_neighbors": [5, 15, 31, 51],
        "classifier__weights": ["uniform", "distance"],
        "classifier__p": [1, 2],
    }

    # 5-fold cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # try every combination, keep the best F1
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    # run the search and time it
    print("\nTuning K-Nearest Neighbors...")
    start_time = time.perf_counter()
    grid_search.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time

    # best settings, retrained on all the training data
    best_model = grid_search.best_estimator_

    print("\n===== Best K-Nearest Neighbors Configuration =====")
    print("Best Parameters:", grid_search.best_params_)
    print(f"Best CV F1-score: {grid_search.best_score_:.4f}")

    # predict on the test data (y_prob = chance it's canceled)
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    results = {
        "Model": "Tuned K-Nearest Neighbors",
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "Best CV F1-score": grid_search.best_score_,
        "Training Time (seconds)": training_time,
    }

    print("\n===== Tuned K-Nearest Neighbors Results =====")
    for metric, value in results.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)

    report = classification_report(y_test, y_pred, zero_division=0)
    print("\nClassification Report:")
    print(report)

    # save the model
    model_path = ARTIFACT_DIR / "knn_tuned.joblib"
    joblib.dump(best_model, model_path)

    # save the results
    results_path = OUTPUT_DIR / "results.csv"
    pd.DataFrame([results]).to_csv(results_path, index=False)

    # save the confusion matrix and report
    cm_df = pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"],
    )
    cm_df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    report_path = OUTPUT_DIR / "classification_report.txt"
    with open(report_path, "w") as file:
        file.write(report)

    # save the best settings and every combination tried
    params_path = OUTPUT_DIR / "best_parameters.txt"
    with open(params_path, "w") as file:
        file.write(f"Best parameters: {grid_search.best_params_}\n")
        file.write(f"Best CV F1-score: {grid_search.best_score_:.4f}\n")
        file.write(f"Training time: {training_time:.2f} seconds\n")

    cv_results_path = OUTPUT_DIR / "cv_results.csv"
    pd.DataFrame(grid_search.cv_results_).to_csv(cv_results_path, index=False)

    print("\nFiles saved successfully:")
    print("Model:", model_path)
    print("Results:", results_path)
    print("Confusion matrix:", OUTPUT_DIR / "confusion_matrix.csv")
    print("Classification report:", report_path)
    print("Best parameters:", params_path)
    print("CV results:", cv_results_path)

    return best_model, results


if __name__ == "__main__":
    train_tuned_knn()
