
from pathlib import Path
import sys
import time

import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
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
    tree_preprocessor,
)

ARTIFACT_DIR = ROOT / "artifacts" / "classification"
OUTPUT_DIR = ROOT / "outputs" / "classification" / "decision_tree" / "tuned"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def train_tuned_decision_tree():

    # 1. Load and split the data
    X_train, X_test, y_train, y_test = prepare_classification_data()

    # 2. Build the pipeline
    pipeline = Pipeline([
        ("preprocessor", tree_preprocessor()),
        ("classifier", DecisionTreeClassifier(random_state=42)),
    ])

    # 3. Define the hyperparameter search space
    param_grid = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [10, 20, None],
        "classifier__min_samples_split": [2, 10],
        "classifier__min_samples_leaf": [1, 5],
        "classifier__class_weight": [None, "balanced"],
    }

    # 4. Configure cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    # 5. Configure GridSearchCV
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    # 6. Find the best configuration
    print("\nTuning Decision Tree...")
    start_time = time.perf_counter()

    grid_search.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    best_model = grid_search.best_estimator_

    print("\n===== Best Decision Tree Configuration =====")
    print("Best Parameters:", grid_search.best_params_)
    print(f"Best CV F1-score: {grid_search.best_score_:.4f}")

    # 7. Evaluate the best model on the test set
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    results = {
        "Model": "Tuned Decision Tree",
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "Best CV F1-score": grid_search.best_score_,
        "Training Time (seconds)": training_time,
    }

    print("\n===== Tuned Decision Tree Results =====")

    for metric, value in results.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    # 8. Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    # 9. Classification report
    report = classification_report(
        y_test,
        y_pred,
        zero_division=0,
    )

    print("\nClassification Report:")
    print(report)

    # 10. Save the tuned model
    model_path = ARTIFACT_DIR / "decision_tree_tuned.joblib"
    joblib.dump(best_model, model_path)

    # 11. Save evaluation results
    results_path = OUTPUT_DIR / "results.csv"
    pd.DataFrame([results]).to_csv(results_path, index=False)

    # 12. Save confusion matrix
    cm_df = pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"],
    )

    cm_df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    # 13. Save classification report
    report_path = OUTPUT_DIR / "classification_report.txt"

    with open(report_path, "w") as file:
        file.write(report)

    # 14. Save best parameters
    params_path = OUTPUT_DIR / "best_parameters.txt"

    with open(params_path, "w") as file:
        file.write(str(grid_search.best_params_))
        file.write(f"\nBest CV F1-score: {grid_search.best_score_:.4f}")

    # 15. Save cross-validation results
    cv_results_path = OUTPUT_DIR / "cv_results.csv"

    pd.DataFrame(grid_search.cv_results_).to_csv(
        cv_results_path,
        index=False,
    )

    print("\nFiles saved successfully:")
    print("Model:", model_path)
    print("Results:", results_path)
    print("Confusion matrix:", OUTPUT_DIR / "confusion_matrix.csv")
    print("Classification report:", report_path)
    print("Best parameters:", params_path)
    print("CV results:", cv_results_path)

    return best_model, results


if __name__ == "__main__":
    train_tuned_decision_tree()
