from pathlib import Path
import sys
import time
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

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

# Project root
ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification.preprocessing import (
    prepare_classification_data,
    linear_preprocessor,
)

# Output directories
ARTIFACT_DIR = ROOT / "artifacts" / "classification"

OUTPUT_DIR = (
    ROOT / "outputs" / "classification"
    / "logistic_regression" / "tuned"
)

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def train_tuned_logistic_regression():

    # 1. Load and split the data
    X_train, X_test, y_train, y_test = prepare_classification_data()

    # 2. Build the pipeline
    pipeline = Pipeline([
        ("preprocessor", linear_preprocessor()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        )),
    ])

    # 3. Define hyperparameter search space
    param_grid = {
        "classifier__C": [0.01, 0.1, 1, 10, 100],
        "classifier__class_weight": [None, "balanced"],
    } 

    # 4. Configure cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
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

    # 6. Perform hyperparameter tuning
    print("\nTuning Logistic Regression...")

    start_time = time.perf_counter()

    grid_search.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    # 7. Get the best model
    best_model = grid_search.best_estimator_

    print("\n===== Best Logistic Regression Configuration =====")
    print("Best Parameters:", grid_search.best_params_)
    print("Best CV F1-score:", round(grid_search.best_score_, 4))

    # 8. Generate test predictions
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    # 9. Calculate evaluation metrics
    results = {
        "Model": "Logistic Regression (Tuned)",
        "Best CV F1": grid_search.best_score_,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "Training Time (seconds)": training_time,
    }

    print("\n===== Tuned Logistic Regression Results =====")

    for metric, value in results.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    # 10. Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    # 11. Classification report
    report_result = classification_report(
        y_test,
        y_pred,
        zero_division=0,
        output_dict=False
    )

    report = str(report_result)

    print("\nClassification Report:")
    print(report)

    # 12. Save the optimized model
    model_path = ARTIFACT_DIR / "logistic_regression_tuned.joblib"

    joblib.dump(best_model, model_path)

    # 13. Save evaluation results
    pd.DataFrame([results]).to_csv(
        OUTPUT_DIR / "results.csv",
        index=False
    )

    # Save confusion matrix
    cm_df = pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    )

    cm_df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    # Save classification report
    with open(OUTPUT_DIR / "classification_report.txt", "w") as file:
        file.write(report)

    # Save best hyperparameters
    with open(OUTPUT_DIR / "best_parameters.txt", "w") as file:
        file.write(f"Best parameters: {grid_search.best_params_}\n")
        file.write(f"Best CV F1-score: {grid_search.best_score_:.4f}\n")
        file.write(f"Training time: {training_time:.2f} seconds\n")

    # Save all cross-validation results
    pd.DataFrame(grid_search.cv_results_).to_csv(
        OUTPUT_DIR / "cv_results.csv",
        index=False
    )

    print("\nFiles saved successfully:")
    print("Model:", model_path)
    print("Results:", OUTPUT_DIR / "results.csv")
    print("Confusion matrix:", OUTPUT_DIR / "confusion_matrix.csv")
    print("Classification report:", OUTPUT_DIR / "classification_report.txt")
    print("Best parameters:", OUTPUT_DIR / "best_parameters.txt")
    print("CV results:", OUTPUT_DIR / "cv_results.csv")

    return best_model, results


if __name__ == "__main__":
    train_tuned_logistic_regression()
