from pathlib import Path
import sys

import time

import matplotlib.pyplot as plt
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification.preprocessing import (
    prepare_classification_data,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    MIN_CATEGORY_FREQ,
)


def pca_preprocessor():

    numerical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=MIN_CATEGORY_FREQ,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        [
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def evaluate_model(name, model, X_train, X_test, y_train, y_test):

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1": f1_score(y_test, predictions),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "Training Time": training_time,
    }

    print(f"\n{name}")
    print("-" * 40)

    for metric, value in results.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    return results


OUTPUT_DIR = ROOT / "outputs" / "classification" / "PCA"


def plot_logistic_regression_comparison(original_results, pca_results):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

    original_values = [original_results[m] for m in metrics]
    pca_values = [pca_results[m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    plt.figure(figsize=(11, 6))

    plt.bar(
        x - width / 2,
        original_values,
        width,
        label="Original Features",
    )

    plt.bar(
        x + width / 2,
        pca_values,
        width,
        label="PCA Features",
    )

    plt.xlabel("Evaluation Metrics")
    plt.ylabel("Score")
    plt.title("Logistic Regression: Original Features vs PCA")

    plt.xticks(x, metrics)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "logistic_regression_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_logistic_regression_training_time(original_results, pca_results):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    labels = ["Original Features", "PCA Features"]

    times = [
        original_results["Training Time"],
        pca_results["Training Time"],
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(labels, times)

    plt.ylabel("Training Time (seconds)")
    plt.title("Logistic Regression: Training Time Comparison")

    for bar, value in zip(bars, times):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}s",
            ha="center",
            va="bottom",
        )

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "logistic_regression_training_time.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def main():

    X_train, X_test, y_train, y_test = prepare_classification_data()

    # Model 1: Original preprocessed features
    original_model = Pipeline(
        [
            ("preprocessor", pca_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    # Model 2: PCA-transformed features
    pca_model = Pipeline(
        [
            ("preprocessor", pca_preprocessor()),
            ("pca", PCA(n_components=0.95)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    original_results = evaluate_model(
        "Logistic Regression - Original Features",
        original_model,
        X_train,
        X_test,
        y_train,
        y_test,
    )

    pca_results = evaluate_model(
        "Logistic Regression - PCA Features",
        pca_model,
        X_train,
        X_test,
        y_train,
        y_test,
    )

    print("\nPCA INFORMATION")
    print("-" * 40)
    print("Original encoded features:", pca_model.named_steps["pca"].n_features_in_)
    print("Retained components:", pca_model.named_steps["pca"].n_components_)
    print(
        "Explained variance:",
        round(
            pca_model.named_steps["pca"].explained_variance_ratio_.sum(),
            4,
        ),
    )

    print("\nFINAL COMPARISON")
    print("-" * 70)

    import pandas as pd

    comparison = pd.DataFrame(
        [
            original_results,
            pca_results,
        ]
    )

    print(comparison.to_string(index=False))

    # Generate comparison visualizations
    plot_logistic_regression_comparison(
        original_results,
        pca_results,
    )

    plot_logistic_regression_training_time(
        original_results,
        pca_results,
    )

    print("\nVisualizations saved successfully!")


if __name__ == "__main__":
    main()
