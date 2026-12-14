from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# let python find the src folder
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification.PCA.pca_exploration import pca_preprocessor
from src.classification.preprocessing import prepare_classification_data

OUTPUT_DIR = ROOT / "outputs" / "classification" / "PCA"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_model():
    # same settings as the gradient boosting baseline
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=42)


def evaluate_model(name, model, X_train, X_test, y_train, y_test):

    # train and time it
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time

    # predict on the test data (probabilities = chance it's canceled)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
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


def plot_comparison(original_results, pca_results):

    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    original_values = [original_results[m] for m in metrics]
    pca_values = [pca_results[m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    plt.figure(figsize=(11, 6))
    plt.bar(x - width / 2, original_values, width, label="Original Features")
    plt.bar(x + width / 2, pca_values, width, label="PCA Features")

    plt.xlabel("Evaluation Metrics")
    plt.ylabel("Score")
    plt.title("Gradient Boosting: Original Features vs PCA")
    plt.xticks(x, metrics)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "gradient_boosting_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_training_time(original_results, pca_results):

    labels = ["Original Features", "PCA Features"]
    times = [original_results["Training Time"], pca_results["Training Time"]]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, times)

    plt.ylabel("Training Time (seconds)")
    plt.title("Gradient Boosting: Training Time Comparison")

    # write the time on top of each bar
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
    plt.savefig(OUTPUT_DIR / "gradient_boosting_training_time.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():

    # load the data, split into train and test
    X_train, X_test, y_train, y_test = prepare_classification_data()

    # model 1: original features
    original_model = Pipeline([
        ("preprocessor", pca_preprocessor()),
        ("classifier", build_model()),
    ])

    # model 2: PCA features, keeping 95% of the variance
    # the only difference from model 1 is the PCA step
    pca_model = Pipeline([
        ("preprocessor", pca_preprocessor()),
        ("pca", PCA(n_components=0.95)),
        ("classifier", build_model()),
    ])

    original_results = evaluate_model(
        "Gradient Boosting - Original Features",
        original_model,
        X_train, X_test, y_train, y_test,
    )

    pca_results = evaluate_model(
        "Gradient Boosting - PCA Features",
        pca_model,
        X_train, X_test, y_train, y_test,
    )

    pca = pca_model.named_steps["pca"]

    print("\nPCA INFORMATION")
    print("-" * 40)
    print("Original encoded features:", pca.n_features_in_)
    print("Retained components:", pca.n_components_)
    print("Explained variance:", round(pca.explained_variance_ratio_.sum(), 4))

    print("\nFINAL COMPARISON")
    print("-" * 70)
    comparison = pd.DataFrame([original_results, pca_results])
    print(comparison.to_string(index=False))

    # save the table and the charts
    comparison.to_csv(OUTPUT_DIR / "gradient_boosting_pca_comparison.csv", index=False)
    plot_comparison(original_results, pca_results)
    plot_training_time(original_results, pca_results)

    print("\nResults and visualizations saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
