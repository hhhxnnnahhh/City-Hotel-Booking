
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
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


# Save visualizations here
OUTPUT_DIR = ROOT / "outputs" / "classification" / "PCA"


def pca_preprocessor():

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=MIN_CATEGORY_FREQ,
            sparse_output=False,
        )),
    ])

    return ColumnTransformer([
        ("num", numerical_pipeline, NUMERICAL_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def plot_explained_variance(pca):
    """Plot the variance explained by each retained component."""

    variances = pca.explained_variance_ratio_
    components = np.arange(1, len(variances) + 1)

    plt.figure(figsize=(10, 6))

    plt.bar(components, variances * 100)

    plt.xlabel("Principal Component")
    plt.ylabel("Explained Variance (%)")
    plt.title("Explained Variance per Principal Component")

    plt.xticks(components)
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "explained_variance.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_cumulative_variance(pca):
    """Plot cumulative explained variance and the 95% threshold."""

    cumulative = np.cumsum(pca.explained_variance_ratio_)
    components = np.arange(1, len(cumulative) + 1)

    selected_components = pca.n_components_

    plt.figure(figsize=(10, 6))

    plt.plot(
        components,
        cumulative * 100,
        marker="o",
        markersize=5,
    )

    plt.axhline(
        y=95,
        linestyle="--",
        label="95% variance threshold",
    )

    plt.axvline(
        x=selected_components,
        linestyle=":",
        label=f"{selected_components} selected components",
    )

    plt.scatter(
        selected_components,
        cumulative[-1] * 100,
        s=80,
        zorder=3,
        label=f"{cumulative[-1] * 100:.2f}% retained",
    )

    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance (%)")
    plt.title("Cumulative Explained Variance")

    plt.xticks(components)
    plt.ylim(0, 105)
    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "cumulative_explained_variance.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_pca_2d(X_train_prepared, X_test_prepared, y_test):
    """Visualize test samples using the first two principal components."""

    pca_2d = PCA(n_components=2)

    # Fit only on training data to prevent data leakage
    pca_2d.fit(X_train_prepared)

    X_test_2d = pca_2d.transform(X_test_prepared)

    plt.figure(figsize=(10, 7))

    y_values = np.asarray(y_test)

    for class_value, label in [
        (0, "Not Canceled"),
        (1, "Canceled"),
    ]:
        mask = y_values == class_value

        plt.scatter(
            X_test_2d[mask, 0],
            X_test_2d[mask, 1],
            alpha=0.4,
            s=12,
            label=label,
        )

    plt.xlabel(
        f"PC1 ({pca_2d.explained_variance_ratio_[0] * 100:.2f}% variance)"
    )
    plt.ylabel(
        f"PC2 ({pca_2d.explained_variance_ratio_[1] * 100:.2f}% variance)"
    )

    plt.title("PCA Projection of Hotel Booking Cancellation Data")
    plt.legend()
    plt.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "pca_2d_scatter.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = prepare_classification_data()

    preprocessor = pca_preprocessor()

    # Fit preprocessing using training data only
    X_train_prepared = preprocessor.fit_transform(X_train)
    X_test_prepared = preprocessor.transform(X_test)

    print("\nPREPROCESSING RESULTS")
    print("---------------------")
    print("Original training features:", X_train.shape[1])
    print("Features after preprocessing:", X_train_prepared.shape[1])

    # Fit PCA on training data only
    pca = PCA(n_components=0.95)

    X_train_pca = pca.fit_transform(X_train_prepared)
    X_test_pca = pca.transform(X_test_prepared)

    print("\nPCA RESULTS")
    print("-----------")
    print("Number of retained components:", pca.n_components_)
    print("Original feature count:", X_train_prepared.shape[1])
    print("Reduced feature count:", X_train_pca.shape[1])
    print(
        "Total explained variance:",
        round(sum(pca.explained_variance_ratio_), 4),
    )

    print("\nEXPLAINED VARIANCE PER COMPONENT")
    print("--------------------------------")
    for i, variance in enumerate(pca.explained_variance_ratio_, start=1):
        print(f"PC{i}: {variance:.4f}")

    print("\nCUMULATIVE EXPLAINED VARIANCE")
    print("----------------------------")
    cumulative = pca.explained_variance_ratio_.cumsum()

    for i, variance in enumerate(cumulative, start=1):
        print(f"First {i} components: {variance:.4f}")

    # Generate visualizations
    plot_explained_variance(pca)
    plot_cumulative_variance(pca)
    plot_pca_2d(X_train_prepared, X_test_prepared, y_test)

    print("\nVISUALIZATIONS SAVED")
    print("--------------------")
    print("Output directory:", OUTPUT_DIR)
    print("- explained_variance.png")
    print("- cumulative_explained_variance.png")
    print("- pca_2d_scatter.png")


if __name__ == "__main__":
    main()
