import streamlit as st
import sys
from pathlib import Path
from app.components.plots import (
    plot_metric_comparison,
    plot_multiple_metrics,
    plot_precision_recall,
    plot_confusion_matrix,
    plot_roc_curve,
)
import pandas as pd

from src.classification.preprocessing import (
    prepare_classification_data,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)
# Add project root to Python path
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.model_selection.classification_models import (
    get_best_classification_model,
    get_classification_comparison,
)

# Page configuration
st.set_page_config(
    page_title="Classification",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 Booking Cancellation Classification")

st.markdown("""
Explore the classification models developed to predict
whether a hotel booking will be canceled.
""")

st.divider()

# Load model information
try:
    best = get_best_classification_model()
    comparison = get_classification_comparison()

    st.header("Best Performing Model")

    st.subheader(best["name"])

    st.caption(
        f"Selected based on {best['selection_metric']}"
    )

    # Display metrics
    metrics = best["metrics"]

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
    col2.metric("Precision", f"{metrics['Precision']:.2%}")
    col3.metric("Recall", f"{metrics['Recall']:.2%}")
    col4.metric("F1-score", f"{metrics['F1-score']:.2%}")
    col5.metric("ROC-AUC", f"{metrics['ROC-AUC']:.2%}")

    st.divider()

    # Model comparison table
    st.header("Model Performance Comparison")

    display_comparison = comparison.drop(columns=["Artifact"])

    st.dataframe(
        display_comparison.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-score": "{:.2%}",
            "ROC-AUC": "{:.2%}",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.divider()

    # Classification visualizations
    st.header("Model Performance Visualizations")

    st.subheader("F1-score Comparison")
    plot_metric_comparison(comparison, "F1-score")

    st.subheader("Multiple Metrics Comparison")
    plot_multiple_metrics(
        comparison,
        ["Accuracy", "Precision", "Recall", "F1-score"],
    )

    st.subheader("Precision vs Recall")
    plot_precision_recall(comparison)
    
    st.divider()

    st.header("Detailed Model Evaluation")

    # Load the existing test data
    X_train, X_test, y_train, y_test = prepare_classification_data()

    # Generate predictions using the saved best model
    best_model = best["model"]

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    plot_confusion_matrix(y_test, y_pred)

    # ROC Curve
    st.subheader("ROC Curve")
    plot_roc_curve(y_test, y_prob)
    
    
    st.divider()

    st.header("Predict Booking Cancellation")

    st.markdown("""
    Enter the booking details below to predict whether
    the booking is likely to be canceled.
    """)

    # Load available categories from the processed dataset
    data_path = ROOT / "data" / "processed" / "H2_clean.csv"
    dataset = pd.read_csv(data_path)

    # Features in the exact order expected by the model
    features = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

    input_data = {}

    with st.form("booking_prediction_form"):

        st.subheader("Booking Information")

        col1, col2 = st.columns(2)

        # Numerical inputs
        for i, feature in enumerate(NUMERICAL_FEATURES):

            column = col1 if i % 2 == 0 else col2

            with column:
                minimum = int(dataset[feature].min())
                maximum = int(dataset[feature].max())
                default = int(dataset[feature].median())

                if feature in ["IsRepeatedGuest", "has_agent", "has_company"]:
                    value = st.selectbox(
                        feature.replace("_", " "),
                        options=[0, 1],
                        format_func=lambda x: "Yes" if x == 1 else "No",
                    )
                else:
                    value = st.number_input(
                        feature.replace("_", " "),
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        step=1,
                    )

                input_data[feature] = value

        st.divider()
        st.subheader("Booking Categories")

        col1, col2 = st.columns(2)

        # Categorical inputs
        for i, feature in enumerate(CATEGORICAL_FEATURES):

            column = col1 if i % 2 == 0 else col2

            with column:
                options = sorted(
                    dataset[feature].dropna().unique().tolist()
                )

                input_data[feature] = st.selectbox(
                    feature.replace("_", " "),
                    options=options,
                )

        submitted = st.form_submit_button(
            "Predict Cancellation",
            use_container_width=True,
            type="primary",
        )

    # Make prediction
    if submitted:

        input_df = pd.DataFrame(
            [input_data],
            columns=features,
        )

        prediction = best["model"].predict(input_df)[0]

        probabilities = best["model"].predict_proba(input_df)[0]

        cancellation_probability = probabilities[1]

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("This booking is predicted to be CANCELED.")
        else:
            st.success("This booking is predicted NOT to be canceled.")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Cancellation Probability",
                f"{cancellation_probability:.2%}",
            )

        with col2:
            st.metric(
                "Non-Cancellation Probability",
                f"{probabilities[0]:.2%}",
            )

        st.progress(float(cancellation_probability))


except Exception as e:
    st.error(f"Could not load classification results: {e}")
