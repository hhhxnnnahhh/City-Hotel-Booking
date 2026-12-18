# Command: python -m streamlit run app/Home.py

import streamlit as st
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.model_selection.classification_models import get_best_classification_model
from src.model_selection.regression_models import get_best_regression_model
from src.model_selection.clustering_models import get_best_clustering_model

# Page configuration
st.set_page_config(
    page_title="City Hotel Booking ML",
    page_icon="🏨",
    layout="wide",
)

# Main title
st.title("🏨 City Hotel Booking Prediction System")

st.markdown("""
Welcome to the **City Hotel Booking ML Application**.

This application presents machine learning models developed using
the City Hotel Booking Demand dataset.

Explore model performance, compare algorithms, visualize results,
and make predictions.
""")

st.divider()

# Project overview
st.header("Machine Learning Tasks")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🎯 Classification")
    st.write("Predict whether a hotel booking will be canceled.")

with col2:
    st.subheader("📈 Regression")
    st.write("Predict the Average Daily Rate (ADR) of a booking.")

with col3:
    st.subheader("🔍 Clustering")
    st.write("Discover groups and patterns among hotel bookings.")

st.divider()

# Current model
best = get_best_classification_model()

st.header("Current Classification Model")

col1, col2 = st.columns(2)

with col1:
    st.metric("Best Model", best["name"])

with col2:
    st.metric("Best F1-score", f"{best['selection_score']:.2%}")

st.caption(
    f"The best classification model is selected based on its "
    f"recorded {best['selection_metric']}."
)

st.divider()

# Current regression model
regression_best = get_best_regression_model()

st.header("Current Regression Model")

col1, col2 = st.columns(2)

with col1:
    st.metric("Best Model", regression_best["name"])

with col2:
    st.metric("Best CV RMSE", f"{regression_best['selection_score']:.4f}")

st.caption(
    f"The best regression model is selected based on its "
    f"lowest recorded {regression_best['selection_metric']}."
)

st.divider()

# Current clustering model
clustering_best = get_best_clustering_model()

st.header("Current Clustering Model")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Best Model", clustering_best["name"])

with col2:
    st.metric("Silhouette Score", f"{clustering_best['selection_score']:.4f}")

with col3:
    st.metric("Number of Clusters", clustering_best["metrics"]["Number of Clusters"])

st.caption(
    f"The best clustering model is selected based on its "
    f"recorded {clustering_best['selection_metric']}, "
    f"subject to the cluster-balance requirement."
)

st.divider()

st.markdown("""
**Project:** City Hotel Booking Demand Analysis

**Framework:** Python · Scikit-learn · Streamlit

Use the navigation menu on the left to explore the application.
""")
