import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, auc
import plotly.express as px
import streamlit as st


def plot_metric_comparison(comparison, metric):
    """Compare one performance metric across classification models."""

    df = comparison.copy()

    df = df.sort_values(metric, ascending=True)

    fig = px.bar(
        df,
        x=metric,
        y="Model",
        orientation="h",
        title=f"{metric} Comparison",
        text=metric,
        color=metric,
        color_continuous_scale="Blues",
        labels={metric: metric, "Model": "Model"},
    )

    fig.update_traces(
        texttemplate="%{text:.2%}",
        textposition="outside",
    )

    fig.update_layout(
        xaxis_tickformat=".0%",
        yaxis_title="",
        coloraxis_showscale=False,
        height=450,
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_multiple_metrics(comparison, metrics):
    """Compare multiple classification metrics across models."""

    df = comparison.melt(
        id_vars="Model",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score",
    )

    fig = px.bar(
        df,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Classification Metrics Comparison",
        labels={"Score": "Score"},
    )

    fig.update_layout(
        yaxis_tickformat=".0%",
        yaxis_title="Score",
        xaxis_title="",
        height=500,
        xaxis_tickangle=-35,
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_precision_recall(comparison):
    """Visualize the trade-off between precision and recall."""

    fig = px.scatter(
        comparison,
        x="Recall",
        y="Precision",
        text="Model",
        size="F1-score",
        color="F1-score",
        color_continuous_scale="Blues",
        title="Precision vs Recall",
        labels={
            "Recall": "Recall",
            "Precision": "Precision",
        },
    )

    fig.update_traces(
        textposition="top center",
    )

    fig.update_layout(
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
        height=500,
    )

    st.plotly_chart(fig, use_container_width=True)
    

def plot_confusion_matrix(y_test, y_pred):
    """Display the confusion matrix for a classification model."""

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Not Canceled", "Canceled"],
        y=["Not Canceled", "Canceled"],
        color_continuous_scale="Blues",
        title="Confusion Matrix",
        labels={
            "x": "Predicted",
            "y": "Actual",
            "color": "Count",
        },
    )

    fig.update_layout(
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        height=450,
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_roc_curve(y_test, y_prob):
    """Display the ROC curve for a classification model."""

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"ROC Curve (AUC = {roc_auc:.3f})",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier",
            line=dict(dash="dash"),
        )
    )

    fig.update_layout(
        title="Receiver Operating Characteristic (ROC) Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        height=500,
    )

    st.plotly_chart(fig, use_container_width=True)

