import sys
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# Project paths and imports
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clustering.preprocessing4_pca import (
    DATA_PATH,
    SELECTED_FEATURES,
)

from src.model_selection.clustering_models import (
    get_best_clustering_model,
    get_clustering_comparison,
)


# ============================================================
# Page configuration
# ============================================================

st.set_page_config(
    page_title="Clustering | City Hotel Booking",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Hotel Booking Clustering")

st.markdown(
    """
    Explore patterns and discover groups of similar hotel bookings
    using unsupervised machine learning.
    """
)

st.divider()


# ============================================================
# Load model, comparison, and dataset
# ============================================================

try:
    best = get_best_clustering_model()
    comparison = get_clustering_comparison()

    df = pd.read_csv(DATA_PATH)

    # Apply the exact saved preprocessing pipeline.
    X_processed = best["preprocessor"].transform(df[SELECTED_FEATURES])

    # Assign every existing booking to its cluster.
    labels = best["model"].predict(X_processed)

    # Keep the labels aligned with the original dataset.
    df = df.copy()
    df["Cluster"] = labels

except Exception as e:
    st.error(f"Unable to load clustering results: {e}")
    st.stop()


# ============================================================
# Best clustering model
# ============================================================

st.header("Best Clustering Model")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Best Model", best["name"])

with col2:
    st.metric(
        "Silhouette Score",
        f"{best['metrics']['Silhouette']:.4f}",
    )

with col3:
    st.metric(
        "Number of Clusters",
        best["metrics"]["Number of Clusters"],
    )

st.caption(
    "Official champion: Tuned K-Means using preprocessing4_pca "
    "(K=3). The smallest cluster represents 2.38% of bookings. "
    "It is retained because it represents a distinct high-risk "
    "business segment."
)

st.divider()


# ============================================================
# Model evaluation
# ============================================================

st.header("Model Evaluation")

metrics = best["metrics"]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Davies-Bouldin Index",
        f"{metrics['Davies-Bouldin']:.4f}",
        help="Lower values indicate better cluster separation.",
    )

with col2:
    st.metric(
        "Smallest Cluster",
        f"{metrics['Min Cluster %']:.2f}%",
    )

with col3:
    st.metric(
        "Largest Cluster",
        f"{metrics['Max Cluster %']:.2f}%",
    )

st.info(
    "The Silhouette Score measures cluster cohesion and separation. "
    "The Davies-Bouldin Index measures similarity between clusters. "
    "These are internal clustering metrics, not classification "
    "accuracy scores."
)

st.divider()


# ============================================================
# Model comparison
# ============================================================

st.header("Clustering Model Comparison")

st.write("Compare the clustering experiments using their internal evaluation metrics.")

display_columns = [
    "model",
    "n_clusters",
    "silhouette",
    "davies_bouldin",
    "min_cluster_pct",
    "max_cluster_pct",
]

available_columns = [col for col in display_columns if col in comparison.columns]

display_comparison = comparison[available_columns].copy()

display_comparison = display_comparison.rename(
    columns={
        "model": "Model",
        "n_clusters": "Clusters",
        "silhouette": "Silhouette",
        "davies_bouldin": "Davies-Bouldin",
        "min_cluster_pct": "Smallest Cluster %",
        "max_cluster_pct": "Largest Cluster %",
    }
)

st.dataframe(
    display_comparison.style.format(
        {
            "Silhouette": "{:.4f}",
            "Davies-Bouldin": "{:.4f}",
            "Smallest Cluster %": "{:.2f}%",
            "Largest Cluster %": "{:.2f}%",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

st.divider()


# ============================================================
# Cluster distribution
# ============================================================

st.header("Cluster Distribution")

st.write(
    "Distribution of the 53,035 deduplicated hotel bookings across the three clusters."
)

cluster_counts = df["Cluster"].value_counts().sort_index()

distribution = pd.DataFrame(
    {
        "Cluster": [f"Cluster {cluster}" for cluster in cluster_counts.index],
        "Number of Bookings": cluster_counts.values,
        "Percentage": (cluster_counts.values / len(df) * 100),
    }
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Number of Bookings")

    fig = px.bar(
        distribution,
        x="Cluster",
        y="Number of Bookings",
        text="Number of Bookings",
        title="Bookings per Cluster",
    )

    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Cluster Proportions")

    fig = px.pie(
        distribution,
        names="Cluster",
        values="Number of Bookings",
        hole=0.4,
        title="Percentage of Bookings per Cluster",
    )

    st.plotly_chart(fig, use_container_width=True)

st.subheader("Cluster Statistics")

st.dataframe(
    distribution.style.format(
        {
            "Number of Bookings": "{:,}",
            "Percentage": "{:.2f}%",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

st.divider()


# ============================================================
# Cluster profiling
# ============================================================

st.header("Cluster Profiling")

st.write(
    "Analyze the characteristics of bookings assigned to "
    "each cluster. These features are used for interpretation "
    "after clustering."
)


# ------------------------------------------------------------
# Numerical profiling
# ------------------------------------------------------------

st.subheader("Numerical Features")

numerical_features = [
    "LeadTime",
    "ADR",
    "total_nights",
    "total_guests",
    "PreviousCancellations",
    "BookingChanges",
    "TotalOfSpecialRequests",
]

available_numerical = [
    feature for feature in numerical_features if feature in df.columns
]

numerical_profile = df.groupby("Cluster")[available_numerical].median().reset_index()

numerical_profile["Cluster"] = numerical_profile["Cluster"].apply(
    lambda value: f"Cluster {value}"
)

st.write("Median booking characteristics across the three clusters.")

st.dataframe(
    numerical_profile.style.format(
        {feature: "{:.2f}" for feature in available_numerical}
    ),
    use_container_width=True,
    hide_index=True,
)

selected_feature = st.selectbox(
    "Choose a numerical feature to compare:",
    available_numerical,
)

fig = px.bar(
    numerical_profile,
    x="Cluster",
    y=selected_feature,
    color="Cluster",
    text_auto=".2f",
    title=f"Median {selected_feature} Across Clusters",
)

st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------
# Categorical profiling
# ------------------------------------------------------------

st.divider()
st.subheader("Categorical Features")

categorical_features = [
    "MarketSegment",
    "CustomerType",
    "DepositType",
    "Meal",
    "ReservedRoomType",
]

selected_category = st.selectbox(
    "Choose a categorical feature:",
    categorical_features,
)

category_profile = (
    pd.crosstab(
        df["Cluster"],
        df[selected_category],
        normalize="index",
    )
    * 100
)

category_profile.index = [f"Cluster {cluster}" for cluster in category_profile.index]

st.write(f"Percentage distribution of {selected_category} within each cluster.")

st.dataframe(
    category_profile.style.format("{:.2f}%"),
    use_container_width=True,
)

category_plot = (
    category_profile.reset_index()
    .rename(columns={"index": "Cluster"})
    .melt(
        id_vars="Cluster",
        var_name=selected_category,
        value_name="Percentage",
    )
)

fig = px.bar(
    category_plot,
    x="Cluster",
    y="Percentage",
    color=selected_category,
    barmode="stack",
    title=f"{selected_category} Distribution Across Clusters",
)

st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------
# Post-hoc cancellation analysis
# ------------------------------------------------------------

st.divider()
st.subheader("Post-Hoc Cancellation Analysis")

st.write(
    "Cancellation was excluded from clustering training and "
    "tuning. Here, it is used only after clustering to examine "
    "how cancellation outcomes are distributed across the "
    "resulting groups."
)

if "IsCanceled" in df.columns:
    cancellation_profile = (
        df.groupby("Cluster")
        .agg(
            Bookings=("IsCanceled", "size"),
            Cancellation_Rate=("IsCanceled", "mean"),
        )
        .reset_index()
    )

    cancellation_profile["Cancellation_Rate"] *= 100

    cancellation_profile["Cluster"] = cancellation_profile["Cluster"].apply(
        lambda value: f"Cluster {value}"
    )

    st.dataframe(
        cancellation_profile.style.format(
            {
                "Bookings": "{:,}",
                "Cancellation_Rate": "{:.2f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    fig = px.bar(
        cancellation_profile,
        x="Cluster",
        y="Cancellation_Rate",
        text_auto=".2f",
        title="Cancellation Rate by Cluster",
        labels={"Cancellation_Rate": "Cancellation Rate (%)"},
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "This is descriptive post-hoc profiling on the same "
        "deduplicated dataset used to form the clusters. It is "
        "not an independent test of cancellation prediction."
    )

else:
    st.warning("IsCanceled is unavailable. Cancellation profiling cannot be displayed.")


# ============================================================
# Live booking clustering
# ============================================================

st.divider()

st.header("Live Booking Clustering")

st.write(
    "Enter the details of a new hotel booking to discover "
    "which existing booking cluster it most closely resembles."
)

st.info(
    "This tool uses the saved K-Means model and preprocessing "
    "pipeline. It does not retrain the model."
)


# ------------------------------------------------------------
# Input form
# ------------------------------------------------------------

with st.form("live_clustering_form"):
    st.subheader("1. Booking Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        lead_time = st.number_input(
            "Lead Time (days)",
            min_value=0,
            max_value=629,
            value=30,
        )

        adr = st.number_input(
            "Average Daily Rate (ADR)",
            min_value=0.0,
            max_value=510.0,
            value=100.0,
            step=5.0,
        )

        arrival_date = st.date_input(
            "Arrival Date",
            value=date.today(),
        )

    with col2:
        weekend_nights = st.number_input(
            "Weekend Nights",
            min_value=0,
            max_value=14,
            value=1,
        )

        week_nights = st.number_input(
            "Week Nights",
            min_value=0,
            max_value=34,
            value=2,
        )

        adults = st.number_input(
            "Adults",
            min_value=0,
            max_value=4,
            value=2,
        )

    with col3:
        children = st.number_input(
            "Children",
            min_value=0,
            max_value=10,
            value=0,
        )

        days_waiting = st.number_input(
            "Days in Waiting List",
            min_value=0,
            value=0,
        )

    st.subheader("2. Booking History and Preferences")

    col1, col2, col3 = st.columns(3)

    with col1:
        special_requests = st.number_input(
            "Special Requests",
            min_value=0,
            max_value=5,
            value=0,
        )

        booking_changes = st.number_input(
            "Booking Changes",
            min_value=0,
            max_value=18,
            value=0,
        )

    with col2:
        previous_cancellations = st.number_input(
            "Previous Cancellations",
            min_value=0,
            max_value=21,
            value=0,
        )

        previous_not_cancelled = st.number_input(
            "Previous Bookings Not Canceled",
            min_value=0,
            max_value=72,
            value=0,
        )

    with col3:
        has_agent = st.checkbox(
            "Booking made through an agent",
            value=True,
        )

    st.subheader("3. Booking Categories")

    col1, col2 = st.columns(2)

    with col1:
        market_segment = st.selectbox(
            "Market Segment",
            [
                "Online TA",
                "Offline TA/TO",
                "Direct",
                "Groups",
                "Corporate",
                "Complementary",
                "Aviation",
                "Undefined",
            ],
        )

        customer_type = st.selectbox(
            "Customer Type",
            [
                "Transient",
                "Transient-Party",
                "Contract",
                "Group",
            ],
        )

        deposit_type = st.selectbox(
            "Deposit Type",
            [
                "No Deposit",
                "Non Refund",
                "Refundable",
            ],
        )

    with col2:
        meal = st.selectbox(
            "Meal",
            ["BB", "HB", "SC", "FB"],
        )

        reserved_room = st.selectbox(
            "Reserved Room Type",
            ["A", "B", "C", "D", "E", "F", "G"],
        )

    submitted = st.form_submit_button(
        "Predict Booking Cluster",
        use_container_width=True,
    )


# ============================================================
# Live prediction
# ============================================================

if submitted:
    total_nights = weekend_nights + week_nights
    total_guests = adults + children

    if total_nights < 1:
        st.error("The booking must contain at least one night.")

    elif total_guests < 1:
        st.error("The booking must contain at least one guest.")

    else:
        # ----------------------------------------------------
        # Feature engineering
        # ----------------------------------------------------

        waiting_lead_ratio = days_waiting / (lead_time + 1.0)

        arrival_month = arrival_date.month
        arrival_dow = arrival_date.weekday()

        # ----------------------------------------------------
        # Build the exact 19 training features
        # ----------------------------------------------------

        live_booking = pd.DataFrame(
            [
                {
                    "LeadTime": lead_time,
                    "ADR": adr,
                    "waiting_lead_ratio": waiting_lead_ratio,
                    "Children": children,
                    "PreviousCancellations": previous_cancellations,
                    "PreviousBookingsNotCanceled": previous_not_cancelled,
                    "BookingChanges": booking_changes,
                    "StaysInWeekendNights": weekend_nights,
                    "StaysInWeekNights": week_nights,
                    "Adults": adults,
                    "TotalOfSpecialRequests": special_requests,
                    "arrival_month": arrival_month,
                    "arrival_dow": arrival_dow,
                    "has_agent": int(has_agent),
                    "MarketSegment": market_segment,
                    "CustomerType": customer_type,
                    "DepositType": deposit_type,
                    "Meal": meal,
                    "ReservedRoomType": reserved_room,
                }
            ],
            columns=SELECTED_FEATURES,
        )

        try:
            # ------------------------------------------------
            # Apply saved preprocessing and predict
            # ------------------------------------------------

            X_live = best["preprocessor"].transform(live_booking)

            predicted_cluster = int(best["model"].predict(X_live)[0])

            st.divider()
            st.subheader("Prediction Result")

            st.success(f"This booking belongs to Cluster {predicted_cluster}.")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Assigned Cluster",
                    f"Cluster {predicted_cluster}",
                )

            with col2:
                st.metric(
                    "Number of Clusters",
                    best["model"].n_clusters,
                )

            st.caption(
                "K-Means assigns a booking to its nearest "
                "cluster centroid. This assignment is not "
                "a probability or cancellation prediction."
            )

            # ------------------------------------------------
            # Distance from each centroid
            # ------------------------------------------------

            distances = best["model"].transform(X_live)[0]

            distance_df = pd.DataFrame(
                {
                    "Cluster": [f"Cluster {i}" for i in range(len(distances))],
                    "Distance": distances,
                }
            )

            st.subheader("Distance to Cluster Centroids")

            st.write(
                "Smaller distances indicate greater geometric "
                "proximity to that cluster's centroid in the "
                "PCA-transformed feature space."
            )

            fig = px.bar(
                distance_df,
                x="Cluster",
                y="Distance",
                text_auto=".3f",
                title="Distance from Booking to Each Centroid",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            # ------------------------------------------------
            # Profile of the predicted cluster
            # ------------------------------------------------

            st.divider()

            st.subheader(f"Understanding Cluster {predicted_cluster}")

            cluster_bookings = df[df["Cluster"] == predicted_cluster].copy()

            cluster_size = len(cluster_bookings)

            st.write(
                f"This cluster contains **{cluster_size:,} "
                f"bookings**, representing "
                f"**{cluster_size / len(df) * 100:.2f}%** "
                "of the dataset."
            )

            # ------------------------------------------------
            # Numerical characteristics
            # ------------------------------------------------

            st.markdown("#### Typical Booking Characteristics")

            profile_features = [
                "LeadTime",
                "ADR",
                "total_nights",
                "total_guests",
                "PreviousCancellations",
                "BookingChanges",
                "TotalOfSpecialRequests",
            ]

            cluster_medians = cluster_bookings[profile_features].median()

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Median Lead Time",
                    f"{cluster_medians['LeadTime']:.1f} days",
                )

                st.metric(
                    "Median ADR",
                    f"€{cluster_medians['ADR']:.2f}",
                )

                st.metric(
                    "Median Nights",
                    f"{cluster_medians['total_nights']:.1f}",
                )

            with col2:
                st.metric(
                    "Median Guests",
                    f"{cluster_medians['total_guests']:.1f}",
                )

                st.metric(
                    "Previous Cancellations",
                    f"{cluster_medians['PreviousCancellations']:.2f}",
                )

                st.metric(
                    "Booking Changes",
                    f"{cluster_medians['BookingChanges']:.2f}",
                )

            with col3:
                st.metric(
                    "Special Requests",
                    f"{cluster_medians['TotalOfSpecialRequests']:.2f}",
                )

                if "IsCanceled" in cluster_bookings.columns:
                    cancellation_rate = cluster_bookings["IsCanceled"].mean() * 100

                    st.metric(
                        "Historical Cancellation Rate",
                        f"{cancellation_rate:.2f}%",
                    )

            # ------------------------------------------------
            # Categorical characteristics
            # ------------------------------------------------

            st.markdown("#### Most Common Booking Preferences")

            profile_categories = [
                "MarketSegment",
                "CustomerType",
                "DepositType",
                "Meal",
                "ReservedRoomType",
            ]

            category_cols = st.columns(5)

            for i, feature in enumerate(profile_categories):
                modes = cluster_bookings[feature].mode()

                most_common = modes.iloc[0] if not modes.empty else "Unknown"

                percentage = (
                    cluster_bookings[feature]
                    .value_counts(normalize=True)
                    .get(most_common, 0)
                    * 100
                )

                with category_cols[i]:
                    st.metric(
                        feature,
                        str(most_common),
                        f"{percentage:.1f}% of cluster",
                    )

            st.info(
                "This profile summarizes existing bookings "
                "assigned to the predicted cluster. It describes "
                "the typical cluster characteristics; it does "
                "not mean every booking in the cluster has "
                "these values."
            )

        except Exception as e:
            st.error(f"Unable to predict the booking cluster: {e}")
