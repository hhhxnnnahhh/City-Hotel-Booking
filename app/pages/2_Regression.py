from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Regression",
    page_icon="📈",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "H2_clean.csv"

TARGET = "ADR"

NUMERIC_FEATURES = [
    "LeadTime",
    "total_nights",
    "Adults",
    "Children",
    "Babies",
    "ArrivalDateYear",
]

BINARY_FEATURES = [
    "IsRepeatedGuest",
    "has_previous_cancellations",
    "has_company",
]

CATEGORICAL_FEATURES = [
    "arrival_month",
    "arrival_dow",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "CustomerType",
    "Agent",
]

EXPECTED_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


# ============================================================
# LOAD MODELS AND DATA
# ============================================================


@st.cache_resource
def load_best_model():
    from src.model_selection.regression_models import (
        get_best_regression_model,
    )

    return get_best_regression_model()


@st.cache_data
def load_comparison():
    from src.model_selection.regression_models import (
        get_regression_comparison,
    )

    return get_regression_comparison()


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None

    return pd.read_csv(DATA_PATH)


def get_category_options(column, fallback):
    """
    Get valid categorical values from the processed dataset.
    Convert values to strings because the fitted encoder
    expects categorical inputs as strings.
    """

    df = load_dataset()

    if df is not None and column in df.columns:
        values = df[column].dropna().astype(str).unique().tolist()

        values = sorted(values)

        if values:
            return values

    return fallback


def category_input(label, column, preferred=None, fallback=None):
    options = get_category_options(
        column,
        fallback or ["Unknown"],
    )

    if preferred in options:
        index = options.index(preferred)
    else:
        index = 0

    return st.selectbox(
        label,
        options=options,
        index=index,
        key=f"regression_{column}",
    )


# ============================================================
# PAGE HEADER
# ============================================================

st.title("📈 Regression")
st.write(
    "Predict the Average Daily Rate (ADR) of a hotel booking "
    "using trained machine learning regression models."
)

st.caption("Prediction target: ADR | Prediction point: Booking creation")

st.divider()


# ============================================================
# LOAD BEST MODEL
# ============================================================

try:
    best = load_best_model()
    comparison = load_comparison()

except Exception as error:
    st.error("Unable to load the regression models or their artifacts.")
    st.exception(error)
    st.stop()


# ============================================================
# 1. BEST REGRESSION MODEL
# ============================================================

st.header("1. Best Regression Model")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Selected Model",
    best["name"],
)

col2.metric(
    "CV RMSE",
    f"{best['selection_score']:.4f}",
)

col3.metric(
    "Selection Metric",
    best["selection_metric"],
)

st.success(f"{best['name']} was selected based on the lowest Cross-Validation RMSE.")

st.caption(
    "Lower RMSE indicates smaller prediction errors. "
    "The test set was not used for model selection."
)

with st.expander("View best model details"):
    st.write("**Saved artifact:**")
    st.code(str(best["artifact_path"]))

    st.write("**Evaluation metrics:**")

    metrics = best["metrics"]

    metric_cols = st.columns(3)

    metric_items = [
        ("CV RMSE", metrics["CV RMSE"]),
        ("CV MAE", metrics["CV MAE"]),
        ("CV R²", metrics["CV R2"]),
        ("CV RMSE Std", metrics["CV RMSE Std"]),
        ("Test RMSE", metrics["Test RMSE"]),
        ("Test MAE", metrics["Test MAE"]),
        ("Test R²", metrics["Test R2"]),
    ]

    for index, (label, value) in enumerate(metric_items):
        with metric_cols[index % 3]:
            if value is not None and pd.notna(value):
                st.metric(label, f"{value:.4f}")


# ============================================================
# 2. MODEL COMPARISON
# ============================================================

st.divider()
st.header("2. Model Comparison")

st.write("Compare baseline and tuned models using their Cross-Validation performance.")

display_columns = [
    "Model",
    "CV RMSE",
    "CV MAE",
    "CV R2",
    "CV RMSE Std",
    "Test RMSE",
    "Test MAE",
    "Test R2",
]

st.dataframe(
    comparison[display_columns].style.format(
        {column: "{:.4f}" for column in display_columns if column != "Model"},
        na_rep="N/A",
    ),
    use_container_width=True,
    hide_index=True,
)

st.caption(
    "Models are ranked by CV RMSE in ascending order. "
    "Some baseline models do not have saved test metrics."
)

# CV RMSE comparison chart
fig = px.bar(
    comparison.sort_values("CV RMSE"),
    x="Model",
    y="CV RMSE",
    color="Model",
    title="Regression Models - CV RMSE Comparison",
    text_auto=".3f",
)

fig.update_layout(
    xaxis_title="Regression Model",
    yaxis_title="Cross-Validation RMSE",
    showlegend=False,
    xaxis_tickangle=-35,
)

st.plotly_chart(fig, use_container_width=True)


# ============================================================
# 3. MODEL EVALUATION
# ============================================================

st.divider()
st.header("3. Model Evaluation")

st.write("The selected model is evaluated using RMSE, MAE, and R².")

st.subheader("Cross-Validation Performance")

cv1, cv2, cv3 = st.columns(3)

cv1.metric(
    "CV RMSE",
    f"{best['metrics']['CV RMSE']:.4f}",
)

cv2.metric(
    "CV MAE",
    f"{best['metrics']['CV MAE']:.4f}",
)

cv3.metric(
    "CV R²",
    f"{best['metrics']['CV R2']:.4f}",
)

st.subheader("Test Set Performance")

test1, test2, test3 = st.columns(3)

test_rmse = best["metrics"]["Test RMSE"]
test_mae = best["metrics"]["Test MAE"]
test_r2 = best["metrics"]["Test R2"]

test1.metric(
    "Test RMSE",
    f"{test_rmse:.4f}" if pd.notna(test_rmse) else "N/A",
)

test2.metric(
    "Test MAE",
    f"{test_mae:.4f}" if pd.notna(test_mae) else "N/A",
)

test3.metric(
    "Test R²",
    f"{test_r2:.4f}" if pd.notna(test_r2) else "N/A",
)

with st.expander("Understand the evaluation metrics"):
    st.markdown(
        """
        - **RMSE:** Measures the typical prediction error,
          with larger errors receiving more weight.
        - **MAE:** Measures the average absolute difference
          between actual and predicted ADR.
        - **R²:** Measures how much variation in ADR is
          explained by the model. Higher is generally better.
        - **CV RMSE Std:** Measures the variation in RMSE
          across cross-validation folds.
        """
    )

st.info(
    "Actual-versus-predicted and residual plots require saved "
    "test predictions or the original test dataset. They are "
    "not fabricated when those evaluation outputs are unavailable."
)


# ============================================================
# 4. LIVE REGRESSION PREDICTION
# ============================================================

st.divider()
st.header("4. Live Regression Prediction")

st.write("Enter booking details to estimate its Average Daily Rate (ADR).")

st.info(
    "The prediction uses the saved, trained XGBoost pipeline. "
    "All preprocessing is handled by the pipeline."
)

# Verify the loaded model's expected input schema.
model = best["model"]

if list(model.feature_names_in_) != EXPECTED_FEATURES:
    st.error(
        "The selected model's input features do not match "
        "the prediction form. Please verify the saved pipeline."
    )
    st.stop()


with st.form("regression_prediction_form"):
    st.subheader("Booking Details")

    # ---------------- NUMERICAL INPUTS ----------------

    st.markdown("**Numerical Features**")

    num1, num2, num3 = st.columns(3)

    with num1:
        lead_time = st.number_input(
            "Lead Time (days)",
            min_value=0,
            max_value=2000,
            value=100,
        )

        total_nights = st.number_input(
            "Total Nights",
            min_value=0,
            max_value=365,
            value=3,
        )

    with num2:
        adults = st.number_input(
            "Adults",
            min_value=0,
            max_value=50,
            value=2,
        )

        children = st.number_input(
            "Children",
            min_value=0,
            max_value=20,
            value=0,
        )

    with num3:
        babies = st.number_input(
            "Babies",
            min_value=0,
            max_value=20,
            value=0,
        )

        arrival_year = st.number_input(
            "Arrival Year",
            min_value=2015,
            max_value=2035,
            value=2017,
        )

    # ---------------- BINARY INPUTS ----------------

    st.markdown("**Booking Characteristics**")

    bin1, bin2, bin3 = st.columns(3)

    with bin1:
        repeated_guest = st.selectbox(
            "Repeated Guest",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

    with bin2:
        previous_cancellations = st.selectbox(
            "Previous Cancellations",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

    with bin3:
        has_company = st.selectbox(
            "Company Booking",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

    # ---------------- DATE FEATURES ----------------

    st.markdown("**Arrival Information**")

    date1, date2 = st.columns(2)

    with date1:
        arrival_month = category_input(
            "Arrival Month",
            "arrival_month",
            preferred="7",
            fallback=[str(i) for i in range(1, 13)],
        )

    with date2:
        weekday_options = {
            "Monday": "0",
            "Tuesday": "1",
            "Wednesday": "2",
            "Thursday": "3",
            "Friday": "4",
            "Saturday": "5",
            "Sunday": "6",
        }

        selected_weekday = st.selectbox(
            "Arrival Weekday",
            options=list(weekday_options.keys()),
            index=1,
        )

        arrival_dow = weekday_options[selected_weekday]

    # ---------------- CATEGORICAL INPUTS ----------------

    st.markdown("**Categorical Features**")

    cat1, cat2 = st.columns(2)

    with cat1:
        meal = category_input(
            "Meal",
            "Meal",
            preferred="BB",
            fallback=["BB", "FB", "HB", "SC"],
        )

        country = category_input(
            "Country",
            "Country",
            preferred="PRT",
        )

        market_segment = category_input(
            "Market Segment",
            "MarketSegment",
            preferred="Online TA",
        )

        distribution_channel = category_input(
            "Distribution Channel",
            "DistributionChannel",
            preferred="TA/TO",
        )

        reserved_room = category_input(
            "Reserved Room Type",
            "ReservedRoomType",
            preferred="A",
        )

    with cat2:
        deposit_type = category_input(
            "Deposit Type",
            "DepositType",
            preferred="No Deposit",
        )

        customer_type = category_input(
            "Customer Type",
            "CustomerType",
            preferred="Transient",
        )

        agent = category_input(
            "Agent",
            "Agent",
            preferred="9",
        )

    submitted = st.form_submit_button(
        "Predict ADR",
        use_container_width=True,
        type="primary",
    )


# ============================================================
# 5. MAKE PREDICTION
# ============================================================

if submitted:
    input_data = {
        "LeadTime": int(lead_time),
        "total_nights": int(total_nights),
        "Adults": int(adults),
        "Children": int(children),
        "Babies": int(babies),
        "ArrivalDateYear": int(arrival_year),
        "IsRepeatedGuest": int(repeated_guest),
        "has_previous_cancellations": int(previous_cancellations),
        "has_company": int(has_company),
        # These are categorical in the fitted encoder.
        "arrival_month": str(arrival_month),
        "arrival_dow": str(arrival_dow),
        "Meal": str(meal),
        "Country": str(country),
        "MarketSegment": str(market_segment),
        "DistributionChannel": str(distribution_channel),
        "ReservedRoomType": str(reserved_room),
        "DepositType": str(deposit_type),
        "CustomerType": str(customer_type),
        "Agent": str(agent),
    }

    input_df = pd.DataFrame(
        [input_data],
        columns=EXPECTED_FEATURES,
    )

    try:
        prediction = model.predict(input_df)[0]

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Predicted Average Daily Rate",
            f"€{prediction:,.2f}",
        )

        st.success("ADR prediction completed successfully.")

        with st.expander("View submitted input"):
            st.dataframe(
                input_df,
                use_container_width=True,
                hide_index=True,
            )

    except Exception as error:
        st.error("Prediction failed.")
        st.exception(error)
