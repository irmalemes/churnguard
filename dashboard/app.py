import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

API_URL = os.getenv(
    "CHURNGUARD_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


st.set_page_config(
    page_title="ChurnGuard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        max-width: 1400px;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #E2E8F0;
        padding: 20px;
        border-radius: 12px;
    }

    h1, h2, h3 {
        letter-spacing: -0.025em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


DEMO_CUSTOMER = {
    "customerID": "DEMO-001",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 94.0,
    "TotalCharges": 94.0,
}


def api_request(method, endpoint, payload=None):

    response = requests.request(
        method,
        f"{API_URL}{endpoint}",
        json=payload,
        timeout=60 if method == "POST" else 5,
    )

    if not response.ok:
        raise RuntimeError(
            f"API error {response.status_code}: "
            f"{response.text}"
        )

    return response.json()


def show_image(filename):

    path = FIGURES_DIR / filename

    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.warning(f"Report unavailable: {filename}")


@st.cache_data(ttl=60)
def get_metrics():

    return api_request("GET", "/metrics")


def overview_page():

    st.title("Customer Retention Intelligence")

    st.caption(
        "Customer behavior, churn analytics "
        "and predictive insights."
    )

    metrics = get_metrics()

    optimized = metrics["optimized_threshold"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Dataset Customers",
        "7,043",
    )

    c2.metric(
        "Historical Churn Rate",
        "26.54%",
    )

    c3.metric(
        "Model ROC-AUC",
        f"{optimized['roc_auc']:.3f}",
    )

    c4.metric(
        "Optimized Recall",
        f"{optimized['recall']:.1%}",
    )

    st.divider()

    st.subheader("Customer Behavior")

    left, right = st.columns(2)

    with left:
        show_image("churn_distribution.png")

    with right:
        show_image("churn_by_contract.png")

    st.subheader("Customer Segment Analysis")

    show_image("customer_segment_analysis.png")

    left, right = st.columns(2)

    with left:
        show_image("tenure_distribution.png")

    with right:
        show_image("monthly_charges_analysis.png")

    st.info(
        "Historical patterns indicate associations, "
        "not causal relationships."
    )


def customer_prediction_page():

    st.title("Customer Risk Assessment")

    st.caption(
        "Predict the likelihood of customer churn "
        "and understand the contributing factors."
    )

    with st.expander(
        "Customer Profile",
        expanded=True,
    ):

        c1, c2, c3 = st.columns(3)

        customer_id = c1.text_input(
            "Customer ID",
            "DEMO-001",
        )

        gender = c2.selectbox(
            "Gender",
            ["Female", "Male"],
        )

        senior = c3.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda v: (
                "Yes" if v == 1 else "No"
            ),
        )

        partner = c1.selectbox(
            "Partner",
            ["No", "Yes"],
        )

        dependents = c2.selectbox(
            "Dependents",
            ["No", "Yes"],
        )

        tenure = c3.number_input(
            "Tenure (months)",
            min_value=0,
            value=1,
            step=1,
        )

    with st.expander(
        "Services & Subscription",
        expanded=True,
    ):

        c1, c2, c3 = st.columns(3)

        phone = c1.selectbox(
            "Phone Service",
            ["Yes", "No"],
        )

        if phone == "Yes":
            multiple_lines = c2.selectbox(
                "Multiple Lines",
                ["Yes", "No"],
            )
        else:
            multiple_lines = "No phone service"

        internet = c3.selectbox(
            "Internet Service",
            ["Fiber optic", "DSL", "No"],
        )

        service_features = [
            ("Online Security", "OnlineSecurity"),
            ("Online Backup", "OnlineBackup"),
            ("Device Protection", "DeviceProtection"),
            ("Technical Support", "TechSupport"),
            ("Streaming TV", "StreamingTV"),
            ("Streaming Movies", "StreamingMovies"),
        ]

        services = {}

        columns = st.columns(3)

        for index, (label, feature) in enumerate(
            service_features
        ):

            if internet == "No":

                services[feature] = (
                    "No internet service"
                )

            else:

                services[feature] = columns[
                    index % 3
                ].selectbox(
                    label,
                    ["No", "Yes"],
                    key=feature,
                )

    with st.expander(
        "Contract & Billing",
        expanded=True,
    ):

        c1, c2, c3 = st.columns(3)

        contract = c1.selectbox(
            "Contract Type",
            [
                "Month-to-month",
                "One year",
                "Two year",
            ],
        )

        paperless = c2.selectbox(
            "Paperless Billing",
            ["Yes", "No"],
        )

        payment = c3.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

        monthly = c1.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            value=94.0,
        )

        total = c2.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=94.0,
        )

    payload = {
        "customerID": customer_id,
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        **services,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }

    if st.button(
        "Analyze Churn Risk",
        type="primary",
        use_container_width=True,
    ):

        with st.spinner("Analyzing customer..."):

            try:

                result = api_request(
                    "POST",
                    "/predict",
                    payload,
                )

                st.session_state[
                    "customer_result"
                ] = result

            except (
                requests.RequestException,
                RuntimeError,
            ) as error:

                st.session_state.pop(
                    "customer_result",
                    None,
                )

                st.error(str(error))

    result = st.session_state.get(
        "customer_result"
    )

    if result:

        st.divider()

        st.subheader(
            f"Assessment Result — "
            f"{result['customerID']}"
        )

        probability = result["churn_probability"]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Estimated Churn Probability",
            f"{probability:.2%}",
        )

        c2.metric(
            "Classification",
            result["classification"],
        )

        c3.metric(
            "Decision Threshold",
            f"{result['threshold']:.2%}",
        )

        st.progress(probability)

        if result["prediction"] == 1:

            st.warning(
                "Customer flagged for retention review."
            )

        else:

            st.success(
                "Customer is below the decision threshold."
            )

        st.subheader("What Drives This Prediction?")

        explanation = pd.DataFrame(
            result["explanations"]
        )

        explanation["factor"] = (
            explanation["feature"]
            + " — "
            + explanation["value"]
        )

        fig = px.bar(
            explanation,
            x="contribution",
            y="factor",
            color="direction",
            orientation="h",
            color_discrete_map={
                "Increases churn risk": "#EA580C",
                "Decreases churn risk": "#16A34A",
                "Neutral": "#94A3B8",
            },
            labels={
                "contribution": "SHAP Contribution",
                "factor": "Customer Feature",
            },
        )

        fig.update_layout(
            height=350,
            yaxis={"autorange": "reversed"},
            legend_title_text="",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.caption(
            "SHAP contributions are expressed in "
            "log-odds units, not percentage points."
        )

        st.caption(
            "Results reflect the last submitted assessment."
        )


def batch_analysis_page():

    st.title("Batch Customer Analysis")

    st.caption(
        "Upload customer records, identify "
        "at-risk customers and export predictions."
    )

    template = pd.DataFrame([DEMO_CUSTOMER])

    st.download_button(
        "Download CSV Template",
        template.to_csv(index=False),
        file_name="churnguard_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"],
        help="Maximum 500 customer records per batch.",
    )

    if uploaded is not None:

        try:
            df = pd.read_csv(uploaded)

        except Exception as error:

            st.error(f"Invalid CSV file: {error}")
            return

        required = (
            set(DEMO_CUSTOMER) - {"customerID"}
        )

        missing = required - set(df.columns)

        if missing:

            st.error(
                f"Missing columns: {sorted(missing)}"
            )

            return

        if len(df) == 0 or len(df) > 500:

            st.error(
                "Upload between 1 and 500 customers."
            )

            return

        columns = [
            col for col in DEMO_CUSTOMER
            if col in df.columns
        ]

        input_df = df[columns].copy()

        st.subheader("Data Preview")

        st.dataframe(
            input_df.head(10),
            use_container_width=True,
        )

        if st.button(
            "Run Batch Analysis",
            type="primary",
        ):

            try:

                customers = (
                    input_df.astype(object)
                    .where(pd.notna(input_df), None)
                    .to_dict(orient="records")
                )

                with st.spinner(
                    "Analyzing customers..."
                ):

                    result = api_request(
                        "POST",
                        "/predict/batch",
                        {"customers": customers},
                    )

                st.session_state[
                    "batch_result"
                ] = result

            except (
                requests.RequestException,
                RuntimeError,
            ) as error:

                st.session_state.pop(
                    "batch_result",
                    None,
                )

                st.error(str(error))

    result = st.session_state.get(
        "batch_result"
    )

    if result:

        predictions = pd.DataFrame(
            result["predictions"]
        )

        predictions = predictions.drop(
            columns=["explanations"],
            errors="ignore",
        )

        predictions = predictions.sort_values(
            "churn_probability",
            ascending=False,
        )

        st.divider()

        st.subheader(
            "Last Batch Analysis Results"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Analyzed Customers",
            result["total_customers"],
        )

        c2.metric(
            "Flagged Customers",
            result["predicted_churn"],
        )

        c3.metric(
            "Flagged Customer Rate",
            (
                f"{result['predicted_churn'] / result['total_customers']:.1%}"
            ),
        )

        st.dataframe(
            predictions,
            use_container_width=True,
            hide_index=True,
            column_config={
                "churn_probability":
                    st.column_config.ProgressColumn(
                        "Churn Risk",
                        format="%.3f",
                        min_value=0,
                        max_value=1,
                    ),
            },
        )

        st.download_button(
            "Export Predictions",
            predictions.to_csv(index=False),
            file_name="churnguard_predictions.csv",
            mime="text/csv",
        )


def model_performance_page():

    st.title("Model Performance")

    st.caption(
        "Independent test evaluation and "
        "classification threshold analysis."
    )

    metrics = get_metrics()

    default = metrics["default_threshold"]
    optimized = metrics["optimized_threshold"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "ROC-AUC",
        f"{optimized['roc_auc']:.4f}",
    )

    c2.metric(
        "Average Precision",
        f"{optimized['average_precision']:.4f}",
    )

    c3.metric(
        "Recall",
        f"{optimized['recall']:.2%}",
        delta=(
            f"{(optimized['recall'] - default['recall']) * 100:.2f} pp"
        ),
    )

    c4.metric(
        "F2-score",
        f"{optimized['f2_score']:.4f}",
    )

    st.divider()

    st.subheader("Candidate Model Comparison")

    comparison = pd.read_csv(
        REPORTS_DIR / "model_comparison.csv"
    )

    fig = px.bar(
        comparison,
        x="Model",
        y=[
            "roc_auc",
            "average_precision",
            "f1",
        ],
        barmode="group",
        color_discrete_sequence=[
            "#2563EB",
            "#7C3AED",
            "#16A34A",
        ],
    )

    fig.update_layout(
        yaxis_title="Score",
        xaxis_title="",
        legend_title_text="Metric",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.subheader("Threshold Optimization")

    show_image("threshold_optimization.png")

    st.subheader("Confusion Matrices")

    show_image("confusion_matrices.png")

    st.subheader("Evaluation Curves")

    show_image("evaluation_curves.png")

    st.subheader("Global Model Explainability")

    show_image("shap_global_importance.png")

    with st.expander("Detailed SHAP Analysis"):

        show_image("shap_beeswarm.png")

    st.info(
        "The selected threshold prioritizes recall "
        "through F2 optimization. Deployment requires "
        "business cost analysis and prospective validation."
    )


with st.sidebar:

    st.title("🛡️ ChurnGuard")

    st.caption("Retention Intelligence Platform")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Customer Prediction",
            "Batch Analysis",
            "Model Performance",
        ],
    )

    st.divider()

    try:

        health = api_request(
            "GET",
            "/health",
        )

        st.success("API Online")

        st.caption(
            f"Model: {health['model_name']}"
        )

    except (
        requests.RequestException,
        RuntimeError,
    ):

        st.error("API Offline")

        st.info(
            "Start the FastAPI backend "
            "before using the dashboard."
        )

        st.stop()

    st.caption("ChurnGuard v1.0")


pages = {
    "Overview": overview_page,
    "Customer Prediction": customer_prediction_page,
    "Batch Analysis": batch_analysis_page,
    "Model Performance": model_performance_page,
}

pages[page]()