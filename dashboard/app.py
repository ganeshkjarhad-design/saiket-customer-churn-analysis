"""
Customer Churn Analysis and Prediction — Interactive Streamlit Dashboard
SaiKet Systems Data Science Internship
Student: Ganesh Kailas Jarhad
Run on Windows 11:
    .\\.venv\\Scripts\\python.exe -m streamlit run dashboard/app.py
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "telco_churn_segmented.csv"
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessing_pipeline.joblib"
BEST_MODEL_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"
BEST_INFO_PATH = PROJECT_ROOT / "models" / "best_model_info.json"
SEGMENT_SUMMARY_PATH = PROJECT_ROOT / "reports" / "segment_summary.csv"
HIGH_VALUE_PATH = PROJECT_ROOT / "reports" / "high_value_at_risk_summary.csv"
MODEL_COMP_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"
FEATURE_IMP_PATH = PROJECT_ROOT / "reports" / "feature_importance.csv"
STRATEGY_PATH = PROJECT_ROOT / "reports" / "actionable_strategy_table.csv"
IMPACT_PATH = PROJECT_ROOT / "reports" / "potential_impact_analysis.csv"
VIZ_DIR = PROJECT_ROOT / "visualizations"

st.set_page_config(
    page_title="Customer Churn Analysis & Prediction | SaiKet Systems",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Modern UI CSS
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #0f2942 0%, #1d5c96 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #ffffff;
    }
    .main-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.98rem;
        color: #dbeafe;
    }
    .kpi-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #1d5c96;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.25rem;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #64748b;
        margin-top: 0.15rem;
    }
    .info-box {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    seg_summary = pd.read_csv(SEGMENT_SUMMARY_PATH)
    hv_summary = pd.read_csv(HIGH_VALUE_PATH)
    model_comp = pd.read_csv(MODEL_COMP_PATH)
    feat_imp = pd.read_csv(FEATURE_IMP_PATH)
    strategies = pd.read_csv(STRATEGY_PATH)
    impact = pd.read_csv(IMPACT_PATH)
    with open(BEST_INFO_PATH, "r", encoding="utf-8") as f:
        best_info = json.load(f)
    return df, seg_summary, hv_summary, model_comp, feat_imp, strategies, impact, best_info


@st.cache_resource
def load_ml_artifacts():
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(BEST_MODEL_PATH)
    return preprocessor, model


df, seg_summary, hv_summary, model_comp, feat_imp, strategies, impact, best_info = load_data()
preprocessor, best_model = load_ml_artifacts()

# Header
st.markdown(
    """
    <div class="main-header">
        <h1>Customer Churn Analysis & Prediction Dashboard</h1>
        <p>SaiKet Systems Data Science Internship &nbsp;|&nbsp; Student: Ganesh Kailas Jarhad &nbsp;|&nbsp; Dataset: IBM Telco Customer Churn (N = 7,043)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Navigation & Filters
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "1. Overview & Demographics",
        "2. Churn Analysis (EDA)",
        "3. Customer Segmentation",
        "4. Model Comparison & Evaluation",
        "5. Live Churn Prediction",
        "6. Business Recommendations",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Global Data Filters")
contract_filter = st.sidebar.multiselect(
    "Contract Type",
    options=sorted(df["Contract"].unique()),
    default=sorted(df["Contract"].unique()),
)
internet_filter = st.sidebar.multiselect(
    "Internet Service",
    options=sorted(df["InternetService"].unique()),
    default=sorted(df["InternetService"].unique()),
)
payment_filter = st.sidebar.multiselect(
    "Payment Method",
    options=sorted(df["PaymentMethod"].unique()),
    default=sorted(df["PaymentMethod"].unique()),
)

filtered_df = df[
    df["Contract"].isin(contract_filter)
    & df["InternetService"].isin(internet_filter)
    & df["PaymentMethod"].isin(payment_filter)
]
if filtered_df.empty:
    st.warning("No customers match the selected filters. Showing full dataset instead.")
    filtered_df = df.copy()

# Top KPI Row (Always visible on analytical pages)
total_cust = len(filtered_df)
churned_cust = int(filtered_df["ChurnBinary"].sum())
churn_pct = (churned_cust / total_cust * 100) if total_cust > 0 else 0.0
monthly_rev_lost = float(filtered_df.loc[filtered_df["ChurnBinary"] == 1, "MonthlyCharges"].sum())

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Total Customers</div>'
        f'<div class="kpi-value">{total_cust:,}</div>'
        f'<div class="kpi-sub">Filtered from {len(df):,} total</div></div>',
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f'<div class="kpi-card" style="border-left-color:#e74c3c;"><div class="kpi-label">Churned Customers</div>'
        f'<div class="kpi-value">{churned_cust:,}</div>'
        f'<div class="kpi-sub">Retained: {total_cust - churned_cust:,}</div></div>',
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f'<div class="kpi-card" style="border-left-color:#f39c12;"><div class="kpi-label">Overall Churn Rate</div>'
        f'<div class="kpi-value">{churn_pct:.2f}%</div>'
        f'<div class="kpi-sub">Baseline dataset: 26.54%</div></div>',
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f'<div class="kpi-card" style="border-left-color:#8e44ad;"><div class="kpi-label">Monthly Revenue Lost</div>'
        f'<div class="kpi-value">${monthly_rev_lost:,.2f}</div>'
        f'<div class="kpi-sub">${monthly_rev_lost * 12:,.0f}/year annualized</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW & DEMOGRAPHICS
# ---------------------------------------------------------------------------
if page == "1. Overview & Demographics":
    st.subheader("Project Overview & Dataset Information")
    st.markdown(
        """
        <div class="info-box">
        <b>What this project solves:</b> Retaining an existing telecom customer is far less expensive than acquiring a new one.
        This platform analyzes <b>7,043 IBM Telco customers</b> across 21 attributes (demographics, subscribed services, contract terms, and billing)
        to uncover why customers leave, segment high-risk accounts, and predict individual churn risk using <b>XGBoost (84.50% ROC-AUC)</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        churn_counts = filtered_df["Churn"].value_counts().reset_index()
        churn_counts.columns = ["Churn", "Count"]
        fig_pie = px.pie(
            churn_counts,
            names="Churn",
            values="Count",
            hole=0.48,
            color="Churn",
            color_discrete_map={"No": "#2E86AB", "Yes": "#E74C3C"},
            title="Overall Churn vs. Retention Share",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        gender_df = (
            filtered_df.groupby(["gender", "Churn"])
            .size()
            .reset_index(name="Count")
        )
        fig_gender = px.bar(
            gender_df,
            x="gender",
            y="Count",
            color="Churn",
            barmode="group",
            color_discrete_map={"No": "#2E86AB", "Yes": "#E74C3C"},
            title="Customer Demographics: Gender vs. Churn",
        )
        st.plotly_chart(fig_gender, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        partner_df = filtered_df.groupby("Partner")["ChurnBinary"].mean().mul(100).reset_index()
        partner_df.columns = ["Partner", "Churn Rate (%)"]
        fig_partner = px.bar(
            partner_df,
            x="Partner",
            y="Churn Rate (%)",
            color="Partner",
            text_auto=".2f",
            title="Churn Rate (%) by Partner Status",
        )
        st.plotly_chart(fig_partner, use_container_width=True)

    with col_d:
        dep_df = filtered_df.groupby("Dependents")["ChurnBinary"].mean().mul(100).reset_index()
        dep_df.columns = ["Dependents", "Churn Rate (%)"]
        fig_dep = px.bar(
            dep_df,
            x="Dependents",
            y="Churn Rate (%)",
            color="Dependents",
            text_auto=".2f",
            title="Churn Rate (%) by Dependent Status",
        )
        st.plotly_chart(fig_dep, use_container_width=True)

    with st.expander("Preview Cleaned Dataset Sample (First 15 Rows)"):
        st.dataframe(filtered_df.head(15), use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 2: CHURN ANALYSIS (EDA)
# ---------------------------------------------------------------------------
elif page == "2. Churn Analysis (EDA)":
    st.subheader("Exploratory Data Analysis: Key Churn Drivers")
    st.write(
        "Use the sidebar filters to slice churn behavior by contract, internet service, and payment method. "
        "Notice how **Month-to-month contracts**, **Electronic check payments**, **short tenure**, and **higher monthly bills** strongly correlate with churn."
    )

    col1, col2 = st.columns(2)
    with col1:
        contract_grp = filtered_df.groupby("Contract")["ChurnBinary"].mean().mul(100).reset_index()
        contract_grp.columns = ["Contract", "Churn Rate (%)"]
        fig_c = px.bar(
            contract_grp,
            x="Contract",
            y="Churn Rate (%)",
            color="Churn Rate (%)",
            color_continuous_scale="Reds",
            text_auto=".2f",
            title="Churn Rate (%) by Contract Type",
        )
        st.plotly_chart(fig_c, use_container_width=True)

    with col2:
        pay_grp = filtered_df.groupby("PaymentMethod")["ChurnBinary"].mean().mul(100).sort_values(ascending=True).reset_index()
        pay_grp.columns = ["PaymentMethod", "Churn Rate (%)"]
        fig_p = px.bar(
            pay_grp,
            y="PaymentMethod",
            x="Churn Rate (%)",
            orientation="h",
            color="Churn Rate (%)",
            color_continuous_scale="Reds",
            text_auto=".2f",
            title="Churn Rate (%) by Payment Method",
        )
        st.plotly_chart(fig_p, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig_t = px.histogram(
            filtered_df,
            x="tenure",
            color="Churn",
            nbins=24,
            barmode="overlay",
            color_discrete_map={"No": "#2E86AB", "Yes": "#E74C3C"},
            title="Tenure Distribution (Months) by Churn Status",
        )
        st.plotly_chart(fig_t, use_container_width=True)

    with col4:
        fig_mc = px.box(
            filtered_df,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            color_discrete_map={"No": "#2E86AB", "Yes": "#E74C3C"},
            title="Monthly Charges ($) Distribution: Retained vs. Churned",
        )
        st.plotly_chart(fig_mc, use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 3: CUSTOMER SEGMENTATION
# ---------------------------------------------------------------------------
elif page == "3. Customer Segmentation":
    st.subheader("Customer Segmentation (K-Means Clustering, k = 4)")
    st.write(
        "Customers were segmented using **K-Means clustering** on standardized **Tenure**, **Monthly Charges**, and **Contract Commitment**. "
        "This isolates high-value customers who are on flexible month-to-month plans and at immediate risk of leaving."
    )

    hv = hv_summary.iloc[0]
    st.info(
        f"**High-Value At-Risk Cohort (MonthlyCharges >= $70 & Month-to-month):** "
        f"**{int(hv['customer_count']):,} customers** ({hv['share_of_total_pct']}% of base) | "
        f"Churn Rate: **{hv['churn_rate_pct']}%** | Monthly Revenue Lost: **${hv['monthly_revenue_from_churned']:,.2f}/mo**"
    )

    col1, col2 = st.columns(2)
    with col1:
        fig_seg_bar = px.bar(
            seg_summary,
            x="SegmentName",
            y="churn_rate_pct",
            color="churn_rate_pct",
            color_continuous_scale="Reds",
            text_auto=".2f",
            title="Churn Rate (%) Across Customer Segments",
        )
        st.plotly_chart(fig_seg_bar, use_container_width=True)

    with col2:
        fig_seg_scatter = px.scatter(
            filtered_df.sample(min(2000, len(filtered_df)), random_state=42),
            x="tenure",
            y="MonthlyCharges",
            color="SegmentName",
            symbol="Churn",
            opacity=0.72,
            title="Customer Segments: Tenure vs. Monthly Charges",
        )
        st.plotly_chart(fig_seg_scatter, use_container_width=True)

    st.markdown("#### Segment Summary Table")
    st.dataframe(seg_summary, use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 4: MODEL COMPARISON & EVALUATION
# ---------------------------------------------------------------------------
elif page == "4. Model Comparison & Evaluation":
    st.subheader("Machine Learning Model Comparison & Evaluation")
    st.success(
        f"**Best Selected Model:** **{best_info['best_model_name']}** | "
        f"Test ROC-AUC: **{best_info['roc_auc']:.4f}** | "
        f"Test Recall: **{best_info['recall']:.4f}** | "
        f"Test F1-Score: **{best_info['f1_score']:.4f}**"
    )

    st.markdown("#### Model Performance Comparison Table (Test Set, N = 1,409)")
    st.dataframe(
        model_comp[["Model", "CV_ROC_AUC", "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]],
        use_container_width=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("##### Confusion Matrix (XGBoost)")
        st.image(Image.open(VIZ_DIR / "14_confusion_matrix.png"), use_container_width=True)
    with col2:
        st.markdown("##### ROC Curve Comparison")
        st.image(Image.open(VIZ_DIR / "15_roc_curve_comparison.png"), use_container_width=True)

    st.markdown("#### Top Feature Importances (Permutation Importance on ROC-AUC)")
    top12 = feat_imp.head(12).sort_values("Permutation_Importance", ascending=True)
    fig_imp = px.bar(
        top12,
        x="Permutation_Importance",
        y="Feature",
        orientation="h",
        color="Permutation_Importance",
        color_continuous_scale="Blues",
        title="Top 12 Churn Predictors (Mean ROC-AUC Drop When Permuted)",
    )
    st.plotly_chart(fig_imp, use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 5: LIVE CHURN PREDICTION
# ---------------------------------------------------------------------------
elif page == "5. Live Churn Prediction":
    st.subheader("Interactive Customer Churn Predictor")
    st.write(
        "Enter a customer's profile below to predict their real-time churn probability using the trained **XGBoost** model and preprocessing pipeline."
    )

    with st.form("churn_prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (Months)", 0, 72, 6)
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

        with col2:
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        with col3:
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=15.0, max_value=150.0, value=85.0, step=1.0)
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=10000.0,
                value=float(round(tenure * monthly_charges, 2)),
                step=10.0,
            )

        submitted = st.form_submit_button("Predict Customer Churn Risk", type="primary")

    if submitted:
        input_row = pd.DataFrame(
            [
                {
                    "tenure": tenure,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges,
                    "SeniorCitizen": senior,
                    "gender": gender,
                    "Partner": partner,
                    "Dependents": dependents,
                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet_service,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment_method,
                }
            ]
        )
        X_in = preprocessor.transform(input_row)
        prob = float(best_model.predict_proba(X_in)[0, 1])
        pred = int(best_model.predict(X_in)[0])

        risk_label = "HIGH RISK" if prob >= 0.60 else ("MEDIUM RISK" if prob >= 0.40 else "LOW RISK")
        risk_color = "#E74C3C" if prob >= 0.60 else ("#F39C12" if prob >= 0.40 else "#27AE60")

        res1, res2 = st.columns([1.2, 1.8])
        with res1:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%"},
                    title={"text": "Predicted Churn Probability"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": risk_color},
                        "steps": [
                            {"range": [0, 40], "color": "#eafaf1"},
                            {"range": [40, 60], "color": "#fef9e7"},
                            {"range": [60, 100], "color": "#fdedec"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with res2:
            st.markdown(f"### Prediction: **{'Likely to Churn' if pred == 1 else 'Likely to Stay'}** (`{risk_label}`)")
            st.write(f"**Estimated Churn Probability:** `{prob * 100:.2f}%`")
            st.markdown("**Recommended Action:**")
            if prob >= 0.60:
                st.error(
                    "Immediate retention intervention recommended: offer a 12-month loyalty discount, "
                    "migrate from Electronic Check to Auto-Pay (if applicable), and bundle Tech Support / Online Security."
                )
            elif prob >= 0.40:
                st.warning(
                    "Moderate churn risk: schedule a proactive customer check-in and present a 1-year contract upgrade incentive."
                )
            else:
                st.success(
                    "Low churn risk: maintain standard engagement and periodically reward loyalty milestones."
                )

# ---------------------------------------------------------------------------
# PAGE 6: BUSINESS RECOMMENDATIONS
# ---------------------------------------------------------------------------
elif page == "6. Business Recommendations":
    st.subheader("Actionable Business Recommendations & Impact Scenarios")
    st.write(
        "Prioritized retention strategies derived directly from EDA, K-Means segmentation, and XGBoost feature importance."
    )

    st.markdown("#### Prioritized Retention Strategy Table")
    st.dataframe(strategies, use_container_width=True)

    st.markdown("#### Illustrative Potential Impact Scenarios (Assumption-Based)")
    st.caption(
        "Note: Scenario figures below are assumption-based estimates (10%, 18%, and 25% churn recovery with 10%–15% offer costs) "
        "and are not guaranteed or proven outcomes."
    )
    st.dataframe(impact, use_container_width=True)

    fig_imp_scen = px.bar(
        impact,
        x="Scenario",
        y="Net_Annual_Revenue_Saved",
        color="Scenario",
        text_auto=",.0f",
        title="Projected Net Annual Revenue Saved ($) Under Illustrative Scenarios",
    )
    st.plotly_chart(fig_imp_scen, use_container_width=True)
