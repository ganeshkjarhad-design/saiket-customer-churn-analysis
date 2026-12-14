"""
Task 2: Exploratory Data Analysis (EDA) & Visualization
SaiKet Systems Data Science Internship — Customer Churn Analysis and Prediction
Author: Ganesh Kailas Jarhad
"""

import os
import json
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_saiket_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = PROJECT_ROOT / "dataset" / "telco_churn_cleaned.csv"
VIZ_DIR = PROJECT_ROOT / "visualizations"
EDA_REPORT_PATH = PROJECT_ROOT / "reports" / "02_eda_findings_report.md"
EDA_METRICS_PATH = PROJECT_ROOT / "reports" / "eda_metrics.json"

# Consistent visual theme
sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"No": "#2E86AB", "Yes": "#E74C3C"}
ACCENT_COLORS = ["#2E86AB", "#F39C12", "#E74C3C", "#27AE60", "#8E44AD"]


def _save_fig(fig: plt.Figure, filename: str) -> None:
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(VIZ_DIR / filename, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _churn_rate_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    grp = (
        df.groupby(col, observed=False)
        .agg(total=("ChurnBinary", "count"), churned=("ChurnBinary", "sum"), churn_rate=("ChurnBinary", "mean"))
        .reset_index()
    )
    grp["churn_rate_pct"] = (grp["churn_rate"] * 100).round(2)
    return grp


def run_eda() -> dict:
    df = pd.read_csv(CLEANED_DATA_PATH)
    metrics = {}

    # 1. Overall Churn Rate
    churn_counts = df["Churn"].value_counts()
    churn_pcts = (df["Churn"].value_counts(normalize=True) * 100).round(2)
    metrics["overall"] = {
        "total_customers": int(len(df)),
        "retained": int(churn_counts["No"]),
        "churned": int(churn_counts["Yes"]),
        "retained_pct": float(churn_pcts["No"]),
        "churned_pct": float(churn_pcts["Yes"]),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.countplot(data=df, x="Churn", hue="Churn", palette=PALETTE, legend=False, ax=axes[0])
    axes[0].set_title("Customer Churn Count", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Churn Status")
    axes[0].set_ylabel("Number of Customers")
    for p in axes[0].patches:
        h = p.get_height()
        axes[0].annotate(f"{int(h):,}", (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontweight="bold")

    axes[1].pie(
        [churn_counts["No"], churn_counts["Yes"]],
        labels=[f"Retained ({churn_pcts['No']:.2f}%)", f"Churned ({churn_pcts['Yes']:.2f}%)"],
        colors=[PALETTE["No"], PALETTE["Yes"]],
        startangle=90,
        wedgeprops={"width": 0.45, "edgecolor": "white"},
        textprops={"fontsize": 11, "fontweight": "bold"},
    )
    axes[1].set_title("Overall Churn Rate Share", fontsize=13, fontweight="bold")
    fig.suptitle("Overall Customer Churn Distribution (N = 7,043)", fontsize=14, fontweight="bold", y=1.02)
    _save_fig(fig, "01_overall_churn_rate.png")

    # 2. Gender Distribution & Churn
    gender_tbl = _churn_rate_table(df, "gender")
    metrics["gender"] = gender_tbl.to_dict(orient="records")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.countplot(data=df, x="gender", hue="Churn", palette=PALETTE, ax=axes[0])
    axes[0].set_title("Customer Count by Gender & Churn", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Gender")
    axes[0].set_ylabel("Customer Count")

    sns.barplot(data=gender_tbl, x="gender", y="churn_rate_pct", hue="gender", palette="Blues_d", legend=False, ax=axes[1])
    axes[1].set_title("Churn Rate (%) by Gender", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Gender")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, 35)
    for p in axes[1].patches:
        h = p.get_height()
        axes[1].annotate(f"{h:.2f}%", (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontweight="bold")
    _save_fig(fig, "02_churn_by_gender.png")

    # 3. Partner & Dependents
    partner_tbl = _churn_rate_table(df, "Partner")
    dep_tbl = _churn_rate_table(df, "Dependents")
    metrics["partner"] = partner_tbl.to_dict(orient="records")
    metrics["dependents"] = dep_tbl.to_dict(orient="records")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.barplot(data=partner_tbl, x="Partner", y="churn_rate_pct", hue="Partner", palette=["#E67E22", "#2E86AB"], legend=False, ax=axes[0])
    axes[0].set_title("Churn Rate (%) by Partner Status", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, 40)
    for p in axes[0].patches:
        h = p.get_height()
        axes[0].annotate(f"{h:.2f}%", (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontweight="bold")

    sns.barplot(data=dep_tbl, x="Dependents", y="churn_rate_pct", hue="Dependents", palette=["#E67E22", "#27AE60"], legend=False, ax=axes[1])
    axes[1].set_title("Churn Rate (%) by Dependent Status", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, 40)
    for p in axes[1].patches:
        h = p.get_height()
        axes[1].annotate(f"{h:.2f}%", (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontweight="bold")
    fig.suptitle("Impact of Family Structure on Customer Churn", fontsize=14, fontweight="bold", y=1.02)
    _save_fig(fig, "03_churn_by_partner_dependents.png")

    # 4. Tenure Distribution & Churn
    metrics["tenure"] = {
        "mean_retained": round(float(df.loc[df["Churn"] == "No", "tenure"].mean()), 2),
        "median_retained": round(float(df.loc[df["Churn"] == "No", "tenure"].median()), 2),
        "mean_churned": round(float(df.loc[df["Churn"] == "Yes", "tenure"].mean()), 2),
        "median_churned": round(float(df.loc[df["Churn"] == "Yes", "tenure"].median()), 2),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    sns.histplot(data=df, x="tenure", hue="Churn", kde=True, bins=24, palette=PALETTE, element="step", ax=axes[0])
    axes[0].set_title("Tenure Distribution by Churn Status", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Tenure (Months)")
    axes[0].set_ylabel("Customer Count")

    sns.boxplot(data=df, x="Churn", y="tenure", hue="Churn", palette=PALETTE, legend=False, ax=axes[1])
    axes[1].set_title("Tenure Comparison: Retained vs. Churned", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Churn Status")
    axes[1].set_ylabel("Tenure (Months)")
    _save_fig(fig, "04_tenure_distribution_churn.png")

    # 5. Churn Across Contract Types
    contract_order = ["Month-to-month", "One year", "Two year"]
    contract_tbl = _churn_rate_table(df, "Contract")
    contract_tbl["Contract"] = pd.Categorical(contract_tbl["Contract"], categories=contract_order, ordered=True)
    contract_tbl = contract_tbl.sort_values("Contract")
    metrics["contract"] = contract_tbl.to_dict(orient="records")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    sns.countplot(data=df, x="Contract", order=contract_order, hue="Churn", palette=PALETTE, ax=axes[0])
    axes[0].set_title("Customer Volume by Contract Type & Churn", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Contract Type")
    axes[0].set_ylabel("Customer Count")

    sns.barplot(data=contract_tbl, x="Contract", y="churn_rate_pct", hue="Contract", palette=["#E74C3C", "#F39C12", "#27AE60"], legend=False, ax=axes[1])
    axes[1].set_title("Churn Rate (%) by Contract Type", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Contract Type")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, 50)
    for p in axes[1].patches:
        h = p.get_height()
        axes[1].annotate(f"{h:.2f}%", (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontweight="bold")
    _save_fig(fig, "05_churn_by_contract.png")

    # 6. Churn Across Payment Methods
    pay_tbl = _churn_rate_table(df, "PaymentMethod").sort_values("churn_rate_pct", ascending=False)
    metrics["payment_method"] = pay_tbl.to_dict(orient="records")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.barplot(data=pay_tbl, y="PaymentMethod", x="churn_rate_pct", hue="PaymentMethod", palette="Reds_r", legend=False, ax=ax)
    ax.set_title("Churn Rate (%) Across Payment Methods", fontsize=13, fontweight="bold")
    ax.set_xlabel("Churn Rate (%)")
    ax.set_ylabel("Payment Method")
    ax.set_xlim(0, 55)
    for p in ax.patches:
        w = p.get_width()
        ax.annotate(f"{w:.2f}%", (w + 0.6, p.get_y() + p.get_height() / 2), va="center", fontweight="bold")
    _save_fig(fig, "06_churn_by_payment_method.png")

    # 7. MonthlyCharges & TotalCharges
    metrics["charges"] = {
        "monthly_mean_retained": round(float(df.loc[df["Churn"] == "No", "MonthlyCharges"].mean()), 2),
        "monthly_mean_churned": round(float(df.loc[df["Churn"] == "Yes", "MonthlyCharges"].mean()), 2),
        "total_mean_retained": round(float(df.loc[df["Churn"] == "No", "TotalCharges"].mean()), 2),
        "total_mean_churned": round(float(df.loc[df["Churn"] == "Yes", "TotalCharges"].mean()), 2),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", fill=True, common_norm=False, palette=PALETTE, alpha=0.45, ax=axes[0])
    axes[0].set_title("Monthly Charges Distribution by Churn", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Monthly Charges ($)")

    sns.kdeplot(data=df, x="TotalCharges", hue="Churn", fill=True, common_norm=False, palette=PALETTE, alpha=0.45, ax=axes[1])
    axes[1].set_title("Total Charges Distribution by Churn", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Total Charges ($)")
    _save_fig(fig, "07_monthly_total_charges_churn.png")

    # 8. Internet Service & TechSupport / OnlineSecurity
    net_tbl = _churn_rate_table(df, "InternetService")
    sec_tbl = _churn_rate_table(df, "OnlineSecurity")
    tech_tbl = _churn_rate_table(df, "TechSupport")
    metrics["internet_service"] = net_tbl.to_dict(orient="records")
    metrics["online_security"] = sec_tbl.to_dict(orient="records")
    metrics["tech_support"] = tech_tbl.to_dict(orient="records")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    sns.barplot(data=net_tbl, x="InternetService", y="churn_rate_pct", hue="InternetService", palette=["#2E86AB", "#E74C3C", "#27AE60"], legend=False, ax=axes[0])
    axes[0].set_title("Churn Rate (%) by Internet Service Type", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, 50)
    for p in axes[0].patches:
        h = p.get_height()
        axes[0].annotate(f"{h:.2f}%", (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontweight="bold")

    sns.barplot(data=tech_tbl, x="TechSupport", y="churn_rate_pct", hue="TechSupport", palette=["#E74C3C", "#27AE60", "#95A5A6"], legend=False, ax=axes[1])
    axes[1].set_title("Churn Rate (%) by Tech Support Availability", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, 50)
    for p in axes[1].patches:
        h = p.get_height()
        axes[1].annotate(f"{h:.2f}%", (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontweight="bold")
    _save_fig(fig, "08_churn_by_internet_service_security.png")

    # 9. Senior Citizen & Paperless Billing
    senior_tbl = _churn_rate_table(df, "SeniorCitizen")
    paper_tbl = _churn_rate_table(df, "PaperlessBilling")
    metrics["senior_citizen"] = senior_tbl.to_dict(orient="records")
    metrics["paperless_billing"] = paper_tbl.to_dict(orient="records")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    sns.barplot(data=senior_tbl, x="SeniorCitizen", y="churn_rate_pct", hue="SeniorCitizen", palette=["#2E86AB", "#E74C3C"], legend=False, ax=axes[0])
    axes[0].set_title("Churn Rate (%) by Senior Citizen (0=No, 1=Yes)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, 50)
    for p in axes[0].patches:
        h = p.get_height()
        axes[0].annotate(f"{h:.2f}%", (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontweight="bold")

    sns.barplot(data=paper_tbl, x="PaperlessBilling", y="churn_rate_pct", hue="PaperlessBilling", palette=["#27AE60", "#E67E22"], legend=False, ax=axes[1])
    axes[1].set_title("Churn Rate (%) by Paperless Billing", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, 50)
    for p in axes[1].patches:
        h = p.get_height()
        axes[1].annotate(f"{h:.2f}%", (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontweight="bold")
    _save_fig(fig, "09_churn_by_senior_paperless.png")

    # 10. Numeric Correlation Heatmap
    num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "ChurnBinary"]
    corr = df[num_cols].corr().round(3)
    metrics["correlations"] = corr["ChurnBinary"].to_dict()

    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.5, ax=ax)
    ax.set_title("Correlation Matrix of Numeric Features & Churn", fontsize=13, fontweight="bold")
    _save_fig(fig, "10_numeric_correlation_heatmap.png")

    # Save metrics JSON
    with open(EDA_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Generate EDA Findings Report
    c_m2m = next(r for r in metrics["contract"] if r["Contract"] == "Month-to-month")["churn_rate_pct"]
    c_1yr = next(r for r in metrics["contract"] if r["Contract"] == "One year")["churn_rate_pct"]
    c_2yr = next(r for r in metrics["contract"] if r["Contract"] == "Two year")["churn_rate_pct"]
    p_ec = next(r for r in metrics["payment_method"] if "Electronic check" in r["PaymentMethod"])["churn_rate_pct"]

    report = [
        "# Task 2: Exploratory Data Analysis (EDA) Findings Report",
        "",
        f"**Dataset:** Cleaned IBM Telco Customer Churn (`N = {metrics['overall']['total_customers']:,}`)",
        "",
        "## 1. Key Quantitative Findings",
        f"- **Overall Churn Rate:** {metrics['overall']['churned_pct']}% ({metrics['overall']['churned']:,} churned vs. {metrics['overall']['retained']:,} retained).",
        f"- **Gender:** Virtually identical churn rates across Female and Male customers (~26–27%), showing gender is not a primary churn driver.",
        f"- **Partner & Dependents:** Customers without partners or dependents churn at noticeably higher rates than customers with family ties.",
        f"- **Tenure:** Churned customers have a much shorter average tenure (**{metrics['tenure']['mean_churned']} months**, median **{metrics['tenure']['median_churned']}**) compared to retained customers (**{metrics['tenure']['mean_retained']} months**, median **{metrics['tenure']['median_retained']}**).",
        f"- **Contract Type:** Month-to-month contracts exhibit a **{c_m2m}%** churn rate, compared to **{c_1yr}%** for One-year and **{c_2yr}%** for Two-year contracts.",
        f"- **Payment Method:** Electronic check users have the highest churn rate at **{p_ec}%**, far above automatic bank transfer or credit card payments.",
        f"- **Charges:** Churned customers pay higher average monthly charges (**\${metrics['charges']['monthly_mean_churned']}**) than retained customers (**\${metrics['charges']['monthly_mean_retained']}**), while having lower total charges due to shorter tenure.",
        "- **Service Add-ons:** Fiber optic internet customers and customers lacking `OnlineSecurity` or `TechSupport` show elevated churn.",
        "",
        "## 2. Generated Visualizations (`visualizations/`)",
        "1. `01_overall_churn_rate.png`",
        "2. `02_churn_by_gender.png`",
        "3. `03_churn_by_partner_dependents.png`",
        "4. `04_tenure_distribution_churn.png`",
        "5. `05_churn_by_contract.png`",
        "6. `06_churn_by_payment_method.png`",
        "7. `07_monthly_total_charges_churn.png`",
        "8. `08_churn_by_internet_service_security.png`",
        "9. `09_churn_by_senior_paperless.png`",
        "10. `10_numeric_correlation_heatmap.png`",
    ]
    EDA_REPORT_PATH.write_text("\n".join(report), encoding="utf-8")
    print("Task 2 EDA completed: 10 charts and findings report generated.")
    return metrics


if __name__ == "__main__":
    run_eda()
