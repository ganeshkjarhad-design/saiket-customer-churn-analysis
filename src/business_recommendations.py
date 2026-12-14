"""
Task 6: Business Recommendations & Scenario Impact Analysis
SaiKet Systems Data Science Internship — Customer Churn Analysis and Prediction
Author: Ganesh Kailas Jarhad
"""

from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEGMENTED_DATA_PATH = PROJECT_ROOT / "dataset" / "telco_churn_segmented.csv"
STRATEGY_CSV = PROJECT_ROOT / "reports" / "actionable_strategy_table.csv"
IMPACT_CSV = PROJECT_ROOT / "reports" / "potential_impact_analysis.csv"
BIZ_REPORT_PATH = PROJECT_ROOT / "reports" / "06_business_recommendations_report.md"


def run_business_recommendations() -> None:
    df = pd.read_csv(SEGMENTED_DATA_PATH)

    total_customers = len(df)
    churned_customers = int(df["ChurnBinary"].sum())
    baseline_churn_rate = churned_customers / total_customers * 100
    total_monthly_rev = float(df["MonthlyCharges"].sum())
    churned_monthly_rev = float(df.loc[df["ChurnBinary"] == 1, "MonthlyCharges"].sum())
    annualized_churned_rev = churned_monthly_rev * 12

    hv_df = df[df["HighValueAtRisk"] == 1]
    hv_churned = int(hv_df["ChurnBinary"].sum())
    hv_churned_rev = float(hv_df.loc[hv_df["ChurnBinary"] == 1, "MonthlyCharges"].sum())

    # Actionable Strategy Table
    strategies = [
        {
            "Priority": "P1 - Critical",
            "Target_Segment": "High-Value At-Risk (Month-to-month, MonthlyCharges >= $70)",
            "Observed_Evidence": "52.80% churn rate; $96,996.80/mo lost from 1,111 churned customers",
            "Recommended_Action": "Offer 12-month loyalty discount (10-15% off or free speed/security bundle) + dedicated retention specialist outreach",
            "Expected_Mechanism": "Converts volatile month-to-month high-ARPU users into 1-year or 2-year commitments",
        },
        {
            "Priority": "P1 - Critical",
            "Target_Segment": "Electronic Check Payers",
            "Observed_Evidence": "45.29% churn rate across Electronic Check users (highest among payment methods)",
            "Recommended_Action": "Incentivize auto-pay migration ($5/mo credit or one-time $15 bill credit for Bank Transfer / Credit Card auto-pay)",
            "Expected_Mechanism": "Reduces involuntary/friction-driven churn from manual monthly payment reminders",
        },
        {
            "Priority": "P2 - High",
            "Target_Segment": "New Customers (Tenure <= 12 months)",
            "Observed_Evidence": "Churned customers average 17.98 mo tenure (median 10.0 mo) vs 37.57 mo for retained",
            "Recommended_Action": "Structured 90-day onboarding check-ins, proactive installation quality audit, and 6-month milestone perk",
            "Expected_Mechanism": "Bridges the early-life 'valley of death' where churn risk is highest",
        },
        {
            "Priority": "P2 - High",
            "Target_Segment": "Fiber Optic Users Without TechSupport / OnlineSecurity",
            "Observed_Evidence": "Fiber optic & missing TechSupport/OnlineSecurity rank among top XGBoost churn drivers",
            "Recommended_Action": "Bundle complimentary 3-month OnlineSecurity + priority TechSupport trial with Fiber plans",
            "Expected_Mechanism": "Increases product stickiness and resolves service quality frustration before cancellation",
        },
        {
            "Priority": "P3 - Medium",
            "Target_Segment": "Predicted High-Risk Queue (XGBoost Prob >= 0.60)",
            "Observed_Evidence": "XGBoost achieves 84.50% ROC-AUC and 81.55% Recall on unseen test customers",
            "Recommended_Action": "Deploy weekly churn-scoring pipeline to trigger automated CRM retention workflows",
            "Expected_Mechanism": "Focuses retention budget on genuinely high-risk accounts rather than blanket discounts",
        },
    ]
    strategy_df = pd.DataFrame(strategies)
    strategy_df.to_csv(STRATEGY_CSV, index=False)

    # Scenario Impact Analysis (Explicitly Assumption-Based)
    # Assume retention campaigns recover X% of currently churning customers (Conservative: 10%, Moderate: 18%, Stretch: 25%)
    scenarios = []
    for label, recovery_pct, offer_cost_pct in [
        ("Conservative (10% churn reduction)", 0.10, 0.10),
        ("Moderate (18% churn reduction)", 0.18, 0.12),
        ("Target / Stretch (25% churn reduction)", 0.25, 0.15),
    ]:
        saved_customers = round(churned_customers * recovery_pct)
        new_churned = churned_customers - saved_customers
        new_churn_rate = new_churned / total_customers * 100
        gross_monthly_saved = churned_monthly_rev * recovery_pct
        retention_offer_cost = gross_monthly_saved * offer_cost_pct
        net_monthly_saved = gross_monthly_saved - retention_offer_cost
        net_annual_saved = net_monthly_saved * 12
        scenarios.append(
            {
                "Scenario": label,
                "Assumed_Churn_Reduction_Pct": round(recovery_pct * 100, 1),
                "Assumed_Offer_Cost_Pct_of_Saved_Rev": round(offer_cost_pct * 100, 1),
                "Customers_Retained": int(saved_customers),
                "Projected_Churn_Rate_Pct": round(new_churn_rate, 2),
                "Gross_Monthly_Revenue_Saved": round(gross_monthly_saved, 2),
                "Net_Monthly_Revenue_Saved": round(net_monthly_saved, 2),
                "Net_Annual_Revenue_Saved": round(net_annual_saved, 2),
            }
        )
    impact_df = pd.DataFrame(scenarios)
    impact_df.to_csv(IMPACT_CSV, index=False)

    # Write Business Recommendations Report
    lines = [
        "# Task 6: Business Recommendations & Potential Impact Analysis",
        "",
        "## 1. Baseline Business Snapshot (From Observed Dataset)",
        f"- **Total Customers:** {total_customers:,}",
        f"- **Churned Customers:** {churned_customers:,} (**{baseline_churn_rate:.2f}%**)",
        f"- **Total Monthly Recurring Revenue (MRR):** \${total_monthly_rev:,.2f}",
        f"- **Monthly Revenue Lost to Churn:** **\${churned_monthly_rev:,.2f}/month** (**\${annualized_churned_rev:,.2f}/year** annualized)",
        f"- **High-Value At-Risk Cohort (`MonthlyCharges >= \$70` & `Month-to-month`):** {len(hv_df):,} customers, {hv_churned:,} churned (**\${hv_churned_rev:,.2f}/month** lost)",
        "",
        "## 2. Actionable Retention & Marketing Strategies",
        "",
        "| Priority | Target Segment | Observed Evidence | Recommended Action |",
        "|---|---|---|---|",
    ]
    for s in strategies:
        lines.append(f"| {s['Priority']} | {s['Target_Segment']} | {s['Observed_Evidence']} | {s['Recommended_Action']} |")

    lines.extend(
        [
            "",
            "## 3. Potential Business Impact (Assumption-Based Scenarios)",
            "> **Disclaimer:** The figures below are **illustrative scenario estimates** derived from explicit assumptions, not guaranteed or proven outcomes. Actual results depend on campaign execution, offer acceptance rates, and customer price elasticity.",
            "",
            "**Explicit Assumptions:**",
            "- Baseline monthly revenue lost to churn is **\$" + f"{churned_monthly_rev:,.2f}" + "** across **1,869** churned customers.",
            "- Retention incentives (discounts/credits) cost **10%–15%** of the saved monthly revenue.",
            "",
            "| Scenario | Assumed Churn Reduction | Customers Retained | Projected Churn Rate | Net Monthly Savings ($) | Net Annualized Savings ($) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in impact_df.iterrows():
        lines.append(
            f"| {r['Scenario']} | {r['Assumed_Churn_Reduction_Pct']:.1f}% | {int(r['Customers_Retained']):,} | "
            f"{r['Projected_Churn_Rate_Pct']:.2f}% | \${r['Net_Monthly_Revenue_Saved']:,.2f} | \${r['Net_Annual_Revenue_Saved']:,.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Final Business Conclusion",
            "By combining **XGBoost churn risk scoring (84.50% ROC-AUC, 81.55% Recall)** with targeted contract migration, auto-pay incentives, and early-tenure onboarding, the telecom operator can focus retention budgets on the highest-ROI customers—specifically the **2,104 High-Value Month-to-Month** subscribers who account for the majority of preventable revenue loss.",
        ]
    )
    BIZ_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("Task 6 Business Recommendations completed.")


if __name__ == "__main__":
    run_business_recommendations()
