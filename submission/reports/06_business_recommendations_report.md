# Task 6: Business Recommendations & Potential Impact Analysis

## 1. Baseline Business Snapshot (From Observed Dataset)
- **Total Customers:** 7,043
- **Churned Customers:** 1,869 (**26.54%**)
- **Total Monthly Recurring Revenue (MRR):** \$456,116.60
- **Monthly Revenue Lost to Churn:** **\$139,130.85/month** (**\$1,669,570.20/year** annualized)
- **High-Value At-Risk Cohort (`MonthlyCharges >= \$70` & `Month-to-month`):** 2,104 customers, 1,111 churned (**\$96,996.80/month** lost)

## 2. Actionable Retention & Marketing Strategies

| Priority | Target Segment | Observed Evidence | Recommended Action |
|---|---|---|---|
| P1 - Critical | High-Value At-Risk (Month-to-month, MonthlyCharges >= $70) | 52.80% churn rate; $96,996.80/mo lost from 1,111 churned customers | Offer 12-month loyalty discount (10-15% off or free speed/security bundle) + dedicated retention specialist outreach |
| P1 - Critical | Electronic Check Payers | 45.29% churn rate across Electronic Check users (highest among payment methods) | Incentivize auto-pay migration ($5/mo credit or one-time $15 bill credit for Bank Transfer / Credit Card auto-pay) |
| P2 - High | New Customers (Tenure <= 12 months) | Churned customers average 17.98 mo tenure (median 10.0 mo) vs 37.57 mo for retained | Structured 90-day onboarding check-ins, proactive installation quality audit, and 6-month milestone perk |
| P2 - High | Fiber Optic Users Without TechSupport / OnlineSecurity | Fiber optic & missing TechSupport/OnlineSecurity rank among top XGBoost churn drivers | Bundle complimentary 3-month OnlineSecurity + priority TechSupport trial with Fiber plans |
| P3 - Medium | Predicted High-Risk Queue (XGBoost Prob >= 0.60) | XGBoost achieves 84.50% ROC-AUC and 81.55% Recall on unseen test customers | Deploy weekly churn-scoring pipeline to trigger automated CRM retention workflows |

## 3. Potential Business Impact (Assumption-Based Scenarios)
> **Disclaimer:** The figures below are **illustrative scenario estimates** derived from explicit assumptions, not guaranteed or proven outcomes. Actual results depend on campaign execution, offer acceptance rates, and customer price elasticity.

**Explicit Assumptions:**
- Baseline monthly revenue lost to churn is **\$139,130.85** across **1,869** churned customers.
- Retention incentives (discounts/credits) cost **10%–15%** of the saved monthly revenue.

| Scenario | Assumed Churn Reduction | Customers Retained | Projected Churn Rate | Net Monthly Savings ($) | Net Annualized Savings ($) |
|---|---:|---:|---:|---:|---:|
| Conservative (10% churn reduction) | 10.0% | 187 | 23.88% | \$12,521.78 | \$150,261.32 |
| Moderate (18% churn reduction) | 18.0% | 336 | 21.77% | \$22,038.33 | \$264,459.92 |
| Target / Stretch (25% churn reduction) | 25.0% | 467 | 19.91% | \$29,565.31 | \$354,783.67 |

## 4. Final Business Conclusion
By combining **XGBoost churn risk scoring (84.50% ROC-AUC, 81.55% Recall)** with targeted contract migration, auto-pay incentives, and early-tenure onboarding, the telecom operator can focus retention budgets on the highest-ROI customers—specifically the **2,104 High-Value Month-to-Month** subscribers who account for the majority of preventable revenue loss.