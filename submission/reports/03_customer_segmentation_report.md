# Task 3: Customer Segmentation Interpretation Report

## 1. Methodology
- **Technique:** K-Means Clustering (`k = 4`, `random_state=42`, `n_init=10`) on standardized `tenure`, `MonthlyCharges`, and ordinal `ContractScore` (`Month-to-month=0`, `One year=1`, `Two year=2`).
- **Cluster Quality:** Silhouette Score at `k = 4` is **0.398** (evaluated across `k = 2..6`).

## 2. Segment Profiles & Churn Comparison

| Segment | Customers | Share (%) | Churn Rate (%) | Avg Tenure (mo) | Avg Monthly Charges ($) | Monthly Revenue ($) |
|---|---:|---:|---:|---:|---:|---:|
| High-Value At-Risk (M2M Premium) | 2,640 | 37.48% | 46.89% | 22.2 | \$83.60 | \$220,697.45 |
| Budget New / Low-Spend | 1,695 | 24.07% | 26.96% | 11.3 | \$34.96 | \$59,252.80 |
| Loyal Premium Champions | 1,582 | 22.46% | 9.61% | 61.2 | \$90.65 | \$143,409.70 |
| Loyal Budget Long-Term | 1,126 | 15.99% | 1.95% | 47.5 | \$29.09 | \$32,756.65 |

## 3. High-Value Customers at Risk of Churn
- **Definition:** Customers with `MonthlyCharges >= \$70.00` on `Month-to-month` contracts.
- **Cohort Size:** **2,104** customers (**29.87%** of customer base).
- **Cohort Churn Rate:** **52.8%** (1,111 churned customers).
- **Average Monthly Bill:** **\$87.46** (avg tenure: **22.29 months**).
- **Monthly Revenue at Risk:** **\$184,014.80/month** total in cohort, of which **\$96,996.80/month** has already churned.

## 4. Saved Artifacts
- Segmented dataset: `dataset/telco_churn_segmented.csv`
- Segment summary: `reports/segment_summary.csv`
- High-value at-risk summary: `reports/high_value_at_risk_summary.csv`
- Charts: `visualizations/11_segmentation_elbow_silhouette.png`, `12_customer_segments_scatter.png`, `13_segment_churn_comparison.png`