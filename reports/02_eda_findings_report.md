# Task 2: Exploratory Data Analysis (EDA) Findings Report

**Dataset:** Cleaned IBM Telco Customer Churn (`N = 7,043`)

## 1. Key Quantitative Findings
- **Overall Churn Rate:** 26.54% (1,869 churned vs. 5,174 retained).
- **Gender:** Virtually identical churn rates across Female and Male customers (~26–27%), showing gender is not a primary churn driver.
- **Partner & Dependents:** Customers without partners or dependents churn at noticeably higher rates than customers with family ties.
- **Tenure:** Churned customers have a much shorter average tenure (**17.98 months**, median **10.0**) compared to retained customers (**37.57 months**, median **38.0**).
- **Contract Type:** Month-to-month contracts exhibit a **42.71%** churn rate, compared to **11.27%** for One-year and **2.83%** for Two-year contracts.
- **Payment Method:** Electronic check users have the highest churn rate at **45.29%**, far above automatic bank transfer or credit card payments.
- **Charges:** Churned customers pay higher average monthly charges (**\$74.44**) than retained customers (**\$61.27**), while having lower total charges due to shorter tenure.
- **Service Add-ons:** Fiber optic internet customers and customers lacking `OnlineSecurity` or `TechSupport` show elevated churn.

## 2. Generated Visualizations (`visualizations/`)
1. `01_overall_churn_rate.png`
2. `02_churn_by_gender.png`
3. `03_churn_by_partner_dependents.png`
4. `04_tenure_distribution_churn.png`
5. `05_churn_by_contract.png`
6. `06_churn_by_payment_method.png`
7. `07_monthly_total_charges_churn.png`
8. `08_churn_by_internet_service_security.png`
9. `09_churn_by_senior_paperless.png`
10. `10_numeric_correlation_heatmap.png`