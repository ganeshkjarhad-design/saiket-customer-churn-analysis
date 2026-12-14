# Project Demonstration Video Script (5 Minutes)

**Title:** Customer Churn Analysis and Prediction — SaiKet Systems Data Science Internship  
**Presenter:** Ganesh Kailas Jarhad  
**Target Duration:** ~5:00 (4–6 minutes)

---

### [00:00 – 00:35] Scene 1: Project Introduction
**Visual:** Title slide (`presentation/Customer_Churn_Analysis_and_Prediction.pptx` Slide 1) & VS Code project tree.  
**Narration:**  
Hello everyone, I am Ganesh Kailas Jarhad, Data Science Intern at SaiKet Systems. Today I am presenting my end-to-end internship project: Customer Churn Analysis and Prediction. Retaining an existing telecom customer is far more cost-effective than acquiring a new one. In this project, we analyze real telecommunications customer data, segment high-risk customers, build tuned machine learning models, and deploy an interactive Streamlit dashboard.

### [00:35 – 01:15] Scene 2: Dataset & Data Preparation (Task 1)
**Visual:** `notebooks/01_data_preparation.ipynb` and `reports/01_data_quality_summary.md`.  
**Narration:**  
We used the public IBM Telco Customer Churn dataset containing 7,043 customers and 21 attributes, including demographics, subscribed services, contract terms, and billing charges. During Task 1, we verified zero duplicate rows, converted `TotalCharges` from text to numeric, and imputed 11 blank entries—all belonging to zero-tenure customers—with zero dollars. To prevent data leakage, we performed a stratified 80/20 train-test split before fitting our `StandardScaler` and `OneHotEncoder` pipeline on the training set.

### [01:15 – 02:05] Scene 3: Exploratory Data Analysis (Task 2)
**Visual:** `visualizations/01_overall_churn_rate.png`, `05_churn_by_contract.png`, `06_churn_by_payment_method.png`.  
**Narration:**  
In Task 2, our exploratory analysis revealed an overall churn rate of 26.54%, representing 1,869 churned customers and 139,130.85 dollars in lost monthly revenue. Gender has almost no effect on churn, whereas contract type and payment method are decisive. Month-to-month customers churn at 42.71% compared to just 2.83% for two-year contracts. Similarly, Electronic Check users churn at 45.29%, and churned customers average only 17.98 months of tenure versus 37.57 months for retained customers.

### [02:05 – 02:50] Scene 4: Customer Segmentation (Task 3)
**Visual:** `visualizations/12_customer_segments_scatter.png` and `13_segment_churn_comparison.png`.  
**Narration:**  
In Task 3, we applied K-Means clustering with k equals 4 on standardized tenure, monthly charges, and contract commitment, achieving a silhouette score of 0.398. This separated our customer base into four clear segments, led by High-Value At-Risk Month-to-Month Premium users at a 46.89% churn rate. Isolating customers paying 70 dollars or more per month on month-to-month contracts revealed 2,104 high-value at-risk customers with a 52.80% churn rate, accounting for 96,996.80 dollars in monthly lost revenue.

### [02:50 – 03:45] Scene 5: Model Training & Evaluation (Tasks 4 & 5)
**Visual:** `visualizations/15_roc_curve_comparison.png`, `14_confusion_matrix.png`, `16_feature_importance.png`.  
**Narration:**  
For Task 4, we trained and tuned four classifiers—Logistic Regression, Decision Tree, Random Forest, and XGBoost—using 5-fold stratified GridSearchCV with balanced class weights. XGBoost emerged as our top model with a Test ROC-AUC of 0.8450 and 81.55% Recall, correctly catching 305 of 374 churners in the unseen test set. Permutation importance confirmed that tenure, two-year contracts, internet service type, and electronic check payments are the strongest predictors of churn.

### [03:45 – 04:30] Scene 6: Live Streamlit Dashboard & Prediction Demo
**Visual:** Screen recording of `streamlit run dashboard/app.py` navigating Overview, Segmentation, Model Evaluation, and submitting a customer profile in Live Churn Prediction.  
**Narration:**  
To make these insights accessible to non-technical stakeholders, I built an interactive Streamlit dashboard. It features global filters, real-time KPIs, interactive Plotly charts, and a Live Churn Prediction tab. When we enter a high-risk profile—such as a 6-month Fiber Optic customer on a month-to-month contract paying 85 dollars via Electronic Check—the XGBoost model predicts an 82.58% churn probability and recommends immediate retention outreach.

### [04:30 – 05:05] Scene 7: Business Recommendations & Conclusion (Task 6)
**Visual:** `screenshots/06_business_recommendations.png` and Slide 12.  
**Narration:**  
Finally, in Task 6, we translated our findings into prioritized strategies: offering 12-month loyalty discounts to high-value month-to-month customers, incentivizing auto-pay migration for electronic check users, and bundling tech support with fiber plans. Under explicit assumption-based scenarios of 10% to 25% churn recovery, net annual savings could range from 150,261 to 354,784 dollars. Thank you to SaiKet Systems for this opportunity.
