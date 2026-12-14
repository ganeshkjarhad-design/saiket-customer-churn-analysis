# Video Script: Customer Churn Analysis and Prediction
**Total Duration:** 5.65 minutes

## Scene 1: Introduction (24.0s)
Hello everyone. My name is Ganesh Kailas Jarhad. I am a Data Science Intern at SaiKet Systems. In this project, I worked on Customer Churn Analysis and Prediction. The main objective is to understand customer behaviour and identify customers who are likely to leave a service.

## Scene 2: Problem Statement (40.0s)
Customer churn refers to the percentage of subscribers who discontinue their service within a given period. In our telecommunications dataset of 7,043 customers, 26.54 percent—or 1,869 customers—churned, representing 139,130 dollars in lost monthly recurring revenue. Because acquiring new customers is far more expensive than retaining existing ones, businesses need early warning systems to identify at-risk accounts before they leave.

## Scene 3: Data Preparation (39.3s)
In Task 1, we loaded the real IBM Telco Customer Churn dataset with 7,043 rows and 21 attributes. We verified zero duplicate records, converted TotalCharges from text to numeric, and imputed 11 blank entries—all belonging to zero-tenure customers—with zero dollars. To prevent data leakage, we performed a stratified 80/20 train-test split before fitting StandardScaler and OneHotEncoder inside a scikit-learn ColumnTransformer, creating 30 clean modeling features.

## Scene 4: Exploratory Data Analysis (44.4s)
In Task 2, exploratory analysis uncovered clear churn drivers. While gender shows almost no difference, contract type and payment method are decisive. Month-to-month contracts churn at 42.71 percent compared to 11.27 percent for one-year and just 2.83 percent for two-year contracts. Electronic check payers churn at 45.29 percent, and churned customers average 17.98 months of tenure versus 37.57 months for retained customers, while paying higher average monthly charges.

## Scene 5: Customer Segmentation (40.8s)
In Task 3, we applied K-Means clustering with k equals 4 on standardized tenure, monthly charges, and contract commitment, achieving a silhouette score of 0.398. This segmented customers into four behavioral groups. Isolating high-value month-to-month subscribers paying 70 dollars or more per month revealed 2,104 high-value at-risk customers with a 52.80 percent churn rate, accounting for 96,996.80 dollars in monthly revenue loss.

## Scene 6: Machine Learning & Evaluation (47.6s)
In Tasks 4 and 5, we trained and tuned Logistic Regression, Decision Tree, Random Forest, and XGBoost using 5-fold stratified GridSearchCV with balanced class weights. XGBoost achieved the best performance with an ROC-AUC of 0.8450, Recall of 0.8155, F1-score of 0.6269, and Accuracy of 0.7424, catching 305 of 374 churners in the test set. Permutation importance confirmed tenure, two-year contracts, fiber optic service, and electronic check payments as top predictors.

## Scene 7: Streamlit Dashboard (39.1s)
To bring these insights to decision-makers, I built an interactive Streamlit dashboard. It features six navigation sections, global filters for contract, internet service, and payment method, real-time KPI cards, interactive Plotly charts, and a Live Churn Prediction tab. Submitting a high-risk customer profile—such as a 6-month fiber optic month-to-month subscriber paying 85 dollars via electronic check—returns an immediate 82.58 percent churn risk score with targeted retention guidance.

## Scene 8: Business Recommendations (41.6s)
In Task 6, we translated our findings into actionable business recommendations. Priority actions include offering 12-month loyalty discounts to high-value month-to-month customers, incentivizing electronic check users to switch to auto-pay, launching structured 90-day onboarding check-ins, and bundling tech support with fiber plans. Under explicit assumption-based scenarios of 10 to 25 percent churn recovery, projected net annual savings range from 150,261 to 354,784 dollars.

## Scene 9: Conclusion (22.2s)
Through this project, I gained practical experience in data preparation, exploratory data analysis, customer segmentation, machine learning, model evaluation, and dashboard development. Thank you to SaiKet Systems for providing this learning opportunity. Thank you for watching.
