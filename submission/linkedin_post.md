# LinkedIn Post Templates — SaiKet Systems Data Science Internship

> **Important Note on Dates:**  
> Internship Duration: **9 December 2026 – 9 January 2027**.  
> Use **Version 1 (Ongoing Progress)** while the internship is in progress (before 9 January 2027).  
> Use **Version 2 (Final Completion)** only **on or after 9 January 2027**.

---

## Version 1: Ongoing Progress Post (For Publication During Internship — Dec 2026)

🚀 **Project Milestone Update | Data Science Internship at SaiKet Systems**

I am excited to share my latest progress as a **Data Science Intern** at **SaiKet Systems** (9 December 2026 – 9 January 2027), where I am working on an end-to-end project: **Customer Churn Analysis and Prediction**.

Retaining an existing customer is far more cost-effective than acquiring a new one. Using the real public **IBM Telco Customer Churn** dataset (7,043 customers × 21 attributes), I have built and tested all six core analytical and machine learning stages:

🔹 **Task 1 — Data Preparation:** Cleaned `TotalCharges` (11 zero-tenure entries), verified zero duplicates, and built a leakage-free `ColumnTransformer` pipeline on a stratified 80/20 split (30 transformed features).  
🔹 **Task 2 — Exploratory Data Analysis:** Identified a **26.54%** overall churn rate ($139,130.85/month lost MRR), with Month-to-month contracts (**42.71%** churn) and Electronic Check payments (**45.29%** churn) as major drivers.  
🔹 **Task 3 — Customer Segmentation:** Applied K-Means clustering (`k = 4`, Silhouette Score `0.398`) and isolated **2,104 High-Value At-Risk customers** (`$70+/month`, Month-to-month) with a **52.80%** churn rate.  
🔹 **Tasks 4 & 5 — Machine Learning & Evaluation:** Tuned Logistic Regression, Decision Tree, Random Forest, and **XGBoost** via 5-fold Stratified `GridSearchCV`. **XGBoost** achieved **0.8450 ROC-AUC**, **0.8155 Recall** (catching 305 of 374 test churners), **0.6269 F1-Score**, and **0.7424 Accuracy**.  
🔹 **Task 6 — Business Recommendations & Dashboard:** Translated insights into targeted retention strategies and built an interactive **Streamlit** dashboard with real-time churn risk scoring.

🔗 **GitHub Repository:** https://github.com/ganeshkjarhad-design/saiket-customer-churn-analysis

Thank you to **SaiKet Systems** for providing this hands-on learning opportunity! Feedback and suggestions from the data science community are always welcome.

#SaiKetSystems #DataScience #MachineLearning #Python #CustomerChurnPrediction #DataAnalytics #Streamlit #Internship #saiketsystems #saiket #saiketsys

---

## Version 2: Final Completion Post (For Publication On or After 9 January 2027)

🎓 **Internship Project Showcase | Completed Data Science Internship at SaiKet Systems**

I am proud to share the completion of my **Data Science Internship** at **SaiKet Systems** (9 December 2026 – 9 January 2027), where I successfully delivered an end-to-end **Customer Churn Analysis and Prediction** system.

Using the **IBM Telco Customer Churn** dataset (`7,043` customers), I completed all six project phases:
1️⃣ **Data Preparation:** Zero-leakage stratified 80/20 pipeline (`StandardScaler` + `OneHotEncoder`).  
2️⃣ **Exploratory Data Analysis:** Uncovered key churn patterns across contract types (`42.71%` Month-to-month), payment methods (`45.29%` Electronic Check), and tenure.  
3️⃣ **Customer Segmentation:** K-Means clustering (`k = 4`) pinpointing `2,104` High-Value At-Risk customers (`52.80%` churn, `$96,996.80/mo` lost).  
4️⃣ **Churn Prediction Modeling:** Tuned 4 classifiers with imbalance handling; **XGBoost** led with **0.8450 ROC-AUC**, **0.8155 Recall**, **0.6269 F1-Score**, and **0.7424 Accuracy**.  
5️⃣ **Model Evaluation & Interpretation:** Confusion Matrix, ROC curves, and Permutation Feature Importance.  
6️⃣ **Business Recommendations & Streamlit App:** Actionable retention strategies and a 6-module interactive **Streamlit** web application with live churn probability scoring.

🔗 **Explore the Full Code & Documentation on GitHub:** https://github.com/ganeshkjarhad-design/saiket-customer-churn-analysis

A sincere thank you to **SaiKet Systems** for this enriching industry experience and mentorship!

#SaiKetSystems #DataScience #MachineLearning #Python #CustomerChurnPrediction #DataAnalytics #Streamlit #Internship #XGBoost #saiketsystems #saiket #saiketsys
