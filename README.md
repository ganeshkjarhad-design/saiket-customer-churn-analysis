# Customer Churn Analysis and Prediction

**Internship Company:** SaiKet Systems  
**Internship Role:** Data Science Intern  
**Internship Duration:** 9 December 2026 – 9 January 2027  
**Author:** Ganesh Kailas Jarhad ([GitHub](https://github.com/ganeshkjarhad-design))

---

## 1. Project Introduction

Customer churn—the rate at which subscribers discontinue their service—is one of the most critical revenue challenges in the telecommunications industry. Retaining an existing customer is significantly more cost-effective than acquiring a new one. This project delivers an end-to-end Data Science, Machine Learning, and Interactive Analytics solution using real telecommunications customer data (`7,043` customers × `21` attributes) across all six SaiKet Systems internship tasks.

---

## 2. Problem Statement

Telecom operators experience high subscription turnover, particularly among month-to-month and high-monthly-charge customers. Without predictive risk scoring and customer segmentation, retention teams cannot proactively intervene before cancellation. This project identifies the key drivers of churn, isolates high-value at-risk segments, and predicts individual churn probability using tuned machine learning models.

---

## 3. Project Objectives

1. Clean and preprocess the IBM Telco Customer Churn dataset while strictly preventing data leakage.
2. Perform Exploratory Data Analysis (EDA) across demographics, tenure, contracts, payment methods, and charges.
3. Segment customers using K-Means clustering on tenure, monthly charges, and contract commitment.
4. Train, tune, and compare Logistic Regression, Decision Tree, Random Forest, and XGBoost classifiers.
5. Evaluate the best model using Confusion Matrix, Classification Report, ROC-AUC, and Permutation Feature Importance.
6. Formulate data-driven business recommendations with assumption-based financial impact scenarios.
7. Build and test an interactive **Streamlit** dashboard for non-technical stakeholders.

---

## 4. Dataset Information & Source Attribution

- **Dataset:** IBM Telco Customer Churn (`dataset/Telco-Customer-Churn.csv`)
- **Source:** Publicly available IBM Sample Data ([IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d))
- **Dimensions:** `7,043` rows × `21` raw columns (`22` cleaned columns including `ChurnBinary`)
- **Target Distribution:** `5,174` Retained (`73.46%`) vs. `1,869` Churned (`26.54%`)

---

## 5. Technologies Used

- **Language:** Python 3.11.9
- **Data Manipulation:** Pandas 2.2.3, NumPy 2.1.3
- **Visualization:** Matplotlib 3.11.2, Seaborn 0.13.2, Plotly 7.2.0
- **Machine Learning:** Scikit-learn 1.5.2, XGBoost 3.2.0, Joblib 1.6.0
- **Web Dashboard:** Streamlit 1.68.0
- **Notebooks & Reporting:** Jupyter Notebook (`nbformat`), `python-docx`, `reportlab`, `python-pptx`

---

## 6. Installation & How to Run (Windows 11)

```powershell
# 1. Clone the repository
git clone https://github.com/ganeshkjarhad-design/saiket-customer-churn-analysis.git
cd saiket-customer-churn-analysis

# 2. Create and activate a Python 3.11 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the interactive Streamlit dashboard
streamlit run dashboard/app.py
```
Open **http://localhost:8501** in your browser.

---

## 7. Six Internship Tasks & Key Results

### Task 1: Data Preparation (`notebooks/01_data_preparation.ipynb`, `src/data_preparation.py`)
- Verified `0` exact duplicate rows and `0` duplicate `customerID` values.
- Converted `TotalCharges` from `object` to `float64`; imputed `11` blank entries (all with `tenure = 0`) with `0.0`.
- Performed a **stratified 80/20 train-test split** (`5,634` train / `1,409` test) *before* fitting `StandardScaler` and `OneHotEncoder` inside `ColumnTransformer` (**30** transformed features).

### Task 2: Exploratory Data Analysis (`notebooks/02_exploratory_data_analysis.ipynb`, `src/eda_analysis.py`)
- **Overall Churn Rate:** **26.54%** (`$139,130.85/month` lost MRR).
- **Contract Type:** Month-to-month (**42.71%** churn) vs. One-year (**11.27%**) vs. Two-year (**2.83%**).
- **Payment Method:** Electronic check (**45.29%** churn) is the highest-risk payment method.
- **Tenure & Charges:** Churned customers average **17.98 months** tenure (vs. **37.57** retained) and **$74.44** monthly charges (vs. **$61.27** retained).

### Task 3: Customer Segmentation (`notebooks/03_customer_segmentation.ipynb`, `src/customer_segmentation.py`)
- **K-Means Clustering** (`k = 4`, Silhouette Score = **0.398**) on standardized `tenure`, `MonthlyCharges`, and ordinal `ContractScore`.
- **High-Value At-Risk Cohort (`MonthlyCharges >= $70` & `Month-to-month`):** **2,104** customers (**29.87%** of base) with a **52.80%** churn rate and **$96,996.80/month** lost.

### Task 4: Machine Learning Models (`notebooks/04_churn_prediction_modeling.ipynb`, `src/model_training.py`)
Tuned via 5-fold Stratified `GridSearchCV` with class imbalance handling (`class_weight='balanced'` / `scale_pos_weight=2.77`):

| Model | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost (Selected)** | **0.8480** | **0.7424** | **0.5092** | **0.8155** | **0.6269** | **0.8450** |
| Random Forest | 0.8473 | 0.7537 | 0.5241 | 0.7861 | 0.6289 | 0.8446 |
| Logistic Regression | 0.8462 | 0.7388 | 0.5052 | 0.7834 | 0.6143 | 0.8412 |
| Decision Tree | 0.8250 | 0.7417 | 0.5084 | 0.8048 | 0.6232 | 0.8337 |

### Task 5: Model Evaluation (`notebooks/05_model_evaluation_interpretation.ipynb`, `src/model_evaluation.py`)
- **Confusion Matrix (Test Set, `N = 1,409`):** `TN = 741`, `FP = 294`, `FN = 69`, `TP = 305` (**81.55% Recall**).
- **Top Permutation Importance Drivers:** `tenure`, `Contract_Two year`, `InternetService_No`, `InternetService_Fiber optic`, `Contract_One year`, `PaymentMethod_Electronic check`.

### Task 6: Business Recommendations (`src/business_recommendations.py`)
- Migrate High-Value Month-to-month customers to 12-month loyalty plans (10–15% discount).
- Incentivize Electronic check users to adopt Auto-Pay (`$5/mo` or `$15` one-time credit).
- Bundle 3-month complimentary `OnlineSecurity` & `TechSupport` with Fiber optic plans and add 90-day onboarding check-ins.
- **Assumption-Based Scenarios (10%–25% recovery):** Illustrative net annual savings of **$150,261 – $354,784** (explicitly assumption-based, not guaranteed outcomes).

---

## 8. Dashboard Screenshots

| Overview & Demographics | Live Churn Prediction |
|---|---|
| ![Overview](screenshots/01_overview_demographics.png) | ![Prediction](screenshots/05_live_churn_prediction.png) |

| Customer Segmentation | Model Comparison & Evaluation |
|---|---|
| ![Segmentation](screenshots/03_customer_segmentation.png) | ![Evaluation](screenshots/04_model_comparison_evaluation.png) |

---

## 9. Project Folder Structure

```text
SaiKet_Data_Science_Internship/
├── dataset/            # Raw, cleaned, segmented, and train/test CSVs
├── notebooks/          # Executed Jupyter notebooks (01–05)
├── src/                # Modular Python scripts
├── models/             # Saved preprocessor, tuned models, metadata JSON
├── reports/            # Markdown summaries, CSV tables, metrics JSON
├── visualizations/     # 17 analytical & evaluation charts
├── dashboard/          # Interactive Streamlit app (app.py)
├── screenshots/        # Genuine screenshots of all 6 dashboard views
├── presentation/       # 12-slide PowerPoint presentation (.pptx)
├── documentation/      # Word (.docx) and PDF (.pdf) internship reports
├── submission/         # Final submission package (video, LinkedIn, checklists)
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 10. Author & Acknowledgement

- **Author:** Ganesh Kailas Jarhad — Data Science Intern ([GitHub Profile](https://github.com/ganeshkjarhad-design))
- **Acknowledgement:** Sincere thanks to **SaiKet Systems** for providing this structured Data Science Internship opportunity (9 December 2026 – 9 January 2027) and real-world industry project framework.
