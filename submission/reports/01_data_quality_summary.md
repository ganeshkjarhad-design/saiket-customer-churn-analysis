# Task 1: Data Quality & Preparation Summary

**Dataset:** IBM Telco Customer Churn (`dataset/Telco-Customer-Churn.csv`)  
**Initial Dimensions:** 7043 rows × 21 columns  
**Cleaned Dimensions:** 7043 rows × 22 columns (includes `ChurnBinary` target)  

## 1. Data Quality Findings
- **Exact Duplicate Rows:** 0
- **Duplicate Customer IDs:** 0
- **Invalid / Blank `TotalCharges` Entries:** 11 rows (all had `tenure` in [0]).
  - *Resolution:* Converted `TotalCharges` from `object` to `float64` and imputed the 11 zero-tenure rows with `0.0`.
- **Remaining Missing Values:** 0

## 2. Target Variable Distribution
- **Retained (`Churn = No`, `0`):** 5174 (73.46%)
- **Churned (`Churn = Yes`, `1`):** 1869 (26.54%)

## 3. Train-Test Split & Leakage Prevention
- **Split Strategy:** Stratified 80% Train / 20% Test (`random_state=42`).
- **Training Set:** 5634 rows (Churn rate: 26.54%)
- **Testing Set:** 1409 rows (Churn rate: 26.54%)
- **Leakage Prevention:** `StandardScaler` and `OneHotEncoder` inside `ColumnTransformer` were fitted **only on `X_train`** and then applied to `X_test`.
- **Transformed Feature Count:** 30 numerical features (from 19 raw predictors).

## 4. Saved Artifacts
- Cleaned dataset: `dataset/telco_churn_cleaned.csv`
- Train/Test splits: `dataset/train_data.csv`, `dataset/test_data.csv`
- Fitted preprocessing pipeline: `models/preprocessing_pipeline.joblib`
- Metadata JSON: `models/data_metadata.json`