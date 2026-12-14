# Task 4: Churn Prediction Model Performance Report

## 1. Modeling Setup
- **Training Samples:** 5,634 (Churned: 1,495, Retained: 4,139)
- **Testing Samples:** 1,409
- **Class Imbalance Handling:** Balanced class weights (`class_weight='balanced'`) for Logistic Regression, Decision Tree, and Random Forest; `scale_pos_weight=2.77` for XGBoost.
- **Hyperparameter Tuning:** 5-fold Stratified Cross-Validation (`GridSearchCV`, scoring = `roc_auc`).
- **Feature Selection Check:** L1-penalized Logistic Regression (`SelectFromModel`) retained 15 of 30 features above median importance.

## 2. Model Comparison Table (Test Set)

| Model | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.8480 | 0.7424 | 0.5092 | 0.8155 | 0.6269 | 0.8450 |
| Random Forest | 0.8473 | 0.7537 | 0.5241 | 0.7861 | 0.6289 | 0.8446 |
| Logistic Regression | 0.8462 | 0.7388 | 0.5052 | 0.7834 | 0.6143 | 0.8412 |
| Decision Tree | 0.8250 | 0.7417 | 0.5084 | 0.8048 | 0.6232 | 0.8337 |

## 3. Selected Best Model
- **Winner:** **XGBoost**
- **Test ROC-AUC:** **0.8450** | **Test F1-Score:** **0.6269** | **Test Recall:** **0.8155**
- **Tuned Hyperparameters:** `{"learning_rate": 0.05, "max_depth": 3, "n_estimators": 100}`

## 4. Saved Artifacts
- Best model: `models/best_churn_model.joblib`
- All tuned models: `models/all_models.joblib`
- Preprocessing pipeline: `models/preprocessing_pipeline.joblib`
- Comparison table: `reports/model_comparison.csv`