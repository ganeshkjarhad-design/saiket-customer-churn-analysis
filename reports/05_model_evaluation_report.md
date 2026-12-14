# Task 5: Model Evaluation and Interpretation Report

**Selected Best Model:** **XGBoost**  
**Test ROC-AUC Score:** **0.8450**  

## 1. Confusion Matrix Summary (Test Set, N = 1,409)
- **True Negatives (Correctly Predicted Retained):** 741
- **False Positives (Retained Flagged as Churn):** 294
- **False Negatives (Missed Churners):** 69
- **True Positives (Correctly Identified Churners):** 305

## 2. Detailed Classification Report
```text
precision    recall  f1-score   support

Retained (0)     0.9148    0.7159    0.8033      1035
 Churned (1)     0.5092    0.8155    0.6269       374

    accuracy                         0.7424      1409
   macro avg     0.7120    0.7657    0.7151      1409
weighted avg     0.8071    0.7424    0.7564      1409
```

## 3. Most Important Factors Influencing Churn

| Rank | Feature | Permutation Importance (ROC-AUC Drop) |
|---:|---|---:|
| 1 | `tenure` | 0.0697 |
| 2 | `Contract_Two year` | 0.0563 |
| 3 | `InternetService_No` | 0.0185 |
| 4 | `InternetService_Fiber optic` | 0.0174 |
| 5 | `Contract_One year` | 0.0142 |
| 6 | `PaymentMethod_Electronic check` | 0.0037 |
| 7 | `StreamingMovies_Yes` | 0.0032 |
| 8 | `TechSupport_Yes` | 0.0030 |

## 4. Model Limitations & Possible Improvements
- **Static Snapshot:** The IBM Telco dataset lacks time-series usage logs (e.g., call drops, support ticket sentiment, or recent billing disputes).
- **Class Imbalance Trade-off:** Using balanced class weights boosts **Recall** (catching more churners) at the cost of some **Precision** (more false-positive retention outreach). Adjusting the probability threshold (e.g., 0.40 vs 0.50 vs 0.60) can align outreach volume with retention budget.
- **Future Improvements:** Incorporate customer support interaction history, calibrate predicted probabilities (Platt/isotonic scaling), and deploy automated monthly retraining pipelines.

## 5. Saved Artifacts
- `visualizations/14_confusion_matrix.png`
- `visualizations/15_roc_curve_comparison.png`
- `visualizations/16_feature_importance.png`
- `visualizations/17_model_comparison_metrics.png`
- `reports/feature_importance.csv`