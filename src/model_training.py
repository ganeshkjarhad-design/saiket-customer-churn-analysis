"""
Task 4: Churn Prediction Model Training, Tuning & Comparison
SaiKet Systems Data Science Internship — Customer Churn Analysis and Prediction
Author: Ganesh Kailas Jarhad
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_DATA_PATH = PROJECT_ROOT / "dataset" / "train_data.csv"
TEST_DATA_PATH = PROJECT_ROOT / "dataset" / "test_data.csv"
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessing_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "data_metadata.json"
BEST_MODEL_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"
ALL_MODELS_PATH = PROJECT_ROOT / "models" / "all_models.joblib"
COMPARISON_CSV = PROJECT_ROOT / "reports" / "model_comparison.csv"
MODEL_REPORT_PATH = PROJECT_ROOT / "reports" / "04_model_performance_report.md"
BEST_MODEL_INFO_PATH = PROJECT_ROOT / "models" / "best_model_info.json"


def evaluate_model(model, X_test: np.ndarray, y_test: pd.Series, name: str, best_params: dict) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "Precision": round(float(precision_score(y_test, y_pred)), 4),
        "Recall": round(float(recall_score(y_test, y_pred)), 4),
        "F1_Score": round(float(f1_score(y_test, y_pred)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
        "Best_Params": json.dumps(best_params),
    }


def run_model_training() -> pd.DataFrame:
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    feature_names = metadata["transformed_feature_names"]

    X_train_raw = train_df.drop(columns=["ChurnBinary"])
    y_train = train_df["ChurnBinary"]
    X_test_raw = test_df.drop(columns=["ChurnBinary"])
    y_test = test_df["ChurnBinary"]

    X_train = preprocessor.transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    # Class imbalance ratio for XGBoost scale_pos_weight
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = round(neg_count / pos_count, 2)

    # Feature Selection diagnostic using L1 Logistic Regression on training set
    selector = SelectFromModel(
        LogisticRegression(penalty="l1", solver="liblinear", C=0.5, class_weight="balanced", random_state=42),
        threshold="median",
    )
    selector.fit(X_train, y_train)
    selected_mask = selector.get_support()
    selected_features = [f for f, keep in zip(feature_names, selected_mask) if keep]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model_configs = [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            {"C": [0.05, 0.1, 0.5, 1.0, 5.0], "solver": ["lbfgs"]},
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(class_weight="balanced", random_state=42),
            {"max_depth": [4, 6, 8, 10], "min_samples_split": [10, 20, 40], "min_samples_leaf": [5, 10, 20]},
        ),
        (
            "Random Forest",
            RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
            {"n_estimators": [150, 250], "max_depth": [6, 8, 12], "min_samples_leaf": [5, 10]},
        ),
        (
            "XGBoost",
            XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            ),
            {"n_estimators": [100, 200], "max_depth": [3, 4, 5], "learning_rate": [0.03, 0.05, 0.1]},
        ),
    ]

    results = []
    trained_models = {}

    for name, estimator, param_grid in model_configs:
        print(f"Tuning {name}...")
        grid = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        best_est = grid.best_estimator_
        trained_models[name] = best_est

        metrics = evaluate_model(best_est, X_test, y_test, name, grid.best_params_)
        metrics["CV_ROC_AUC"] = round(float(grid.best_score_), 4)
        results.append(metrics)

    comparison_df = pd.DataFrame(results).sort_values(by=["ROC_AUC", "F1_Score"], ascending=False).reset_index(drop=True)
    comparison_df.to_csv(COMPARISON_CSV, index=False)

    # Select best model (highest ROC_AUC; tie-break on F1_Score)
    best_row = comparison_df.iloc[0]
    best_model_name = best_row["Model"]
    best_model = trained_models[best_model_name]

    joblib.dump(best_model, BEST_MODEL_PATH)
    joblib.dump(trained_models, ALL_MODELS_PATH)

    best_info = {
        "best_model_name": best_model_name,
        "accuracy": float(best_row["Accuracy"]),
        "precision": float(best_row["Precision"]),
        "recall": float(best_row["Recall"]),
        "f1_score": float(best_row["F1_Score"]),
        "roc_auc": float(best_row["ROC_AUC"]),
        "cv_roc_auc": float(best_row["CV_ROC_AUC"]),
        "best_params": json.loads(best_row["Best_Params"]),
        "scale_pos_weight": scale_pos_weight,
        "selected_feature_count": len(selected_features),
        "selected_features_sample": selected_features[:10],
    }
    with open(BEST_MODEL_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(best_info, f, indent=2)

    # Write Model Performance Report
    lines = [
        "# Task 4: Churn Prediction Model Performance Report",
        "",
        "## 1. Modeling Setup",
        f"- **Training Samples:** {len(X_train):,} (Churned: {pos_count:,}, Retained: {neg_count:,})",
        f"- **Testing Samples:** {len(X_test):,}",
        f"- **Class Imbalance Handling:** Balanced class weights (`class_weight='balanced'`) for Logistic Regression, Decision Tree, and Random Forest; `scale_pos_weight={scale_pos_weight}` for XGBoost.",
        f"- **Hyperparameter Tuning:** 5-fold Stratified Cross-Validation (`GridSearchCV`, scoring = `roc_auc`).",
        f"- **Feature Selection Check:** L1-penalized Logistic Regression (`SelectFromModel`) retained {len(selected_features)} of {len(feature_names)} features above median importance.",
        "",
        "## 2. Model Comparison Table (Test Set)",
        "",
        "| Model | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in comparison_df.iterrows():
        lines.append(
            f"| {r['Model']} | {r['CV_ROC_AUC']:.4f} | {r['Accuracy']:.4f} | {r['Precision']:.4f} | "
            f"{r['Recall']:.4f} | {r['F1_Score']:.4f} | {r['ROC_AUC']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Selected Best Model",
            f"- **Winner:** **{best_model_name}**",
            f"- **Test ROC-AUC:** **{best_row['ROC_AUC']:.4f}** | **Test F1-Score:** **{best_row['F1_Score']:.4f}** | **Test Recall:** **{best_row['Recall']:.4f}**",
            f"- **Tuned Hyperparameters:** `{best_row['Best_Params']}`",
            "",
            "## 4. Saved Artifacts",
            "- Best model: `models/best_churn_model.joblib`",
            "- All tuned models: `models/all_models.joblib`",
            "- Preprocessing pipeline: `models/preprocessing_pipeline.joblib`",
            "- Comparison table: `reports/model_comparison.csv`",
        ]
    )
    MODEL_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Task 4 completed. Best model: {best_model_name} (ROC-AUC={best_row['ROC_AUC']:.4f}, F1={best_row['F1_Score']:.4f})")
    return comparison_df


if __name__ == "__main__":
    run_model_training()
