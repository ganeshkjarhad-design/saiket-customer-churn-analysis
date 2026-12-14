"""
Task 5: Model Evaluation and Interpretation
SaiKet Systems Data Science Internship — Customer Churn Analysis and Prediction
Author: Ganesh Kailas Jarhad
"""

import os
import json
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_saiket_cache"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_DATA_PATH = PROJECT_ROOT / "dataset" / "test_data.csv"
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessing_pipeline.joblib"
BEST_MODEL_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"
ALL_MODELS_PATH = PROJECT_ROOT / "models" / "all_models.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "data_metadata.json"
BEST_MODEL_INFO_PATH = PROJECT_ROOT / "models" / "best_model_info.json"
COMPARISON_CSV = PROJECT_ROOT / "reports" / "model_comparison.csv"
FEATURE_IMP_CSV = PROJECT_ROOT / "reports" / "feature_importance.csv"
EVAL_REPORT_PATH = PROJECT_ROOT / "reports" / "05_model_evaluation_report.md"
VIZ_DIR = PROJECT_ROOT / "visualizations"

sns.set_theme(style="whitegrid", context="notebook")


def _save_fig(fig: plt.Figure, filename: str) -> None:
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(VIZ_DIR / filename, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_evaluation() -> dict:
    test_df = pd.read_csv(TEST_DATA_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    best_model = joblib.load(BEST_MODEL_PATH)
    all_models = joblib.load(ALL_MODELS_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(BEST_MODEL_INFO_PATH, "r", encoding="utf-8") as f:
        best_info = json.load(f)

    feature_names = metadata["transformed_feature_names"]
    best_model_name = best_info["best_model_name"]

    X_test = preprocessor.transform(test_df.drop(columns=["ChurnBinary"]))
    y_test = test_df["ChurnBinary"]

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ConfusionMatrixDisplay(cm, display_labels=["Retained (0)", "Churned (1)"]).plot(
        cmap="Blues", ax=axes[0], colorbar=False, values_format="d"
    )
    axes[0].set_title(f"{best_model_name} — Confusion Matrix (Counts)", fontsize=11.5, fontweight="bold")

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    ConfusionMatrixDisplay(cm_norm, display_labels=["Retained (0)", "Churned (1)"]).plot(
        cmap="Blues", ax=axes[1], colorbar=False, values_format=".2%"
    )
    axes[1].set_title(f"{best_model_name} — Normalized Confusion Matrix", fontsize=11.5, fontweight="bold")
    _save_fig(fig, "14_confusion_matrix.png")

    # 2. ROC Curve Comparison
    fig, ax = plt.subplots(figsize=(8.2, 6))
    colors = ["#2E86AB", "#E74C3C", "#27AE60", "#8E44AD"]
    for idx, (m_name, m_obj) in enumerate(all_models.items()):
        m_prob = m_obj.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, m_prob)
        auc_val = roc_auc_score(y_test, m_prob)
        lw = 2.8 if m_name == best_model_name else 1.8
        ax.plot(fpr, tpr, label=f"{m_name} (AUC = {auc_val:.4f})", linewidth=lw, color=colors[idx % len(colors)])

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier (AUC = 0.5000)")
    ax.set_title("ROC Curve Comparison Across Classification Models", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.legend(loc="lower right", frameon=True)
    _save_fig(fig, "15_roc_curve_comparison.png")

    # 3. Feature Importance (Native + Permutation Importance)
    perm = permutation_importance(best_model, X_test, y_test, n_repeats=10, random_state=42, scoring="roc_auc", n_jobs=-1)
    imp_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Permutation_Importance": perm.importances_mean,
            "Permutation_Std": perm.importances_std,
        }
    )

    if hasattr(best_model, "feature_importances_"):
        imp_df["Model_Importance"] = best_model.feature_importances_
    elif hasattr(best_model, "coef_"):
        imp_df["Model_Coefficient"] = best_model.coef_[0]
        imp_df["Model_Importance"] = np.abs(best_model.coef_[0])

    imp_df = imp_df.sort_values("Permutation_Importance", ascending=False).reset_index(drop=True)
    imp_df.to_csv(FEATURE_IMP_CSV, index=False)

    top15 = imp_df.head(15).sort_values("Permutation_Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ax.barh(top15["Feature"], top15["Permutation_Importance"], xerr=top15["Permutation_Std"], color="#2E86AB", alpha=0.9)
    ax.set_title(f"Top 15 Churn Predictors ({best_model_name} — Permutation Importance on ROC-AUC)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Decrease in ROC-AUC when Permuted")
    _save_fig(fig, "16_feature_importance.png")

    # 4. Model Comparison Chart
    comp_df = pd.read_csv(COMPARISON_CSV)
    comp_melt = comp_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(11, 5.2))
    sns.barplot(data=comp_melt, x="Metric", y="Score", hue="Model", palette="Set2", ax=ax)
    ax.set_title("Model Performance Comparison Across Key Classification Metrics", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_fig(fig, "17_model_comparison_metrics.png")

    # Classification Report
    cls_report_str = classification_report(y_test, y_pred, target_names=["Retained (0)", "Churned (1)"], digits=4)
    auc_score = round(float(roc_auc_score(y_test, y_prob)), 4)

    # Write Evaluation Report
    top_factors = imp_df.head(8)
    lines = [
        "# Task 5: Model Evaluation and Interpretation Report",
        "",
        f"**Selected Best Model:** **{best_model_name}**  ",
        f"**Test ROC-AUC Score:** **{auc_score:.4f}**  ",
        "",
        "## 1. Confusion Matrix Summary (Test Set, N = 1,409)",
        f"- **True Negatives (Correctly Predicted Retained):** {tn}",
        f"- **False Positives (Retained Flagged as Churn):** {fp}",
        f"- **False Negatives (Missed Churners):** {fn}",
        f"- **True Positives (Correctly Identified Churners):** {tp}",
        "",
        "## 2. Detailed Classification Report",
        "```text",
        cls_report_str.strip(),
        "```",
        "",
        "## 3. Most Important Factors Influencing Churn",
        "",
        "| Rank | Feature | Permutation Importance (ROC-AUC Drop) |",
        "|---:|---|---:|",
    ]
    for i, (_, r) in enumerate(top_factors.iterrows(), start=1):
        lines.append(f"| {i} | `{r['Feature']}` | {r['Permutation_Importance']:.4f} |")

    lines.extend(
        [
            "",
            "## 4. Model Limitations & Possible Improvements",
            "- **Static Snapshot:** The IBM Telco dataset lacks time-series usage logs (e.g., call drops, support ticket sentiment, or recent billing disputes).",
            "- **Class Imbalance Trade-off:** Using balanced class weights boosts **Recall** (catching more churners) at the cost of some **Precision** (more false-positive retention outreach). Adjusting the probability threshold (e.g., 0.40 vs 0.50 vs 0.60) can align outreach volume with retention budget.",
            "- **Future Improvements:** Incorporate customer support interaction history, calibrate predicted probabilities (Platt/isotonic scaling), and deploy automated monthly retraining pipelines.",
            "",
            "## 5. Saved Artifacts",
            "- `visualizations/14_confusion_matrix.png`",
            "- `visualizations/15_roc_curve_comparison.png`",
            "- `visualizations/16_feature_importance.png`",
            "- `visualizations/17_model_comparison_metrics.png`",
            "- `reports/feature_importance.csv`",
        ]
    )
    EVAL_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Task 5 Evaluation completed. Best Model={best_model_name}, AUC={auc_score:.4f}")
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "roc_auc": auc_score}


if __name__ == "__main__":
    run_evaluation()
