"""
Task 3: Customer Segmentation
SaiKet Systems Data Science Internship — Customer Churn Analysis and Prediction
Author: Ganesh Kailas Jarhad
"""

import os
import json
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_saiket_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = PROJECT_ROOT / "dataset" / "telco_churn_cleaned.csv"
SEGMENTED_DATA_PATH = PROJECT_ROOT / "dataset" / "telco_churn_segmented.csv"
SEGMENT_SUMMARY_CSV = PROJECT_ROOT / "reports" / "segment_summary.csv"
HIGH_VALUE_RISK_CSV = PROJECT_ROOT / "reports" / "high_value_at_risk_summary.csv"
SEGMENT_REPORT_PATH = PROJECT_ROOT / "reports" / "03_customer_segmentation_report.md"
VIZ_DIR = PROJECT_ROOT / "visualizations"

sns.set_theme(style="whitegrid", context="notebook")


def _save_fig(fig: plt.Figure, filename: str) -> None:
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(VIZ_DIR / filename, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_segmentation() -> pd.DataFrame:
    df = pd.read_csv(CLEANED_DATA_PATH)

    # Encode Contract ordinally (commitment level: 0 = Month-to-month, 1 = One year, 2 = Two year)
    contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
    df["ContractScore"] = df["Contract"].map(contract_map)

    seg_features = ["tenure", "MonthlyCharges", "ContractScore"]
    scaler = StandardScaler()
    X_seg = scaler.fit_transform(df[seg_features])

    # Evaluate k = 2..6 using inertia & silhouette score
    k_values = [2, 3, 4, 5, 6]
    inertias = []
    silhouettes = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_seg)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X_seg, labels)))

    # Plot Elbow & Silhouette
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(k_values, inertias, marker="o", linewidth=2, color="#2E86AB")
    axes[0].set_title("Elbow Method (Inertia vs. k)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(k_values, silhouettes, marker="s", linewidth=2, color="#E74C3C")
    axes[1].set_title("Silhouette Score vs. k", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    for k, s in zip(k_values, silhouettes):
        axes[1].annotate(f"{s:.3f}", (k, s), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold")
    fig.suptitle("K-Means Cluster Selection (k = 4 Selected)", fontsize=14, fontweight="bold", y=1.02)
    _save_fig(fig, "11_segmentation_elbow_silhouette.png")

    # Fit final K-Means with k = 4
    chosen_k = 4
    kmeans = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_seg)

    # Compute cluster profiles to assign descriptive, deterministic names
    profiles = (
        df.groupby("Cluster")
        .agg(
            customer_count=("customerID", "count"),
            avg_tenure=("tenure", "mean"),
            avg_monthly_charges=("MonthlyCharges", "mean"),
            avg_total_charges=("TotalCharges", "mean"),
            avg_contract_score=("ContractScore", "mean"),
            churn_count=("ChurnBinary", "sum"),
            churn_rate_pct=("ChurnBinary", lambda x: x.mean() * 100),
            monthly_revenue=("MonthlyCharges", "sum"),
        )
        .reset_index()
    )

    # Name each cluster based on its actual centroid characteristics
    name_map = {}
    used_names = set()
    for _, row in profiles.iterrows():
        cid = int(row["Cluster"])
        if row["avg_contract_score"] >= 1.2 and row["avg_tenure"] >= 40:
            if row["avg_monthly_charges"] >= 60:
                name = "Loyal Premium Champions"
            else:
                name = "Loyal Budget Long-Term"
        elif row["avg_monthly_charges"] >= 70 and row["avg_contract_score"] < 0.5 and row["avg_tenure"] < 35:
            name = "High-Value At-Risk (M2M Premium)"
        elif row["avg_monthly_charges"] < 55 and row["avg_contract_score"] < 0.7:
            name = "Budget New / Low-Spend"
        else:
            name = "Established Mid-Tenure Core"
        # Ensure uniqueness in case two clusters match same rule
        if name in used_names:
            name = f"{name} ({cid})"
        used_names.add(name)
        name_map[cid] = name

    df["SegmentName"] = df["Cluster"].map(name_map)
    profiles["SegmentName"] = profiles["Cluster"].map(name_map)

    # Identify High-Value At-Risk customers explicitly:
    # MonthlyCharges >= 70 (above overall median/mean) AND Contract == Month-to-month
    df["HighValueAtRisk"] = ((df["MonthlyCharges"] >= 70.0) & (df["Contract"] == "Month-to-month")).astype(int)

    # Format segment summary CSV
    summary = profiles[
        [
            "Cluster",
            "SegmentName",
            "customer_count",
            "churn_count",
            "churn_rate_pct",
            "avg_tenure",
            "avg_monthly_charges",
            "avg_total_charges",
            "monthly_revenue",
        ]
    ].copy()
    summary["customer_share_pct"] = (summary["customer_count"] / len(df) * 100).round(2)
    summary["churn_rate_pct"] = summary["churn_rate_pct"].round(2)
    summary["avg_tenure"] = summary["avg_tenure"].round(2)
    summary["avg_monthly_charges"] = summary["avg_monthly_charges"].round(2)
    summary["avg_total_charges"] = summary["avg_total_charges"].round(2)
    summary["monthly_revenue"] = summary["monthly_revenue"].round(2)
    summary = summary.sort_values("churn_rate_pct", ascending=False).reset_index(drop=True)
    summary.to_csv(SEGMENT_SUMMARY_CSV, index=False)

    # Save High-Value At-Risk summary
    hv_df = df[df["HighValueAtRisk"] == 1]
    hv_summary = pd.DataFrame(
        [
            {
                "cohort": "High-Value At-Risk (MonthlyCharges >= $70 & Month-to-month)",
                "customer_count": int(len(hv_df)),
                "share_of_total_pct": round(len(hv_df) / len(df) * 100, 2),
                "churned_count": int(hv_df["ChurnBinary"].sum()),
                "churn_rate_pct": round(hv_df["ChurnBinary"].mean() * 100, 2),
                "avg_tenure_months": round(hv_df["tenure"].mean(), 2),
                "avg_monthly_charges": round(hv_df["MonthlyCharges"].mean(), 2),
                "monthly_revenue_total": round(hv_df["MonthlyCharges"].sum(), 2),
                "monthly_revenue_from_churned": round(hv_df.loc[hv_df["ChurnBinary"] == 1, "MonthlyCharges"].sum(), 2),
            }
        ]
    )
    hv_summary.to_csv(HIGH_VALUE_RISK_CSV, index=False)

    # Save segmented dataset
    df.to_csv(SEGMENTED_DATA_PATH, index=False)

    # Visualization 12: Scatter plot of Tenure vs MonthlyCharges colored by Segment
    fig, ax = plt.subplots(figsize=(10.5, 6))
    sns.scatterplot(
        data=df,
        x="tenure",
        y="MonthlyCharges",
        hue="SegmentName",
        style="Churn",
        alpha=0.72,
        palette="Set2",
        ax=ax,
    )
    ax.set_title("Customer Segments: Tenure vs. Monthly Charges", fontsize=13, fontweight="bold")
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Monthly Charges ($)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    _save_fig(fig, "12_customer_segments_scatter.png")

    # Visualization 13: Churn Rate & Monthly Revenue across Segments
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=summary, x="SegmentName", y="churn_rate_pct", hue="SegmentName", palette="Reds_r", legend=False, ax=axes[0])
    axes[0].set_title("Churn Rate (%) by Customer Segment", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].set_ylim(0, max(summary["churn_rate_pct"]) + 10)
    for p in axes[0].patches:
        h = p.get_height()
        axes[0].annotate(f"{h:.2f}%", (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontweight="bold")

    sns.barplot(data=summary, x="SegmentName", y="monthly_revenue", hue="SegmentName", palette="Blues_d", legend=False, ax=axes[1])
    axes[1].set_title("Total Monthly Revenue ($) by Segment", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Monthly Revenue ($)")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=20)
    for p in axes[1].patches:
        h = p.get_height()
        axes[1].annotate(f"\${h:,.0f}", (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontweight="bold", fontsize=9)
    fig.suptitle("Segment Churn Risk vs. Monthly Revenue Contribution", fontsize=14, fontweight="bold", y=1.02)
    _save_fig(fig, "13_segment_churn_comparison.png")

    # Write Interpretation Report
    hv = hv_summary.iloc[0]
    sil_k4 = silhouettes[k_values.index(4)]
    lines = [
        "# Task 3: Customer Segmentation Interpretation Report",
        "",
        "## 1. Methodology",
        "- **Technique:** K-Means Clustering (`k = 4`, `random_state=42`, `n_init=10`) on standardized `tenure`, `MonthlyCharges`, and ordinal `ContractScore` (`Month-to-month=0`, `One year=1`, `Two year=2`).",
        f"- **Cluster Quality:** Silhouette Score at `k = 4` is **{sil_k4:.3f}** (evaluated across `k = 2..6`).",
        "",
        "## 2. Segment Profiles & Churn Comparison",
        "",
        "| Segment | Customers | Share (%) | Churn Rate (%) | Avg Tenure (mo) | Avg Monthly Charges ($) | Monthly Revenue ($) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['SegmentName']} | {int(r['customer_count']):,} | {r['customer_share_pct']:.2f}% | "
            f"{r['churn_rate_pct']:.2f}% | {r['avg_tenure']:.1f} | \${r['avg_monthly_charges']:.2f} | \${r['monthly_revenue']:,.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. High-Value Customers at Risk of Churn",
            f"- **Definition:** Customers with `MonthlyCharges >= \$70.00` on `Month-to-month` contracts.",
            f"- **Cohort Size:** **{int(hv['customer_count']):,}** customers (**{hv['share_of_total_pct']}%** of customer base).",
            f"- **Cohort Churn Rate:** **{hv['churn_rate_pct']}%** ({int(hv['churned_count']):,} churned customers).",
            f"- **Average Monthly Bill:** **\${hv['avg_monthly_charges']:.2f}** (avg tenure: **{hv['avg_tenure_months']} months**).",
            f"- **Monthly Revenue at Risk:** **\${hv['monthly_revenue_total']:,.2f}/month** total in cohort, of which **\${hv['monthly_revenue_from_churned']:,.2f}/month** has already churned.",
            "",
            "## 4. Saved Artifacts",
            "- Segmented dataset: `dataset/telco_churn_segmented.csv`",
            "- Segment summary: `reports/segment_summary.csv`",
            "- High-value at-risk summary: `reports/high_value_at_risk_summary.csv`",
            "- Charts: `visualizations/11_segmentation_elbow_silhouette.png`, `12_customer_segments_scatter.png`, `13_segment_churn_comparison.png`",
        ]
    )
    SEGMENT_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("Task 3 Customer Segmentation completed successfully.")
    return summary


if __name__ == "__main__":
    run_segmentation()
