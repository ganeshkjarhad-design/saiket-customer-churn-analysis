"""
Generate 12-Slide PowerPoint Presentation (.pptx) using actual charts and results.
SaiKet Systems Data Science Internship — Customer Churn Analysis and Prediction
Student: Ganesh Kailas Jarhad
"""

from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PPTX_PATH = PROJECT_ROOT / "presentation" / "Customer_Churn_Analysis_and_Prediction.pptx"
VIZ_DIR = PROJECT_ROOT / "visualizations"
SCREEN_DIR = PROJECT_ROOT / "screenshots"

NAVY = RGBColor(15, 41, 66)
BLUE = RGBColor(29, 92, 150)
DARK_TEXT = RGBColor(30, 41, 59)
MUTED = RGBColor(100, 116, 139)


def _add_slide_header(slide, title_text: str, subtitle_text: str = ""):
    tx = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.95))
    tf = tx.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title_text
    r.font.size = Pt(26)
    r.font.bold = True
    r.font.color.rgb = NAVY
    if subtitle_text:
        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = subtitle_text
        r2.font.size = Pt(13)
        r2.font.color.rgb = BLUE


def _add_bullets(slide, items: list[str], left=0.6, top=1.45, width=5.6, height=5.2, font_size=15):
    tx = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tx.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = f"• {item}"
        r.font.size = Pt(font_size)
        r.font.color.rgb = DARK_TEXT


def build_presentation():
    PPTX_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    seg_df = pd.read_csv(PROJECT_ROOT / "reports" / "segment_summary.csv")
    comp_df = pd.read_csv(PROJECT_ROOT / "reports" / "model_comparison.csv")
    impact_df = pd.read_csv(PROJECT_ROOT / "reports" / "potential_impact_analysis.csv")

    # Slide 1: Title Slide
    s1 = prs.slides.add_slide(blank)
    bg = s1.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY
    tx = s1.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(11.3), Inches(3.8))
    tf = tx.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = "SAIKET SYSTEMS — DATA SCIENCE INTERNSHIP"
    r1.font.size = Pt(18)
    r1.font.bold = True
    r1.font.color.rgb = RGBColor(147, 197, 253)

    p2 = tf.add_paragraph()
    p2.space_before = Pt(18)
    r2 = p2.add_run()
    r2.text = "Customer Churn Analysis and Prediction"
    r2.font.size = Pt(40)
    r2.font.bold = True
    r2.font.color.rgb = RGBColor(255, 255, 255)

    p3 = tf.add_paragraph()
    p3.space_before = Pt(22)
    r3 = p3.add_run()
    r3.text = "Submitted by: Ganesh Kailas Jarhad  |  Role: Data Science Intern  |  2026"
    r3.font.size = Pt(16)
    r3.font.color.rgb = RGBColor(226, 232, 240)

    # Slide 2: Internship Introduction
    s2 = prs.slides.add_slide(blank)
    _add_slide_header(s2, "Internship Introduction", "SaiKet Systems Data Science Program")
    _add_bullets(
        s2,
        [
            "Company: SaiKet Systems — expertise in Cloud Computing, Blockchain, AI, and Machine Learning.",
            "Intern: Ganesh Kailas Jarhad (Data Science Intern).",
            "Scope: Completed all 6 end-to-end tasks — Data Preparation, EDA, Customer Segmentation, Model Training, Evaluation, and Business Recommendations.",
            "Deliverables: Reproducible Python modules, 5 executed Jupyter notebooks, interactive Streamlit dashboard, Word/PDF reports, and demo assets.",
        ],
        width=11.8,
        font_size=17,
    )

    # Slide 3: Problem Statement
    s3 = prs.slides.add_slide(blank)
    _add_slide_header(s3, "Problem Statement & Business Context", "Why Telecom Churn Matters")
    _add_bullets(
        s3,
        [
            "26.54% of customers (1,869 of 7,043) in the dataset churned.",
            "Monthly Recurring Revenue lost to churn: $139,130.85/month ($1,669,570/year annualized).",
            "Acquiring new telecom customers costs significantly more than retaining existing subscribers.",
            "Goal: Identify key churn drivers, isolate high-value at-risk segments, and predict churners proactively with Machine Learning.",
        ],
        width=6.2,
        font_size=16,
    )
    s3.shapes.add_picture(str(VIZ_DIR / "01_overall_churn_rate.png"), Inches(6.9), Inches(1.5), width=Inches(5.8))

    # Slide 4: Dataset
    s4 = prs.slides.add_slide(blank)
    _add_slide_header(s4, "Dataset Overview", "IBM Telco Customer Churn (Real Public Dataset)")
    _add_bullets(
        s4,
        [
            "Records & Features: 7,043 customers × 21 raw attributes.",
            "Demographics: gender, SeniorCitizen, Partner, Dependents.",
            "Services: PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies.",
            "Account & Billing: tenure (0–72 months), Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges.",
            "Target Variable: Churn (No = 5,174 [73.46%], Yes = 1,869 [26.54%]).",
        ],
        width=11.8,
        font_size=16,
    )

    # Slide 5: Data Preparation (Task 1)
    s5 = prs.slides.add_slide(blank)
    _add_slide_header(s5, "Task 1: Data Preparation & Leakage Prevention", "Clean, Stratified Pipeline")
    _add_bullets(
        s5,
        [
            "Duplicates: Verified 0 exact duplicate rows and 0 duplicate customerIDs.",
            "Missing/Invalid Data: Found 11 blank strings in TotalCharges (all had tenure = 0); converted to float64 and imputed with 0.0.",
            "Leakage Prevention: Executed stratified 80/20 split (5,634 train / 1,409 test) BEFORE fitting scalers and encoders.",
            "Preprocessing Pipeline: StandardScaler on numeric features + OneHotEncoder(drop='first') on categoricals → 30 model-ready features.",
            "Saved: dataset/telco_churn_cleaned.csv & models/preprocessing_pipeline.joblib.",
        ],
        width=11.8,
        font_size=16,
    )

    # Slide 6: Exploratory Data Analysis (Task 2)
    s6 = prs.slides.add_slide(blank)
    _add_slide_header(s6, "Task 2: Exploratory Data Analysis (EDA)", "Contract Type & Payment Method Dominate Churn")
    _add_bullets(
        s6,
        [
            "Month-to-month contracts churn at 42.71% vs. 11.27% (One year) and 2.83% (Two year).",
            "Electronic check users have the highest payment-method churn rate at 45.29%.",
            "Churned customers average 17.98 months tenure vs. 37.57 months for retained customers.",
            "Gender has minimal impact (~26–27% across Male & Female).",
        ],
        width=5.4,
        font_size=15,
    )
    s6.shapes.add_picture(str(VIZ_DIR / "05_churn_by_contract.png"), Inches(6.2), Inches(1.4), width=Inches(6.6))
    s6.shapes.add_picture(str(VIZ_DIR / "06_churn_by_payment_method.png"), Inches(6.2), Inches(4.3), width=Inches(6.6))

    # Slide 7: Customer Segmentation (Task 3)
    s7 = prs.slides.add_slide(blank)
    _add_slide_header(s7, "Task 3: Customer Segmentation", "K-Means Clustering (k = 4, Silhouette = 0.398)")
    seg_bullets = [
        f"{r['SegmentName']}: {int(r['customer_count']):,} customers | Churn: {r['churn_rate_pct']:.2f}% | Avg Monthly: ${r['avg_monthly_charges']:.2f}"
        for _, r in seg_df.iterrows()
    ]
    seg_bullets.append("High-Value At-Risk Cohort (MonthlyCharges >= $70 & Month-to-month): 2,104 customers, 52.80% churn, $96,996.80/mo lost.")
    _add_bullets(s7, seg_bullets, width=5.8, font_size=14)
    s7.shapes.add_picture(str(VIZ_DIR / "13_segment_churn_comparison.png"), Inches(6.5), Inches(1.6), width=Inches(6.3))

    # Slide 8: Machine Learning Models (Task 4)
    s8 = prs.slides.add_slide(blank)
    _add_slide_header(s8, "Task 4: Churn Prediction Models", "5-Fold Stratified GridSearchCV with Imbalance Handling")
    comp_bullets = [
        f"{r['Model']}: ROC-AUC = {r['ROC_AUC']:.4f} | F1 = {r['F1_Score']:.4f} | Recall = {r['Recall']:.4f} | Acc = {r['Accuracy']:.4f}"
        for _, r in comp_df.iterrows()
    ]
    comp_bullets.append("Winner: XGBoost (scale_pos_weight=2.77, lr=0.05, max_depth=3, n_estimators=100) — highest ROC-AUC (0.8450) & Recall (81.55%).")
    _add_bullets(s8, comp_bullets, width=5.6, font_size=14)
    s8.shapes.add_picture(str(VIZ_DIR / "17_model_comparison_metrics.png"), Inches(6.4), Inches(1.6), width=Inches(6.4))

    # Slide 9: Model Evaluation & Feature Importance (Task 5)
    s9 = prs.slides.add_slide(blank)
    _add_slide_header(s9, "Task 5: Model Evaluation & Interpretation", "XGBoost Test Set Performance (N = 1,409)")
    s9.shapes.add_picture(str(VIZ_DIR / "14_confusion_matrix.png"), Inches(0.5), Inches(1.5), width=Inches(6.1))
    s9.shapes.add_picture(str(VIZ_DIR / "15_roc_curve_comparison.png"), Inches(6.8), Inches(1.5), width=Inches(5.8))
    _add_bullets(
        s9,
        ["Top Drivers (Permutation Importance): Tenure, Two-year Contract, Internet Service (No / Fiber optic), One-year Contract, Electronic Check."],
        top=6.2,
        width=12.0,
        height=0.9,
        font_size=14,
    )

    # Slide 10: Interactive Streamlit Dashboard
    s10 = prs.slides.add_slide(blank)
    _add_slide_header(s10, "Interactive Streamlit Dashboard", "6 Navigation Modules & Real-Time Churn Scoring")
    s10.shapes.add_picture(str(SCREEN_DIR / "01_overview_demographics.png"), Inches(0.5), Inches(1.55), width=Inches(6.0))
    s10.shapes.add_picture(str(SCREEN_DIR / "05_live_churn_prediction.png"), Inches(6.8), Inches(1.55), width=Inches(6.0))

    # Slide 11: Business Recommendations (Task 6)
    s11 = prs.slides.add_slide(blank)
    _add_slide_header(s11, "Task 6: Business Recommendations & Impact", "Targeted Retention Strategies")
    rec_bullets = [
        "P1 — Migrate High-Value Month-to-Month customers ($70+/mo) to 12-month loyalty plans with 10–15% discounts.",
        "P1 — Incentivize Electronic Check users (45.29% churn) to switch to Auto-Pay via $5/mo or $15 one-time credits.",
        "P2 — Structured 90-day onboarding & 6-month milestone perks for new subscribers (tenure <= 12 months).",
        "P2 — Bundle 3-month complimentary OnlineSecurity & TechSupport with Fiber Optic plans.",
    ]
    for _, r in impact_df.iterrows():
        rec_bullets.append(
            f"Scenario ({r['Scenario']}): Retain {int(r['Customers_Retained'])} customers → Churn {r['Projected_Churn_Rate_Pct']:.2f}% | Net Annual Saved: ${r['Net_Annual_Revenue_Saved']:,.0f} (assumption-based)."
        )
    _add_bullets(s11, rec_bullets, width=12.0, font_size=14)

    # Slide 12: Conclusion
    s12 = prs.slides.add_slide(blank)
    _add_slide_header(s12, "Conclusion & Future Scope", "Thank You — SaiKet Systems Data Science Internship")
    _add_bullets(
        s12,
        [
            "Delivered a complete, leakage-free churn analytics & prediction solution on real IBM Telco data (N = 7,043).",
            "XGBoost achieved 0.8450 Test ROC-AUC and 81.55% Recall, identifying over 4 in 5 churners before exit.",
            "Future Scope: Integrate support ticket sentiment, calibrate probabilities, and automate CRM retention triggers.",
            "Contact: Ganesh Kailas Jarhad  |  Project: D:\\React\\SaiKet_Data_Science_Internship",
        ],
        width=11.8,
        font_size=17,
    )

    prs.save(PPTX_PATH)
    print(f"Saved PowerPoint presentation: {PPTX_PATH}")


if __name__ == "__main__":
    build_presentation()
