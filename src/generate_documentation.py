"""
Generate Final Internship Project Report (.docx and .pdf) with all 21 required sections.
SaiKet Systems Data Science Internship — Customer Churn Analysis and Prediction
Student: Ganesh Kailas Jarhad
"""

from pathlib import Path
import pandas as pd
import json

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table as RLTable,
    TableStyle,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOC_DIR = PROJECT_ROOT / "documentation"
VIZ_DIR = PROJECT_ROOT / "visualizations"
SCREEN_DIR = PROJECT_ROOT / "screenshots"

DOCX_PATH = DOC_DIR / "Customer_Churn_Analysis_and_Prediction_Report.docx"
PDF_PATH = DOC_DIR / "Customer_Churn_Analysis_and_Prediction_Report.pdf"


def load_actual_artifacts():
    seg_df = pd.read_csv(PROJECT_ROOT / "reports" / "segment_summary.csv")
    hv_df = pd.read_csv(PROJECT_ROOT / "reports" / "high_value_at_risk_summary.csv")
    comp_df = pd.read_csv(PROJECT_ROOT / "reports" / "model_comparison.csv")
    feat_df = pd.read_csv(PROJECT_ROOT / "reports" / "feature_importance.csv")
    strat_df = pd.read_csv(PROJECT_ROOT / "reports" / "actionable_strategy_table.csv")
    impact_df = pd.read_csv(PROJECT_ROOT / "reports" / "potential_impact_analysis.csv")
    with open(PROJECT_ROOT / "models" / "data_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(PROJECT_ROOT / "models" / "best_model_info.json", "r", encoding="utf-8") as f:
        best_info = json.load(f)
    with open(PROJECT_ROOT / "reports" / "eda_metrics.json", "r", encoding="utf-8") as f:
        eda = json.load(f)
    return seg_df, hv_df, comp_df, feat_df, strat_df, impact_df, meta, best_info, eda


def _add_page_number_to_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run("SaiKet Systems Internship Report  |  Page ")
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(100, 116, 139)

    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    r_pg = p.add_run()
    r_pg.font.size = Pt(9)
    r_pg._r.append(fldChar1)
    r_pg._r.append(instrText)
    r_pg._r.append(fldChar2)
    r_pg._r.append(fldChar3)


def _add_docx_table(doc: Document, headers: list[str], rows: list[list[str]]):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = str(h)
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)
    for row in rows:
        row_cells = table.add_row().cells
        for i, val in enumerate(row):
            row_cells[i].text = str(val)
            for p in row_cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    doc.add_paragraph()


def build_docx(seg_df, hv_df, comp_df, feat_df, strat_df, impact_df, meta, best_info, eda):
    doc = Document()
    _add_page_number_to_footer(doc.sections[0])

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # 1. Cover Page
    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.paragraph_format.space_before = Pt(60)
    r_co = p_top.add_run("SAIKET SYSTEMS\nDATA SCIENCE INTERNSHIP PROGRAM")
    r_co.bold = True
    r_co.font.size = Pt(16)
    r_co.font.color.rgb = RGBColor(29, 92, 150)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(36)
    r_t = p_title.add_run("CUSTOMER CHURN ANALYSIS AND PREDICTION")
    r_t.bold = True
    r_t.font.size = Pt(24)
    r_t.font.color.rgb = RGBColor(15, 41, 66)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(12)
    r_s = p_sub.add_run("End-to-End Machine Learning, Customer Segmentation, and Interactive Analytics Report")
    r_s.font.size = Pt(13)
    r_s.font.color.rgb = RGBColor(71, 85, 105)

    p_info = doc.add_paragraph()
    p_info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_info.paragraph_format.space_before = Pt(60)
    p_info.add_run(
        "Submitted By: Ganesh Kailas Jarhad\n"
        "Role: Data Science Intern\n"
        "Company: SaiKet Systems\n"
        "Platform: Python 3.11 | Scikit-Learn | XGBoost | Streamlit\n"
        "Year: 2026"
    ).font.size = Pt(12)

    doc.add_page_break()

    # 2. Student Information
    doc.add_heading("1. Student Information", level=1)
    _add_docx_table(
        doc,
        ["Field", "Details"],
        [
            ["Student Name", "Ganesh Kailas Jarhad"],
            ["Internship Role", "Data Science Intern"],
            ["Internship Company", "SaiKet Systems"],
            ["Project Title", "Customer Churn Analysis and Prediction"],
            ["Project Directory", "D:\\React\\SaiKet_Data_Science_Internship"],
            ["Operating System", "Windows 11"],
        ],
    )

    # 3. Internship Overview
    doc.add_heading("2. Internship Overview", level=1)
    doc.add_paragraph(
        "The SaiKet Systems Data Science Internship Program is a structured, hands-on industry program designed to build "
        "practical proficiency across the full data science lifecycle: data preparation, exploratory data analysis (EDA), "
        "customer segmentation, predictive modeling, model evaluation, and business strategy formulation. All six project tasks "
        "were completed end-to-end with reproducible Python pipelines, executed Jupyter notebooks, and an interactive Streamlit dashboard."
    )

    # 4. Company Introduction
    doc.add_heading("3. Company Introduction — SaiKet Systems", level=1)
    doc.add_paragraph(
        "SaiKet Systems is a prominent technology company renowned for its expertise in cloud computing, blockchain, "
        "artificial intelligence (AI), and machine learning (ML). The company excels in delivering impactful projects and "
        "solutions tailored to the evolving needs of businesses, offering a diverse array of products and services including "
        "robust cloud computing solutions, innovative blockchain technologies, advanced AI systems, and sophisticated ML algorithms."
    )

    # 5. Project Introduction
    doc.add_heading("4. Project Introduction", level=1)
    doc.add_paragraph(
        "Customer churn—the rate at which subscribers discontinue their service—is one of the most critical revenue threats "
        "in the telecommunications industry. Acquiring a new customer is substantially more expensive than retaining an existing one. "
        "This project analyzes 7,043 real telecommunications customer records to identify key churn drivers, segment customers into "
        "actionable cohorts, train and evaluate classification models, and deploy an interactive decision-support dashboard."
    )

    # 6. Problem Statement
    doc.add_heading("5. Problem Statement", level=1)
    doc.add_paragraph(
        "Telecom operators face high subscription turnover, particularly among month-to-month and high-monthly-charge customers. "
        "Without proactive risk identification, retention teams either miss at-risk customers until cancellation or waste marketing "
        "budgets on blanket discounts. The objective is to predict which customers are likely to churn and pinpoint high-value "
        "at-risk segments so targeted retention strategies can be deployed."
    )

    # 7. Project Objectives
    doc.add_heading("6. Project Objectives", level=1)
    for obj in [
        "Clean and preprocess the IBM Telco Customer Churn dataset while preventing data leakage.",
        "Perform comprehensive Exploratory Data Analysis (EDA) across demographics, tenure, contracts, payments, and charges.",
        "Segment customers using K-Means clustering on tenure, monthly charges, and contract commitment.",
        "Train, tune, and compare Logistic Regression, Decision Tree, Random Forest, and XGBoost classifiers.",
        "Evaluate the best model using Confusion Matrix, Classification Report, ROC-AUC, and Permutation Feature Importance.",
        "Formulate data-driven business recommendations and assumption-based financial impact scenarios.",
        "Deliver an interactive Streamlit web dashboard, full documentation, presentation, and demonstration materials.",
    ]:
        doc.add_paragraph(obj, style="List Bullet")

    # 8. Dataset Description
    doc.add_heading("7. Dataset Description", level=1)
    doc.add_paragraph(
        f"Source: Public IBM Telco Customer Churn dataset (dataset/Telco-Customer-Churn.csv). "
        f"Dimensions: {meta['initial_rows']:,} rows and {meta['initial_cols']} raw columns. "
        f"Target variable: Churn ('Yes' = {meta['churn_yes_count']:,} [26.54%], 'No' = {meta['churn_no_count']:,} [73.46%]). "
        "Features span customer demographics (gender, SeniorCitizen, Partner, Dependents), account metrics (tenure, Contract, "
        "PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges), and subscribed telecom services (PhoneService, MultipleLines, "
        "InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies)."
    )

    # 9. Technologies Used
    doc.add_heading("8. Technologies Used", level=1)
    _add_docx_table(
        doc,
        ["Category", "Tools & Libraries"],
        [
            ["Programming Language", "Python 3.11.9"],
            ["Data Manipulation", "pandas 2.2.3, numpy 2.1.3"],
            ["Machine Learning", "scikit-learn 1.5.2, xgboost 3.2.0, joblib 1.6.0"],
            ["Visualization", "matplotlib 3.11.2, seaborn 0.13.2, plotly 7.2.0"],
            ["Web Dashboard", "streamlit 1.68.0"],
            ["Documentation & Slides", "python-docx, reportlab, python-pptx, nbformat"],
        ],
    )

    # 10. Task 1: Data Preparation
    doc.add_heading("9. Task 1: Data Preparation", level=1)
    doc.add_paragraph(
        f"Inspection confirmed {meta['duplicate_rows']} exact duplicate rows and {meta['duplicate_customer_ids']} duplicate customer IDs. "
        f"TotalCharges was stored as text and contained {meta['total_charges_blank_count']} blank entries—all corresponding to customers with "
        f"tenure = 0 months. These were converted to float64 and imputed with 0.0. To prevent data leakage, a stratified 80/20 split "
        f"({meta['train_rows']:,} train / {meta['test_rows']:,} test, both 26.54% churn) was executed BEFORE fitting StandardScaler and "
        f"OneHotEncoder inside a scikit-learn ColumnTransformer, producing {meta['transformed_feature_count']} numerical features."
    )

    # 11. Task 2: Exploratory Data Analysis
    doc.add_heading("10. Task 2: Exploratory Data Analysis (EDA)", level=1)
    doc.add_paragraph(
        f"Overall churn is {eda['overall']['churned_pct']}% ({eda['overall']['churned']:,} of {eda['overall']['total_customers']:,}). "
        f"Gender shows virtually no difference (~26-27% across Male/Female). By contrast, Month-to-month contracts exhibit a 42.71% churn rate "
        f"versus 11.27% for One-year and 2.83% for Two-year contracts. Electronic check users churn at 45.29%, and churned customers have "
        f"shorter average tenure ({eda['tenure']['mean_churned']} vs. {eda['tenure']['mean_retained']} months) and higher average monthly charges "
        f"(${eda['charges']['monthly_mean_churned']} vs. ${eda['charges']['monthly_mean_retained']})."
    )
    doc.add_picture(str(VIZ_DIR / "01_overall_churn_rate.png"), width=Inches(5.8))
    doc.add_picture(str(VIZ_DIR / "05_churn_by_contract.png"), width=Inches(5.8))
    doc.add_picture(str(VIZ_DIR / "06_churn_by_payment_method.png"), width=Inches(5.5))

    # 12. Task 3: Customer Segmentation
    doc.add_heading("11. Task 3: Customer Segmentation", level=1)
    doc.add_paragraph(
        "K-Means clustering (k = 4, Silhouette Score = 0.398) was applied to standardized tenure, MonthlyCharges, and ordinal ContractScore. "
        "Additionally, an explicit High-Value At-Risk cohort (MonthlyCharges >= $70 and Month-to-month contract) was isolated: "
        f"{int(hv_df.iloc[0]['customer_count']):,} customers ({hv_df.iloc[0]['share_of_total_pct']}% of base) with a "
        f"{hv_df.iloc[0]['churn_rate_pct']}% churn rate and ${hv_df.iloc[0]['monthly_revenue_from_churned']:,.2f}/month already lost."
    )
    seg_rows = [
        [
            r["SegmentName"],
            f"{int(r['customer_count']):,}",
            f"{r['churn_rate_pct']:.2f}%",
            f"{r['avg_tenure']:.1f}",
            f"${r['avg_monthly_charges']:.2f}",
            f"${r['monthly_revenue']:,.2f}",
        ]
        for _, r in seg_df.iterrows()
    ]
    _add_docx_table(
        doc,
        ["Segment", "Customers", "Churn Rate", "Avg Tenure (mo)", "Avg Monthly ($)", "Monthly Revenue ($)"],
        seg_rows,
    )
    doc.add_picture(str(VIZ_DIR / "13_segment_churn_comparison.png"), width=Inches(5.8))

    # 13. Task 4: Churn Prediction Model
    doc.add_heading("12. Task 4: Churn Prediction Model", level=1)
    doc.add_paragraph(
        "Four classification models were trained and tuned via 5-fold Stratified GridSearchCV with class imbalance handling "
        "(class_weight='balanced' or scale_pos_weight=2.77). XGBoost achieved the highest Test ROC-AUC (0.8450) and highest Recall (0.8155)."
    )
    comp_rows = [
        [
            r["Model"],
            f"{r['CV_ROC_AUC']:.4f}",
            f"{r['Accuracy']:.4f}",
            f"{r['Precision']:.4f}",
            f"{r['Recall']:.4f}",
            f"{r['F1_Score']:.4f}",
            f"{r['ROC_AUC']:.4f}",
        ]
        for _, r in comp_df.iterrows()
    ]
    _add_docx_table(
        doc,
        ["Model", "CV ROC-AUC", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        comp_rows,
    )

    # 14. Task 5: Model Evaluation & Interpretation
    doc.add_heading("13. Task 5: Model Evaluation and Interpretation", level=1)
    doc.add_paragraph(
        f"On the 1,409 unseen test customers, {best_info['best_model_name']} correctly identified 305 of 374 churners (81.55% Recall) "
        "and 741 of 1,035 retained customers (71.59% Specificity), yielding a Test ROC-AUC of 0.8450. Permutation importance shows "
        "tenure, Two-year contract, InternetService (No / Fiber optic), One-year contract, and Electronic check payment are the top drivers."
    )
    doc.add_picture(str(VIZ_DIR / "14_confusion_matrix.png"), width=Inches(5.8))
    doc.add_picture(str(VIZ_DIR / "15_roc_curve_comparison.png"), width=Inches(5.2))
    doc.add_picture(str(VIZ_DIR / "16_feature_importance.png"), width=Inches(5.5))

    # 15. Task 6: Business Recommendations
    doc.add_heading("14. Task 6: Business Recommendations", level=1)
    strat_rows = [
        [r["Priority"], r["Target_Segment"], r["Recommended_Action"]]
        for _, r in strat_df.iterrows()
    ]
    _add_docx_table(doc, ["Priority", "Target Segment", "Recommended Action"], strat_rows)

    doc.add_paragraph(
        "Potential Business Impact (Assumption-Based Scenarios): Baseline monthly revenue lost to churn is $139,130.85/month "
        "($1,669,570.20/year). Under explicit assumptions of 10%, 18%, and 25% churn recovery (with 10%–15% incentive cost), "
        "illustrative net annual savings range from $150,261.32 to $354,783.67. These are scenario estimates, not guaranteed outcomes."
    )
    imp_rows = [
        [
            r["Scenario"],
            f"{int(r['Customers_Retained']):,}",
            f"{r['Projected_Churn_Rate_Pct']:.2f}%",
            f"${r['Net_Monthly_Revenue_Saved']:,.2f}",
            f"${r['Net_Annual_Revenue_Saved']:,.2f}",
        ]
        for _, r in impact_df.iterrows()
    ]
    _add_docx_table(
        doc,
        ["Scenario", "Customers Retained", "Projected Churn Rate", "Net Monthly Saved", "Net Annual Saved"],
        imp_rows,
    )

    # 16. Dashboard Explanation
    doc.add_heading("15. Streamlit Dashboard Explanation", level=1)
    doc.add_paragraph(
        "The interactive dashboard (dashboard/app.py) provides six sidebar-navigable modules with global filters, KPI cards, "
        "Plotly charts, K-Means segment views, model evaluation artifacts, and a live XGBoost churn probability gauge."
    )
    doc.add_picture(str(SCREEN_DIR / "01_overview_demographics.png"), width=Inches(5.8))
    doc.add_picture(str(SCREEN_DIR / "05_live_churn_prediction.png"), width=Inches(5.8))

    # 17. Results and Findings
    doc.add_heading("16. Results and Findings", level=1)
    doc.add_paragraph(
        "Key findings confirm that contract flexibility (Month-to-month: 42.71% churn), payment friction (Electronic check: 45.29% churn), "
        "early tenure (median 10 months for churned users), and high-ARPU Fiber optic plans without TechSupport drive the majority of churn. "
        "XGBoost delivers 0.8450 ROC-AUC and 81.55% Recall, enabling targeted retention outreach."
    )

    # 18. Challenges Faced
    doc.add_heading("17. Challenges Faced", level=1)
    for ch in [
        "Handling 11 blank TotalCharges strings stored as object type without introducing missing-value bias.",
        "Preventing data leakage during scaling and one-hot encoding by strictly fitting ColumnTransformer on training data only.",
        "Addressing class imbalance (26.54% churn) via balanced class weights and scale_pos_weight=2.77.",
        "Resolving Windows 11 Smart App Control DLL blocking on Python 3.15 preview wheels by standardizing on Python 3.11.9.",
    ]:
        doc.add_paragraph(ch, style="List Bullet")

    # 19. Conclusion
    doc.add_heading("18. Conclusion", level=1)
    doc.add_paragraph(
        "This internship project successfully delivered an end-to-end Customer Churn Analysis and Prediction system for SaiKet Systems. "
        "By integrating rigorous preprocessing, visual EDA, K-Means customer segmentation, tuned XGBoost modeling, and an interactive "
        "Streamlit application, the solution empowers telecom decision-makers to retain high-value customers proactively."
    )

    # 20. Future Scope
    doc.add_heading("19. Future Scope", level=1)
    for fs in [
        "Integrate time-series call-drop logs, billing dispute tickets, and customer support sentiment scores.",
        "Apply probability calibration (Platt scaling / isotonic regression) and threshold optimization tied to retention ROI.",
        "Deploy automated batch scoring and drift monitoring pipelines in production.",
    ]:
        doc.add_paragraph(fs, style="List Bullet")

    # 21. References
    doc.add_heading("20. References", level=1)
    for ref in [
        "IBM Telco Customer Churn Dataset (GitHub: IBM/telco-customer-churn-on-icp4d).",
        "Pedregosa et al., Scikit-learn: Machine Learning in Python, JMLR 12 (2011).",
        "Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD.",
        "Streamlit Documentation — https://docs.streamlit.io/",
        "SaiKet Systems Data Science Internship Program Guidelines.",
    ]:
        doc.add_paragraph(ref, style="List Bullet")

    doc.save(DOCX_PATH)
    print(f"Saved Word report: {DOCX_PATH}")


def _pdf_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawRightString(A4[0] - 0.7 * inch, 0.45 * inch, f"SaiKet Systems Internship Report  |  Page {doc.page}")
    canvas.restoreState()


def build_pdf(seg_df, hv_df, comp_df, feat_df, strat_df, impact_df, meta, best_info, eda):
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
    )
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=14, textColor=colors.HexColor("#0f2942"), spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10, leading=14, spaceAfter=6)
    title_st = ParagraphStyle("Title", parent=styles["Title"], fontSize=22, textColor=colors.HexColor("#0f2942"), alignment=1, spaceAfter=10)
    sub_st = ParagraphStyle("Sub", parent=styles["Normal"], fontSize=12, textColor=colors.HexColor("#1d5c96"), alignment=1, spaceAfter=12)

    story = []
    # Cover
    story.append(Spacer(1, 1.3 * inch))
    story.append(Paragraph("SAIKET SYSTEMS — DATA SCIENCE INTERNSHIP", sub_st))
    story.append(Paragraph("CUSTOMER CHURN ANALYSIS AND PREDICTION", title_st))
    story.append(Paragraph("End-to-End Machine Learning, Customer Segmentation & Interactive Dashboard Report", sub_st))
    story.append(Spacer(1, 1.0 * inch))
    story.append(Paragraph("<b>Student Name:</b> Ganesh Kailas Jarhad<br/><b>Role:</b> Data Science Intern<br/><b>Company:</b> SaiKet Systems<br/><b>Year:</b> 2026", ParagraphStyle("Center", parent=body, alignment=1)))
    story.append(PageBreak())

    def add_tbl(data, col_widths=None):
        t = RLTable(data, colWidths=col_widths, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d5c96")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(t)
        story.append(Spacer(1, 8))

    def add_img(path: Path, width_in: float = 6.2):
        img = RLImage(str(path), width=width_in * inch, height=(width_in * 0.52) * inch, kind="proportional")
        story.append(img)
        story.append(Spacer(1, 8))

    story.append(Paragraph("1. Student Information & Internship Overview", h1))
    add_tbl([
        ["Field", "Details"],
        ["Student Name", "Ganesh Kailas Jarhad"],
        ["Company", "SaiKet Systems"],
        ["Role", "Data Science Intern"],
        ["Project Title", "Customer Churn Analysis and Prediction"],
        ["Dataset", f"IBM Telco Customer Churn ({meta['initial_rows']:,} rows x {meta['initial_cols']} columns)"],
    ], [1.8 * inch, 4.8 * inch])

    story.append(Paragraph("2. Company Introduction & Problem Statement", h1))
    story.append(Paragraph(
        "SaiKet Systems is a prominent technology company specializing in cloud computing, blockchain, AI, and machine learning. "
        "This project addresses telecommunications customer churn (26.54% baseline rate, $139,130.85/month lost revenue) by identifying "
        "high-risk cohorts and predicting individual churn risk without data leakage.", body
    ))

    story.append(Paragraph("3. Task 1: Data Preparation & Task 2: Exploratory Data Analysis", h1))
    story.append(Paragraph(
        f"Cleaned {meta['total_charges_blank_count']} blank TotalCharges entries (all tenure=0) to 0.0, verified 0 duplicates, "
        f"and split 80/20 stratified ({meta['train_rows']:,} train / {meta['test_rows']:,} test) before fitting the ColumnTransformer "
        f"({meta['transformed_feature_count']} features). EDA shows Month-to-month contracts churn at 42.71% vs. 2.83% for Two-year, "
        "and Electronic check payers churn at 45.29%.", body
    ))
    add_img(VIZ_DIR / "01_overall_churn_rate.png", 5.8)
    add_img(VIZ_DIR / "05_churn_by_contract.png", 5.8)

    story.append(Paragraph("4. Task 3: Customer Segmentation", h1))
    seg_tbl = [["Segment", "Customers", "Churn %", "Avg Tenure", "Avg Monthly", "Monthly Rev"]]
    for _, r in seg_df.iterrows():
        seg_tbl.append([r["SegmentName"], f"{int(r['customer_count']):,}", f"{r['churn_rate_pct']:.2f}%", f"{r['avg_tenure']:.1f}", f"${r['avg_monthly_charges']:.2f}", f"${r['monthly_revenue']:,.0f}"])
    add_tbl(seg_tbl)
    add_img(VIZ_DIR / "13_segment_churn_comparison.png", 5.8)

    story.append(Paragraph("5. Task 4 & Task 5: Churn Prediction & Evaluation", h1))
    comp_tbl = [["Model", "CV AUC", "Accuracy", "Precision", "Recall", "F1-Score", "Test AUC"]]
    for _, r in comp_df.iterrows():
        comp_tbl.append([r["Model"], f"{r['CV_ROC_AUC']:.4f}", f"{r['Accuracy']:.4f}", f"{r['Precision']:.4f}", f"{r['Recall']:.4f}", f"{r['F1_Score']:.4f}", f"{r['ROC_AUC']:.4f}"])
    add_tbl(comp_tbl)
    add_img(VIZ_DIR / "14_confusion_matrix.png", 5.8)
    add_img(VIZ_DIR / "15_roc_curve_comparison.png", 5.0)
    add_img(VIZ_DIR / "16_feature_importance.png", 5.4)

    story.append(Paragraph("6. Task 6: Business Recommendations & Impact Scenarios", h1))
    imp_tbl = [["Scenario", "Retained", "Proj. Churn %", "Net Monthly Saved", "Net Annual Saved"]]
    for _, r in impact_df.iterrows():
        imp_tbl.append([r["Scenario"], f"{int(r['Customers_Retained']):,}", f"{r['Projected_Churn_Rate_Pct']:.2f}%", f"${r['Net_Monthly_Revenue_Saved']:,.2f}", f"${r['Net_Annual_Revenue_Saved']:,.2f}"])
    add_tbl(imp_tbl)
    story.append(Paragraph("<i>Note: Scenario estimates above are assumption-based (10%-25% recovery, 10%-15% offer cost) and not proven outcomes.</i>", body))

    story.append(Paragraph("7. Streamlit Dashboard & Conclusion", h1))
    story.append(Paragraph(
        "The interactive Streamlit dashboard (dashboard/app.py) unifies KPIs, EDA, K-Means segmentation, model evaluation, "
        "and real-time XGBoost churn scoring. Together, these deliverables provide a complete, production-ready churn analytics solution.", body
    ))
    add_img(SCREEN_DIR / "01_overview_demographics.png", 5.8)
    add_img(SCREEN_DIR / "05_live_churn_prediction.png", 5.8)

    doc.build(story, onFirstPage=_pdf_footer, onLaterPages=_pdf_footer)
    print(f"Saved PDF report: {PDF_PATH}")


def main():
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = load_actual_artifacts()
    build_docx(*artifacts)
    build_pdf(*artifacts)


if __name__ == "__main__":
    main()
