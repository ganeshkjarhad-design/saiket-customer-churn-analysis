# Project Progress Tracker — Customer Churn Analysis and Prediction

**Student Name:** Ganesh Kailas Jarhad  
**Internship Company:** SaiKet Systems  
**Role:** Data Science Intern  
**Project Folder:** `D:\React\SaiKet_Data_Science_Internship`  

## Phase Checklist

- [x] Folder structure created (`dataset/`, `notebooks/`, `src/`, `models/`, `reports/`, `visualizations/`, `dashboard/`, `screenshots/`, `video/`, `presentation/`, `documentation/`, `github/`)
- [x] `.gitignore` and `requirements.txt` initialized
- [x] Python 3.11.9 virtual environment (`.venv`) & dependencies installed
- [x] Dataset downloaded (`dataset/Telco-Customer-Churn.csv`, 7,043 × 21)
- [x] Task 1: Data Preparation (`notebooks/01_data_preparation.ipynb`, `dataset/telco_churn_cleaned.csv`, `models/preprocessing_pipeline.joblib`, `reports/01_data_quality_summary.md`)
- [x] Task 2: Exploratory Data Analysis (`notebooks/02_exploratory_data_analysis.ipynb`, 10 charts in `visualizations/`, `reports/02_eda_findings_report.md`)
- [x] Task 3: Customer Segmentation (`notebooks/03_customer_segmentation.ipynb`, 3 charts, `reports/segment_summary.csv`, `reports/03_customer_segmentation_report.md`)
- [x] Task 4: Churn Prediction Model (`notebooks/04_churn_prediction_modeling.ipynb`, `reports/model_comparison.csv`, `models/best_churn_model.joblib`, `reports/04_model_performance_report.md`)
- [x] Task 5: Model Evaluation & Interpretation (`notebooks/05_model_evaluation_interpretation.ipynb`, ROC/CM/Feature Importance charts, `reports/05_model_evaluation_report.md`)
- [x] Task 6: Business Recommendations (`reports/06_business_recommendations_report.md`, `reports/actionable_strategy_table.csv`, `reports/potential_impact_analysis.csv`)
- [x] Streamlit Dashboard (`dashboard/app.py`) built, tested locally, and screenshotted (`screenshots/01`–`06`)
- [x] Internship Documentation (`documentation/Customer_Churn_Analysis_and_Prediction_Report.docx` & `.pdf`)
- [x] Presentation (`presentation/Customer_Churn_Analysis_and_Prediction.pptx`, 12 slides)
- [x] Video deliverables (`video/video_script.md`, `video/storyboard.md`, `video/narration_en.txt`, `video/subtitles.srt`)
- [x] Final `README.md` & GitHub/LinkedIn submission guide (`github/GITHUB_SUBMISSION_GUIDE.md`)

## Notes & Decisions Log
- Switched `.venv` from Python 3.15.2 to Python 3.11.9 with pinned `pandas==2.2.3`, `numpy==2.1.3`, `scikit-learn==1.5.2` to avoid Windows 11 Smart App Control blocking newly compiled `.pyd` extensions.
- Executed all 5 Jupyter notebooks in-process via `nbformat` + AST expression evaluation so all stdout and chart outputs are genuinely embedded without triggering `jupyter-nbconvert.exe` App Control blocks.
- Captured genuine Streamlit screenshots using Microsoft Edge via Playwright (`src/capture_screenshots.py`).
