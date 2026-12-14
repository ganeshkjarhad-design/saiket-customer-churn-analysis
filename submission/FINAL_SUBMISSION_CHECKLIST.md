# Final Submission Checklist — SaiKet Systems Data Science Internship

**Student Name:** Ganesh Kailas Jarhad  
**Internship Company:** SaiKet Systems  
**Internship Role:** Data Science Intern  
**Internship Duration:** 9 December 2026 – 9 January 2027  
**Project Title:** Customer Churn Analysis and Prediction  

---

## 1. Key Locations & URLs

- **GitHub Repository URL:** https://github.com/ganeshkjarhad-design/saiket-customer-churn-analysis
- **Video File Location:** `D:\React\SaiKet_Data_Science_Internship\submission\video\Customer_Churn_Demonstration.mp4`
- **LinkedIn Images Folder:** `D:\React\SaiKet_Data_Science_Internship\submission\linkedin_images\`
  - `linkedin_project_announcement.png` (1080 × 1080)
  - `linkedin_workflow.png` (1080 × 1080)
  - `linkedin_ml_results.png` (1080 × 1080)
  - `linkedin_dashboard.png` (1080 × 1080)
  - `linkedin_cover.png` (1200 × 627)
- **LinkedIn Post Drafts:** `D:\React\SaiKet_Data_Science_Internship\submission\linkedin_post.md`
- **Final Reports:** `documentation\Customer_Churn_Analysis_and_Prediction_Report.docx` & `.pdf`
- **Presentation:** `presentation\Customer_Churn_Analysis_and_Prediction.pptx`

---

## 2. Completed Tasks & Verification

- [x] **Task 1 (Data Preparation):** Cleaned `7,043 × 21` IBM Telco dataset, imputed 11 blank `TotalCharges` (`tenure=0`) to `0.0`, verified `0` duplicates, stratified 80/20 split (`5,634` train / `1,409` test) before fitting `ColumnTransformer` (`30` features).
- [x] **Task 2 (EDA):** Generated 10 high-resolution charts and `reports/02_eda_findings_report.md` (`26.54%` churn, `42.71%` Month-to-month, `45.29%` Electronic Check).
- [x] **Task 3 (Customer Segmentation):** K-Means (`k = 4`, Silhouette = `0.398`); isolated `2,104` High-Value At-Risk customers (`52.80%` churn, `$96,996.80/mo` lost).
- [x] **Task 4 (Churn Prediction Model):** Tuned 4 classifiers via 5-fold Stratified `GridSearchCV`; **XGBoost** selected (**ROC-AUC: `0.8450`**, **Recall: `0.8155`**, **F1-Score: `0.6269`**, **Accuracy: `0.7424`**).
- [x] **Task 5 (Model Evaluation):** Confusion Matrix (`TP=305, TN=741, FP=294, FN=69`), ROC curve comparison, and Permutation Feature Importance.
- [x] **Task 6 (Business Recommendations):** Prioritized retention strategy table & assumption-based impact scenarios (`$150,261 – $354,784/year` illustrative net savings).
- [x] **Streamlit Dashboard:** Built, tested at `http://localhost:8501`, and screenshotted across all 6 sections.
- [x] **GitHub Repository:** Public repository created and pushed cleanly with zero secrets or `.venv`/media bloat.
- [x] **Project Demonstration Video:** 1920×1080 MP4 with AI English voice-over (`edge-tts`), live Streamlit recording, background pad, and synchronized English subtitles.
- [x] **LinkedIn Promotional Package:** 5 custom images (`1080×1080` + `1200×627`) and ongoing/final post drafts.

---

## 3. Pending / Remaining Manual Steps (For Ganesh)

1. **Watch & Review Video:** Play `submission\video\Customer_Churn_Demonstration.mp4` locally to confirm audio/subtitle sync meets your personal preference.
2. **Publish LinkedIn Post (Ongoing Version):** Upload `submission\linkedin_images\` (carousel + cover) and/or `Customer_Churn_Demonstration.mp4` on LinkedIn using **Version 1 (Ongoing Progress)** from `submission\linkedin_post.md`, tagging **SaiKet Systems**.
3. **Final Completion Post & Submission Form (On/After 9 January 2027):** Once the internship ends on **9 January 2027**, publish **Version 2 (Final Completion)** on LinkedIn and submit the official SaiKet Systems submission form with your GitHub & LinkedIn links.
