# Scene-by-Scene Video Storyboard

| Scene | Time | Visual / Screen Content | On-Screen Callouts | Audio / Narration Focus |
|---|---|---|---|---|
| 1 | 0:00–0:35 | Presentation Slide 1 + Project Folder Tree | "Customer Churn Analysis & Prediction — SaiKet Systems" | Intern introduction & project objective |
| 2 | 0:35–1:15 | `notebooks/01_data_preparation.ipynb` | "7,043 rows × 21 cols \| 0 duplicates \| 80/20 stratified split" | Dataset loading, `TotalCharges` cleaning, leakage prevention |
| 3 | 1:15–2:05 | EDA Charts (`01`, `05`, `06`) | "26.54% Churn \| M2M: 42.71% \| E-Check: 45.29%" | Key demographic, contract, payment, and tenure findings |
| 4 | 2:05–2:50 | Segmentation Charts (`12`, `13`) & CSV | "K-Means (k=4) \| 2,104 High-Value At-Risk (52.80% churn)" | Segment profiles & high-value revenue at risk |
| 5 | 2:50–3:45 | ROC Curve (`15`), Confusion Matrix (`14`), Feature Imp (`16`) | "XGBoost: 0.8450 ROC-AUC \| 81.55% Recall" | Model comparison, tuning, and top churn drivers |
| 6 | 3:45–4:30 | Live Streamlit Dashboard (`dashboard/app.py`) | "Live Prediction Gauge: 82.58% HIGH RISK" | Interactive filtering & real-time churn scoring demo |
| 7 | 4:30–5:05 | Business Recommendations Tab & Slide 12 | "Assumption-Based Impact: \$150K–\$355K/yr Net Savings" | Actionable retention strategies & final conclusion |
