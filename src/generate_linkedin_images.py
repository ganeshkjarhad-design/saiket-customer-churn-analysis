"""
Generate 5 Professional LinkedIn Promotional Images (4 Square 1080x1080 + 1 Landscape 1200x627).
Uses actual project charts, verified XGBoost metrics, and genuine Streamlit screenshots.
SaiKet Systems Data Science Internship — Customer Churn Analysis and Prediction
Student: Ganesh Kailas Jarhad
"""

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "submission" / "linkedin_images"
VIZ_DIR = PROJECT_ROOT / "visualizations"
SCREEN_DIR = PROJECT_ROOT / "screenshots"

NAVY = (15, 41, 66)
DARK_NAVY = (10, 28, 46)
BLUE = (29, 92, 150)
SKY = (147, 197, 253)
WHITE = (255, 255, 255)
LIGHT_BG = (248, 250, 252)
CARD_BG = (255, 255, 255)
BORDER = (203, 213, 225)
DARK = (30, 41, 59)
MUTED = (100, 116, 139)
GREEN = (34, 197, 94)


def get_font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def paste_fit(base: Image.Image, img_path: Path, box: tuple[int, int, int, int]):
    x, y, w, h = box
    im = Image.open(img_path).convert("RGB")
    im.thumbnail((w, h), Image.Resampling.LANCZOS)
    px = x + (w - im.width) // 2
    py = y + (h - im.height) // 2
    base.paste(im, (px, py))


def draw_rounded_card(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], fill=CARD_BG, outline=BORDER, radius=18, width=2):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def build_image_1_announcement():
    """1080x1080 Square — Project Announcement"""
    img = Image.new("RGB", (1080, 1080), NAVY)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1080, 14], fill=BLUE)
    d.text((64, 54), "SAIKET SYSTEMS  |  DATA SCIENCE INTERNSHIP", font=get_font(24, True), fill=SKY)
    d.text((64, 110), "CUSTOMER CHURN\nANALYSIS AND\nPREDICTION", font=get_font(58, True), fill=WHITE)
    d.text((64, 345), "Ganesh Kailas Jarhad  •  Data Science Intern", font=get_font(26, False), fill=(226, 232, 240))

    draw_rounded_card(d, (64, 415, 1016, 940), fill=WHITE, outline=BLUE, radius=20, width=3)
    paste_fit(img, SCREEN_DIR / "01_overview_demographics.png", (84, 435, 912, 485))

    d.rectangle([0, 990, 1080, 1080], fill=DARK_NAVY)
    d.text((64, 1020), "Python  •  Scikit-learn  •  XGBoost  •  K-Means  •  Streamlit  •  IBM Telco Dataset (N = 7,043)", font=get_font(21, False), fill=SKY)
    img.save(OUT_DIR / "linkedin_project_announcement.png")


def build_image_2_workflow():
    """1080x1080 Square — Data Science Workflow"""
    img = Image.new("RGB", (1080, 1080), LIGHT_BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1080, 190], fill=NAVY)
    d.text((64, 46), "END-TO-END DATA SCIENCE PIPELINE", font=get_font(22, True), fill=SKY)
    d.text((64, 88), "FROM DATA TO INSIGHTS", font=get_font(52, True), fill=WHITE)

    stages = [
        ("1. Data Preparation", "Cleaned 7,043 rows, imputed TotalCharges, stratified 80/20 split (no leakage)"),
        ("2. Exploratory Data Analysis", "Uncovered 26.54% churn; Month-to-month (42.71%) & E-Check (45.29%)"),
        ("3. Customer Segmentation", "K-Means (k=4) isolated 2,104 High-Value At-Risk customers (52.80% churn)"),
        ("4. Machine Learning", "Tuned LR, Decision Tree, Random Forest & XGBoost (0.8450 ROC-AUC)"),
        ("5. Business Insights", "Targeted retention strategies + interactive Streamlit prediction app"),
    ]

    y = 230
    for idx, (title, desc) in enumerate(stages):
        draw_rounded_card(d, (64, y, 1016, y + 125), fill=WHITE, outline=BLUE, radius=16, width=2)
        d.rounded_rectangle((84, y + 22, 134, y + 72), radius=10, fill=BLUE)
        d.text((100, y + 30), str(idx + 1), font=get_font(28, True), fill=WHITE)
        d.text((156, y + 20), title, font=get_font(28, True), fill=NAVY)
        d.text((156, y + 66), desc, font=get_font(20, False), fill=MUTED)
        if idx < len(stages) - 1:
            d.text((528, y + 124), "↓", font=get_font(26, True), fill=BLUE)
        y += 155

    d.rectangle([0, 1015, 1080, 1080], fill=NAVY)
    d.text((64, 1035), "SaiKet Systems  |  Data Science Internship  |  Ganesh Kailas Jarhad", font=get_font(21, False), fill=WHITE)
    img.save(OUT_DIR / "linkedin_workflow.png")


def build_image_3_ml_results(best_info: dict):
    """1080x1080 Square — Machine Learning Results"""
    img = Image.new("RGB", (1080, 1080), NAVY)
    d = ImageDraw.Draw(img)
    d.text((64, 48), "MACHINE LEARNING PERFORMANCE", font=get_font(22, True), fill=SKY)
    d.text((64, 86), "CUSTOMER CHURN PREDICTION", font=get_font(48, True), fill=WHITE)

    # Highlight Metric Cards
    cards = [
        ("BEST MODEL", best_info["best_model_name"], GREEN),
        ("ROC-AUC SCORE", f"{best_info['roc_auc']:.4f}", SKY),
        ("RECALL (TEST)", f"{best_info['recall']:.4f}", WHITE),
    ]
    cx = 64
    for lbl, val, col in cards:
        draw_rounded_card(d, (cx, 175, cx + 298, 305), fill=(22, 56, 89), outline=BLUE, radius=14, width=2)
        d.text((cx + 22, 195), lbl, font=get_font(18, True), fill=(203, 213, 225))
        d.text((cx + 22, 232), val, font=get_font(42, True), fill=col)
        cx += 326

    # Real ROC & Feature Importance charts
    draw_rounded_card(d, (64, 335, 1016, 975), fill=WHITE, outline=BLUE, radius=18, width=2)
    paste_fit(img, VIZ_DIR / "15_roc_curve_comparison.png", (80, 355, 455, 595))
    paste_fit(img, VIZ_DIR / "16_feature_importance.png", (545, 355, 455, 595))

    d.rectangle([0, 1008, 1080, 1080], fill=DARK_NAVY)
    d.text((64, 1030), "5-Fold Stratified GridSearchCV  |  F1-Score: 0.6269  |  Accuracy: 0.7424  |  Ganesh Kailas Jarhad", font=get_font(20, False), fill=SKY)
    img.save(OUT_DIR / "linkedin_ml_results.png")


def build_image_4_dashboard():
    """1080x1080 Square — Project Dashboard"""
    img = Image.new("RGB", (1080, 1080), LIGHT_BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1080, 165], fill=NAVY)
    d.text((64, 38), "STREAMLIT WEB APPLICATION", font=get_font(22, True), fill=SKY)
    d.text((64, 76), "INTERACTIVE CHURN ANALYTICS\nDASHBOARD", font=get_font(38, True), fill=WHITE)

    draw_rounded_card(d, (64, 195, 1016, 585), fill=WHITE, outline=BLUE, radius=16, width=2)
    paste_fit(img, SCREEN_DIR / "01_overview_demographics.png", (80, 210, 920, 360))

    draw_rounded_card(d, (64, 610, 1016, 990), fill=WHITE, outline=BLUE, radius=16, width=2)
    paste_fit(img, SCREEN_DIR / "05_live_churn_prediction.png", (80, 625, 920, 350))

    d.rectangle([0, 1015, 1080, 1080], fill=NAVY)
    d.text((64, 1035), "6 Interactive Modules  •  Global Filters  •  Real-Time XGBoost Risk Gauge  •  SaiKet Systems", font=get_font(20, False), fill=WHITE)
    img.save(OUT_DIR / "linkedin_dashboard.png")


def build_landscape_cover():
    """1200x627 Landscape Banner Cover"""
    img = Image.new("RGB", (1200, 627), NAVY)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, 627], fill=BLUE)
    d.text((54, 64), "SAIKET SYSTEMS  |  DATA SCIENCE INTERNSHIP", font=get_font(22, True), fill=SKY)
    d.text((54, 118), "Customer Churn\nAnalysis and Prediction", font=get_font(52, True), fill=WHITE)
    d.text((54, 275), "Data Science Intern: Ganesh Kailas Jarhad", font=get_font(26, True), fill=(226, 232, 240))
    d.text((54, 325), "Python  •  Pandas  •  K-Means  •  XGBoost  •  Streamlit", font=get_font(21, False), fill=SKY)

    draw_rounded_card(d, (54, 405, 575, 535), fill=(22, 56, 89), outline=BLUE, radius=14, width=2)
    d.text((78, 425), "XGBoost Best Model (Verified)", font=get_font(20, True), fill=GREEN)
    d.text((78, 465), "ROC-AUC: 0.8450   |   Recall: 0.8155", font=get_font(26, True), fill=WHITE)

    draw_rounded_card(d, (615, 64, 1150, 560), fill=WHITE, outline=BLUE, radius=16, width=2)
    paste_fit(img, SCREEN_DIR / "01_overview_demographics.png", (630, 80, 505, 465))
    img.save(OUT_DIR / "linkedin_cover.png")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROJECT_ROOT / "models" / "best_model_info.json", "r", encoding="utf-8") as f:
        best_info = json.load(f)

    build_image_1_announcement()
    build_image_2_workflow()
    build_image_3_ml_results(best_info)
    build_image_4_dashboard()
    build_landscape_cover()
    print("All 5 LinkedIn images generated in", OUT_DIR)


if __name__ == "__main__":
    main()
