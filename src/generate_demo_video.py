"""
Generate Complete 1920x1080 Project Demonstration Video with AI Voice-Over,
Live Streamlit Screen Recording, Real Charts, Subtitles, and Thumbnail.
SaiKet Systems Data Science Internship — Customer Churn Analysis and Prediction
Student: Ganesh Kailas Jarhad
"""

import asyncio
import json
import os
import re
import subprocess
import time
import urllib.request
import wave
from pathlib import Path

import edge_tts
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = PROJECT_ROOT / "submission" / "video"
TEMP_DIR = VIDEO_DIR / "temp_build"
VIZ_DIR = PROJECT_ROOT / "visualizations"
SCREEN_DIR = PROJECT_ROOT / "screenshots"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

VOICE = "en-IN-PrabhatNeural"
WIDTH, HEIGHT = 1920, 1080

NAVY = (15, 41, 66)
BLUE = (29, 92, 150)
LIGHT_BG = (248, 250, 252)
WHITE = (255, 255, 255)
DARK = (30, 41, 59)
MUTED = (100, 116, 139)
ACCENT_RED = (231, 76, 60)
ACCENT_GREEN = (39, 174, 96)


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


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    words = text.split()
    lines, cur = [], []
    for w in words:
        test = " ".join(cur + [w])
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width:
            cur.append(w)
        else:
            if cur:
                lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines


def draw_slide_base(title: str, subtitle: str, dark_mode: bool = False) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    bg = NAVY if dark_mode else LIGHT_BG
    img = Image.new("RGB", (WIDTH, HEIGHT), bg)
    draw = ImageDraw.Draw(img)
    if not dark_mode:
        draw.rectangle([0, 0, WIDTH, 140], fill=NAVY)
        draw.text((80, 28), title, font=get_font(44, True), fill=WHITE)
        draw.text((80, 86), subtitle, font=get_font(24, False), fill=(147, 197, 253))
        draw.rectangle([0, HEIGHT - 48, WIDTH, HEIGHT], fill=(226, 232, 240))
        draw.text(
            (80, HEIGHT - 36),
            "SaiKet Systems Data Science Internship  |  Customer Churn Analysis and Prediction  |  Ganesh Kailas Jarhad",
            font=get_font(20, False),
            fill=DARK,
        )
    return img, draw


def paste_fit(base: Image.Image, img_path: Path, box: tuple[int, int, int, int]):
    x, y, w, h = box
    im = Image.open(img_path).convert("RGB")
    im.thumbnail((w, h), Image.Resampling.LANCZOS)
    px = x + (w - im.width) // 2
    py = y + (h - im.height) // 2
    base.paste(im, (px, py))


def draw_bullets(draw: ImageDraw.ImageDraw, bullets: list[str], x: int, y: int, max_w: int, font_size: int = 30, color=DARK):
    f = get_font(font_size, False)
    cy = y
    for b in bullets:
        lines = wrap_text(draw, f"• {b}", f, max_w)
        for line in lines:
            draw.text((x, cy), line, font=f, fill=color)
            cy += int(font_size * 1.42)
        cy += 14


def get_audio_duration(path: Path) -> float:
    res = subprocess.run([FFMPEG_EXE, "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", res.stderr)
    if not m:
        raise RuntimeError(f"Could not parse duration for {path}")
    h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600 + mn * 60 + s


def fmt_srt_time(sec: float) -> str:
    ms = int(round((sec - int(sec)) * 1000))
    total_s = int(sec)
    h = total_s // 3600
    m = (total_s % 3600) // 60
    s = total_s % 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_slides():
    slides = {}

    # Thumbnail & Scene 1: Title Slide
    img1, d1 = draw_slide_base("", "", dark_mode=True)
    d1.rectangle([80, 120, 1840, 128], fill=BLUE)
    d1.text((100, 180), "SAIKET SYSTEMS  |  DATA SCIENCE INTERNSHIP", font=get_font(32, True), fill=(147, 197, 253))
    d1.text((100, 260), "Customer Churn Analysis\nand Prediction", font=get_font(78, True), fill=WHITE)
    d1.text((100, 480), "End-to-End Machine Learning, K-Means Segmentation & Streamlit Dashboard", font=get_font(34, False), fill=(226, 232, 240))
    d1.rectangle([100, 580, 820, 740], fill=(22, 56, 89), outline=BLUE, width=3)
    d1.text((130, 605), "Presented By: Ganesh Kailas Jarhad", font=get_font(32, True), fill=WHITE)
    d1.text((130, 655), "Role: Data Science Intern  |  SaiKet Systems", font=get_font(26, False), fill=(203, 213, 225))
    d1.text((130, 695), "XGBoost Model: 0.8450 ROC-AUC  |  81.55% Recall", font=get_font(24, True), fill=(134, 239, 172))
    paste_fit(img1, SCREEN_DIR / "01_overview_demographics.png", (900, 180, 940, 660))
    img1.save(VIDEO_DIR / "video_thumbnail.png")
    slides["scene_01"] = TEMP_DIR / "scene_01.png"
    img1.save(slides["scene_01"])

    # Scene 2: Problem Statement
    img2, d2 = draw_slide_base("Scene 2: Problem Statement", "Why Telecommunications Customer Churn Matters")
    draw_bullets(
        d2,
        [
            "Customer churn measures subscribers leaving a telecom service.",
            "26.54% baseline churn rate: 1,869 of 7,043 customers left.",
            "Monthly Recurring Revenue lost to churn: $139,130.85/month ($1.67M/year).",
            "Acquiring new customers costs far more than retaining existing ones.",
            "Goal: Predict at-risk customers early and target high-value cohorts.",
        ],
        80, 210, 820, 31,
    )
    paste_fit(img2, VIZ_DIR / "01_overall_churn_rate.png", (940, 180, 910, 780))
    slides["scene_02"] = TEMP_DIR / "scene_02.png"
    img2.save(slides["scene_02"])

    # Scene 3: Data Preparation
    img3, d3 = draw_slide_base("Scene 3: Task 1 — Data Preparation", "IBM Telco Customer Churn Dataset (7,043 Rows × 21 Columns)")
    draw_bullets(
        d3,
        [
            "Verified 0 exact duplicate rows and 0 duplicate customerIDs.",
            "Converted TotalCharges from text to float64.",
            "Imputed 11 blank TotalCharges rows (all tenure = 0) with $0.00.",
            "Prevented data leakage: Stratified 80/20 split BEFORE scaling/encoding.",
            "Training Set: 5,634 rows  |  Testing Set: 1,409 rows (both 26.54% churn).",
            "ColumnTransformer produced 30 clean numerical features.",
        ],
        80, 200, 920, 30,
    )
    paste_fit(img3, VIZ_DIR / "10_numeric_correlation_heatmap.png", (1040, 180, 800, 780))
    slides["scene_03"] = TEMP_DIR / "scene_03.png"
    img3.save(slides["scene_03"])

    # Scene 4: Exploratory Data Analysis
    img4, d4 = draw_slide_base("Scene 4: Task 2 — Exploratory Data Analysis", "Key Churn Drivers Across Contract, Payment, Tenure & Charges")
    paste_fit(img4, VIZ_DIR / "05_churn_by_contract.png", (60, 165, 880, 410))
    paste_fit(img4, VIZ_DIR / "06_churn_by_payment_method.png", (980, 165, 880, 410))
    paste_fit(img4, VIZ_DIR / "04_tenure_distribution_churn.png", (60, 595, 880, 410))
    paste_fit(img4, VIZ_DIR / "07_monthly_total_charges_churn.png", (980, 595, 880, 410))
    slides["scene_04"] = TEMP_DIR / "scene_04.png"
    img4.save(slides["scene_04"])

    # Scene 5: Customer Segmentation
    img5, d5 = draw_slide_base("Scene 5: Task 3 — Customer Segmentation", "K-Means Clustering (k = 4, Silhouette Score = 0.398)")
    draw_bullets(
        d5,
        [
            "Segmented on standardized Tenure, Monthly Charges & Contract Score.",
            "High-Value At-Risk (M2M Premium): 46.89% churn rate ($220,697/mo rev).",
            "Loyal Premium Champions: 9.61% churn rate, 61.2 mo avg tenure.",
            "Explicit High-Value At-Risk Cohort ($70+/mo & Month-to-month): 2,104 customers, 52.80% churn, $96,996.80/mo already lost.",
        ],
        70, 200, 720, 28,
    )
    paste_fit(img5, VIZ_DIR / "13_segment_churn_comparison.png", (820, 175, 1040, 800))
    slides["scene_05"] = TEMP_DIR / "scene_05.png"
    img5.save(slides["scene_05"])

    # Scene 6: Machine Learning & Evaluation
    img6, d6 = draw_slide_base("Scene 6: Tasks 4 & 5 — Machine Learning & Evaluation", "Best Model: XGBoost (Test ROC-AUC: 0.8450 | Recall: 0.8155 | F1: 0.6269 | Acc: 0.7424)")
    paste_fit(img6, VIZ_DIR / "15_roc_curve_comparison.png", (60, 165, 590, 420))
    paste_fit(img6, VIZ_DIR / "14_confusion_matrix.png", (670, 165, 610, 420))
    paste_fit(img6, VIZ_DIR / "16_feature_importance.png", (1300, 165, 570, 420))
    paste_fit(img6, VIZ_DIR / "17_model_comparison_metrics.png", (380, 600, 1160, 415))
    slides["scene_06"] = TEMP_DIR / "scene_06.png"
    img6.save(slides["scene_06"])

    # Scene 8: Business Recommendations
    img8, d8 = draw_slide_base("Scene 8: Task 6 — Business Recommendations", "Targeted Retention Strategies & Assumption-Based Impact")
    draw_bullets(
        d8,
        [
            "P1: Offer 12-month loyalty discounts (10–15%) to High-Value Month-to-month customers.",
            "P1: Incentivize Electronic Check users (45.29% churn) to migrate to Auto-Pay.",
            "P2: Launch 90-day onboarding check-ins for new subscribers (tenure <= 12 mo).",
            "P2: Bundle complimentary 3-month OnlineSecurity & TechSupport with Fiber plans.",
            "Assumption-Based Impact (10%–25% recovery): $150,261 – $354,784/year net savings.",
        ],
        80, 210, 880, 29,
    )
    paste_fit(img8, SCREEN_DIR / "06_business_recommendations.png", (990, 180, 860, 780))
    slides["scene_08"] = TEMP_DIR / "scene_08.png"
    img8.save(slides["scene_08"])

    # Scene 9: Conclusion
    img9, d9 = draw_slide_base("", "", dark_mode=True)
    d9.rectangle([80, 120, 1840, 128], fill=BLUE)
    d9.text((100, 180), "THANK YOU FOR WATCHING", font=get_font(56, True), fill=(147, 197, 253))
    d9.text((100, 270), "Customer Churn Analysis and Prediction", font=get_font(62, True), fill=WHITE)
    d9.text((100, 365), "SaiKet Systems Data Science Internship  |  Ganesh Kailas Jarhad", font=get_font(34, False), fill=(226, 232, 240))
    draw_bullets(
        d9,
        [
            "Skills Applied: Data Preparation, EDA, K-Means Segmentation, XGBoost, Model Evaluation, Streamlit",
            "GitHub: github.com/ganeshkjarhad-design/saiket-customer-churn-analysis",
            "Thank you to SaiKet Systems for this learning opportunity!",
        ],
        100, 480, 1700, 32, color=WHITE,
    )
    slides["scene_09"] = TEMP_DIR / "scene_09.png"
    img9.save(slides["scene_09"])

    return slides


def record_streamlit_scene(target_duration: float) -> Path:
    """Record a genuine 1920x1080 screen recording of the running Streamlit dashboard."""
    rec_dir = TEMP_DIR / "pw_rec"
    rec_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            str(VENV_PYTHON), "-m", "streamlit", "run",
            str(PROJECT_ROOT / "dashboard" / "app.py"),
            "--server.port", "8502", "--server.headless", "true", "--browser.gatherUsageStats", "false",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        start = time.time()
        while time.time() - start < 35:
            try:
                with urllib.request.urlopen("http://localhost:8502", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.7)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, channel="msedge")
            context = browser.new_context(
                viewport={"width": WIDTH, "height": HEIGHT},
                record_video_dir=str(rec_dir),
                record_video_size={"width": WIDTH, "height": HEIGHT},
            )
            page = context.new_page()
            page.goto("http://localhost:8502", wait_until="networkidle")
            page.wait_for_timeout(4500)

            nav_labels = [
                "2. Churn Analysis (EDA)",
                "3. Customer Segmentation",
                "4. Model Comparison & Evaluation",
                "5. Live Churn Prediction",
                "6. Business Recommendations",
            ]
            for lbl in nav_labels:
                page.get_by_text(lbl, exact=True).click()
                page.wait_for_timeout(4200)
                if lbl == "5. Live Churn Prediction":
                    page.get_by_role("button", name="Predict Customer Churn Risk").click()
                    page.wait_for_timeout(4000)

            # Pad remaining time if needed
            elapsed = time.time() - start
            if elapsed < target_duration:
                page.wait_for_timeout(int((target_duration - elapsed) * 1000))

            video_path = Path(page.video.path())
            context.close()
            browser.close()
        return video_path
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


def generate_ambient_pad(duration_sec: float, out_wav: Path) -> None:
    """Generate a soft, original ambient chord pad WAV at low volume (-28 dB)."""
    sr = 44100
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    # Gentle warm Cmaj9 pad (C3, G3, B3, D4, E4)
    freqs = [130.81, 196.00, 246.94, 293.66, 329.63]
    wave_sig = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
    # Slow breathing LFO
    lfo = 0.65 + 0.35 * np.sin(2 * np.pi * 0.12 * t)
    wave_sig = wave_sig * lfo * 0.035  # Very soft background level
    # Fade in/out 2s
    fade_samples = min(sr * 2, len(t) // 4)
    wave_sig[:fade_samples] *= np.linspace(0, 1, fade_samples)
    wave_sig[-fade_samples:] *= np.linspace(1, 0, fade_samples)
    pcm = np.int16(np.clip(wave_sig, -1, 1) * 32767)
    with wave.open(str(out_wav), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


async def synthesize_scenes(scenes: list[dict]) -> None:
    voices_to_try = ["en-IN-PrabhatNeural", "en-IN-NeerjaNeural", "en-US-AndrewNeural"]
    for sc in scenes:
        mp3_path = TEMP_DIR / f"{sc['id']}.mp3"
        if mp3_path.exists() and mp3_path.stat().st_size > 1000:
            sc["audio_path"] = mp3_path
            sc["duration"] = get_audio_duration(mp3_path) + 0.6
            continue
        saved = False
        for v in voices_to_try:
            for attempt in range(2):
                try:
                    comm = edge_tts.Communicate(sc["narration"], v)
                    await comm.save(str(mp3_path))
                    if mp3_path.exists() and mp3_path.stat().st_size > 1000:
                        saved = True
                        break
                except Exception as exc:
                    print(f"TTS retry ({v}, attempt {attempt+1}) for {sc['id']}: {exc}")
                    await asyncio.sleep(1.5)
            if saved:
                break
        if not saved:
            # Offline Windows 11 SAPI5 fallback -> WAV -> MP3
            wav_tmp = TEMP_DIR / f"{sc['id']}_sapi.wav"
            safe_txt = sc["narration"].replace("'", "''")
            ps_cmd = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.SetOutputToWaveFile('{wav_tmp}'); "
                f"$s.Speak('{safe_txt}'); $s.Dispose()"
            )
            subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True)
            subprocess.run([FFMPEG_EXE, "-y", "-i", str(wav_tmp), "-c:a", "libmp3lame", "-b:a", "192k", str(mp3_path)], check=True, capture_output=True)
        sc["audio_path"] = mp3_path
        sc["duration"] = get_audio_duration(mp3_path) + 0.6
        await asyncio.sleep(0.8)


def main():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    with open(PROJECT_ROOT / "models" / "best_model_info.json", "r", encoding="utf-8") as f:
        best_info = json.load(f)
    assert best_info["best_model_name"] == "XGBoost"
    assert abs(best_info["roc_auc"] - 0.8450) < 1e-4

    scenes = [
        {
            "id": "scene_01",
            "title": "Introduction",
            "narration": "Hello everyone. My name is Ganesh Kailas Jarhad. I am a Data Science Intern at SaiKet Systems. In this project, I worked on Customer Churn Analysis and Prediction. The main objective is to understand customer behaviour and identify customers who are likely to leave a service.",
        },
        {
            "id": "scene_02",
            "title": "Problem Statement",
            "narration": "Customer churn refers to the percentage of subscribers who discontinue their service within a given period. In our telecommunications dataset of 7,043 customers, 26.54 percent—or 1,869 customers—churned, representing 139,130 dollars in lost monthly recurring revenue. Because acquiring new customers is far more expensive than retaining existing ones, businesses need early warning systems to identify at-risk accounts before they leave.",
        },
        {
            "id": "scene_03",
            "title": "Data Preparation",
            "narration": "In Task 1, we loaded the real IBM Telco Customer Churn dataset with 7,043 rows and 21 attributes. We verified zero duplicate records, converted TotalCharges from text to numeric, and imputed 11 blank entries—all belonging to zero-tenure customers—with zero dollars. To prevent data leakage, we performed a stratified 80/20 train-test split before fitting StandardScaler and OneHotEncoder inside a scikit-learn ColumnTransformer, creating 30 clean modeling features.",
        },
        {
            "id": "scene_04",
            "title": "Exploratory Data Analysis",
            "narration": "In Task 2, exploratory analysis uncovered clear churn drivers. While gender shows almost no difference, contract type and payment method are decisive. Month-to-month contracts churn at 42.71 percent compared to 11.27 percent for one-year and just 2.83 percent for two-year contracts. Electronic check payers churn at 45.29 percent, and churned customers average 17.98 months of tenure versus 37.57 months for retained customers, while paying higher average monthly charges.",
        },
        {
            "id": "scene_05",
            "title": "Customer Segmentation",
            "narration": "In Task 3, we applied K-Means clustering with k equals 4 on standardized tenure, monthly charges, and contract commitment, achieving a silhouette score of 0.398. This segmented customers into four behavioral groups. Isolating high-value month-to-month subscribers paying 70 dollars or more per month revealed 2,104 high-value at-risk customers with a 52.80 percent churn rate, accounting for 96,996.80 dollars in monthly revenue loss.",
        },
        {
            "id": "scene_06",
            "title": "Machine Learning & Evaluation",
            "narration": "In Tasks 4 and 5, we trained and tuned Logistic Regression, Decision Tree, Random Forest, and XGBoost using 5-fold stratified GridSearchCV with balanced class weights. XGBoost achieved the best performance with an ROC-AUC of 0.8450, Recall of 0.8155, F1-score of 0.6269, and Accuracy of 0.7424, catching 305 of 374 churners in the test set. Permutation importance confirmed tenure, two-year contracts, fiber optic service, and electronic check payments as top predictors.",
        },
        {
            "id": "scene_07",
            "title": "Streamlit Dashboard",
            "narration": "To bring these insights to decision-makers, I built an interactive Streamlit dashboard. It features six navigation sections, global filters for contract, internet service, and payment method, real-time KPI cards, interactive Plotly charts, and a Live Churn Prediction tab. Submitting a high-risk customer profile—such as a 6-month fiber optic month-to-month subscriber paying 85 dollars via electronic check—returns an immediate 82.58 percent churn risk score with targeted retention guidance.",
        },
        {
            "id": "scene_08",
            "title": "Business Recommendations",
            "narration": "In Task 6, we translated our findings into actionable business recommendations. Priority actions include offering 12-month loyalty discounts to high-value month-to-month customers, incentivizing electronic check users to switch to auto-pay, launching structured 90-day onboarding check-ins, and bundling tech support with fiber plans. Under explicit assumption-based scenarios of 10 to 25 percent churn recovery, projected net annual savings range from 150,261 to 354,784 dollars.",
        },
        {
            "id": "scene_09",
            "title": "Conclusion",
            "narration": "Through this project, I gained practical experience in data preparation, exploratory data analysis, customer segmentation, machine learning, model evaluation, and dashboard development. Thank you to SaiKet Systems for providing this learning opportunity. Thank you for watching.",
        },
    ]

    print("1/5 Synthesizing AI English voice-over...")
    asyncio.run(synthesize_scenes(scenes))

    print("2/5 Rendering 1080p presentation slides & thumbnail...")
    slides = build_slides()

    print("3/5 Recording live Streamlit dashboard (Scene 7)...")
    raw_webm = record_streamlit_scene(scenes[6]["duration"])

    # Concatenate full narration MP3 and build SRT subtitles
    print("4/5 Building narration_audio.mp3, subtitles.srt, narration.txt, video_script.md, storyboard.md...")
    concat_audio_list = TEMP_DIR / "audio_concat.txt"
    concat_audio_list.write_text(
        "\n".join(f"file '{sc['audio_path'].as_posix()}'" for sc in scenes),
        encoding="utf-8",
    )
    full_mp3 = VIDEO_DIR / "narration_audio.mp3"
    subprocess.run(
        [FFMPEG_EXE, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_audio_list), "-c:a", "libmp3lame", "-b:a", "192k", str(full_mp3)],
        check=True,
        capture_output=True,
    )

    srt_lines = []
    cur_t = 0.0
    for idx, sc in enumerate(scenes, start=1):
        start_t = cur_t
        end_t = cur_t + sc["duration"]
        srt_lines.append(f"{idx}\n{fmt_srt_time(start_t)} --> {fmt_srt_time(end_t)}\n{sc['narration']}\n")
        cur_t = end_t
    total_dur = cur_t
    (VIDEO_DIR / "subtitles.srt").write_text("\n".join(srt_lines), encoding="utf-8")
    (VIDEO_DIR / "narration.txt").write_text("\n\n".join(sc["narration"] for sc in scenes), encoding="utf-8")

    script_md = ["# Video Script: Customer Churn Analysis and Prediction", f"**Total Duration:** {total_dur/60:.2f} minutes\n"]
    story_md = ["# Scene-by-Scene Storyboard", "", "| Scene | Title | Duration (s) | Visual Source |", "|---|---|---:|---|"]
    for idx, sc in enumerate(scenes, start=1):
        script_md.append(f"## Scene {idx}: {sc['title']} ({sc['duration']:.1f}s)\n{sc['narration']}\n")
        vis = "Live Streamlit Screen Recording" if sc["id"] == "scene_07" else f"1080p Slide ({sc['id']}.png)"
        story_md.append(f"| {idx} | {sc['title']} | {sc['duration']:.1f} | {vis} |")
    (VIDEO_DIR / "video_script.md").write_text("\n".join(script_md), encoding="utf-8")
    (VIDEO_DIR / "storyboard.md").write_text("\n".join(story_md), encoding="utf-8")

    # Render each scene video segment (1920x1080, 30fps, fade in/out)
    print("5/5 Assembling 1920x1080 MP4 with background music and subtitles...")
    seg_videos = []
    for sc in scenes:
        dur = sc["duration"]
        out_seg = TEMP_DIR / f"{sc['id']}.mp4"
        if sc["id"] == "scene_07":
            subprocess.run(
                [
                    FFMPEG_EXE, "-y",
                    "-i", str(raw_webm),
                    "-i", str(sc["audio_path"]),
                    "-filter_complex",
                    f"[0:v]scale=1920:1080,fps=30,setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration=30,trim=0:{dur:.2f},fade=t=in:st=0:d=0.4,fade=t=out:st={max(0,dur-0.4):.2f}:d=0.4[v]",
                    "-map", "[v]", "-map", "1:a",
                    "-t", f"{dur:.2f}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                    str(out_seg),
                ],
                check=True,
                capture_output=True,
            )
        else:
            img_path = slides[sc["id"]]
            subprocess.run(
                [
                    FFMPEG_EXE, "-y",
                    "-loop", "1", "-t", f"{dur:.2f}", "-i", str(img_path),
                    "-i", str(sc["audio_path"]),
                    "-filter_complex",
                    f"[0:v]scale=1920:1080,fps=30,fade=t=in:st=0:d=0.4,fade=t=out:st={max(0,dur-0.4):.2f}:d=0.4[v]",
                    "-map", "[v]", "-map", "1:a",
                    "-t", f"{dur:.2f}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                    str(out_seg),
                ],
                check=True,
                capture_output=True,
            )
        seg_videos.append(out_seg)

    concat_vid_list = TEMP_DIR / "vid_concat.txt"
    concat_vid_list.write_text("\n".join(f"file '{p.as_posix()}'" for p in seg_videos), encoding="utf-8")
    raw_joined = TEMP_DIR / "joined_no_bg.mp4"
    subprocess.run(
        [FFMPEG_EXE, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_vid_list), "-c", "copy", str(raw_joined)],
        check=True,
        capture_output=True,
    )

    bg_wav = TEMP_DIR / "ambient_pad.wav"
    generate_ambient_pad(total_dur + 1.0, bg_wav)

    final_mp4 = VIDEO_DIR / "Customer_Churn_Demonstration.mp4"
    # Mix voice + soft ambient pad + burn SRT subtitles cleanly
    srt_escaped = str(VIDEO_DIR / "subtitles.srt").replace("\\", "/").replace(":", "\\:")
    subprocess.run(
        [
            FFMPEG_EXE, "-y",
            "-i", str(raw_joined),
            "-i", str(bg_wav),
            "-filter_complex",
            f"[0:v]subtitles='{srt_escaped}':force_style='FontName=Arial,FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H80000000,BorderStyle=3,Outline=1,MarginV=36'[v];"
            "[0:a][1:a]amix=inputs=2:duration=first:dropout_transition=2[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            str(final_mp4),
        ],
        check=True,
        capture_output=True,
    )
    print(f"Video generated successfully: {final_mp4} (Duration: {total_dur/60:.2f} min)")


if __name__ == "__main__":
    main()
