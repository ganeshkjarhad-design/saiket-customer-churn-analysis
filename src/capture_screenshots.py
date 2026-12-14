"""
Test Streamlit Dashboard locally and capture genuine screenshots using Playwright.
"""

import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"


def wait_for_server(url: str, timeout: int = 30) -> None:
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.8)
    raise RuntimeError(f"Streamlit server did not respond at {url} within {timeout}s")


def main() -> None:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            str(VENV_PYTHON),
            "-m",
            "streamlit",
            "run",
            str(PROJECT_ROOT / "dashboard" / "app.py"),
            "--server.port",
            "8501",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    try:
        url = "http://localhost:8501"
        wait_for_server(url, timeout=35)
        print("Streamlit server is up at", url)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, channel="msedge")
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(url, wait_until="networkidle")
            page.wait_for_timeout(3500)

            pages = [
                ("01_overview_demographics.png", "1. Overview & Demographics"),
                ("02_churn_analysis_eda.png", "2. Churn Analysis (EDA)"),
                ("03_customer_segmentation.png", "3. Customer Segmentation"),
                ("04_model_comparison_evaluation.png", "4. Model Comparison & Evaluation"),
                ("05_live_churn_prediction.png", "5. Live Churn Prediction"),
                ("06_business_recommendations.png", "6. Business Recommendations"),
            ]

            for filename, label in pages:
                if label != "1. Overview & Demographics":
                    page.get_by_text(label, exact=True).click()
                    page.wait_for_timeout(2500)
                if label == "5. Live Churn Prediction":
                    page.get_by_role("button", name="Predict Customer Churn Risk").click()
                    page.wait_for_timeout(2500)
                out_path = SCREENSHOTS_DIR / filename
                page.screenshot(path=str(out_path), full_page=True)
                print(f"Captured {out_path.name}")

            browser.close()
    except Exception as exc:
        proc.terminate()
        out, _ = proc.communicate(timeout=5)
        print("Streamlit output:\n", out.decode("utf-8", errors="replace"))
        raise exc
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
        print("Streamlit server stopped cleanly.")


if __name__ == "__main__":
    main()
