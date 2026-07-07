"""
Windy API Exploration for Weather-Based Schedule Updates
----------------------------------------------------------
What this does:
1. Takes solar plant coordinates (lat, lon) as input
2. Opens Windy.com in a browser, applies different weather overlays
   (wind, rain, temp, clouds, humidity) and takes a screenshot of each
3. Sends each screenshot to Google Gemini (vision model) and asks for
   a weather analysis + rough short-term prediction
4. Combines all layer analyses into one schedule-recommendation report

One-time setup:
    1) pip install -r requirements.txt
    2) playwright install chromium
    3) Get a free Gemini API key: https://aistudio.google.com/apikey
    4) Paste your key into GEMINI_API_KEY below
       (or set it as an environment variable GEMINI_API_KEY)

Run:
    python windy_weather_analyzer.py
"""

import os
import time
from pathlib import Path

from playwright.sync_api import sync_playwright
import google.generativeai as genai

# ---------------------------------------------------------------------
# 1. CONFIG -- edit these values
# ---------------------------------------------------------------------

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# Your solar plant's coordinates
PLANT_LAT = 16.7050
PLANT_LON = 74.2433
ZOOM_LEVEL = 8   # higher = more zoomed in

# Windy map overlays to check (these correspond to Windy's URL parameter)
OVERLAYS = {
    "wind": "Check wind speed, direction, and gusts",
    "rain": "Check rainfall / precipitation intensity and its movement direction",
    "temp": "Check temperature distribution",
    "clouds": "Check cloud cover and the direction clouds are moving",
    "rh": "Check relative humidity",
}

OUTPUT_DIR = Path("windy_screenshots")
OUTPUT_DIR.mkdir(exist_ok=True)

genai.configure(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-2.5-flash"   # most generous free-tier model


# ---------------------------------------------------------------------
# 2. CAPTURE A WINDY MAP SCREENSHOT
# ---------------------------------------------------------------------

def capture_windy_screenshot(overlay: str, lat: float, lon: float, zoom: int) -> Path:
    """Opens the Windy.com map and takes a screenshot of the given overlay layer."""
    url = f"https://www.windy.com/?{overlay},{lat},{lon},{zoom}"
    out_path = OUTPUT_DIR / f"{overlay}.png"

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.goto(url, wait_until="networkidle", timeout=60000)

        # Give the map time to fully render -- otherwise the screenshot
        # may be blank or incomplete
        time.sleep(6)

        # Try to dismiss any popup
        try:
            page.keyboard.press("Escape")
        except Exception:
            pass

        page.screenshot(path=str(out_path))
        browser.close()

    print(f"[OK] Screenshot saved: {out_path}")
    return out_path


# ---------------------------------------------------------------------
# 3. ANALYZE A SCREENSHOT WITH GEMINI
# ---------------------------------------------------------------------

def analyze_with_gemini(image_path: Path, overlay: str, focus_hint: str) -> str:
    """Sends the screenshot to Gemini and asks for a weather analysis."""
    model = genai.GenerativeModel(MODEL_NAME)

    uploaded_file = genai.upload_file(str(image_path))

    prompt = f"""
This is a screenshot from the Windy.com weather map with the "{overlay}"
layer applied.
Focus: {focus_hint}

Looking at this image, tell me:
1. What weather pattern is currently visible at this location
2. How it might change over the next few days (rough estimate based on the map)
3. Whether this condition is risky for a solar power plant's operations/
   schedule (e.g. heavy rain, low sunlight/cloud cover, high wind, storm signs)
4. A short recommendation: keep the schedule normal, adjust it, or keep
   an alert/contingency plan ready

Answer in clear bullet points.
"""

    response = model.generate_content([prompt, uploaded_file])
    return response.text


# ---------------------------------------------------------------------
# 4. MAIN -- PROCESS ALL LAYERS AND BUILD THE FINAL REPORT
# ---------------------------------------------------------------------

def main():
    if GEMINI_API_KEY == "":
        raise SystemExit(
            "Please set your Gemini API key first (either edit the script "
            "or set the GEMINI_API_KEY environment variable)."
        )

    all_results = []

    for overlay, hint in OVERLAYS.items():
        print(f"\n--- Processing layer: {overlay} ---")
        screenshot_path = capture_windy_screenshot(overlay, PLANT_LAT, PLANT_LON, ZOOM_LEVEL)
        analysis = analyze_with_gemini(screenshot_path, overlay, hint)
        all_results.append((overlay, analysis))
        print(analysis)

    # Save the combined report to a file
    report_path = Path("weather_schedule_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Weather-Based Schedule Report\n")
        f.write(f"Plant coordinates: {PLANT_LAT}, {PLANT_LON}\n")
        f.write("=" * 60 + "\n\n")
        for overlay, analysis in all_results:
            f.write(f"[{overlay.upper()} LAYER ANALYSIS]\n")
            f.write(analysis + "\n")
            f.write("-" * 60 + "\n\n")

    print(f"\nFull report saved to: {report_path.resolve()}")


if __name__ == "__main__":
    main()
