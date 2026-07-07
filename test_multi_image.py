"""
FULL AUTOMATION (PREMIUM): Playwright captures Windy screenshots using your
logged-in Premium account, then sends them all together to Gemini for
streaming 15-minute-block solar generation analysis.

Setup:
1. pip install -r requirements.txt
2. playwright install chromium
3. Create a ".env" file in this same folder (copy .env.example and rename
   it to .env) and paste your real Gemini API key into it:
       GEMINI_API_KEY=your_real_key_here
   NEVER commit the .env file to GitHub -- it is already in .gitignore.
4. Update PLANT_NAME / PLANT_LAT / PLANT_LON below with your actual
   plant details

ON EC2 / OTHER CLOUD VMs ONLY:
    AWS EC2 (and some other cloud VMs) expose the same internal metadata
    address (169.254.169.254) that Google Cloud VMs use. This can trick
    Google's auth library into thinking it's running on GCP and trying to
    use the wrong credential type, causing a
    "401 ACCESS_TOKEN_TYPE_UNSUPPORTED" error even with a correct API key.
    Fix: run this once before starting the script (and add it to ~/.bashrc
    so it persists):
        export NO_GCE_CHECK=True
    This script also explicitly passes vertexai=False to the Gemini client
    below, which avoids the same problem at the code level.

FIRST RUN ONLY:
    A visible browser window will open. Log in to your Windy PREMIUM
    account there, then come back to the terminal and press Enter.
    Your session is saved to windy_login.json -- every run after this
    is fully automatic (headless) and uses your premium access
    (real precipitation radar, high-res models, etc.)
    NOTE: windy_login.json is also in .gitignore -- never commit it.

Run:
    python test_multi_image.py
"""

import os
import time
import datetime
from pathlib import Path

from dotenv import load_dotenv
from playwright.sync_api import sync_playwright
from google import genai
from PIL import Image

# Load variables from the local .env file into the environment
load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise SystemExit(
        "GEMINI_API_KEY not found. Create a .env file in this folder "
        "(copy .env.example -> .env) and paste your real Gemini API key "
        "into it, e.g.:\n  GEMINI_API_KEY=your_real_key_here"
    )

PLANT_NAME = "BHUPALPALLY"
PLANT_LAT = 18.447931
PLANT_LON = 79.877263

# Calibrated so the screenshot covers ~100km x 100km around the plant
ZOOM_LEVEL = 11

# Wide enough that the bottom hourly-forecast panel never gets cropped
VIEWPORT_WIDTH = 1600
VIEWPORT_HEIGHT = 1000

LAYERS = {
    "satellite": "Satellite cloud imagery -- cloud position, density, and movement around the plant",
    "radar": "PREMIUM real-time precipitation radar nowcast -- most accurate for short-term rain timing",
    "wind": "Wind speed, direction, and gusts",
}

STORAGE_STATE_PATH = Path("windy_login.json")
SCREENSHOT_DIR = Path("windy_screenshots") / f"{PLANT_LAT}_{PLANT_LON}"
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)


def ensure_login():
    """First run only: opens a VISIBLE browser so you can log in to your
    Windy Premium account. Saves the session so future runs are headless
    and still use your premium access."""
    if STORAGE_STATE_PATH.exists():
        return

    print("No saved login found.")
    print("A browser window will open -- please log in to your Windy")
    print("PREMIUM account there, then come back here and press Enter.")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context()
        page = context.new_page()
        page.goto("https://www.windy.com/", wait_until="domcontentloaded", timeout=60000)
        input("Press Enter here once you are logged in on the browser window... ")
        context.storage_state(path=str(STORAGE_STATE_PATH))
        browser.close()

    print("Login saved to windy_login.json. Future runs will be automatic.\n")


def dismiss_popups(page):
    """Tries to close any cookie-consent / install-app / promo popups that
    Windy sometimes shows, since these can sit on top of the map/panel in
    the screenshot."""
    possible_texts = ["Accept", "I agree", "Got it", "Agree", "Close", "OK", "Allow all"]
    for text in possible_texts:
        try:
            btn = page.get_by_text(text, exact=False).first
            if btn.is_visible(timeout=1000):
                btn.click(timeout=1000)
                page.wait_for_timeout(500)
        except Exception:
            pass

    try:
        page.keyboard.press("Escape")
    except Exception:
        pass


def capture_all_layers() -> dict:
    """
    Opens Windy.com for each layer in LAYERS (using the saved premium
    session). Putting lat/lon in the URL PATH (not just the query string)
    makes Windy treat it as a searched/picked location -- the same as
    manually typing coordinates into the search box -- which auto-opens
    the bottom wide hourly-forecast panel. No manual click is needed.
    Returns a dict of {filepath: description}.
    """
    captured = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            storage_state=str(STORAGE_STATE_PATH),
            viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
        )
        page = context.new_page()

        for overlay, description in LAYERS.items():
            url = (
                f"https://www.windy.com/{PLANT_LAT}/{PLANT_LON}"
                f"?{overlay},{PLANT_LAT},{PLANT_LON},{ZOOM_LEVEL},p:cities"
            )
            print(f"Opening layer '{overlay}' -> {url}")

            page.goto(url, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(6000)  # let map tiles fully render

            dismiss_popups(page)
            page.wait_for_timeout(2000)  # let bottom forecast panel finish animating in

            out_path = SCREENSHOT_DIR / f"{overlay}.png"
            page.screenshot(path=str(out_path))
            captured[str(out_path)] = description
            print(f"  [OK] Saved {out_path}")

        # ---- Meteogram: numeric hourly forecast for the same location ----
        try:
            print("Opening Meteogram...")
            meteo_url = f"https://www.windy.com/-Meteogram-menuMeteogram?menuMeteogram,{PLANT_LAT},{PLANT_LON}"
            page.goto(meteo_url, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(6000)
            dismiss_popups(page)

            meteo_path = SCREENSHOT_DIR / "meteogram.png"
            page.screenshot(path=str(meteo_path))
            captured[str(meteo_path)] = (
                "Numeric hourly forecast -- temperature, rain (mm), "
                "wind (kt), wind gusts (kt)"
            )
            print(f"  [OK] Saved {meteo_path}")
        except Exception as e:
            print(f"  [WARN] Could not capture meteogram: {e}")

        browser.close()

    return captured


def analyze_with_gemini(image_map: dict):
    # vertexai=False forces the SDK to use the plain Gemini API-key flow
    # instead of trying Vertex AI / service-account auth. This avoids the
    # "401 ACCESS_TOKEN_TYPE_UNSUPPORTED" error that can happen on cloud
    # VMs (like AWS EC2) where an internal metadata address confuses the
    # auth library into thinking it's running on Google Cloud.
    client = genai.Client(api_key=GEMINI_API_KEY, vertexai=False)

    print("\nLoading captured images...")
    loaded_images = []
    for filepath, description in image_map.items():
        img = Image.open(filepath)
        loaded_images.append(img)
        print(f"  - Loaded {filepath} ({description})")

    image_list_text = "\n".join(
        f"{i + 1}. {Path(filepath).name} -> shows: {description}"
        for i, (filepath, description) in enumerate(image_map.items())
    )

    current_datetime = datetime.datetime.now().strftime("%B %d, %Y at %I:%M %p")

    prompt = f"""
You are an expert meteorologist and solar power scheduling engineer.

IMPORTANT: These screenshots were captured on {current_datetime}. Use this
exact date and time as your reference point -- do NOT read or guess the
date/time from the image, and do not use any other year. Begin your
answer by clearly stating this reference date/time, so it is obvious
what "now" refers to.

You are looking at {len(image_map)} screenshots, all covering the SAME
~100km x 100km area centered exactly on this solar power plant:

Plant name: {PLANT_NAME}
Coordinates: {PLANT_LAT}, {PLANT_LON}

Each screenshot shows a different weather layer, provided in this order:

{image_list_text}

The satellite and radar images show cloud/precipitation over this ~100km
region -- use them to judge whether systems are approaching, receding, or
passing beside the plant, and estimate their direction and rough speed.

The radar layer is a PREMIUM real-time precipitation nowcast (not a model
estimate) -- treat its rain signal as the most trustworthy for short-term
timing.

Each screenshot also includes Windy's bottom hourly-forecast panel
(temperature, rain mm, wind kt, wind gusts kt, wind direction arrows) --
read exact numbers directly from this panel wherever visible. The
meteogram gives the same numeric values in a cleaner chart form.

CRITICAL -- USE EXACT NUMBERS, NOT VAGUE WORDS: Every point below must be
backed by actual numeric values read directly from the screenshots. Do not
use vague qualitative words like "light", "moderate", or "heavy" on their
own -- always attach the specific number, for example:
  - "Temperature: 29 degC currently, forecast 28 degC in the next block"
  - "Rain: 0.6 mm in this block, rising to 2.5 mm in a later block"
  - "Wind: 10 kt (about 18 km/h), gusting up to 19 kt (about 35 km/h)"
If a specific number is genuinely not visible, say "not visible in
screenshot" rather than guessing.

TASK: Break the next 2 hours into 8 blocks of 15 minutes each, starting
from the reference time above. For EACH of the 8 blocks give:
- Expected cloud cover / whether a cloud or rain system reaches the plant
  in that block
- Rain (mm) if visible/inferable, else "not visible"
- Wind speed (kt/km-h) and gusts (kt/km-h)
- Risk level for solar generation: Normal / Reduced / High Risk
- One-line reason using actual numbers seen in the screenshots

After the 8 blocks, give:
- A one-line overall recommendation for the plant operator for this
  2-hour window
- A confidence level (High / Medium / Low) based on how clearly cloud
  and radar movement was visible

Answer in clear, organized bullet points, block by block. Do not extend
the analysis beyond the next 2 hours.
"""

    print("\nRequesting streaming analysis from Gemini...\n")
    print("=" * 60)
    print(f"GEMINI 15-MIN BLOCK ANALYSIS -- {PLANT_NAME}:")
    print("=" * 60)

    full_response_text = ""
    for chunk in client.models.generate_content_stream(
        model="gemini-2.5-flash",
        contents=[prompt] + loaded_images,
    ):
        if chunk.text:
            print(chunk.text, end="", flush=True)
            full_response_text += chunk.text

    print("\n")

    REPORTS_DIR = Path("weather_reports") / f"{PLANT_LAT}_{PLANT_LON}"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")
    report_path = REPORTS_DIR / f"report_{timestamp}.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(full_response_text)
    print(f"Saved to: {report_path.resolve()}")


RUN_INTERVAL_SECONDS = 30 * 60


def run_once():
    """Captures screenshots and runs the Gemini analysis a single time."""
    print("Step 1: Capturing screenshots (satellite + premium radar + wind + meteogram)...\n")
    image_map = capture_all_layers()

    print("\nStep 2: Sending screenshots to Gemini for 15-min block analysis...")
    analyze_with_gemini(image_map)


def main():
    ensure_login()

    run_count = 0

    while True:
        run_count += 1
        start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print("\n" + "#" * 60)
        print(f"# RUN {run_count} -- started at {start_time}")
        print("#" * 60)

        try:
            run_once()
        except Exception as e:
            print(f"\n[ERROR] Run {run_count} failed: {e}")

        next_run_time = (
            datetime.datetime.now() + datetime.timedelta(seconds=RUN_INTERVAL_SECONDS)
        ).strftime("%Y-%m-%d %H:%M:%S")
        print(f"\nWaiting {RUN_INTERVAL_SECONDS // 60} minutes... next run at approximately {next_run_time}")
        print("(Press Ctrl+C to stop the script.)")
        time.sleep(RUN_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()