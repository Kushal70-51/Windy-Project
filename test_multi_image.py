"""
FULL AUTOMATION (PREMIUM): Playwright captures Windy screenshots using your
logged-in Premium account, records a short animated video of the cloud
movement, then sends the screenshots to Gemini for streaming
15-minute-block solar generation analysis.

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

PLANT_NAME = "SIRMOUR"
PLANT_LAT = 24.56253056
PLANT_LON = 75.09140278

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

# ---- Animation video settings ----
# Records a short video of the animated Clouds layer (cloud movement over
# time), instead of just a static screenshot -- useful for visually
# demonstrating which direction weather systems are moving, e.g. in a
# demo or presentation.
RECORD_ANIMATION_VIDEO = True
ANIMATION_LAYER = "satellite"
ANIMATION_RECORD_SECONDS = 12
VIDEO_DIR = Path("windy_videos")

STORAGE_STATE_PATH = Path("windy_login.json")
SCREENSHOT_DIR = Path("windy_screenshots") / f"{PLANT_LAT}_{PLANT_LON}"
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_DIR.mkdir(parents=True, exist_ok=True)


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


def dismiss_timeline_overlay(page):
    """Some layers (e.g. satellite / radar nowcast) show a white info box
    on top of the timeline -- things like '6:43 PM - 5h ago', '24h ago /
    6h ago / 1h ago / Next 1h', 'Overlay with radar', 'Blue / Visible /
    Infra', 'More options...'. This box can sit on top of (or hide) the
    play button, so it needs to be dismissed first. Since the exact class
    name can vary by layer, this tries several likely selectors in order
    and moves on quietly if none match (nothing to close = fine)."""
    candidates = [
        "div.closing-x",
        "[aria-label='Close']",
        "[title='Close']",
        "div.timeline-info .close",
        "div.nowcast-info .close",
        "svg[class*='close']",
        "div[class*='closing']",
    ]
    for sel in candidates:
        try:
            el = page.locator(sel).first
            if el.is_visible(timeout=1000):
                el.click(timeout=1000)
                print(f"  Closed overlay using selector: {sel}")
                page.wait_for_timeout(500)
                return True
        except Exception:
            continue
    print("  [INFO] No closable overlay found (may already be closed) -- continuing.")
    return False


def click_play_button(page) -> bool:
    """Tries several likely selectors for the play (>) button, since
    different Windy layers (clouds vs satellite/radar nowcast) use
    different play controls. Confirmed working selector for the Clouds
    layer is 'div.play-pause' -- the others are fallbacks for layers
    (like Satellite) that use a different widget."""
    candidates = [
        "div.play-pause",
        "[title='Play']",
        "[aria-label='Play']",
        "svg[class*='play']",
        "div[class*='play']",
        ".ecmwf-timeline .play",
        "button[class*='play']",
    ]
    for sel in candidates:
        try:
            el = page.locator(sel).first
            if el.is_visible(timeout=1500):
                el.click(timeout=1500)
                print(f"  Clicked play using selector: {sel}")
                return True
        except Exception:
            continue
    print("  [WARN] Could not find any play button automatically -- "
          "the video will still record, but the map may stay static. "
          "Inspect the real play button (right-click -> Inspect) and "
          "add its exact selector to the 'candidates' list above.")
    return False


def click_play_with_forecast(page) -> bool:
    """
    Enables the 'Play with forecast' toggle that sits next to the
    play/pause button on Satellite/Radar nowcast layers (visible in your
    screenshot, to the right of the timeline). Since the exact class name
    isn't confirmed via inspect yet, this tries a few reasonable ways to
    find and click it, in order:
      1. Click directly on the "Play with forecast" text label -- on most
         sites clicking a toggle's label also flips the toggle.
      2. If that doesn't work, look for a toggle/checkbox/switch element
         that sits immediately next to that text and click it directly.
    """
    try:
        label = page.get_by_text("Play with forecast", exact=False).first
        if label.is_visible(timeout=3000):
            label.click(timeout=3000)
            print("  Clicked 'Play with forecast' label to enable it.")
            page.wait_for_timeout(500)
            return True
    except Exception as e:
        print(f"  [DEBUG] Clicking 'Play with forecast' label failed: {e}")

    # Fallback: try clicking a toggle/switch/checkbox element sitting right
    # next to the label (covers the case where the label itself isn't
    # clickable and the actual switch is a separate sibling element).
    fallback_selectors = [
        "xpath=//*[contains(text(),'Play with forecast')]/following-sibling::*[1]",
        "xpath=//*[contains(text(),'Play with forecast')]/parent::*//*[contains(@class,'checkbox')]",
        "xpath=//*[contains(text(),'Play with forecast')]/parent::*//*[contains(@class,'switch')]",
        "xpath=//*[contains(text(),'Play with forecast')]/parent::*//*[contains(@class,'toggle')]",
    ]
    for sel in fallback_selectors:
        try:
            el = page.locator(sel).first
            if el.is_visible(timeout=1500):
                el.click(timeout=1500)
                print(f"  Clicked 'Play with forecast' toggle using fallback selector: {sel}")
                page.wait_for_timeout(500)
                return True
        except Exception:
            continue

    print("  [WARN] Could not enable 'Play with forecast' automatically -- "
          "inspect the actual toggle element (right-click -> Inspect) next "
          "to that text and add its exact selector to click_play_with_forecast().")
    return False


def click_plant_marker(page):

    """
    Clicks the center of the map viewport once, so Windy drops a pin/
    pointer marker exactly on the plant's coordinates. Since the page URL
    already centers the map on (PLANT_LAT, PLANT_LON), the center of the
    viewport IS the plant's location -- so a plain center-click places
    the marker there without needing to search/type coordinates again.
    """
    try:
        center_x = VIEWPORT_WIDTH // 2
        center_y = VIEWPORT_HEIGHT // 2
        page.mouse.click(center_x, center_y)
        print(f"  Clicked map center ({center_x}, {center_y}) to drop a pointer on the plant location.")
        page.wait_for_timeout(1000)  # let the marker/pin render
    except Exception as e:
        print(f"  [WARN] Could not click map to place pointer: {e}")


def record_cloud_animation() -> Path | None:
    """
    Records a short video of the animated Clouds layer (time-lapse cloud
    movement) around the plant, using Playwright's built-in video
    recording. Returns the path to the saved video, or None if recording
    failed.

    This uses a SEPARATE browser context from capture_all_layers() because
    Playwright only starts recording once a context is created with
    record_video_dir set, and only finalizes/saves the file once that
    context is closed.
    """
    if not RECORD_ANIMATION_VIDEO:
        return None

    print(f"\nRecording {ANIMATION_RECORD_SECONDS}s of the '{ANIMATION_LAYER}' animation...")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            storage_state=str(STORAGE_STATE_PATH),
            viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
            record_video_dir=str(VIDEO_DIR),
            record_video_size={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
        )
        page = context.new_page()

        # IMPORTANT: some layers (e.g. Satellite, Radar) only get a real
        # animated timeline + play button on Windy's DEDICATED nowcast
        # page (URL pattern "/-<Layer>-<layer>?..."). The generic
        # "/{lat}/{lon}?{layer},..." URL used for screenshots instead opens
        # the normal static forecast page for that layer, which has no
        # play button at all -- that was why the recording stayed static.
        DEDICATED_NOWCAST_URLS = {
            "satellite": "https://www.windy.com/-Satellite-satellite?satellite,{lat},{lon},{zoom},p:cities",
            "radar": "https://www.windy.com/-Radar-radar?radar,{lat},{lon},{zoom},p:cities",
        }

        if ANIMATION_LAYER in DEDICATED_NOWCAST_URLS:
            url = DEDICATED_NOWCAST_URLS[ANIMATION_LAYER].format(
                lat=PLANT_LAT, lon=PLANT_LON, zoom=ZOOM_LEVEL
            )
        else:
            url = (
                f"https://www.windy.com/{PLANT_LAT}/{PLANT_LON}"
                f"?{ANIMATION_LAYER},{PLANT_LAT},{PLANT_LON},{ZOOM_LEVEL},p:cities"
            )
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(5000)  # let the map tiles render first
        dismiss_popups(page)
        page.wait_for_timeout(1000)

        # Step 1: close any overlay/info box (e.g. the white timeline info
        # box that Satellite/Radar layers show) that may be sitting on top
        # of, or hiding, the play button.
        dismiss_timeline_overlay(page)

        # Step 2: click the play button to start the time-lapse animation.
        click_play_button(page)

        # Step 2b: also enable "Play with forecast" so the animation
        # continues seamlessly from the nowcast into the forecast frames.
        click_play_with_forecast(page)

        # Step 3: click on the map at the plant's coordinates once, so a

        # pointer/marker is dropped there for the recording.
        click_plant_marker(page)

        # Record for TWICE the target length. The first pass often shows
        # brief "loading" spinners as Windy fetches each frame's tile data
        # for the first time; by the second pass, everything is cached and
        # plays smoothly. We keep the whole thing recorded (simplest and
        # most reliable with Playwright) and just use the clean SECOND
        # half of the saved video -- trim the first ANIMATION_RECORD_SECONDS
        # off the front with any video trimmer (or ffmpeg, see README).
        total_record_seconds = ANIMATION_RECORD_SECONDS * 2
        print(f"  Recording {total_record_seconds}s total -- "
              f"use the LAST {ANIMATION_RECORD_SECONDS}s as the clean clip "
              f"(the first pass may show loading spinners while tiles cache).")
        time.sleep(total_record_seconds)

        video_obj = page.video
        context.close()  # finalizes and writes the video file
        browser.close()

        if video_obj is None:
            return None

        raw_path = Path(video_obj.path())

    # Rename from Playwright's random hash filename to something readable
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    full_path = VIDEO_DIR / f"{PLANT_NAME}_{ANIMATION_LAYER}_{timestamp}_full.webm"
    try:
        raw_path.rename(full_path)
    except Exception:
        full_path = raw_path  # fall back to the original name if rename fails

    print(f"  [OK] Full video saved: {full_path.resolve()}")

    # Trim off the first ANIMATION_RECORD_SECONDS (the "loading" pass) so
    # we're left with a clean clip of just the smooth, cached playback.
    # Requires ffmpeg to be installed and on PATH -- if it isn't, we fall
    # back to using the full (untrimmed) video instead.
    clean_path = VIDEO_DIR / f"{PLANT_NAME}_{ANIMATION_LAYER}_{timestamp}_clean.mp4"
    try:
        import subprocess
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(full_path),
                "-ss", str(ANIMATION_RECORD_SECONDS),
                "-t", str(ANIMATION_RECORD_SECONDS),
                str(clean_path),
            ],
            check=True,
            capture_output=True,
        )
        print(f"  [OK] Clean trimmed clip saved: {clean_path.resolve()}")
        return clean_path
    except Exception as e:
        print(f"  [WARN] Could not trim video with ffmpeg ({e}). "
              f"Falling back to the full untrimmed video.")
        return full_path


def analyze_with_gemini(image_map: dict, video_path: Path | None = None):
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

    # ---- Upload the cloud-movement video, if one was recorded ----
    video_file = None
    video_note = ""
    if video_path is not None and video_path.exists():
        print(f"\nUploading video for analysis: {video_path}")
        video_file = client.files.upload(file=str(video_path))

        # Video files need a moment to finish processing on Google's side
        # before they can be used in a generate_content call.
        while video_file.state.name == "PROCESSING":
            print("  Waiting for video to finish processing...")
            time.sleep(3)
            video_file = client.files.get(name=video_file.name)

        if video_file.state.name == "FAILED":
            print("  [WARN] Video processing failed -- continuing with screenshots only.")
            video_file = None
        else:
            print("  [OK] Video ready for analysis.")
            video_note = (
                f"\nYou are ALSO given a short ~{ANIMATION_RECORD_SECONDS}-second video "
                "showing the animated cloud movement over this same location. Use it to "
                "directly observe the actual direction and approximate speed clouds are "
                "moving, instead of only inferring this from static images."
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
{video_note}

The satellite and radar images show cloud/precipitation over this ~100km
region -- use them (and the video, if provided) to judge whether systems
are approaching, receding, or passing beside the plant, and estimate
their direction and rough speed.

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
  and radar movement was visible (mention if the video improved this
  confidence)

Answer in clear, organized bullet points, block by block. Do not extend
the analysis beyond the next 2 hours.
"""

    print("\nRequesting streaming analysis from Gemini...\n")
    print("=" * 60)
    print(f"GEMINI 15-MIN BLOCK ANALYSIS -- {PLANT_NAME}:")
    print("=" * 60)

    contents = [prompt] + loaded_images
    if video_file is not None:
        contents.append(video_file)

    full_response_text = ""
    for chunk in client.models.generate_content_stream(
        model="gemini-flash-latest",
        contents=contents,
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
    """Captures screenshots, records a cloud-animation video, and runs
    the Gemini analysis (using both) a single time."""
    print("Step 1: Capturing screenshots (satellite + premium radar + wind + meteogram)...\n")
    image_map = capture_all_layers()

    print("\nStep 2: Recording cloud movement animation...")
    video_path = record_cloud_animation()

    print("\nStep 3: Sending screenshots + video to Gemini for 15-min block analysis...")
    analyze_with_gemini(image_map, video_path)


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