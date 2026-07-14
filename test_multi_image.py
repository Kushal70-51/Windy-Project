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
import csv
import json
import time
import datetime
from pathlib import Path

from dotenv import load_dotenv
from playwright.sync_api import sync_playwright
from google import genai
from PIL import Image

from video_motion_features import analyze_video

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

# ---- Energy generation prediction settings ----
# Your plant's rated (nameplate) capacity in MW. Used to convert the
# irradiance (W/m^2) read from the solarpower layer into an estimated
# MW output for each 15-minute block.
PLANT_CAPACITY_MW = 5.1

# Performance Ratio -- accounts for real-world losses (panel temperature,
# inverter, wiring, soiling, shading, mismatch etc.) that bring actual
# output below the theoretical STC value. 0.75-0.85 is typical for a
# well-maintained plant. Replace with your plant's actual historical PR
# if you have one, for a more accurate estimate.
PERFORMANCE_RATIO = 0.78

# Calibrated so the screenshot covers ~100km x 100km around the plant
ZOOM_LEVEL = 11

# Wide enough that the bottom hourly-forecast panel never gets cropped
VIEWPORT_WIDTH = 1600
VIEWPORT_HEIGHT = 1000

LAYERS = {
    "satellite": "Satellite cloud imagery -- cloud position, density, and movement around the plant",
    "wind": "Wind speed, direction, and gusts",
    "solarpower": "Solar power / solar irradiance layer -- expected solar radiation intensity reaching the ground around the plant",
    "clouds": "Cloud cover layer -- overall cloud coverage and thickness around the plant",
    "rain": "Rain / precipitation layer -- rainfall intensity and coverage around the plant",
}

# ---- Animation video settings ----
# Records a short video of the animated Clouds layer (cloud movement over
# time), instead of just a static screenshot -- useful for visually
# demonstrating which direction weather systems are moving, e.g. in a
# demo or presentation.
RECORD_ANIMATION_VIDEO = True
ANIMATION_LAYER = "satellite"
ANIMATION_RECORD_SECONDS = 20
VIDEO_DIR = Path("windy_videos")

STORAGE_STATE_PATH = Path("windy_login.json")
SCREENSHOT_DIR = Path("windy_screenshots") / f"{PLANT_LAT}_{PLANT_LON}"
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_DIR.mkdir(parents=True, exist_ok=True)


def get_block_times(start_dt, num_blocks=8, block_minutes=15):
    """
    Returns a list of `num_blocks` datetimes, each `block_minutes` apart,
    starting from the NEXT 15-minute boundary AT OR AFTER `start_dt` --
    so every predicted block is strictly the present moment or later,
    never a past block. e.g. if start_dt is 15:37, the first block
    returned is 15:45 (not 15:30).
    """
    remainder = start_dt.minute % block_minutes
    if remainder == 0 and start_dt.second == 0 and start_dt.microsecond == 0:
        base = start_dt.replace(second=0, microsecond=0)
    else:
        minutes_to_add = block_minutes - remainder
        base = (start_dt + datetime.timedelta(minutes=minutes_to_add)).replace(second=0, microsecond=0)
    return [base + datetime.timedelta(minutes=block_minutes * i) for i in range(num_blocks)]


def block_number_for_time(dt):
    """
    Matches the 1-96 block numbering used for 15-minute blocks across a
    day (Block 1 = 00:00, Block 2 = 00:15, ... Block 96 = 23:45).
    """
    return dt.hour * 4 + (dt.minute // 15) + 1


def compute_generation_mw(irradiance_w_m2):
    """
    Converts an irradiance reading (W/m^2) into an estimated plant output
    in MW:
        Generation (MW) = Capacity (MW) x (Irradiance / 1000) x PR
    Returns None if irradiance is missing/unparseable, so the CSV can
    record "not visible" for that block instead of a wrong number.
    """
    if irradiance_w_m2 is None:
        return None
    try:
        irradiance_w_m2 = float(irradiance_w_m2)
    except (TypeError, ValueError):
        return None

    generation = PLANT_CAPACITY_MW * (irradiance_w_m2 / 1000.0) * PERFORMANCE_RATIO
    generation = max(0.0, min(PLANT_CAPACITY_MW, generation))
    return round(generation, 3)


def is_transient_gemini_error(e) -> bool:
    """
    Checks if a Gemini API exception looks like a temporary/overload issue
    (503 UNAVAILABLE, 429 rate limit, 500 internal) that is worth retrying,
    as opposed to a real problem (bad API key, invalid request, etc.).
    """
    msg = str(e)
    transient_markers = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "500", "INTERNAL")
    return any(marker in msg for marker in transient_markers)


def write_generation_csv(rows):
    """
    Writes rows into a single persistent CSV file, using UPDATE-OR-APPEND
    logic keyed on the "Time" column:
      - If a row for that exact time already exists in the file, its
        Predicted Generation values are UPDATED (overwritten) with the
        latest prediction -- since later runs, made closer to that time,
        are more accurate.
      - If that time isn't in the file yet, a new row is APPENDED.
    The file is always kept sorted chronologically by time. Columns:
    Block, Time, Predicted Generation (MW), Predicted Generation (kW).

    `rows` is expected to be a list of
    (block_number, time_label, generation_mw_label, generation_kw_label).
    """
    csv_dir = Path("energy_predictions")
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_path = csv_dir / f"{PLANT_NAME}_energy_generation.csv"

    # ---- Read whatever already exists into memory, keyed by Time ----
    existing_by_time = {}
    if csv_path.exists():
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            for row in reader:
                if len(row) >= 4:
                    existing_by_time[row[1]] = row

    # ---- Apply this run's rows: update if time exists, else add new ----
    for block_number, time_label, generation_mw_label, generation_kw_label in rows:
        existing_by_time[time_label] = [
            str(block_number), time_label, str(generation_mw_label), str(generation_kw_label)
        ]

    # ---- Sort all rows chronologically by time and rewrite the file ----
    def _parse_time(time_label):
        return datetime.datetime.strptime(time_label, "%Y-%m-%d %H:%M")

    sorted_times = sorted(existing_by_time.keys(), key=_parse_time)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Block", "Time", "Predicted Generation (MW)", "Predicted Generation (kW)"])
        for time_label in sorted_times:
            writer.writerow(existing_by_time[time_label])

    return csv_path


def extract_block_irradiance(client, loaded_images, block_times, video_note=""):
    """
    Asks Gemini for a STRICT JSON array (no prose) giving its best
    irradiance (W/m^2) estimate for each of the given 15-minute blocks,
    based on the same screenshots used for the main text analysis, plus
    any locally-computed video-motion measurements passed in via
    `video_note`. Kept as a separate call (instead of parsing it out of
    the human-readable report) so parsing stays simple and reliable.
    """
    block_time_labels = [t.strftime("%H:%M") for t in block_times]
    labels_text = "\n".join(f"{i + 1}. {label}" for i, label in enumerate(block_time_labels))

    prompt = f"""
You are analyzing the same solar-weather screenshots for {PLANT_NAME}
({PLANT_LAT}, {PLANT_LON}).
{video_note}
Respond with ONLY a raw JSON array -- no markdown code fences, no
explanation, no extra text before or after the array.

The array must have EXACTLY {len(block_time_labels)} objects, one for
each of these 15-minute blocks, IN THIS ORDER:
{labels_text}

Each object must have exactly these keys:
  "block_time": the block's start time exactly as given above (string, "HH:MM")
  "irradiance_w_m2": your best estimate of solar irradiance in W/m^2 at
    the plant's exact location for that block, as a plain number (not a
    string). Base this on the solarpower layer screenshot, adjusted using
    the satellite/clouds/rain layers and the video-motion measurements
    above (if provided) to account for cloud or rain systems reaching or
    leaving the plant during that specific block. If truly impossible to
    estimate, use null.

Example format (values illustrative only):
[
  {{"block_time": "15:30", "irradiance_w_m2": 690}},
  {{"block_time": "15:45", "irradiance_w_m2": 610}}
]
"""

    contents = [prompt] + loaded_images

    max_retries = 4
    base_delay = 5  # seconds; doubles each retry (5, 10, 20...)
    response = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model="gemini-flash-latest",
                contents=contents,
            )
            break
        except Exception as e:
            if is_transient_gemini_error(e) and attempt < max_retries:
                delay = base_delay * (2 ** (attempt - 1))
                print(f"  [WARN] Gemini API busy (attempt {attempt}/{max_retries}): {e}")
                print(f"  Retrying in {delay}s...")
                time.sleep(delay)
                continue
            raise

    raw_text = (response.text or "").strip()
    # Defensively strip markdown fences in case the model adds them anyway
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.lower().startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        data = json.loads(raw_text)
    except Exception as e:
        print(f"  [WARN] Could not parse irradiance JSON from Gemini: {e}")
        print(f"  Raw response was: {raw_text[:500]}")
        data = []

    by_time = {}
    for item in data:
        bt = item.get("block_time")
        if bt:
            by_time[bt] = item.get("irradiance_w_m2")

    irradiance_values = []
    for i, label in enumerate(block_time_labels):
        if label in by_time:
            irradiance_values.append(by_time[label])
        elif len(data) == len(block_time_labels):
            # Fallback: positional match if the returned time labels
            # didn't line up exactly with what we asked for.
            irradiance_values.append(data[i].get("irradiance_w_m2"))
        else:
            irradiance_values.append(None)

    return irradiance_values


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


def set_weather_picker_point(page):
    """
    Right-clicks the plant's location on the map (map center, since the
    page is already centered on PLANT_LAT/PLANT_LON) to open Windy's
    right-click context menu, then clicks "Show weather picker" from that
    menu. This drops Windy's own weather-picker point exactly on the
    plant's coordinates -- this is what should be visible in the
    screenshot, instead of a leftover/older picked point.
    """
    try:
        center_x = VIEWPORT_WIDTH // 2
        center_y = VIEWPORT_HEIGHT // 2

        page.mouse.click(center_x, center_y, button="right")
        print(f"  Right-clicked map center ({center_x}, {center_y}) to open context menu.")
        page.wait_for_timeout(1000)

        picker_option = page.get_by_text("Show weather picker", exact=False).first
        if picker_option.is_visible(timeout=3000):
            picker_option.click(timeout=3000)
            print("  Clicked 'Show weather picker' from context menu.")
            page.wait_for_timeout(1500)  # let the weather-picker point render
        else:
            print("  [WARN] 'Show weather picker' option not visible in context menu.")
    except Exception as e:
        print(f"  [WARN] Could not open weather picker via right-click: {e}")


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

            # Right-click the plant's location and select "Show weather
            # picker" so the correct point is set on the map before the
            # screenshot is taken (instead of an old/leftover picked point).
            set_weather_picker_point(page)

            out_path = SCREENSHOT_DIR / f"{overlay}.png"
            page.screenshot(path=str(out_path))
            captured[str(out_path)] = description
            print(f"  [OK] Saved {out_path}")

        browser.close()

    return captured


def dismiss_timeline_overlay(page):
    """Some layers (e.g. satellite nowcast) show a white info box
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


def seek_timeline_to_one_hour_ago(page) -> bool:
    """
    Clicks the '1h ago' label/tick on the nowcast timeline so the playhead
    jumps back to an hour in the past BEFORE play is pressed. Combined
    with clicking play afterwards and "Play with forecast" being enabled,
    this makes the recorded animation move from ~1 hour ago, through
    'now', and on to the forecast frames -- instead of only showing
    forecast frames starting from wherever 'now' happened to be.
    """
    candidates_text = ["1h ago", "1 h ago", "-1h", "1hr ago"]
    for text in candidates_text:
        try:
            el = page.get_by_text(text, exact=False).first
            if el.is_visible(timeout=2000):
                el.click(timeout=2000)
                print(f"  Seeked timeline back using label: '{text}'")
                page.wait_for_timeout(800)
                return True
        except Exception:
            continue

    print("  [WARN] Could not seek timeline to '1h ago' automatically -- "
          "the animation may start from 'now' instead of an hour in the "
          "past. Inspect the timeline's '1h ago' tick/label (right-click "
          "-> Inspect) and add its exact selector to "
          "seek_timeline_to_one_hour_ago().")
    return False


def click_play_button(page, attempts: int = 3, per_try_timeout: int = 4000) -> bool:
    """Tries several likely selectors for the play (>) button, since
    different Windy layers (clouds vs satellite nowcast) use
    different play controls. Confirmed working selector for the Clouds
    layer is 'div.play-pause' -- the others are fallbacks for layers
    (like Satellite) that use a different widget.

    Retries the whole candidate list up to `attempts` times with a short
    pause in between, since the button can simply not be rendered yet on
    slower page loads -- a longer per-try timeout and a couple of retries
    fixes most "could not find play button" flakiness without needing an
    exact selector."""
    candidates = [
        "div.play-pause",
        "[title='Play']",
        "[aria-label='Play']",
        "svg[class*='play']",
        "div[class*='play']",
        ".ecmwf-timeline .play",
        "button[class*='play']",
    ]
    for attempt in range(1, attempts + 1):
        for sel in candidates:
            try:
                el = page.locator(sel).first
                if el.is_visible(timeout=per_try_timeout):
                    el.click(timeout=per_try_timeout)
                    print(f"  Clicked play using selector: {sel} (attempt {attempt})")
                    return True
            except Exception:
                continue
        if attempt < attempts:
            print(f"  [INFO] Play button not found yet (attempt {attempt}/{attempts}) -- waiting and retrying...")
            page.wait_for_timeout(2500)
    print("  [WARN] Could not find any play button automatically -- "
          "the video will still record, but the map may stay static. "
          "Inspect the real play button (right-click -> Inspect) and "
          "add its exact selector to the 'candidates' list above.")
    return False


def click_play_with_forecast(page) -> bool:
    """
    Enables the 'Play with forecast' toggle that sits next to the
    play/pause button on Satellite/nowcast layers (visible in your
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


def click_slow_animation_speed(page) -> bool:
    """
    Selects the SLOWEST playback speed. Windy shows this as a row of
    THREE ICON-ONLY buttons (turtle, rabbit, llama -- no visible text
    label like "Speed"), sitting immediately to the LEFT of the
    "Play with forecast" toggle on the same row. Because there's no text
    to search for, this locates "Play with forecast" first (which IS
    text, and already works reliably elsewhere in this script), then
    clicks at a pixel offset to its left where the turtle (slowest, i.e.
    first/leftmost) icon sits.
    """
    try:
        label = page.get_by_text("Play with forecast", exact=False).first
        box = label.bounding_box(timeout=3000)
        if box:
            # The 3 icons (turtle, rabbit, llama) sit just to the left of
            # "Play with forecast", each roughly ~28-30px wide with small
            # gaps between them. The turtle (slowest) is the FIRST/
            # leftmost of the three, so it's roughly 2.5 icon-widths away
            # from the left edge of the "Play with forecast" label.
            icon_width = 30
            turtle_x = box["x"] - (icon_width * 2.5)
            turtle_y = box["y"] + box["height"] / 2

            page.mouse.click(turtle_x, turtle_y)
            print(f"  Clicked slow (turtle) speed icon at approx ({turtle_x:.0f}, {turtle_y:.0f}), "
                  f"based on position relative to 'Play with forecast'.")
            page.wait_for_timeout(500)
            return True
        else:
            print("  [WARN] Could not get bounding box for 'Play with forecast' label.")
    except Exception as e:
        print(f"  [DEBUG] Position-based speed click failed: {e}")

    # Fallback: in case some Windy layer/version DOES expose usable
    # title/aria-label attributes on these icons.
    fallback_selectors = [
        "[title*='slow' i]",
        "[aria-label*='slow' i]",
        "[title*='turtle' i]",
        "[aria-label*='turtle' i]",
    ]
    for sel in fallback_selectors:
        try:
            el = page.locator(sel).first
            if el.is_visible(timeout=1500):
                el.click(timeout=1500)
                print(f"  Selected slow animation speed using fallback selector: {sel}")
                page.wait_for_timeout(500)
                return True
        except Exception:
            continue

    print("  [WARN] Could not select slow animation speed automatically -- "
          "the animation will play at whatever speed is currently selected.")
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

        # IMPORTANT: some layers (e.g. Satellite) only get a real
        # animated timeline + play button on Windy's DEDICATED nowcast
        # page (URL pattern "/-<Layer>-<layer>?..."). The generic
        # "/{lat}/{lon}?{layer},..." URL used for screenshots instead opens
        # the normal static forecast page for that layer, which has no
        # play button at all -- that was why the recording stayed static.
        DEDICATED_NOWCAST_URLS = {
            "satellite": "https://www.windy.com/-Satellite-satellite?satellite,{lat},{lon},{zoom},p:cities",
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
        record_start_time = time.time()  # marks when this browser session actually started

        # Wait long enough for the map tiles AND the timeline/animation
        # frames to fully load before we click play. Clicking play too
        # early (while frames are still loading) causes the animation to
        # already be partway through by the time it's actually playing
        # smoothly -- this longer wait fixes that.
        page.wait_for_timeout(15000)
        dismiss_popups(page)
        page.wait_for_timeout(1500)

        # Step 1: close any overlay/info box (e.g. the white timeline info
        # box that the Satellite layer shows) that may be sitting on top
        # of, or hiding, the play button.
        dismiss_timeline_overlay(page)

        # Step 1b: seek the playhead back to "1h ago" BEFORE pressing play,
        # so the recorded animation covers roughly the last hour through
        # to the next hour, instead of starting from "now" onward only.
        seek_timeline_to_one_hour_ago(page)

        # Step 2: click the play button to start the time-lapse animation.
        click_play_button(page)

        # Capture the time right after Play was clicked -- this is the
        # point the trimmed clean video should start from, regardless of
        # how long the steps below (speed, play-with-forecast, marker,
        # warm-up) take.
        play_click_time = time.time()

        # Step 2b: select the slowest playback speed so the recorded clip
        # plays back smoothly instead of jumping through frames too fast.
        click_slow_animation_speed(page)

        # Step 2c: also enable "Play with forecast" so the animation
        # continues seamlessly from the nowcast into the forecast frames.
        click_play_with_forecast(page)

        # Step 3: click on the map at the plant's coordinates once, so a
        # pointer/marker is dropped there for the recording.
        click_plant_marker(page)

        # Extra warm-up buffer so Windy has time to actually fetch/cache
        # the animation frames before we finish this recording session.
        CACHE_WARMUP_SECONDS = 6
        page.wait_for_timeout(CACHE_WARMUP_SECONDS * 1000)

        # skip_seconds is now a FIXED 24 seconds -- the trimmed clean
        # video always starts 24s into the full recording.
        skip_seconds = 24
        print(f"  Trimming at a fixed {skip_seconds}s into the recording -- "
              f"keeping the next {ANIMATION_RECORD_SECONDS}s as the clean clip.")

        time.sleep(ANIMATION_RECORD_SECONDS)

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

    # Trim starting right after the Play click, keeping the next
    # ANIMATION_RECORD_SECONDS as the clean clip. Requires ffmpeg to be
    # installed and on PATH -- if it isn't, we fall back to using the full
    # (untrimmed) video instead.
    clean_path = VIDEO_DIR / f"{PLANT_NAME}_{ANIMATION_LAYER}_{timestamp}_clean.mp4"
    try:
        import subprocess
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(full_path),
                "-ss", str(skip_seconds),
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

    # ---- Process the cloud-movement video LOCALLY (instead of uploading
    # the raw video to Gemini) ----
    # Uploading raw video is slow, costly, and LLMs aren't reliable at
    # precisely quantifying motion from pixels anyway. Instead, we run
    # classical optical-flow + brightness analysis on the video ourselves
    # (video_motion_features.py) and hand Gemini the resulting NUMBERS as
    # plain text, alongside the screenshots.
    video_note = ""
    if video_path is not None and video_path.exists():
        print(f"\nProcessing video locally for motion/coverage features: {video_path}")
        video_features = analyze_video(video_path)

        if video_features is None:
            print("  [WARN] Video feature extraction failed -- continuing with screenshots only.")
        else:
            print("  [OK] Video processed. Extracted features:")
            print(f"    {video_features['summary_text']}")
            video_note = (
                "\nADDITIONALLY, the following cloud-motion measurements were "
                "computed directly from a recorded time-lapse video covering "
                "roughly the last hour through the next hour, using optical "
                "flow (NOT an LLM estimate -- treat these as ground-truth "
                "numeric facts and use them, don't just re-derive your own "
                "motion estimate from the static screenshots):\n\n"
                f"{video_features['summary_text']}\n"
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

The satellite and clouds layers show cloud cover over this ~100km region,
the rain layer shows precipitation, and the solarpower layer shows
expected surface solar irradiance -- use all of them (and the video-motion
measurements above, if provided) to judge whether cloud/rain systems are
approaching, receding, or passing beside the plant, and estimate their
direction and rough speed, as well as how irradiance is expected to change.

Each screenshot also includes Windy's bottom hourly-forecast panel
(temperature, rain mm, wind kt, wind gusts kt, wind direction arrows) --
read exact numbers directly from this panel wherever visible.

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
  and rain movement was visible (mention if the video-motion measurements
  above improved this confidence)

Answer in clear, organized bullet points, block by block. Do not extend
the analysis beyond the next 2 hours.
"""

    print("\nRequesting streaming analysis from Gemini...\n")
    print("=" * 60)
    print(f"GEMINI 15-MIN BLOCK ANALYSIS -- {PLANT_NAME}:")
    print("=" * 60)

    contents = [prompt] + loaded_images

    max_retries = 4
    base_delay = 5  # seconds; doubles each retry (5, 10, 20...)
    full_response_text = ""
    for attempt in range(1, max_retries + 1):
        try:
            full_response_text = ""
            for chunk in client.models.generate_content_stream(
                model="gemini-flash-latest",
                contents=contents,
            ):
                if chunk.text:
                    print(chunk.text, end="", flush=True)
                    full_response_text += chunk.text
            break  # completed successfully
        except Exception as e:
            if is_transient_gemini_error(e) and attempt < max_retries:
                delay = base_delay * (2 ** (attempt - 1))
                print(f"\n  [WARN] Gemini API busy (attempt {attempt}/{max_retries}): {e}")
                print(f"  Retrying in {delay}s...\n")
                time.sleep(delay)
                continue
            raise

    print("\n")

    REPORTS_DIR = Path("weather_reports") / f"{PLANT_LAT}_{PLANT_LON}"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")
    report_path = REPORTS_DIR / f"report_{timestamp}.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(full_response_text)
    print(f"Saved to: {report_path.resolve()}")

    # ---- Energy generation prediction (appended to a persistent CSV) ----
    print("\nEstimating 15-minute-block energy generation...")
    block_times = get_block_times(datetime.datetime.now())
    irradiance_values = extract_block_irradiance(client, loaded_images, block_times, video_note=video_note)

    csv_rows = []
    for block_time, irradiance in zip(block_times, irradiance_values):
        generation_mw = compute_generation_mw(irradiance)
        generation_kw = round(generation_mw * 1000, 1) if generation_mw is not None else None
        block_number = block_number_for_time(block_time)
        time_label = block_time.strftime("%Y-%m-%d %H:%M")
        generation_mw_label = generation_mw if generation_mw is not None else "not visible"
        generation_kw_label = generation_kw if generation_kw is not None else "not visible"
        csv_rows.append([block_number, time_label, generation_mw_label, generation_kw_label])
        print(f"  Block {block_number} ({time_label}): irradiance={irradiance} W/m^2 -> "
              f"{generation_mw_label} MW ({generation_kw_label} kW)")

    csv_path = write_generation_csv(csv_rows)
    print(f"Energy generation predictions appended to: {csv_path.resolve()}")


RUN_INTERVAL_SECONDS = 20 * 60


def run_once():
    """Captures screenshots, records a cloud-animation video, and runs
    the Gemini analysis (using both) a single time."""
    print("Step 1: Capturing screenshots (satellite + wind + solarpower + clouds + rain)...\n")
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