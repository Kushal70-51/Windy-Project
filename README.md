# Windy Weather -> Solar Plant Schedule — Setup Guide

## What this project does
It captures the Windy.com map view (wind / rain / temp / clouds / humidity
layers) for your plant's location and sends it to Gemini AI for analysis —
the same thing you'd do manually by screenshotting Windy and uploading to
ChatGPT/Gemini, just automated.

## Folder structure

```
windy_project/
│
├── test_single_image.py         <- quick test: analyze ONE screenshot
├── windy_weather_analyzer.py    <- full automation: captures + analyzes
│                                    multiple Windy layers automatically
├── requirements.txt             <- Python package list
├── windy_test.png               <- (you add this) a manually saved
│                                    Windy screenshot, for the quick test
└── windy_screenshots/           <- auto-created folder where
                                     windy_weather_analyzer.py saves its
                                     screenshots
```

For now, start with just `test_single_image.py` + one screenshot
(`windy_test.png`). Add `windy_weather_analyzer.py` later once you're
ready for full automation.

## Step 1 — Get a Gemini API key (FREE)
1. Go to: https://aistudio.google.com/apikey
2. Sign in with your Google account
3. Click "Create API Key" (or copy your existing key from the list)
4. Copy the key somewhere safe

## Step 2 — Install Python packages

For the quick single-image test only:
```bash
pip install google-generativeai
```

For the full automation (later):
```bash
pip install -r requirements.txt
playwright install chromium
```

## Step 3 — Quick test (recommended first step)
1. Manually take a screenshot from https://www.windy.com (pick a layer,
   let the map load, then screenshot it)
2. Save it as `windy_test.png` in the same folder as the script
3. Open `test_single_image.py` and edit:
   ```python
   GEMINI_API_KEY = "PASTE_YOUR_GEMINI_API_KEY_HERE"
   IMAGE_PATH = "windy_test.png"
   ```
4. Run:
   ```bash
   python test_single_image.py
   ```
5. You'll see Gemini's full analysis printed in the terminal

## Step 4 — Full automation (once the test looks good)
1. Open `windy_weather_analyzer.py` and edit:
   ```python
   GEMINI_API_KEY = "PASTE_YOUR_GEMINI_API_KEY_HERE"
   PLANT_LAT = 16.7050   # your plant's actual latitude
   PLANT_LON = 74.2433   # your plant's actual longitude
   ```
2. Run:
   ```bash
   python windy_weather_analyzer.py
   ```
3. This will:
   - Save a screenshot for each layer into `windy_screenshots/`
   - Send each one to Gemini for analysis
   - Print all results in the terminal
   - Save everything combined into `weather_schedule_report.txt`

## Notes
- Free Gemini tier gives ~1500 requests/day — more than enough for
  5 layers per run
- If a Windy screenshot comes out blank/incomplete, increase the
  `time.sleep(6)` value in the script (e.g. to 10 seconds)
- You can add/remove layers in the `OVERLAYS` dictionary — Windy's
  overlay names come from its site URL, e.g. `wind`, `rain`, `temp`,
  `clouds`, `rh`, `pressure`, `waves`
