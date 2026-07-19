"""
image_feature_extraction.py

Extracts NUMERIC color + brightness features from each of the captured
Windy layer screenshots (satellite, wind, solarpower, clouds, rain).

WHY: Instead of asking an LLM to "look at" the screenshots and describe
them, we compute simple, deterministic image statistics -- average
brightness, average color saturation/hue, and the % of "bright" pixels
in a region centered on the plant. These numbers become inputs to the
ML model (see ml_forecast_model.py), the same way video_motion_features.py
turns the video into numbers instead of raw pixels.

Usage:
    from image_feature_extraction import extract_image_features
    features = extract_image_features(image_map)   # image_map: {filepath: description}
"""

from pathlib import Path

import cv2
import numpy as np

# Same idea as video_motion_features.ROI_FRACTION: the plant sits at the
# exact center of every screenshot (since Windy is centered on
# PLANT_LAT/PLANT_LON), so we only look at a centered box instead of the
# whole map.
ROI_FRACTION = 0.4

# Pixels brighter than this (0-255, grayscale) count as "bright" -- used
# as a generic cloud/precipitation-intensity proxy across all layers.
BRIGHT_PIXEL_THRESHOLD = 150


def _get_roi_box(width, height, fraction=ROI_FRACTION):
    box_w = int(width * fraction)
    box_h = int(height * fraction)
    x1 = (width - box_w) // 2
    y1 = (height - box_h) // 2
    return x1, y1, x1 + box_w, y1 + box_h


def _layer_name_from_path(filepath: str) -> str:
    """windy_screenshots/.../satellite.png -> 'satellite'"""
    return Path(filepath).stem


def _extract_single_image_stats(filepath: str) -> dict:
    """
    Returns {avg_brightness, avg_saturation, avg_hue_deg, bright_pixel_pct}
    computed over the centered ROI of one screenshot. Returns None-filled
    dict if the image can't be read.
    """
    img = cv2.imread(filepath)  # BGR
    if img is None:
        return {
            "avg_brightness": None,
            "avg_saturation": None,
            "avg_hue_deg": None,
            "bright_pixel_pct": None,
        }

    height, width = img.shape[:2]
    x1, y1, x2, y2 = _get_roi_box(width, height)
    roi = img[y1:y2, x1:x2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    avg_brightness = float(np.mean(gray))
    avg_saturation = float(np.mean(hsv[..., 1]))

    # Hue is circular (0-179 in OpenCV, representing 0-360 degrees) --
    # average it as a circular mean (via unit vectors) instead of a
    # plain arithmetic mean, otherwise e.g. 350 deg and 10 deg would
    # wrongly average to 180 deg instead of 0 deg.
    hue_rad = hsv[..., 0].astype(np.float64) * (2 * np.pi / 180.0)
    mean_sin = float(np.mean(np.sin(hue_rad)))
    mean_cos = float(np.mean(np.cos(hue_rad)))
    avg_hue_deg = float(np.degrees(np.arctan2(mean_sin, mean_cos)) % 360)

    bright_pixels = int(np.count_nonzero(gray > BRIGHT_PIXEL_THRESHOLD))
    bright_pixel_pct = 100.0 * bright_pixels / gray.size

    return {
        "avg_brightness": round(avg_brightness, 2),
        "avg_saturation": round(avg_saturation, 2),
        "avg_hue_deg": round(avg_hue_deg, 2),
        "bright_pixel_pct": round(bright_pixel_pct, 2),
    }


def extract_image_features(image_map: dict) -> dict:
    """
    image_map: {filepath: description} as produced by capture_all_layers()
    in test_multi_image.py.

    Returns a FLAT dict with one set of 4 stats per layer, prefixed by
    layer name, e.g.:
        {
          "satellite_avg_brightness": 132.4,
          "satellite_avg_saturation": 18.2,
          "satellite_avg_hue_deg": 95.3,
          "satellite_bright_pixel_pct": 41.7,
          "clouds_avg_brightness": ...,
          ...
        }
    """
    features = {}
    for filepath in image_map:
        layer = _layer_name_from_path(filepath)
        stats = _extract_single_image_stats(filepath)
        for stat_name, value in stats.items():
            features[f"{layer}_{stat_name}"] = value
    return features


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python image_feature_extraction.py <screenshot_dir>")
        sys.exit(1)

    shot_dir = Path(sys.argv[1])
    fake_map = {str(p): p.stem for p in shot_dir.glob("*.png")}
    result = extract_image_features(fake_map)
    for k, v in result.items():
        print(f"{k}: {v}")
