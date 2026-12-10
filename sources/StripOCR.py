"""Temperature from the info strip printed on camera-trap images.

Most cameras print the temperature on the image but do not store it in EXIF.
Pipeline: camera make/model -> crop profile (or automatic strip detection) ->
preprocessing -> RapidOCR on the crop only -> tolerant parsing -> checks.
"""

import json
import re
from pathlib import Path

import cv2
import numpy as np

DECLAS_ROOT = Path(__file__).resolve().parent.parent
PROFILES_PATH = DECLAS_ROOT / "config" / "ocr_profiles.json"
OCR_EXTENSION = "rapidocr_ppocr"
VALID_RANGE_C = (-10.0, 60.0)
MAX_JUMP_C = 15.0            # change between consecutive images of one camera
MAX_JUMP_GAP_MIN = 60        # ...taken at most this many minutes apart
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}

# A number, an optional degree sign (often read as o, O, 0, º or ') and the unit.
# A letter may come right before the number: OCR often drops spaces ("75F23℃").
# Letters OCR often reads in place of a digit (Reconyx's font: "2020" comes out as "N0N0")
DIGIT_LOOKALIKES = set("ODQIlZNSBG")
TEMPERATURE = re.compile(r"(?<![\d.])(-?\d{1,4})\s*([°ºoO˚'’`])?\s*([CF])(?![A-Za-z])")


# Parsing

def parse_temperature(text):
    """Temperature in °C from OCR text, and a flag describing any doubt.

    Returns (temperature_c or None, flag or None). Flags: "no_temperature",
    "c_f_mismatch" (both units printed but they disagree), "out_of_range",
    "digit_misread" (a letter often read for a digit touches the number: "N1°C" for 21 °C).
    """
    text = (text or "").replace("℃", "°C").replace("℉", "°F")
    readings = {"C": [], "F": []}
    suspect = {"C": [], "F": []}
    for match in TEMPERATURE.finditer(text):
        number, degree, unit = match.groups()
        value = int(number)
        # A 0 right after the digits is usually a misread degree sign ("190C" = 19 °C).
        # Only for impossible values: 100-140 °F are real hot-day readings.
        if not degree and number.endswith("0") and abs(value) >= (100 if unit == "C" else 200):
            value = int(number[:-1])
        readings[unit].append(float(value))
        before = text[match.start() - 1] if match.start() > 0 else ""
        suspect[unit].append(before in DIGIT_LOOKALIKES)

    celsius = readings["C"][0] if readings["C"] else None
    fahrenheit = readings["F"][0] if readings["F"] else None
    flag = None
    if celsius is None and fahrenheit is None:
        return None, "no_temperature"
    if (suspect["C"] or suspect["F"])[0]:
        flag = "digit_misread"
    if celsius is None:
        celsius = round((fahrenheit - 32) * 5 / 9, 1)
    elif fahrenheit is not None and abs(celsius * 9 / 5 + 32 - fahrenheit) > 1.8:
        flag = "c_f_mismatch"        # more than 1 °C apart; °C is kept
    if not VALID_RANGE_C[0] <= celsius <= VALID_RANGE_C[1]:
        flag = "out_of_range"
    return celsius, flag


def flag_jumps(readings):
    """Mark readings that jump more than MAX_JUMP_C from the camera's previous image
    taken at most MAX_JUMP_GAP_MIN minutes before: a large change over hours (night to
    afternoon) is normal.

    readings: list of (sort_key, temperature_c, datetime or None), in any order. Without a
    time on both images the change is checked anyway. Returns the sort keys to flag.
    """
    jumps = set()
    previous = None
    for key, value, when in sorted(readings, key=lambda r: r[0]):
        if value is None:
            continue
        if previous is not None and abs(value - previous[0]) > MAX_JUMP_C:
            close = (when is None or previous[1] is None
                     or abs((when - previous[1]).total_seconds()) <= MAX_JUMP_GAP_MIN * 60)
            if close:
                jumps.add(key)
        previous = (value, when)
    return jumps


# Finding the strip

def strip_like_row(row, background):
    """True if most of a row has the strip's background colour (text is sparse)."""
    return np.mean(np.abs(row.astype(np.int16) - background) < 40) > 0.6


def detect_strip(gray):
    """Relative box (x0, y0, x1, y1) of a uniform dark or light band at the bottom or top.

    The band must cover 2-20% of the image height. Returns None if there is none.
    """
    return next(strip_candidates(gray), None)


def strip_candidates(gray):
    """Every printed band found, bottom first, then top (some cameras print one at each edge)."""
    h = gray.shape[0]
    for from_bottom in (True, False):
        rows = range(h - 1, -1, -1) if from_bottom else range(h)
        first = gray[h - 1 if from_bottom else 0]
        background = int(np.median(first))
        if 50 < background < 205:          # neither dark nor light: no printed strip
            continue
        size = 0
        for y in rows:
            if not strip_like_row(gray[y], background):
                break
            size += 1
        if 0.02 * h <= size <= 0.2 * h:
            # Leave a small margin so the crop includes the whole text height
            if from_bottom:
                yield (0.0, max(0.0, (h - size) / h - 0.005), 1.0, 1.0)
            else:
                yield (0.0, 0.0, 1.0, min(1.0, size / h + 0.005))


# Crop profiles per camera model

def camera_key(make, model):
    key = f"{(make or '').strip()} {(model or '').strip()}".strip()
    return key or "unknown camera"


def load_profiles():
    try:
        return json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_profile(key, box, source):
    profiles = load_profiles()
    profiles[key] = {"box": [round(v, 4) for v in box], "source": source}
    PROFILES_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROFILES_PATH.write_text(json.dumps(profiles, indent=2), encoding="utf-8")


# Image handling

def read_rgb(path):
    """RGB array of an image, or of the first frame of a video."""
    if Path(path).suffix.lower() in VIDEO_SUFFIXES:
        capture = cv2.VideoCapture(str(path))
        ok, frame = capture.read()
        capture.release()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None
    from PIL import Image
    try:
        return np.array(Image.open(path).convert("RGB"))
    except Exception:
        return None


def crop(image, box):
    h, w = image.shape[:2]
    x0, y0, x1, y1 = box
    return image[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def preprocess(strip):
    """Grayscale, resize so text is about 48 px tall, Otsu threshold, dark text on white."""
    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
    scale = min(3.0, max(0.5, 64.0 / max(gray.shape[0], 1)))
    if abs(scale - 1.0) > 0.05:
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if binary.mean() < 127:                # light text on a dark strip
        binary = 255 - binary
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)


def read_strip(image, box, reader):
    """OCR text of the strip, and the parsed temperature."""
    strip = crop(image, box)
    if strip.size == 0:
        return "", None, "no_strip"
    text = " ".join(reader.read_text(preprocess(strip)))
    temperature, flag = parse_temperature(text)
    return text, temperature, flag


def extract_temperature(path, make, model, reader, profiles=None):
    """Temperature for one image (or video) using its camera's crop profile.

    Returns a dict with temperature_c, ocr_raw_text, ocr_flag and the box used,
    plus "learned": True when an automatically found strip became a new profile.
    """
    image = read_rgb(path)
    if image is None:
        return {"temperature_c": None, "ocr_raw_text": "", "ocr_flag": "unreadable", "box": None}
    key = camera_key(make, model)
    profile = (profiles if profiles is not None else load_profiles()).get(key)
    # Without a profile, try each band found: a camera may print the temperature in either
    boxes = [profile["box"]] if profile else list(strip_candidates(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)))
    if not boxes:
        return {"temperature_c": None, "ocr_raw_text": "", "ocr_flag": "no_strip", "box": None}
    for box in boxes:
        text, temperature, flag = read_strip(image, box, reader)
        if temperature is not None:
            break
    learned = False
    if not profile and temperature is not None and flag is None:
        save_profile(key, box, "auto")      # reuse this strip for the camera's next images
        learned = True
    return {"temperature_c": temperature, "ocr_raw_text": text, "ocr_flag": flag,
            "box": box, "learned": learned}
