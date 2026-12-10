"""Tests for sources/StripOCR.py.  Run: python -m unittest discover -s tests"""

import sys
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sources"))
import StripOCR as so  # noqa: E402


class ParseTemperatureTests(unittest.TestCase):
    def check(self, text, expected, flag=None):
        temperature, got_flag = so.parse_temperature(text)
        self.assertEqual(temperature, expected, text)
        self.assertEqual(got_flag, flag, text)

    def test_common_forms(self):
        self.check("23°C", 23.0)
        self.check("23oC", 23.0)
        self.check("23ºC", 23.0)
        self.check("23OC", 23.0)
        self.check("-2 C", -2.0)
        self.check("23C", 23.0)              # missing degree sign
        self.check("23 C", 23.0)
        self.check("19℃", 19.0)              # single-character unit, as printed by some cameras

    def test_misread_degree_sign(self):
        self.check("190C", 19.0)             # the 0 is a misread degree sign
        self.check("100F", 37.8)             # but 100 °F is a real temperature

    def test_fahrenheit_only_is_converted(self):
        self.check("71°F", 21.7)
        self.check("71'F", 21.7)              # apostrophe read for the degree sign

    def test_both_units(self):
        self.check("73°F 23°C", 23.0)
        self.check("95°F35°C", 35.0)
        self.check("80°F 10°C", 10.0, "c_f_mismatch")

    def test_checks(self):
        self.check("75°C", 75.0, "out_of_range")
        self.check("0003", None, "no_temperature")
        self.check("", None, "no_temperature")

    def test_letter_read_for_a_digit(self):
        self.check("2O2O-09-3O 20:35:17 M4>10 N1°C", 1.0, "digit_misread")   # Reconyx: 21 °C
        self.check("N0N0-10-01 02:52:41 M3>10 8°C", 8.0)                     # a space before: fine
        self.check("75F23℃", 23.0)                                           # F is a real letter

    def test_real_strip_text(self):
        self.check("2025/06/1307:08:37 19℃ 0003", 19.0)
        self.check("M 26 °C / 78 °F 11/02/2026 06:04:23 PM", 26.0)
        self.check("CAM 12 2020-12-01", None, "no_temperature")
        # Bushnell strip read without spaces or the first degree sign: °C must win, not 75 °F converted
        self.check("Bushnell M PNF19 75F23℃（) 11-27-2020 19 :29:39", 23.0)
        self.check("75°F23°C", 23.0)


class JumpTests(unittest.TestCase):
    def test_big_change_between_consecutive_images_is_flagged(self):
        readings = [(f"2025-06-01 {h}:00", t, datetime(2025, 6, 1, h))
                    for h, t in ((10, 20.0), (11, 21.0), (12, 45.0), (13, 22.0))]
        self.assertEqual(so.flag_jumps(readings), {"2025-06-01 12:00", "2025-06-01 13:00"})

    def test_change_over_hours_is_normal(self):
        # 30 °C one afternoon, 14 °C the next morning (101EK113): not a misread
        readings = [("2020-11-29 16:39", 30.0, datetime(2020, 11, 29, 16, 39)),
                    ("2020-11-30 07:10", 14.0, datetime(2020, 11, 30, 7, 10))]
        self.assertEqual(so.flag_jumps(readings), set())


def scene(height=600, width=800, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(60, 190, size=(height, width), dtype=np.uint8)   # textured, mid-grey


class DetectStripTests(unittest.TestCase):
    def test_dark_band_at_the_bottom(self):
        img = scene()
        img[564:, :] = 10                    # 6 % black strip
        img[575:590, 100:300:7] = 250        # sparse white text
        box = so.detect_strip(img)
        self.assertIsNotNone(box)
        self.assertAlmostEqual(box[1], 564 / 600, delta=0.01)
        self.assertEqual(box[3], 1.0)

    def test_light_band_at_the_top(self):
        img = scene()
        img[:40, :] = 240
        img[12:28, 50:400:9] = 20            # sparse dark text
        box = so.detect_strip(img)
        self.assertIsNotNone(box)
        self.assertEqual(box[1], 0.0)
        self.assertAlmostEqual(box[3], 40 / 600, delta=0.01)

    def test_no_band(self):
        self.assertIsNone(so.detect_strip(scene()))

    def test_strips_at_both_edges_are_both_found(self):
        # Reconyx: camera number at the bottom, date and temperature at the top
        img = scene()
        img[564:, :] = 10
        img[:40, :] = 10
        boxes = list(so.strip_candidates(img))
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0][3], 1.0)     # bottom first
        self.assertEqual(boxes[1][1], 0.0)     # then top

    def test_band_too_thin_or_too_thick(self):
        img = scene()
        img[595:, :] = 10                    # < 2 % of the height
        self.assertIsNone(so.detect_strip(img))
        img = scene()
        img[300:, :] = 10                    # half the image is not a strip
        self.assertIsNone(so.detect_strip(img))


class PreprocessTests(unittest.TestCase):
    def test_light_text_on_dark_becomes_dark_on_white(self):
        strip = np.zeros((20, 200, 3), dtype=np.uint8)
        strip[5:15, 20:60] = 255
        out = so.preprocess(strip)
        self.assertGreater(out.mean(), 127)  # white background
        self.assertGreater(out.shape[0], 20) # small strips are enlarged


if __name__ == "__main__":
    unittest.main()
