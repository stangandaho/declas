"""Tests for image-by-image saving and resume in Classification.extension_batch_classification.
Run: python -m unittest discover tests"""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sources"))
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import Classification as C  # noqa: E402
from model_extensions.base import ModelAdapter  # noqa: E402

KEY = {"model": "fake", "task": "Classification", "conf": 0.2, "fast_detection": False}


class Fake(ModelAdapter):
    """One 'duiker' per image; raises on the image named in crash_on."""

    def __init__(self, crash_on=None):
        self.crash_on = crash_on
        self.seen = []

    def predict_single(self, image_path, conf_thres):
        name = Path(image_path).name
        if name == self.crash_on:
            raise RuntimeError("power cut")
        self.seen.append(name)
        return [{"species": "duiker", "confidence": np.float32(0.9), "bbox": [1, 1, 5, 5]}]


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        for i in range(5):
            Image.new("RGB", (16, 16)).save(self.dir / f"img{i}.jpg")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_stop_then_continue(self):
        first = Fake(crash_on="img3.jpg")
        with self.assertRaises(RuntimeError):
            C.extension_batch_classification(str(self.dir), first, 0.2, run_key=KEY)
        self.assertEqual(first.seen, ["img0.jpg", "img1.jpg", "img2.jpg"])
        self.assertTrue((self.dir / C.PROGRESS_FILE).exists())
        self.assertFalse((self.dir / "detections.json").exists())
        self.assertEqual(len(list((self.dir / "detections").iterdir())), 3)   # annotated as it went

        second = Fake()
        out = C.extension_batch_classification(str(self.dir), second, 0.2, run_key=KEY)
        self.assertEqual(second.seen, ["img3.jpg", "img4.jpg"])            # only the rest
        self.assertEqual(len(out), 5)
        saved = json.loads((self.dir / "detections.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(e["media"] for e in saved.values()), [f"img{i}" for i in range(5)])
        self.assertFalse((self.dir / C.PROGRESS_FILE).exists())

    def test_other_settings_start_again(self):
        with self.assertRaises(RuntimeError):
            C.extension_batch_classification(str(self.dir), Fake(crash_on="img2.jpg"), 0.2, run_key=KEY)
        again = Fake()
        C.extension_batch_classification(str(self.dir), again, 0.5, run_key=dict(KEY, conf=0.5))
        self.assertEqual(len(again.seen), 5)

    def test_line_cut_by_a_crash_is_ignored(self):
        with self.assertRaises(RuntimeError):
            C.extension_batch_classification(str(self.dir), Fake(crash_on="img2.jpg"), 0.2, run_key=KEY)
        with open(self.dir / C.PROGRESS_FILE, "a", encoding="utf-8") as f:
            f.write('{"image": "img2.jpg", "detec')
        again = Fake()
        C.extension_batch_classification(str(self.dir), again, 0.2, run_key=KEY)
        self.assertEqual(again.seen, ["img2.jpg", "img3.jpg", "img4.jpg"])


if __name__ == "__main__":
    unittest.main()
