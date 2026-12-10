"""Tests for sources/Validation.py.  Run: python -m unittest discover tests"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sources"))
import Validation as v  # noqa: E402


def item(image, ai, answer, stratum="random"):
    return {"image": image, "stratum": stratum, "ai": ai, "answer": answer}


def pred(species, conf=0.9, count=1):
    return {"species": species, "confidence": conf, "count": count}


def vset(items, level="species", run_threshold=0.1):
    return {"items": items, "level": level, "run_threshold": run_threshold, "models": {}}


class HelperTests(unittest.TestCase):
    def test_wilson_matches_known_values(self):
        low, high = v.wilson(8, 10)
        self.assertAlmostEqual(low, 0.4902, places=3)
        self.assertAlmostEqual(high, 0.9433, places=3)
        self.assertEqual(v.wilson(0, 0), (None, None))
        self.assertEqual(v.wilson(5, 5)[1], 1.0)

    def test_sample_size(self):
        self.assertEqual(v.suggested_sample_size(10**9), 385)    # +-5 %, large population
        self.assertEqual(v.suggested_sample_size(200), 132)      # finite population correction
        self.assertEqual(v.suggested_sample_size(50, margin=0.5), 4)

    def test_labels_compare_loosely(self):
        self.assertEqual(v.norm("Red_Deer"), v.norm(" red  deer "))
        self.assertEqual(v.category_of("Homo_sapiens"), "person")
        self.assertEqual(v.category_of("Roe deer"), "animal")


class MetricTests(unittest.TestCase):
    def setUp(self):
        A = v.make_answer
        self.set = vset([
            item("1", [pred("Red deer")], A({"Red deer": 1})),                    # right
            item("2", [pred("Red deer")], A({"Roe deer": 1})),                    # roe called red
            item("3", [pred("Roe deer", 0.4)], A({"Roe deer": 1})),               # right, low conf
            item("4", [], A({}, empty=True)),                                     # right empty
            item("5", [pred("Wild boar")], A({}, empty=True)),                    # false animal
            item("6", [], A({"Wild boar": 2})),                                   # missed boar
            item("7", [pred("Red deer", count=1)], A({"Red deer": 2})),           # count wrong
            item("8", [pred("Red deer")], A({}, unsure=True)),                    # left out
            item("9", [pred("Red deer")], A({"Red deer": 1}), stratum="targeted"),  # left out
            item("10", [pred("Red deer")], None),                                 # not reviewed
        ])

    def row(self, result, label):
        return next(r for r in result["rows"] if r["key"] == v.norm(label))

    def test_only_random_reviewed_items_count(self):
        r = v.evaluate(self.set, 0.1)
        self.assertEqual(r["n"], 7)
        self.assertEqual(r["targeted_reviewed"], 1)

    def test_per_label_precision_and_recall(self):
        r = v.evaluate(self.set, 0.1)
        deer = self.row(r, "Red deer")          # predicted on 1, 2, 7; true on 1, 7
        self.assertEqual((deer["tp"], deer["n_pred"], deer["n_true"]), (2, 3, 2))
        self.assertAlmostEqual(deer["precision"], 2 / 3)
        self.assertEqual(deer["recall"], 1.0)
        empty = self.row(r, v.EMPTY)            # true on 4, 5; predicted on 4, 6
        self.assertEqual((empty["tp"], empty["n_true"], empty["n_pred"]), (1, 2, 2))
        boar = self.row(r, "Wild boar")
        self.assertEqual((boar["tp"], boar["n_pred"], boar["n_true"]), (0, 1, 1))
        self.assertEqual(boar["f1"], 0.0)

    def test_overall_figures_leave_empty_out(self):
        r = v.evaluate(self.set, 0.1)
        # labels other than Empty: TP 3 (1, 3, 7), FP 2 (2 red, 5 boar), FN 2 (2 roe, 6 boar)
        self.assertAlmostEqual(r["precision"], 3 / 5)
        self.assertAlmostEqual(r["recall"], 3 / 5)
        r = v.evaluate(self.set, 0.5)       # roe deer on 3 dropped: TP 2, FP 2, FN 3
        self.assertAlmostEqual(r["precision"], 2 / 4)
        self.assertAlmostEqual(r["recall"], 2 / 5)

    def test_threshold_drops_low_confidence_labels(self):
        r = v.evaluate(self.set, 0.5)           # image 3's roe deer (0.4) becomes "empty"
        roe = self.row(r, "Roe deer")
        self.assertEqual(roe["tp"], 0)
        self.assertEqual(self.row(r, v.EMPTY)["n_pred"], 3)

    def test_exact_match_counts_and_confusion(self):
        r = v.evaluate(self.set, 0.1)
        self.assertAlmostEqual(r["exact"], 4 / 7)              # 1, 3, 4, 7
        self.assertEqual(r["count_n"], 3)                       # 1, 3, 7 (4 is empty)
        self.assertAlmostEqual(r["count_exact"], 2 / 3)
        self.assertAlmostEqual(r["count_mae"], 1 / 3)
        cells = r["confusion"]["cells"]
        self.assertEqual(cells[f"{v.norm('Roe deer')}|{v.norm('Red deer')}"], 1)
        self.assertEqual(r["confusion"]["images"], 7)

    def test_mixed_species_image_counts_once_per_label(self):
        s = vset([item("1", [pred("Red deer"), pred("Wild boar")],
                       v.make_answer({"Red deer": 1, "Wild boar": 1}))])
        r = v.evaluate(s, 0.1)
        self.assertEqual(r["precision"], 1.0)
        self.assertEqual(r["confusion"]["left_out"], 1)          # not single-label

    def test_category_level_maps_species_to_animal(self):
        s = vset([item("1", [pred("animal")], v.make_answer({"animal": 1})),
                  item("2", [pred("person")], v.make_answer({"person": 1})),
                  item("3", [pred("animal")], v.make_answer({"vehicle": 1}))], level="category")
        r = v.evaluate(s, 0.1)
        self.assertAlmostEqual(r["exact"], 2 / 3)

    def test_sweep_starts_at_the_run_threshold_and_recommends_best_f1(self):
        self.set["run_threshold"] = 0.3
        sweep = v.threshold_sweep(self.set)
        self.assertAlmostEqual(sweep[0][0], 0.3)
        self.assertEqual(v.recommended_threshold(sweep), 0.3)   # 0.4 drops a correct roe deer


class SetTests(unittest.TestCase):
    def test_create_save_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {}
            for i in range(30):
                path = root / f"IMG_{i:02d}.JPG"
                path.write_bytes(b"")
                if i % 3 == 0:
                    data[f"IMG_{i:02d}"] = {"media_path": str(path), "media_type": "image",
                                            "species": "Empty", "count": 0, "detections": []}
                else:
                    label = "Red deer" if i % 3 == 1 else "Wild boar"
                    data[f"IMG_{i:02d}_{label}"] = {
                        "media_path": str(path), "media_type": "image", "species": label, "count": 1,
                        "detections": [{"species": label, "confidence": 0.3 + i / 100},
                                       {"species": label, "confidence": 0.99, "manual": True}]}
            (root / "detections.json").write_text(json.dumps(data), encoding="utf-8")

            s = v.create_set(root, 10, seed=7, low_confidence=3, rare_labels=True)
            again = v.create_set(root, 10, seed=7, low_confidence=3, rare_labels=True)
            self.assertEqual([i["image"] for i in s["items"]], [i["image"] for i in again["items"]])
            self.assertEqual(sum(i["stratum"] == "random" for i in s["items"]), 10)
            self.assertEqual(s["population"], 30)
            self.assertEqual(s["run_threshold"], 0.3)
            self.assertEqual(s["level"], "species")
            # hand-drawn boxes are not the AI's answer
            self.assertTrue(all(len(i["ai"]) <= 1 for i in s["items"]))

            s["items"][0]["answer"] = v.make_answer({"Red deer": 1})
            v.save_set(root, s)
            self.assertEqual(v.progress(v.load_set(root)), (1, len(s["items"])))


if __name__ == "__main__":
    unittest.main()
