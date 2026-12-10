"""Tests for the country filter (SpeciesNet's geofence) in model_extensions/loader.py.
Run: python -m unittest discover tests"""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources"))
from model_extensions import loader  # noqa: E402
from Countries import country_code, country_label  # noqa: E402

LABELS = [
    "a;mammalia;artiodactyla;cervidae;alces;alces;moose",
    "b;mammalia;artiodactyla;bovidae;cephalophus;nigrifrons;black-fronted duiker",
    "c;aves;passeriformes;corvidae;cyanocitta;stelleri;steller's jay",
    "d;aves;passeriformes;corvidae;corvus;albus;pied crow",
    "e;;;;;;blank",
    "f;aves;passeriformes;corvidae;;;corvidae family",
]
RULES = {
    "mammalia;artiodactyla;cervidae;alces;alces": {"allow": {"CAN": [], "USA": ["AK"]}},
    "mammalia;artiodactyla;bovidae;cephalophus;nigrifrons": {"allow": {"CMR": [], "NGA": []}},
    "aves;passeriformes;corvidae;cyanocitta;stelleri": {"allow": {"USA": ["CA", "OR"]}},
    "aves;passeriformes;corvidae;;": {"block": {"NZL": [], "AUS": ["TAS"]}},
}


class Inference:
    """Scores in label order, like SpeciesNet's get_classification."""

    def __init__(self, scores):
        self.scores = scores

    def get_classification(self, crop):
        return [[name.split(";")[-1], p] for name, p in zip(LABELS, self.scores)]


class Adapter:
    pass


class CountryFilterTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        (self.dir / "labels.txt").write_text("\n".join(LABELS) + "\n", encoding="utf-8")
        (self.dir / "geofence.json").write_text(json.dumps(RULES), encoding="utf-8")
        (self.dir / "info.json").write_text(json.dumps({"classifier_labels": "labels.txt",
                                                        "geofence": "geofence.json"}), encoding="utf-8")
        self.info = {"adapter_path": str(self.dir / "adapter.py")}

    def tearDown(self):
        shutil.rmtree(self.dir)

    def keys(self):
        return loader.country_rules(self.info)[0]

    def test_rules(self):
        keys = self.keys()
        allowed = lambda i, c: loader.allowed_in(keys[i], c, RULES)  # noqa: E731
        self.assertFalse(allowed(0, "BEN"))          # moose: not in Benin
        self.assertTrue(allowed(0, "USA"))           # allowed in part of the USA: kept
        self.assertTrue(allowed(1, "CMR"))
        self.assertFalse(allowed(1, "BEN"))
        self.assertFalse(allowed(3, "NZL"))          # its family is blocked in New Zealand
        self.assertTrue(allowed(3, "AUS"))           # blocked in one Australian state only
        self.assertTrue(allowed(4, "BEN"))           # blank has no rule

    def test_best_label_found_in_the_country_wins(self):
        adapter = Adapter()
        adapter.inference = Inference([0.6, 0.1, 0.2, 0.05, 0.05, 0.0])
        loader.add_country_filter(adapter, self.info)
        best = lambda: max(adapter.inference.get_classification(None), key=lambda p: p[1])  # noqa: E731
        self.assertEqual(best()[0], "moose")         # no country: unchanged
        adapter.country = "CMR"
        self.assertEqual(best()[0], "black-fronted duiker")   # moose has no group label: best allowed
        adapter.country = "BEN"
        self.assertEqual(best()[0], "pied crow")      # duiker not in this list's Benin either

    def test_species_not_in_the_country_moves_up_to_its_family(self):
        adapter = Adapter()
        adapter.inference = Inference([0.05, 0.1, 0.6, 0.15, 0.05, 0.05])   # Steller's jay first
        loader.add_country_filter(adapter, self.info)
        adapter.country = "BEN"
        name, score = max(adapter.inference.get_classification(None), key=lambda p: p[1])
        self.assertEqual(name, "corvidae family")
        self.assertAlmostEqual(score, 0.6 + 0.15 + 0.05)     # jay + pied crow + the family itself

    def test_group_with_no_species_in_the_country_is_skipped(self):
        # Only the moose stands for the deer family here, and it is not in Benin: a
        # "cervidae family" answer would put deer in Benin, so the moose is not rolled up to it.
        lines = LABELS + ["g;mammalia;artiodactyla;cervidae;;;cervidae family"]
        (self.dir / "labels.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        adapter = Adapter()
        scores = [0.7, 0.1, 0.05, 0.05, 0.05, 0.0, 0.05]
        adapter.inference = Inference(scores)
        adapter.inference.get_classification = lambda crop: [
            [line.split(";")[-1], p] for line, p in zip(lines, scores)]
        loader.add_country_filter(adapter, self.info)
        adapter.country = "BEN"
        name, _ = max(adapter.inference.get_classification(None), key=lambda p: p[1])
        self.assertNotEqual(name, "cervidae family")
        adapter.country = "CAN"
        name, _ = max(adapter.inference.get_classification(None), key=lambda p: p[1])
        self.assertEqual(name, "moose")

    def test_model_without_country_list_is_left_alone(self):
        (self.dir / "info.json").write_text("{}", encoding="utf-8")
        adapter = Adapter()
        adapter.inference = Inference([0.6, 0.1, 0.2, 0.05, 0.05, 0.0])
        original = adapter.inference.get_classification
        loader.add_country_filter(adapter, self.info)
        self.assertEqual(adapter.inference.get_classification, original)
        self.assertFalse(loader.has_country_list(self.info))

    def test_country_names(self):
        self.assertEqual(country_code("Benin"), "BEN")
        self.assertEqual(country_code("cameroon"), "CMR")
        self.assertEqual(country_code("Atlantis"), "")
        self.assertEqual(country_label("NGA"), "Nigeria")


if __name__ == "__main__":
    unittest.main()
