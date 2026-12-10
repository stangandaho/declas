"""Scan model_extensions/ at startup and dynamically load adapters."""

import importlib.util
import sys
import json
from pathlib import Path

# In a packaged build sys._MEIPASS points to _internal/; adapters and weights
# both live under _internal/model_extensions/<name>/.
if getattr(sys, 'frozen', False):
    BUNDLED_DIR = Path(sys._MEIPASS) / "model_extensions"
else:
    BUNDLED_DIR = Path(__file__).parent

DECLAS_ROOT = BUNDLED_DIR.parent
if str(DECLAS_ROOT) not in sys.path:
    sys.path.insert(0, str(DECLAS_ROOT))


def scan_extensions() -> dict:
    """Return metadata for every installed extension.

    Scans BUNDLED_DIR for manifest.json files. Weights are expected in the
    same directory (downloaded there by download_extension).

    Returns
    -------
    dict keyed by extension name:
        {
            "manifest":      dict,
            "adapter_path":  str,
            "weights_path":  str | None,
            "status":        "ready" | "missing_weights" | "missing_adapter" | "bad_manifest"
        }
    """
    installed = {}

    for manifest_path in sorted(BUNDLED_DIR.glob("*/manifest.json")):
        name = manifest_path.parent.name
        if name.startswith("_"):
            continue

        ext_dir = BUNDLED_DIR / name

        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            installed[name] = {"manifest": {}, "status": "bad_manifest"}
            continue

        adapter_name = manifest.get("adapter", "adapter.py")
        adapter_file = ext_dir / adapter_name
        if not adapter_file.exists():
            installed[name] = {"manifest": manifest, "status": "missing_adapter"}
            continue

        model_filename = manifest.get("model_file", "")
        weights_file   = None
        weights_ready  = False

        if model_filename:
            candidate = ext_dir / model_filename
            # Extensions may need extra files besides the main weights ("files": {name: url})
            extras_ready = all((ext_dir / f).exists() for f in manifest.get("files", {}))
            if candidate.exists() and extras_ready:
                weights_file  = candidate
                weights_ready = True
        else:
            # Adapter-only extension (e.g. uses HuggingFace cache) — always ready
            weights_ready = True

        installed[name] = {
            "manifest":     manifest,
            "adapter_path": str(adapter_file),
            "weights_path": str(weights_file) if weights_ready else None,
            "status":       "ready" if weights_ready else "missing_weights",
        }

    return installed


FAST_DETECTOR = "megadetector_6b"


def fast_detector_weights(extensions=None):
    """MegaDetector 6b weights if that extension is installed and ready, else None."""
    info = (scan_extensions() if extensions is None else extensions).get(FAST_DETECTOR, {})
    return info.get("weights_path") if info.get("status") == "ready" else None


class FastMegaDetector:
    """MegaDetector 6b behind the MegaDetector 5 calls inference_bridge.py makes.

    The bridge calls single_image_detection(transformed image, img_size, img_path, conf_thres)
    and reads result["detections"].xyxy / .confidence / .class_id; the classes are the same
    (0 animal, 1 person, 2 vehicle).
    """

    def __init__(self, weights_path, device):
        from ultralytics import YOLO
        self.model = YOLO(str(weights_path))
        self.device = device

    def single_image_detection(self, img, img_size=None, img_path=None, conf_thres=0.2, **kwargs):
        import numpy as np
        from types import SimpleNamespace
        result = self.model.predict(source=np.ascontiguousarray(img[..., ::-1]),   # RGB in, Ultralytics wants BGR
                                    conf=conf_thres, device=self.device, verbose=False)[0]
        boxes = result.boxes
        return {"detections": SimpleNamespace(xyxy=boxes.xyxy.cpu().numpy(),
                                              confidence=boxes.conf.cpu().numpy(),
                                              class_id=boxes.cls.cpu().numpy().astype(int))}


def country_rules(extension_info):
    """(taxonomy key per label, geofence rules) for a model shipping a country list, else None.

    The model's info.json names the labels file ("classifier_labels") and the country
    list ("geofence"), as SpeciesNet does. Label lines read
    "id;class;order;family;genus;species;common name", in the classifier's output order.
    """
    folder = Path(extension_info.get("adapter_path") or ".").parent
    try:
        info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        rules = json.loads((folder / info["geofence"]).read_text(encoding="utf-8"))
        lines = (folder / info["classifier_labels"]).read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError, KeyError, TypeError):
        return None
    keys = [";".join((line.split(";") + [""] * 6)[1:6]) for line in lines if line.strip()]
    return keys, rules


def allowed_in(key, country, rules):
    """False if the label or one of its parent groups is not found in the country.

    A rule "allow" lists the only countries where a group occurs; "block" lists countries
    where it does not (a non-empty list there names provinces only, so the country is kept).
    """
    parts = key.split(";")
    for depth in range(1, len(parts) + 1):
        if not parts[depth - 1]:
            break
        rule = rules.get(";".join(parts[:depth] + [""] * (len(parts) - depth)), {})
        if "allow" in rule and country not in rule["allow"]:
            return False
        if rule.get("block", {}).get(country) == []:
            return False
    return True


def add_country_filter(adapter, extension_info):
    """Keep only the labels found in adapter.country (set before each run) when the model
    ships a country list.

    As SpeciesNet does: if the best label is not found in the country, the answer moves up
    to its genus, then family, order and class (the first of them that is a label found
    there), with the scores of everything in that group added up. Steller's jay 0.68 in
    Benin becomes "corvidae family" with at least 0.68, not an unrelated label at 0.05.
    """
    found = country_rules(extension_info)
    inference = getattr(adapter, "inference", None)
    if not found or inference is None or not hasattr(inference, "get_classification"):
        return
    keys, rules = found
    index = {key: i for i, key in enumerate(keys)}
    everywhere = max((len(rule.get("allow", ())) for rule in rules.values()), default=0) or 1
    masks = {}
    original = inference.get_classification

    def get_classification(crop):
        scores = original(crop)
        country = getattr(adapter, "country", None)
        if not country or len(scores) != len(keys):
            return scores
        if country not in masks:
            mask = [allowed_in(key, country, rules) for key in keys]
            # A group (genus, family...) counts as found in the country only if one of its
            # species is: the country list has no rule against bears or deer in Benin.
            # Species allowed in every country (domestic animals, but also placeholders such
            # as the grizzly bear) say nothing about the country and are not counted.
            species = [key.split(";") for key, ok in zip(keys, mask)
                       if ok and key.split(";")[-1] and len(rules.get(key, {}).get("allow", ())) < everywhere]
            for i, key in enumerate(keys):
                parts = key.split(";")
                if mask[i] and all(parts[:1]) and not parts[-1]:
                    depth = next(d for d in range(len(parts), 0, -1) if parts[d - 1])
                    mask[i] = any(s[:depth] == parts[:depth] for s in species)
            masks[country] = mask
        mask = masks[country]
        kept = [list(score) for score, ok in zip(scores, mask) if ok]
        top = max(range(len(scores)), key=lambda i: scores[i][1])
        if mask[top] or not kept:
            return kept or scores
        parts = keys[top].split(";")
        for depth in range(len(parts) - 1, 0, -1):          # genus, family, order, class
            group = parts[:depth]
            j = index.get(";".join(group + [""] * (len(parts) - depth)))
            if j is None or not mask[j] or not all(group):
                continue
            total = sum(score[1] for key, score in zip(keys, scores) if key.split(";")[:depth] == group)
            return [[scores[j][0], total]] + [s for s, key, ok in zip(scores, keys, mask)
                                             if ok and key.split(";")[:depth] != group]
        return kept

    inference.get_classification = get_classification
    adapter.country = None


def has_country_list(extension_info):
    """True if the model's info.json names a country list (cheap: the list is not read)."""
    folder = Path(extension_info.get("adapter_path") or ".").parent
    try:
        info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(info.get("geofence")) and (folder / info["geofence"]).exists()


def load_adapter(extension_info: dict, device: str = "cpu", fast_detector=None):
    """Instantiate and load the adapter described by extension_info.

    Parameters
    ----------
    extension_info : one entry from scan_extensions()
    device : "cpu" or "cuda"
    fast_detector : MegaDetector 6b weights; models that find animals with MegaDetector 5
        (through inference_bridge.py) then use it instead. Other models ignore it.

    Returns
    -------
    ModelAdapter instance with load() already called.
    """
    from model_extensions.base import ModelAdapter

    adapter_path = extension_info["adapter_path"]
    weights_path = extension_info["weights_path"]
    manifest     = extension_info["manifest"]

    spec   = importlib.util.spec_from_file_location("ext_adapter", adapter_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    adapter_cls = None
    for attr_name in dir(module):
        attr = getattr(module, attr_name)
        try:
            if (isinstance(attr, type)
                    and issubclass(attr, ModelAdapter)
                    and attr is not ModelAdapter):
                adapter_cls = attr
                break
        except TypeError:
            continue

    if adapter_cls is None:
        raise RuntimeError(
            f"No ModelAdapter subclass found in {adapter_path}.\n"
            "Make sure your adapter.py defines a class that inherits from ModelAdapter."
        )

    adapter          = adapter_cls()
    adapter.manifest = manifest
    bridge_globals = getattr(adapter_cls.load, "__globals__", {})
    if fast_detector and "load_megadetector" in bridge_globals:
        original = bridge_globals["load_megadetector"]
        bridge_globals["load_megadetector"] = lambda dev: (FastMegaDetector(fast_detector, dev), lambda arr: arr)
        try:
            adapter.load(weights_path, device)
        finally:
            bridge_globals["load_megadetector"] = original
    else:
        adapter.load(weights_path, device)
    add_country_filter(adapter, extension_info)
    return adapter
