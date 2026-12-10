"""Validation: how accurate the AI is on the user's own images.

A validation set is a sample of analysed images that a person labels again, without seeing
the AI's answer (blind review). Comparing the two gives per-label precision and recall with
95% Wilson intervals, a confusion matrix, count accuracy and the best confidence threshold.

Only the random part of the sample enters the accuracy figures: targeted images (low
confidence, rare labels) would bias them, so they are reviewed but reported apart.
Everything is stored in validation.json in the validated folder; detections.json is
never changed.
"""

import json
import math
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

VALIDATION_FILE = "validation.json"
EMPTY = "Empty"
CATEGORIES = ("animal", "person", "vehicle")       # what a detector alone can tell
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]


def norm(label):
    """Labels compare without case, underscores or extra spaces ('Red_Deer' = 'red deer')."""
    return " ".join(str(label or "").replace("_", " ").split()).casefold()


def category_of(label):
    """The detector category a label falls under."""
    key = norm(label)
    if key in ("person", "human", "homo sapiens"):
        return "person"
    if key == "vehicle":
        return "vehicle"
    return "animal"


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n, or (None, None) when n = 0."""
    if n == 0:
        return None, None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def suggested_sample_size(population, margin=0.05, z=1.96):
    """Images needed for a proportion within +-margin (worst case p = 0.5), finite population."""
    if population <= 0:
        return 0
    n0 = z * z * 0.25 / (margin * margin)
    return min(population, math.ceil(n0 / (1 + (n0 - 1) / population)))


# Predictions

def collect_predictions(root):
    """{image path: [{"species", "confidence", "count"}, ...]} for every analysed image under root.

    Boxes drawn by hand are left out: they are not the AI's answer. An image without any
    prediction is in the result with an empty list (the AI called it empty).
    """
    root = Path(root)
    images = {}
    for json_path in sorted(root.rglob("detections.json")):
        if "frames" in json_path.parts:
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for entry in data.values():
            if not isinstance(entry, dict) or entry.get("media_type", "image") != "image":
                continue
            path = Path(entry.get("media_path") or "")
            if not path.name:
                continue
            if not path.exists():
                path = json_path.parent / path.name
            preds = images.setdefault(str(path), [])
            boxes = [d for d in entry.get("detections") or [] if not d.get("manual")]
            for det in boxes:
                conf = det.get("confidence")
                preds.append({"species": det.get("species") or entry.get("species"),
                              "confidence": None if conf is None else float(conf), "count": 1})
            if not entry.get("detections") and int(entry.get("count") or 0) > 0 \
                    and entry.get("species") not in (None, "", EMPTY):
                preds.append({"species": entry["species"], "confidence": None,
                              "count": int(entry["count"])})
    return images


def is_category_level(predictions):
    """True when the AI only says animal / person / vehicle (a detector without a classifier)."""
    labels = {norm(p["species"]) for preds in predictions.values() for p in preds}
    return bool(labels) and labels <= set(CATEGORIES)


def label_choices(predictions, model_classes=()):
    """Labels offered to the reviewer: predicted ones first (most frequent first), then the model's."""
    counts = Counter()
    shown = {}
    for preds in predictions.values():
        for p in preds:
            shown.setdefault(norm(p["species"]), p["species"])
            counts[norm(p["species"])] += 1
    for c in model_classes or ():
        shown.setdefault(norm(c), c)
    ordered = sorted(shown, key=lambda k: (-counts[k], shown[k].casefold()))
    return [shown[k] for k in ordered if k != norm(EMPTY)]


# The validation set

def create_set(root, size, seed=None, low_confidence=0, rare_labels=False, model="",
               model_classes=(), blind=True, reviewer=""):
    root = Path(root)
    predictions = collect_predictions(root)
    images = sorted(predictions)
    seed = random.randrange(1, 10**6) if seed is None else seed
    rng = random.Random(seed)
    chosen = rng.sample(images, min(size, len(images)))
    items = [{"image": p, "stratum": "random"} for p in chosen]
    taken = set(chosen)

    if low_confidence:
        def lowest(p):
            confs = [x["confidence"] for x in predictions[p] if x["confidence"] is not None]
            return min(confs) if confs else 2.0
        rest = sorted((p for p in images if p not in taken and predictions[p]), key=lowest)
        for p in rest[:low_confidence]:
            items.append({"image": p, "stratum": "targeted", "reason": "low confidence"})
            taken.add(p)

    if rare_labels:   # each predicted label gets at least 5 images to review
        per_label = Counter(norm(x["species"]) for it in items for x in predictions[it["image"]])
        for label in sorted({norm(x["species"]) for p in images for x in predictions[p]}):
            missing = 5 - per_label[label]
            pool = [p for p in images if p not in taken
                    and any(norm(x["species"]) == label for x in predictions[p])]
            for p in rng.sample(pool, min(max(0, missing), len(pool))):
                items.append({"image": p, "stratum": "targeted", "reason": "rare label"})
                taken.add(p)

    for it in items:
        it["ai"] = predictions[it["image"]]
        it["answer"] = None
    confs = [x["confidence"] for preds in predictions.values() for x in preds
             if x["confidence"] is not None]
    return {
        "version": 1,
        "created": datetime.now().isoformat(timespec="seconds"),
        "root": str(root),
        "seed": seed,
        "model": model,
        "level": "category" if is_category_level(predictions) else "species",
        "classes": list(CATEGORIES) if is_category_level(predictions)
                   else label_choices(predictions, model_classes),
        "blind": blind,
        "reviewer": reviewer,
        "population": len(images),
        "run_threshold": math.floor(min(confs) * 20) / 20 if confs else 0.0,
        "items": items,
        "models": {},
    }


def set_path(root):
    return Path(root) / VALIDATION_FILE


def load_set(root):
    path = set_path(root)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_set(root, vset):
    """Write atomically, so an interrupted save never leaves a broken file."""
    path = set_path(root)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(vset, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def make_answer(species_counts, empty=False, unsure=False, skipped=False, reviewer=""):
    return {"species": {} if (empty or skipped or unsure) else dict(species_counts),
            "empty": bool(empty), "unsure": bool(unsure), "skipped": bool(skipped),
            "reviewer": reviewer, "time": datetime.now().isoformat(timespec="seconds")}


def progress(vset):
    """(reviewed, total)."""
    items = vset.get("items", [])
    return sum(1 for it in items if it.get("answer")), len(items)


# Metrics

def predictions_for(vset, source):
    """{image: predictions} of the AI run ("ai") or of a compared model."""
    if source == "ai":
        return {it["image"]: it.get("ai", []) for it in vset["items"]}
    return vset.get("models", {}).get(source, {}).get("predictions", {})


def predicted_labels(preds, threshold, level):
    """{label key: (shown label, count)} the AI gives at this threshold; EMPTY if nothing is left."""
    out = {}
    for p in preds:
        conf = p.get("confidence")
        if conf is not None and conf < threshold:
            continue
        label = category_of(p["species"]) if level == "category" else p["species"]
        key = norm(label)
        shown, count = out.get(key, (label, 0))
        out[key] = (shown, count + int(p.get("count") or 1))
    return out or {norm(EMPTY): (EMPTY, 0)}


def true_labels(answer, level):
    if answer.get("empty") or not answer.get("species"):
        return {norm(EMPTY): (EMPTY, 0)}
    out = {}
    for label, count in answer["species"].items():
        label = category_of(label) if level == "category" else label
        key = norm(label)
        shown, n = out.get(key, (label, 0))
        out[key] = (shown, n + int(count or 1))
    return out


def scored_items(vset, source="ai"):
    """Random-sample items with a usable answer (not unsure, not skipped) and a prediction."""
    preds = predictions_for(vset, source)
    return [(it, preds[it["image"]]) for it in vset["items"]
            if it.get("stratum") == "random" and it.get("answer")
            and not it["answer"].get("unsure") and not it["answer"].get("skipped")
            and it["image"] in preds]


def evaluate(vset, threshold, source="ai"):
    level = vset.get("level", "species")
    items = scored_items(vset, source)
    tp, fp, fn, shown = Counter(), Counter(), Counter(), {}
    exact = 0
    confusion, single = Counter(), 0
    count_hits, count_errors = 0, []
    for it, preds in items:
        truth = true_labels(it["answer"], level)
        pred = predicted_labels(preds, threshold, level)
        for key, (label, _) in list(truth.items()) + list(pred.items()):
            shown.setdefault(key, label)
        for key in truth:
            (tp if key in pred else fn)[key] += 1
        for key in pred:
            if key not in truth:
                fp[key] += 1
        if set(truth) == set(pred):
            exact += 1
            if norm(EMPTY) not in truth:
                n_true = sum(c for _, c in truth.values())
                n_pred = sum(c for _, c in pred.values())
                count_hits += n_true == n_pred
                count_errors.append(abs(n_true - n_pred))
        if len(truth) == 1 and len(pred) == 1:
            confusion[(next(iter(truth)), next(iter(pred)))] += 1
            single += 1

    rows = []
    for key in sorted(shown, key=lambda k: (-(tp[k] + fn[k]), shown[k].casefold())):
        n_true, n_pred = tp[key] + fn[key], tp[key] + fp[key]
        precision = tp[key] / n_pred if n_pred else None
        recall = tp[key] / n_true if n_true else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision and recall else (0.0 if n_true and n_pred else None))
        rows.append({"label": shown[key], "key": key, "n_true": n_true, "n_pred": n_pred,
                     "tp": tp[key], "precision": precision, "precision_ci": wilson(tp[key], n_pred),
                     "recall": recall, "recall_ci": wilson(tp[key], n_true), "f1": f1})
    # Overall figures are about animals (and people, vehicles): "Empty" has its own row.
    # Counting it here would make precision equal recall whenever images carry one label.
    labels = [k for k in shown if k != norm(EMPTY)]
    TP, FP, FN = (sum(c[k] for k in labels) for c in (tp, fp, fn))
    precision = TP / (TP + FP) if TP + FP else None
    recall = TP / (TP + FN) if TP + FN else None
    targeted = sum(1 for it in vset["items"] if it.get("stratum") != "random" and it.get("answer"))
    return {
        "threshold": threshold, "n": len(items), "targeted_reviewed": targeted,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision and recall else None,
        "exact": exact / len(items) if items else None, "exact_ci": wilson(exact, len(items)),
        "rows": rows,
        "confusion": {"labels": [shown[k] for k in sorted({a for a, _ in confusion} | {b for _, b in confusion},
                                                        key=lambda k: shown[k].casefold())],
                      "keys": sorted({a for a, _ in confusion} | {b for _, b in confusion},
                                     key=lambda k: shown[k].casefold()),
                      "cells": {f"{a}|{b}": v for (a, b), v in confusion.items()},
                      "images": single, "left_out": len(items) - single},
        "count_exact": count_hits / len(count_errors) if count_errors else None,
        "count_mae": sum(count_errors) / len(count_errors) if count_errors else None,
        "count_n": len(count_errors),
    }


def lowest_threshold(vset, source="ai"):
    """Below this the run kept nothing, so lower thresholds cannot be evaluated."""
    if source == "ai":
        return vset.get("run_threshold", 0.0)
    return vset.get("models", {}).get(source, {}).get("conf", 0.0)


def threshold_sweep(vset, source="ai"):
    """[(threshold, precision, recall, f1)] from the run's own threshold up."""
    low = lowest_threshold(vset, source)
    out = []
    for t in THRESHOLDS:
        if t + 1e-9 < low:
            continue
        r = evaluate(vset, t, source)
        out.append((t, r["precision"], r["recall"], r["f1"]))
    return out


def recommended_threshold(sweep):
    """The threshold with the best overall F1 (the lowest one if several tie)."""
    scored = [(f1, -t) for t, _, _, f1 in sweep if f1 is not None]
    return -max(scored)[1] if scored else None
