"""Apply the corrections made on one image to other images ("Batch change").

The copy works on the detections.json data:
- species and counts: each target gets the source's species and counts; its own
  boxes are kept, relabelled when the source has a single species, otherwise
  kept for the species they already had;
- hand-drawn boxes: copies of the source's manual boxes are added (useful for a
  fixed camera, where an animal stays in the same place across a sequence);
- temperature: the source's temperature replaces the target's.
Every target keeps its own metadata (date, time, GPS...).
"""

import copy
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QLabel, QCheckBox, QDialogButtonBox)

from i18n import tr

EMPTY = "Empty"


def image_entries(data, image_path):
    """Entries of *data* that belong to *image_path*, keyed as in the file."""
    image_path = Path(image_path)
    stem = image_path.stem
    found = {}
    for key, entry in data.items():
        if not isinstance(entry, dict):
            continue
        media = entry.get("media_path")
        if media:
            if Path(media).name == image_path.name:
                found[key] = entry
        elif key == stem or key.startswith(stem + "_") or key.startswith(stem + "-"):
            found[key] = entry
    return found


def source_summary(data, source):
    """What the source image offers to copy."""
    entries = image_entries(data, source)
    species = [e for e in entries.values() if e.get("species")]
    manual = [d for e in entries.values() for d in (e.get("detections") or []) if d.get("manual")]
    temperature = next((e.get("temperature_c") for e in entries.values()
                        if e.get("temperature_c") is not None), None)
    return {"species": species, "manual_boxes": manual, "temperature": temperature}


def new_entry(template, target, species, count, make_entry):
    """An entry for *target*: a copy of one of its own entries when it has one
    (keeps its metadata), otherwise a fresh one built by make_entry."""
    if template is not None:
        entry = copy.deepcopy(template)
    else:
        entry = make_entry(target, species, count)
    entry["species"] = species
    entry["category"] = species
    entry["count"] = int(count)
    entry["media_path"] = str(target)
    entry["detections"] = []
    return entry


def apply_to_target(data, source, target, options, make_entry):
    """Copy the chosen corrections of *source* onto *target* inside *data*.

    options: dict with booleans "species", "boxes", "temperature".
    make_entry(path, species, count) builds a fresh entry (with the target's metadata).
    Returns True when *data* changed.
    """
    target = Path(target)
    before = copy.deepcopy(image_entries(data, target))
    src_entries = list(image_entries(data, source).values())
    old_entries = list(before.values())
    old_boxes = [d for e in old_entries for d in (e.get("detections") or [])]
    temperature_fields = {}
    if options.get("temperature"):
        temperature_fields = {"temperature_c": next((e.get("temperature_c") for e in src_entries
                                                     if e.get("temperature_c") is not None), None),
                              "temperature_source": "manual", "ocr_flag": None}

    if options.get("species"):
        src_species = [e for e in src_entries if e.get("species")]
        if not src_species:
            return False
        single = len(src_species) == 1
        rebuilt = {}
        for src in src_species:
            name = src["species"]
            template = next((e for e in old_entries if e.get("species") == name),
                            old_entries[0] if old_entries else None)
            entry = new_entry(template, target, name, src.get("count") or 0, make_entry)
            if name != EMPTY:
                for det in old_boxes:
                    if single or det.get("species") == name:
                        det = copy.deepcopy(det)
                        det["species"] = name
                        entry["detections"].append(det)
            rebuilt[f"{target.stem}_{name}"] = entry
        for key in before:
            data.pop(key, None)
        data.update(rebuilt)

    if options.get("boxes"):
        for box in (d for e in src_entries for d in (e.get("detections") or []) if d.get("manual")):
            name = box.get("species") or ""
            current = image_entries(data, target)
            key = next((k for k, e in current.items() if e.get("species") == name), None)
            if key is None:
                for k, e in current.items():        # a real annotation replaces a blank record
                    if e.get("species") == EMPTY and not e.get("detections"):
                        data.pop(k)
                template = next(iter(current.values()), None)
                key = f"{target.stem}_{name}"
                data[key] = new_entry(template, target, name, 0, make_entry)
            entry = data[key]
            entry.setdefault("detections", [])
            entry["detections"].append(copy.deepcopy(box))
            if not options.get("species"):
                entry["count"] = int(entry.get("count") or 0) + 1

    if temperature_fields:
        for entry in image_entries(data, target).values():
            entry.update(temperature_fields)

    return image_entries(data, target) != before


def target_boxes(data, target):
    return [d for e in image_entries(data, target).values() for d in (e.get("detections") or [])]


class BatchChangeDialog(QDialog):
    """Choose which corrections of the open image to copy to the selected images."""

    def __init__(self, source_name, count, summary, has_tags, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Batch change"))
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        if count == 1:
            text = tr("Copy the corrections of {name} to the selected image.\n"
                      "Its current values for the checked items are replaced.")
        else:
            text = tr("Copy the corrections of {name} to {n} selected images.\n"
                      "Their current values for the checked items are replaced.")
        intro = QLabel(text.format(name=source_name, n=count))
        intro.setWordWrap(True)
        layout.addWidget(intro)

        species = ", ".join(f"{e['species']} ({e.get('count') or 0})" for e in summary["species"])
        self.species = QCheckBox(tr("Species and counts") + (f": {species}" if species else ""))
        self.species.setEnabled(bool(summary["species"]))
        self.species.setChecked(bool(summary["species"]))

        self.tags = QCheckBox(tr("Custom tags"))
        self.tags.setEnabled(has_tags)
        self.tags.setChecked(has_tags)

        n_boxes = len(summary["manual_boxes"])
        self.boxes = QCheckBox(tr("Hand-drawn boxes ({n})").format(n=n_boxes))
        self.boxes.setToolTip(tr("Useful for a fixed camera, where the animal stays in the same place"))
        self.boxes.setEnabled(n_boxes > 0)

        temp = summary["temperature"]
        self.temperature = QCheckBox(tr("Temperature") + (f": {temp:g} °C" if temp is not None else ""))
        self.temperature.setEnabled(temp is not None)

        for box in (self.species, self.tags, self.boxes, self.temperature):
            layout.addWidget(box)

        note = QLabel(tr("You can undo this with Undo (Ctrl+Z)."))
        note.setProperty("muted", True)
        layout.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(tr("Apply"))
        buttons.button(QDialogButtonBox.Cancel).setText(tr("Cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        for box in (self.species, self.tags, self.boxes, self.temperature):
            box.toggled.connect(lambda checked: buttons.button(QDialogButtonBox.Ok).setEnabled(
                any(b.isChecked() for b in (self.species, self.tags, self.boxes, self.temperature))))

    def options(self):
        return {"species": self.species.isChecked(), "tags": self.tags.isChecked(),
                "boxes": self.boxes.isChecked(), "temperature": self.temperature.isChecked()}
