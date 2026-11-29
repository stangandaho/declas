import json
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout

import theme
from i18n import tr, translate_ui
from RowEditor import RowEditor

TAG_TYPES = ["text", "float", "integer", "date", "boolean"]
TAG_TYPE_LABELS = {"text": "Text", "float": "Decimal number", "integer": "Whole number",
                   "date": "Date", "boolean": "Yes / No"}
TAGS_CONFIG = Path(__file__).resolve().parent.parent / "config" / "custom_tags.json"


def load_tag_definitions():
    if TAGS_CONFIG.exists():
        try:
            with open(TAGS_CONFIG) as f:
                return json.load(f)
        except Exception:
            pass
    return []


def save_tag_definitions(tags):
    TAGS_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    with open(TAGS_CONFIG, "w") as f:
        json.dump(tags, f, indent=2)


def load_media_tags(folder, filename):
    """Return saved tag entries for *filename* inside *folder* as a list of dicts."""
    path = Path(folder) / "custom_tags.json"
    if not path.exists():
        return []
    try:
        with open(path) as f:
            data = json.load(f)
        val = data.get(str(filename), [])
        if isinstance(val, dict):
            return [val] if val else []
        return val if isinstance(val, list) else []
    except Exception:
        return []


def save_media_tags(folder, filename, entries):
    """Persist *entries* (list of dicts) for *filename* in folder/custom_tags.json."""
    path = Path(folder) / "custom_tags.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(path.read_text()) if path.exists() else {}
    except Exception:
        data = {}
    data[str(filename)] = entries
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


class TagsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Custom Tags")
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.setWindowModality(Qt.ApplicationModal)
        self.setMinimumSize(640, 380)
        self.resize(760, 460)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        intro = QLabel(tr("Each tag becomes a column in the report and a field in the Custom Tags "
                          "panel. Add predefined values to pick from a list; leave them empty "
                          "to type freely."))
        intro.setProperty("hint", True)
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.rows = RowEditor(
            [("Tag name", 2), ("Data type", 0), ("Predefined values (optional)", 3)],
            self.make_row,
            tr("No tags yet. Click “Add tag” to create one."),
        )
        layout.addWidget(self.rows, 1)

        btn_row = QHBoxLayout()
        add_btn = QPushButton(theme.icon("add"), tr("Add tag"))
        add_btn.clicked.connect(lambda: self.rows.add_row())
        add_btn.setAutoDefault(False)
        cancel_btn = QPushButton(tr("Cancel"))
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton(tr("Save"))
        save_btn.clicked.connect(self.save_and_close)
        save_btn.setDefault(True)
        btn_row.addWidget(add_btn)
        btn_row.addStretch()
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)
        translate_ui(self)

        for tag in load_tag_definitions():
            self.rows.add_row(tag.get("title", ""), tag.get("type", "float"),
                              ", ".join(tag.get("values", [])))

    def make_row(self, title="", type_="text", values=""):
        title_edit = QLineEdit(title)
        title_edit.setPlaceholderText(tr("e.g. Age"))
        type_combo = QComboBox()
        for key in TAG_TYPES:
            type_combo.addItem(tr(TAG_TYPE_LABELS[key]), key)
        type_combo.setCurrentIndex(max(type_combo.findData(type_), 0))
        values_edit = QLineEdit(values)
        values_edit.setPlaceholderText(tr("e.g. Adult, Juvenile"))
        return [title_edit, type_combo, values_edit]

    def save_and_close(self):
        tags = []
        for title_edit, type_combo, values_edit in self.rows.values():
            title = title_edit.text().strip()
            if not title:
                continue
            values = [v.strip() for v in values_edit.text().split(",") if v.strip()]
            tags.append({"title": title, "type": type_combo.currentData(), "values": values})
        save_tag_definitions(tags)
        self.accept()
