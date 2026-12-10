"""Validate menu windows: create a validation set, review it blind, read the results."""

from pathlib import Path

from PyQt5.QtCore import Qt, QThread, QPointF, QRectF, QSettings, pyqtSignal
from PyQt5.QtGui import QPainter, QPen, QPixmap, QColor, QFont
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QSpinBox,
                             QDoubleSpinBox, QCheckBox, QLineEdit, QPushButton, QComboBox,
                             QCompleter, QWidget, QProgressBar, QTabWidget, QTableWidget,
                             QTableWidgetItem, QHeaderView, QMessageBox, QInputDialog,
                             QProgressDialog, QSizePolicy)

import theme
import Validation as V
from i18n import tr


def pct(value):
    return "–" if value is None else f"{value * 100:.0f}%"


def pct_ci(value, ci):
    if value is None:
        return "–"
    low, high = ci
    return f"{value * 100:.0f}%  ({low * 100:.0f}–{high * 100:.0f})"


def primary(button):
    button.setProperty("primary", True)
    button.setDefault(True)
    return button


def plain(button):
    """A button that never takes the default (filled) look when it gets the focus."""
    button.setAutoDefault(False)
    return button


# 1. New validation set

class NewSetDialog(QDialog):
    def __init__(self, population, low_available, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("New validation set"))
        self.settings = QSettings("Declas", "Declas")
        suggested = V.suggested_sample_size(population)

        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.size = QSpinBox()
        self.size.setRange(1, max(1, population))
        self.size.setValue(max(1, suggested))
        size_hint = QLabel(tr("{n} images give ±5% (95% confidence).").format(n=suggested))
        size_hint.setProperty("hint", True)
        size_hint.setWordWrap(True)

        self.low = QCheckBox(tr("Also review the least confident predictions"))
        self.low_count = QSpinBox()
        self.low_count.setRange(1, 500)
        self.low_count.setValue(20)
        self.low.setEnabled(low_available)
        self.rare = QCheckBox(tr("Also review images so each predicted label has at least 5"))

        self.reviewer = QLineEdit(self.settings.value("reviewer_name", "", type=str))
        self.blind = QCheckBox(tr("Hide the AI's answer while reviewing"))
        self.blind.setChecked(True)

        form = QFormLayout()
        form.addRow(tr("Random sample:"), self.size)
        form.addRow("", size_hint)
        low_row = QHBoxLayout()
        low_row.addWidget(self.low)
        low_row.addWidget(self.low_count)
        low_row.addStretch(1)
        form.addRow(tr("Extra images:"), low_row)
        form.addRow("", self.rare)
        form.addRow(tr("Reviewer:"), self.reviewer)
        form.addRow("", self.blind)

        create, cancel = primary(QPushButton(tr("Create and start reviewing"))), plain(QPushButton(tr("Cancel")))
        create.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(create)
        buttons.addWidget(cancel)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(buttons)
        self.setMinimumWidth(560)

    def accept(self):
        self.settings.setValue("reviewer_name", self.reviewer.text().strip())
        super().accept()

    def options(self):
        return {"size": self.size.value(),
                "low_confidence": self.low_count.value() if self.low.isChecked() else 0,
                "rare_labels": self.rare.isChecked(),
                "reviewer": self.reviewer.text().strip(),
                "blind": self.blind.isChecked()}


# 2. Review

class LabelRow(QWidget):
    def __init__(self, choices, on_remove, parent=None):
        super().__init__(parent)
        self.combo = QComboBox()
        self.combo.setEditable(True)
        self.combo.addItems(choices)
        self.combo.setCurrentIndex(-1)
        self.combo.lineEdit().setPlaceholderText(tr("Label"))
        completer = QCompleter(choices, self.combo)
        completer.setCaseSensitivity(Qt.CaseInsensitive)
        completer.setFilterMode(Qt.MatchContains)
        self.combo.setCompleter(completer)
        self.count = QSpinBox()
        self.count.setRange(1, 999)
        remove = plain(QPushButton(theme.icon("delete"), ""))
        remove.setFixedWidth(34)
        remove.setToolTip(tr("Remove this label"))
        remove.clicked.connect(lambda: on_remove(self))
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.combo, 1)
        row.addWidget(self.count)
        row.addWidget(remove)


class ReviewWindow(QDialog):
    """One image at a time; every answer is saved at once."""

    def __init__(self, root, vset, parent=None):
        super().__init__(parent)
        self.root, self.vset = root, vset
        self.setWindowTitle(tr("Validation review"))
        self.setWindowFlags(Qt.Window | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint)
        self.resize(1360, 860)
        self.blind = vset.get("blind", True)
        self.choices = vset.get("classes", [])
        self.reviewer = vset.get("reviewer", "")
        self.finished_all = False

        self.image = QLabel()
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.pixmap = None

        self.position = QLabel()
        self.bar = QProgressBar()
        self.bar.setProperty("thin", True)
        self.bar.setTextVisible(False)
        self.ai_label = QLabel()
        self.ai_label.setWordWrap(True)
        self.ai_label.setProperty("hint", True)

        self.rows_box = QVBoxLayout()
        self.rows = []
        add = plain(QPushButton(tr("Add another label")))
        add.clicked.connect(lambda: self.add_row())

        empty, unsure, skip = (plain(QPushButton(tr("Empty"))), plain(QPushButton(tr("Unsure"))),
                               plain(QPushButton(tr("Skip"))))
        empty.clicked.connect(lambda: self.save(empty=True))
        unsure.clicked.connect(lambda: self.save(unsure=True))
        skip.clicked.connect(lambda: self.save(skipped=True))
        back, nxt = plain(QPushButton(tr("Back"))), primary(QPushButton(tr("Save and next")))
        back.clicked.connect(self.go_back)
        nxt.clicked.connect(lambda: self.save())

        side = QVBoxLayout()
        side.addWidget(self.position)
        side.addWidget(self.bar)
        side.addSpacing(8)
        side.addWidget(self.ai_label)
        side.addLayout(self.rows_box)
        side.addWidget(add)
        side.addSpacing(8)
        row1 = QHBoxLayout()
        for b in (empty, unsure, skip):
            row1.addWidget(b)
        side.addLayout(row1)
        row2 = QHBoxLayout()
        row2.addWidget(back)
        row2.addWidget(nxt, 1)
        side.addLayout(row2)
        side.addStretch(1)
        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(360)

        layout = QHBoxLayout(self)
        layout.addWidget(self.image, 1)
        layout.addWidget(panel)

        items = vset["items"]
        self.index = next((i for i, it in enumerate(items) if not it.get("answer")), len(items) - 1)
        self.show_item()

    # rows
    def add_row(self, label="", count=1):
        row = LabelRow(self.choices, self.remove_row)
        if label:
            row.combo.setCurrentText(label)
        row.count.setValue(max(1, int(count or 1)))
        self.rows.append(row)
        self.rows_box.addWidget(row)
        return row

    def remove_row(self, row):
        if len(self.rows) > 1:
            self.rows.remove(row)
            row.deleteLater()
        else:
            row.combo.setCurrentIndex(-1)
            row.combo.setEditText("")
            row.count.setValue(1)

    def clear_rows(self):
        for row in self.rows:
            row.deleteLater()
        self.rows = []

    # navigation
    def show_item(self):
        items = self.vset["items"]
        it = items[self.index]
        done, total = V.progress(self.vset)
        self.position.setText(tr("Image {i} of {n}").format(i=self.index + 1, n=total))
        self.bar.setMaximum(total)
        self.bar.setValue(done)
        self.ai_label.setVisible(not self.blind)
        if not self.blind:
            labels = ", ".join(f"{p['species']} ({p['confidence']:.2f})" if p.get("confidence") is not None
                               else p["species"] for p in it.get("ai", [])) or V.EMPTY
            self.ai_label.setText(tr("AI: {labels}").format(labels=labels))

        self.clear_rows()
        answer = it.get("answer")
        if answer and answer.get("species"):
            for label, count in answer["species"].items():
                self.add_row(label, count)
        elif not answer and not self.blind and it.get("ai"):
            counts = {}
            for p in it["ai"]:
                counts[p["species"]] = counts.get(p["species"], 0) + int(p.get("count") or 1)
            for label, count in counts.items():
                self.add_row(label, count)
        else:
            self.add_row()

        self.pixmap = QPixmap(it["image"])
        self.fit_image()

    def fit_image(self):
        if self.pixmap and not self.pixmap.isNull():
            self.image.setPixmap(self.pixmap.scaled(self.image.size(), Qt.KeepAspectRatio,
                                                    Qt.SmoothTransformation))
        else:
            self.image.setText(tr("Image not found:\n{path}").format(
                path=self.vset["items"][self.index]["image"]))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_image()

    def go_back(self):
        if self.index > 0:
            self.index -= 1
            self.show_item()

    def save(self, empty=False, unsure=False, skipped=False):
        labels = {}
        for row in self.rows:
            name = row.combo.currentText().strip()
            if name:
                labels[name] = labels.get(name, 0) + row.count.value()
        if not (labels or empty or unsure or skipped):
            QMessageBox.information(self, tr("Validation review"),
                                    tr("Choose a label, or press Empty if there is no animal."))
            return
        self.vset["items"][self.index]["answer"] = V.make_answer(
            labels, empty=empty, unsure=unsure, skipped=skipped, reviewer=self.reviewer)
        V.save_set(self.root, self.vset)
        items = self.vset["items"]
        nxt = next((i for i in range(self.index + 1, len(items)) if not items[i].get("answer")),
                   next((i for i, it in enumerate(items) if not it.get("answer")), None))
        if nxt is None:
            self.finished_all = True
            QMessageBox.information(self, tr("Validation review"),
                                    tr("All images are reviewed. The results open next."))
            self.accept()
            return
        self.index = nxt
        self.show_item()


# 3. Results

class ThresholdChart(QWidget):
    """Precision, recall and F1 against the confidence threshold."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.sweep, self.current, self.recommended = [], None, None
        self.setMinimumHeight(300)

    def set_data(self, sweep, current, recommended):
        self.sweep, self.current, self.recommended = sweep, current, recommended
        self.update()

    def paintEvent(self, event):
        c = theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        left, right, top, bottom = 52, 20, 16, 44
        w, h = self.width() - left - right, self.height() - top - bottom
        if w < 50 or h < 50:
            return
        x = lambda t: left + (t - 0.05) / 0.9 * w
        y = lambda v: top + (1 - v) * h
        grid = QPen(QColor(c["border"]))
        p.setFont(QFont(self.font().family(), 8))
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            p.setPen(grid)
            p.drawLine(QPointF(left, y(v)), QPointF(left + w, y(v)))
            p.setPen(QColor(c["muted"]))
            p.drawText(QRectF(0, y(v) - 8, left - 6, 16), Qt.AlignRight | Qt.AlignVCenter, f"{v:.0%}")
        for t in (0.1, 0.3, 0.5, 0.7, 0.9):
            p.drawText(QRectF(x(t) - 20, top + h + 4, 40, 16), Qt.AlignCenter, f"{t:.1f}")
        p.drawText(QRectF(left, top + h + 22, w, 18), Qt.AlignCenter, tr("Confidence threshold"))
        for t, dash in ((self.recommended, Qt.DashLine), (self.current, Qt.SolidLine)):
            if t is not None:
                p.setPen(QPen(QColor(c["faint"]), 1, dash))
                p.drawLine(QPointF(x(t), top), QPointF(x(t), top + h))
        series = [(1, QPen(QColor(c["text"]), 2.4, Qt.SolidLine), tr("Precision")),
                  (2, QPen(QColor(c["muted"]), 2.0, Qt.DashLine), tr("Recall")),
                  (3, QPen(QColor(c["text"]), 1.4, Qt.DotLine), "F1")]
        for i, pen, name in series:
            pts = [QPointF(x(row[0]), y(row[i])) for row in self.sweep if row[i] is not None]
            p.setPen(pen)
            for a, b in zip(pts, pts[1:]):
                p.drawLine(a, b)
        metrics = p.fontMetrics()
        widths = [34 + metrics.horizontalAdvance(name) + 18 for _, _, name in series]
        lx = left + w - sum(widths)
        for (_, pen, name), width in zip(series, widths):
            p.setPen(pen)
            p.drawLine(QPointF(lx, top + 10), QPointF(lx + 26, top + 10))
            p.setPen(QColor(c["text"]))
            p.drawText(QPointF(lx + 32, top + 14), name)
            lx += width


class CompareWorker(QThread):
    progress = pyqtSignal(int, int)
    done = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, ext_info, images, device, conf=0.1, parent=None):
        super().__init__(parent)
        self.ext_info, self.images, self.device, self.conf = ext_info, images, device, conf
        self.cancelled = False

    def run(self):
        try:
            from model_extensions.loader import load_adapter
            adapter = load_adapter(self.ext_info, device=self.device)
            out = {}
            for i, path in enumerate(self.images):
                if self.cancelled:
                    return
                try:
                    dets = adapter.predict_single(path, self.conf)
                except Exception:
                    dets = []
                out[path] = [{"species": d.get("species"),
                              "confidence": None if d.get("confidence") is None else float(d["confidence"]),
                              "count": 1} for d in dets]
                self.progress.emit(i + 1, len(self.images))
            self.done.emit(out)
        except Exception as e:
            self.failed.emit(str(e))


class ResultsWindow(QDialog):
    def __init__(self, root, vset, extensions, device, parent=None):
        super().__init__(parent)
        self.root, self.vset, self.extensions, self.device = root, vset, extensions, device
        self.setWindowTitle(tr("Validation results"))
        self.setWindowFlags(Qt.Window | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint)
        self.resize(1100, 820)

        self.source = QComboBox()
        self.source.currentIndexChanged.connect(self.on_source)
        self.threshold = QDoubleSpinBox()
        self.threshold.setDecimals(2)
        self.threshold.setSingleStep(0.05)
        self.threshold.setRange(0.0, 0.95)
        self.threshold.valueChanged.connect(self.refresh)
        self.recommended_label = QLabel()
        use = plain(QPushButton(tr("Use recommended")))
        use.clicked.connect(lambda: self.recommended is not None and self.threshold.setValue(self.recommended))
        top = QHBoxLayout()
        top.addWidget(QLabel(tr("Predictions of:")))
        top.addWidget(self.source, 1)
        top.addSpacing(16)
        top.addWidget(QLabel(tr("Confidence threshold:")))
        top.addWidget(self.threshold)
        top.addWidget(self.recommended_label)
        top.addWidget(use)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)

        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.confusion = QTableWidget()
        self.confusion.setEditTriggers(QTableWidget.NoEditTriggers)
        self.confusion_note = QLabel()
        self.confusion_note.setProperty("hint", True)
        self.confusion_note.setWordWrap(True)
        conf_page = QWidget()
        conf_layout = QVBoxLayout(conf_page)
        conf_layout.addWidget(self.confusion_note)
        conf_layout.addWidget(self.confusion, 1)
        self.counts = QLabel()
        self.counts.setWordWrap(True)
        self.counts.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.chart = ThresholdChart()
        chart_note = QLabel(tr("Raising the threshold removes less confident predictions: precision "
                               "usually rises and recall falls. The dashed line marks the recommended "
                               "threshold (best F1), the solid line the one shown."))
        chart_note.setProperty("hint", True)
        chart_note.setWordWrap(True)
        chart_page = QWidget()
        chart_layout = QVBoxLayout(chart_page)
        chart_layout.addWidget(self.chart, 1)
        chart_layout.addWidget(chart_note)

        tabs = QTabWidget()
        tabs.addTab(self.table, tr("By label"))
        tabs.addTab(conf_page, tr("Confusion"))
        tabs.addTab(self.counts, tr("Counts"))
        tabs.addTab(chart_page, tr("Threshold"))

        compare = plain(QPushButton(tr("Compare another model")))
        compare.setToolTip(tr("Run another installed model on the reviewed images and compare it "
                              "with the same answers"))
        compare.clicked.connect(self.compare)
        close = plain(QPushButton(tr("Close")))
        close.clicked.connect(self.accept)
        bottom = QHBoxLayout()
        bottom.addWidget(compare)
        bottom.addStretch(1)
        bottom.addWidget(close)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.summary)
        layout.addWidget(tabs, 1)
        layout.addLayout(bottom)
        self.fill_sources()

    def fill_sources(self, select=None):
        self.source.blockSignals(True)
        self.source.clear()
        self.source.addItem(tr("The AI results saved in this folder"), "ai")
        for name in self.vset.get("models", {}):
            label = self.extensions.get(name, {}).get("manifest", {}).get("display_name", name)
            self.source.addItem(tr("Compared: {model}").format(model=label), name)
        if select:
            self.source.setCurrentIndex(max(0, self.source.findData(select)))
        self.source.blockSignals(False)
        self.on_source()

    def on_source(self, *args):
        src = self.source.currentData() or "ai"
        sweep = V.threshold_sweep(self.vset, src)
        self.sweep = sweep
        self.recommended = V.recommended_threshold(sweep)
        low = V.lowest_threshold(self.vset, src)
        self.threshold.blockSignals(True)
        self.threshold.setMinimum(low)
        self.threshold.setValue(self.recommended if self.recommended is not None else low)
        self.threshold.blockSignals(False)
        self.recommended_label.setText(tr("Recommended: {t}").format(t=f"{self.recommended:.2f}")
                                       if self.recommended is not None else "")
        self.refresh()

    def refresh(self, *args):
        src = self.source.currentData() or "ai"
        t = self.threshold.value()
        r = V.evaluate(self.vset, t, src)
        level = tr("animal, person or vehicle") if self.vset.get("level") == "category" else tr("species")
        if not r["n"]:
            self.summary.setText(tr("No reviewed image from the random sample yet."))
        else:
            self.summary.setText(
                tr("Based on <b>{n}</b> reviewed images of the random sample, compared at the level of "
                   "<b>{level}</b>. {extra} extra images were reviewed but are not counted.<br>"
                   "Overall precision <b>{p}</b> &nbsp;|&nbsp; recall <b>{r}</b> &nbsp;|&nbsp; "
                   "F1 <b>{f}</b> &nbsp;|&nbsp; images entirely right <b>{exact}</b>")
                .format(n=r["n"], level=level, extra=r["targeted_reviewed"], p=pct(r["precision"]),
                        r=pct(r["recall"]), f=pct(r["f1"]), exact=pct_ci(r["exact"], r["exact_ci"])))

        headers = [tr("Label"), tr("In the review"), tr("Predicted"), tr("Precision (95% CI)"),
                   tr("Recall (95% CI)"), "F1"]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(r["rows"]))
        classes = {V.norm(c) for c in self.vset.get("classes", [])} | {V.norm(V.EMPTY)}
        for i, row in enumerate(r["rows"]):
            label = row["label"] + ("" if row["key"] in classes or src != "ai"
                                    else "  " + tr("(not in the model)"))
            values = [label, str(row["n_true"]), str(row["n_pred"]),
                      pct_ci(row["precision"], row["precision_ci"]),
                      pct_ci(row["recall"], row["recall_ci"]), pct(row["f1"])]
            for j, value in enumerate(values):
                cell = QTableWidgetItem(value)
                if j:
                    cell.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(i, j, cell)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for j in range(1, len(headers)):
            self.table.horizontalHeader().setSectionResizeMode(j, QHeaderView.ResizeToContents)

        # Labels in the first row and column (not Qt headers, which the theme keeps narrow)
        cm = r["confusion"]
        n_labels = len(cm["keys"])
        self.confusion.clear()
        self.confusion.setRowCount(n_labels + 1)
        self.confusion.setColumnCount(n_labels + 1)
        self.confusion.horizontalHeader().setVisible(False)
        self.confusion.verticalHeader().setVisible(False)

        def label_cell(text):
            cell = QTableWidgetItem(text)
            font = cell.font()
            font.setBold(True)
            cell.setFont(font)
            return cell

        self.confusion.setItem(0, 0, QTableWidgetItem(""))
        for i, label in enumerate(cm["labels"]):
            top = label_cell(tr("AI: {label}").format(label=label))
            top.setTextAlignment(Qt.AlignCenter)
            self.confusion.setItem(0, i + 1, top)
            self.confusion.setItem(i + 1, 0, label_cell(tr("Review: {label}").format(label=label)))
        for i, a in enumerate(cm["keys"]):
            for j, b in enumerate(cm["keys"]):
                n = cm["cells"].get(f"{a}|{b}", 0)
                cell = QTableWidgetItem(str(n) if n else "")
                cell.setTextAlignment(Qt.AlignCenter)
                if n and i == j:
                    font = cell.font()
                    font.setBold(True)
                    cell.setFont(font)
                self.confusion.setItem(i + 1, j + 1, cell)
        self.confusion.resizeColumnsToContents()
        for j in range(1, n_labels + 1):    # the counts' columns a little wider than their header
            self.confusion.setColumnWidth(j, self.confusion.columnWidth(j) + 16)
        self.confusion_note.setText(
            tr("Rows: what the reviewer saw. Columns: what the AI said. Bold cells are right. "
               "{n} images with one label on each side are shown; {left} images with several labels "
               "are left out of this table (they still count in the other figures).")
            .format(n=cm["images"], left=cm["left_out"]))

        if r["count_n"]:
            self.counts.setText(
                tr("On the {n} images where the AI found exactly the right labels, it gave the right "
                   "number of animals on {exact}. The mean difference was {mae} animals per image.")
                .format(n=r["count_n"], exact=pct(r["count_exact"]), mae=f"{r['count_mae']:.2f}"))
        else:
            self.counts.setText(tr("No image yet where the AI found exactly the right labels."))
        self.chart.set_data(self.sweep, t, self.recommended)

    def compare(self):
        names = {name: info for name, info in self.extensions.items()
                 if info.get("status") == "ready"
                 and info.get("manifest", {}).get("task", "").lower() in ("detection", "classification")}
        if not names:
            QMessageBox.information(self, tr("Compare another model"),
                                    tr("No other model is installed. Add one in Models › Extensions."))
            return
        labels = {info["manifest"].get("display_name", name): name for name, info in names.items()}
        choice, ok = QInputDialog.getItem(self, tr("Compare another model"),
                                          tr("Model to run on the reviewed images:"),
                                          sorted(labels), 0, False)
        if not ok:
            return
        name = labels[choice]
        images = [it["image"] for it in self.vset["items"] if it.get("answer")]
        self.worker = CompareWorker(names[name], images, self.device)
        dialog = QProgressDialog(tr("Running {model} on {n} images").format(model=choice, n=len(images)),
                                 tr("Cancel"), 0, len(images), self)
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.canceled.connect(lambda: setattr(self.worker, "cancelled", True))
        self.worker.progress.connect(lambda done, total: dialog.setValue(done))

        def finished(predictions):
            dialog.close()
            self.vset.setdefault("models", {})[name] = {"conf": self.worker.conf,
                                                        "predictions": predictions}
            V.save_set(self.root, self.vset)
            self.fill_sources(select=name)

        def failed(message):
            dialog.close()
            QMessageBox.warning(self, tr("Compare another model"),
                                tr("The model could not run: {error}").format(error=message))

        self.worker.done.connect(finished)
        self.worker.failed.connect(failed)
        self.worker.start()
