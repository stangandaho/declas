from pathlib import Path

from PyQt5.QtCore import Qt, QPointF, pyqtSignal
from PyQt5.QtGui import QPixmap, QPainter, QPen, QColor, QFont
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QListWidget,
                             QListWidgetItem, QFileDialog, QInputDialog, QDialogButtonBox, QSizePolicy)

import theme
from i18n import tr, translate_ui

MARKER_COLOR = QColor(220, 38, 38)


class PointCanvas(QLabel):
    """Shows a station image; a click reports its position as fractions of width and height."""

    clicked = pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pixmap_full = None
        self.points = []
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(480, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.CrossCursor)

    def set_image(self, path):
        pixmap = QPixmap(path)
        self.pixmap_full = None if pixmap.isNull() else pixmap
        self.update()
        return self.pixmap_full is not None

    def image_rect(self):
        """Where the scaled image sits inside the widget (x, y, width, height)."""
        if not self.pixmap_full:
            return None
        pw, ph = self.pixmap_full.width(), self.pixmap_full.height()
        scale = min(self.width() / pw, self.height() / ph)
        w, h = pw * scale, ph * scale
        return (self.width() - w) / 2, (self.height() - h) / 2, w, h

    def mousePressEvent(self, event):
        rect = self.image_rect()
        if not rect or event.button() != Qt.LeftButton:
            return
        x, y, w, h = rect
        xf, yf = (event.pos().x() - x) / w, (event.pos().y() - y) / h
        if 0 <= xf <= 1 and 0 <= yf <= 1:
            self.clicked.emit(xf, yf)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        rect = self.image_rect()
        if not rect:
            painter.setPen(QColor(theme.colors()["muted"]))
            painter.drawText(self.rect(), Qt.AlignCenter, tr("Choose an image of this station"))
            return
        x, y, w, h = rect
        painter.drawPixmap(int(x), int(y), int(w), int(h), self.pixmap_full)
        font = QFont(self.font())
        font.setBold(True)
        painter.setFont(font)
        for n, (xf, yf, dist) in enumerate(self.points, start=1):
            centre = QPointF(x + xf * w, y + yf * h)
            painter.setPen(QPen(Qt.white, 2))
            painter.setBrush(MARKER_COLOR)
            painter.drawEllipse(centre, 7, 7)
            label = f"{n}  {dist:g} m"
            painter.setPen(Qt.black)
            painter.drawText(centre + QPointF(11, 6), label)
            painter.setPen(Qt.white)
            painter.drawText(centre + QPointF(10, 5), label)


class ReferencePointsDialog(QDialog):
    """Mark static objects of known distance on one image of a station."""

    def __init__(self, station, data=None, start_dir="", parent=None):
        super().__init__(parent)
        data = data or {}
        self.station = station
        self.image_path = data.get("image", "")
        self.start_dir = start_dir
        self.setWindowTitle(tr("Reference points: {station}").format(station=station))
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.resize(980, 620)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        intro = QLabel(tr("Click static objects whose distance from the camera "
                          "you measured, and enter that distance.  More points give a steadier fit"))
        intro.setProperty("hint", True)
        intro.setWordWrap(True)
        layout.addWidget(intro)

        body = QHBoxLayout()
        self.canvas = PointCanvas()
        self.canvas.setProperty("card", True)
        self.canvas.clicked.connect(self.add_point)
        body.addWidget(self.canvas, 1)

        side = QVBoxLayout()
        choose = QPushButton(theme.icon("image"), tr("Choose image…"))
        choose.setAutoDefault(False)
        choose.clicked.connect(self.choose_image)
        side.addWidget(choose)
        self.point_list = QListWidget()
        self.point_list.setMinimumWidth(200)
        side.addWidget(self.point_list, 1)
        remove = QPushButton(theme.icon("delete"), tr("Remove selected"))
        remove.setAutoDefault(False)
        remove.clicked.connect(self.remove_point)
        side.addWidget(remove)
        self.count_label = QLabel()
        self.count_label.setProperty("hint", True)
        self.count_label.setWordWrap(True)
        side.addWidget(self.count_label)
        body.addLayout(side)
        layout.addLayout(body, 1)

        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)

        self.canvas.points = [list(p) for p in data.get("points", [])]
        if self.image_path and not self.canvas.set_image(self.image_path):
            self.image_path = ""
        self.refresh_list()
        translate_ui(self)
        box.button(QDialogButtonBox.Ok).setDefault(True)

    def choose_image(self):
        start = str(Path(self.image_path).parent) if self.image_path else self.start_dir
        path, _ = QFileDialog.getOpenFileName(self, tr("Choose an image of this station"), start,
                                              tr("Images") + " (*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG)")
        if path and self.canvas.set_image(path):
            self.image_path = path

    def add_point(self, xf, yf):
        dist, ok = QInputDialog.getDouble(self, tr("Reference point"),
                                          tr("Measured distance from the camera (m):"),
                                          5.0, 0.1, 500.0, 2)
        if ok:
            self.canvas.points.append([round(xf, 5), round(yf, 5), dist])
            self.refresh_list()

    def remove_point(self):
        row = self.point_list.currentRow()
        if row >= 0:
            del self.canvas.points[row]
            self.refresh_list()

    def refresh_list(self):
        self.point_list.clear()
        for n, (xf, yf, dist) in enumerate(self.canvas.points, start=1):
            self.point_list.addItem(QListWidgetItem(f"{n}.  {dist:g} m"))
        count = len(self.canvas.points)
        self.count_label.setText(
            tr("{count} point(s). At least 3 are needed for calibration.").format(count=count)
            if count < 3 else tr("{count} points.").format(count=count))
        self.canvas.update()

    def get_data(self):
        return {"image": self.image_path, "points": self.canvas.points}
