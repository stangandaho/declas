from pathlib import Path

from PyQt5.QtCore import Qt, QPointF, pyqtSignal
from PyQt5.QtGui import QPixmap, QPainter, QPen, QColor, QFont
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QListWidget,
                             QListWidgetItem, QFileDialog, QInputDialog, QDialogButtonBox, QSizePolicy,
                             QMessageBox)

import theme
from DepthCalibration import POINT_RADIUS
from i18n import tr, translate_ui

MARKER_COLOR = QColor(220, 38, 38)
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}
VIDEO_PATTERNS = " ".join(f"*{s} *{s.upper()}" for s in sorted(VIDEO_SUFFIXES))


def video_reference_frame(video_path):
    """Save an image of the video to place reference points on; its path, or None.

    Video frames are framed differently from photos (often 16:9 against 4:3), so a
    station filmed in video needs its points on a video image. One of the last frames is
    taken: a clip runs on after the trigger, so the animal has often left by then and the
    ground is clear. It goes in the video's "frames" folder, which runs skip.
    """
    import cv2
    import numpy as np
    video = Path(video_path)
    capture = cv2.VideoCapture(str(video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame = None
    for position in (max(0, total - 5), total // 2, 0):     # some files cannot seek to the very end
        capture.set(cv2.CAP_PROP_POS_FRAMES, position)
        ok, image = capture.read()
        if ok and image is not None and np.asarray(image).size:
            frame = image
            break
    capture.release()
    if frame is None:
        return None
    out = video.parent / "frames" / f"{video.stem}_reference.jpg"
    out.parent.mkdir(exist_ok=True)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        return None
    data.tofile(str(out))          # works with accented folder names, unlike cv2.imwrite
    return str(out)


class PointCanvas(QLabel):
    """Shows a station image; a click reports its position as fractions of width and height."""

    clicked = pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pixmap_full = None
        self.points = []
        self.selected = -1          # the point chosen in the list, drawn larger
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
        # The ring is the disc Declas reads around each click, at its real size
        ring = max(3.0, POINT_RADIUS * w)
        for n, (xf, yf, dist) in enumerate(self.points):
            centre = QPointF(x + xf * w, y + yf * h)
            chosen = n == self.selected
            size = ring * 2.2 if chosen else ring
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(Qt.white, 4 if chosen else 3))
            painter.drawEllipse(centre, size, size)
            painter.setPen(QPen(MARKER_COLOR, 2.5 if chosen else 1.5))
            painter.drawEllipse(centre, size, size)
            label = f"{dist:g} m"
            width = painter.fontMetrics().horizontalAdvance(label)
            # Near the right edge the label goes on the left of the point
            dx = size + 3 if centre.x() + size + 3 + width < self.width() else -(size + 3 + width)
            painter.setPen(Qt.black)
            painter.drawText(centre + QPointF(dx + 1, 6), label)
            painter.setPen(MARKER_COLOR if chosen else Qt.white)
            painter.drawText(centre + QPointF(dx, 5), label)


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
        self.point_list.currentRowChanged.connect(self.show_selected)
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
        if Path(start).name == "frames":
            start = str(Path(start).parent)
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Choose an image of this station"), start,
            tr("Images or videos") + " (*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG " + VIDEO_PATTERNS + ")")
        if path and Path(path).suffix.lower() in VIDEO_SUFFIXES:
            path = video_reference_frame(path)
            if not path:
                QMessageBox.warning(self, tr("Reference points"), tr("No image could be read from this video."))
                return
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

    def show_selected(self, row):
        self.canvas.selected = row
        self.canvas.update()

    def refresh_list(self):
        self.point_list.clear()
        for xf, yf, dist in self.canvas.points:
            self.point_list.addItem(QListWidgetItem(f"{dist:g} m"))
        self.canvas.selected = -1
        count = len(self.canvas.points)
        self.count_label.setText(
            tr("{count} point(s). At least 3 are needed for calibration.").format(count=count)
            if count < 3 else tr("{count} points.").format(count=count))
        self.canvas.update()

    def get_data(self):
        return {"image": self.image_path, "points": self.canvas.points}
