"""Temperature extraction in the background, the OCR model download, and the
dialog to draw a camera's info strip when it cannot be found automatically."""

import json
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, QRect, QPoint, pyqtSignal
from PyQt5.QtGui import QPainter, QPen, QColor
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QLabel, QDialogButtonBox, QMessageBox,
                             QProgressDialog)

import StripOCR
from i18n import tr, translate_ui
from ReferencePoints import PointCanvas

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV", ".MKV")


def source_media(entry):
    """The file to read: the image itself, or for a video frame the first frame of its video."""
    path = Path(entry.get("media_path", ""))
    if entry.get("media_type") != "video" or path.parent.name != "frames":
        return path
    stem = path.stem.rsplit("_f", 1)[0]
    for suffix in VIDEO_SUFFIXES:
        video = path.parent.parent / f"{stem}{suffix}"
        if video.exists():
            return video
    return path


class TemperatureWorker(QThread):
    progress = pyqtSignal(int, int)            # done, total
    finished_ok = pyqtSignal(str, list)        # summary, [(camera key, image path)] without a strip
    error_occurred = pyqtSignal(str)

    def __init__(self, folder, run_on_main_dir, parent=None):
        super().__init__(parent)
        self.folder = Path(folder)
        self.run_on_main_dir = run_on_main_dir
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def json_files(self):
        if self.run_on_main_dir:
            files = [self.folder / "detections.json"]
        else:
            files = [p for p in self.folder.rglob("detections.json") if "frames" not in p.parts]
        return [p for p in files if p.exists()]

    def run(self):
        try:
            from model_extensions.loader import scan_extensions, load_adapter
            reader = load_adapter(scan_extensions()[StripOCR.OCR_EXTENSION])
            work = []                          # (json path, data, entry keys per media file)
            for jsf in self.json_files():
                data = json.loads(jsf.read_text(encoding="utf-8"))
                media = {}
                for key, entry in data.items():
                    if isinstance(entry, dict) and entry.get("temperature_c") is None:
                        media.setdefault(source_media(entry), []).append(key)
                work.append((jsf, data, media))

            total = sum(len(media) for _, _, media in work)
            done, read, missing = 0, 0, []
            profiles = StripOCR.load_profiles()
            for jsf, data, media in work:
                def store(keys, result):
                    for key in keys:
                        data[key]["temperature_c"] = result["temperature_c"]
                        data[key]["temperature_source"] = "ocr" if result["temperature_c"] is not None else None
                        data[key]["ocr_raw_text"] = result["ocr_raw_text"]
                        data[key]["ocr_flag"] = result["ocr_flag"]

                retry = []      # unread before their camera's strip was learned
                for path, keys in media.items():
                    if self.cancelled:
                        break
                    first = data[keys[0]]
                    camera = StripOCR.camera_key(first.get("make"), first.get("model"))
                    had_profile = camera in profiles
                    result = StripOCR.extract_temperature(path, first.get("make"), first.get("model"),
                                                          reader, profiles)
                    if result.get("learned"):
                        profiles = StripOCR.load_profiles()
                    if result["ocr_flag"] == "no_strip":
                        missing.append((camera, str(path)))
                    if result["temperature_c"] is not None:
                        read += 1
                    elif not had_profile:
                        retry.append((path, keys, camera))
                    store(keys, result)
                    done += 1
                    self.progress.emit(done, total)

                # Night images, for example, can hide the strip's edge; once another image of
                # the camera has shown where its strip is, read them again with that strip
                for path, keys, camera in retry:
                    if self.cancelled or camera not in profiles:
                        continue
                    first = data[keys[0]]
                    result = StripOCR.extract_temperature(path, first.get("make"), first.get("model"),
                                                          reader, profiles)
                    if result["temperature_c"] is not None:
                        read += 1
                        missing = [m for m in missing if m[1] != str(path)]
                        store(keys, result)
                self.flag_jumps(data)
                jsf.write_text(json.dumps(data, indent=4), encoding="utf-8")
                if self.cancelled:
                    break

            summary = tr("Temperature read on {read} of {total} media.").format(read=read, total=total)
            if self.cancelled:
                summary = tr("Temperature extraction cancelled. ") + summary
            self.finished_ok.emit(summary, missing)
        except Exception as e:
            import traceback
            self.error_occurred.emit(tr("Temperature extraction error: {error}").format(error=e)
                                     + "\n" + traceback.format_exc())

    def flag_jumps(self, data):
        """Flag OCR readings far from the previous image of the same camera."""
        by_camera = {}
        for key, entry in data.items():
            if isinstance(entry, dict) and entry.get("temperature_source") == "ocr":
                camera = StripOCR.camera_key(entry.get("make"), entry.get("model"))
                when = f"{entry.get('date') or ''} {entry.get('time') or ''} {entry.get('media_path', '')}"
                try:
                    taken = datetime.strptime(f"{entry.get('date')} {entry.get('time')}", "%Y:%m:%d %H:%M:%S")
                except (TypeError, ValueError):
                    taken = None
                by_camera.setdefault(camera, []).append((when, key, entry["temperature_c"], taken))
        for readings in by_camera.values():
            jumps = StripOCR.flag_jumps([(when, value, taken) for when, _, value, taken in readings])
            for when, key, _, _ in readings:
                if when in jumps and not data[key].get("ocr_flag"):
                    data[key]["ocr_flag"] = "jump"


def ensure_ocr_models(parent):
    """Make sure the OCR models are installed, downloading them (with progress) if needed."""
    from model_extensions.loader import scan_extensions
    info = scan_extensions().get(StripOCR.OCR_EXTENSION, {})
    if info.get("status") == "ready":
        return True
    manifest = info.get("manifest")
    if not manifest:
        QMessageBox.warning(parent, tr("Extract temperature"),
                            tr("The text reader extension is missing from this installation."))
        return False
    answer = QMessageBox.question(
        parent, tr("Extract temperature"),
        tr("Reading the temperature needs the text reader models (about {size} MB, downloaded "
           "once). Download them now?").format(size=manifest.get("size_mb", 16)))
    if answer != QMessageBox.Yes:
        return False

    from ExtensionDialog import DownloadWorker
    dialog = QProgressDialog(tr("Downloading the text reader models…"), tr("Cancel"), 0, 0, parent)
    dialog.setWindowTitle(tr("Extract temperature"))
    dialog.setWindowModality(Qt.ApplicationModal)
    dialog.setMinimumDuration(0)
    worker = DownloadWorker(manifest)
    outcome = {"ok": False}

    def on_bytes(done, total):
        if total > 0:
            dialog.setMaximum(total)
            dialog.setValue(done)

    def on_finished(ok):
        outcome["ok"] = ok
        dialog.reset()

    worker.bytes_progress.connect(on_bytes)
    worker.progress.connect(dialog.setLabelText)
    worker.finished.connect(on_finished)
    worker.start()
    dialog.exec_()
    worker.wait()
    if not outcome["ok"]:
        QMessageBox.warning(parent, tr("Extract temperature"), tr("The download did not complete."))
    return outcome["ok"]


class StripCanvas(PointCanvas):
    """Image on which the user drags a rectangle around the info strip."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.start = self.end = None
        self.box = None                         # (x0, y0, x1, y1) as fractions

    def to_fraction(self, pos):
        x, y, w, h = self.image_rect()
        return min(max((pos.x() - x) / w, 0.0), 1.0), min(max((pos.y() - y) / h, 0.0), 1.0)

    def mousePressEvent(self, event):
        if self.image_rect() and event.button() == Qt.LeftButton:
            self.start = self.end = event.pos()

    def mouseMoveEvent(self, event):
        if self.start is not None:
            self.end = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if self.start is None:
            return
        (x0, y0), (x1, y1) = self.to_fraction(self.start), self.to_fraction(event.pos())
        self.start = self.end = None
        if abs(x1 - x0) > 0.02 and abs(y1 - y0) > 0.005:
            self.box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setPen(QPen(QColor(220, 38, 38), 2, Qt.DashLine))
        if self.start is not None:
            painter.drawRect(QRect(self.start, self.end).normalized())
        elif self.box and self.image_rect():
            x, y, w, h = self.image_rect()
            x0, y0, x1, y1 = self.box
            painter.drawRect(QRect(QPoint(int(x + x0 * w), int(y + y0 * h)),
                                   QPoint(int(x + x1 * w), int(y + y1 * h))))


class StripBoxDialog(QDialog):
    """Draw the info strip once for a camera model; it is saved as that camera's profile."""

    def __init__(self, camera, image_path, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Info strip: {camera}").format(camera=camera))
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.resize(980, 640)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        intro = QLabel(tr("Declas could not find the band of printed text (date, time, temperature) "
                          "on images from this camera. Drag a rectangle around it; it is saved and "
                          "used for every image from this camera model."))
        intro.setProperty("hint", True)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.canvas = StripCanvas()
        self.canvas.set_image(image_path)
        layout.addWidget(self.canvas, 1)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)
        translate_ui(self)
        box.button(QDialogButtonBox.Ok).setDefault(True)
