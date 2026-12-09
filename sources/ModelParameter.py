from PyQt5.QtWidgets import (QDialog, QListWidgetItem, QListWidget,
                              QVBoxLayout, QHBoxLayout, QFormLayout,
                              QTableWidget, QTableWidgetItem, QHeaderView,
                              QPushButton, QDialogButtonBox, QFileDialog, QMessageBox,
                              QLabel, QLineEdit, QDoubleSpinBox, QSpinBox, QCheckBox,
                              QComboBox, QGroupBox, QFrame, QWidget, QSizePolicy, QToolButton)
from PyQt5.QtCore import Qt, QSize, QLocale
from PyQt5.QtGui import QIcon, QDoubleValidator
from pathlib import Path
import sys, torch, csv

from sources.Bases import get_unique
from i18n import tr, translate_ui
from RowEditor import RowEditor
from ReferencePoints import ReferencePointsDialog
from DepthCalibration import PAPER_DOI
import theme

DECLAS_ROOT = Path(__file__).resolve().parent.parent
if str(DECLAS_ROOT) not in sys.path:
    sys.path.insert(0, str(DECLAS_ROOT))

try:
    from model_extensions.loader import scan_extensions
    INSTALLED_EXTENSIONS = scan_extensions()
except Exception:
    INSTALLED_EXTENSIONS = {}

# Depth model ids saved by earlier versions -> current id. The metric model was retired
# in v1.6.0 and the relative one took its short id, so "depth_anything_v2" needs no entry.
RENAMED_DEPTH_MODELS = {"depth_anything_v2_relative": "depth_anything_v2"}


DECLAS_ROOT = Path(__file__).resolve().parent.parent


class FovDialog(QDialog):
    """Per station: horizontal field of view and reference points for distance calibration."""

    def __init__(self, fov_data: dict, ref_points=None, media_dir="", parent=None):
        super().__init__(parent)
        self.ref_points = dict(ref_points or {})
        self.media_dir = media_dir
        self.setWindowTitle("Stations: field of view and reference points")
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.setMinimumSize(680, 420)
        self.resize(780, 500)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        intro = QLabel(tr("Enter each station's folder name and its camera's horizontal field of "
                          "view in degrees. A single row applies "
                          "to every station. Reference points (3 or more objects at measured distances) "
                          "are required: each station's images are calibrated with them."))
        intro.setProperty("hint", True)
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.rows = RowEditor([("Station", 3), ("FOV (°)", 1), ("Reference points", 2)],
                              self.make_row,
                              tr("No stations yet. Click “Add station”, or import a CSV file "
                                 "with one row per station (columns: station, fov)."))
        layout.addWidget(self.rows, 1)

        btn_bar = QHBoxLayout()
        add_btn = QPushButton(theme.icon("add"), tr("Add station"))
        add_btn.clicked.connect(lambda: self.add_row())
        upload_btn = QPushButton(theme.icon("csv"), tr("Import CSV"))
        upload_btn.setToolTip(tr("CSV with one row per station."))
        upload_btn.clicked.connect(self.upload_csv)
        add_btn.setAutoDefault(False)
        upload_btn.setAutoDefault(False)
        btn_bar.addWidget(add_btn)
        btn_bar.addWidget(upload_btn)
        btn_bar.addStretch()

        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        btn_bar.addWidget(box)
        layout.addLayout(btn_bar)

        for station in list(fov_data) + [k for k in self.ref_points if k not in fov_data]:
            fov = fov_data.get(station, "")
            self.add_row(str(station), str(fov) if fov != "" else "")
        translate_ui(self)
        box.button(QDialogButtonBox.Ok).setDefault(True)

    def make_row(self, station="", fov=""):
        station_edit = QLineEdit(station)
        station_edit.setPlaceholderText(tr("Station folder name, e.g. CAM01"))
        fov_edit = QLineEdit(fov)
        fov_edit.setPlaceholderText(tr("e.g. 55"))
        validator = QDoubleValidator(1.0, 180.0, 2)
        validator.setLocale(QLocale.c())   # '.' decimal point in every language
        fov_edit.setValidator(validator)
        points_btn = QPushButton()
        points_btn.setAutoDefault(False)
        points_btn.ref_data = self.ref_points.get(station, {})
        self.show_point_count(points_btn)
        points_btn.clicked.connect(lambda: self.edit_points(station_edit, points_btn))
        return [station_edit, fov_edit, points_btn]

    def show_point_count(self, button):
        count = len(button.ref_data.get("points", []))
        button.setText(tr("{count} point(s)").format(count=count) if count else tr("Set points…"))

    def edit_points(self, station_edit, button):
        station = station_edit.text().strip()
        if not station:
            QMessageBox.information(self, tr("Reference points"), tr("Enter the station name first."))
            return
        start = Path(self.media_dir) / station if self.media_dir else Path(self.media_dir or ".")
        if not start.is_dir():
            start = Path(self.media_dir) if self.media_dir else Path(".")
        dlg = ReferencePointsDialog(station, button.ref_data, str(start), parent=self)
        if dlg.exec_() == QDialog.Accepted:
            button.ref_data = dlg.get_data()
            self.show_point_count(button)

    def get_reference_points(self) -> dict:
        data = {}
        for station_edit, fov_edit, points_btn in self.rows.values():
            station = station_edit.text().strip()
            if station and points_btn.ref_data.get("points"):
                data[station] = points_btn.ref_data
        return data

    def add_row(self, station: str = "", fov: str = "") -> None:
        self.rows.add_row(station, fov)

    def upload_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Open CSV"), "", tr("CSV files (*.csv *.txt)"))
        if not path:
            return
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                sample = f.read(4096)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            except csv.Error:
                dialect = csv.excel
            imported = 0
            with open(path, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f, dialect=dialect)
                for raw_row in reader:
                    row = {k.strip().lower(): v for k, v in raw_row.items() if k}
                    station = (row.get("station") or row.get("site") or
                               row.get("camera") or "").strip()
                    fov = (row.get("fov") or row.get("fov_degrees") or
                           row.get("field_of_view") or row.get("hfov") or "").strip()
                    if not station:
                        vals = list(raw_row.values())
                        if vals:
                            station = str(vals[0]).strip()
                        if len(vals) > 1:
                            fov = str(vals[1]).strip()
                    if station:
                        self.add_row(station, fov)
                        imported += 1
            if imported:
                QMessageBox.information(self, tr("CSV imported"),
                                        tr("{count} station(s) loaded.").format(count=imported))
            else:
                QMessageBox.warning(self, tr("Nothing imported"),
                                    tr("No rows were found.\n\n"
                                       "Expected columns: station, fov  (or any two columns: first = station, second = FOV)."))
        except Exception as e:
            QMessageBox.warning(self, tr("Error"), tr("Could not read CSV:\n{error}").format(error=e))

    def get_fov_data(self) -> dict:
        data = {}
        for station_edit, fov_edit, points_btn in self.rows.values():
            station = station_edit.text().strip()
            fov_txt = fov_edit.text().strip().replace(",", ".")
            if station and fov_txt:
                try:
                    data[station] = float(fov_txt)
                except ValueError:
                    pass
        return data


class ModelParameter(QDialog):
   def __init__(self) -> None:
      super().__init__()
      self._build_ui()
      global INSTALLED_EXTENSIONS
      INSTALLED_EXTENSIONS = scan_extensions()
      icon_file = str(Path( Path(__file__).parent.parent, 'icons', 'logo.png'))
      self.setWindowIcon(QIcon(icon_file))
      self.setWindowFlags(Qt.WindowCloseButtonHint)
      self.setWindowTitle("Inference parameters")

      self.inference_param = None
      self.fov_data: dict = {}
      self.ref_points: dict = {}
      self.media_dir = ""

      # TASK
      # Visible label is translated; the saved value stays "Detection" / "Classification"
      self.task.addItem(tr("Detection"), "Detection")
      self.task.addItem(tr("Classification"), "Classification")
      self.task.setCurrentIndex(0)
      self.select_clf_model.hide()
      self.clf_model_label.hide()
      self.task.currentIndexChanged.connect(self.update_model_type_show)

      # CLASSIF OR DETECTION MODEL
      self.model_type.setDuplicatesEnabled(False)
      self.populate_model_type(self.task.currentData())
      self.task.currentIndexChanged.connect(lambda _: self.on_task_changed(self.task.currentData()))
      self.model_type.setCurrentIndex(0)

      self.select_det_model.setDuplicatesEnabled(False)
      self.select_det_model.setCurrentIndex(0)

      self.buttonBox.accepted.connect(self.save_inference_parameters)
      self.yolo_imgsz.textChanged.connect(self.yolo_imgsz_parse)

      ## Device
      DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
      if DEVICE == "cpu":
          self.yolo_device.addItem('cpu')
      else:
          self.yolo_device.addItem("cpu")
          self.yolo_device.addItem("cuda")

      self.populate_classes(self.model_type.currentData())
      self.model_type.currentIndexChanged.connect(
          lambda _: self.populate_classes(self.model_type.currentData())
      )

      # DISTANCE ESTIMATION
      self.populate_depth_models()
      self.estimate_distance.stateChanged.connect(self.toggle_distance_controls)
      self.toggle_distance_controls(Qt.Unchecked)
      self.fov_btn.setIcon(theme.icon("table"))
      self.fov_btn.clicked.connect(self.open_fov_dialog)
      translate_ui(self)
      self.buttonBox.button(QDialogButtonBox.Save).setDefault(True)

   def _build_ui(self) -> None:
      self.setMinimumWidth(540)   # height follows the content

      outer = QVBoxLayout(self)
      outer.setContentsMargins(18, 16, 18, 16)
      outer.setSpacing(12)

      form = QFormLayout()
      form.setLabelAlignment(Qt.AlignLeft)
      form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
      form.setHorizontalSpacing(16)
      form.setVerticalSpacing(10)
      outer.addLayout(form)

      # Image size
      self.label_2 = QLabel("Image size:")
      self.yolo_imgsz = QLineEdit("1920 1440")
      self.yolo_imgsz.setPlaceholderText("1200 1080")
      self.yolo_imgsz.setClearButtonEnabled(True)
      form.addRow(self.label_2, self.yolo_imgsz)

      # Confidence threshold
      tt = "Objects detected with confidence below this threshold will be disregarded"
      self.label = QLabel("Confidence threshold:")
      self.label.setToolTip(tt)
      self.yolo_conf = QDoubleSpinBox()
      self.yolo_conf.setToolTip(tt)
      self.yolo_conf.setMinimum(0.01)
      self.yolo_conf.setMaximum(1.0)
      self.yolo_conf.setSingleStep(0.01)
      self.yolo_conf.setValue(0.55)
      form.addRow(self.label, self.yolo_conf)

      # Maximum detection
      self.yolo_device_2 = QLabel("Maximum detection:")
      self.yolo_max_det = QSpinBox()
      self.yolo_max_det.setMinimum(1)
      self.yolo_max_det.setMaximum(5000)
      self.yolo_max_det.setValue(300)
      form.addRow(self.yolo_device_2, self.yolo_max_det)

      # Classes of interest
      self.yolo_device_4 = QLabel("Classes of interest:")
      self.yolo_classes = QListWidget()
      self.yolo_classes.setMinimumHeight(90)
      self.yolo_classes.setMaximumHeight(140)
      form.addRow(self.yolo_device_4, self.yolo_classes)

      # Process video + frame stride (single row)
      vid_w = QWidget()
      vid_h = QHBoxLayout(vid_w)
      vid_h.setContentsMargins(0, 0, 0, 0)
      vid_h.setSpacing(8)
      self.process_video = QCheckBox("Process video")
      self.process_video.setChecked(True)
      self.process_video.setToolTip("When checked, video files will be processed alongside images.")
      vid_h.addWidget(self.process_video)
      vid_h.addSpacing(16)
      self.yolo_device_3 = QLabel("Frame stride:")
      vid_h.addWidget(self.yolo_device_3)
      self.yolo_vid_stride = QSpinBox()
      self.yolo_vid_stride.setMinimum(1)
      self.yolo_vid_stride.setMaximum(100)
      vid_h.addWidget(self.yolo_vid_stride)
      vid_h.addStretch()
      form.addRow(vid_w)

      # Half-precision + Run on main directory
      opts_w = QWidget()
      opts_h = QHBoxLayout(opts_w)
      opts_h.setContentsMargins(0, 0, 0, 0)
      opts_h.setSpacing(16)
      self.yolo_half = QCheckBox("Half-precision")
      self.run_on_main_dir = QCheckBox("Run on main directory")
      opts_h.addWidget(self.yolo_half)
      opts_h.addWidget(self.run_on_main_dir)
      opts_h.addStretch()
      form.addRow(opts_w)

      # Temperature printed on the image (OCR), off by default
      self.extract_temperature = QCheckBox("Extract temperature")
      self.extract_temperature.setToolTip(
          "From the image info strip")
      form.addRow(self.extract_temperature)

      # Device
      self.device = QLabel("Device:")
      self.yolo_device = QComboBox()
      form.addRow(self.device, self.yolo_device)

      # Task
      self.task_label = QLabel("Task:")
      self.task = QComboBox()
      form.addRow(self.task_label, self.task)

      # Model
      self.model_type_label = QLabel("Model:")
      self.model_type = QComboBox()
      form.addRow(self.model_type_label, self.model_type)

      # Hidden combos kept for code compatibility (were off-screen in the .ui)
      self.select_clf_model = QComboBox()
      self.clf_model_label = QLabel()
      self.select_det_model = QComboBox()
      self.det_model_label = QLabel()
      self.select_det_model.hide()
      self.det_model_label.hide()

      # Distance estimation group
      self.dist_group = QGroupBox()
      dist_v = QVBoxLayout(self.dist_group)
      dist_head = QHBoxLayout()
      dist_title = QLabel("Distance estimation")
      dist_title.setProperty("heading", True)
      dist_head.addWidget(dist_title)
      self.dist_help = QToolButton()
      self.dist_help.setText("?")
      self.dist_help.setProperty("helpButton", True)
      self.dist_help.setToolTip("How distances are estimated")
      self.dist_help.clicked.connect(self.show_distance_help)
      dist_head.addWidget(self.dist_help)
      dist_head.addStretch()
      dist_v.addLayout(dist_head)
      dist_v.setSpacing(6)
      self.estimate_distance = QCheckBox("Estimate")
      dist_v.addWidget(self.estimate_distance)

      depth_row_w = QWidget()
      depth_row_h = QHBoxLayout(depth_row_w)
      depth_row_h.setContentsMargins(0, 0, 0, 0)
      depth_row_h.setSpacing(8)
      self.depth_model_label = QLabel("Depth model:")
      depth_row_h.addWidget(self.depth_model_label)
      self.depth_model_combo = QComboBox()
      depth_row_h.addWidget(self.depth_model_combo, 1)
      dist_v.addWidget(depth_row_w)

      self.fov_btn = QPushButton("Field of view and reference points")
      self.fov_btn.setAutoDefault(False)
      dist_v.addWidget(self.fov_btn)
      outer.addWidget(self.dist_group)

      # Save / Cancel
      self.buttonBox = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
      outer.addWidget(self.buttonBox)

   def yolo_imgsz_parse(self):
          yolo_imgsz = self.yolo_imgsz.text().split()
          try:
             if len(yolo_imgsz) == 2:
                yolo_imgsz = (int(yolo_imgsz[0]), int(yolo_imgsz[1]))
             elif len(yolo_imgsz) == 1:
                yolo_imgsz = int(yolo_imgsz[0])
             return(yolo_imgsz)
          except:
             return(640)

   def populate_model_type(self, task: str) -> None:
       self.model_type.blockSignals(True)
       self.model_type.clear()
       task_key = task.lower()
       for ext_name, ext_info in INSTALLED_EXTENSIONS.items():
           if ext_info.get("status") != "ready":
               continue
           m = ext_info.get("manifest", {})
           if m.get("task", "").lower() != task_key:
               continue
           display_name = m.get("display_name", ext_name)
           self.model_type.addItem(display_name, userData=ext_name)
       if self.model_type.count() == 0:
           self.model_type.addItem(tr("No models installed"))
       self.model_type.blockSignals(False)

   def populate_depth_models(self) -> None:
       self.depth_model_combo.clear()
       for ext_name, ext_info in INSTALLED_EXTENSIONS.items():
           # A folder left by an earlier version under the old id is not listed twice
           if ext_info.get("status") != "ready" or ext_name in RENAMED_DEPTH_MODELS:
               continue
           if ext_info.get("manifest", {}).get("task", "").lower() == "depth":
               display = ext_info["manifest"].get("display_name", ext_name)
               self.depth_model_combo.addItem(display, userData=ext_name)
       if self.depth_model_combo.count() == 0:
           self.depth_model_combo.addItem(tr("No depth models installed"))

   def toggle_distance_controls(self, state) -> None:
       visible = (state == Qt.Checked)
       self.depth_model_label.setVisible(visible)
       self.depth_model_combo.setVisible(visible)
       self.fov_btn.setVisible(visible)

   def open_fov_dialog(self) -> None:
       dlg = FovDialog(self.fov_data, self.ref_points, self.media_dir, parent=self)
       if dlg.exec_() == QDialog.Accepted:
           self.fov_data = dlg.get_fov_data()
           self.ref_points = dlg.get_reference_points()

   def show_distance_help(self) -> None:
       box = QMessageBox(self)
       box.setWindowTitle(tr("Distance estimation"))
       box.setTextFormat(Qt.RichText)
       box.setText(tr(
           "<p>Declas estimates each animal's distance from the camera with a monocular depth model, "
           "following the reference-point calibration of Shahabaz et al. (2026).</p>"
           "<p>Each station needs reference points: 3 or more static objects at measured "
           "distances. Every image is calibrated with them, giving about 12% median error in the "
           "paper. Stations without reference points get no distance, because the model's raw "
           "output can be far off.</p>"
           "<p>Setting the camera's field of view converts depth into the true straight-line "
           "distance, including for animals near the edges of the image.</p>"))
       box.setInformativeText(
           'Shahabaz, A., Toczydłowska, J., Gula, R., Theuerkauf, J., Sarkar, S. (2026). '
           'From relative to metric: Calibrating AI-based monocular depth learning models for '
           'distance sampling in wildlife monitoring applications. <i>Ecological Informatics</i> 96, '
           f'103846. <a href="{PAPER_DOI}">{PAPER_DOI}</a>')
       box.setStandardButtons(QMessageBox.Ok)
       for label in box.findChildren(QLabel):
           label.setOpenExternalLinks(True)
       box.exec_()

   def on_task_changed(self, task: str) -> None:
       self.populate_model_type(task)
       self.model_type.setCurrentIndex(0)
       self.populate_classes(self.model_type.currentData())

   def populate_classes(self, ext_name: str | None) -> None:
       classes = []
       if ext_name and ext_name in INSTALLED_EXTENSIONS:
           classes = INSTALLED_EXTENSIONS[ext_name].get("manifest", {}).get("classes", [])
       if not classes:
           classes = ["animal", "person", "vehicle"]
       self.yolo_classes.clear()
       for cls in classes:
           item = QListWidgetItem(cls)
           item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
           item.setCheckState(Qt.Checked)
           self.yolo_classes.addItem(item)

   def set_class_of_interest(self, value) -> None:
       for i in range(self.yolo_classes.count()):
           item = self.yolo_classes.item(i)
           state = Qt.Checked if (not value or item.text() in value) else Qt.Unchecked
           item.setCheckState(state)

   def update_model_type_show(self):
       self.select_det_model.hide()
       self.det_model_label.hide()

   def move_to_first_position(self, lst, selected_item):
      if selected_item in lst:
         lst.remove(selected_item)
         lst.insert(0, selected_item)
      return get_unique(lst)

   def save_inference_parameters(self):
      yolo_conf = self.yolo_conf.value()
      yolo_imgsz = self.yolo_imgsz_parse()
      yolo_device = self.yolo_device.currentText()
      yolo_max_det = self.yolo_max_det.value()
      yolo_vid_stride = self.yolo_vid_stride.value()
      checked = [
          self.yolo_classes.item(i).text()
          for i in range(self.yolo_classes.count())
          if self.yolo_classes.item(i).checkState() == Qt.Checked
      ]
      yolo_classes = None if len(checked) == self.yolo_classes.count() else checked
      yolo_half = self.yolo_half.isChecked()
      run_on_main_dir = self.run_on_main_dir.isChecked()
      process_video = self.process_video.isChecked()
      task = self.task.currentData()
      model_type = (self.model_type.currentData() or self.model_type.currentText())

      select_det_model = [self.select_det_model.itemText(i) for i in range(self.select_det_model.count())]
      select_det_model = self.move_to_first_position(select_det_model, self.select_det_model.currentText())

      estimate_distance = self.estimate_distance.isChecked()
      depth_model = self.depth_model_combo.currentData() or ""

      self.inference_param = {
          "conf": yolo_conf,
          "imgsz": yolo_imgsz,
          "device": yolo_device,
          "max_det": yolo_max_det,
          "vid_stride": yolo_vid_stride,
          "class_of_interest": yolo_classes,
          "half": yolo_half,
          "run_on_main_dir": run_on_main_dir,
          "process_video": process_video,
          "task": task,
          "model_type": model_type,
          "select_det_model": get_unique(select_det_model),
          "estimate_distance": estimate_distance,
          "depth_model": depth_model,
          "fov_table": self.fov_data,
          "reference_points": self.ref_points,
          "extract_temperature": self.extract_temperature.isChecked(),
      }

      self.accept()
