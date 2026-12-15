from random import choice
import shutil
from PyQt5.uic import loadUi
from PyQt5.QtCore import (Qt, QDir, QThread, pyqtSignal, QUrl, QTimer, QSettings, QSize,
                          QRegularExpression)
from PyQt5.QtGui import (QIcon, QPixmap, QFontDatabase, QPainter, QColor, QRegularExpressionValidator,
                         QKeySequence, QPixmapCache)
from PyQt5.QtWidgets import (QWIDGETSIZE_MAX, QMainWindow, QAction, QFileDialog, QFileSystemModel,
                             QApplication, QWidget, QDialog, QLineEdit, QComboBox, QCheckBox,
                             QDateEdit, QScrollArea, QPushButton, QVBoxLayout, QHBoxLayout,
                             QLabel, QFrame, QFormLayout, QGroupBox, QMenu, QTableWidget, QHeaderView, 
                             QSpinBox, QInputDialog, QSplitter, QToolButton, QToolBar,
                             QProgressDialog)
from PyQt5.QtWebEngineWidgets import QWebEngineProfile, QWebEngineSettings, QWebEnginePage
from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent
from PyQt5.QtMultimediaWidgets import QVideoWidget
import folium
import sys, torch, os, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Manager
import pandas as pd


##
sys.path.append(os.path.join(os.path.dirname(__file__), 'sources'))
os.environ['YOLO_VERBOSE'] = 'False'
from Classification import (extension_single_classification,
                            extension_batch_classification,
                            extension_video_classification,
                            draw_and_save_annotated, PROGRESS_MARK, PROGRESS_FILE)
from ModelParameter import ModelParameter, RENAMED_DEPTH_MODELS
from Bases import *
from ErrorWarning import *
from ExtensionDialog import ExtensionManagerDialog, PublishGuidelinesDialog
from MagnifierOverlay import MagnifierOverlay, MagnifierFilter
from BoxEditor import BoxEditOverlay, NewBoxDialog
from DepthCalibration import estimate_distances, nearest_ground, box_angle
import StripOCR
from TemperatureUI import TemperatureWorker, StripBoxDialog, ensure_ocr_models
from Thumbnails import ThumbnailList
from EditHistory import EditHistory
import BatchEdit
import HelpMenu
from version import VERSION
import Speed
import Validation
from ValidationUI import NewSetDialog, ReviewWindow, ResultsWindow
from i18n import tr, translate_ui
import theme
from TagsDialog import (TagsDialog, load_tag_definitions,
                        load_media_tags, save_media_tags)

##
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Scan installed model extensions at startup
try:
    from model_extensions.loader import scan_extensions, load_adapter, fast_detector_weights
    INSTALLED_EXTENSIONS = scan_extensions()
except Exception:
    INSTALLED_EXTENSIONS = {}


def fast_detector(parameters):
    """MegaDetector 6b weights when Fast detection is on and 6b is installed, else None."""
    return fast_detector_weights(INSTALLED_EXTENSIONS) if parameters.get("fast_detection") else None


def run_key(parameters, country=None):
    """The settings a stopped run must share with the next one to continue where it stopped."""
    return {"model": parameters.get("model_type"), "task": parameters.get("task"),
            "conf": parameters.get("conf"), "fast_detection": bool(fast_detector(parameters)),
            "country": country}


def station_country(parameters, folder):
    """Country code set for the folder's station in the Stations table, or None.

    The station is the folder itself or its parent (project › station › species);
    a single row applies to every station, as for the field of view.
    """
    table = {k.lower(): v for k, v in (parameters.get("station_country") or {}).items() if v}
    folder = Path(folder)
    for name in (folder.name, folder.parent.name):
        if name.lower() in table:
            return table[name.lower()]
    return next(iter(table.values())) if len(table) == 1 else None

IMAGE_EXT  = {".JPG", ".JPEG", ".jpg", ".jpeg", ".PNG", ".png"}
VIDEO_EXT  = {".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV", ".MKV"}

MEDIA_SUFFIX = [f"*{ext}" for ext in IMAGE_EXT | VIDEO_EXT] #["*.JPG", "*.JPEG", "*.jpg", "*.jpeg", "*.mp4", "*.avi"]
MEDIA_EXT  = {p.lstrip("*") for p in MEDIA_SUFFIX} # suffix comparison set

IMG_PATH = []
selected_file_path = None
selected_folder = None     # set by Open folder
SINGLE_DETECTION = {}
DECLAS_ROOT = Path(__file__).resolve().parent.parent

MESSAGE_DELAY = 8000


def themed_icon(name: str, dark: bool) -> QIcon:
    return theme.icon(name, dark)

try:
    from ctypes import windll  # Only exists on Windows.
    declas_id = 'com.declas.app'
    windll.shell32.SetCurrentProcessExplicitAppUserModelID(declas_id)
except ImportError:
    pass


def play_notification_sound(sound_file=""):
    path = (sound_file or "").strip()
    if not path or not Path(path).exists():
        default = DECLAS_ROOT / "notifications" / "bell-notification-933.wav"
        path = str(default) if default.exists() else ""
    if not path:
        return
    try:
        import winsound
        winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
    except ImportError:
        import subprocess
        try:
            subprocess.Popen(["afplay", path],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        except Exception:
            pass
    except Exception:
        pass


class GeneralSettingsDialog(QDialog):
    def __init__(self, app_settings, notifications_dir, parent=None):
        super().__init__(parent)
        self.notifications_dir = Path(notifications_dir)
        self.setWindowTitle("General Settings")
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.setMinimumWidth(440)
        self.setWindowModality(Qt.ApplicationModal)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        # Notification
        notif_group = QGroupBox("Notification")
        notif_layout = QVBoxLayout(notif_group)
        self.notify_check = QCheckBox("Enable notification sound on completion")
        self.notify_check.setChecked(app_settings.value("notification_sound", True, type=bool))
        notif_layout.addWidget(self.notify_check)

        sound_row = QHBoxLayout()
        sound_row.addWidget(QLabel("Sound:"))
        self.sound_combo = QComboBox()
        saved = app_settings.value("notification_sound_file", "", type=str)
        if self.notifications_dir.exists():
            for wav in sorted(self.notifications_dir.glob("*.wav")):
                label = wav.stem.replace("-", " ").replace("_", " ").title()
                self.sound_combo.addItem(label, wav.name)
        idx = self.sound_combo.findData(saved)
        self.sound_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.sound_combo.currentIndexChanged.connect(self.preview_sound)
        sound_row.addWidget(self.sound_combo, 1)
        notif_layout.addLayout(sound_row)
        layout.addWidget(notif_group)

        # Language
        lang_group = QGroupBox("Language")
        lang_layout = QFormLayout(lang_group)
        self.lang_combo = QComboBox()
        self.lang_combo.addItems(["English (en)", "Français (fr)"])
        current_lang = app_settings.value("language", "en", type=str)
        self.lang_combo.setCurrentIndex(0 if current_lang == "en" else 1)
        lang_layout.addRow("Language:", self.lang_combo)
        layout.addWidget(lang_group)

        # Appearance
        appear_group = QGroupBox("Appearance")
        appear_layout = QFormLayout(appear_group)
        self.appear_combo = QComboBox()
        for theme in ("Light", "Dark", "System"):
            self.appear_combo.addItem(tr(theme), theme)
        saved_theme = self.appear_combo.findData(app_settings.value("theme", "System", type=str))
        self.appear_combo.setCurrentIndex(max(saved_theme, 0))
        appear_layout.addRow("Theme:", self.appear_combo)
        layout.addWidget(appear_group)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        ok_btn = QPushButton("OK")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)
        translate_ui(self)

    def preview_sound(self):
        name = self.sound_combo.currentData()
        if name:
            play_notification_sound(str(self.notifications_dir / name))

    def get_settings(self):
        return {
            "notification_sound": self.notify_check.isChecked(),
            "notification_sound_file": self.sound_combo.currentData(),
            "language": "en" if self.lang_combo.currentIndex() == 0 else "fr",
            "theme": self.appear_combo.currentData(),
        }


class SpeciesCard(QFrame):
    """One editable card showing species name + count for an inference result entry."""
    def __init__(self, json_key, species, count, entry=None, parent=None):
        super().__init__(parent)
        self.json_key = json_key
        self.entry = entry or {}
        self.setProperty("card", True)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(12, 10, 10, 12)
        outer.setSpacing(10)

        sp_col = QVBoxLayout()
        sp_col.setSpacing(4)
        sp_label = QLabel("Species")
        sp_label.setProperty("columnHeader", True)
        sp_col.addWidget(sp_label)
        self.species_edit = QLineEdit(str(species))
        self.species_edit.setPlaceholderText("Species name")
        sp_col.addWidget(self.species_edit)

        cnt_col = QVBoxLayout()
        cnt_col.setSpacing(4)
        cnt_label = QLabel("Count")
        cnt_label.setProperty("columnHeader", True)
        cnt_col.addWidget(cnt_label)
        self.count_spin = QSpinBox()
        self.count_spin.setRange(0, 9999)
        self.count_spin.setValue(int(count))
        cnt_col.addWidget(self.count_spin)

        outer.addLayout(sp_col, 2)
        outer.addLayout(cnt_col, 1)

        self.rm_btn = QToolButton()
        self.rm_btn.setIcon(theme.icon("delete"))
        self.rm_btn.setProperty("rowDelete", True)
        self.rm_btn.setToolTip("Remove this entry")
        outer.addWidget(self.rm_btn, 0, Qt.AlignTop)
        translate_ui(self)


class Declas(QMainWindow):
    def __init__(self) -> None:
        super(Declas, self).__init__()
        loadUi(f"{DECLAS_ROOT}/ui/Declas.ui", self)

        self.icon_file = os.path.normpath( os.path.join(os.path.dirname(__file__), 'icons', 'logo.png') )
        icon_file = self.icon_file.replace("sources", "")
        self.setWindowIcon(QIcon(icon_file))
        self.setWindowTitle(f"Declas {VERSION}")

        # Load a custom font
        font_path = str(Path(DECLAS_ROOT, "sources/styles/Montserrat-Regular.ttf"))
        fontid = QFontDatabase.addApplicationFont(font_path)
        font_family = QFontDatabase.applicationFontFamilies(fontid)
        #self.setFont(QFont(font_family, 12))

        self.action_models_parameter.triggered.connect(self.models_parameters)
        # Initialize default inference parameters
        if Path(DECLAS_ROOT, "config", "inference_param.json").exists():
            inf_p = load_json()
            if inf_p:
                self.inference_param = inf_p
        else:
            self.inference_param = {
                "conf": 0.55,
                "imgsz": (1920, 1440),
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "max_det": 300,
                "vid_stride": 5,
                "class_of_interest": None,
                "half": False,
                "run_on_main_dir": False,
                "process_video": True,
                "task": "Detection",
                "model_type": "",
            }

        dump_json(dict_obj=self.inference_param)
        self.image_or_dir = None
        self.model_weight = load_weight()

        # IMPORT FILE
        self.action_import_dc_file.triggered.connect(self.import_dc_file) # dc = declas
        self.action_quit.triggered.connect(self.quit_declas)
        # MODE
        self.action_light.triggered.connect(self.set_light_mode)
        if hasattr(self, 'action_dark'):
            self.action_dark.triggered.connect(self.set_dark_mode)
        if hasattr(self, 'action_system'):
            self.action_system.triggered.connect(self.set_system_mode)
        # TOOLBAR
        self._dark_mode = False  # updated by set_light/dark_mode; used by refresh_icons
        self.add_entry_btn = None  # created later during tags-tab setup

        self.action_select_dir = QAction(themed_icon("folder", False), "Select directory", self)
        self.action_select_dir.triggered.connect(self.select_folder)

        self.action_select_image = QAction(themed_icon("image", False), "Select media", self)
        self.action_select_image.setToolTip("Select a single image or video")
        self.action_select_image.triggered.connect(self.select_an_image)

        self.zoom_action = QAction(themed_icon("zoom", False), "Zoom lens", self)
        self.zoom_action.setToolTip("Hover over the image to magnify")
        self.zoom_action.setCheckable(True)

        self.action_draw_box = QAction(themed_icon("draw_box", False), "Draw bounding box", self)
        self.action_draw_box.setToolTip("Drag on the image to add a box around a missed animal")
        self.action_draw_box.setCheckable(True)

        self.action_erase_box = QAction(themed_icon("erase_box", False), "Delete bounding box", self)
        self.action_erase_box.setToolTip("Hover a box and click it to delete it")
        self.action_erase_box.setCheckable(True)

        self.action_globe = QAction(themed_icon("globe", False), "Show on map", self)
        self.action_globe.triggered.connect(self.show_on_map)

        self.action_run = QAction(themed_icon("run", False), "Run on current media", self)
        self.action_run.triggered.connect(self.single_detection)

        self.action_batch = QAction(themed_icon("batch", False), "Run folder(s)", self)
        self.action_batch.triggered.connect(self.multiple_detection)

        self.action_build_tables = QAction(themed_icon("table", False), "Build table from detection/classification", self)
        self.action_build_tables.triggered.connect(self.build_table)
        self.action_clear_reports = QAction(themed_icon("remove", False), "Clear all detection/classification reports", self)
        self.action_clear_reports.triggered.connect(self.clear_reports)

        self.action_split = QAction(themed_icon("split", False), "Target or No target split", self)
        self.action_split.triggered.connect(self.filter_detection)

        # UNDO / REDO of annotation edits (species, counts, boxes, tags, temperature)
        self.history = EditHistory()
        self.action_undo = QAction(themed_icon("undo", False), "Undo", self)
        self.action_undo.setShortcut(QKeySequence.Undo)
        self.action_undo.triggered.connect(self.undo_edit)
        self.action_redo = QAction(themed_icon("redo", False), "Redo", self)
        self.action_redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.action_redo.triggered.connect(self.redo_edit)

        self.addToolBar(Qt.TopToolBarArea, self.tool_bar1)
        self.tool_bar1.setIconSize(QSize(20, 20))
        self.tool_bar1.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.tool_bar1.toggleViewAction().setVisible(False)
        self.tool_bar1.addAction(self.action_select_dir)
        self.tool_bar1.addAction(self.action_select_image)
        self.tool_bar1.addSeparator()
        self.tool_bar1.addAction(self.action_globe)
        self.tool_bar1.addSeparator()
        self.tool_bar1.addAction(self.action_build_tables)
        self.tool_bar1.addAction(self.action_clear_reports)
        self.tool_bar1.addSeparator()
        self.tool_bar1.addAction(self.action_split)
        self.tool_bar1.addAction(self.zoom_action)
        self.tool_bar1.addAction(self.action_draw_box)
        self.tool_bar1.addAction(self.action_erase_box)
        self.tool_bar1.addSeparator()
        self.tool_bar1.addAction(self.action_undo)
        self.tool_bar1.addAction(self.action_redo)
        self.update_history_actions()

        # Run actions in their own highlighted toolbar
        self.run_toolbar = QToolBar("Run", self)
        self.run_toolbar.setObjectName("run_toolbar")
        self.run_toolbar.setIconSize(QSize(20, 20))
        self.run_toolbar.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.run_toolbar.toggleViewAction().setVisible(False)
        self.run_toolbar.addAction(self.action_run)
        self.run_toolbar.addAction(self.action_batch)
        self.addToolBar(Qt.TopToolBarArea, self.run_toolbar)
        # Qt stretches the last toolbar of a row; cap it at the size of its buttons
        self.run_toolbar.orientationChanged.connect(lambda o: self.fit_run_toolbar())
        self.tool_bar1.orientationChanged.connect(lambda o: QTimer.singleShot(0, self.set_overflow_icons))
        QTimer.singleShot(0, self.fit_run_toolbar)


        # MAGNIFIER ZOOM LENS
        self.mag_overlay = MagnifierOverlay()
        self.mag_filter  = MagnifierFilter(self.image_display, self.mag_overlay)
        self.image_display.setMouseTracking(True)
        self.image_display.installEventFilter(self.mag_filter)
        self.zoom_action.toggled.connect(self.mag_filter.set_active)

        # BOUNDING BOX EDITING
        self.last_box_species = ""
        self.box_dist_worker = None
        self.box_overlay = BoxEditOverlay(self.image_display, magnifier=self.mag_filter,
                                          box_provider=self.image_boxes)
        self.box_overlay.box_drawn.connect(self.add_manual_box)
        self.box_overlay.box_delete_requested.connect(self.delete_box)
        self.action_draw_box.toggled.connect(lambda on: self.set_box_mode("draw", on))
        self.action_erase_box.toggled.connect(lambda on: self.set_box_mode("delete", on))

        # FOLDER TREE VIEW (folders only; media are shown as thumbnails below)
        self.file_model = QFileSystemModel()
        self.file_model.setFilter(QDir.NoDotAndDotDot | QDir.AllDirs)
        self.file_model.setRootPath("")   # list every drive at startup

        self.dir_tree_view.setModel(self.file_model)
        self.dir_tree_view.hideColumn(1)
        self.dir_tree_view.hideColumn(2)
        self.dir_tree_view.hideColumn(3)

        self.dir_tree_view.selectionModel().selectionChanged.connect(self.on_image_selected)

        # MEDIA THUMBNAILS
        self.thumbnail_list = ThumbnailList()
        self.thumbnail_list.media_selected.connect(self.open_media)
        self.thumbnail_list.selection_changed.connect(self.on_thumbnails_selected)
        self.sidebar = QSplitter(Qt.Vertical)
        self.sidebar.setMaximumWidth(300)
        self.verticalLayout_5.replaceWidget(self.dir_tree_view, self.sidebar)
        self.sidebar.addWidget(self.dir_tree_view)
        self.sidebar.addWidget(self.thumbnail_list)
        self.sidebar.setStretchFactor(0, 1)
        self.sidebar.setStretchFactor(1, 3)
        # The tree only takes the height its folders need
        self.dir_tree_view.setMinimumHeight(1)   # otherwise the splitter keeps ~85 px
        self.tree_fit_timer = QTimer(self)
        self.tree_fit_timer.setSingleShot(True)
        self.tree_fit_timer.setInterval(50)
        self.tree_fit_timer.timeout.connect(self.fit_folder_tree)
        self.file_model.rowsInserted.connect(lambda *args: self.tree_fit_timer.start())
        self.file_model.rowsRemoved.connect(lambda *args: self.tree_fit_timer.start())
        self.dir_tree_view.expanded.connect(lambda index: self.tree_fit_timer.start())
        self.dir_tree_view.collapsed.connect(lambda index: self.tree_fit_timer.start())
        self.tree_fit_timer.start()

        # Thin grey line between the sidebar and the media display
        separator = QFrame()
        separator.setFixedWidth(1)
        separator.setObjectName("sidebar_separator")
        self.horizontalLayout_4.insertWidget(1, separator)
        for i, stretch in enumerate([3, 0, 11, 6]):   # sidebar 15%, media 55%, panel 30%
            self.horizontalLayout_4.setStretch(i, stretch)

        # Let the window shrink on small or highly scaled screens without overlaps
        self.media_stack.setMinimumSize(320, 220)
        self.tabWidget.setMinimumSize(260, 260)
        self.metadata_text.setMinimumWidth(0)
        self.inference_result.setMinimumWidth(0)

        # Breathing room and media controls
        self.gridLayout_2.setContentsMargins(10, 8, 10, 6)
        self.horizontalLayout_4.setSpacing(10)
        for button in (self.previous_media, self.jump_back_btn, self.play_media,
                       self.jump_forward_btn, self.next_media):
            button.setMaximumSize(16777215, 16777215)
            button.setIconSize(QSize(18, 18))
        self.jump_back_btn.setText("")
        self.jump_forward_btn.setText("")
        self.jump_back_btn.setToolTip("Back 10 s")
        self.jump_forward_btn.setToolTip("Forward 10 s")
        self.previous_media.setToolTip("Previous media")
        self.next_media.setToolTip("Next media")
        self.batch_detection_log.setPlaceholderText("Activity log")

        # DISPLAY IMAGE / VIDEO
        self.previous_media.hide()
        self.next_media.hide()
        self.play_media.hide()
        self.play_media.setEnabled(False)
        self.previous_media.clicked.connect(self.show_previous_media)
        self.next_media.clicked.connect(self.show_next_media)
        self.current_selected_media = None
        self.single_media = False   # True after "Select media": only that file is shown

        # VIDEO PLAYER
        self.slider_dragging = False
        self.media_player = QMediaPlayer(self, QMediaPlayer.VideoSurface)
        self.media_player.setVideoOutput(self.video_display)

        self.play_media.clicked.connect(self.toggle_play_pause)
        self.jump_back_btn.clicked.connect(self.jump_backward)
        self.jump_forward_btn.clicked.connect(self.jump_forward)

        self.media_player.positionChanged.connect(self.on_position_changed)
        self.media_player.durationChanged.connect(self.on_duration_changed)
        self.media_player.stateChanged.connect(self.on_player_state_changed)

        self.video_seek_slider.sliderPressed.connect(self.on_slider_pressed)
        self.video_seek_slider.sliderReleased.connect(self.on_slider_released)

        self.set_video_controls_visible(False)

        # Ensure image page is shown at startup and video area is never black
        self.media_stack.setCurrentIndex(0)
        self.video_page.setStyleSheet("background-color: black;")
        self.video_display.setStyleSheet("background-color: black;")

        # DISPLAY IMAGE METADATA
        self.metadata_text.setReadOnly(True)

        # # DISPLAY MAP
        # Create an off-the-record QWebEngineProfile (no storage name provided)
        off_record_profile = QWebEngineProfile(self)
        # Create a QWebEnginePage with the off-the-record profile
        off_record_page = QWebEnginePage(off_record_profile, self)
        # Set the off-the-record page on the browser
        self.display_map.setPage(off_record_page)
        # Disable persistent storage and cookies for this profile
        off_record_profile.setHttpCacheType(QWebEngineProfile.NoCache)
        off_record_profile.setPersistentCookiesPolicy(QWebEngineProfile.NoPersistentCookies)

        # Modify settings to disable local storage and file URL access
        settings = off_record_profile.settings()
        settings.setAttribute(QWebEngineSettings.LocalStorageEnabled, False)
        settings.setAttribute(QWebEngineSettings.LocalContentCanAccessFileUrls, False)

        self.leaflet_map(11.108, 2.335, init=True)

        # INFERENCE
        self.inference_result.setReadOnly(True)
        self.view_detection.clicked.connect(self.show_detection)
        self.edit_inference.clicked.connect(self.edit_detection_result)
        self.apply_inference_edit.clicked.connect(self.save_inference_edit)

        self.apply_inference_edit.hide()

        # Replace the plain QTextEdit with a scrollable cards form
        self.updating_inference = False
        self.inference_cards = []
        self.removed_inference_keys = []
        self.current_json_path = None
        self.current_image_path_for_form = None

        inference_inner = QWidget()
        self.inference_form_vlay = QVBoxLayout(inference_inner)
        self.inference_form_vlay.setAlignment(Qt.AlignTop)
        self.inference_form_vlay.setContentsMargins(4, 4, 4, 4)
        self.inference_form_vlay.setSpacing(6)

        self.inference_scroll = QScrollArea()
        self.inference_scroll.setWidgetResizable(True)
        self.inference_scroll.setFrameShape(QFrame.NoFrame)
        self.inference_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)   # cards fit the panel width
        self.inference_scroll.setWidget(inference_inner)

        tab_grid = self.inference_result.parent().layout()
        tab_grid.removeWidget(self.inference_result)
        self.inference_result.hide()
        tab_grid.addWidget(self.inference_scroll, 0, 0, 1, 4)

        self.edit_inference.setText("Add species")

        # Copy the open image's corrections to the thumbnails selected with Ctrl/Shift
        self.batch_targets = []
        self.batch_change_btn = QPushButton(themed_icon("batch_change", False), "Batch change")
        self.batch_change_btn.setToolTip(
            "Copy this image's corrections to the images selected with Ctrl+click or Shift+click")
        self.batch_change_btn.clicked.connect(self.batch_change)
        self.batch_change_btn.hide()
        tab_grid.addWidget(self.batch_change_btn, 2, 1, 1, 2)

        # STATUS BAR
        self.statusbar = self.statusBar

        # SPINNER (bottom-left, shown during batch detection)
        self.spinner_label = QLabel("")
        self.spinner_label.setVisible(False)
        self.statusbar.addWidget(self.spinner_label)
        self.spinner_chars = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        self.spinner_idx = 0
        self.spinner_timer = QTimer(self)
        self.spinner_timer.setInterval(100)
        self.spinner_timer.timeout.connect(self.tick_spinner)

        # LOG
        self.batch_detection_log.setReadOnly(True)

        # MODEL EXTENSIONS
        self.action_ext = QAction(themed_icon("extensions", False), "Extensions", self)
        self.action_ext.setToolTip("Browse and install model extensions from the online registry")
        self.action_ext.triggered.connect(self.open_extensions)
        self.menuModels.addAction(self.action_ext)

        # PUBLISH GUIDELINES
        self.action_pub = QAction(themed_icon("publish", False), "Publish", self)
        self.action_pub.setToolTip("Learn how to publish your own model extension")
        self.action_pub.triggered.connect(self.open_publish_guidelines)
        self.menuModels.addAction(self.action_pub)

        # HELP: website pages, version check and About, after the Models menu
        self.menuHelp = self.menubar.addMenu(tr("Help"))
        self.help_actions = []    # (action, icon name) of the Help and Validate menus, re-tinted with the theme
        for icon, text, slot in (
                ("docs", "Documentation", lambda: HelpMenu.open_page("docs.html")),
                ("donate", "Donate to Declas", lambda: HelpMenu.open_page("donate.html")),
                (None, None, None),
                ("check_version", "Check Declas Version", lambda: self.check_version(silent=False)),
                ("about", "About Declas", lambda: HelpMenu.show_about(self))):
            if icon is None:
                self.menuHelp.addSeparator()
                continue
            action = QAction(themed_icon(icon, False), tr(text), self)
            action.triggered.connect(slot)
            self.menuHelp.addAction(action)
            self.help_actions.append((action, icon))

        # VALIDATE: how accurate the AI is on these images, before the Help menu
        self.menuValidate = QMenu(tr("Validate"), self)
        self.menubar.insertMenu(self.menuHelp.menuAction(), self.menuValidate)
        for icon, text, slot in (
                ("validate_new", "New validation set", self.new_validation_set),
                ("validate_review", "Continue reviewing", self.continue_validation),
                ("validate_results", "Results", lambda: self.validation_results())):
            action = QAction(themed_icon(icon, False), tr(text), self)
            action.triggered.connect(slot)
            self.menuValidate.addAction(action)
            self.help_actions.append((action, icon))
        # At start-up, offer a newer version if the website has one (silent when offline)
        self.version_check = None
        QTimer.singleShot(3000, lambda: self.check_version(silent=True))

        # CUSTOM TAGS — settings menu entry
        self.action_tags = QAction(themed_icon("tags", False), "Tags", self)
        self.action_tags.setToolTip("Define custom tags")
        self.action_tags.triggered.connect(self.open_tags_dialog)
        self.menuSetting.addAction(self.action_tags)

        # GENERAL SETTINGS
        self.app_settings = QSettings("Declas", "Declas")
        self.action_general = QAction(themed_icon("general_settings", False), "General", self)
        self.action_general.triggered.connect(self.open_general_settings)
        self.menuSetting.addAction(self.action_general)

        # Apply saved theme at startup
        saved_theme = self.app_settings.value("theme", "System", type=str)
        if saved_theme == "Light":
            self.set_light_mode()
        elif saved_theme == "Dark":
            self.set_dark_mode()
        else:
            self.set_system_mode()

        # CUSTOM TAGS — tab next to Inference
        self.tags_tab = QWidget()
        self.tag_cards = [] # list of (card_widget, widgets_dict)
        self.tag_definitions = [] # list of tag defs
        self.updating_tags = False # guard: suppress auto-save during load

        self.tags_container = QWidget()
        self.tags_vbox = QVBoxLayout(self.tags_container)
        self.tags_vbox.setContentsMargins(4, 4, 4, 4)
        self.tags_vbox.setSpacing(6)

        tags_scroll = QScrollArea()
        tags_scroll.setWidgetResizable(True)
        tags_scroll.setFrameShape(tags_scroll.NoFrame)
        tags_scroll.setWidget(self.tags_container)

        self.add_entry_btn = QPushButton(themed_icon("add", self._dark_mode), " Add entry ")
        self.add_entry_btn.clicked.connect(lambda: self.add_tag_card())

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.add_entry_btn)
        btn_row.addStretch()

        tab_layout = QVBoxLayout(self.tags_tab)
        tab_layout.addWidget(tags_scroll)
        tab_layout.addLayout(btn_row)

        self.tabWidget.addTab(self.tags_tab, "Custom Tags")
        self.build_tags_form()
        translate_ui(self)

        ## BUILD DETECTION TABLE
        #self.action_build_table.triggered.connect(self.build_table)

    def open_general_settings(self):
        dlg = GeneralSettingsDialog(
            self.app_settings,
            DECLAS_ROOT / "notifications",
            parent=self
        )
        if dlg.exec_() == dlg.Accepted:
            s = dlg.get_settings()
            if s["language"] != self.app_settings.value("language", "en", type=str):
                # Shown in both languages: the new one only loads after a restart
                QMessageBox.information(
                    self, "Language / Langue",
                    "Restart Declas to apply the new language.\n\n"
                    "Redémarrez Declas pour appliquer la nouvelle langue.")
            for key, val in s.items():
                self.app_settings.setValue(key, val)
            theme = s["theme"]
            if theme == "Light":
                self.set_light_mode()
            elif theme == "Dark":
                self.set_dark_mode()
            else:
                self.set_system_mode()

    # ── Custom Tags
    def open_tags_dialog(self):
        dlg = TagsDialog(parent=self)
        if dlg.exec_() == dlg.Accepted:
            self.build_tags_form()
            # Reload values for whatever media is currently displayed
            try:
                self.update_custom_tags(IMG_PATH[-1])
            except IndexError:
                pass

    def build_tags_form(self):
        self.updating_tags = True
        while self.tags_vbox.count():
            item = self.tags_vbox.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.tag_cards = []

        self.tag_definitions = load_tag_definitions()
        if not self.tag_definitions:
            lbl = QLabel(tr("No tags defined. Go to Setting > Tags to add some."))
            self.tags_vbox.addWidget(lbl)
            self.updating_tags = False
            return

        self.tags_vbox.addStretch()
        self.updating_tags = False
        self.add_tag_card()

    def add_tag_card(self, values=None):
        from PyQt5.QtGui import QDoubleValidator, QIntValidator
        from PyQt5.QtCore import QDate

        if not self.tag_definitions:
            return

        card = QFrame()
        card.setProperty("card", True)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 10, 10, 12)
        card_layout.setSpacing(8)

        header = QHBoxLayout()
        entry_label = QLabel(tr("Entry {n}").format(n=len(self.tag_cards) + 1))
        entry_label.setProperty("heading", True)
        header.addWidget(entry_label)
        header.addStretch()
        rm_btn = QToolButton()
        rm_btn.setIcon(theme.icon("delete"))
        rm_btn.setProperty("rowDelete", True)
        rm_btn.setToolTip(tr("Remove this entry"))
        rm_btn.clicked.connect(lambda: self.remove_tag_card(card))
        header.addWidget(rm_btn)
        card_layout.addLayout(header)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        widgets = {}
        for tag in self.tag_definitions:
            title  = tag["title"]
            type_  = tag["type"]
            predef = tag.get("values", [])
            raw    = (values or {}).get(title, "")

            if predef:
                w = QComboBox()
                w.addItems(predef)
                if raw in predef:
                    w.setCurrentText(str(raw))
                w.currentIndexChanged.connect(self.auto_save_tags)
            elif type_ == "boolean":
                w = QCheckBox()
                w.setChecked(bool(raw))
                w.stateChanged.connect(self.auto_save_tags)
            elif type_ == "date":
                w = QDateEdit()
                w.setCalendarPopup(True)
                w.setDate(QDate.fromString(str(raw), "yyyy-MM-dd") if raw
                          else QDate.currentDate())
                w.dateChanged.connect(self.auto_save_tags)
            elif type_ in ("float", "double"):
                w = QLineEdit(str(raw) if raw is not None else "")
                w.setValidator(QDoubleValidator())
                w.textChanged.connect(self.auto_save_tags)
            elif type_ == "integer":
                w = QLineEdit(str(raw) if raw is not None else "")
                w.setValidator(QIntValidator())
                w.textChanged.connect(self.auto_save_tags)
            else:
                w = QLineEdit(str(raw) if raw is not None else "")
                w.textChanged.connect(self.auto_save_tags)

            form.addRow(title + ":", w)
            widgets[title] = w

        card_layout.addLayout(form)

        insert_pos = max(0, self.tags_vbox.count() - 1)
        self.tags_vbox.insertWidget(insert_pos, card)
        self.tag_cards.append((card, widgets))

    def remove_tag_card(self, card):
        self.tags_vbox.removeWidget(card)
        self.tag_cards = [(c, w) for c, w in self.tag_cards if c is not card]
        card.deleteLater()
        self.auto_save_tags()

    def det_folder(self, file_path):
        """Return the detections/ folder for a given media path.
        Works whether file_path points to the original or to an image already
        inside a detections/ subfolder."""
        p = Path(file_path)
        if p.parent.name == "detections":
            return p.parent # already inside detections/
        return p.parent / "detections"

    def update_custom_tags(self, file_path):
        if not self.tag_definitions:
            return
        self.updating_tags = True
        for card, _ in self.tag_cards:
            self.tags_vbox.removeWidget(card)
            card.deleteLater()
        self.tag_cards = []
        det_folder = self.det_folder(file_path)
        entries = load_media_tags(det_folder, Path(file_path).name)
        self.updating_tags = False
        if not entries:
            self.add_tag_card()
        else:
            for entry in entries:
                self.add_tag_card(values=entry)

    def auto_save_tags(self, *args):
        if self.updating_tags:
            return
        self.save_current_media_tags(silent=True)

    def save_current_media_tags(self, silent=False):
        try:
            file_path = IMG_PATH[-1]
        except IndexError:
            return
        if not self.tag_definitions:
            return

        from PyQt5.QtCore import QDate

        entries = []
        for card, widgets in self.tag_cards:
            entry = {}
            for tag in self.tag_definitions:
                title  = tag["title"]
                type_  = tag["type"]
                predef = tag.get("values", [])
                w = widgets.get(title)
                if w is None:
                    continue
                if predef and isinstance(w, QComboBox):
                    val = w.currentText()
                    entry[title] = val if val else None
                elif type_ == "boolean" and isinstance(w, QCheckBox):
                    entry[title] = w.isChecked()
                elif type_ == "date" and isinstance(w, QDateEdit):
                    entry[title] = w.date().toString("yyyy-MM-dd")
                elif isinstance(w, QLineEdit):
                    text = w.text().strip()
                    if text == "":
                        entry[title] = None
                    elif type_ in ("float", "double"):
                        try:    entry[title] = float(text)
                        except ValueError: entry[title] = text
                    elif type_ == "integer":
                        try:    entry[title] = int(text)
                        except ValueError: entry[title] = text
                    else:
                        entry[title] = text
            if any(v is not None and v != "" for v in entry.values()):
                entries.append(entry)

        det_folder = self.det_folder(file_path)
        if load_media_tags(det_folder, Path(file_path).name) == entries:
            return
        self.history.record(tr("Edit tags"), [Path(det_folder) / "custom_tags.json"], [file_path],
                            merge_key=f"tags:{file_path}")
        save_media_tags(det_folder, Path(file_path).name, entries)
        self.update_history_actions()
        if not silent:
            self.statusbar.showMessage(tr("Tags saved"), MESSAGE_DELAY)

    # ───────────────────────────

    def leaflet_map(self, lon, lat, zoom_start = 12, init = False):
        
        if init:
            self.display_map.setUrl(QUrl.fromLocalFile(f"{DECLAS_ROOT}/sources/tile.html"))
        else:
            m = folium.Map(
            location=[lat, lon],
            zoom_start=zoom_start,
            tiles='https://{s}.tile.openstreetmap.fr/osmfr/{z}/{x}/{y}.png',
            attr='&copy; OpenStreetMap France | &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            )
           
            folium.Marker([lat, lon], popup=f"{lon} | {lat}").add_to(m)
            # Generate HTML for the map in memory (without saving)
            map_html = m.get_root().render()
            self.display_map.setHtml(map_html)

    def import_dc_file(self):
        selected_json = QFileDialog.getOpenFileName(self, tr("Select json file"), ".", "JSON (*json)")
        selected_json = selected_json[0]

        if selected_json:
            self.image_or_dir = selected_json
            self.statusbar.showMessage(tr("File imported ✅"), MESSAGE_DELAY)

    def quit_declas(self):
            sys.exit()

    def fit_run_toolbar(self):
        bar = self.run_toolbar
        bar.setMaximumSize(QWIDGETSIZE_MAX, QWIDGETSIZE_MAX)
        hint = bar.sizeHint()
        if bar.orientation() == Qt.Horizontal:
            bar.setMaximumWidth(hint.width())
        else:
            bar.setMaximumHeight(hint.height())
        self.set_overflow_icons()

    def set_overflow_icons(self):
        # The » button Qt shows when a toolbar is too short; Qt resets its icon itself
        for bar in (self.tool_bar1, self.run_toolbar):
            name = "more" if bar.orientation() == Qt.Horizontal else "more_vertical"
            for button in bar.findChildren(QToolButton):
                if button.metaObject().className() == "QToolBarExtension":
                    button.setIcon(theme.icon(name, on_run=bar is self.run_toolbar))

    def refresh_icons(self, dark: bool) -> None:
        self._dark_mode = dark
        # Toolbar actions (Python-created)
        self.action_select_dir.setIcon(themed_icon("folder", dark))
        self.action_select_image.setIcon(themed_icon("image", dark))
        self.zoom_action.setIcon(themed_icon("zoom", dark))
        self.action_draw_box.setIcon(themed_icon("draw_box", dark))
        self.action_erase_box.setIcon(themed_icon("erase_box", dark))
        self.action_globe.setIcon(themed_icon("globe", dark))
        self.action_run.setIcon(theme.icon("run", dark, on_run=True))
        self.action_batch.setIcon(theme.icon("batch", dark, on_run=True))
        self.action_build_tables.setIcon(themed_icon("table", dark))
        self.action_clear_reports.setIcon(themed_icon("remove", dark))
        self.action_split.setIcon(themed_icon("split", dark))
        self.action_ext.setIcon(themed_icon("extensions", dark))
        self.action_pub.setIcon(themed_icon("publish", dark))
        self.action_tags.setIcon(themed_icon("tags", dark))
        self.action_general.setIcon(themed_icon("general_settings", dark))
        for action, icon in getattr(self, "help_actions", []):
            action.setIcon(themed_icon(icon, dark))
        # Menu/toolbar actions loaded from .ui file
        self.action_models_parameter.setIcon(themed_icon("inference", dark))
        self.action_import_dc_file.setIcon(themed_icon("upload", dark))
        self.action_quit.setIcon(themed_icon("quit", dark))
        self.menuAppearance.setIcon(themed_icon("appearance", dark))
        # Buttons loaded from .ui file
        self.previous_media.setIcon(themed_icon("previous", dark))
        self.next_media.setIcon(themed_icon("next", dark))
        self.jump_back_btn.setIcon(themed_icon("rewind", dark))
        self.jump_forward_btn.setIcon(themed_icon("forward", dark))
        self.view_detection.setIcon(themed_icon("view", dark))
        self.edit_inference.setIcon(themed_icon("edit", dark))
        self.action_undo.setIcon(themed_icon("undo", dark))
        self.action_redo.setIcon(themed_icon("redo", dark))
        if hasattr(self, "batch_change_btn"):
            self.batch_change_btn.setIcon(themed_icon("batch_change", dark))
        self.apply_inference_edit.setIcon(themed_icon("apply", dark))
        # Buttons created in Python (may not exist yet during startup theme apply)
        if self.add_entry_btn:
            self.add_entry_btn.setIcon(themed_icon("add", dark))
        if self.media_player.state() != QMediaPlayer.PlayingState:
            self.play_media.setIcon(themed_icon("play", dark))
        if hasattr(self, "run_toolbar"):
            QTimer.singleShot(0, self.fit_run_toolbar)   # padding may differ per theme
        for button in self.findChildren(QToolButton):
            if button.property("rowDelete"):
                button.setIcon(themed_icon("delete", dark))

    def _apply_macos_appearance(self, dark) -> None:
        try:
            from AppKit import NSApp, NSAppearance  # type: ignore[import]
            if dark is None:
                NSApp.setAppearance_(None)
            else:
                name = "NSAppearanceNameDarkAqua" if dark else "NSAppearanceNameAqua"
                NSApp.setAppearance_(NSAppearance.appearanceNamed_(name))
        except Exception:
            pass

    def set_light_mode(self):
        theme.apply_theme(QApplication.instance(), "light")
        self._apply_macos_appearance(False)
        self.refresh_icons(dark=False)

    def set_dark_mode(self):
        theme.apply_theme(QApplication.instance(), "dark")
        self._apply_macos_appearance(True)
        self.refresh_icons(dark=True)

    def set_system_mode(self):
        # Windows: check registry
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                 r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
            value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
            if value == 0:
                self.set_dark_mode()
            else:
                self.set_light_mode()
            return
        except Exception:
            pass
        # macOS: check system preference
        try:
            import subprocess
            result = subprocess.run(
                ["defaults", "read", "-g", "AppleInterfaceStyle"],
                capture_output=True, text=True
            )
            if result.stdout.strip().lower() == "dark":
                self.set_dark_mode()
                self._apply_macos_appearance(None)
                return
        except Exception:
            pass
        self.set_light_mode()

    def models_parameters(self):
        current_set = load_json()

        mp = ModelParameter()
        mp.yolo_conf.setValue(current_set["conf"])

        imgsz = [str(i) for i in current_set["imgsz"]]
        imgsz = " ".join(imgsz) if len(imgsz) == 2 else imgsz

        mp.yolo_imgsz.setText(imgsz) #imgsz
        mp.yolo_device.setItemText(0, current_set["device"])
        mp.yolo_max_det.setValue(current_set["max_det"]) # max_det
        mp.yolo_vid_stride.setValue(current_set["vid_stride"]) # vid_stride
        mp.set_class_of_interest(current_set["class_of_interest"])
        mp.yolo_half.setChecked(current_set["half"])
        mp.run_on_main_dir.setChecked(current_set["run_on_main_dir"])
        mp.process_video.setChecked(current_set.get("process_video", True))
        mp.task.setCurrentIndex(max(mp.task.findData(current_set["task"]), 0))
        saved_mt = current_set["model_type"]
        idx = mp.model_type.findData(saved_mt)   # extension: match by userData
        if idx >= 0:
            mp.model_type.setCurrentIndex(idx)
        else:
            mp.model_type.setCurrentText(saved_mt)  # built-in: match by text
        
        # Restore distance settings
        mp.fov_data = current_set.get("fov_table", {})
        mp.ref_points = current_set.get("reference_points", {})
        mp.country_data = current_set.get("station_country", {})
        mp.extract_temperature.setChecked(current_set.get("extract_temperature", False))
        mp.fast_detection.setChecked(current_set.get("fast_detection", False))
        if self.image_or_dir:
            media = Path(self.image_or_dir)
            mp.media_dir = str(media if media.is_dir() else media.parent)
        mp.estimate_distance.setChecked(current_set.get("estimate_distance", False))
        saved_depth = current_set.get("depth_model", "")
        saved_depth = RENAMED_DEPTH_MODELS.get(saved_depth, saved_depth)
        if saved_depth:
            idx = mp.depth_model_combo.findData(saved_depth)
            if idx >= 0:
                mp.depth_model_combo.setCurrentIndex(idx)
        mp.toggle_distance_controls()

        mp.setWindowModality(Qt.ApplicationModal)
        if mp.exec_() == mp.Accepted:
            self.inference_param = mp.inference_param
            dump_json(dict_obj=self.inference_param)

    def select_folder(self):
        global selected_folder
        selected_folder = QFileDialog.getExistingDirectory(self, tr("Select Folder"))
        if selected_folder :
            IMG_PATH.clear()
            self.single_media = False
            self.image_or_dir = selected_folder
            self.file_model.setRootPath('.')
            root_index = self.file_model.index(selected_folder)
            self.dir_tree_view.setRootIndex(root_index)
            self.dir_tree_view.expand(root_index)
            self.tree_fit_timer.start()
            self.thumbnail_list.show_folder(self.media_files(selected_folder))

        return selected_folder
    

    def filter_detection(self):
        """Copy each analysed image into has_target/ (something counted) or no_target/ beside it."""
        if not selected_folder:
            missed_folder()
            return
        copied, errors = 0, []
        for json_path in Path(selected_folder).rglob("detections.json"):
            if "frames" in json_path.parts:
                continue
            try:
                data = load_json(fp=json_path)
            except Exception as e:
                errors.append(str(e))
                continue
            # An image is a target if any of its entries (one per species) counts something
            images = {}
            for entry in data.values():
                if not isinstance(entry, dict) or not entry.get("media_path"):
                    continue
                path = Path(entry["media_path"])
                if not path.exists():               # folder moved since detection
                    path = json_path.parent / path.name
                images[path] = images.get(path, False) or (entry.get("count") or 0) > 0
            for path, has_target in images.items():
                if not path.exists():
                    errors.append(tr("File not found: {path}").format(path=path))
                    continue
                destination = path.parent / ("has_target" if has_target else "no_target")
                destination.mkdir(exist_ok=True)
                shutil.copy(str(path), str(destination / path.name))
                copied += 1
        if errors:
            self.statusbar.showMessage(tr("Error: {error}").format(error=errors[0]), MESSAGE_DELAY)
        else:
            self.statusbar.showMessage(
                tr("Split applied to {count} image(s) ✅").format(count=copied), MESSAGE_DELAY)


    def select_an_image(self):
        IMG_PATH.clear()
        selected_media, _ = QFileDialog.getOpenFileName(
            self, tr("Select media"), ".",
            tr("All media") + " (*.jpg *.JPG *.jpeg *.JPEG *.mp4 *.MP4 *.avi *.AVI *.mov *.MOV *.mkv *.MKV);;"
            + tr("Images") + " (*.jpg *.JPG *.jpeg *.JPEG);;"
            + tr("Videos") + " (*.mp4 *.MP4 *.avi *.AVI *.mov *.MOV *.mkv *.MKV)"
        )
        if selected_media:
            self.image_or_dir = selected_media
            global selected_file_path
            selected_file_path = selected_media
            # Only the chosen file: empty folder tree, one thumbnail, and
            # Previous / Next stay on it (as before thumbnails were added)
            self.single_media = True
            global all_files
            all_files = [str(Path(selected_media))]
            self.current_selected_media = 0
            sm = self.dir_tree_view.selectionModel()
            sm.blockSignals(True)
            sm.clearSelection()
            self.file_model.setRootPath(str(Path(selected_media).parent))
            self.dir_tree_view.setRootIndex(self.file_model.index(selected_media))
            sm.blockSignals(False)
            self.tree_fit_timer.start()
            self.thumbnail_list.show_folder(all_files, current=selected_media)

            self.display_media(selected_media)
            self.update_metadata(selected_media)
            self.update_inference_result(selected_media)
            self.update_custom_tags(selected_media)
            self.previous_media.show()
            self.next_media.show()
            self.play_media.show()
            IMG_PATH.append(selected_media)
            return selected_media
        

    def on_image_selected(self, selected):
        # Get the index of the selected item
        indexes = selected.indexes()

        if indexes:
            index = indexes[0]  # We are interested in the first (and only) selected index
            folder = self.file_model.filePath(index)
            in_folder = selected_file_path and Path(selected_file_path).parent == Path(folder)
            current = selected_file_path if in_folder else None
            self.thumbnail_list.show_folder(self.media_files(folder), current=current)

    def visible_folder_rows(self, parent):
        rows = 0
        for r in range(self.file_model.rowCount(parent)):
            index = self.file_model.index(r, 0, parent)
            rows += 1
            if self.dir_tree_view.isExpanded(index):
                rows += self.visible_folder_rows(index)
        return rows

    def fit_folder_tree(self):
        tree = self.dir_tree_view
        rows =self.visible_folder_rows(tree.rootIndex())
        row_height = tree.sizeHintForRow(0)
        if row_height <= 0:
            row_height = tree.fontMetrics().height() + 8
        total = sum(self.sidebar.sizes())
        if total <= 0:
            return
        tree_height = min(rows * row_height + (6 if rows else 0), int(total * 0.4))
        self.sidebar.setSizes([tree_height, total - tree_height])

    def media_files(self, folder):
        try:
            return [str(f) for f in sorted(Path(folder).iterdir())
                    if f.is_file() and f.suffix in MEDIA_EXT]
        except OSError:
            return []

    def open_media(self, path):
        global selected_file_path
        selected_file_path = path
        self.get_next_and_previous_media()
        self.previous_media.show()
        self.next_media.show()
        self.play_media.show()
        self.display_media(path)
        self.update_metadata(path)
        self.update_inference_result(path)
        self.update_custom_tags(path)
        IMG_PATH.append(path)
        # The selection is reported before the media opens: recount the batch targets
        self.on_thumbnails_selected(self.thumbnail_list.selected_paths())


    def display_image(self, image_path, message = "Unable to load image"):
        self.shown_image_path = str(image_path)
        pixmap = QPixmap(image_path)
        if pixmap.isNull():
            self.image_display.setText(message)
            self.view_detection.setEnabled(False)
            self.mag_filter.set_pixmap(None)
        else:
            self.mag_filter.set_pixmap(pixmap)
            ratio = self.image_display.devicePixelRatioF()
            shown = pixmap.scaled(self.image_display.size() * ratio,
                                  Qt.KeepAspectRatio, Qt.SmoothTransformation)
            shown.setDevicePixelRatio(ratio)
            self.image_display.setPixmap(shown)
        self.box_overlay.set_image_size(pixmap.width(), pixmap.height())
        self.box_overlay.refresh_boxes()


    def get_next_and_previous_media(self):

        try:
            if selected_file_path:
                global all_files
                if self.single_media:
                    all_files = [str(Path(selected_file_path))]
                else:
                    all_files = self.media_files(Path(selected_file_path).parent)
                idx = all_files.index(str(Path(selected_file_path)))
                self.current_selected_media = idx
                return idx, all_files
        except:
            pass

            
    def show_previous_media(self):
        try:
            if self.current_selected_media > 0:
                self.current_selected_media -= 1
                path = all_files[self.current_selected_media]
                self.display_media(path)
                self.update_metadata(path)
                self.update_inference_result(path)
                self.update_custom_tags(path)
                IMG_PATH.append(path)
                self.thumbnail_list.highlight(path)
        except:
            pass

    def show_next_media(self):
        try:
            if self.current_selected_media >= 0 and self.current_selected_media < (len(all_files) - 1):
                self.current_selected_media += 1
                path = all_files[self.current_selected_media]
                self.display_media(path)
                self.update_metadata(path)
                self.update_inference_result(path)
                self.update_custom_tags(path)
                IMG_PATH.append(path)
                self.thumbnail_list.highlight(path)
        except:
            pass


    # Media helpers 
    def update_metadata(self, path):
        if self.is_video(path):
            self.metadata_text.setText(get_video_metadata(path))
        else:
            try:
                metadata_i, _ = get_metadata(path)
                self.metadata_text.setText(metadata_i)
            except:
                self.metadata_text.setText(str(get_metadata(path)))

    def clear_inference_form(self):
        for i in reversed(range(self.inference_form_vlay.count())):
            item = self.inference_form_vlay.itemAt(i)
            w = item.widget() if item else None
            if w:
                w.deleteLater()
        self.inference_cards.clear()
        self.removed_inference_keys = []

    def add_temperature_card(self, entries):
        """The shown image's temperature, editable like the species count."""
        value = next((e["temperature_c"] for e in entries.values()
                      if e.get("temperature_c") is not None), None)
        card = QFrame()
        card.setProperty("card", True)
        row = QHBoxLayout(card)
        row.setContentsMargins(12, 10, 12, 10)
        row.setSpacing(10)
        label = QLabel(tr("Temperature (°C)"))
        label.setProperty("columnHeader", True)
        row.addWidget(label)
        self.temperature_edit = QLineEdit("" if value is None else f"{value:g}")
        self.temperature_edit.setMaximumWidth(120)
        # Up to 2 digits, optional sign, one decimal with "." or ","
        self.temperature_edit.setValidator(
            QRegularExpressionValidator(QRegularExpression(r"-?\d{0,2}([.,]\d?)?")))
        self.temperature_edit.editingFinished.connect(self.save_temperature)
        row.addWidget(self.temperature_edit)
        row.addStretch()
        self.inference_form_vlay.addWidget(card)

    def save_temperature(self):
        json_path, image_path = self.current_json_path, self.current_image_path_for_form
        if not json_path or not image_path:
            return
        text = self.temperature_edit.text().strip().replace(",", ".").rstrip(".")
        try:
            value = round(float(text), 1) if text not in ("", "-") else None
        except ValueError:
            return
        changed = {"temperature_c": value, "ocr_flag": None}
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            stem = Path(image_path).stem
            for key, entry in data.items():
                if isinstance(entry, dict) and (key == stem or key.startswith(stem + "_")
                                                or key.startswith(stem + "-")):
                    entry.update(changed)
            self.write_detections(tr("Edit temperature"), json_path, data, [image_path],
                                  merge_key=f"temperature:{image_path}")
            for card in self.inference_cards:       # their copy is written back on species edits
                card.entry.update(changed)
        except Exception:
            invalid_edit()

    def update_inference_result(self, file_path):
        fp = Path(file_path)
        candidates = [
            fp.parent / "detections.json",
            fp.parent.parent / "detections.json",
        ]
        if fp.parent.name == "detections":
            candidates.append(fp.parent.parent.parent / "detections.json")
        json_path = next((str(p) for p in candidates if p.exists()), None)

        self.clear_inference_form()
        self.current_json_path = None
        self.current_image_path_for_form = None

        if json_path:
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    all_detections = json.load(f)

                stem = fp.stem
                if "media_path" in all_detections:
                    # Legacy flat-dict format
                    if Path(all_detections.get("media_path", "")) == fp:
                        self.updating_inference = True
                        card = SpeciesCard(
                            json_key="",
                            species=all_detections.get("species", ""),
                            count=int(all_detections.get("count", 0)),
                            entry=all_detections,
                        )
                        self.inference_form_vlay.addWidget(card)
                        self.inference_cards.append(card)
                        self.updating_inference = False
                        self.connect_inference_card(card)
                        self.current_json_path = json_path
                        self.current_image_path_for_form = str(file_path)
                        self.edit_inference.setEnabled(True)
                        self.view_detection.setEnabled(True)
                        return
                else:
                    entries = {
                        k: v for k, v in all_detections.items()
                        if isinstance(v, dict) and (
                            k == stem
                            or k.startswith(stem + "_")
                            or k.startswith(stem + "-")
                        )
                    }
                    if entries:
                        self.updating_inference = True
                        self.current_json_path = json_path
                        self.current_image_path_for_form = str(file_path)
                        self.add_temperature_card(entries)
                        for key, entry in entries.items():
                            species = entry.get("species", "")
                            count = int(entry.get("count", 0))
                            card = SpeciesCard(json_key=key, species=str(species),
                                               count=count, entry=entry)
                            self.inference_form_vlay.addWidget(card)
                            self.inference_cards.append(card)
                        self.updating_inference = False
                        for card in self.inference_cards:
                            self.connect_inference_card(card)
                        self.edit_inference.setEnabled(True)
                        self.view_detection.setEnabled(True)
                        return
            except Exception:
                pass

        self.updating_inference = False
        self.edit_inference.setEnabled(False)
        self.view_detection.setEnabled(False)

    def is_video(self, path):
        return Path(path).suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']

    def set_video_controls_visible(self, visible):
        self.video_seek_slider.setVisible(visible)
        self.video_current_time.setVisible(visible)
        self.video_total_time.setVisible(visible)
        #self.stop_media.setVisible(visible)
        self.jump_back_btn.setVisible(visible)
        self.jump_forward_btn.setVisible(visible)

    def display_media(self, path):
        if self.is_video(path):
            self.enter_video_mode(path)
        else:
            self.enter_image_mode()
            self.display_image(path)

    def enter_image_mode(self):
        self.media_player.stop()
        self.media_stack.setCurrentIndex(0)
        self.play_media.setEnabled(False)
        self.set_video_controls_visible(False)

    def enter_video_mode(self, video_path):
        self.mag_overlay.hide()   # lens irrelevant while video plays
        self.action_draw_box.setChecked(False)
        self.action_erase_box.setChecked(False)
        self.media_stack.setCurrentIndex(1)
        self.play_media.setEnabled(True)
        self.set_video_controls_visible(True)
        self.media_player.setMedia(QMediaContent(QUrl.fromLocalFile(video_path)))
        self.media_player.play()

    # Video controls

    def toggle_play_pause(self):
        if self.media_stack.currentIndex() != 1:
            return
        if self.media_player.state() == QMediaPlayer.PlayingState:
            self.media_player.pause()
        else:
            self.media_player.play()

    def jump_backward(self):
        self.media_player.setPosition(max(0, self.media_player.position() - 10000))

    def jump_forward(self):
        self.media_player.setPosition(
            min(self.media_player.duration(), self.media_player.position() + 10000)
        )

    def on_slider_pressed(self):
        self.slider_dragging = True

    def on_slider_released(self):
        self.slider_dragging = False
        self.media_player.setPosition(self.video_seek_slider.value())

    def on_position_changed(self, position):
        if not self.slider_dragging:
            self.video_seek_slider.setValue(position)
        self.video_current_time.setText(self.format_time(position))

    def on_duration_changed(self, duration):
        self.video_seek_slider.setRange(0, duration)
        self.video_total_time.setText(self.format_time(duration))

    def on_player_state_changed(self, state):
        if state == QMediaPlayer.PlayingState:
            self.play_media.setIcon(
                self.style().standardIcon(self.style().SP_MediaPause)
            )
        else:
            self.play_media.setIcon(themed_icon("play", self._dark_mode))

    @staticmethod
    def format_time(ms):
        s = ms // 1000
        return f"{s // 60:02d}:{s % 60:02d}"

    # Map

    def show_on_map(self):
            # Initialize a folium map centered on the provided coordinates
            try:
                image_path = IMG_PATH[-1]
            except:
                missed_path()
                return

            try:
                _, gps_i = get_metadata(image_path)
                gps_i = gps_i.split(sep="\n")
                lat = float(gps_i[1].split(sep=":")[1].strip().split(sep=" ")[0].strip())
                lon = float(gps_i[2].split(sep=":")[1].strip().split(sep=" ")[0].strip())
                #alt = float(gps_i[3].split(sep=":")[1].strip().split(sep=" ")[0].strip())
                
                self.leaflet_map(lat = lat, lon = lon)

            except:
                missed_gps()

    def single_detection(self):
        try:
            parameters  = load_json()
            model_weight = load_weight()

            try:
                media_path = IMG_PATH[-1]
            except:
                missed_path()
                return

            # Extensions are self-contained
            mt = parameters.get("model_type", "")
            is_ext = mt in INSTALLED_EXTENSIONS
            if not is_ext:
                no_weight()
                return

            is_vid = self.is_video(media_path)
            vid_stride = parameters.get("vid_stride", 5)
            to_save = None

            if is_vid and not parameters.get("process_video", True):
                self.statusbar.showMessage(tr("Video processing is disabled. Enable it in Inference Parameters."), MESSAGE_DELAY)
                return

            self.statusbar.showMessage(tr("Running…"))
            QApplication.processEvents()

            if parameters["task"] == "Detection":
                # Detection-extension path
                if is_ext:
                    ext_info = INSTALLED_EXTENSIONS[mt]
                    if ext_info["status"] != "ready":
                        self.statusbar.showMessage(
                            tr("Extension '{name}' weights not downloaded.").format(name=mt), MESSAGE_DELAY)
                        return
                    adapter = load_adapter(ext_info, device=parameters["device"], fast_detector=fast_detector(parameters))
                    if is_vid:
                        result_dict = extension_video_classification(
                            video_path=media_path,
                            adapter=adapter,
                            conf_thres=parameters["conf"],
                            vid_stride=vid_stride,
                            class_filter=parameters.get("class_of_interest"),
                            country=station_country(parameters, Path(media_path).parent),
                        )
                        to_save = split_json_obj(json_obj=result_dict, classif=True) if result_dict else None
                    else:
                        entry = extension_single_classification(
                            image_path=media_path,
                            adapter=adapter,
                            conf_thres=parameters["conf"],
                            class_filter=parameters.get("class_of_interest"),
                            country=station_country(parameters, Path(media_path).parent),
                        )
                        to_save = str(entry)

            elif parameters["task"] == "Classification":
                model_type = parameters["model_type"]

                # Model-extension path
                if model_type in INSTALLED_EXTENSIONS:
                    ext_info = INSTALLED_EXTENSIONS[model_type]
                    if ext_info["status"] != "ready":
                        self.statusbar.showMessage(
                            tr("Extension '{name}' weights not downloaded.").format(name=model_type), MESSAGE_DELAY)
                        return
                    adapter = load_adapter(ext_info, device=parameters["device"], fast_detector=fast_detector(parameters))
                    if is_vid:
                        result_dict = extension_video_classification(
                            video_path=media_path,
                            adapter=adapter,
                            conf_thres=parameters["conf"],
                            vid_stride=vid_stride,
                            class_filter=parameters.get("class_of_interest"),
                            country=station_country(parameters, Path(media_path).parent),
                        )
                        to_save = split_json_obj(json_obj=result_dict, classif=True) if result_dict else None
                    else:
                        result_dict = extension_single_classification(
                            image_path=media_path,
                            adapter=adapter,
                            conf_thres=parameters["conf"],
                            class_filter=parameters.get("class_of_interest"),
                            country=station_country(parameters, Path(media_path).parent),
                        )
                        to_save = split_json_obj(json_obj=result_dict)

                # Built-in YoloV5 / YoloV8/9 path
            self.statusbar.showMessage(tr("Done ✅"), MESSAGE_DELAY)
            if to_save:
                if not is_vid:
                    self.update_inference_result(media_path)
                else:
                    self.view_detection.setEnabled(True)
                    self.edit_inference.setEnabled(True)

            if to_save and (self.inference_param.get("estimate_distance")
                            or self.inference_param.get("extract_temperature")):
                self.last_detection_folder = str(Path(media_path).parent)
                self.run_post_steps(self.last_detection_folder, single_folder=True)

        except Exception as e:
            general_error(e)


    def show_detection(self, image_path):
        try:
            image_path = IMG_PATH[-1]
        except:
            missed_path()
            return
        image_path = Path(Path(image_path).parent, "detections", Path(image_path).name)
        self.enter_image_mode()  # annotated result is always a JPEG, show image page
        self.display_image(str(image_path), message="Run detection or classification before to click 'View'")

    # Bounding box editing

    def set_box_mode(self, mode, on):
        other = self.action_erase_box if mode == "draw" else self.action_draw_box
        if on:
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
            self.box_overlay.set_mode(mode)
        elif self.box_overlay.mode == mode:
            self.box_overlay.set_mode(None)

    def box_target(self):
        """Return (original image path, detections.json path) for the shown image, or None."""
        if self.media_stack.currentIndex() != 0:
            return None
        try:
            path = Path(IMG_PATH[-1])
        except IndexError:
            return None
        if path.parent.name == "detections":
            path = path.parent.parent / path.name
        if self.is_video(str(path)):
            return None
        json_path = Path(self.current_json_path) if self.current_json_path else path.parent / "detections.json"
        return path, json_path

    def image_entries(self, data, image_path):
        """JSON entries that belong to *image_path*, keyed as in the file."""
        return {
            k: v for k, v in data.items()
            if isinstance(v, dict) and (
                Path(v.get("media_path", "")).name == image_path.name
                or (not v.get("media_path") and k == image_path.stem)
            )
        }

    def read_detections(self, json_path):
        if not json_path.exists():
            return {}
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "media_path" in data:
            self.statusbar.showMessage(
                tr("This detection file uses an old format and cannot be edited."), MESSAGE_DELAY)
            return None
        return data

    def image_boxes(self):
        target = self.box_target()
        if not target:
            return []
        image_path, json_path = target
        try:
            data = self.read_detections(json_path) or {}
        except Exception:
            return []
        boxes = []
        for key, entry in self.image_entries(data, image_path).items():
            for index, det in enumerate(entry.get("detections") or []):
                bbox = det.get("bbox")
                if bbox and len(bbox) >= 4:
                    boxes.append((key, index, [float(v) for v in bbox[:4]]))
        return boxes

    def add_manual_box(self, bbox):
        target = self.box_target()
        if not target:
            return
        image_path, json_path = target
        data = self.read_detections(json_path)
        if data is None:
            return
        entries = self.image_entries(data, image_path)

        # Species already on this image first, then the current model's classes
        choices = [e.get("species", "") for e in entries.values()]
        manifest = INSTALLED_EXTENSIONS.get(self.inference_param.get("model_type", ""), {}).get("manifest", {})
        choices += manifest.get("classes", [])
        choices = [c for c in dict.fromkeys(choices) if c and c != "Empty"]
        if self.last_box_species in choices:
            current = choices.index(self.last_box_species)
        else:
            current = 0

        dialog = NewBoxDialog(choices, current, bool(self.inference_param.get("estimate_distance")), self)
        species = dialog.species() if dialog.exec_() == QDialog.Accepted else ""
        if not species:
            self.box_overlay.refresh_boxes()
            return
        self.last_box_species = species

        key = next((k for k, e in entries.items() if e.get("species") == species), None)
        if key is None:
            # A real annotation replaces the blank-trigger record of this image
            for k, e in entries.items():
                if e.get("species") == "Empty" and not e.get("detections"):
                    data.pop(k)
            entry = dect_or_clf_dict(image_path=str(image_path), image_id=image_path.stem,
                                     count=0, category=species)
            entry["species"] = species
            entry["detections"] = []
            key = f"{image_path.stem}_{species}"
            data[key] = entry

        entry = data[key]
        if entry.get("detections") is None:
            entry["detections"] = []
        entry["detections"].append({
            "species": species,
            "confidence": None,
            "bbox": [round(v, 1) for v in bbox],
            "manual": True,
        })
        entry["count"] = int(entry.get("count") or 0) + 1
        self.save_box_edit(image_path, json_path, data, tr("Box added: {species}").format(species=species))
        if dialog.estimate:
            self.estimate_box_distance(image_path, json_path)

    def estimate_box_distance(self, image_path, json_path):
        """Distances of this image's boxes, after one was drawn, with its station's reference points.
        All its boxes are recomputed: the new animal may hide a reference point."""
        if self.box_dist_worker and self.box_dist_worker.isRunning():
            self.statusbar.showMessage(tr("A distance estimation is already running."), MESSAGE_DELAY)
            return
        self.box_dist_worker = DistanceWorker(json_path.parent, self.inference_param, only_media=image_path)
        self.box_dist_worker.progress.connect(lambda msg: self.statusbar.showMessage(msg))
        self.box_dist_worker.distance_done.connect(lambda _: self.show_box_distance(image_path, json_path))
        self.box_dist_worker.error_occurred.connect(self.on_distance_error)
        self.box_dist_worker.start()

    def show_box_distance(self, image_path, json_path):
        data = self.read_detections(json_path) or {}
        boxes = [d for e in self.image_entries(data, image_path).values()
                 for d in (e.get("detections") or []) if d.get("manual")]
        new = boxes[-1] if boxes else {}
        if new.get("distance_m") is not None:
            message = tr("Distance of the new box: {distance} m ({method})").format(
                distance=new["distance_m"], method=new.get("distance_method"))
        else:
            message = tr("No distance for the new box: {method}").format(method=new.get("distance_method"))
        if self.current_media_path() == Path(image_path):
            self.update_inference_result(str(image_path))
        self.statusbar.showMessage(message, MESSAGE_DELAY)

    def delete_box(self, key, index):
        target = self.box_target()
        if not target:
            return
        image_path, json_path = target
        data = self.read_detections(json_path)
        entry = (data or {}).get(key)
        detections = (entry or {}).get("detections") or []
        if index >= len(detections):
            return
        species = entry.get("species", "")
        detections.pop(index)
        entry["count"] = max(0, int(entry.get("count") or 0) - 1)

        if not detections and entry["count"] == 0:
            data.pop(key)
            if not self.image_entries(data, image_path):
                # Keep the image in the report as a blank trigger
                empty = dect_or_clf_dict(image_path=str(image_path), image_id=image_path.stem,
                                         count=0, category="Empty")
                empty["species"] = "Empty"
                empty["detections"] = []
                data[image_path.stem] = empty
        self.save_box_edit(image_path, json_path, data, tr("Box deleted: {species}").format(species=species))

    def save_box_edit(self, image_path, json_path, data, message):
        try:
            self.write_detections(message, json_path, data, [image_path])
            detections = [d for e in self.image_entries(data, image_path).values()
                          for d in (e.get("detections") or [])]
            draw_and_save_annotated(str(image_path), detections)
        except Exception as e:
            general_error(e)
            return
        self.update_inference_result(str(image_path))
        self.display_image(str(image_path.parent / "detections" / image_path.name))
        self.statusbar.showMessage(message, MESSAGE_DELAY)

    # ───────────────────────────
    # UNDO / REDO
    # ───────────────────────────
    def write_detections(self, label, json_path, data, images, merge_key=None):
        """Write detections.json, keeping its previous content for Undo.
        Returns False (and writes nothing) when the content is unchanged."""
        json_path = Path(json_path)
        text = json.dumps(data, indent=4)
        if json_path.exists() and json_path.read_text(encoding="utf-8") == text:
            return False
        self.history.record(label, [json_path], images, merge_key)
        json_path.write_text(text, encoding="utf-8")
        self.update_history_actions()
        return True

    def update_history_actions(self):
        self.action_undo.setEnabled(self.history.can_undo())
        self.action_redo.setEnabled(self.history.can_redo())
        undo_label, redo_label = self.history.next_undo_label(), self.history.next_redo_label()
        self.action_undo.setToolTip(tr("Undo") + (f": {undo_label}" if undo_label else "") + " (Ctrl+Z)")
        self.action_redo.setToolTip(tr("Redo") + (f": {redo_label}" if redo_label else "") + " (Ctrl+Y)")

    def undo_edit(self):
        self.after_history(self.history.undo(), tr("Undone"))

    def redo_edit(self):
        self.after_history(self.history.redo(), tr("Redone"))

    def current_media_path(self):
        """The open media's original path (not its annotated copy), or None."""
        try:
            path = Path(IMG_PATH[-1])
        except IndexError:
            return None
        if path.parent.name == "detections":
            path = path.parent.parent / path.name
        return path

    def media_json_path(self, image_path):
        image_path = Path(image_path)
        for candidate in (image_path.parent / "detections.json",
                          image_path.parent.parent / "detections.json"):
            if candidate.exists():
                return candidate
        return None

    def redraw_annotated(self, image_path):
        """Redraw an image's annotated copy from its detections after Undo/Redo."""
        image_path = Path(image_path)
        annotated = image_path.parent / "detections" / image_path.name
        json_path = self.media_json_path(image_path)
        try:
            data = json.loads(json_path.read_text(encoding="utf-8")) if json_path else {}
        except Exception:
            return
        if "media_path" in data:      # legacy flat format, never edited
            return
        boxes = BatchEdit.target_boxes(data, image_path)
        if boxes or annotated.exists():
            draw_and_save_annotated(str(image_path), boxes)

    def after_history(self, step, verb):
        if step is None:
            return
        for image in step["images"]:
            if not self.is_video(image):
                self.redraw_annotated(image)
        current = self.current_media_path()
        if current is not None:
            self.update_inference_result(str(current))
            self.update_custom_tags(str(current))
            shown = getattr(self, "shown_image_path", None)
            if shown and self.media_stack.currentIndex() == 0:
                QPixmapCache.clear()      # the annotated copy may have the same size and timestamp
                self.display_image(shown)
        self.update_history_actions()
        self.statusbar.showMessage(f"{verb}: {step['label']}", MESSAGE_DELAY)

    # ───────────────────────────
    # BATCH CHANGE
    # ───────────────────────────
    def on_thumbnails_selected(self, paths):
        current = self.current_media_path()
        self.batch_targets = [p for p in paths
                              if current is None or Path(p) != current
                              if not self.is_video(p)]
        count = len(self.batch_targets)
        usable = count > 0 and current is not None and not self.is_video(str(current))
        self.batch_change_btn.setText(tr("Batch change ({n})").format(n=count))
        self.batch_change_btn.setVisible(usable)

    def batch_change(self):
        source = self.current_media_path()
        targets = [Path(p) for p in self.batch_targets]
        if source is None or not targets:
            return
        # Keep any edit still pending on the open image
        self.save_inference_edit(silent=True)
        self.save_current_media_tags(silent=True)

        json_path = Path(self.current_json_path) if self.current_json_path \
            else self.media_json_path(source) or source.parent / "detections.json"
        data = {}
        if json_path.exists():
            data = self.read_detections(json_path)
            if data is None:
                return
        summary = BatchEdit.source_summary(data, source)
        det_folder = Path(self.det_folder(str(source)))
        source_tags = load_media_tags(det_folder, source.name) if self.tag_definitions else []

        dialog = BatchEdit.BatchChangeDialog(source.name, len(targets), summary, bool(source_tags), self)
        if dialog.exec_() != QDialog.Accepted:
            return
        options = dialog.options()

        self.history.record(tr("Batch change ({n} images)").format(n=len(targets)) if len(targets) > 1
                            else tr("Batch change (1 image)"),
                            [json_path, det_folder / "custom_tags.json"], targets)

        def make_entry(path, species, count):
            return dect_or_clf_dict(image_path=str(path), image_id=Path(path).stem,
                                    count=count, category=species)

        try:
            if options["species"] or options["boxes"] or options["temperature"]:
                for target in targets:
                    BatchEdit.apply_to_target(data, source, target, options, make_entry)
                json_path.write_text(json.dumps(data, indent=4), encoding="utf-8")
                for target in targets:
                    draw_and_save_annotated(str(target), BatchEdit.target_boxes(data, target))
            if options["tags"]:
                for target in targets:
                    save_media_tags(self.det_folder(str(target)), target.name,
                                    [dict(entry) for entry in source_tags])
        except Exception as e:
            general_error(e)
        self.update_history_actions()
        message = (tr("Batch change applied to {n} images. Undo with Ctrl+Z.").format(n=len(targets))
                   if len(targets) > 1 else tr("Batch change applied to 1 image. Undo with Ctrl+Z."))
        self.statusbar.showMessage(message, MESSAGE_DELAY)


    def connect_inference_card(self, card):
        card.species_edit.editingFinished.connect(self.auto_save_inference)
        card.count_spin.valueChanged.connect(self.auto_save_inference)
        card.rm_btn.clicked.connect(lambda: self.remove_inference_card(card))

    def remove_inference_card(self, card):
        if card.json_key:
            self.removed_inference_keys.append(card.json_key)
        self.inference_form_vlay.removeWidget(card)
        self.inference_cards = [c for c in self.inference_cards if c is not card]
        card.deleteLater()
        self.auto_save_inference()

    def auto_save_inference(self, *args):
        if self.updating_inference:
            return
        self.save_inference_edit(silent=True)

    def edit_detection_result(self):
        card = SpeciesCard(json_key="", species="", count=0)
        self.inference_form_vlay.addWidget(card)
        self.inference_cards.append(card)
        self.connect_inference_card(card)


    def save_inference_edit(self, silent=False):
        json_path = self.current_json_path
        image_path = self.current_image_path_for_form
        if not json_path or not image_path or not (self.inference_cards or self.removed_inference_keys):
            return

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                all_detections = json.load(f)

            stem = Path(image_path).stem

            # Remove old keys for the cards we are about to rewrite, and of removed cards
            removed = [all_detections.get(k) for k in self.removed_inference_keys]
            for key in [c.json_key for c in self.inference_cards] + self.removed_inference_keys:
                if key and key in all_detections:
                    all_detections.pop(key)

            for card in self.inference_cards:
                new_species = card.species_edit.text().strip()
                new_count = card.count_spin.value()
                if not new_species:
                    continue
                entry = dict(card.entry)
                entry["species"] = new_species
                entry["count"] = new_count
                entry["detections"] = [dict(d, species=new_species)
                                       for d in (entry.get("detections") or [])]
                new_key = f"{stem}_{new_species}"
                all_detections[new_key] = entry
                card.json_key = new_key

            if not BatchEdit.image_entries(all_detections, image_path):
                # Every species removed: keep the image in the report as a blank trigger
                template = next((e for e in removed if e), None)
                empty = dict(template) if template else dect_or_clf_dict(
                    image_path=str(image_path), image_id=stem, count=0, category="Empty")
                empty.update({"species": "Empty", "category": "Empty", "count": 0, "detections": []})
                all_detections[stem] = empty
            self.removed_inference_keys = []

            if self.write_detections(tr("Edit species"), json_path, all_detections, [image_path],
                                     merge_key=f"species:{image_path}"):
                self.redraw_annotated(image_path)

            if not silent:
                self.statusbar.showMessage(tr("Change applied ✅"), MESSAGE_DELAY)

        except Exception:
            if not silent:
                invalid_edit()

    def multiple_detection(self):
        try:
            parameters   = load_json()
            model_weight = load_weight()
            mt = parameters.get("model_type", "")
            is_ext = mt in INSTALLED_EXTENSIONS
            if not is_ext and (model_weight == "" or not Path(model_weight).exists()):
                no_weight()
                return
        except Exception as e:
            f"ERROR: {e}"

        try:
            main_subdir = load_json()
            folder_path = selected_folder
            if folder_path:
                media_inside = [fls for fls in Path(folder_path).iterdir()
                                if fls.is_file() and fls.suffix in (IMAGE_EXT | VIDEO_EXT)]
                if len(media_inside) == 0 and main_subdir["run_on_main_dir"]:
                    missed_folder()
                    return
                # If distance or temperature is requested and detections already exist,
                # skip re-detection and go straight to those steps.
                if (self.inference_param.get("estimate_distance")
                        or self.inference_param.get("extract_temperature")):
                    fp = Path(folder_path)
                    if main_subdir["run_on_main_dir"]:
                        existing = [(fp / "detections.json").exists()]
                        unfinished = (fp / PROGRESS_FILE).exists()
                    else:
                        existing = [p.exists() for p in fp.rglob("detections.json")
                                    if "frames" not in p.parts]
                        unfinished = any(True for _ in fp.rglob(PROGRESS_FILE))
                    if any(existing) and not unfinished:      # a stopped run goes on first
                        self.last_detection_folder = folder_path
                        self.on_detection_done(tr("Detections found – running distance estimation…"))
                        return

                # Create the worker and pass the folder path
                self.last_detection_folder = folder_path
                self.worker = DetectionWorker(folder_path, main_subdir=main_subdir["run_on_main_dir"],
                                                 conf_thres= main_subdir["conf"])
                self.worker.detection_done.connect(self.on_detection_done)
                self.worker.error_occurred.connect(self.on_detection_error)
                self.worker.error_occurred.connect(self.stop_spinner)
                self.worker.log_message.connect(self.update_log)
                self.start_spinner()
                self.worker.start()
            else:
                missed_folder()
        except:
            missed_folder()

    def update_log(self, message):
        if message.startswith(PROGRESS_MARK):
            self.statusbar.showMessage(message[len(PROGRESS_MARK):])
            return
        self.batch_detection_log.append(message)

    def on_detection_done(self, message):
        self.statusbar.showMessage(message, MESSAGE_DELAY)
        folder = getattr(self, "last_detection_folder", None)
        if folder:
            self.run_post_steps(folder)
        else:
            self.finish_run()

    def run_post_steps(self, folder, single_folder=False):
        """After detection: distance estimation, then temperature extraction, if enabled."""
        if not self.inference_param.get("estimate_distance"):
            self.run_temperature(folder, single_folder)
            return
        if not self.inference_param.get("reference_points"):
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.warning(
                self, tr("Distance estimation"),
                tr("No reference points are set for any station, so no distance can be "
                   "estimated.\n\nOpen Inference parameters \u2192 Stations, "
                   "and mark 3 or more objects at measured distances per station."))
            if not self.inference_param.get("fov_table"):     # angles need a field of view
                self.run_temperature(folder, single_folder)
                return
        self.dist_worker = DistanceWorker(folder, self.inference_param, single_folder=single_folder)
        self.dist_worker.progress.connect(lambda msg: self.statusbar.showMessage(msg))
        self.dist_worker.distance_done.connect(
            lambda msg: (self.statusbar.showMessage(msg, MESSAGE_DELAY),
                         self.run_temperature(folder, single_folder)))
        self.dist_worker.error_occurred.connect(
            lambda err: (self.finish_run(), self.on_distance_error(err)))
        self.start_spinner()
        self.dist_worker.start()

    def run_temperature(self, folder, single_folder=False):
        if not self.inference_param.get("extract_temperature") or not ensure_ocr_models(self):
            self.finish_run()
            return
        run_on_main_dir = single_folder or self.inference_param.get("run_on_main_dir", False)
        worker = TemperatureWorker(folder, run_on_main_dir, parent=self)
        dialog = QProgressDialog(tr("Reading the temperature on each image\u2026"), tr("Cancel"), 0, 0, self)
        dialog.setWindowTitle(tr("Extract temperature"))
        dialog.setMinimumDuration(400)
        dialog.canceled.connect(worker.cancel)

        def on_progress(done, total):
            dialog.setMaximum(max(total, 1))
            dialog.setValue(done)

        def on_finished(summary, missing):
            dialog.reset()
            self.statusbar.showMessage(summary, MESSAGE_DELAY)
            if missing and not worker.cancelled and self.ask_strip_box(missing):
                self.run_temperature(folder, single_folder)     # again, with the new crop profile
                return
            self.finish_run()

        worker.progress.connect(on_progress)
        worker.finished_ok.connect(on_finished)
        worker.error_occurred.connect(lambda err: (dialog.reset(), self.finish_run(), general_error(err)))
        self.temperature_worker = worker
        self.start_spinner()
        worker.start()

    def ask_strip_box(self, missing):
        """Let the user draw the info strip for the first camera where it was not found."""
        from PyQt5.QtWidgets import QMessageBox
        camera, image = missing[0]
        count = sum(1 for key, _ in missing if key == camera)
        answer = QMessageBox.question(
            self, tr("Extract temperature"),
            tr("The info strip was not found on {count} image(s) from camera \"{camera}\". "
               "Draw it once on one image so Declas can read these images?").format(count=count, camera=camera))
        if answer != QMessageBox.Yes:
            return False
        dialog = StripBoxDialog(camera, image, parent=self)
        if dialog.exec_() != QDialog.Accepted or not dialog.canvas.box:
            return False
        StripOCR.save_profile(camera, dialog.canvas.box, "user")
        return True

    def finish_run(self):
        self.stop_spinner()
        self.play_completion_sound()

    def closeEvent(self, event):
        """Closing during a run stops it; otherwise the run went on hidden in the background."""
        running = [w for w in (getattr(self, name, None) for name in
                               ("worker", "dist_worker", "temperature_worker", "box_dist_worker"))
                   if w is not None and w.isRunning()]
        if not running:
            event.accept()
            return
        from PyQt5.QtWidgets import QMessageBox
        answer = QMessageBox.question(self, "Declas", tr("A run is in progress. Stop it and close Declas? The next run continues where it stopped."))
        if answer != QMessageBox.Yes:
            event.ignore()
            return
        for w in running:
            try:
                w.manager.shutdown()        # the DetectionWorker's helper process
            except Exception:
                pass
        self.app_settings.sync()
        os._exit(0)

    def on_detection_error(self, message):
        self.statusbar.showMessage(message, MESSAGE_DELAY)

    def on_distance_error(self, message):
        self.statusbar.showMessage(tr("Distance estimation failed"), MESSAGE_DELAY)
        general_error(message)

    def play_completion_sound(self):
        if self.app_settings.value("notification_sound", True, type=bool):
            sound_name = self.app_settings.value("notification_sound_file", "", type=str)
            sound_file = str(DECLAS_ROOT / "notifications" / sound_name) if sound_name else ""
            play_notification_sound(sound_file)

    def start_spinner(self):
        self.spinner_idx = 0
        self.spinner_label.setVisible(True)
        self.spinner_timer.start()

    def stop_spinner(self):
        self.spinner_timer.stop()
        self.spinner_label.setVisible(False)

    def tick_spinner(self):
        self.spinner_label.setText(self.spinner_chars[self.spinner_idx % len(self.spinner_chars)])
        self.spinner_idx += 1

    def open_extensions(self):
        """Open the Extension Manager dialog (non-modal — Declas stays interactive)."""
        # Re-use an already-open dialog instead of stacking multiple instances.
        if hasattr(self, "ext_dlg") and self.ext_dlg.isVisible():
            self.ext_dlg.raise_()
            self.ext_dlg.activateWindow()
            return
        self.ext_dlg = ExtensionManagerDialog(parent=self)
        self.ext_dlg.extension_changed.connect(self.reload_extensions)
        self.ext_dlg.show()
        self.ext_dlg.raise_()
        self.ext_dlg.activateWindow()

    def open_publish_guidelines(self):
        """Open the Publish guidelines dialog."""
        if hasattr(self, "pub_dlg") and self.pub_dlg.isVisible():
            self.pub_dlg.raise_()
            self.pub_dlg.activateWindow()
            return
        self.pub_dlg = PublishGuidelinesDialog(parent=self)
        self.pub_dlg.show()
        self.pub_dlg.raise_()
        self.pub_dlg.activateWindow()

    # ───────────────────────────
    # VALIDATE
    # ───────────────────────────
    def validation_folder(self):
        """The folder being worked on, or one the user picks."""
        folder = globals().get("selected_folder") or ""
        if not folder or not Path(folder).is_dir():
            folder = QFileDialog.getExistingDirectory(self, tr("Folder to validate"))
        return Path(folder) if folder else None

    def new_validation_set(self):
        from PyQt5.QtWidgets import QMessageBox
        root = self.validation_folder()
        if not root:
            return
        predictions = Validation.collect_predictions(root)
        if not predictions:
            QMessageBox.information(self, tr("Validate"), tr(
                "No analysed images in this folder. Run detection or classification first."))
            return
        from datetime import datetime
        old = Validation.set_path(root)
        if old.exists():
            if QMessageBox.question(self, tr("Validate"), tr(
                    "This folder already has a validation set. Start a new one? The current one is "
                    "kept as a backup file.")) != QMessageBox.Yes:
                return
            old.replace(old.with_name(f"validation_{datetime.now():%Y%m%d_%H%M%S}.json"))
        low_available = any(p["confidence"] is not None for preds in predictions.values() for p in preds)
        dialog = NewSetDialog(len(predictions), low_available, self)
        if dialog.exec_() != QDialog.Accepted:
            return
        o = dialog.options()
        model = self.inference_param.get("model_type", "")
        manifest = INSTALLED_EXTENSIONS.get(model, {}).get("manifest", {})
        vset = Validation.create_set(root, o["size"], low_confidence=o["low_confidence"],
                                     rare_labels=o["rare_labels"],
                                     model=manifest.get("display_name", model),
                                     model_classes=manifest.get("classes", []),
                                     blind=o["blind"], reviewer=o["reviewer"])
        Validation.save_set(root, vset)
        self.run_validation_review(root, vset)

    def run_validation_review(self, root, vset):
        review = ReviewWindow(root, vset, self)
        review.exec_()
        if review.finished_all:
            self.validation_results(root)

    def continue_validation(self):
        root = self.validation_folder()
        vset = Validation.load_set(root) if root else None
        if root and not vset:
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.information(self, tr("Validate"), tr(
                "No validation set in this folder yet. Use Validate › New validation set."))
        elif vset:
            self.run_validation_review(root, vset)

    def validation_results(self, root=None):
        root = root or self.validation_folder()
        vset = Validation.load_set(root) if root else None
        if root and not vset:
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.information(self, tr("Validate"), tr(
                "No validation set in this folder yet. Use Validate › New validation set."))
        elif vset:
            ResultsWindow(root, vset, INSTALLED_EXTENSIONS, self.inference_param.get("device", "cpu"),
                          self).exec_()

    def check_version(self, silent):
        """Compare this Declas with the version on the website, in the background."""
        if self.version_check and self.version_check.isRunning():
            return
        self.version_check = HelpMenu.VersionCheck(self)
        self.version_check.found.connect(
            lambda latest: HelpMenu.show_version_result(self, latest, silent))
        self.version_check.start()

    def reload_extensions(self):
        """Refresh the global extension registry after install / remove."""
        global INSTALLED_EXTENSIONS
        try:
            INSTALLED_EXTENSIONS = scan_extensions()
        except Exception:
            INSTALLED_EXTENSIONS = {}
        self.statusbar.showMessage(tr("Extensions reloaded."), MESSAGE_DELAY)

    def clear_reports(self):
        if not self.image_or_dir:
            missed_path()
            return
        root = Path(self.image_or_dir)
        if not root.is_dir():
            root = root.parent
        from PyQt5.QtWidgets import QMessageBox
        reply = QMessageBox.question(
            self, tr("Clear reports"),
            tr("Remove all detections.json and *.csv files under:\n{folder}\n\nThis cannot be undone.").format(folder=root),
            QMessageBox.Yes | QMessageBox.Cancel,
        )
        if reply != QMessageBox.Yes:
            return
        count = 0
        for p in list(root.rglob("detections.json")) + list(root.rglob("*.csv")):
            try:
                p.unlink()
                count += 1
            except Exception:
                pass
        self.statusbar.showMessage(tr("Cleared {count} report file(s) ✅").format(count=count), MESSAGE_DELAY)

    def run_in_progress(self):
        return any(w is not None and w.isRunning() for w in (getattr(self, name, None) for name in
                   ("worker", "dist_worker", "temperature_worker", "box_dist_worker")))

    def build_table(self):
        if self.run_in_progress():
            # The table would miss what the run has not written yet (distances, temperatures)
            self.statusbar.showMessage(tr("A run is in progress. Build the table when it has finished."),
                                       MESSAGE_DELAY)
            return
        image_or_dir = self.image_or_dir
        content_data = []
        inference_param = load_json()

        if image_or_dir:
            root_path = Path(image_or_dir)
            folder = root_path if root_path.is_dir() else root_path.parent
            try:
                run_on_main_dir = inference_param["run_on_main_dir"]
                if Path(image_or_dir).is_dir() and run_on_main_dir:
                    json_files = [str(Path(image_or_dir, "detections.json"))]
                elif Path(image_or_dir).is_dir() and not run_on_main_dir:
                    # Exclude detections.json inside 'frames/' subdirectories —
                    # those are intermediate per-frame files; the complete merged
                    # result is always in the parent directory's detections.json.
                    json_files = [str(p) for p in root_path.rglob('detections.json')
                                  if 'frames' not in p.parts]
                elif not Path(image_or_dir).is_dir():
                    json_files = [str(Path(Path(image_or_dir).parent, "detections.json"))]
                # Pre-compute binary expansion columns from tag definitions
                tag_defs = load_tag_definitions()
                binary_cols = {
                    t["title"]: t["values"]
                    for t in tag_defs
                    if t.get("values") and t.get("type") in ("text", "")
                }

                def apply_tag_cols(r, entry):
                    for title, allowed in binary_cols.items():
                        val = entry.get(title, "")
                        for v in allowed:
                            r[f"{title}_{v}"] = 1 if val == v else 0
                    for title, val in entry.items():
                        if title not in binary_cols:
                            r[title] = val

                def null_tag_cols(r):
                    for t in tag_defs:
                        title = t["title"]
                        if title in binary_cols:
                            for v in binary_cols[title]:
                                r.setdefault(f"{title}_{v}", None)
                        else:
                            r.setdefault(title, None)

                for jsf in json_files:
                    jsf_folder = Path(jsf).parent

                    # Tags are saved in the detections/ subfolder
                    tags_path = jsf_folder / "detections" / "custom_tags.json"
                    custom_tags_data = {}
                    if tags_path.exists():
                        try:
                            with open(tags_path) as tf:
                                custom_tags_data = json.load(tf)
                        except Exception:
                            pass

                    # Video frames are tagged in frames/detections/ — merge those in
                    frame_tags_path = jsf_folder / "frames" / "detections" / "custom_tags.json"
                    if frame_tags_path.exists():
                        try:
                            with open(frame_tags_path) as tf:
                                custom_tags_data.update(json.load(tf))
                        except Exception:
                            pass

                    with open(jsf, "r") as f:
                        content = json.load(f)
                    if content == {}:
                        continue

                    for each_c in content:
                        row = content[each_c]
                        if not isinstance(row, dict):
                            continue

                        # Expand individual detections into separate rows (one per animal).
                        # If distance estimation ran, each bbox has its own distance_m.
                        # Without distance data, keep the original single row.
                        # A failed calibration also gets one row per animal, so its reason shows.
                        det_list = row.pop("detections", None) or []
                        distance_cols = ("distance_m", "distance_method", "d_min_m",
                                         "angle_deg", "x_m", "y_m")
                        has_distances = any(
                            isinstance(d.get("distance_m"), (int, float))
                            or isinstance(d.get("angle_deg"), (int, float))
                            or d.get("distance_method") == "calibration_failed"
                            for d in det_list
                        )
                        if has_distances:
                            base_rows = []
                            for det in det_list:
                                r = dict(row)
                                r["count"] = 1
                                for col in distance_cols:
                                    r[col] = det.get(col)
                                base_rows.append(r)
                            # A count corrected above the number of boxes: the animals
                            # without a box get their own rows, with no distance
                            extra = int(row.get("count") or 0) - len(det_list)
                            for _ in range(max(0, extra)):
                                r = dict(row, count=1)
                                for col in distance_cols:
                                    r[col] = None
                                base_rows.append(r)
                        else:
                            for col in distance_cols:
                                row.setdefault(col, None)
                            row["distance_method"] = row["distance_method"] or next(
                                (d["distance_method"] for d in det_list if d.get("distance_method")),
                                None)
                            base_rows = [row]

                        # Look up tag entries once per JSON key (shared across all base rows)
                        media_name = Path(row.get("media_path", "")).name
                        tag_entries = custom_tags_data.get(media_name, [])
                        if isinstance(tag_entries, dict):
                            tag_entries = [tag_entries] if tag_entries else []

                        if not tag_entries and row.get("media_type") == "video":
                            frame_stem = Path(row.get("media_path", "")).stem
                            video_stem = frame_stem.rsplit("_f", 1)[0]
                            found = next(
                                (v for k, v in custom_tags_data.items()
                                 if Path(k).stem == video_stem),
                                []
                            )
                            if isinstance(found, dict):
                                found = [found] if found else []
                            tag_entries = found

                        for base_row in base_rows:
                            if not run_on_main_dir:
                                base_row["species"] = jsf_folder.name
                                base_row["station"] = jsf_folder.parent.name

                            if tag_entries and has_distances:
                                # Detection rows keep their auto-detected distance;
                                # manual tag entries are added as separate rows.
                                null_tag_cols(base_row)
                                content_data.append(base_row)
                            elif tag_entries:
                                # No auto-distances: merge tag values into this row.
                                row_copy = dict(base_row)
                                apply_tag_cols(row_copy, tag_entries[0])
                                content_data.append(row_copy)
                            else:
                                null_tag_cols(base_row)
                                content_data.append(base_row)

                        # Manual tag entries for undetected individuals
                        # (always appended as additional rows, one per entry).
                        if tag_entries and has_distances:
                            base_template = dict(row)
                            if not run_on_main_dir:
                                base_template["species"] = jsf_folder.name
                                base_template["station"] = jsf_folder.parent.name
                            for entry in tag_entries:
                                r = dict(base_template)
                                r["count"] = 1
                                apply_tag_cols(r, entry)
                                content_data.append(r)
                        elif tag_entries and len(tag_entries) > 1:
                            # Multiple tag entries without distances: add extra rows.
                            base_template = dict(row)
                            if not run_on_main_dir:
                                base_template["species"] = jsf_folder.name
                                base_template["station"] = jsf_folder.parent.name
                            for entry in tag_entries[1:]:
                                r = dict(base_template)
                                apply_tag_cols(r, entry)
                                content_data.append(r)

                from datetime import datetime
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                task_name = (inference_param.get("task", "detection") or "detection").lower()
                csv_name = f"{task_name}_{stamp}.csv"
                csv_path = Path(folder, csv_name)
                # Video frames processed before v1.6.0 were saved without a date and time:
                # take them from the video (start + frame position), as new runs do
                frame_times = {}
                for row in content_data:
                    frame = None if row.get("date") else Speed.video_frame(row.get("media_path") or "")
                    if frame:
                        path = row["media_path"]
                        if path not in frame_times:
                            frame_times[path] = get_video_frame_datetime(path, str(frame[0]))
                        when = frame_times[path]
                        if when:
                            row["date"], row["time"] = when.strftime("%Y:%m:%d"), when.strftime("%H:%M:%S")
                            row["time_radian"] = round(time_to_radians(row["time"]), 3)
                if any(row.get("x_m") is not None for row in content_data):
                    Speed.add_speeds(content_data)      # sequences, individuals and speeds (REM)
                table = pd.DataFrame(content_data)
                # temperature_source stays in detections.json (EXIF readings take priority), not in the report
                table = table.drop(columns=["temperature_source"], errors="ignore")
                table.to_csv(str(csv_path), index=False, encoding="utf-8-sig")   # BOM: Excel reads ℃, é...
                success_table_build(tr("Table built successfully. Saved as:"), str(csv_path))

            except Exception as e:
                unsuccess_table_build(f"{e}")

        else:
            missed_path()


## QThread
def collect_leaf_dirs(root: Path, skip: frozenset) -> list:
    """Return all dirs under root (excluding skip names) that directly contain media."""
    result = []
    try:
        children = [c for c in root.iterdir() if c.is_dir() and c.name not in skip]
    except PermissionError:
        return result
    for child in children:
        try:
            has_media = any(
                f.suffix in IMAGE_EXT or f.suffix in VIDEO_EXT
                for f in child.iterdir() if f.is_file()
            )
        except PermissionError:
            continue
        if has_media:
            result.append(child)
        else:
            result.extend(collect_leaf_dirs(child, skip))
    return result


def translate_result(text):
    """Translate a process_directory() status, which is kept in English for is_bad()."""
    for phrase in ("Completed successfully", "No media files found in directory.",
                   "Extension weights missing."):
        if text and text.startswith(phrase):
            return tr(phrase) + text[len(phrase):]
    return text


def process_directory(dp, log_queue):
    parameters  = load_json()
    model_weight = load_weight()

    mt = parameters.get("model_type", "")
    is_ext = mt in INSTALLED_EXTENSIONS
    if not is_ext:
        no_weight()
        return

    # Separate image files from video files
    all_files = [f for f in Path(dp).iterdir() if f.is_file()]
    image_files = [f for f in all_files if f.suffix in IMAGE_EXT]
    video_files = [f for f in all_files if f.suffix in VIDEO_EXT]

    if not image_files and not video_files:
        return "No media files found in directory."

    vid_stride = parameters.get("vid_stride", 5)
    process_video = parameters.get("process_video", True)

    # When video processing is disabled, ignore video files entirely
    if not process_video:
        video_files = []

    try:
        if parameters["task"] == "Detection":
            # Detection-extension path
            if is_ext:
                ext_info = INSTALLED_EXTENSIONS[mt]
                if ext_info["status"] != "ready":
                    if log_queue:
                        log_queue.put(tr("Extension '{name}' weights not downloaded.").format(name=mt))
                    return "Extension weights missing."
                adapter = load_adapter(ext_info, device=parameters["device"], fast_detector=fast_detector(parameters))
                if image_files:
                    ext_suffix = image_files[0].suffix
                    extension_batch_classification(data_path=dp,
                                                   adapter=adapter,
                                                   conf_thres=parameters["conf"],
                                                   extension=ext_suffix,
                                                   class_filter=parameters.get("class_of_interest"),
                                                   log_queue=log_queue,
                                                   run_key=run_key(parameters, station_country(parameters, dp)),
                                                   country=station_country(parameters, dp))
                for vf in video_files:
                    if log_queue:
                        log_queue.put(tr("Processing video: {name}").format(name=vf.name))
                    extension_video_classification(video_path=str(vf),
                                                   adapter=adapter,
                                                   conf_thres=parameters["conf"],
                                                   vid_stride=vid_stride,
                                                   log_queue=log_queue,
                                                   class_filter=parameters.get("class_of_interest"),
                                                   country=station_country(parameters, dp))

        elif parameters["task"] == "Classification":
            model_type = parameters["model_type"]

            # Model-extension batch path
            if model_type in INSTALLED_EXTENSIONS:
                ext_info = INSTALLED_EXTENSIONS[model_type]
                if ext_info["status"] != "ready":
                    if log_queue:
                        log_queue.put("❌ " + tr("Extension '{name}' weights not downloaded.").format(name=model_type))
                    return "Extension weights missing."
                adapter = load_adapter(ext_info, device=parameters["device"], fast_detector=fast_detector(parameters))

                if image_files:
                    extension = image_files[0].suffix
                    extension_batch_classification(data_path=dp,
                                                   adapter=adapter,
                                                   conf_thres=parameters["conf"],
                                                   extension=extension,
                                                   class_filter=parameters.get("class_of_interest"),
                                                   log_queue=log_queue,
                                                   run_key=run_key(parameters, station_country(parameters, dp)),
                                                   country=station_country(parameters, dp))

                for vf in video_files:
                    if log_queue:
                        log_queue.put("🎬 " + tr("Processing video: {name}").format(name=vf.name))
                    extension_video_classification(video_path=str(vf),
                                                   adapter=adapter,
                                                   conf_thres=parameters["conf"],
                                                   vid_stride=vid_stride,
                                                   log_queue=log_queue,
                                                   class_filter=parameters.get("class_of_interest"),
                                                   country=station_country(parameters, dp))


        emoji = ['\U0001F38A', '\U0001F389', '\u2705', '\U0001F917']
        return f"Completed successfully {choice(emoji)}"

    except Exception as e:
        return f"An error occurred: {str(e)}"
    

def process_directory_wrapper(args):
    dp, log_queue = args
    return process_directory(dp, log_queue)


class DistanceWorker(QThread):
    """Run depth estimation on detection results after detection completes."""

    distance_done = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    log_message = pyqtSignal(str)
    progress = pyqtSignal(str) # short status message for the status bar

    def __init__(self, folder_path, inference_param, single_folder=False, parent=None, only_media=None):
        super().__init__(parent)
        self.folder_path = Path(folder_path)
        # only_media: estimate this one image only (after a box is drawn on it)
        self.only_media = Path(only_media).resolve() if only_media else None
        depth_model = inference_param.get("depth_model", "")
        self.depth_model_name = RENAMED_DEPTH_MODELS.get(depth_model, depth_model)
        self.fov_table = inference_param.get("fov_table", {})
        self.ref_points = inference_param.get("reference_points", {})
        # A single image's folder is its station, whatever the folder-run setting says
        self.run_on_main_dir = single_folder or inference_param.get("run_on_main_dir", False)
        self.device = inference_param.get("device", "cpu")

    def run(self):
        try:
            import numpy as np
            from model_extensions.loader import scan_extensions, load_adapter

            exts = scan_extensions()
            adapter, output_kind = None, "metric"
            if self.ref_points:     # without reference points only angles are given: no depth model
                if self.depth_model_name not in exts:
                    self.error_occurred.emit(
                        tr("Depth model '{name}' not found. Install it via the Extension Manager.")
                        .format(name=self.depth_model_name))
                    return
                manifest = exts[self.depth_model_name].get("manifest", {})
                hf_id = manifest.get("model_hf_id", "")
                if hf_id:
                    self.download_model_with_progress(hf_id)
                else:
                    self.progress.emit(tr("Distance estimation: loading depth model…"))
                adapter = load_adapter(exts[self.depth_model_name], device=self.device)
                output_kind = manifest.get("depth_output", "metric")   # "metric" or "disparity"
            self.progress.emit(tr("Distance estimation: running…"))

            root = self.folder_path
            if self.run_on_main_dir:
                json_files = [root / "detections.json"]
            else:
                json_files = [p for p in root.rglob("detections.json")
                              if "frames" not in p.parts]
            json_files = [p for p in json_files if p.exists()]

            if not json_files:
                self.error_occurred.emit(tr("No detections.json found for distance estimation."))
                return

            BATCH = 4
            for jsf in json_files:
                jsf_folder = jsf.parent

                with open(jsf, encoding="utf-8") as f:
                    detections = json.load(f)

                # Case-insensitive stem → path index for every image in the folder.
                # Covers JPG, PNG, TIF, BMP so no extension is silently skipped.
                IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
                folder_index: dict = {
                    p.stem.lower(): p
                    for p in jsf_folder.iterdir()
                    if p.is_file() and p.suffix.lower() in IMG_EXTS
                }

                def resolve_image(entry: dict, key: str):
                    """Return the image Path for this detection entry, or None."""
                    # 1. media_path points directly to the file
                    mp = entry.get("media_path", "")
                    if mp:
                        mp_path = Path(mp)
                        if mp_path.exists():
                            return mp_path
                        # Path moved but filename unchanged → look in the same folder
                        local = jsf_folder / mp_path.name
                        if local.exists():
                            return local

                    # 2. Strip known category suffix from the JSON key
                    stem = key
                    for suffix in ("_animal", "_person", "_vehicle", "_Unknown"):
                        if stem.endswith(suffix):
                            stem = stem[: -len(suffix)]
                            break
                    else:
                        # Unknown species suffix: strip everything after the last '_'
                        if "_" in stem:
                            stem = stem.rsplit("_", 1)[0]

                    return folder_index.get(stem.lower())

                # Collect (orig_path, entry, det_list); deduplicate images
                work = []
                seen: dict = {}
                unique_paths = []
                for key, entry in detections.items():
                    if not isinstance(entry, dict):
                        continue
                    det_list = entry.get("detections")
                    if not det_list:
                        continue
                    orig = resolve_image(entry, key)
                    if orig is None:
                        continue
                    if self.only_media and Path(orig).resolve() != self.only_media:
                        continue
                    work.append((orig, entry, det_list))
                    if orig not in seen:
                        seen[orig] = None
                        unique_paths.append(orig)

                if not work:
                    continue

                n = len(unique_paths)
                station = jsf_folder.name if self.run_on_main_dir else jsf_folder.parent.name

                import math
                if self.fov_table:
                    sl = station.lower()
                    fov_deg = next(
                        (v for k, v in self.fov_table.items() if k.lower() == sl),
                        None,
                    )
                    if fov_deg is None:
                        if len(self.fov_table) == 1:
                            # Single global FOV — apply to every station.
                            fov_deg = next(iter(self.fov_table.values()))
                        else:
                            self.progress.emit(
                                tr("⚠️ No FOV match for station '{station}' — raw depth used.")
                                .format(station=station)
                            )
                else:
                    fov_deg = None

                points = next((v for k, v in self.ref_points.items()
                               if k.lower() == station.lower()), None)
                if isinstance(points, dict):
                    points = points.get("points")
                if not points:
                    # No reference points: no distance, but the angle needs only the field
                    # of view, so it is given without running the depth model.
                    self.progress.emit(
                        tr("⚠️ No reference points for station '{station}': "
                           "distances skipped.").format(station=station))
                    from PIL import Image as PILImage
                    changed = False
                    for orig, entry, det_list in work:
                        try:
                            with PILImage.open(orig) as im:
                                width = im.size[0]
                        except Exception:
                            continue
                        for det in det_list:
                            if det.get("bbox") and len(det["bbox"]) >= 4:
                                det.update(distance_m=None, distance_method="no_reference_points",
                                           angle_deg=box_angle(det["bbox"], width, fov_deg),
                                           x_m=None, y_m=None, d_min_m=None)
                                changed = True
                    if changed:
                        with open(jsf, "w", encoding="utf-8") as f:
                            json.dump(detections, f, indent=4)
                    continue

                depth_maps: dict = {}
                done = 0
                for i in range(0, n, BATCH):
                    batch_paths = unique_paths[i:i + BATCH]
                    maps = adapter.predict_depth_batch(
                        [str(p) for p in batch_paths], fov_deg=fov_deg)
                    for p, dm in zip(batch_paths, maps):
                        depth_maps[p] = dm
                    done += len(batch_paths)
                    pct = int(done / n * 100)
                    self.progress.emit(tr("Distance estimation: {pct}% for {station}").format(pct=pct, station=station))

                # Distances from the cached depth maps (Shahabaz et al. 2026)
                points = next((v for k, v in self.ref_points.items()
                               if k.lower() == station.lower()), None)
                ref_image = None
                if isinstance(points, dict):          # {"image": ..., "points": [[x, y, m], ...]}
                    ref_image = points.get("image")
                    points = points.get("points")

                # Where the scene ends above a printed info strip, and the nearest
                # visible ground (d_min), both from the station's reference image
                frame_bottom, d_min, ref_shape = 1.0, None, None
                if points and ref_image and Path(ref_image).exists():
                    rgb = StripOCR.read_rgb(ref_image)
                    if rgb is not None:
                        ref_shape = rgb.shape[:2]
                        strip = StripOCR.detect_strip(rgb.mean(axis=2).astype(np.uint8))
                        if strip and strip[1] > 0:    # a band at the bottom
                            frame_bottom = strip[1]
                    [ref_map] = adapter.predict_depth_batch([str(ref_image)], fov_deg=fov_deg)
                    if ref_map is not None:
                        d_min = nearest_ground(ref_map, output_kind, fov_deg, points, frame_bottom)

                changed, warned = False, False
                for orig, entry, det_list in work:
                    depth_map = depth_maps.get(orig)
                    if depth_map is None:
                        continue
                    boxed = [det for det in det_list if det.get("bbox") and len(det["bbox"]) >= 4]
                    h, w = np.shape(depth_map)[:2]
                    if ref_shape and abs(w / h - ref_shape[1] / ref_shape[0]) > 0.02:
                        # Points set on an image of another shape (a photo, for video frames):
                        # they fall elsewhere in this scene, so no distance; the angle stays.
                        if not warned:
                            self.progress.emit(
                                tr("⚠️ Station '{station}': the reference points were set on an image "
                                   "of another shape (photo or video). Set them on one of these images.")
                                .format(station=station))
                            warned = True
                        results = [{"distance_m": None, "distance_method": "reference_image_differs",
                                    "angle_deg": box_angle(det["bbox"], w, fov_deg), "x_m": None, "y_m": None}
                                   for det in boxed]
                        for det, result in zip(boxed, results):
                            det.update(result, d_min_m=None)
                            changed = True
                        continue
                    results = estimate_distances(depth_map, output_kind,
                                                 [det["bbox"] for det in boxed], fov_deg, points,
                                                 frame_bottom)
                    for det, result in zip(boxed, results):
                        det.update(result, d_min_m=d_min)
                        changed = True

                if changed:
                    with open(jsf, "w", encoding="utf-8") as f:
                        json.dump(detections, f, indent=4)

            self.distance_done.emit(tr("Distance estimation complete ✅"))

        except Exception as e:
            import traceback
            self.error_occurred.emit(
                tr("Distance estimation error: {error}").format(error=e)
                + "\n" + traceback.format_exc())

    def download_model_with_progress(self, repo_id: str) -> None:
        try:
            from huggingface_hub import try_to_load_from_cache, snapshot_download
            import tqdm as tqdm_mod

            cached = try_to_load_from_cache(repo_id, "config.json")
            if cached is not None:
                self.progress.emit(tr("Distance estimation: loading depth model…"))
                return

            emit = self.progress.emit

            class ProgressBar(tqdm_mod.tqdm):
                def update(self, n=1):
                    super().update(n)
                    if self.total and self.total > 0:
                        mb_done = self.n / 1_048_576
                        mb_total = self.total / 1_048_576
                        pct = int(100 * self.n / self.total)
                        emit(tr("Downloading model: {done:.0f}/{total:.0f} MB  {pct}%").format(done=mb_done, total=mb_total, pct=pct))

            emit(tr("Downloading depth model (first time only)…"))
            snapshot_download(repo_id=repo_id, tqdm_class=ProgressBar)
            emit(tr("Distance estimation: loading depth model…"))

        except Exception:
            self.progress.emit(tr("Distance estimation: loading depth model…"))


class LogEmitter(QThread):
    log_message = pyqtSignal(str)

    def __init__(self, log_queue):
        super().__init__()
        self.log_queue = log_queue
        self.running = True

    def run(self):
        while self.running:
            try:
                message = self.log_queue.get(timeout=0.1)
                self.log_message.emit(message)
            except:
                continue

    def stop(self):
        self.running = False


class DetectionWorker(QThread):
    detection_done = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    log_message = pyqtSignal(str)

    def __init__(self, folder_path, main_subdir, conf_thres=0.55):
        super().__init__()
        self.folder_path = folder_path
        self.main_subdir = main_subdir
        self.conf_thres = conf_thres
        self.manager = Manager()  # Create a manager
        self.log_queue = self.manager.Queue()  # Use the manager to create a Queue
        self.log_emitter = LogEmitter(self.log_queue)
        self.log_emitter.log_message.connect(self.log_message.emit)

    def run(self):
        self.log_emitter.start()

        SKIP = {"detections", "frames"}

        def is_bad(r):
            if r is None:
                return True
            rl = r.lower()
            return "error" in rl or "no media" in rl or "missing" in rl

        try:
            dir_path = Path(self.folder_path)

            if self.main_subdir:
                self.log_queue.put(tr("🔄 Processing: {name}").format(name=dir_path.name) + "\n")
                result = process_directory(dir_path, self.log_queue)
                if is_bad(result):
                    self.error_occurred.emit(translate_result(result) or tr("No media found or error occurred"))
                else:
                    self.detection_done.emit(translate_result(result))

            else:
                SKIP_FS = frozenset(SKIP)
                station_dirs = [
                    d for d in dir_path.iterdir()
                    if d.is_dir() and d.name not in SKIP_FS
                ]
                if not station_dirs:
                    self.error_occurred.emit(
                        tr("❌ No valid subdirectories found. Select the parent folder "
                           "that contains station sub-folders.")
                    )
                    return

                all_errors = []
                any_success = False

                for station in station_dirs:
                    leaf_dirs = collect_leaf_dirs(station, SKIP_FS)
                    if not leaf_dirs:
                        self.log_queue.put(
                            tr("⚠️  Skipping '{name}': no media found").format(name=station.name) + "\n"
                        )
                        continue
                    self.log_queue.put(
                        tr("🔄 Station: {name}").format(name=station.name)
                    )
                    try:
                        with ThreadPoolExecutor() as executor:
                            result_list = list(
                                executor.map(process_directory_wrapper,
                                             [(d, self.log_queue) for d in leaf_dirs])
                            )
                        for d, r in zip(leaf_dirs, result_list):
                            if is_bad(r):
                                all_errors.append(r or "Unknown error")
                            else:
                                any_success = True
                                self.log_queue.put(f"\u2705 {d.name}\n")
                    except Exception as exc:
                        all_errors.append(str(exc))
                        self.log_queue.put(tr("❌ Error in {station}: {error}").format(station=station.name, error=exc) + "\n")

                if any_success:
                    emoji = ['\U0001F38A', '\U0001F389', '\u2705', '\U0001F917']
                    self.detection_done.emit(f"{tr('Completed successfully')} {choice(emoji)}")
                elif all_errors:
                    self.error_occurred.emit(translate_result(all_errors[0]))
                else:
                    self.error_occurred.emit(
                        tr("❌ No processable folders found. Check your directory structure.")
                    )

        except Exception as exc:
            self.error_occurred.emit(tr("Unexpected error: {error}").format(error=exc))
        finally:
            self.log_emitter.stop()
            self.log_emitter.wait()