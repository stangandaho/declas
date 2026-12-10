"""Colours, stylesheet, fonts and icons for the Declas interface (light and dark).

Neutral black-and-white palettes. Widgets opt into extra styles with
properties, e.g. card.setProperty("card", True) or label.setProperty("hint", True).
"""

import atexit
import tempfile
from pathlib import Path

from PyQt5.QtCore import Qt, QObject, QEvent
from PyQt5.QtGui import QColor, QFont, QFontDatabase, QIcon, QPalette
from PyQt5.QtWidgets import (QWidget, QFrame, QComboBox, QMenu, QMenuBar, QToolTip,
                             QStyledItemDelegate, QProxyStyle, QStyle, QStyleFactory, QLabel)

SOURCES_DIR = Path(__file__).resolve().parent
ICONS_DIR = SOURCES_DIR.parent / "icons"
ASSET_DIR = Path(tempfile.gettempdir()) / "declas_theme"   # generated arrow/check images

PALETTES = {
    "light": {
        "bg": "#FAFAFA", "surface": "#FFFFFF", "surface_alt": "#F4F4F5",
        "text": "#18181B", "muted": "#52525B", "faint": "#A1A1AA",
        "border": "#E4E4E7", "border_strong": "#D4D4D8",
        "accent": "#18181B", "accent_hover": "#3F3F46", "accent_soft": "#F1F1F3",
        "accent_text": "#FFFFFF", "danger": "#DC2626", "selection": "#E4E4E7",
        "tooltip_bg": "#EDEDEF", "tooltip_text": "#52525B",
        "run_bg": "#E4E4E7", "run_hover": "#D4D4D8", "run_text": "#18181B",
    },
    "dark": {
        "bg": "#141416", "surface": "#1C1C1F", "surface_alt": "#232327",
        "text": "#F4F4F5", "muted": "#A1A1AA", "faint": "#71717A",
        "border": "#2C2C31", "border_strong": "#3F3F46",
        "accent": "#F4F4F5", "accent_hover": "#D4D4D8", "accent_soft": "#27272A",
        "accent_text": "#18181B", "danger": "#F87171", "selection": "#3F3F46",
        "tooltip_bg": "#2C2C31", "tooltip_text": "#C4C4CC",
        "run_bg": "#3F3F46", "run_hover": "#52525B", "run_text": "#F4F4F5",
    },
}

# Declas icon name -> Phosphor icon (vector, sharp at any screen scale)
ICONS = {
    "folder": "ph.folder-open", "image": "ph.image", "zoom": "ph.magnifying-glass-plus",
    "draw_box": "ph.selection-plus", "erase_box": "ph.selection-slash",
    "globe": "ph.map-trifold", "run": "ph.play-circle", "batch": "ph.folders",
    "table": "ph.table", "remove": "ph.trash", "split": "ph.git-fork",
    "extensions": "ph.puzzle-piece", "publish": "ph.share-network", "tags": "ph.tag",
    "general_settings": "ph.gear-six", "inference": "ph.sliders-horizontal",
    "upload": "ph.file-arrow-up", "quit": "ph.sign-out", "appearance": "ph.palette",
    "previous": "ph.caret-left", "next": "ph.caret-right", "play": "ph.play",
    "rewind": "ph.rewind", "forward": "ph.fast-forward",
    "view": "ph.eye", "edit": "ph.plus-circle", "apply": "ph.check", "add": "ph.plus",
    "minus": "ph.minus", "more": "ph.caret-double-right",
    "more_vertical": "ph.caret-double-down", "delete": "ph.trash", "csv": "ph.file-arrow-up",
    "undo": "ph.arrow-u-up-left", "redo": "ph.arrow-u-up-right", "batch_change": "ph.copy-simple",
    "docs": "ph.book-open", "donate": "ph.heart", "check_version": "ph.arrows-clockwise",
    "about": "ph.info", "validate_new": "ph.list-plus", "validate_review": "ph.check-square-offset",
    "validate_results": "ph.chart-bar",
}

current_mode = "light"


def colors(mode=None):
    return PALETTES[mode or current_mode]


def icon(name: str, dark=None, on_run=False) -> QIcon:
    """Icon tinted for the theme; on_run=True for the filled run toolbar."""
    mode = current_mode if dark is None else ("dark" if dark else "light")
    c = PALETTES[mode]
    color = c["run_text"] if on_run else c["text"]
    try:
        import qtawesome as qta
        return qta.icon(ICONS[name], color=color, color_active=color,
                        color_on=color, color_on_active=color, color_disabled=c["faint"])
    except Exception:
        return QIcon(str(ICONS_DIR / f"{name}.png"))


class DeclasStyle(QProxyStyle):
    """Fusion, with a wider overflow (») button so its icon is visible."""

    def __init__(self):
        super().__init__(QStyleFactory.create("Fusion"))

    def pixelMetric(self, metric, option=None, widget=None):
        if metric == QStyle.PM_ToolBarExtensionExtent:
            return 26
        return super().pixelMetric(metric, option, widget)


def make_flat(popup):
    """No system shadow, transparent corners: only the stylesheet's rounded outline shows."""
    if popup.property("flatPopup"):
        return
    popup.setProperty("flatPopup", True)
    popup.setWindowFlags(popup.windowFlags() | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
    popup.setAttribute(Qt.WA_TranslucentBackground, True)


class FlatPopups(QObject):
    """Prepares menus and dropdown lists before they first open (Windows needs
    transparency set up front), and removes the shadow under tooltips."""

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.Show:
            if obj.metaObject().className() == "QTipLabel" and obj.margin():
                # Qt adds a 9 px margin around tooltip text; the stylesheet padding is enough
                obj.setMargin(0)
                obj.adjustSize()
            if isinstance(obj, QComboBox):
                container = obj.view().window()
                if not container.property("flatPopup"):
                    container.setFrameShape(QFrame.NoFrame)
                    # Scoped to the window itself: the list inside keeps its own styling
                    container.setStyleSheet(
                        "QComboBoxPrivateContainer { background: transparent; border: none; }")
                    make_flat(container)
                    # Qt's default dropdown item painter ignores the stylesheet's ::item rules
                    obj.setItemDelegate(QStyledItemDelegate(obj))
            elif isinstance(obj, QMenuBar):
                for menu in obj.findChildren(QMenu):
                    make_flat(menu)
        elif kind == QEvent.Polish and isinstance(obj, QWidget) and obj.isWindow()                 and obj.windowType() == Qt.ToolTip:
            obj.setWindowFlag(Qt.NoDropShadowWindowHint, True)
        return False


flat_popups = FlatPopups()


def remove_filter(app):
    try:
        app.removeEventFilter(flat_popups)
    except RuntimeError:
        pass


def write_assets(c, mode):
    """Small SVGs the stylesheet needs (combo/spin arrows, check mark), in theme colours."""
    ASSET_DIR.mkdir(exist_ok=True)
    chevron = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 6"><path d="{d}" fill="none" '
               'stroke="{color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>')
    files = {
        f"down-{mode}.svg": chevron.format(d="M1 1 L5 5 L9 1", color=c["muted"]),
        f"up-{mode}.svg": chevron.format(d="M1 5 L5 1 L9 5", color=c["muted"]),
        f"check-{mode}.svg": ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 12 12"><path d="M2.5 6.2 L5 8.6 '
                              f'L9.5 3.6" fill="none" stroke="{c["accent_text"]}" stroke-width="1.8" '
                              'stroke-linecap="round" stroke-linejoin="round"/></svg>'),
    }
    for name, svg in files.items():
        (ASSET_DIR / name).write_text(svg, encoding="utf-8")
    base = ASSET_DIR.as_posix()
    return {"arrow_down": f"{base}/down-{mode}.svg", "arrow_up": f"{base}/up-{mode}.svg",
            "check": f"{base}/check-{mode}.svg"}


def stylesheet(mode: str) -> str:
    c = dict(PALETTES[mode])
    c.update(write_assets(c, mode))
    qss = (SOURCES_DIR / "styles" / "theme.qss").read_text(encoding="utf-8")
    for key in sorted(c, key=len, reverse=True):   # @border_strong before @border
        qss = qss.replace("@" + key, c[key])
    return qss


def palette(mode: str) -> QPalette:
    c = PALETTES[mode]
    p = QPalette()
    roles = {
        QPalette.Window: "bg", QPalette.WindowText: "text", QPalette.Base: "surface",
        QPalette.AlternateBase: "surface_alt", QPalette.Text: "text", QPalette.Button: "surface",
        QPalette.ButtonText: "text", QPalette.Highlight: "accent", QPalette.HighlightedText: "accent_text",
        QPalette.ToolTipBase: "tooltip_bg", QPalette.ToolTipText: "tooltip_text", QPalette.Link: "accent",
        QPalette.PlaceholderText: "faint", QPalette.Light: "surface", QPalette.Mid: "border_strong",
        QPalette.Dark: "border_strong", QPalette.Shadow: "border_strong", QPalette.BrightText: "text",
    }
    for role, key in roles.items():
        p.setColor(role, QColor(c[key]))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor(c["faint"]))
    return p


def apply_theme(app, mode: str) -> None:
    global current_mode
    current_mode = mode
    if not isinstance(app.style(), DeclasStyle):
        app.setStyle(DeclasStyle())   # Fusion: same look on every Windows version, macOS and Linux
    if not flat_popups.property("installed"):
        flat_popups.setProperty("installed", True)
        app.installEventFilter(flat_popups)
        # Detach before Python shuts down, or Qt's last events reach a half-destroyed filter
        app.aboutToQuit.connect(lambda: remove_filter(app))
        atexit.register(remove_filter, app)
    app.setPalette(palette(mode))
    if app_font is not None:
        apply_font(app)   # changing the style brings back the system fonts
    app.setStyleSheet(stylesheet(mode))


app_font = None


def apply_font(app) -> None:
    global app_font
    if app_font is None:
        font_id = QFontDatabase.addApplicationFont(str(SOURCES_DIR / "styles" / "Montserrat-Regular.ttf"))
        families = QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
        app_font = QFont(families[0] if families else app.font().family(), 10)
        app_font.setHintingPreference(QFont.PreferNoHinting)
    app.setFont(app_font)
    # Windows gives these their own system font, which would override the one above
    for widget_class in ("QMenu", "QMenuBar", "QMessageBox", "QMessageBoxLabel",
                         "QStatusBar", "QTipLabel", "QHeaderView"):
        app.setFont(app_font, widget_class)
    QToolTip.setFont(app_font)
