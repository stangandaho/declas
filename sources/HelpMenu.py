"""Help menu: documentation, donation and About pages, and the check for a newer Declas.

The newest version is the one the website offers for download: the `version` in its
assets/js/config.js, which is updated once a release's installers are published.
"""

import re
import ssl
import urllib.request

from PyQt5.QtCore import QThread, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QMessageBox

from i18n import LANGUAGE, tr
from version import VERSION

SITE_URL = "https://stangandaho.github.io/declas/"
CONFIG_URL = SITE_URL + "assets/js/config.js"
CITATION_URL = "https://doi.org/10.5281/zenodo.20951592"


def page_url(page=""):
    """A page of the website, in the interface language."""
    return SITE_URL + ("fr/" if LANGUAGE == "fr" else "") + page


def open_page(page=""):
    QDesktopServices.openUrl(QUrl(page_url(page)))


def version_tuple(text):
    """'1.10.2' -> (1, 10, 2), so versions compare as numbers, not as text; '1.6' = '1.6.0'."""
    numbers = [int(n) for n in re.findall(r"\d+", text or "")[:3]]
    return tuple(numbers + [0] * (3 - len(numbers)))


class VersionCheck(QThread):
    """Reads the version offered on the website; emits it, or "" if the site cannot be reached."""

    found = pyqtSignal(str)

    def run(self):
        try:
            try:
                import certifi   # frozen macOS builds have no system certificates for Python
                context = ssl.create_default_context(cafile=certifi.where())
            except Exception:
                context = ssl.create_default_context()
            with urllib.request.urlopen(CONFIG_URL, timeout=8, context=context) as response:
                text = response.read().decode("utf-8", "replace")
            match = re.search(r"\bversion:\s*['\"](\d+(?:\.\d+)*)['\"]", text)
            self.found.emit(match.group(1) if match else "")
        except Exception:
            self.found.emit("")


def show_version_result(parent, latest, silent):
    """Offer the newer version, if any. When silent (at start-up), say nothing otherwise."""
    if latest and version_tuple(latest) > version_tuple(VERSION):
        box = QMessageBox(parent)
        box.setIcon(QMessageBox.Information)
        box.setWindowTitle(tr("New version available"))
        box.setText(tr("Declas {latest} is available. You are using version {current}.")
                    .format(latest=latest, current=VERSION))
        install = box.addButton(tr("Install"), QMessageBox.AcceptRole)
        box.addButton(tr("Cancel"), QMessageBox.RejectRole)
        box.setDefaultButton(install)
        box.exec_()
        if box.clickedButton() is install:
            open_page("#download")
    elif silent:
        return
    elif latest:
        QMessageBox.information(parent, tr("Check Declas Version"),
                                tr("You are using the latest version of Declas ({current}).")
                                .format(current=VERSION))
    else:
        QMessageBox.warning(parent, tr("Check Declas Version"),
                            tr("The Declas website could not be reached. "
                               "Check your internet connection and try again."))


def show_about(parent):
    QMessageBox.about(parent, tr("About Declas"), tr(
        "<h3>Declas {version}</h3>"
        "<p>Free, open-source software that detects animals and identifies species "
        "in camera trap images and videos with AI, on your own computer.</p>"
        "<p>Released under the MIT License.</p>"
        "<p><a href='{site}'>Website</a> &nbsp;|&nbsp; <a href='{docs}'>Documentation</a>"
        " &nbsp;|&nbsp; <a href='{cite}'>How to cite</a></p>"
    ).format(version=VERSION, site=page_url(), docs=page_url("docs.html"), cite=CITATION_URL))
