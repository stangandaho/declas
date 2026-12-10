"""Extension Manager dialog — browse the online registry and manage installed extensions."""

import sys
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QMetaObject
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QWidget, QFrame, QSizePolicy, QTabWidget,
    QTextEdit, QListWidget, QMessageBox, QTextBrowser, QProgressBar, QLineEdit,
)

DECLAS_ROOT = Path(__file__).resolve().parent.parent
if str(DECLAS_ROOT) not in sys.path:
    sys.path.insert(0, str(DECLAS_ROOT))

from model_extensions.registry import fetch_registry, download_extension, remove_extension
from model_extensions.loader import scan_extensions
from i18n import tr, translate_ui


def search_text(m: dict) -> str:
    fields = [m.get(k, "") for k in ("display_name", "name", "author", "region",
                                     "task", "model_arch", "description")]
    return " ".join(str(f) for f in fields + list(m.get("classes", []))).lower()


# Background workers

class FetchWorker(QThread):
    done = pyqtSignal(dict)

    def run(self):
        self.done.emit(fetch_registry())


class DownloadWorker(QThread):
    progress       = pyqtSignal(str)
    bytes_progress = pyqtSignal(int, int)   # (downloaded_bytes, total_bytes)
    finished       = pyqtSignal(bool)

    def __init__(self, manifest: dict):
        super().__init__()
        self.manifest = manifest

    def run(self):
        ok = download_extension(self.manifest,
                                progress_callback=self.progress.emit,
                                bytes_callback=self.bytes_progress.emit)
        self.finished.emit(ok)


# Main dialog

class ExtensionManagerDialog(QDialog):
    """Shows the online registry (Available tab) and installed extensions (Installed tab)."""

    extension_changed = pyqtSignal()  # emitted after install or remove

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Model Extensions")
        self.setMinimumSize(820, 560)
        # Qt.Window makes it a proper standalone window (not modal child).
        # Explicitly list every hint we want so the close button is never lost.
        self.setWindowFlags(
            Qt.Window
            | Qt.WindowTitleHint
            | Qt.WindowCloseButtonHint
            | Qt.WindowMaximizeButtonHint
            | Qt.WindowMinimizeButtonHint
        )

        icon_path = str(DECLAS_ROOT / "icons" / "logo.png")
        if Path(icon_path).exists():
            self.setWindowIcon(QIcon(icon_path))

        self.registry: dict = {}
        self.installed: dict = {}
        self.workers: list = []
        self.cards: list = []   # (frame, search_text) for every Available card

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search models by name, region, author, task or species…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.apply_search)
        root.addWidget(self.search)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs)

        self.build_installed_tab()
        self.build_available_tab()

        # Download progress (hidden until a download starts): its text on a line of
        # its own above a thin bar, so the filled part never covers it
        self.progress_label = QLabel()
        self.progress_label.setProperty("hint", True)
        self.progress_label.setAlignment(Qt.AlignCenter)
        self.progress_bar = QProgressBar()
        self.progress_bar.setProperty("thin", True)
        self.progress_bar.setTextVisible(False)
        for widget in (self.progress_label, self.progress_bar):
            widget.setVisible(False)
            root.addWidget(widget)

        # Log / progress area
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(90)
        self.log.setPlaceholderText("Activity log …")
        root.addWidget(self.log)

        translate_ui(self)
        self.refresh_installed()
        self.start_fetch()

    # Available tab

    def build_available_tab(self):
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)

        self.status_lbl = QLabel("Fetching registry …")
        self.status_lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_lbl)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.cards_widget = QWidget()
        self.cards_layout = QVBoxLayout(self.cards_widget)
        self.cards_layout.addStretch(1)      # cards stay at the top when few match a search
        self.cards_layout.setSpacing(10)
        scroll.setWidget(self.cards_widget)
        layout.addWidget(scroll)

        self.tabs.addTab(container, "Available")

    def start_fetch(self):
        self.fetch_worker = FetchWorker()
        self.fetch_worker.done.connect(self.on_registry_fetched)
        self.fetch_worker.start()

    def on_registry_fetched(self, registry: dict):
        self.registry = registry
        error = registry.get("error")
        models = registry.get("models", [])

        # Clear old cards (the stretch at the end stays)
        while self.cards_layout.count() > 1:
            item = self.cards_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.cards = []

        if error:
            self.status_lbl.setText(tr("⚠  Could not reach registry: {error}").format(error=error))
        elif not models:
            self.status_lbl.setText(tr("No models found in registry."))
        else:
            for m in models:
                card = self.make_card(m)
                self.cards.append((card, search_text(m)))
                self.cards_layout.insertWidget(self.cards_layout.count() - 1, card)
            self.apply_search()

    def apply_search(self, *args):
        terms = self.search.text().lower().split()

        shown = 0
        for card, text in self.cards:
            match = all(t in text for t in terms)
            card.setVisible(match)
            shown += match
        if self.cards:
            total = len(self.cards)
            self.status_lbl.setText(
                tr("{shown} of {total} model(s) match.").format(shown=shown, total=total) if terms
                else tr("{total} model(s) available.").format(total=total))

        for i in range(self.inst_list.count()):
            item = self.inst_list.item(i)
            manifest = self.installed.get(item.data(Qt.UserRole), {}).get("manifest", {})
            item.setHidden(not all(t in search_text(manifest) for t in terms))

    def make_card(self, m: dict) -> QFrame:
        frame = QFrame()
        frame.setProperty("card", True)
        # Preferred, not Minimum: Minimum keeps the height a long wrapped class list would need
        # in a narrow column, and the list ends in blank space as tall as all the cards
        frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)

        # Title row
        top = QHBoxLayout()
        title = QLabel(f"{m.get('display_name', m.get('name'))}  v{m.get('version', '?')}")
        title.setProperty("heading", True)
        top.addWidget(title)
        top.addStretch()
        # Task + arch badges
        task = m.get("task", "")
        arch = m.get("model_arch", m.get("input_type", ""))
        badge = QLabel(f"[{task}]  [{arch}]")
        badge.setProperty("muted", True)
        top.addWidget(badge)
        layout.addLayout(top)

        # Meta row (developer · region · size · environment)
        meta_parts = []
        #if m.get("developer"): meta_parts.append(m["developer"])
        if m.get("region"): meta_parts.append(m["region"])
        if m.get("size_mb"):   meta_parts.append(tr("{size} MB").format(size=m['size_mb']))
        if m.get("environment"): meta_parts.append(m["environment"])
        if meta_parts:
            meta = QLabel("  |  ".join(meta_parts))
            meta.setProperty("muted", True)
            layout.addWidget(meta)

        # Author
        author = m.get("author", [])
        if author:
            author_lbl = QLabel(tr("by {author}").format(author=author))
            author_lbl.setProperty("muted", True)
            layout.addWidget(author_lbl)

        # Description
        desc = QLabel(m.get("description", ""))
        desc.setWordWrap(True)
        layout.addWidget(desc)

        # License + links
        links = []
        lic = m.get("license", "")
        lic_url = m.get("license_url", "")
        cit_url = m.get("citation_url", "")
        inf_url = m.get("info_url", "")
        if lic:
            lic_txt = (f'<a href="{lic_url}">{lic}</a>' if lic_url else lic)
            links.append(tr("License: {license}").format(license=lic_txt))
        if cit_url:
            links.append(f'<a href="{cit_url}">{tr("Citation")}</a>')
        if inf_url:
            links.append(f'<a href="{inf_url}">{tr("Info page")}</a>')
        if links:
            link_lbl = QLabel("  |  ".join(links))
            link_lbl.setOpenExternalLinks(True)
            layout.addWidget(link_lbl)

        # Species preview
        classes = m.get("classes", [])
        if classes:
            preview = ", ".join(classes)# + (f"  … (+{len(classes)-12} more)" if len(classes) > 12 else "")
            cls_lbl = QLabel(tr("Classes: {classes}").format(classes=preview))
            cls_lbl.setWordWrap(True)
            cls_lbl.setProperty("muted", True)
            layout.addWidget(cls_lbl)



        # Download button
        bottom = QHBoxLayout()
        bottom.addStretch()
        info = self.installed.get(m.get("name"), {})
        is_ready = info.get("status") == "ready"
        btn = QPushButton(tr("Installed ✓") if is_ready else tr("Download"))
        btn.setEnabled(not is_ready)
        btn.setMinimumWidth(110)
        btn.clicked.connect(
            lambda _, manifest=m, b=btn: self.start_download(manifest, b)
        )
        bottom.addWidget(btn)
        layout.addLayout(bottom)

        return frame

    def start_download(self, manifest: dict, btn: QPushButton):
        btn.setEnabled(False)
        btn.setText(tr(" Downloading …"))
        self.progress_bar.setValue(0)
        self.progress_label.setText("0%")
        self.progress_bar.setVisible(True)
        self.progress_label.setVisible(True)
        worker = DownloadWorker(manifest)
        worker.progress.connect(self.log.append)
        worker.bytes_progress.connect(self.on_bytes_progress)
        worker.finished.connect(
            lambda ok, b=btn, m=manifest: self.on_download_done(ok, b, m)
        )
        self.workers.append(worker)
        worker.start()

    def on_bytes_progress(self, downloaded: int, total: int):
        if total > 0:
            self.progress_bar.setMaximum(total)
            self.progress_bar.setValue(downloaded)
            mb_done  = downloaded / 1_048_576
            mb_total = total / 1_048_576
            self.progress_label.setText(
                tr("{done:.1f} / {total:.1f} MB  ({percent}%)").format(
                    done=mb_done, total=mb_total, percent=int(100 * downloaded / total)))
        else:
            self.progress_bar.setMaximum(0)
            mb_done = downloaded / 1_048_576
            self.progress_label.setText(tr("{done:.1f} MB …").format(done=mb_done))

    def on_download_done(self, ok: bool, btn: QPushButton, manifest: dict):
        self.progress_bar.setVisible(False)
        self.progress_label.setVisible(False)
        if ok:
            btn.setText(tr("Installed ✓"))
            self.refresh_installed()
            self.extension_changed.emit()
        else:
            btn.setEnabled(True)
            btn.setText(tr("Download"))

    # Installed tab

    def build_installed_tab(self):
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)

        self.inst_list = QListWidget()
        layout.addWidget(self.inst_list)

        row = QHBoxLayout()
        row.addStretch()
        self.del_btn = QPushButton("Delete selected")
        self.del_btn.clicked.connect(self.delete_selected)
        row.addWidget(self.del_btn)
        layout.addLayout(row)

        self.tabs.addTab(container, "Installed")

    def refresh_installed(self):
        self.installed = scan_extensions()
        self.inst_list.clear()
        ready = {n: i for n, i in self.installed.items() if i["status"] == "ready"}
        from PyQt5.QtWidgets import QListWidgetItem
        from PyQt5.QtGui import QColor
        for name, info in ready.items():
            m = info.get("manifest", {})
            is_bundled = not m.get("model_file", "")
            suffix = tr("  [bundled]") if is_bundled else ""
            text = f"{m.get('display_name', name)}  v{m.get('version', '?')}"
            if m.get("author"):
                text += "  " + tr("by {author}").format(author=m["author"])
            text += suffix
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, name)
            item.setData(Qt.UserRole + 1, is_bundled)
            if is_bundled:
                item.setForeground(QColor("gray"))
            self.inst_list.addItem(item)

        self.tabs.setTabText(0, tr("Installed ({count})").format(count=len(ready)))
        self.apply_search()

    def delete_selected(self):
        item = self.inst_list.currentItem()
        if not item:
            return
        is_bundled = item.data(Qt.UserRole + 1)
        if is_bundled:
            QMessageBox.information(
                self,
                tr("Bundled extension"),
                tr("This extension is bundled with the app and cannot be removed."),
            )
            return
        name = item.data(Qt.UserRole)
        reply = QMessageBox.question(
            self,
            tr("Delete extension"),
            tr("Remove '{name}' and all its files from disk?\nThis cannot be undone.").format(name=name),
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            ok = remove_extension(name)
            if ok:
                self.log.append(tr("Removed {name}.").format(name=name))
                self.refresh_installed()
                self.extension_changed.emit()
            else:
                self.log.append(tr("Could not remove {name} — directory not found.").format(name=name))


# Publish guidelines

PUBLISH_HTML = """
<html><body style="font-family:sans-serif; font-size:15px; margin:16px;">

<h2>Publishing a Model Extension</h2>
<p>Anyone can contribute a detection or classification model to Declas.
Each extension is a small directory with two files: a <code>manifest.json</code>
and an <code>adapter.py</code>.</p>

<hr/>
<h3>1. Directory layout</h3>
<pre style="background:#f4f4f4;padding:8px;border-radius:4px;font-size:15px;">
model_extensions/
  my_model_v1/
    manifest.json ← metadata (required)
    adapter.py ← inference code (required)
    README.md ← optional but appreciated
</pre>

<h3>2. manifest.json fields</h3>
<table border="0" cellspacing="4">
  <tr><td><b>name</b></td><td>Unique snake_case identifier, e.g. <code>my_model_v1</code></td></tr>
  <tr><td><b>display_name</b></td><td>Human-readable name shown in the UI</td></tr>
  <tr><td><b>version</b></td><td>Semantic version string, e.g. <code>1.0</code></td></tr>
  <tr><td><b>author</b></td><td>Your name or organisation</td></tr>
  <tr><td><b>email</b></td><td>Contact email (optional)</td></tr>
  <tr><td><b>description</b></td><td>One-sentence description of what the model does</td></tr>
  <tr><td><b>license</b></td><td>SPDX license identifier, e.g. <code>MIT</code>, <code>CC-BY-4.0</code></td></tr>
  <tr><td><b>license_url</b></td><td>URL to the full licence text</td></tr>
  <tr><td><b>citation_url</b></td><td>DOI or paper URL (optional)</td></tr>
  <tr><td><b>info_url</b></td><td>Project homepage or GitHub repository</td></tr>
  <tr><td><b>region</b></td><td>Geographic scope, e.g. <code>Global</code>, <code>Amazon</code></td></tr>
  <tr><td><b>task</b></td><td><code>detection</code> or <code>classification</code></td></tr>
  <tr><td><b>framework</b></td><td>e.g. <code>ultralytics</code>, <code>pywildlife</code>, <code>timm</code></td></tr>
  <tr><td><b>model_arch</b></td><td>e.g. <code>yolov9</code>, <code>resnet</code>, <code>vit</code></td></tr>
  <tr><td><b>environment</b></td><td>Runtime requirement, e.g. <code>PyTorch</code></td></tr>
  <tr><td><b>input_type</b></td><td><code>detect</code> or <code>classify</code></td></tr>
  <tr><td><b>model_file</b></td><td>Filename of the weights file, e.g. <code>my_model.pt</code></td></tr>
  <tr><td><b>download_url</b></td><td>Direct URL to download the weights (Zenodo, HF, GitHub Releases…)</td></tr>
  <tr><td><b>size_mb</b></td><td>Approximate size in MB</td></tr>
  <tr><td><b>zip_url</b></td><td>Optional ZIP containing the weights; <b>model_file</b> is extracted from it (leave blank otherwise)</td></tr>
  <tr><td><b>adapter</b></td><td>Filename of the adapter script, default <code>adapter.py</code></td></tr>
  <tr><td><b>classes</b></td><td>JSON array of class/species names the model outputs</td></tr>
</table>

<h3>3. adapter.py</h3>
<p>Your adapter must inherit from <code>ModelAdapter</code> and implement two methods:</p>
<pre style="background:#f4f4f4;padding:8px;border-radius:4px;font-size:15px">
from model_extensions.base import ModelAdapter

class MyModelAdapter(ModelAdapter):

    def load(self, model_path: str, device: str) -> None:
        \"\"\"Load the model weights.  Called once before inference.\"\"\"
        # model_path is the full path to the downloaded weights file.
        ...

    def predict_single(self, image_path: str, conf_thres: float) -> list:
        \"\"\"Run inference on one image.
        Return a list of dicts, each with:
          'species'    (str)   — predicted class / species name
          'confidence' (float) — score in [0, 1]
          'bbox'       (list)  — [x1, y1, x2, y2] pixel coords, or []
        \"\"\"
        ...
        return [{'species': 'lion', 'confidence': 0.92, 'bbox': [10, 20, 300, 400]}]
</pre>

<h3>4. Host your weights</h3>
<ul>
  <li><b>Zenodo</b>: free, DOI-minted, permanent.  Ideal for academic models.</li>
  <li><b>Hugging Face Hub</b>:easy versioning, large-file support.</li>
  <li><b>GitHub Releases</b>: fine for files under 2 GB.</li>
</ul>
<p>The <code>download_url</code> in your manifest must be a direct download link
(no redirect pages).</p>

<h3>5. Submit</h3>
<ol>
  <li>Fork the <a href="https://github.com/stangandaho/declas">Declas repository</a>.</li>
  <li>Add your extension directory under <code>model_extensions/</code>.</li>
  <li>Add an entry to <code>model_extensions/registry.json</code> following the
      same schema as the existing entries.</li>
  <li>Open a Pull Request with a short description of the model</li>
</ol>
<p>The maintainers will review the adapter code, test the weights URL,
and merge when ready.  No new Declas release is needed: when someone installs
your model, Declas downloads your <code>adapter.py</code> together with the weights.</p>
<p>Your adapter can only import packages already included in Declas (PyTorch,
torchvision, Ultralytics, PytorchWildlife, timm, Transformers, ONNX Runtime,
OpenCV, Pillow, NumPy). If it needs another package, mention it in the Pull Request.</p>
<p>Thank you for contributing!</p>

</body></html>
"""

class PublishGuidelinesDialog(QDialog):
    """Shows the guidelines for publishing a model extension."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Publish a Model Extension")
        self.setMinimumSize(700, 580)
        self.setWindowFlags(
            Qt.Window
            | Qt.WindowTitleHint
            | Qt.WindowCloseButtonHint
            | Qt.WindowMaximizeButtonHint
        )

        icon_path = str(DECLAS_ROOT / "icons" / "logo.png")
        if Path(icon_path).exists():
            self.setWindowIcon(QIcon(icon_path))

        layout = QVBoxLayout(self)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setHtml(PUBLISH_HTML)
        layout.addWidget(browser)

        close_btn = QPushButton("Close")
        close_btn.setFixedWidth(100)
        close_btn.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(close_btn)
        layout.addLayout(row)
        translate_ui(self)
