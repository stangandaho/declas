"""Fetch the online model registry and install / remove extensions."""

import hashlib
import json
import shutil
import ssl
import urllib.request
import urllib.error
import zipfile
from pathlib import Path

from model_extensions.loader import BUNDLED_DIR

REGISTRY_URL = (
    "https://raw.githubusercontent.com/stangandaho/declas/main"
    "/model_extensions/registry.json"
)
ADAPTER_BASE_URL = "https://raw.githubusercontent.com/stangandaho/declas/main/model_extensions"
TIMEOUT_SEC = 10
CHUNK_SIZE  = 256 * 1024   # 256 KB per read


def ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def download_with_progress(url: str, dest: Path, bytes_cb=None) -> None:
    """Stream *url* to *dest*, calling bytes_cb(downloaded, total) after each chunk.

    Written to <dest>.part first, so an interrupted download never looks complete.
    """
    dest = Path(dest)
    partial = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=600, context=ssl_context()) as resp:
        total      = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        with open(partial, "wb") as fout:
            while True:
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                fout.write(chunk)
                downloaded += len(chunk)
                if bytes_cb:
                    bytes_cb(downloaded, total)
    # A dropped connection ends the read loop quietly; never keep a short file.
    if total and downloaded != total:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Download of {dest.name} was interrupted "
                           f"({downloaded // 1_000_000} of {total // 1_000_000} MB). Please try again.")
    partial.replace(dest)


def load_local_registry() -> list:
    """Load models from the bundled registry.json (shipped with the app)."""
    local_path = BUNDLED_DIR / "registry.json"
    try:
        with open(local_path, "r", encoding="utf-8") as f:
            return json.load(f).get("models", [])
    except Exception:
        return []


def fetch_registry() -> dict:
    """Fetch the online registry JSON, merged with the local bundled registry.

    Online entries take precedence; local-only entries (e.g. bundled
    adapter-only extensions not yet pushed to GitHub) are appended so they
    always appear in the Available tab.

    Returns {"models": [...], "error": "<msg>"} — callers can always iterate
    over registry["models"] safely.
    """
    local_models = load_local_registry()
    error = None

    try:
        with urllib.request.urlopen(REGISTRY_URL, timeout=TIMEOUT_SEC, context=ssl_context()) as resp:
            online = json.loads(resp.read().decode("utf-8"))
            online_models = online.get("models", [])
    except urllib.error.URLError as exc:
        online_models = []
        error = f" {exc.reason}"
    except Exception as exc:
        online_models = []
        error = str(exc)

    # Merge: online first, then local entries whose name isn't already online
    online_names = {m.get("name") for m in online_models}
    extra = [m for m in local_models if m.get("name") not in online_names]
    merged = online_models + extra

    result: dict = {"models": merged}
    if error and not merged:
        result["error"] = error
    elif error:
        result["warning"] = error
    return result


def download_extension(manifest: dict,
                       progress_callback=None,
                       bytes_callback=None) -> bool:
    """Download model weights into the bundled extension directory.

    The adapter and manifest are already bundled with the app.
    Only the weights file (which can be hundreds of MB) is downloaded at
    runtime and stored alongside the bundled adapter in _internal/model_extensions/<name>/.
    """
    name    = manifest.get("name", "unknown")
    ext_dir = BUNDLED_DIR / name
    ext_dir.mkdir(parents=True, exist_ok=True)

    def report(msg: str):
        if progress_callback:
            progress_callback(msg)

    try:
        # Extensions published after this build ship without a bundled adapter;
        # fetch it from GitHub so new models need no app release.
        adapter_name = manifest.get("adapter", "adapter.py")
        adapter_dest = ext_dir / adapter_name
        if not adapter_dest.exists():
            adapter_url = manifest.get("adapter_url") or f"{ADAPTER_BASE_URL}/{name}/{adapter_name}"
            report(f"Downloading adapter {adapter_name}")
            with urllib.request.urlopen(adapter_url, timeout=TIMEOUT_SEC, context=ssl_context()) as resp:
                code = resp.read()
            expected = manifest.get("sha256_adapter", "")
            if expected and hashlib.sha256(code).hexdigest() != expected.lower():
                raise RuntimeError(f"{adapter_name} checksum mismatch")
            adapter_dest.write_bytes(code)

        weights_url = manifest.get("download_url", "")
        zip_url     = manifest.get("zip_url", "")
        model_file  = manifest.get("model_file", "")
        if zip_url and model_file:
            zip_dest = ext_dir / f"{name}.zip"
            report(f"Downloading archive for {model_file}")
            download_with_progress(zip_url, zip_dest, bytes_cb=bytes_callback)
            with zipfile.ZipFile(zip_dest) as archive:
                member = next((m for m in archive.namelist()
                               if Path(m).name == model_file), None)
                if member is None:
                    raise RuntimeError(f"{model_file} not found in the downloaded archive")
                with archive.open(member) as src, open(ext_dir / model_file, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            zip_dest.unlink()
            report(f"Weights saved → {model_file}")
        elif weights_url and model_file:
            dest = ext_dir / model_file
            report(f"Downloading weights {model_file}")
            download_with_progress(weights_url, dest, bytes_cb=bytes_callback)
            report(f"Weights saved → {dest.name}")

        for extra_file, extra_url in manifest.get("files", {}).items():
            dest = ext_dir / extra_file
            if not dest.exists():
                report(f"Downloading {extra_file}")
                download_with_progress(extra_url, dest, bytes_cb=bytes_callback)

        # Refresh the manifest so the local copy stays in sync with the registry.
        with open(ext_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        report(f"✅ {name} installed successfully.")
        return True

    except Exception as exc:
        report(f"❌ Install failed: {exc}")
        return False


def remove_extension(name: str) -> bool:
    """Delete only the weights file for an extension.

    The adapter and manifest (bundled) are left intact so the extension
    shows as 'missing_weights' — ready to be re-downloaded.
    Returns True if a weights file was found and deleted.
    """
    ext_dir      = BUNDLED_DIR / name
    manifest_path = ext_dir / "manifest.json"
    if not manifest_path.exists():
        return False
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        model_file = manifest.get("model_file", "")
        if not model_file:
            # Adapter-only extension (weights live in external cache, e.g. HuggingFace).
            # Nothing to delete from disk — treat as success.
            return True
        weights = ext_dir / model_file
        if weights.exists():
            weights.unlink()
            return True
    except Exception:
        pass
    return False
