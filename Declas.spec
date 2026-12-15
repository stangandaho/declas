# -*- mode: python ; coding: utf-8 -*-

import os
import re
import sys
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

# Written from the release tag by the build workflow. Read as text: adding sources/ to
# sys.path here would make PyInstaller bundle those modules the wrong way.
VERSION = re.search(r'^VERSION = "(.+)"', open('sources/version.py').read(), re.M).group(1)

# Collect ultralytics data files (including cfg/default.yaml) automatically,
# wherever the package is installed. Works locally and on CI runners.

ultralytics_datas = collect_data_files('ultralytics')
qtawesome_datas = collect_data_files('qtawesome')   # icon fonts
# RapidOCR needs its config.yaml; its ONNX models are downloaded on first use, not bundled
rapidocr_datas = collect_data_files('rapidocr_onnxruntime', excludes=['**/*.onnx'])

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=[
        ('icons', './icons'),
        ('sources', './sources'),
        ('notifications', './notifications'),
        ('ui', './ui'),
        ('model_extensions', './model_extensions'),
    ] + ultralytics_datas + qtawesome_datas + rapidocr_datas,
    hiddenimports=['cv2', 'supervision', 'piexif', 'ultralytics', 'PytorchWildlife',
                   'transformers', 'tokenizers', 'onnxruntime',
                   'qtawesome', 'qtpy', 'pyclipper', 'shapely']
                  + collect_submodules('rapidocr_onnxruntime')
                  # SpeciesNet-based models are pickled graphs that reference these converters
                  + collect_submodules('onnx2torch'),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
# PyQt5 ships an old Visual C++ runtime (14.26). Loaded first, it makes onnx and
# onnxruntime (SpeciesNet, temperature reading) fail with "DLL load failed". Ship the
# build machine's newer runtime in its place; it also runs Qt.
if sys.platform == 'win32':
    system32 = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32')
    vc_runtime = {'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll', 'concrt140.dll',
                  'vcruntime140.dll', 'vcruntime140_1.dll'}
    binaries = []
    for dest, src, kind in a.binaries:
        name = os.path.basename(dest).lower()
        newer = os.path.join(system32, name)
        if name in vc_runtime and os.path.exists(newer):
            src = newer
        binaries.append((dest, src, kind))
    a.binaries = binaries

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Declas',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='icons/logo.ico'
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='Declas',
)

if sys.platform == 'darwin':
    app = BUNDLE(
        coll,
        name='Declas.app',
        icon='icons/logo.icns',
        bundle_identifier='com.declas.app',
        info_plist={
            'NSHighResolutionCapable': True,
            'CFBundleShortVersionString': VERSION,
        }
    )
