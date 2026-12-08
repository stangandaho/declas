# -*- mode: python ; coding: utf-8 -*-

import sys
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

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
            'CFBundleShortVersionString': '1.3.0',
        }
    )
