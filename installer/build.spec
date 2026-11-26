# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir build specification for StarTavern Adjutant."""

from __future__ import annotations

import os
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT_DIR = os.path.abspath(os.path.join(SPECPATH, ".."))
ENTRY_SCRIPT = os.path.join(SPECPATH, "launcher_entry.py")

datas = [
    (os.path.join(ROOT_DIR, "data"), "data"),
    (os.path.join(SPECPATH, "app_icon.png"), "installer"),
]
datas += collect_data_files("rapidocr_onnxruntime")

binaries = []
binaries += collect_dynamic_libs("onnxruntime")

hiddenimports = [
    "rapidocr_onnxruntime",
    "onnxruntime",
    "cv2",
    "pydantic",
    "psutil",
    "PIL",
]

if sys.platform == "win32":
    hiddenimports += [
        "dxcam",
        "mss",
        "pynput.keyboard._win32",
        "pynput.mouse._win32",
        "win32gui",
        "win32con",
        "win32api",
    ]

excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtQuick",
    "PySide6.QtQml",
    "PySide6.QtMultimedia",
    "PySide6.QtCharts",
    "PySide6.QtGraphs",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "tkinter",
    "matplotlib",
    "pytest",
]

a = Analysis(
    [ENTRY_SCRIPT],
    pathex=[ROOT_DIR],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="StarTavernAdjutant",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=os.path.join(SPECPATH, "app_icon.ico") if sys.platform == "win32" else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="StarTavernAdjutant",
)
