# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller specification for Texturang (onedir portable bundle).

Build with:
    python scripts/build_portable.py
or directly:
    pyinstaller --clean --noconfirm texturang.spec
"""

from __future__ import annotations

import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

PROJECT_ROOT = Path(SPECPATH).resolve()

# Collect all dynamic node modules (nodes.py loads nodes_basic & nodes_paid via importlib)
hiddenimports = []
hiddenimports += collect_submodules("texturang")
hiddenimports += ["tkinter", "tkinter.filedialog"]

datas = []
binaries = []

# Bundle read-only assets
for rel_path, dest in [
    ("shaders", "shaders"),
    ("version.txt", "."),
    ("SelfLogo.png", "."),
    ("Starter.txproj", "."),
]:
    src = PROJECT_ROOT / rel_path
    if src.exists():
        datas.append((str(src), dest))

# Prepare multi-size Windows .ico from SelfLogo.png for crisp Explorer/taskbar scaling
icon_file = None
logo_png = PROJECT_ROOT / "SelfLogo.png"
if logo_png.is_file():
    try:
        from PIL import Image

        ico_out = PROJECT_ROOT / "build" / "SelfLogo.ico"
        ico_out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(logo_png) as img:
            img.convert("RGBA").save(
                ico_out,
                format="ICO",
                sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
            )
        icon_file = str(ico_out)
    except Exception:
        icon_file = str(logo_png)

# Collect native/dynamic packages that PyInstaller may partially miss
for pkg in ("moderngl", "glcontext", "onnxruntime"):
    try:
        pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
        datas += pkg_datas
        binaries += pkg_binaries
        hiddenimports += pkg_hidden
    except Exception:
        pass

# Deduplicate hiddenimports while preserving order
hiddenimports = list(dict.fromkeys(hiddenimports))

# Exclude unrelated heavy packages that may exist in the build Python environment
excludes = [
    "cv2",
    "py5",
    "sdl3",
    "jpype",
    "matplotlib",
    "pytest",
    "IPython",
    "jupyter",
    "notebook",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "wx",
    "line_profiler",
    "autopep8",
    "pycodestyle",
    "stackprinter",
    "soundfile",
]

# Set TEXTURANG_CONSOLE=1 in the environment to build with a console window for debugging
enable_console = os.environ.get("TEXTURANG_CONSOLE", "0").strip().lower() in ("1", "true", "yes")

a = Analysis(
    [str(PROJECT_ROOT / "main.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Texturang",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=enable_console,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_file,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Texturang",
)
