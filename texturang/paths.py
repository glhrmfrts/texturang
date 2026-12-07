from __future__ import annotations

import sys
from pathlib import Path


def is_frozen() -> bool:
    """Returns True when running from a PyInstaller-frozen executable."""
    return bool(getattr(sys, "frozen", False))


def app_dir() -> Path:
    """
    Returns the writable application directory:
    - Frozen portable bundle: the directory containing the executable.
    - Running from source: the repository root directory.
    """
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def bundle_dir() -> Path:
    """
    Returns the directory containing bundled read-only resources:
    - Frozen PyInstaller bundle: sys._MEIPASS (_internal directory).
    - Running from source: the repository root directory.
    """
    meipass = getattr(sys, "_MEIPASS", None)
    if is_frozen() and meipass:
        return Path(meipass)
    return Path(__file__).resolve().parent.parent


def resource_path(*parts: str) -> Path:
    """Resolves a bundled read-only asset path (e.g. shaders, version.txt)."""
    return bundle_dir().joinpath(*parts)


def default_projects_dir() -> Path:
    """Returns the default projects folder (next to the exe when frozen)."""
    if is_frozen():
        return app_dir() / "projects"
    return Path("projects")


def default_exports_dir() -> Path:
    """Returns the default exports folder (next to the exe when frozen)."""
    if is_frozen():
        return app_dir() / "exports"
    return Path("exports")
