#!/usr/bin/env python3
"""
Builds the Texturang PyInstaller onedir bundle and packages it as a portable zip.

Usage:
    python scripts/build_portable.py
    python scripts/build_portable.py --console
    python scripts/build_portable.py --include-sample-projects
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPEC_FILE = PROJECT_ROOT / "texturang.spec"
DIST_DIR = PROJECT_ROOT / "dist"
BUILD_DIR = PROJECT_ROOT / "build"
APP_NAME = "Texturang"


def read_version() -> str:
    version_file = PROJECT_ROOT / "version.txt"
    if version_file.is_file():
        text = version_file.read_text(encoding="utf-8").strip()
        if text:
            return text
    return "0.0.0"


def platform_tag() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name == "windows":
        sys_name = "win"
    elif sys_name == "darwin":
        sys_name = "macos"
    if machine in ("amd64", "x86_64"):
        arch = "x64"
    elif machine in ("arm64", "aarch64"):
        arch = "arm64"
    else:
        arch = machine or "unknown"
    return f"{sys_name}-{arch}"


def create_portable_zip(bundle_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()

    base_parent = bundle_dir.parent
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(bundle_dir.rglob("*")):
            arcname = path.relative_to(base_parent).as_posix()
            if path.is_dir():
                # Preserve empty directories like projects/ and exports/
                if not any(path.iterdir()):
                    zf.writestr(arcname.rstrip("/") + "/", b"")
            else:
                zf.write(path, arcname)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Texturang PyInstaller folder bundle and portable zip."
    )
    parser.add_argument(
        "--console",
        action="store_true",
        help="Show a console window on launch (useful for debugging or CLI output on Windows).",
    )
    parser.add_argument(
        "--include-sample-projects",
        action="store_true",
        help="Copy projects/*.txproj into the portable bundle's projects/ directory.",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Build the dist/Texturang folder bundle without creating the .zip archive.",
    )
    args = parser.parse_args()

    # Verify PyInstaller is available
    check = subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--version"],
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        print(
            "PyInstaller is not installed in the current Python environment.\n"
            f"Install it with:\n    {sys.executable} -m pip install pyinstaller",
            file=sys.stderr,
        )
        return 1

    print(f"Using PyInstaller {check.stdout.strip()} ({sys.executable})")

    env = os.environ.copy()
    env["TEXTURANG_CONSOLE"] = "1" if args.console else "0"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--clean",
        "--noconfirm",
        str(SPEC_FILE),
    ]
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
    if result.returncode != 0:
        return result.returncode

    bundle_dir = DIST_DIR / APP_NAME
    if not bundle_dir.is_dir():
        print(f"Expected output folder not found: {bundle_dir}", file=sys.stderr)
        return 1

    # Stage portable folders alongside the executable
    projects_out = bundle_dir / "projects"
    exports_out = bundle_dir / "exports"
    projects_out.mkdir(exist_ok=True)
    exports_out.mkdir(exist_ok=True)

    if args.include_sample_projects:
        src_projects = PROJECT_ROOT / "projects"
        if src_projects.is_dir():
            for proj_file in src_projects.glob("*.txproj"):
                shutil.copy2(proj_file, projects_out / proj_file.name)

    readme_src = PROJECT_ROOT / "README.md"
    if readme_src.is_file():
        shutil.copy2(readme_src, bundle_dir / "README.md")

    print(f"Portable folder bundle ready: {bundle_dir}")

    if not args.no_zip:
        version = read_version()
        suffix = "-console" if args.console else ""
        zip_name = f"{APP_NAME}-{version}-{platform_tag()}{suffix}-portable.zip"
        zip_path = DIST_DIR / zip_name
        print(f"Creating portable zip: {zip_path} ...")
        create_portable_zip(bundle_dir, zip_path)
        size_mb = zip_path.stat().st_size / (1024 * 1024)
        print(f"Portable zip created: {zip_path} ({size_mb:.1f} MB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
