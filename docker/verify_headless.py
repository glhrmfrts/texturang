"""Build-time and runtime verification for reproducible headless Texturang renders."""

from __future__ import annotations

import hashlib
import os
import pathlib
import sys
import tempfile

_REPO_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import moderngl
import numpy as np
import onnxruntime as ort
from PIL import ImageFont
import scipy

from texturang.basic_nodes.draw_text import _resolve_font
from texturang.headless import render_project_headless
from texturang.model import Project
from texturang.nodes import NODE_SPECS, load_node_modules


def verify() -> None:
    # 1. Verify node registry loads both basic and paid nodes
    load_node_modules()
    assert len(NODE_SPECS) > 0, "No Texturang node specs loaded"
    assert "ShaderToy" in NODE_SPECS, "ShaderToy node missing"
    assert "ObjectMatting" in NODE_SPECS, "ObjectMatting node missing"
    assert "DrawText" in NODE_SPECS, "DrawText node missing"

    # 2. Verify ONNX Runtime CPU provider is available
    providers = ort.get_available_providers()
    assert "CPUExecutionProvider" in providers, f"Missing CPUExecutionProvider: {providers}"

    # 3. Verify ModernGL standalone OpenGL 3.3+ context (llvmpipe via Xvfb in container)
    ctx = moderngl.create_standalone_context()
    try:
        assert ctx.version_code >= 330, f"Unexpected OpenGL version: {ctx.version_code}"
        renderer = ctx.info.get("GL_RENDERER", "unknown")
        version = ctx.info.get("GL_VERSION", "unknown")
        print(f"[verify] OpenGL {ctx.version_code} | {renderer} | {version}")
    finally:
        ctx.release()

    # 4. Verify deterministic TrueType font resolution for DrawText families
    for family in ("Sans-Serif", "Serif", "Monospace"):
        for bold in (False, True):
            for italic in (False, True):
                font = _resolve_font(family, "", bold, italic, 32)
                assert isinstance(
                    font, ImageFont.FreeTypeFont
                ), f"Expected FreeTypeFont for {family} (bold={bold}, italic={italic}), got {type(font)}"

    # 5. Verify bit-for-bit identical headless render across two consecutive runs
    starter = pathlib.Path(__file__).resolve().parent.parent / "Starter.txproj"
    assert starter.is_file(), f"Missing bundled project: {starter}"
    proj = Project.load_from_file(starter)

    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        n1 = render_project_headless(proj, output_dir=d1, verbose=False)
        n2 = render_project_headless(proj, output_dir=d2, verbose=False)
        assert n1 > 0 and n1 == n2, f"Unexpected rendered frame counts: {n1} vs {n2}"

        files1 = sorted(pathlib.Path(d1).rglob("*.png"))
        files2 = sorted(pathlib.Path(d2).rglob("*.png"))
        assert len(files1) > 0 and len(files1) == len(files2)

        for p1, p2 in zip(files1, files2):
            h1 = hashlib.sha256(p1.read_bytes()).hexdigest()
            h2 = hashlib.sha256(p2.read_bytes()).hexdigest()
            assert h1 == h2, f"Non-deterministic output for {p1.name}: {h1} != {h2}"
            print(f"[verify] Deterministic PNG {p1.name}: sha256={h1}")

    print(
        f"[verify] OK (nodes={len(NODE_SPECS)}, numpy={np.__version__}, "
        f"scipy={scipy.__version__}, ort={ort.__version__}, pid={os.getpid()})"
    )


if __name__ == "__main__":
    verify()
