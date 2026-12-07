from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from texturang.model import ParamDef, PortDef
from texturang.nodes import NodeTypeSpec, ensure_color, ensure_height


def eval_vignette(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Evaluates the Vignette node:
    - Generates smooth radial, elliptical, or rectangular falloff from center to edges.
    - Blends input surface toward the vignette color at the periphery.
    - If no input is connected, generates a standalone vignette on a white background.
    - Provides both 'out' (color RGB) and 'mask' (height/mask float32) outputs.
    """
    src_in = inputs.get("in")
    mask_in = inputs.get("mask")

    radius_in = inputs.get("radius")
    if radius_in is not None:
        radius = radius_in[0,0]
    else:
        # Resolve parameters with aliases
        raw_radius = params.get("radius", params.get("Radius", params.get("size", params.get("Size", 0.8))))
        radius = max(0.0, float(raw_radius))

    raw_softness = params.get(
        "softness",
        params.get("Softness", params.get("feather", params.get("Feather", params.get("smoothness", 0.45)))),
    )
    softness = max(0.001, float(raw_softness))

    raw_intensity = params.get(
        "intensity",
        params.get("Intensity", params.get("amount", params.get("Amount", params.get("strength", 1.0)))),
    )
    intensity = max(0.0, float(raw_intensity))

    raw_cx = params.get("center_x", params.get("centerX", params.get("CenterX", params.get("cx", 0.5))))
    center_x = float(raw_cx)

    raw_cy = params.get("center_y", params.get("centerY", params.get("CenterY", params.get("cy", 0.5))))
    center_y = float(raw_cy)

    shape = str(params.get("shape", params.get("Shape", "Ellipse"))).strip().lower()
    invert = bool(params.get("invert", params.get("Invert", False)))

    # Resolve vignette color (supports RGB tuple 0..255 or 0.0..1.0, or color input)
    col_in = inputs.get("color")
    if col_in is not None:
        vignette_color = ensure_color(col_in, width, height)
    else:
        raw_col = params.get("color", params.get("vignette_color", (0, 0, 0)))
        if isinstance(raw_col, (list, tuple)) and len(raw_col) >= 3:
            if all(isinstance(c, (int, np.integer)) for c in raw_col):
                vignette_color = np.clip(np.array(raw_col[:3], dtype=np.float32) / 255.0, 0.0, 1.0)
            elif any(float(c) > 1.0 for c in raw_col):
                vignette_color = np.clip(np.array(raw_col[:3], dtype=np.float32) / 255.0, 0.0, 1.0)
            else:
                vignette_color = np.clip(np.array(raw_col[:3], dtype=np.float32), 0.0, 1.0)
        else:
            vignette_color = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    # Base surface
    if src_in is not None:
        src = ensure_color(src_in, width, height)
    else:
        src = np.ones((height, width, 3), dtype=np.float32)

    # Coordinate grids in normalized [0, 1] space
    u = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
    v = (np.arange(height, dtype=np.float32) + 0.5) / float(height)
    U, V = np.meshgrid(u, v)

    dx = (U - center_x) * 2.0
    dy = (V - center_y) * 2.0

    aspect = float(width) / float(max(1, height))

    if "circle" in shape:
        # Fixed aspect circular distance
        if aspect >= 1.0:
            dist = np.sqrt((dx * aspect) ** 2 + dy**2)
        else:
            dist = np.sqrt(dx**2 + (dy / aspect) ** 2)
    elif "rect" in shape or "box" in shape or "square" in shape:
        # Rectangular box distance
        dist = np.maximum(np.abs(dx), np.abs(dy))
    else:
        # Default: Ellipse matching texture frame bounds
        dist = np.sqrt(dx**2 + dy**2)

    # Hermite smoothstep falloff between inner clear radius and outer darkened edge
    inner = max(0.0, radius - softness * 0.5)
    outer = max(inner + 1e-5, radius + softness * 0.5)

    t = np.clip((dist - inner) / (outer - inner), 0.0, 1.0)
    smooth_falloff = t * t * (3.0 - 2.0 * t)

    # factor represents how strongly the vignette color replaces the base surface
    factor = np.clip(smooth_falloff * intensity, 0.0, 1.0)

    if invert:
        factor = 1.0 - factor

    # Optional input mask modulation
    if mask_in is not None:
        m_arr = ensure_height(mask_in, width, height)
        factor = factor * m_arr

    # Composite color output
    factor_3d = factor[:, :, None]
    col_out = src * (1.0 - factor_3d) + vignette_color * factor_3d
    col_out = np.clip(col_out, 0.0, 1.0).astype(np.float32)

    # Standalone mask output (1.0 at center, 0.0 at edge when not inverted)
    mask_out = np.clip(1.0 - factor, 0.0, 1.0).astype(np.float32)

    return {"out": col_out, "mask": mask_out}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="Vignette",
    category="Modifier",
    header_color=(158, 106, 52),
    inputs=(
        PortDef("in", "Input", "color"),
        PortDef("mask", "Mask", "height"),
        PortDef("radius", "Radius", "height"),
    ),
    outputs=(
        PortDef("out", "Out", "color"),
        PortDef("mask", "Mask", "height"),
    ),
    params=(
        ParamDef("radius", "Radius", "float", 0.80, 0.0, 2.0, 0.02),
        ParamDef("softness", "Softness", "float", 0.45, 0.01, 1.0, 0.02),
        ParamDef("intensity", "Intensity", "float", 1.0, 0.0, 2.0, 0.02),
        ParamDef(
            "shape",
            "Shape",
            "choice",
            "Ellipse",
            choices=("Ellipse", "Circle", "Rectangle"),
        ),
        ParamDef("color", "Vignette Color", "color", (0, 0, 0)),
        ParamDef("center_x", "Center X", "float", 0.5, 0.0, 1.0, 0.01),
        ParamDef("center_y", "Center Y", "float", 0.5, 0.0, 1.0, 0.01),
        ParamDef("invert", "Invert", "bool", False),
    ),
    evaluator=eval_vignette,
    edition="basic",
)
