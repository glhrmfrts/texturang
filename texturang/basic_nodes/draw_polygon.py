from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

from texturang.model import ParamDef, PortDef, RGB
from texturang.nodes import (
    NodeTypeSpec,
    apply_xy_offset,
    array_to_pil,
    ensure_color,
    ensure_height,
    evaluate_subgraph_arrays,
    periodic_fbm,
    periodic_grid_noise,
    periodic_worley,
    pil_to_color_array,
)
from texturang.basic_nodes._common import (
    MATH_HEADER_COLOR,
    _BAYER_4X4,
    _GRAD3,
    _GRAD4,
    _IMAGE_CACHE,
    _ONNX_SESSION_CACHE,
    _generate_fallback_checker,
    _input_points,
    _math_broadcast,
    _math_get_operand,
    _math_output,
    _math_safe_pow,
    _normalize_matte_array,
    _prepare_draw_canvases,
    _quantize_scalar_array,
    _resize_mask_array,
    _resize_rgb_array,
    _resolve_input_or_param_rgb,
    _resolve_matting_bg_array,
    _tile_offsets,
    _to_point_array,
    load_cached_image,
    load_cached_onnx_session,
    simplex_noise_2d,
    simplex_noise_3d,
    simplex_noise_4d,
)


def eval_draw_polygon(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """Draws a regular polygon using PIL.ImageDraw.Draw.regular_polygon / polygon."""
    cx = float(params.get("cx", 0.5))
    cy = float(params.get("cy", 0.5))
    radius = float(params.get("radius", 0.34)) * min(width, height)
    sides = max(3, int(params.get("sides", 6)))
    rotation = float(params.get("rotation", 0.0))
    filled = bool(params.get("filled", True))
    outline_w = max(0, int(params.get("outline_width", 3)) * max(1, min(width, height)) // 256)
    tile_wrap = bool(params.get("tile_wrap", False))

    fill_col = _resolve_input_or_param_rgb(
        inputs, "fill_color", params, "fill_color", (128, 196, 168)
    )
    outline_col = _resolve_input_or_param_rgb(
        inputs, "outline_color", params, "outline_color", (28, 42, 38)
    )

    color_pil, mask_pil = _prepare_draw_canvases(width, height, inputs)
    draw_c = ImageDraw.Draw(color_pil)
    draw_m = ImageDraw.Draw(mask_pil)

    c_fill = fill_col if filled else None
    c_out = outline_col if outline_w > 0 else None
    m_fill = 255 if filled else None
    m_out = 255 if outline_w > 0 else None

    for point in _input_points(inputs, "points", [cx, cy]):
        cx, cy = point
        cx *= width
        cy *= height
        for ox, oy in _tile_offsets(width, height, tile_wrap):
            px, py = cx + ox, cy + oy
            if outline_w <= 1 and hasattr(draw_c, "regular_polygon"):
                draw_c.regular_polygon(
                    (px, py, radius), n_sides=sides, rotation=rotation, fill=c_fill, outline=c_out
                )
                draw_m.regular_polygon(
                    (px, py, radius), n_sides=sides, rotation=rotation, fill=m_fill, outline=m_out
                )
            else:
                rot_rad = math.radians(-rotation)
                pts = [
                    (
                        px + radius * math.cos(rot_rad + i * math.tau / sides),
                        py + radius * math.sin(rot_rad + i * math.tau / sides),
                    )
                    for i in range(sides)
                ]
                draw_c.polygon(pts, fill=c_fill, outline=c_out, width=max(1, outline_w))
                draw_m.polygon(pts, fill=m_fill, outline=m_out, width=max(1, outline_w))

    mask_arr = np.asarray(mask_pil, dtype=np.float32) / 255.0
    return {"out": pil_to_color_array(color_pil), "mask": mask_arr}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="DrawPolygon",
        category="Primitive",
        header_color=(48, 152, 168),
        inputs=(
            PortDef("in", "Base", "color"),
            PortDef("fill_color", "Fill", "color"),
            PortDef("outline_color", "Outline", "color"),
            PortDef("points", "Points", "points"),
        ),
        outputs=(
            PortDef("out", "Out", "color"),
            PortDef("mask", "Mask", "height"),
        ),
        params=(
            ParamDef("cx", "Center X", "float", 0.50, 0.0, 1.0, 0.01),
            ParamDef("cy", "Center Y", "float", 0.50, 0.0, 1.0, 0.01),
            ParamDef("radius", "Radius", "float", 0.34, 0.02, 0.95, 0.01),
            ParamDef("sides", "Sides", "int", 6, 3, 16, 1),
            ParamDef("rotation", "Rotation", "float", 0.0, 0.0, 360.0, 5.0),
            ParamDef("filled", "Filled", "bool", True),
            ParamDef("fill_color", "Fill Color", "color", (128, 196, 168)),
            ParamDef("outline_width", "Outline Width", "int", 4, 0, 48, 1),
            ParamDef("outline_color", "Outline Color", "color", (28, 42, 38)),
            ParamDef("tile_wrap", "Tile Wrap", "bool", False),
        ),
        evaluator=eval_draw_polygon,
        edition="basic",
    )
