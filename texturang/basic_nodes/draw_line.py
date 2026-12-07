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


def eval_draw_line(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """Draws a line segment using PIL.ImageDraw.Draw.line."""
    x1 = float(params.get("x1", 0.15))
    y1 = float(params.get("y1", 0.15))
    x2 = float(params.get("x2", 0.85))
    y2 = float(params.get("y2", 0.85))
    line_w = max(1, int(params.get("line_width", 6)) * max(1, min(width, height)) // 256)
    joint_curve = bool(params.get("joint_curve", True))
    tile_wrap = bool(params.get("tile_wrap", False))

    line_col = _resolve_input_or_param_rgb(
        inputs, "line_color", params, "line_color", (235, 240, 250)
    )

    color_pil, mask_pil = _prepare_draw_canvases(width, height, inputs)
    draw_c = ImageDraw.Draw(color_pil)
    draw_m = ImageDraw.Draw(mask_pil)
    joint_mode = "curve" if joint_curve else None

    points = None
    in_points = inputs.get("points", None)
    if in_points is not None:
        points = in_points
    else:
        points = np.array([[x1,y1],[x2,y2]])

    assert len(points) >= 2

    for i in range(len(points) - 1):
        x1,y1 = points[i]
        x2,y2 = points[i + 1]
        x1 *= width
        y1 *= height
        x2 *= width
        y2 *= height
        for ox, oy in _tile_offsets(width, height, tile_wrap):
            pts = [(x1 + ox, y1 + oy), (x2 + ox, y2 + oy)]
            draw_c.line(pts, fill=line_col, width=line_w, joint=joint_mode)
            draw_m.line(pts, fill=255, width=line_w, joint=joint_mode)
            if joint_curve and line_w > 2:
                r_cap = line_w * 0.5
                for px, py in pts:
                    draw_c.ellipse([px - r_cap, py - r_cap, px + r_cap, py + r_cap], fill=line_col)
                    draw_m.ellipse([px - r_cap, py - r_cap, px + r_cap, py + r_cap], fill=255)

    mask_arr = np.asarray(mask_pil, dtype=np.float32) / 255.0
    return {"out": pil_to_color_array(color_pil), "mask": mask_arr}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="DrawLine",
        category="Primitive",
        header_color=(48, 152, 168),
        inputs=(
            PortDef("in", "Base", "color"),
            PortDef("line_color", "Color", "color"),
            PortDef("points", "Points", "points"),
        ),
        outputs=(
            PortDef("out", "Out", "color"),
            PortDef("mask", "Mask", "height"),
        ),
        params=(
            ParamDef("x1", "Start X", "float", 0.15, 0.0, 1.0, 0.01),
            ParamDef("y1", "Start Y", "float", 0.15, 0.0, 1.0, 0.01),
            ParamDef("x2", "End X", "float", 0.85, 0.0, 1.0, 0.01),
            ParamDef("y2", "End Y", "float", 0.85, 0.0, 1.0, 0.01),
            ParamDef("line_width", "Line Width", "int", 8, 1, 64, 1),
            ParamDef("line_color", "Line Color", "color", (235, 240, 250)),
            ParamDef("joint_curve", "Round Caps", "bool", True),
            ParamDef("tile_wrap", "Tile Wrap", "bool", False),
        ),
        evaluator=eval_draw_line,
        edition="basic",
    )
