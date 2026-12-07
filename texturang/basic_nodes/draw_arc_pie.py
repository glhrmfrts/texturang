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


def eval_draw_arc_pie(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """Draws an arc, chord, or pieslice using PIL.ImageDraw.Draw.arc / chord / pieslice."""
    mode = str(params.get("mode", "PieSlice"))
    cx = float(params.get("cx", 0.5))
    cy = float(params.get("cy", 0.5))
    rx = float(params.get("radius_x", 0.35)) * width
    ry = float(params.get("radius_y", 0.35)) * height
    start_ang = float(params.get("start_angle", 30.0))
    end_ang = float(params.get("end_angle", 300.0))
    filled = bool(params.get("filled", True))
    outline_w = max(1, int(params.get("outline_width", 4)) * max(1, min(width, height)) // 256)
    tile_wrap = bool(params.get("tile_wrap", False))

    fill_col = _resolve_input_or_param_rgb(
        inputs, "fill_color", params, "fill_color", (218, 142, 68)
    )
    outline_col = _resolve_input_or_param_rgb(
        inputs, "outline_color", params, "outline_color", (36, 28, 22)
    )

    color_pil, mask_pil = _prepare_draw_canvases(width, height, inputs)
    draw_c = ImageDraw.Draw(color_pil)
    draw_m = ImageDraw.Draw(mask_pil)

    c_fill = fill_col if filled else None
    m_fill = 255 if filled else None

    for point in _input_points(inputs, "points", [cx, cy]):
        cx, cy = point
        cx *= width
        cy *= height
        for ox, oy in _tile_offsets(width, height, tile_wrap):
            bbox = [cx + ox - rx, cy + oy - ry, cx + ox + rx, cy + oy + ry]
            if mode == "Arc":
                draw_c.arc(bbox, start=start_ang, end=end_ang, fill=outline_col, width=outline_w)
                draw_m.arc(bbox, start=start_ang, end=end_ang, fill=255, width=outline_w)
            elif mode == "Chord":
                draw_c.chord(
                    bbox,
                    start=start_ang,
                    end=end_ang,
                    fill=c_fill,
                    outline=outline_col,
                    width=outline_w,
                )
                draw_m.chord(
                    bbox,
                    start=start_ang,
                    end=end_ang,
                    fill=m_fill,
                    outline=255,
                    width=outline_w,
                )
            else:  # PieSlice
                draw_c.pieslice(
                    bbox,
                    start=start_ang,
                    end=end_ang,
                    fill=c_fill,
                    outline=outline_col,
                    width=outline_w,
                )
                draw_m.pieslice(
                    bbox,
                    start=start_ang,
                    end=end_ang,
                    fill=m_fill,
                    outline=255,
                    width=outline_w,
                )

    mask_arr = np.asarray(mask_pil, dtype=np.float32) / 255.0
    return {"out": pil_to_color_array(color_pil), "mask": mask_arr}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="DrawArcPie",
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
            ParamDef(
                "mode",
                "Shape Mode",
                "choice",
                "PieSlice",
                choices=("PieSlice", "Chord", "Arc"),
            ),
            ParamDef("cx", "Center X", "float", 0.50, 0.0, 1.0, 0.01),
            ParamDef("cy", "Center Y", "float", 0.50, 0.0, 1.0, 0.01),
            ParamDef("radius_x", "Radius X", "float", 0.35, 0.02, 0.95, 0.01),
            ParamDef("radius_y", "Radius Y", "float", 0.35, 0.02, 0.95, 0.01),
            ParamDef("start_angle", "Start Angle", "float", 30.0, 0.0, 360.0, 5.0),
            ParamDef("end_angle", "End Angle", "float", 300.0, 0.0, 360.0, 5.0),
            ParamDef("filled", "Filled", "bool", True),
            ParamDef("fill_color", "Fill Color", "color", (218, 142, 68)),
            ParamDef("outline_width", "Outline Width", "int", 4, 1, 48, 1),
            ParamDef("outline_color", "Outline Color", "color", (36, 28, 22)),
            ParamDef("tile_wrap", "Tile Wrap", "bool", False),
        ),
        evaluator=eval_draw_arc_pie,
        edition="basic",
    )
