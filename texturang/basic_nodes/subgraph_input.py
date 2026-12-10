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


def eval_subgraph_input(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Entry point node for a Subgraph.
    - When invoked from a caller graph via CallSubGraph, outputs the caller's Color and Mask.
    - When previewing the subgraph directly, outputs the selected Template Image (if valid)
      or a procedural checker image as fallback.
    """
    template_path = str(
        params.get("template_path")
        or params.get("file_path")
        or params.get("path")
        or ""
    ).strip()

    tmpl_col: Optional[np.ndarray] = None
    tmpl_mask: Optional[np.ndarray] = None
    if template_path:
        raw_img = load_cached_image(template_path, assets=params.get("_assets"))
        if raw_img is not None:
            canvas = raw_img.resize((width, height), Image.Resampling.BILINEAR).convert("RGBA")
            rgba = np.asarray(canvas, dtype=np.float32) / 255.0
            tmpl_col = rgba[:, :, :3].copy()
            tmpl_mask = rgba[:, :, 3].copy()

    if tmpl_col is None or tmpl_mask is None:
        tmpl_col, tmpl_mask = _generate_fallback_checker(width, height)

    caller_col = params.get("_caller_color")
    caller_mask = params.get("_caller_mask")

    if caller_col is not None:
        col = ensure_color(caller_col, width, height)
    else:
        col = tmpl_col

    if caller_mask is not None:
        mask = ensure_height(caller_mask, width, height)
    else:
        mask = (
            np.ones((height, width), dtype=np.float32)
            if caller_col is not None
            else tmpl_mask
        )

    return {"color": col, "mask": mask, "out": col}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="SubGraphInput",
        category="Subgraph",
        header_color=(48, 142, 128),
        inputs=(),
        outputs=(
            PortDef("color", "Color", "color"),
            PortDef("mask", "Mask", "height"),
        ),
        params=(
            ParamDef("template_path", "Template Image", "file_path", ""),
        ),
        evaluator=eval_subgraph_input,
        edition="basic",
    )
