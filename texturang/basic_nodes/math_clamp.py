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


def eval_math_clamp(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    inp = inputs.get("in", inputs.get("a", inputs.get("Input")))
    in_min = inputs.get("min")
    in_max = inputs.get("max")
    val = float(params.get("value", 0.5))
    min_val = float(params.get("min_val", 0.0))
    max_val = float(params.get("max_val", 1.0))

    x = _math_get_operand(inp, val, width, height)
    mn = _math_get_operand(in_min, min_val, width, height)
    mx = _math_get_operand(in_max, max_val, width, height)
    if isinstance(x, np.ndarray) or isinstance(mn, np.ndarray) or isinstance(mx, np.ndarray):
        res = np.clip(x, mn, mx)
    else:
        res = max(mn, min(mx, x))
    return _math_output(res, width, height, clamp=False)


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="MathClamp",
        category="Math",
        header_color=MATH_HEADER_COLOR,
        inputs=(
            PortDef("in", "Input", "height"),
            PortDef("min", "Min", "height"),
            PortDef("max", "Max", "height"),
        ),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef("value", "Value", "float", 0.5, -1000.0, 1000.0, 0.05),
            ParamDef("min_val", "Min Value", "float", 0.0, -1000.0, 1000.0, 0.05),
            ParamDef("max_val", "Max Value", "float", 1.0, -1000.0, 1000.0, 0.05),
        ),
        evaluator=eval_math_clamp,
        edition="basic",
    )
