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


def eval_math_atan2(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    in_y = inputs.get("y", inputs.get("a", inputs.get("Y")))
    in_x = inputs.get("x", inputs.get("b", inputs.get("X")))
    val_y = float(params.get("value_y", params.get("value_a", 0.0)))
    val_x = float(params.get("value_x", params.get("value_b", 1.0)))
    remap = bool(params.get("remap_01", False))

    y = _math_get_operand(in_y, val_y, width, height)
    x = _math_get_operand(in_x, val_x, width, height)
    y, x = _math_broadcast(y, x)
    if isinstance(y, np.ndarray) or isinstance(x, np.ndarray):
        res = np.arctan2(y, x)
    else:
        res = math.atan2(y, x)
    if remap:
        res = res / (2.0 * math.pi) + 0.5
    return _math_output(res, width, height, clamp=False)


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="MathAtan2",
        category="Math",
        header_color=MATH_HEADER_COLOR,
        inputs=(
            PortDef("y", "Y", "height"),
            PortDef("x", "X", "height"),
        ),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef("value_y", "Value Y", "float", 0.0, -1000.0, 1000.0, 0.1),
            ParamDef("value_x", "Value X", "float", 1.0, -1000.0, 1000.0, 0.1),
            ParamDef("remap_01", "Remap [-pi, pi] to [0, 1]", "bool", False),
        ),
        evaluator=eval_math_atan2,
        edition="basic",
    )
