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


def eval_math_cos(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    inp = inputs.get("in", inputs.get("a", inputs.get("Input")))
    val = float(params.get("value", 0.0))
    freq = float(params.get("frequency", 1.0))
    offset = float(params.get("offset", 0.0))
    remap = bool(params.get("remap_01", False))
    clamp = bool(params.get("clamp", False))

    x = _math_get_operand(inp, val, width, height)
    res = np.cos(x * freq + offset)
    if remap:
        res = 0.5 * (res + 1.0)
    return _math_output(res, width, height, clamp=clamp)


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="MathCos",
        category="Math",
        header_color=MATH_HEADER_COLOR,
        inputs=(PortDef("in", "Input", "height"),),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef("value", "Value", "float", 0.0, -100.0, 100.0, 0.05),
            ParamDef("frequency", "Frequency", "float", 1.0, -100.0, 100.0, 0.05),
            ParamDef("offset", "Phase Offset", "float", 0.0, -10.0, 10.0, 0.05),
            ParamDef("remap_01", "Remap [-1, 1] to [0, 1]", "bool", False),
            ParamDef("clamp", "Clamp [0, 1]", "bool", False),
        ),
        evaluator=eval_math_cos,
        edition="basic",
    )
