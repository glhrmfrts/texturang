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


def eval_math_pow(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    in_a = inputs.get("a", inputs.get("base", inputs.get("in", inputs.get("A"))))
    in_b = inputs.get("b", inputs.get("exponent", inputs.get("B")))
    val_a = float(params.get("value_a", params.get("base", params.get("value", 1.0))))
    val_b = float(params.get("value_b", params.get("exponent", 2.0)))
    clamp = bool(params.get("clamp", False))

    a = _math_get_operand(in_a, val_a, width, height)
    b = _math_get_operand(in_b, val_b, width, height)
    a, b = _math_broadcast(a, b)
    res = _math_safe_pow(a, b)
    return _math_output(res, width, height, clamp=clamp)


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="MathPow",
        category="Math",
        header_color=MATH_HEADER_COLOR,
        inputs=(
            PortDef("a", "Base", "height"),
            PortDef("b", "Exponent", "height"),
        ),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef("value_a", "Base", "float", 1.0, -100.0, 100.0, 0.1),
            ParamDef("value_b", "Exponent", "float", 2.0, -100.0, 100.0, 0.1),
            ParamDef("clamp", "Clamp [0, 1]", "bool", False),
        ),
        evaluator=eval_math_pow,
        edition="basic",
    )
