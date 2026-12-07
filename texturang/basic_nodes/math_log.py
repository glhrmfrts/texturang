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


def eval_math_log(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    inp = inputs.get("in", inputs.get("a", inputs.get("Input")))
    val = float(params.get("value", 1.0))
    base = str(params.get("base", "Natural (e)"))
    clamp = bool(params.get("clamp", False))

    x = _math_get_operand(inp, val, width, height)
    safe_x = np.maximum(1e-7, x) if isinstance(x, np.ndarray) else max(1e-7, x)
    if base == "Base 2":
        res = np.log2(safe_x) if isinstance(safe_x, np.ndarray) else math.log2(safe_x)
    elif base == "Base 10":
        res = np.log10(safe_x) if isinstance(safe_x, np.ndarray) else math.log10(safe_x)
    else:
        res = np.log(safe_x) if isinstance(safe_x, np.ndarray) else math.log(safe_x)
    return _math_output(res, width, height, clamp=clamp)


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="MathLog",
        category="Math",
        header_color=MATH_HEADER_COLOR,
        inputs=(PortDef("in", "Input", "height"),),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef("value", "Value", "float", 1.0, 0.001, 1000.0, 0.1),
            ParamDef("base", "Log Base", "choice", "Natural (e)", choices=("Natural (e)", "Base 2", "Base 10")),
            ParamDef("clamp", "Clamp [0, 1]", "bool", False),
        ),
        evaluator=eval_math_log,
        edition="basic",
    )
