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


def eval_math_lerp(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    in_a = inputs.get("a", inputs.get("A"))
    in_b = inputs.get("b", inputs.get("B"))
    in_t = inputs.get("t", inputs.get("factor", inputs.get("T")))
    val_a = float(params.get("value_a", 0.0))
    val_b = float(params.get("value_b", 1.0))
    val_t = float(params.get("factor", 0.5))
    clamp = bool(params.get("clamp", False))

    a = _math_get_operand(in_a, val_a, width, height)
    b = _math_get_operand(in_b, val_b, width, height)
    t = _math_get_operand(in_t, val_t, width, height)
    a, b = _math_broadcast(a, b)
    if isinstance(t, np.ndarray) and ((isinstance(a, np.ndarray) and a.ndim == 3) or (isinstance(b, np.ndarray) and b.ndim == 3)):
        if t.ndim == 2:
            t = t[:, :, None]
    res = a * (1.0 - t) + b * t
    return _math_output(res, width, height, clamp=clamp)


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="MathLerp",
        category="Math",
        header_color=MATH_HEADER_COLOR,
        inputs=(
            PortDef("a", "A", "height"),
            PortDef("b", "B", "height"),
            PortDef("t", "Factor / T", "height"),
        ),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef("value_a", "Value A", "float", 0.0, -1000.0, 1000.0, 0.1),
            ParamDef("value_b", "Value B", "float", 1.0, -1000.0, 1000.0, 0.1),
            ParamDef("factor", "Factor", "float", 0.5, 0.0, 1.0, 0.05),
            ParamDef("clamp", "Clamp [0, 1]", "bool", False),
        ),
        evaluator=eval_math_lerp,
        edition="basic",
    )
