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


def eval_math_smoothstep(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    in_e0 = inputs.get("edge0")
    in_e1 = inputs.get("edge1")
    in_x = inputs.get("in", inputs.get("a", inputs.get("Input")))
    val_e0 = float(params.get("edge0", 0.0))
    val_e1 = float(params.get("edge1", 1.0))
    val_x = float(params.get("value", 0.5))

    e0 = _math_get_operand(in_e0, val_e0, width, height)
    e1 = _math_get_operand(in_e1, val_e1, width, height)
    x = _math_get_operand(in_x, val_x, width, height)

    span = e1 - e0
    if isinstance(span, np.ndarray):
        safe_span = np.where(np.abs(span) < 1e-7, 1.0, span)
        t = np.clip((x - e0) / safe_span, 0.0, 1.0)
    else:
        safe_span = span if abs(span) >= 1e-7 else 1.0
        t = np.clip((x - e0) / safe_span, 0.0, 1.0) if isinstance(x, np.ndarray) else max(0.0, min(1.0, (x - e0) / safe_span))
    res = t * t * (3.0 - 2.0 * t)
    return _math_output(res, width, height, clamp=False)


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="MathSmoothstep",
        category="Math",
        header_color=MATH_HEADER_COLOR,
        inputs=(
            PortDef("edge0", "Edge 0", "height"),
            PortDef("edge1", "Edge 1", "height"),
            PortDef("in", "Input", "height"),
        ),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef("edge0", "Edge 0", "float", 0.0, -100.0, 100.0, 0.05),
            ParamDef("edge1", "Edge 1", "float", 1.0, -100.0, 100.0, 0.05),
            ParamDef("value", "Value", "float", 0.5, -100.0, 100.0, 0.05),
        ),
        evaluator=eval_math_smoothstep,
        edition="basic",
    )
