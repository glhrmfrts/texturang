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

from texturang.basic_nodes.math_abs import eval_math_abs
from texturang.basic_nodes.math_add import eval_math_add
from texturang.basic_nodes.math_ceil import eval_math_ceil
from texturang.basic_nodes.math_cos import eval_math_cos
from texturang.basic_nodes.math_div import eval_math_div
from texturang.basic_nodes.math_exp import eval_math_exp
from texturang.basic_nodes.math_floor import eval_math_floor
from texturang.basic_nodes.math_fract import eval_math_fract
from texturang.basic_nodes.math_log import eval_math_log
from texturang.basic_nodes.math_max import eval_math_max
from texturang.basic_nodes.math_min import eval_math_min
from texturang.basic_nodes.math_mod import eval_math_mod
from texturang.basic_nodes.math_mul import eval_math_mul
from texturang.basic_nodes.math_pow import eval_math_pow
from texturang.basic_nodes.math_round import eval_math_round
from texturang.basic_nodes.math_sign import eval_math_sign
from texturang.basic_nodes.math_sin import eval_math_sin
from texturang.basic_nodes.math_sqrt import eval_math_sqrt
from texturang.basic_nodes.math_sub import eval_math_sub
from texturang.basic_nodes.math_tan import eval_math_tan


def eval_math_generic(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    op = str(params.get("operation", "Add"))
    dispatch = {
        "Add": eval_math_add,
        "Subtract": eval_math_sub,
        "Multiply": eval_math_mul,
        "Divide": eval_math_div,
        "Power": eval_math_pow,
        "Cosine": eval_math_cos,
        "Sine": eval_math_sin,
        "Tangent": eval_math_tan,
        "Square Root": eval_math_sqrt,
        "Absolute": eval_math_abs,
        "Minimum": eval_math_min,
        "Maximum": eval_math_max,
        "Floor": eval_math_floor,
        "Ceil": eval_math_ceil,
        "Round": eval_math_round,
        "Sign": eval_math_sign,
        "Exponent": eval_math_exp,
        "Logarithm": eval_math_log,
        "Modulo": eval_math_mod,
        "Fract": eval_math_fract,
    }
    eval_fn = dispatch.get(op, eval_math_add)
    return eval_fn(width, height, params, inputs)


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="Math",
        category="Math",
        header_color=MATH_HEADER_COLOR,
        inputs=(
            PortDef("a", "A", "height"),
            PortDef("b", "B", "height"),
        ),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef(
                "operation",
                "Operation",
                "choice",
                "Add",
                choices=(
                    "Add",
                    "Subtract",
                    "Multiply",
                    "Divide",
                    "Power",
                    "Cosine",
                    "Sine",
                    "Tangent",
                    "Square Root",
                    "Absolute",
                    "Minimum",
                    "Maximum",
                    "Floor",
                    "Ceil",
                    "Round",
                    "Sign",
                    "Exponent",
                    "Logarithm",
                    "Modulo",
                    "Fract",
                ),
            ),
            ParamDef("value_a", "Value A", "float", 0.0, -1000.0, 1000.0, 0.1),
            ParamDef("value_b", "Value B", "float", 1.0, -1000.0, 1000.0, 0.1),
            ParamDef("clamp", "Clamp [0, 1]", "bool", False),
        ),
        evaluator=eval_math_generic,
        edition="basic",
    )
