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


def eval_constant_point(
    width: int, height: int, params: Dict[str,Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    in_x = inputs.get("x", None)
    in_y = inputs.get("y", None)
    x = float(params.get("x", 0.5))
    y = float(params.get("y", 0.5))
    if in_x is not None:
        x = np.clip(in_x, -1.0, 1.0).astype(np.float32)[(0,0)]
    if in_y is not None:
        y = np.clip(in_y, -1.0, 1.0).astype(np.float32)[(0,0)]
    count = int(params.get("count", 1))
    return {"out": np.array([[x, y]] * count)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="ConstantPoint",
        category="Generator",
        header_color=(196,196,196),
        inputs=(PortDef("x", "X", "height"), PortDef("y", "Y", "height")),
        outputs=(PortDef("out", "Point", "points"),),
        params=(
            ParamDef("x", "X", "float", 0.5, -1.0, 2.0, 0.01),
            ParamDef("y", "Y", "float", 0.5, -1.0, 2.0, 0.01),
            ParamDef("count", "Count", "int", 1, 1, 256, 1),
        ),
        evaluator=eval_constant_point,
        edition="basic",
    )
