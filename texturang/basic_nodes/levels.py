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


def eval_levels(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    src = inputs.get("in")
    if src is None:
        src = np.zeros((height, width), dtype=np.float32)

    in_min = float(params.get("in_min", 0.0))
    in_max = float(params.get("in_max", 1.0))
    gamma = max(0.1, float(params.get("gamma", 1.0)))
    contrast = float(params.get("contrast", 1.0))
    invert = bool(params.get("invert", False))

    denom = max(1e-4, in_max - in_min)
    x = np.clip((src - in_min) / denom, 0.0, 1.0)
    x = np.power(x, 1.0 / gamma)
    if abs(contrast - 1.0) > 1e-4:
        x = np.clip((x - 0.5) * contrast + 0.5, 0.0, 1.0)
    if invert:
        x = 1.0 - x
    return {"out": x.astype(np.float32)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="Levels",
        category="Modifier",
        header_color=(158, 106, 52),
        inputs=(PortDef("in", "Input", "height"),),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef("in_min", "Input Low", "float", 0.0, 0.0, 0.9, 0.02),
            ParamDef("in_max", "Input High", "float", 1.0, 0.1, 1.0, 0.02),
            ParamDef("gamma", "Gamma", "float", 1.0, 0.2, 3.0, 0.05),
            ParamDef("contrast", "Contrast", "float", 1.0, 0.2, 3.0, 0.05),
            ParamDef("invert", "Invert", "bool", False),
        ),
        evaluator=eval_levels,
        edition="basic",
    )
