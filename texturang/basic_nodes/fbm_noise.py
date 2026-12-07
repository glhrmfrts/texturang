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


def eval_fbm_noise(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    freq = int(params.get("frequency", 4))
    octaves = int(params.get("octaves", 5))
    persistence = float(params.get("persistence", 0.52))
    ridge = bool(params.get("ridge", False))
    seed = int(params.get("seed", 42))

    h = periodic_fbm(
        width,
        height,
        base_freq=freq,
        octaves=octaves,
        persistence=persistence,
        seed=seed,
        ridge=ridge,
    )
    h = apply_xy_offset(h, width, height, params, inputs)
    return {"out": h}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="FBMNoise",
        category="Generator",
        header_color=(56, 118, 178),
        inputs=(
            PortDef("offset_x", "X Offset", "height"),
            PortDef("offset_y", "Y Offset", "height"),
        ),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef("frequency", "Frequency", "int", 4, 1, 24, 1),
            ParamDef("octaves", "Octaves", "int", 5, 1, 8, 1),
            ParamDef("persistence", "Roughness", "float", 0.52, 0.1, 0.95, 0.02),
            ParamDef("ridge", "Ridge Mode", "bool", False),
            ParamDef("offset_x", "X Offset", "float", 0.0, -1.0, 1.0, 0.01),
            ParamDef("offset_y", "Y Offset", "float", 0.0, -1.0, 1.0, 0.01),
            ParamDef("seed", "Seed", "int", 42, 1, 9999, 1),
        ),
        evaluator=eval_fbm_noise,
        edition="basic",
    )
