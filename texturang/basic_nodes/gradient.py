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


def eval_gradient(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    mode = str(params.get("mode", "Linear X"))
    repeat = max(1, int(params.get("repeat", 1)))
    invert = bool(params.get("invert", False))

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx / float(width)) * repeat
    ny = (yy / float(height)) * repeat

    if mode == "Linear Y":
        g = np.mod(ny, 1.0)
    elif mode == "Mirror X":
        g = 1.0 - np.abs(np.mod(nx, 1.0) * 2.0 - 1.0)
    elif mode == "Mirror Y":
        g = 1.0 - np.abs(np.mod(ny, 1.0) * 2.0 - 1.0)
    elif mode == "Radial":
        cx = (xx / float(width)) - 0.5
        cy = (yy / float(height)) - 0.5
        r = np.sqrt(cx * cx + cy * cy) * 2.0 * repeat
        g = 1.0 - np.clip(r, 0.0, 1.0)
    elif mode == "Angular":
        cx = (xx / float(width)) - 0.5
        cy = (yy / float(height)) - 0.5
        ang = (np.arctan2(cy, cx) / (2.0 * math.pi) + 0.5) * repeat
        g = np.mod(ang, 1.0)
    else:
        g = np.mod(nx, 1.0)

    if invert:
        g = 1.0 - g
    return {"out": g.astype(np.float32)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="Gradient",
        category="Generator",
        header_color=(56, 118, 178),
        inputs=(),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef(
                "mode",
                "Direction",
                "choice",
                "Linear X",
                choices=("Linear X", "Linear Y", "Mirror X", "Mirror Y", "Radial", "Angular"),
            ),
            ParamDef("repeat", "Repeat", "int", 1, 1, 16, 1),
            ParamDef("invert", "Invert", "bool", False),
        ),
        evaluator=eval_gradient,
        edition="basic",
    )
