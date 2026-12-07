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


def eval_palette_color(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    raw_c = params.get("color", (220, 133, 31))
    if isinstance(raw_c, (list, tuple)) and len(raw_c) == 3:
        color: RGB = (int(raw_c[0]), int(raw_c[1]), int(raw_c[2]))
    else:
        color = (220, 133, 31)
    arr = np.empty((height, width, 3), dtype=np.float32)
    arr[:, :, 0] = color[0] / 255.0
    arr[:, :, 1] = color[1] / 255.0
    arr[:, :, 2] = color[2] / 255.0
    return {"out": arr}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="PaletteColor",
        category="Generator",
        header_color=(204, 132, 48),
        inputs=(),
        outputs=(PortDef("out", "Color", "color"),),
        params=(
            ParamDef("palette_id", "Palette", "palette_ref", "pal_palette_amber"),
            ParamDef("color_name", "Palette Color", "palette_color_ref", "Amber Earth"),
            ParamDef("color", "Resolved Color", "palette_resolved_rgb", (220, 133, 31)),
        ),
        evaluator=eval_palette_color,
        edition="basic",
    )
