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


def eval_concat_points(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """Concatenates two point arrays along axis 0 into a single point array."""
    pts_a = inputs.get("a")
    if pts_a is None:
        pts_a = inputs.get("points_a")
    pts_b = inputs.get("b")
    if pts_b is None:
        pts_b = inputs.get("points_b")

    arr_a = _to_point_array(pts_a)
    arr_b = _to_point_array(pts_b)

    if arr_a.shape[0] == 0:
        out = arr_b
    elif arr_b.shape[0] == 0:
        out = arr_a
    else:
        if arr_a.shape[1] == arr_b.shape[1]:
            out = np.concatenate([arr_a, arr_b], axis=0)
        else:
            min_cols = min(arr_a.shape[1], arr_b.shape[1])
            out = np.concatenate([arr_a[:, :min_cols], arr_b[:, :min_cols]], axis=0)

    return {"out": out}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="ConcatPoints",
        category="Modifier",
        header_color=(196, 196, 196),
        inputs=(
            PortDef("a", "Points A", "points"),
            PortDef("b", "Points B", "points"),
        ),
        outputs=(PortDef("out", "Points", "points"),),
        params=(),
        evaluator=eval_concat_points,
        edition="basic",
    )
