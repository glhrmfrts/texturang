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


def eval_subgraph_output(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Exit point node for a Subgraph.
    Receives Color and Mask results from the subgraph and returns them to the caller.
    """
    in_col = inputs.get("color")
    if in_col is None:
        in_col = inputs.get("in")
    in_mask = inputs.get("mask")

    if in_col is not None:
        col = ensure_color(in_col, width, height)
    elif in_mask is not None:
        col = ensure_color(in_mask, width, height)
    else:
        col = np.zeros((height, width, 3), dtype=np.float32)

    if in_mask is not None:
        mask = ensure_height(in_mask, width, height)
    elif in_col is not None:
        mask = ensure_height(in_col, width, height)
    else:
        mask = np.ones((height, width), dtype=np.float32)

    return {"color": col, "mask": mask, "out": col}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="SubGraphOutput",
        category="Subgraph",
        header_color=(178, 64, 92),
        inputs=(
            PortDef("color", "Color", "color"),
            PortDef("mask", "Mask", "height"),
        ),
        outputs=(),
        params=(),
        evaluator=eval_subgraph_output,
        edition="basic",
    )
