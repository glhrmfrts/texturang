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


def eval_blend(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    in_a = inputs.get("a")
    in_b = inputs.get("b")
    mask_in = inputs.get("mask")

    mode = str(params.get("mode", "Mix"))
    opacity = float(params.get("opacity", 0.5))

    if in_a is None and in_b is None:
        return {"out": np.zeros((height, width, 3), dtype=np.float32)}
    if in_a is None:
        return {"out": ensure_color(in_b, width, height)}
    if in_b is None:
        return {"out": ensure_color(in_a, width, height)}

    is_color = (in_a.ndim == 3) or (in_b.ndim == 3)
    if is_color:
        a = ensure_color(in_a, width, height)
        b = ensure_color(in_b, width, height)
    else:
        a = ensure_height(in_a, width, height)
        b = ensure_height(in_b, width, height)

    if mode == "Add":
        combined = np.clip(a + b, 0.0, 1.0)
    elif mode == "Subtract":
        combined = np.clip(a - b, 0.0, 1.0)
    elif mode == "Multiply":
        combined = a * b
    elif mode == "Screen":
        combined = 1.0 - (1.0 - a) * (1.0 - b)
    elif mode == "Overlay":
        combined = np.where(a < 0.5, 2.0 * a * b, 1.0 - 2.0 * (1.0 - a) * (1.0 - b))
    elif mode == "Max":
        combined = np.maximum(a, b)
    elif mode == "Min":
        combined = np.minimum(a, b)
    else:  # Mix
        combined = b

    if mask_in is not None:
        m = ensure_height(mask_in, width, height) * opacity
        if is_color:
            m = m[:, :, None]
    else:
        m = opacity

    out = a * (1.0 - m) + combined * m
    return {"out": np.clip(out, 0.0, 1.0).astype(np.float32)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="Blend",
        category="Color",
        header_color=(138, 72, 164),
        inputs=(
            PortDef("a", "Base A", "color"),
            PortDef("b", "Layer B", "color"),
            PortDef("mask", "Mask", "height"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef(
                "mode",
                "Blend Mode",
                "choice",
                "Mix",
                choices=("Mix", "Multiply", "Screen", "Overlay", "Add", "Subtract", "Max", "Min"),
            ),
            ParamDef("opacity", "Opacity", "float", 0.5, 0.0, 1.0, 0.02),
        ),
        evaluator=eval_blend,
        edition="basic",
    )
