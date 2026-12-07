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


def eval_color_ramp(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    h = ensure_height(inputs.get("in"), width, height)
    c_low: RGB = tuple(params.get("color_low", (28, 32, 52)))  # type: ignore
    c_mid: RGB = tuple(params.get("color_mid", (98, 112, 156)))  # type: ignore
    c_high: RGB = tuple(params.get("color_high", (215, 224, 245)))  # type: ignore
    mid_pos = max(0.05, min(0.95, float(params.get("mid_pos", 0.5))))

    in_low = inputs.get("color_low")
    in_mid = inputs.get("color_mid")
    in_high = inputs.get("color_high")

    low_arr = (
        ensure_color(in_low, width, height)
        if in_low is not None
        else np.array(c_low, dtype=np.float32)[None, None, :] / 255.0
    )
    mid_arr = (
        ensure_color(in_mid, width, height)
        if in_mid is not None
        else np.array(c_mid, dtype=np.float32)[None, None, :] / 255.0
    )
    high_arr = (
        ensure_color(in_high, width, height)
        if in_high is not None
        else np.array(c_high, dtype=np.float32)[None, None, :] / 255.0
    )

    t_low = np.clip(h / mid_pos, 0.0, 1.0)[:, :, None]
    t_high = np.clip((h - mid_pos) / (1.0 - mid_pos), 0.0, 1.0)[:, :, None]

    part1 = low_arr + (mid_arr - low_arr) * t_low
    part2 = mid_arr + (high_arr - mid_arr) * t_high
    out = np.where((h < mid_pos)[:, :, None], part1, part2)
    return {"out": np.clip(out, 0.0, 1.0).astype(np.float32)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="ColorRamp",
        category="Color",
        header_color=(138, 72, 164),
        inputs=(
            PortDef("in", "Factor", "height"),
            PortDef("color_low", "Shadow", "color"),
            PortDef("color_mid", "Mid", "color"),
            PortDef("color_high", "Light", "color"),
        ),
        outputs=(PortDef("out", "Color", "color"),),
        params=(
            ParamDef("color_low", "Shadow Color", "color", (28, 32, 52)),
            ParamDef("color_mid", "Mid Color", "color", (98, 112, 156)),
            ParamDef("color_high", "Light Color", "color", (195, 206, 235)),
            ParamDef("mid_pos", "Midpoint", "float", 0.5, 0.1, 0.9, 0.02),
        ),
        evaluator=eval_color_ramp,
        edition="basic",
    )
