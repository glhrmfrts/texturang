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


def eval_sample_color(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Samples a single point (Sample X, Sample Y) from the input color image
    and produces an entire image filled with that color.
    """
    raw_in = inputs.get("in")
    if raw_in is None:
        raw_in = inputs.get("color")
    if raw_in is None:
        raw_in = inputs.get("image")

    if raw_in is None:
        out = np.zeros((height, width, 3), dtype=np.float32)
        return {"out": out, "color": out}

    img = ensure_color(raw_in, width, height)

    raw_x = params.get(
        "sample_x",
        params.get("Sample X", params.get("sampleX", params.get("x", params.get("cx", 0.5)))),
    )
    raw_y = params.get(
        "sample_y",
        params.get("Sample Y", params.get("sampleY", params.get("y", params.get("cy", 0.5)))),
    )
    sx = float(raw_x)
    sy = float(raw_y)

    if sx > 1.0:
        px = int(round(max(0.0, min(float(width - 1), sx))))
    else:
        px = int(round(max(0.0, min(1.0, sx)) * max(0, width - 1)))

    if sy > 1.0:
        py = int(round(max(0.0, min(float(height - 1), sy))))
    else:
        py = int(round(max(0.0, min(1.0, sy)) * max(0, height - 1)))

    sampled_rgb = img[py, px, :3].astype(np.float32)
    out = np.empty((height, width, 3), dtype=np.float32)
    out[:, :, 0] = sampled_rgb[0]
    out[:, :, 1] = sampled_rgb[1]
    out[:, :, 2] = sampled_rgb[2]
    return {"out": out, "color": out}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="SampleColor",
        category="Color",
        header_color=(142, 72, 168),
        inputs=(
            PortDef("in", "Color", "color"),
        ),
        outputs=(
            PortDef("out", "Out", "color"),
        ),
        params=(
            ParamDef("sample_x", "Sample X", "float", 0.50, 0.0, 1.0, 0.01),
            ParamDef("sample_y", "Sample Y", "float", 0.50, 0.0, 1.0, 0.01),
        ),
        evaluator=eval_sample_color,
        edition="basic",
    )
