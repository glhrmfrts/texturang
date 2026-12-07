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


def eval_domain_warp(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    src = inputs.get("in")
    if src is None:
        src = periodic_fbm(width, height, base_freq=4, octaves=4, seed=10)

    strength = float(params.get("strength", 0.12)) * width
    freq = int(params.get("frequency", 4))
    seed = int(params.get("seed", 303))

    warp_in = inputs.get("warp")
    if warp_in is not None:
        wfield = ensure_height(warp_in, width, height)
        # Compute gradients via SciPy Sobel as warp vectors
        dx = ndimage.sobel(wfield, axis=1, mode="wrap") * (strength * 0.25)
        dy = ndimage.sobel(wfield, axis=0, mode="wrap") * (strength * 0.25)
    else:
        dx = (periodic_fbm(width, height, freq, octaves=4, seed=seed) - 0.5) * 2.0 * strength
        dy = (periodic_fbm(width, height, freq, octaves=4, seed=seed + 500) - 0.5) * 2.0 * strength

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    wx = np.mod(xx + dx, float(width))
    wy = np.mod(yy + dy, float(height))

    if src.ndim == 2:
        warped = ndimage.map_coordinates(src, [wy, wx], order=1, mode="wrap")
        return {"out": np.clip(warped, 0.0, 1.0).astype(np.float32)}
    else:
        channels = [
            ndimage.map_coordinates(src[:, :, ch], [wy, wx], order=1, mode="wrap")
            for ch in range(3)
        ]
        return {"out": np.clip(np.stack(channels, axis=-1), 0.0, 1.0).astype(np.float32)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="DomainWarp",
        category="Modifier",
        header_color=(158, 106, 52),
        inputs=(
            PortDef("in", "Input", "height"),
            PortDef("warp", "Warp Field", "height"),
        ),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef("strength", "Strength", "float", 0.08, 0.0, 0.5, 0.01),
            ParamDef("frequency", "Noise Freq", "int", 4, 1, 16, 1),
            ParamDef("seed", "Seed", "int", 303, 1, 9999, 1),
        ),
        evaluator=eval_domain_warp,
        edition="basic",
    )
