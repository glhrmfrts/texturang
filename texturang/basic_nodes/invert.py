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


def eval_invert(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Inverts an image (RGB) and/or mask/heightmap (grayscale float32):
    - Supports color images (H, W, 3) and single-channel masks / heightmaps (H, W).
    - Optional channel-selective inversion for RGB images (e.g., flipping normal map green channel).
    - Amount parameter to blend between original and inverted.
    - Optional mask input to selectively invert specific spatial regions.
    - Provides both 'out' (matching input dimensionality) and 'mask' (H, W float32) output ports.
    """
    src_in = inputs.get("in")
    mask_in = inputs.get("mask")

    amount = float(params.get("amount", 1.0))
    invert_r = bool(params.get("invert_r", True))
    invert_g = bool(params.get("invert_g", True))
    invert_b = bool(params.get("invert_b", True))
    clamp = bool(params.get("clamp", True))

    if src_in is None:
        if mask_in is not None:
            # If mask is connected but 'in' is not, invert the mask directly
            src = ensure_height(mask_in, width, height)
            mask_mod = None
        else:
            empty = np.zeros((height, width, 3), dtype=np.float32)
            empty_mask = np.zeros((height, width), dtype=np.float32)
            return {"out": empty, "mask": empty_mask}
    else:
        src = src_in
        mask_mod = ensure_height(mask_in, width, height) if mask_in is not None else None

    # Determine dimensionality: 2D mask/heightmap vs 3D RGB image
    if src.ndim == 2:
        # Grayscale mask / heightmap
        inv = 1.0 - src
        factor = amount
        if mask_mod is not None:
            factor = factor * mask_mod
        out_arr = src * (1.0 - factor) + inv * factor
        if clamp:
            out_arr = np.clip(out_arr, 0.0, 1.0)
        out_res = out_arr.astype(np.float32)
        return {"out": out_res, "mask": out_res}
    else:
        # RGB image
        inv = src.copy()
        if invert_r:
            inv[:, :, 0] = 1.0 - src[:, :, 0]
        if invert_g:
            inv[:, :, 1] = 1.0 - src[:, :, 1]
        if invert_b:
            inv[:, :, 2] = 1.0 - src[:, :, 2]

        factor = amount
        if mask_mod is not None:
            factor = (mask_mod * amount)[:, :, None]

        out_arr = src * (1.0 - factor) + inv * factor
        if clamp:
            out_arr = np.clip(out_arr, 0.0, 1.0)
        out_col = out_arr[:, :, :3].astype(np.float32)
        out_mask = ensure_height(out_col, width, height)
        return {"out": out_col, "mask": out_mask}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="Invert",
        category="Modifier",
        header_color=(158, 106, 52),
        inputs=(
            PortDef("in", "Input", "color"),
            PortDef("mask", "Mask", "height"),
        ),
        outputs=(
            PortDef("out", "Out", "color"),
            PortDef("mask", "Mask", "height"),
        ),
        params=(
            ParamDef("amount", "Amount", "float", 1.0, 0.0, 1.0, 0.02),
            ParamDef("invert_r", "Invert Red (X)", "bool", True),
            ParamDef("invert_g", "Invert Green (Y)", "bool", True),
            ParamDef("invert_b", "Invert Blue (Z)", "bool", True),
            ParamDef("clamp", "Clamp [0, 1]", "bool", True),
        ),
        evaluator=eval_invert,
        edition="basic",
    )
