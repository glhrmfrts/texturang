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


def eval_output(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    src = inputs.get("in")
    enable_alpha = bool(
        params.get(
            "enable_alpha",
            params.get("enableAlpha", params.get("alpha", params.get("Alpha", False))),
        )
    )

    if src is None:
        if enable_alpha:
            return {"out": np.zeros((height, width, 4), dtype=np.float32)}
        return {"out": np.zeros((height, width, 3), dtype=np.float32)}

    col = ensure_color(src, width, height)
    if not enable_alpha:
        return {"out": col}

    in_alpha = inputs.get("alpha_color")
    if in_alpha is None:
        in_alpha = inputs.get("AlphaColor")
    if in_alpha is None:
        in_alpha = inputs.get("alphaColor")

    raw_thresh = params.get(
        "threshold",
        params.get(
            "Threshold",
            params.get(
                "alpha_threshold",
                params.get("alphaThreshold", params.get("AlphaThreshold", 0.0)),
            ),
        ),
    )
    threshold = max(0.0, float(raw_thresh))
    thresh_norm = min(1.0, threshold / 255.0) if threshold > 1.0 else threshold

    col_u8 = np.clip(np.round(col * 255.0), 0, 255).astype(np.int32)

    if in_alpha is not None:
        alpha_arr = ensure_color(in_alpha, width, height)
        alpha_u8 = np.clip(np.round(alpha_arr * 255.0), 0, 255).astype(np.int32)
        target_f = alpha_arr
        target_u8_arr = alpha_u8
    else:
        raw_col = params.get("alpha_color")
        if raw_col is None:
            raw_col = params.get("AlphaColor")
        if raw_col is None:
            raw_col = params.get("alphaColor", (0, 0, 0))

        if isinstance(raw_col, (list, tuple, np.ndarray)) and len(raw_col) >= 3:
            r, g, b = raw_col[0], raw_col[1], raw_col[2]
            if (
                all(isinstance(x, (float, np.floating)) for x in (r, g, b))
                and max(float(r), float(g), float(b)) <= 1.0
            ):
                t_r = int(round(float(r) * 255.0))
                t_g = int(round(float(g) * 255.0))
                t_b = int(round(float(b) * 255.0))
                target_f = np.array([float(r), float(g), float(b)], dtype=np.float32)[
                    None, None, :
                ]
            else:
                t_r = int(round(float(r)))
                t_g = int(round(float(g)))
                t_b = int(round(float(b)))
                target_f = (
                    np.array([t_r, t_g, t_b], dtype=np.float32)[None, None, :] / 255.0
                )
        else:
            t_r, t_g, t_b = 0, 0, 0
            target_f = np.zeros((1, 1, 3), dtype=np.float32)
        target_u8_arr = np.array([t_r, t_g, t_b], dtype=np.int32)[None, None, :]

    if thresh_norm <= 0.0:
        mask = np.all(col_u8 == target_u8_arr, axis=-1)
    else:
        diff_f = np.max(np.abs(col - target_f), axis=-1)
        diff_u8 = np.max(np.abs(col_u8 - target_u8_arr), axis=-1) / 255.0
        mask = (diff_f <= thresh_norm + 1e-6) | (diff_u8 <= thresh_norm + 1e-6)

    alpha_channel = np.where(mask, 0.0, 1.0).astype(np.float32)[:, :, None]
    col_out = np.where(mask[:, :, None], 0.0, col).astype(np.float32)
    rgba = np.concatenate([col_out, alpha_channel], axis=-1)
    return {"out": rgba}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="Output",
        category="Output",
        header_color=(188, 62, 74),
        inputs=(
            PortDef("in", "Surface", "color"),
            PortDef("alpha_color", "AlphaColor", "color"),
        ),
        outputs=(),
        params=(
            ParamDef("enable_alpha", "Enable Alpha", "bool", False),
            ParamDef("alpha_color", "AlphaColor", "color", (0, 0, 0)),
            ParamDef("threshold", "Threshold", "float", 0.0, 0.0, 1.0, 0.01),
        ),
        evaluator=eval_output,
        edition="basic",
    )
