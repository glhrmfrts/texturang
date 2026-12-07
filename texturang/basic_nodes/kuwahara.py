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


def eval_kuwahara(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Edge-preserving painterly Kuwahara abstraction filter + optional soft tanh tonal quantization.
    Flattens micro-texture into brush-like regions while keeping object boundaries crisp.
    """
    src_in = inputs.get("in")
    if src_in is None:
        empty = np.zeros((height, width, 3), dtype=np.float32)
        return {"out": empty, "height": np.zeros((height, width), dtype=np.float32)}

    col = _resize_rgb_array(ensure_color(src_in, src_in.shape[1], src_in.shape[0]), width, height)
    lum = ensure_height(col, width, height)

    radius = max(1, min(16, int(params.get("radius", 4))))
    sharpness = max(1.0, float(params.get("sharpness", 8.0)))
    quantize_levels = max(0, min(16, int(params.get("quantize_levels", 0))))
    quantize_softness = max(0.02, min(1.0, float(params.get("quantize_softness", 0.25))))
    mix_amt = max(0.0, min(1.0, float(params.get("mix", 1.0))))

    q_size = radius + 1
    half = q_size // 2
    # 4 overlapping quadrant offsets around each pixel
    offsets = [
        (-half, -half),
        (-half, q_size - 1 - half),
        (q_size - 1 - half, -half),
        (q_size - 1 - half, q_size - 1 - half),
    ]

    lum_sq = lum * lum
    weight_sum = np.zeros((height, width), dtype=np.float32)
    acc_rgb = np.zeros((height, width, 3), dtype=np.float32)

    for oy, ox in offsets:
        mean_l = ndimage.uniform_filter(lum, size=q_size, mode="nearest", origin=(oy, ox))
        mean_l2 = ndimage.uniform_filter(lum_sq, size=q_size, mode="nearest", origin=(oy, ox))
        var_l = np.maximum(0.0, mean_l2 - mean_l * mean_l)

        w = np.power(var_l + 1e-4, -0.5 * sharpness).astype(np.float32)
        weight_sum += w

        for c in range(3):
            mean_c = ndimage.uniform_filter(
                col[:, :, c], size=q_size, mode="nearest", origin=(oy, ox)
            )
            acc_rgb[:, :, c] += mean_c * w

    filtered = acc_rgb / np.maximum(1e-6, weight_sum[:, :, None])
    filtered = np.clip(filtered, 0.0, 1.0)

    # Optional soft tonal quantization (cel/posterize stepping)
    if quantize_levels >= 2:
        f_lum = ensure_height(filtered, width, height)
        n_steps = float(quantize_levels - 1)
        u = f_lum * n_steps
        idx = np.floor(u)
        frac = u - idx
        norm_tanh = math.tanh(0.5 / quantize_softness)
        smooth_f = 0.5 * (
            1.0 + np.tanh((frac - 0.5) / quantize_softness) / max(1e-5, norm_tanh)
        )
        q_lum = np.clip((idx + smooth_f) / n_steps, 0.0, 1.0)
        ratio = q_lum / np.maximum(1e-4, f_lum)
        filtered = np.clip(filtered * ratio[:, :, None], 0.0, 1.0)

    mask_in = inputs.get("mask")
    if mask_in is not None:
        m = _resize_mask_array(ensure_height(mask_in, mask_in.shape[1], mask_in.shape[0]), width, height)
        eff_mix = (m * mix_amt)[:, :, None]
    else:
        eff_mix = mix_amt

    out_col = np.clip(col * (1.0 - eff_mix) + filtered * eff_mix, 0.0, 1.0).astype(np.float32)
    out_h = ensure_height(out_col, width, height)
    return {"out": out_col, "height": out_h}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="Kuwahara",
        category="Stylized",
        header_color=(64, 148, 112),
        inputs=(
            PortDef("in", "Input", "color"),
            PortDef("mask", "Mask", "height"),
        ),
        outputs=(
            PortDef("out", "Out", "color"),
            PortDef("height", "Luminance", "height"),
        ),
        params=(
            ParamDef("radius", "Radius", "int", 4, 1, 16, 1),
            ParamDef("sharpness", "Edge Sharpness", "float", 8.0, 1.0, 20.0, 0.5),
            ParamDef("mix", "Mix", "float", 1.0, 0.0, 1.0, 0.02),
        ),
        evaluator=eval_kuwahara,
        edition="basic",
    )
