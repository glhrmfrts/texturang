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


def eval_sobel_outline(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Sobel edge / outline detection node:
    - Computes horizontal and vertical Sobel gradients on Luminance, Max RGB, or Euclidean Color Distance.
    - Supports pre-blur noise suppression, threshold + softness ramp, stroke thickness dilation,
      and compositing over the input or a base image.
    """
    src_in = inputs.get("in")
    base_in = inputs.get("base")

    if src_in is None and base_in is None:
        empty_col = np.zeros((height, width, 3), dtype=np.float32)
        empty_m = np.zeros((height, width), dtype=np.float32)
        return {"out": empty_col, "mask": empty_m}

    ref_in = src_in if src_in is not None else base_in
    assert ref_in is not None
    src_col = _resize_rgb_array(
        ensure_color(ref_in, ref_in.shape[1], ref_in.shape[0]), width, height
    )

    mode = str(params.get("mode", "Max RGB"))
    pre_blur = max(0.0, float(params.get("pre_blur", 0.5)))
    strength = max(0.05, float(params.get("strength", 2.5)))
    threshold = max(0.0, min(0.99, float(params.get("threshold", 0.12))))
    softness = max(0.0, min(1.0, float(params.get("softness", 0.15))))
    thickness = max(1, min(12, int(params.get("thickness", 1))))
    invert = bool(params.get("invert", False))
    composite = bool(params.get("composite", True))
    opacity = max(0.0, min(1.0, float(params.get("opacity", 1.0))))

    ink_rgb = _resolve_input_or_param_rgb(inputs, "ink_color", params, "ink_color", (18, 20, 32))
    bg_rgb = _resolve_input_or_param_rgb(inputs, "bg_color", params, "bg_color", (255, 255, 255))

    if pre_blur > 0.05:
        work_col = np.stack(
            [
                ndimage.gaussian_filter(src_col[:, :, c], sigma=pre_blur, mode="nearest")
                for c in range(3)
            ],
            axis=-1,
        )
    else:
        work_col = src_col

    if mode == "Luminance" or ref_in.ndim == 2:
        lum = ensure_height(work_col, width, height)
        gx = ndimage.sobel(lum, axis=1, mode="nearest")
        gy = ndimage.sobel(lum, axis=0, mode="nearest")
        mag = np.hypot(gx, gy) * (0.25 * strength)
    else:
        mags = []
        for c in range(3):
            gx = ndimage.sobel(work_col[:, :, c], axis=1, mode="nearest")
            gy = ndimage.sobel(work_col[:, :, c], axis=0, mode="nearest")
            mags.append(np.hypot(gx, gy))
        if mode == "Color Distance":
            mag = np.sqrt(mags[0] ** 2 + mags[1] ** 2 + mags[2] ** 2) * (0.18 * strength)
        else:  # "Max RGB"
            mag = np.maximum(np.maximum(mags[0], mags[1]), mags[2]) * (0.25 * strength)

    if softness <= 1e-4:
        edge_mask = np.where(mag >= threshold, 1.0, 0.0).astype(np.float32)
    else:
        span = max(1e-4, softness)
        edge_mask = np.clip((mag - threshold) / span, 0.0, 1.0).astype(np.float32)

    if thickness > 1:
        k_size = thickness
        edge_mask = ndimage.grey_dilation(edge_mask, size=(k_size, k_size)).astype(np.float32)

    if invert:
        edge_mask = 1.0 - edge_mask

    ink_arr = np.array(ink_rgb, dtype=np.float32)[None, None, :] / 255.0
    bg_arr = np.array(bg_rgb, dtype=np.float32)[None, None, :] / 255.0

    if base_in is not None:
        bg_canvas = _resize_rgb_array(
            ensure_color(base_in, base_in.shape[1], base_in.shape[0]), width, height
        )
    elif composite:
        bg_canvas = src_col
    else:
        bg_canvas = np.broadcast_to(bg_arr, (height, width, 3)).copy()

    alpha = (edge_mask * opacity)[:, :, None]
    out_col = np.clip(bg_canvas * (1.0 - alpha) + ink_arr * alpha, 0.0, 1.0).astype(np.float32)
    return {"out": out_col, "mask": edge_mask}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="SobelOutline",
        category="Stylized",
        header_color=(64, 148, 112),
        inputs=(
            PortDef("in", "Input", "color"),
            PortDef("base", "Base Color", "color"),
            PortDef("ink_color", "Outline Color", "color"),
        ),
        outputs=(
            PortDef("out", "Out", "color"),
            PortDef("mask", "Outline Mask", "height"),
        ),
        params=(
            ParamDef(
                "mode",
                "Gradient Mode",
                "choice",
                "Max RGB",
                choices=("Luminance", "Max RGB", "Color Distance"),
            ),
            ParamDef("pre_blur", "Pre-Blur Radius", "float", 0.5, 0.0, 8.0, 0.1),
            ParamDef("strength", "Edge Strength", "float", 2.5, 0.1, 20.0, 0.1),
            ParamDef("threshold", "Threshold", "float", 0.12, 0.0, 0.95, 0.01),
            ParamDef("softness", "Edge Softness", "float", 0.15, 0.0, 1.0, 0.02),
            ParamDef("thickness", "Thickness", "int", 1, 1, 8, 1),
            ParamDef("invert", "Invert Mask", "bool", False),
            ParamDef("ink_color", "Outline Color", "color", (18, 20, 32)),
            ParamDef("bg_color", "BG Color", "color", (255, 255, 255)),
            ParamDef("composite", "Composite on Input", "bool", True),
            ParamDef("opacity", "Outline Opacity", "float", 1.0, 0.0, 1.0, 0.02),
        ),
        evaluator=eval_sobel_outline,
        edition="basic",
    )
