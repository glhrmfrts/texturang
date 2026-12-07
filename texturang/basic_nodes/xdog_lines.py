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


def eval_xdog_lines(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    eXtended Difference of Gaussians (XDoG) coherent ink linework node:
    - Multi-scale Gaussian difference with soft hyperbolic tangent ramp for tapered pen strokes.
    - Optional hand-drawn FBM stroke wobble.
    - Can output standalone ink-on-paper or composite directly over the input / base color image.
    """
    src_in = inputs.get("in")
    base_in = inputs.get("base")

    if src_in is None and base_in is None:
        empty_col = np.zeros((height, width, 3), dtype=np.float32)
        empty_m = np.zeros((height, width), dtype=np.float32)
        return {"out": empty_col, "mask": empty_m, "lines": 1.0 - empty_m}

    ref_in = src_in if src_in is not None else base_in
    assert ref_in is not None
    src_col = _resize_rgb_array(ensure_color(ref_in, ref_in.shape[1], ref_in.shape[0]), width, height)
    lum = ensure_height(src_col, width, height)

    sigma = max(0.2, float(params.get("sigma", 1.2)))
    k_ratio = max(1.1, float(params.get("k_ratio", 1.6)))
    tau = max(0.5, min(1.0, float(params.get("tau", 0.98))))
    epsilon = float(params.get("epsilon", -0.01))
    phi = max(1.0, float(params.get("phi", 20.0)))
    wobble = max(0.0, float(params.get("wobble", 0.003)))
    composite = bool(params.get("composite", True))
    opacity = max(0.0, min(1.0, float(params.get("opacity", 0.90))))
    seed = int(params.get("seed", 42))

    ink_rgb = _resolve_input_or_param_rgb(inputs, "ink_color", params, "ink_color", (18, 20, 32))
    paper_rgb = _resolve_input_or_param_rgb(
        inputs, "paper_color", params, "paper_color", (245, 240, 230)
    )

    g1 = ndimage.gaussian_filter(lum, sigma=sigma, mode="nearest")
    g2 = ndimage.gaussian_filter(lum, sigma=sigma * k_ratio, mode="nearest")
    dog = g1 - tau * g2

    white_response = np.where(
        dog >= epsilon,
        1.0,
        1.0 + np.tanh(phi * (dog - epsilon)),
    ).astype(np.float32)
    ink_mask = np.clip(1.0 - white_response, 0.0, 1.0)

    if wobble > 1e-5:
        amp = wobble * min(width, height)
        dx = (periodic_fbm(width, height, base_freq=6, octaves=3, seed=seed) - 0.5) * 2.0 * amp
        dy = (
            periodic_fbm(width, height, base_freq=6, octaves=3, seed=seed + 313) - 0.5
        ) * 2.0 * amp
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        wx = np.clip(xx + dx, 0.0, float(width - 1))
        wy = np.clip(yy + dy, 0.0, float(height - 1))
        ink_mask = np.clip(
            ndimage.map_coordinates(ink_mask, [wy, wx], order=1, mode="nearest"),
            0.0,
            1.0,
        ).astype(np.float32)

    ink_arr = np.array(ink_rgb, dtype=np.float32)[None, None, :] / 255.0
    paper_arr = np.array(paper_rgb, dtype=np.float32)[None, None, :] / 255.0

    if base_in is not None:
        bg_canvas = _resize_rgb_array(
            ensure_color(base_in, base_in.shape[1], base_in.shape[0]), width, height
        )
    elif composite:
        bg_canvas = src_col
    else:
        bg_canvas = np.broadcast_to(paper_arr, (height, width, 3)).copy()

    alpha = (ink_mask * opacity)[:, :, None]
    out_col = np.clip(bg_canvas * (1.0 - alpha) + ink_arr * alpha, 0.0, 1.0).astype(np.float32)
    return {
        "out": out_col,
        "mask": ink_mask,
        "lines": (1.0 - ink_mask).astype(np.float32),
    }


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="XDoGLines",
        category="Stylized",
        header_color=(64, 148, 112),
        inputs=(
            PortDef("in", "Input", "color"),
            PortDef("base", "Base Color", "color"),
            PortDef("ink_color", "Ink Color", "color"),
        ),
        outputs=(
            PortDef("out", "Out", "color"),
            PortDef("mask", "Ink Mask", "height"),
            PortDef("lines", "Paper Mask", "height"),
        ),
        params=(
            ParamDef("sigma", "Line Scale (Sigma)", "float", 1.2, 0.3, 8.0, 0.1),
            ParamDef("k_ratio", "DoG Ratio (k)", "float", 1.6, 1.1, 4.0, 0.1),
            ParamDef("tau", "DoG Weight (Tau)", "float", 0.98, 0.80, 1.0, 0.005),
            ParamDef("epsilon", "Threshold (Epsilon)", "float", -0.01, -0.20, 0.20, 0.005),
            ParamDef("phi", "Ramp Sharpness (Phi)", "float", 20.0, 1.0, 100.0, 1.0),
            ParamDef("wobble", "Hand Wobble", "float", 0.003, 0.0, 0.03, 0.001),
            ParamDef("ink_color", "Ink Color", "color", (18, 20, 32)),
            ParamDef("paper_color", "Paper Color", "color", (245, 240, 230)),
            ParamDef("composite", "Composite on Input", "bool", True),
            ParamDef("opacity", "Ink Opacity", "float", 0.90, 0.0, 1.0, 0.02),
            ParamDef("seed", "Seed", "int", 42, 1, 9999, 1),
        ),
        evaluator=eval_xdog_lines,
        edition="basic",
    )
