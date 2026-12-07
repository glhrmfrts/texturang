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


def eval_cross_hatch(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Multi-threshold tonal hatching & cross-hatching node:
    - Aligns strokes to a fixed angle or blends with the local structure tensor contour direction.
    - Up to 4 shadow thresholds (primary hatch, perpendicular cross-hatch, secondary diagonal, deep ink fill).
    """
    src_in = inputs.get("in")
    base_in = inputs.get("base")

    if src_in is None and base_in is None:
        empty_col = np.zeros((height, width, 3), dtype=np.float32)
        empty_m = np.zeros((height, width), dtype=np.float32)
        return {"out": empty_col, "mask": empty_m}

    ref_in = src_in if src_in is not None else base_in
    assert ref_in is not None
    src_col = _resize_rgb_array(ensure_color(ref_in, ref_in.shape[1], ref_in.shape[0]), width, height)
    lum = ensure_height(src_col, width, height)

    density = max(4, int(params.get("density", 48)))
    base_angle_deg = float(params.get("angle", 45.0))
    flow_align = max(0.0, min(1.0, float(params.get("flow_align", 0.35))))
    levels = max(1, min(4, int(params.get("levels", 3))))
    threshold = max(0.05, min(0.98, float(params.get("threshold", 0.65))))
    line_width = max(0.05, min(0.90, float(params.get("line_width", 0.38))))
    wobble_amt = max(0.0, float(params.get("wobble", 0.25)))
    composite = bool(params.get("composite", True))
    opacity = max(0.0, min(1.0, float(params.get("opacity", 0.75))))
    seed = int(params.get("seed", 73))

    ink_rgb = _resolve_input_or_param_rgb(inputs, "ink_color", params, "ink_color", (22, 20, 32))
    paper_rgb = _resolve_input_or_param_rgb(
        inputs, "paper_color", params, "paper_color", (245, 240, 230)
    )

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / float(max(1, width))
    v = yy / float(max(1, height))

    base_rad = math.radians(base_angle_deg)
    if flow_align > 1e-4:
        smooth_l = ndimage.gaussian_filter(lum, sigma=2.0, mode="nearest")
        gx = ndimage.sobel(smooth_l, axis=1, mode="nearest")
        gy = ndimage.sobel(smooth_l, axis=0, mode="nearest")
        j_xx = ndimage.gaussian_filter(gx * gx, sigma=4.0, mode="nearest")
        j_xy = ndimage.gaussian_filter(gx * gy, sigma=4.0, mode="nearest")
        j_yy = ndimage.gaussian_filter(gy * gy, sigma=4.0, mode="nearest")
        flow_theta = 0.5 * np.arctan2(2.0 * j_xy, j_xx - j_yy) + (0.5 * math.pi)
        theta = (1.0 - flow_align) * base_rad + flow_align * flow_theta
    else:
        theta = np.full((height, width), base_rad, dtype=np.float32)

    wobble_a = (
        (periodic_fbm(width, height, base_freq=5, octaves=3, seed=seed) - 0.5)
        * wobble_amt
        * 0.04
    )
    wobble_b = (
        (periodic_fbm(width, height, base_freq=5, octaves=3, seed=seed + 199) - 0.5)
        * wobble_amt
        * 0.04
    )

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    coord1 = (u + wobble_a) * cos_t + (v + wobble_b) * sin_t
    coord2 = -(u + wobble_b) * sin_t + (v + wobble_a) * cos_t

    cut = math.cos(line_width * math.pi * 0.5)

    def _stroke_wave(coord: np.ndarray, freq_mult: float = 1.0) -> np.ndarray:
        wave = np.sin(coord * (density * freq_mult * math.tau))
        return np.clip((wave - cut) / max(1e-4, 1.0 - cut), 0.0, 1.0).astype(np.float32)

    # Layer 1: Primary hatching in mid-tones
    w1 = np.clip((threshold - lum) / max(1e-4, threshold * 0.35), 0.0, 1.0)
    hatch_mask = _stroke_wave(coord1, 1.0) * w1

    # Layer 2: Perpendicular cross-hatching in darker tones
    if levels >= 2:
        t2 = threshold * 0.72
        w2 = np.clip((t2 - lum) / max(1e-4, t2 * 0.35), 0.0, 1.0)
        hatch_mask = np.maximum(hatch_mask, _stroke_wave(coord2, 1.0) * w2)

    # Layer 3: Diagonal secondary hatching in deep shadows
    if levels >= 3:
        t3 = threshold * 0.45
        w3 = np.clip((t3 - lum) / max(1e-4, t3 * 0.35), 0.0, 1.0)
        coord3 = (coord1 + coord2) * 0.70710678
        hatch_mask = np.maximum(hatch_mask, _stroke_wave(coord3, 1.15) * w3)

    # Layer 4: Core shadow ink pooling
    if levels >= 4:
        t4 = threshold * 0.22
        w4 = np.clip((t4 - lum) / max(1e-4, t4 * 0.45), 0.0, 1.0)
        hatch_mask = np.maximum(hatch_mask, w4)

    hatch_mask = np.clip(hatch_mask, 0.0, 1.0).astype(np.float32)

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

    alpha = (hatch_mask * opacity)[:, :, None]
    out_col = np.clip(bg_canvas * (1.0 - alpha) + ink_arr * alpha, 0.0, 1.0).astype(np.float32)
    return {"out": out_col, "mask": hatch_mask}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="CrossHatch",
        category="Stylized",
        header_color=(64, 148, 112),
        inputs=(
            PortDef("in", "Input", "color"),
            PortDef("base", "Base Color", "color"),
            PortDef("ink_color", "Ink Color", "color"),
        ),
        outputs=(
            PortDef("out", "Out", "color"),
            PortDef("mask", "Hatch Mask", "height"),
        ),
        params=(
            ParamDef("density", "Stroke Density", "int", 48, 8, 160, 2),
            ParamDef("angle", "Primary Angle", "float", 45.0, 0.0, 180.0, 5.0),
            ParamDef("flow_align", "Contour Alignment", "float", 0.35, 0.0, 1.0, 0.05),
            ParamDef("levels", "Cross-Hatch Layers", "int", 3, 1, 4, 1),
            ParamDef("threshold", "Shadow Threshold", "float", 0.65, 0.10, 0.95, 0.02),
            ParamDef("line_width", "Stroke Width", "float", 0.38, 0.10, 0.85, 0.02),
            ParamDef("wobble", "Stroke Wobble", "float", 0.25, 0.0, 1.0, 0.05),
            ParamDef("ink_color", "Ink Color", "color", (22, 20, 32)),
            ParamDef("paper_color", "Paper Color", "color", (245, 240, 230)),
            ParamDef("composite", "Composite on Input", "bool", True),
            ParamDef("opacity", "Hatch Opacity", "float", 0.75, 0.0, 1.0, 0.02),
            ParamDef("seed", "Seed", "int", 73, 1, 9999, 1),
        ),
        evaluator=eval_cross_hatch,
        edition="basic",
    )
