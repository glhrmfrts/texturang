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


def eval_simplex_plateau(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders stylized pastel topographic plateaus and contour islands
    inspired by ref/opensimplexnoise/sketch_2026_10_18:
    - Dual 4D OpenSimplex noise fields modulating R and G channels with fixed base tint.
    - Hard threshold step cut mapping values below threshold to an ivory/pastel plateau.
    - Optional crisp contour ink boundaries between plateaus and undulating gradient valleys.
    - Fully animatable over timeline via _time.
    """
    scale = float(params.get("noise_scale", 0.005))
    delta = float(params.get("delta", 0.5))
    threshold = float(params.get("threshold", 0.50))
    plateau_color: RGB = tuple(params.get("plateau_color", (255, 255, 204)))  # type: ignore
    base_tint: RGB = tuple(params.get("base_tint", (204, 204, 204)))  # type: ignore
    time_speed = float(params.get("time_speed", 1.0))
    contour_lines = bool(params.get("contour_lines", False))
    contour_color: RGB = tuple(params.get("contour_color", (38, 34, 48)))  # type: ignore
    contour_width = max(1, min(4, int(params.get("contour_width", 1))))
    seed = int(params.get("seed", 1))

    graph_time = float(params.get("_time", 0.0)) * time_speed

    # Check input sockets or generate dual 4D simplex noise
    in_a = inputs.get("in_a")
    in_b = inputs.get("in_b")

    if in_a is not None:
        nR_norm = ensure_height(in_a, width, height)
    else:
        xx, yy = np.meshgrid(np.arange(width) * scale, np.arange(height) * scale)
        nR = simplex_noise_4d(xx, yy, delta * 1.0, graph_time, seed=seed)
        nR_norm = np.clip(nR * 0.5 + 0.5, 0.0, 1.0)

    if in_b is not None:
        nG_norm = ensure_height(in_b, width, height)
    else:
        xx, yy = np.meshgrid(np.arange(width) * scale, np.arange(height) * scale)
        nG = simplex_noise_4d(xx, yy, delta * 2.0, graph_time, seed=seed)
        nG_norm = np.clip(nG * 0.5 + 0.5, 0.0, 1.0)

    # Base tint RGB
    tint_b = float(base_tint[2]) / 255.0
    plat_arr = np.array(plateau_color, dtype=np.float32) / 255.0
    cut_mode = str(params.get("cut_mode", "Per-Channel Pastel"))

    if cut_mode == "Per-Channel Pastel":
        r_out = np.where(nR_norm < threshold, plat_arr[0], nR_norm)
        g_out = np.where(nG_norm < threshold, plat_arr[1], nG_norm)
        out = np.stack([r_out, g_out, np.full((height, width), tint_b, dtype=np.float32)], axis=-1)
        is_plateau = (nR_norm < threshold) & (nG_norm < threshold)
    else:  # Unified Plateau
        col = np.stack([nR_norm, nG_norm, np.full((height, width), tint_b, dtype=np.float32)], axis=-1)
        is_plateau = (col[:, :, 0] < threshold) | (col[:, :, 1] < threshold)
        out = np.where(is_plateau[:, :, None], plat_arr[None, None, :], col)

    # Optional contour ink lines along the plateau boundary
    if contour_lines:
        edge = ndimage.binary_dilation(is_plateau, iterations=contour_width) ^ is_plateau
        c_arr = np.array(contour_color, dtype=np.float32) / 255.0
        out = np.where(edge[:, :, None], c_arr[None, None, :], out)

    # Optional modulation mask
    mask_in = inputs.get("mask")
    if mask_in is not None:
        m = ensure_height(mask_in, width, height)[:, :, None]
        out = plat_arr[None, None, :] * (1.0 - m) + out * m

    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    plateau_mask = np.where(is_plateau, 1.0, 0.0).astype(np.float32)
    return {"out": out, "mask": plateau_mask}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="SimplexPlateau",
        category="Stylized",
        header_color=(138, 72, 164),
        inputs=(
            PortDef("in_a", "Noise A (Red)", "height"),
            PortDef("in_b", "Noise B (Green)", "height"),
            PortDef("mask", "Modulate Mask", "height"),
        ),
        outputs=(
            PortDef("out", "Out", "color"),
            PortDef("mask", "Plateau Mask", "height"),
        ),
        params=(
            ParamDef(
                "cut_mode",
                "Cut Mode",
                "choice",
                "Per-Channel Pastel",
                choices=("Per-Channel Pastel", "Unified Plateau"),
            ),
            ParamDef("noise_scale", "Noise Scale", "float", 0.005, 0.001, 0.05, 0.001),
            ParamDef("delta", "Channel Delta", "float", 0.5, 0.05, 2.0, 0.05),
            ParamDef("threshold", "Threshold Cut", "float", 0.50, 0.05, 0.95, 0.02),
            ParamDef("plateau_color", "Plateau Color", "color", (255, 255, 204)),
            ParamDef("base_tint", "Base Tint", "color", (204, 204, 204)),
            ParamDef("time_speed", "Time Speed", "float", 1.0, 0.0, 5.0, 0.1),
            ParamDef("contour_lines", "Contour Lines", "bool", False),
            ParamDef("contour_color", "Contour Color", "color", (38, 34, 48)),
            ParamDef("contour_width", "Contour Width", "int", 1, 1, 4, 1),
            ParamDef("seed", "Seed", "int", 1, 1, 9999, 1),
        ),
        evaluator=eval_simplex_plateau,
        edition="basic",
    )
