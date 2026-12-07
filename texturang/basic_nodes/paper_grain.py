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


def eval_paper_grain(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Physical paper tooth, pigment granulation, capillary ink bleed, and warm paper tint pass.
    """
    src_in = inputs.get("in")
    grain_strength = max(0.0, min(1.0, float(params.get("grain_strength", 0.22))))
    fiber_scale = max(2, min(48, int(params.get("fiber_scale", 12))))
    ink_bleed = max(0.0, min(1.0, float(params.get("ink_bleed", 0.20))))
    vignette = max(0.0, min(1.0, float(params.get("vignette", 0.15))))
    tint_amount = max(0.0, min(1.0, float(params.get("tint_amount", 0.12))))
    seed = int(params.get("seed", 108))

    paper_rgb = _resolve_input_or_param_rgb(
        inputs, "paper_color", params, "paper_color", (246, 240, 228)
    )
    paper_arr = np.array(paper_rgb, dtype=np.float32)[None, None, :] / 255.0

    # Combine fine isotropic tooth with directional woven paper fibers
    fine_tooth = periodic_fbm(width, height, base_freq=fiber_scale * 2, octaves=4, seed=seed)
    fibers_h = periodic_grid_noise(width, height, fiber_scale, max(2, fiber_scale * 4), seed + 51)
    fibers_v = periodic_grid_noise(width, height, max(2, fiber_scale * 4), fiber_scale, seed + 97)
    grain = np.clip(0.50 * fine_tooth + 0.25 * fibers_h + 0.25 * fibers_v, 0.0, 1.0).astype(
        np.float32
    )

    if src_in is None:
        base_col = np.broadcast_to(paper_arr, (height, width, 3)).copy()
    else:
        base_col = _resize_rgb_array(
            ensure_color(src_in, src_in.shape[1], src_in.shape[0]), width, height
        )

    # Capillary ink bleed along paper fibers in dark areas
    if ink_bleed > 1e-4 and src_in is not None:
        darkness = np.clip(1.0 - ensure_height(base_col, width, height), 0.0, 1.0)
        bled_dark = ndimage.gaussian_filter(darkness * (0.6 + 0.8 * grain), sigma=1.6, mode="nearest")
        bleed_factor = np.clip((bled_dark - darkness) * ink_bleed * 1.8, 0.0, 1.0)[:, :, None]
        base_col = base_col * (1.0 - bleed_factor)

    # Optional ink_mask input modulated by paper valleys (dry-brush breakup)
    ink_mask_in = inputs.get("ink_mask")
    if ink_mask_in is not None:
        imask = _resize_mask_array(
            ensure_height(ink_mask_in, ink_mask_in.shape[1], ink_mask_in.shape[0]), width, height
        )
        tooth_mod = np.clip(imask * (1.0 - grain_strength * (1.0 - grain)), 0.0, 1.0)[:, :, None]
        base_col = base_col * (1.0 - tooth_mod * 0.85)

    # Warm paper tint blend
    if tint_amount > 1e-4:
        tinted = base_col * paper_arr
        base_col = base_col * (1.0 - tint_amount) + tinted * tint_amount

    # Apply surface relief shading from paper tooth
    if grain_strength > 1e-4:
        relief = (grain - 0.5) * grain_strength * 0.45
        base_col = np.clip(base_col + relief[:, :, None], 0.0, 1.0)

    # Subtle radial edge darkening
    if vignette > 1e-4:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = (xx / max(1.0, float(width - 1))) * 2.0 - 1.0
        ny = (yy / max(1.0, float(height - 1))) * 2.0 - 1.0
        r2 = np.clip((nx * nx + ny * ny) * 0.5, 0.0, 1.0)
        vig_mul = 1.0 - (r2 * r2) * vignette * 0.55
        base_col = base_col * vig_mul[:, :, None]

    out_col = np.clip(base_col, 0.0, 1.0).astype(np.float32)
    return {"out": out_col, "grain": grain}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="PaperGrain",
        category="Stylized",
        header_color=(64, 148, 112),
        inputs=(
            PortDef("in", "Input", "color"),
            PortDef("ink_mask", "Ink Mask", "height"),
            PortDef("paper_color", "Paper Tint", "color"),
        ),
        outputs=(
            PortDef("out", "Out", "color"),
            PortDef("grain", "Paper Height", "height"),
        ),
        params=(
            ParamDef("grain_strength", "Grain Strength", "float", 0.22, 0.0, 1.0, 0.02),
            ParamDef("fiber_scale", "Fiber Scale", "int", 12, 2, 48, 1),
            ParamDef("ink_bleed", "Ink Bleed", "float", 0.20, 0.0, 1.0, 0.02),
            ParamDef("vignette", "Edge Vignette", "float", 0.15, 0.0, 1.0, 0.02),
            ParamDef("paper_color", "Paper Tint", "color", (246, 240, 228)),
            ParamDef("tint_amount", "Tint Strength", "float", 0.12, 0.0, 1.0, 0.02),
            ParamDef("seed", "Seed", "int", 108, 1, 9999, 1),
        ),
        evaluator=eval_paper_grain,
        edition="basic",
    )
