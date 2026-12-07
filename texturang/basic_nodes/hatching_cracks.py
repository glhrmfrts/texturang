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


def eval_hatching_cracks(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Hand-drawn ink hatching & surface cracks node using Pillow + periodic wave masks
    (inspired by ref/scripts/TextureGenLib.py).
    """
    base_in = inputs.get("in")
    base_img = (
        array_to_pil(base_in, width, height)
        if base_in is not None
        else Image.new("RGB", (width, height), (110, 118, 148))
    )
    ink_color: RGB = tuple(params.get("ink_color", (18, 20, 32)))  # type: ignore
    hatch_freq = int(params.get("hatch_freq", 36))
    hatch_opacity = float(params.get("hatch_opacity", 0.35))
    crack_count = int(params.get("cracks", 10))
    seed = int(params.get("seed", 55))

    canvas = pil_to_color_array(base_img)
    lum = ensure_height(canvas, width, height)

    # Periodic diagonal hatching in shadow regions
    if hatch_opacity > 0.01:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        wobble = (periodic_fbm(width, height, base_freq=6, octaves=3, seed=seed) - 0.5) * 12.0
        phase1 = ((xx + yy + wobble) / float(width)) * (hatch_freq * math.tau)
        hatch1 = (np.sin(phase1) > 0.74).astype(np.float32)
        shadow_weight = np.clip(1.0 - lum * 1.35, 0.0, 1.0)
        mask = (hatch1 * shadow_weight * hatch_opacity)[:, :, None]
        ink_arr = np.array(ink_color, dtype=np.float32)[None, None, :] / 255.0
        canvas = canvas * (1.0 - mask) + ink_arr * mask

    pil_out = array_to_pil(canvas, width, height)
    if crack_count > 0:
        draw = ImageDraw.Draw(pil_out)
        rng = random.Random(seed)
        step_len = max(4.0, width / 42.0)
        for _ in range(crack_count):
            cx = rng.uniform(0, width)
            cy = rng.uniform(0, height)
            ang = rng.uniform(0, math.tau)
            pts = [(cx, cy)]
            for _ in range(rng.randint(4, 9)):
                ang += rng.uniform(-0.6, 0.6)
                cx += math.cos(ang) * step_len * rng.uniform(0.6, 1.3)
                cy += math.sin(ang) * step_len * rng.uniform(0.6, 1.3)
                pts.append((cx, cy))
            # Wrap across 3x3 torus offsets so cracks tile seamlessly
            for ox in (-width, 0, width):
                for oy in (-height, 0, height):
                    shifted = [(x + ox, y + oy) for (x, y) in pts]
                    draw.line(shifted, fill=ink_color, width=max(1, width // 256))

    return {"out": pil_to_color_array(pil_out)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="HatchingCracks",
        category="Stylized",
        header_color=(64, 148, 112),
        inputs=(PortDef("in", "Base", "color"),),
        outputs=(PortDef("out", "Stylized", "color"),),
        params=(
            ParamDef("ink_color", "Ink Color", "color", (18, 20, 32)),
            ParamDef("hatch_freq", "Hatch Density", "int", 36, 8, 96, 2),
            ParamDef("hatch_opacity", "Hatch Strength", "float", 0.35, 0.0, 1.0, 0.05),
            ParamDef("cracks", "Crack Count", "int", 10, 0, 40, 1),
            ParamDef("seed", "Seed", "int", 55, 1, 9999, 1),
        ),
        evaluator=eval_hatching_cracks,
        edition="basic",
    )
