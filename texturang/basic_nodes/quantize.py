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


def eval_quantize(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Quantizes an image or heightmap into discrete tonal bands or palette colors:
    - 'Luminance': Steps luminance into `levels` bands while preserving RGB hue/chrominance.
    - 'RGB Channels': Independently posterizes R, G, and B channels into `levels` steps.
    - 'Adaptive Colors': Median-cut / octree color quantization via Pillow Image.quantize.
    - 'Project Palette': Maps each pixel to the nearest color in the selected ProjectPalette.
    Supports hard or soft (cel-shaded) band transitions and ordered 4x4 Bayer dithering.
    """
    src_in = inputs.get("in")
    if src_in is None:
        empty_col = np.zeros((height, width, 3), dtype=np.float32)
        empty_h = np.zeros((height, width), dtype=np.float32)
        return {"out": empty_col, "height": empty_h}

    col = _resize_rgb_array(
        ensure_color(src_in, src_in.shape[1], src_in.shape[0]), width, height
    )

    mode = str(params.get("mode", "Luminance"))
    levels = max(2, min(64, int(params.get("levels", 4))))
    softness = max(0.0, min(1.0, float(params.get("softness", 0.0))))
    dither = max(0.0, min(1.0, float(params.get("dither", 0.0))))
    mix_amt = max(0.0, min(1.0, float(params.get("mix", 1.0))))

    if dither > 1e-4:
        yy, xx = np.mgrid[0:height, 0:width]
        bayer = _BAYER_4X4[yy % 4, xx % 4] * (dither / max(1.0, float(levels - 1)))
    else:
        bayer = None

    if mode == "RGB Channels":
        work = np.clip(col + bayer[:, :, None], 0.0, 1.0) if bayer is not None else col
        quantized = _quantize_scalar_array(work, levels, softness)
    elif mode == "Adaptive Colors":
        work = np.clip(col + bayer[:, :, None], 0.0, 1.0) if bayer is not None else col
        pil_in = array_to_pil(work, width, height).convert("RGB")
        pil_q = pil_in.quantize(
            colors=max(2, min(256, levels)),
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.FLOYDSTEINBERG if dither > 0.5 else Image.Dither.NONE,
        ).convert("RGB")
        quantized = pil_to_color_array(pil_q)
    elif mode == "Project Palette":
        from texturang.nodes import build_default_palettes

        palettes = params.get("_palettes") or build_default_palettes()
        pal_id = str(params.get("palette_id", "pal_palette_amber"))
        target_pal = next(
            (p for p in palettes if p.id == pal_id or p.name.lower() == pal_id.lower()),
            palettes[0] if palettes else None,
        )
        if target_pal and target_pal.colors:
            pal_arr = (
                np.array([c.color for c in target_pal.colors], dtype=np.float32) / 255.0
            )
        else:
            pal_arr = np.array(
                [[0.13, 0.13, 0.12], [0.49, 0.35, 0.13], [0.86, 0.52, 0.12], [1.0, 0.65, 0.22]],
                dtype=np.float32,
            )
        work = np.clip(col + (bayer[:, :, None] if bayer is not None else 0.0), 0.0, 1.0)
        # Compute squared Euclidean distance in RGB space to each palette color: (H, W, K)
        diff = work[:, :, None, :] - pal_arr[None, None, :, :]
        dist_sq = np.sum(diff * diff, axis=-1)
        nearest_idx = np.argmin(dist_sq, axis=-1)
        quantized = pal_arr[nearest_idx]
    else:  # "Luminance"
        lum = ensure_height(col, width, height)
        lum_work = np.clip(lum + bayer, 0.0, 1.0) if bayer is not None else lum
        q_lum = _quantize_scalar_array(lum_work, levels, softness)
        if src_in.ndim == 2:
            quantized = ensure_color(q_lum, width, height)
        else:
            ratio = q_lum / np.maximum(1e-4, lum)
            quantized = np.clip(col * ratio[:, :, None], 0.0, 1.0)

    mask_in = inputs.get("mask")
    if mask_in is not None:
        m = _resize_mask_array(
            ensure_height(mask_in, mask_in.shape[1], mask_in.shape[0]), width, height
        )
        eff_mix = (m * mix_amt)[:, :, None]
    else:
        eff_mix = mix_amt

    out_col = np.clip(col * (1.0 - eff_mix) + quantized * eff_mix, 0.0, 1.0).astype(
        np.float32
    )
    out_h = ensure_height(out_col, width, height)
    return {"out": out_col, "height": out_h}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="Quantize",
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
            ParamDef(
                "mode",
                "Mode",
                "choice",
                "Luminance",
                choices=("Luminance", "RGB Channels", "Adaptive Colors", "Project Palette"),
            ),
            ParamDef("levels", "Levels", "int", 4, 2, 32, 1),
            ParamDef("softness", "Band Softness", "float", 0.0, 0.0, 1.0, 0.02),
            ParamDef("dither", "Ordered Dither", "float", 0.0, 0.0, 1.0, 0.02),
            ParamDef("palette_id", "Palette", "palette_ref", "pal_palette_amber"),
            ParamDef("mix", "Mix", "float", 1.0, 0.0, 1.0, 0.02),
        ),
        evaluator=eval_quantize,
        edition="basic",
    )
