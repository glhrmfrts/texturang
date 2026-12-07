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


def eval_filter(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    src = inputs.get("in")
    if src is None:
        src = np.zeros((height, width), dtype=np.float32)

    mode = str(params.get("mode", "Gaussian Blur"))
    radius = float(params.get("radius", 3.0))
    amount = float(params.get("amount", 1.0))

    if mode == "Gaussian Blur":
        sigma = max(0.1, radius)
        if src.ndim == 2:
            out = ndimage.gaussian_filter(src, sigma=sigma, mode="wrap")
        else:
            out = np.stack(
                [ndimage.gaussian_filter(src[:, :, c], sigma=sigma, mode="wrap") for c in range(3)],
                axis=-1,
            )
        return {"out": np.clip(out, 0.0, 1.0).astype(np.float32)}

    elif mode == "Sharpen":
        sigma = max(0.5, radius)
        if src.ndim == 2:
            blurred = ndimage.gaussian_filter(src, sigma=sigma, mode="wrap")
        else:
            blurred = np.stack(
                [ndimage.gaussian_filter(src[:, :, c], sigma=sigma, mode="wrap") for c in range(3)],
                axis=-1,
            )
        out = np.clip(src + (src - blurred) * amount * 2.0, 0.0, 1.0)
        return {"out": out.astype(np.float32)}

    elif mode == "Edge Detect":
        h = ensure_height(src, width, height)
        gx = ndimage.sobel(h, axis=1, mode="wrap")
        gy = ndimage.sobel(h, axis=0, mode="wrap")
        mag = np.hypot(gx, gy) * amount
        return {"out": np.clip(mag, 0.0, 1.0).astype(np.float32)}

    else:  # Pillow Emboss / Detail filter
        pil_img = array_to_pil(src, width, height)
        filtered = pil_img.filter(ImageFilter.EMBOSS)
        blended = Image.blend(pil_img, filtered, min(1.0, max(0.0, amount)))
        return {"out": pil_to_color_array(blended)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="Filter",
        category="Modifier",
        header_color=(158, 106, 52),
        inputs=(PortDef("in", "Input", "height"),),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef(
                "mode",
                "Filter Mode",
                "choice",
                "Gaussian Blur",
                choices=("Gaussian Blur", "Sharpen", "Edge Detect", "Emboss"),
            ),
            ParamDef("radius", "Radius", "float", 2.5, 0.2, 16.0, 0.2),
            ParamDef("amount", "Amount", "float", 1.0, 0.0, 3.0, 0.05),
        ),
        evaluator=eval_filter,
        edition="basic",
    )
