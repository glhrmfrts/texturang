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


def eval_bevel_relief(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    h = ensure_height(inputs.get("in"), width, height)
    azimuth = math.radians(float(params.get("azimuth", 135.0)))
    elevation = math.radians(float(params.get("elevation", 45.0)))
    strength = float(params.get("strength", 6.0))
    ambient = float(params.get("ambient", 0.25))
    output_normal = bool(params.get("normal_map", False))

    dx = -ndimage.sobel(h, axis=1, mode="wrap") * strength
    dy = -ndimage.sobel(h, axis=0, mode="wrap") * strength
    dz = np.ones_like(h)
    norm = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
    nx = dx / norm
    ny = dy / norm
    nz = dz / norm

    if output_normal:
        rgb = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)
        return {"out": np.clip(rgb, 0.0, 1.0).astype(np.float32)}

    lx = math.cos(azimuth) * math.cos(elevation)
    ly = math.sin(azimuth) * math.cos(elevation)
    lz = math.sin(elevation)

    shade = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    lit = np.clip(ambient + (1.0 - ambient) * shade, 0.0, 1.0)
    return {"out": lit.astype(np.float32)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="BevelRelief",
        category="Modifier",
        header_color=(158, 106, 52),
        inputs=(PortDef("in", "Height", "height"),),
        outputs=(PortDef("out", "Shaded", "height"),),
        params=(
            ParamDef("azimuth", "Light Angle", "float", 135.0, 0.0, 360.0, 5.0),
            ParamDef("elevation", "Light Pitch", "float", 42.0, 5.0, 85.0, 2.0),
            ParamDef("strength", "Bump Depth", "float", 5.0, 0.5, 20.0, 0.5),
            ParamDef("ambient", "Ambient", "float", 0.25, 0.0, 0.9, 0.05),
            ParamDef("normal_map", "Normal Map", "bool", False),
        ),
        evaluator=eval_bevel_relief,
        edition="basic",
    )
