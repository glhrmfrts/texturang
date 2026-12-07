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


def eval_brick_grid(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    cols = max(1, int(params.get("columns", 4)))
    rows = max(1, int(params.get("rows", 8)))
    row_offset = float(params.get("row_offset", 0.5))
    mortar = float(params.get("mortar", 0.08))
    bevel = float(params.get("bevel", 0.18))
    variation = float(params.get("variation", 0.25))
    seed = int(params.get("seed", 77))

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / float(width) * cols
    v = yy / float(height) * rows

    row_idx = np.floor(v).astype(np.int32)
    u_shifted = u + (row_idx % 2) * row_offset
    col_idx = np.floor(u_shifted).astype(np.int32) % cols
    row_mod = row_idx % rows

    fu = u_shifted - np.floor(u_shifted)
    fv = v - np.floor(v)

    # Distance from brick edge in [0, 0.5]
    aspect = (width / cols) / max(1.0, (height / rows))
    dx = np.minimum(fu, 1.0 - fu) * aspect
    dy = np.minimum(fv, 1.0 - fv)
    edge_dist = np.minimum(dx, dy)

    m_half = mortar * 0.25
    b_width = max(1e-4, bevel * 0.35)
    brick_mask = np.clip((edge_dist - m_half) / b_width, 0.0, 1.0)
    # Smoothstep bevel profile
    brick_profile = brick_mask * brick_mask * (3.0 - 2.0 * brick_mask)

    rng = np.random.default_rng(seed)
    cell_rand = rng.uniform(1.0 - variation, 1.0, size=(rows, cols)).astype(np.float32)
    tones = cell_rand[row_mod, col_idx]

    out = np.clip(brick_profile * tones, 0.0, 1.0)
    return {"out": out}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="BrickGrid",
        category="Generator",
        header_color=(56, 118, 178),
        inputs=(),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef("columns", "Columns", "int", 4, 1, 16, 1),
            ParamDef("rows", "Rows", "int", 8, 1, 32, 1),
            ParamDef("row_offset", "Row Shift", "float", 0.5, 0.0, 1.0, 0.05),
            ParamDef("mortar", "Mortar Gap", "float", 0.10, 0.0, 0.5, 0.01),
            ParamDef("bevel", "Edge Bevel", "float", 0.22, 0.02, 0.8, 0.02),
            ParamDef("variation", "Tone Variation", "float", 0.28, 0.0, 0.8, 0.02),
            ParamDef("seed", "Seed", "int", 77, 1, 9999, 1),
        ),
        evaluator=eval_brick_grid,
        edition="basic",
    )
