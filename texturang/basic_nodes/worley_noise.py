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


def eval_worley_noise(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    cells_x = int(params.get("cells_x", 6))
    cells_y = int(params.get("cells_y", 6))
    jitter = float(params.get("jitter", 0.8))
    mode = str(params.get("mode", "F1 (Cells)"))
    invert = bool(params.get("invert", False))
    seed = int(params.get("seed", 101))

    d1, d2, edge, tone = periodic_worley(width, height, cells_x, cells_y, jitter, seed)
    if mode == "F2 (Lobes)":
        out = d2
    elif mode == "F2-F1 (Borders)":
        out = edge
    elif mode == "Cell ID":
        out = tone
    else:
        out = d1

    if invert:
        out = 1.0 - out
    out = apply_xy_offset(out, width, height, params, inputs)
    return {"out": out}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="WorleyNoise",
        category="Generator",
        header_color=(56, 118, 178),
        inputs=(
            PortDef("offset_x", "X Offset", "height"),
            PortDef("offset_y", "Y Offset", "height"),
        ),
        outputs=(PortDef("out", "Out", "height"),),
        params=(
            ParamDef("cells_x", "Cells X", "int", 6, 2, 24, 1),
            ParamDef("cells_y", "Cells Y", "int", 6, 2, 24, 1),
            ParamDef("jitter", "Jitter", "float", 0.8, 0.0, 1.0, 0.05),
            ParamDef(
                "mode",
                "Distance Mode",
                "choice",
                "F1 (Cells)",
                choices=("F1 (Cells)", "F2 (Lobes)", "F2-F1 (Borders)", "Cell ID"),
            ),
            ParamDef("invert", "Invert", "bool", False),
            ParamDef("offset_x", "X Offset", "float", 0.0, -1.0, 1.0, 0.01),
            ParamDef("offset_y", "Y Offset", "float", 0.0, -1.0, 1.0, 0.01),
            ParamDef("seed", "Seed", "int", 101, 1, 9999, 1),
        ),
        evaluator=eval_worley_noise,
        edition="basic",
    )
