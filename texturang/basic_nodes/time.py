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


def eval_time(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Generates a constant 1D field driven by the texture graph's current timeline
    position (`_time`, in seconds, injected by evaluate_graph).
    """
    t = float(params.get("_time", 0.0))
    mode = str(params.get("mode", "Sawtooth"))
    period = max(1e-3, float(params.get("period", 1.0)))
    speed = float(params.get("speed", 1.0))
    phase = float(params.get("phase", 0.0))
    amplitude = float(params.get("amplitude", 1.0))
    offset = float(params.get("offset", 0.0))

    p = (t * speed) / period + phase  # normalized cycles
    frac = p - math.floor(p)
    if mode == "Linear":
        v = (t * speed) / period + phase
    elif mode == "Sine":
        v = 0.5 + 0.5 * math.sin(p * math.tau)
    elif mode == "Triangle":
        v = 1.0 - abs(frac * 2.0 - 1.0)
    elif mode == "Square":
        v = 1.0 if frac < 0.5 else 0.0
    else:  # Sawtooth
        v = frac

    val = v * amplitude + offset
    return {"out": np.full((height, width), val, dtype=np.float32)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="Time",
        category="Generator",
        header_color=(196, 84, 120),
        inputs=(),
        outputs=(PortDef("out", "Value", "height"),),
        params=(
            ParamDef(
                "mode",
                "Waveform",
                "choice",
                "Sawtooth",
                choices=("Sawtooth", "Sine", "Triangle", "Square", "Linear"),
            ),
            ParamDef("period", "Period (s)", "float", 1.0, 0.05, 30.0, 0.05),
            ParamDef("speed", "Speed", "float", 1.0, -4.0, 4.0, 0.05),
            ParamDef("phase", "Phase", "float", 0.0, 0.0, 1.0, 0.01),
            ParamDef("amplitude", "Amplitude", "float", 1.0, -2.0, 2.0, 0.01),
            ParamDef("offset", "Offset", "float", 0.0, -1.0, 1.0, 0.01),
        ),
        evaluator=eval_time,
        edition="basic",
    )
