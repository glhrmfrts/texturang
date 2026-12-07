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


def eval_open_simplex_noise(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Evaluates 2D / 3D / 4D OpenSimplex noise with continuous gradient vectors:
    - Provides smooth organic noise without the square-lattice axis bias of Perlin noise.
    - Supports Z-slice stepping and 4th-dimension time parameter evolution.
    - Multi-octave FBM roughness support.
    """
    scale = float(params.get("scale", 0.01))
    octaves = max(1, min(8, int(params.get("octaves", 1))))
    persistence = float(params.get("persistence", 0.5))
    dimension = str(params.get("dimension", "4D (Z + Time)"))
    z_slice = float(params.get("z_slice", 0.5))
    time_speed = float(params.get("time_speed", 1.0))
    output_mode = str(params.get("output_mode", "Dual Slice RGB"))
    seed = int(params.get("seed", 1))

    # Graph animation time
    graph_time = float(params.get("_time", 0.0)) * time_speed

    # Evaluate grid
    xx, yy = np.meshgrid(np.arange(width) * scale, np.arange(height) * scale)

    # Optional input modulations
    if "offset_x" in inputs:
        xx += ensure_height(inputs["offset_x"], width, height)
    if "offset_y" in inputs:
        yy += ensure_height(inputs["offset_y"], width, height)
    if "z_slice" in inputs:
        z_slice += float(ensure_height(inputs["z_slice"], width, height).mean())

    def sample_noise(z_val: float, seed_val: int) -> np.ndarray:
        tot = np.zeros((height, width), dtype=np.float32)
        f = 1.0
        amp = 1.0
        amp_sum = 0.0
        for oct_i in range(octaves):
            s_seed = seed_val + oct_i * 1337
            if dimension == "2D":
                n = simplex_noise_2d(xx * f, yy * f, seed=s_seed)
            elif dimension == "3D (Z-Slice)":
                n = simplex_noise_3d(xx * f, yy * f, z_val * f + graph_time, seed=s_seed)
            else:  # 4D (Z + Time)
                n = simplex_noise_4d(xx * f, yy * f, z_val * f, graph_time * f, seed=s_seed)
            tot += n * amp
            amp_sum += amp
            f *= 2.0
            amp *= persistence
        if amp_sum > 0:
            tot /= amp_sum
        return np.clip(tot * 0.5 + 0.5, 0.0, 1.0)

    n_a = sample_noise(z_slice, seed)
    n_b = sample_noise(z_slice + 0.5, seed + 100)
    n_c = sample_noise(z_slice + 1.0, seed + 200)

    if output_mode == "Height":
        out_h = apply_xy_offset(n_a, width, height, params, inputs)
        out_col = ensure_color(out_h, width, height)
        return {"out": out_h, "color": out_col}
    elif output_mode == "RGB Vector":
        col = np.stack([n_a, n_b, n_c], axis=-1)
        col = apply_xy_offset(col, width, height, params, inputs)
        return {"out": col[:, :, 0], "color": col}
    else:  # Dual Slice RGB (sketch_2026_10_18 style)
        b_channel = np.full((height, width), 204.0 / 255.0, dtype=np.float32)
        col = np.stack([n_a, n_b, b_channel], axis=-1)
        col = apply_xy_offset(col, width, height, params, inputs)
        return {"out": col[:, :, 0], "color": col}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="OpenSimplexNoise",
        category="Generator",
        header_color=(56, 118, 178),
        inputs=(
            PortDef("offset_x", "X Offset", "height"),
            PortDef("offset_y", "Y Offset", "height"),
            PortDef("z_slice", "Z Slice", "height"),
        ),
        outputs=(
            PortDef("out", "Out", "height"),
            PortDef("color", "Color", "color"),
        ),
        params=(
            ParamDef("scale", "Noise Scale", "float", 0.01, 0.001, 0.10, 0.001),
            ParamDef("octaves", "Octaves", "int", 1, 1, 8, 1),
            ParamDef("persistence", "Roughness", "float", 0.5, 0.1, 0.95, 0.05),
            ParamDef(
                "dimension",
                "Dimensions",
                "choice",
                "4D (Z + Time)",
                choices=("2D", "3D (Z-Slice)", "4D (Z + Time)"),
            ),
            ParamDef("z_slice", "Z Offset", "float", 0.5, -10.0, 10.0, 0.05),
            ParamDef("time_speed", "Time Speed", "float", 1.0, 0.0, 5.0, 0.1),
            ParamDef(
                "output_mode",
                "Output Mode",
                "choice",
                "Dual Slice RGB",
                choices=("Height", "Dual Slice RGB", "RGB Vector"),
            ),
            ParamDef("offset_x", "X Offset", "float", 0.0, -1.0, 1.0, 0.01),
            ParamDef("offset_y", "Y Offset", "float", 0.0, -1.0, 1.0, 0.01),
            ParamDef("seed", "Seed", "int", 1, 1, 9999, 1),
        ),
        evaluator=eval_open_simplex_noise,
        edition="basic",
    )
