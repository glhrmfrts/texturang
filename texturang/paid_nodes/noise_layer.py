from __future__ import annotations

import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from texturang.model import (
    ParamDef,
    PortDef,
    Project,
    ProjectPalette,
    RGB,
    TextureGraph,
)
from texturang.nodes import (
    NodeTypeSpec,
    apply_xy_offset,
    array_to_pil,
    create_node,
    pil_to_color_array,
)
from texturang.paid_nodes._common import (
    _arr_to_mean_rgb,
    _clamp_byte,
    _draw_iron_rivet,
    _luminance,
    _mix_rgb,
    _rgb_to_arr,
    _saturation,
    _scale_rgb,
    catmull_rom,
    compute_theme_palette_roles,
    draw_cross_hatching,
    draw_stone_block,
    draw_stone_crack,
    draw_wobbly_line,
    get_brain_contour,
    get_stomach_contour,
    resolve_theme_palette_roles,
    tileable_fbm,
    tileable_value_noise,
)


def eval_noise_layer(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Generates a dual-band bicubic tileable FBM color noise layer matching
    TextureGenLib.make_noise_layer(width, height, base_color, variance, seed).
    """
    fallback_c: RGB = tuple(params.get("color", (98, 108, 152)))  # type: ignore
    base_color = _arr_to_mean_rgb(inputs.get("base_color"), fallback_c)
    variance = float(params.get("variance", 0.10))
    seed = int(params.get("seed", 202))

    n1 = tileable_fbm(width, height, max(8, width // 8), octaves=4, seed=seed)
    n2 = tileable_fbm(width, height, max(4, width // 32), octaves=3, seed=seed + 77)
    combined = (n1 * 0.7 + n2 * 0.3 - 0.5) * 2.0 * variance

    arr = np.zeros((height, width, 3), dtype=np.uint8)
    for ch in range(3):
        arr[:, :, ch] = np.clip(base_color[ch] + combined * 255.0, 0, 255).astype(np.uint8)
    out = arr.astype(np.float32) / 255.0
    out = apply_xy_offset(out, width, height, params, inputs)
    return {"out": out}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="NoiseLayer",
        category="Generator",
        header_color=(64, 128, 188),
        inputs=(
            PortDef("base_color", "Base Color", "color"),
            PortDef("offset_x", "X Offset", "height"),
            PortDef("offset_y", "Y Offset", "height"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef("color", "Fallback Color", "color", (113, 98, 86)),
            ParamDef("variance", "Variance", "float", 0.10, 0.0, 0.40, 0.01),
            ParamDef("offset_x", "X Offset", "float", 0.0, -1.0, 1.0, 0.01),
            ParamDef("offset_y", "Y Offset", "float", 0.0, -1.0, 1.0, 0.01),
            ParamDef("seed", "Seed", "int", 202, 1, 9999, 1),
        ),
        evaluator=eval_noise_layer,
        edition="paid",
    )
