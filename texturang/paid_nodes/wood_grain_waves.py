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


def eval_wood_grain_waves(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders flowing hand-drawn sinusoidal wood grain curves across horizontal
    timber planks, alternating between wood_dark and wood_light.
    """
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (146, 94, 48))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (46, 33, 28))

    planks = max(1, int(params.get("planks", 4)))
    lines_per_plank = max(1, int(params.get("lines_per_plank", 7)))
    amplitude = float(params.get("amplitude", 4.5))
    freq = float(params.get("frequency", 0.025))
    line_width = max(1, int(params.get("line_width", 2)))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), (111, 76, 56))

    draw = ImageDraw.Draw(img)
    scale_x = 1.0 if width == 512 else (width / 512.0)
    scale_y = 1.0 if height == 512 else (height / 512.0)

    ph = height // planks
    pad_y = 14.0 * scale_y
    step_x = max(2, int(round(16 * scale_x)))
    lw = max(1, int(round(line_width * scale_x)))
    denom = max(1.0, float(lines_per_plank - 1))

    for p in range(planks):
        y0 = p * ph
        for g in range(lines_per_plank):
            gy = y0 + pad_y + g * ((ph - 2.0 * pad_y) / denom) if lines_per_plank > 1 else y0 + ph * 0.5
            pts: List[Tuple[float, float]] = []
            for x in range(0, width + step_x, step_x):
                orig_x = x / scale_x
                wave = math.sin(orig_x * freq + p * 1.7 + g * 0.6) * (amplitude * scale_y)
                pts.append((float(x), gy + wave))
            grain_col = wood_dark if g % 2 == 0 else wood_light
            draw.line(pts, fill=grain_col, width=lw, joint="curve")

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="WoodGrainWaves",
        category="Stylized",
        header_color=(148, 92, 54),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("wood_light", "Wood Light", "color"),
            PortDef("wood_dark", "Wood Dark", "color"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef("planks", "Plank Rows", "int", 4, 1, 16, 1),
            ParamDef("lines_per_plank", "Grain Lines", "int", 7, 1, 16, 1),
            ParamDef("amplitude", "Wave Amplitude", "float", 4.5, 0.0, 16.0, 0.5),
            ParamDef("frequency", "Wave Freq", "float", 0.025, 0.005, 0.08, 0.005),
            ParamDef("line_width", "Line Width", "int", 2, 1, 6, 1),
        ),
        evaluator=eval_wood_grain_waves,
        edition="paid",
    )
