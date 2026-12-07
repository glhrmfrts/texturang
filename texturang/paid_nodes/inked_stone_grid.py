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


def eval_inked_stone_grid(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders a grid of hand-inked stone blocks with bevel highlights/shadows,
    crevice cross-hatching, surface cracks, and wobbly mortar contours.
    """
    stone_base = _arr_to_mean_rgb(inputs.get("stone_base"), (113, 98, 86))
    stone_light = _arr_to_mean_rgb(inputs.get("stone_light"), (191, 154, 122))
    stone_shadow = _arr_to_mean_rgb(inputs.get("stone_shadow"), (61, 65, 65))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 18, 24))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (32, 35, 53))

    cols = max(1, int(params.get("columns", 4)))
    rows = max(1, int(params.get("rows", 8)))
    row_shift = float(params.get("row_shift", params.get("row_offset", 0.0)))
    mortar_width = max(1, int(params.get("mortar_width", 4)))
    tone_min = float(params.get("tone_min", 0.30))
    tone_max = float(params.get("tone_max", 0.70))
    chip_corners = bool(params.get("chip_corners", False))
    seed = int(params.get("seed", 202))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), stone_base)

    draw = ImageDraw.Draw(img)
    rng = random.Random(seed)
    scale = 1.0 if (width == 512 and height == 1024) else (width / 512.0)

    shift_norm = row_shift % 1.0
    col_w = width / cols
    row_h = height / rows
    min_span = max(2, int(round(8 * scale)))

    for r in range(rows):
        y0 = int(round(r * row_h))
        y1 = int(round((r + 1) * row_h))
        shift = int(round(((r % 2) * shift_norm) * col_w))
        if shift < min_span or (col_w - shift) < min_span:
            shift = 0

        c_start, c_end = (-1, cols + 1) if shift > 0 else (0, cols)
        for c in range(c_start, c_end):
            x0 = int(round(c * col_w + shift))
            x1 = int(round((c + 1) * col_w + shift))
            cx0 = max(0, x0)
            cx1 = min(width, x1)
            if cx1 - cx0 < min_span:
                continue

            sub_col = _mix_rgb(stone_shadow, stone_base, rng.uniform(tone_min, tone_max))
            draw_stone_block(
                draw,
                (cx0, y0, cx1, y1),
                fill_color=sub_col,
                bevel_light=stone_light,
                bevel_shadow=stone_shadow,
                ink_color=ink,
                ink_soft=ink_soft,
                rng=rng,
                mortar_width=mortar_width,
                chip_corners=chip_corners,
                scale=scale,
            )

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="InkedStoneGrid",
        category="Stylized",
        header_color=(72, 152, 118),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("stone_base", "Stone Base", "color"),
            PortDef("stone_light", "Bevel Light", "color"),
            PortDef("stone_shadow", "Bevel Shadow", "color"),
            PortDef("ink", "Ink", "color"),
            PortDef("ink_soft", "Ink Soft", "color"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef("columns", "Columns", "int", 4, 1, 16, 1),
            ParamDef("rows", "Rows", "int", 8, 1, 32, 1),
            ParamDef("row_shift", "Row Shift", "float", 0.0, 0.0, 1.0, 0.05),
            ParamDef("mortar_width", "Mortar Width", "int", 4, 1, 12, 1),
            ParamDef("tone_min", "Tone Min", "float", 0.30, 0.0, 1.0, 0.05),
            ParamDef("tone_max", "Tone Max", "float", 0.70, 0.0, 1.0, 0.05),
            ParamDef("chip_corners", "Chip Corners", "bool", False),
            ParamDef("seed", "Seed", "int", 202, 1, 9999, 1),
        ),
        evaluator=eval_inked_stone_grid,
        edition="paid",
    )
