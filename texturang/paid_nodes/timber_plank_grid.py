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


def eval_timber_plank_grid(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders horizontal beveled timber planks with alternating tone shift,
    crevice cross-hatching, wood surface cracks, and hand-inked wobbly seams
    (matching ChurchPewWood planks in ref/scripts/GenerateChurchTextures.py).
    """
    wood_base = _arr_to_mean_rgb(inputs.get("wood_base"), (111, 76, 56))
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (146, 94, 48))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (46, 33, 28))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 18, 24))

    planks = max(1, int(params.get("planks", 4)))
    cols = max(1, int(params.get("columns", 1)))
    alt_shift = float(params.get("alt_shift", 0.22))
    mortar_width = max(1, int(params.get("mortar_width", 5)))
    chip_corners = bool(params.get("chip_corners", False))
    seed = int(params.get("seed", 1111))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), wood_base)

    draw = ImageDraw.Draw(img)
    rng = random.Random(seed)
    scale = 1.0 if width == 512 else (width / 512.0)

    ph = height // planks
    cw = width // cols
    for p in range(planks):
        y0 = p * ph
        y1 = (p + 1) * ph
        for c in range(cols):
            x0 = c * cw
            x1 = (c + 1) * cw
            plank_col = _mix_rgb(wood_base, wood_light, ((p + c) % 2) * alt_shift)
            draw_stone_block(
                draw,
                (x0, y0, x1, y1),
                fill_color=plank_col,
                bevel_light=wood_light,
                bevel_shadow=wood_dark,
                ink_color=ink,
                ink_soft=wood_dark,
                rng=rng,
                mortar_width=mortar_width,
                chip_corners=chip_corners,
                scale=scale,
            )

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="TimberPlankGrid",
        category="Stylized",
        header_color=(148, 92, 54),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("wood_base", "Wood Base", "color"),
            PortDef("wood_light", "Wood Light", "color"),
            PortDef("wood_dark", "Wood Dark", "color"),
            PortDef("ink", "Ink Outline", "color"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef("planks", "Plank Rows", "int", 4, 1, 16, 1),
            ParamDef("columns", "Columns", "int", 1, 1, 8, 1),
            ParamDef("alt_shift", "Alt Tone Shift", "float", 0.22, 0.0, 0.8, 0.02),
            ParamDef("mortar_width", "Seam Width", "int", 5, 1, 12, 1),
            ParamDef("chip_corners", "Chip Corners", "bool", False),
            ParamDef("seed", "Seed", "int", 1111, 1, 9999, 1),
        ),
        evaluator=eval_timber_plank_grid,
        edition="paid",
    )
