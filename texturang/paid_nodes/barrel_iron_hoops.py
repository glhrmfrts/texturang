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


def eval_barrel_iron_hoops(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders 4 horizontal forged wrought-iron barrel hoops with ambient occlusion
    drop shadows, hammered steel specular sheen, and forged iron rivets centered on each stave.
    """
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (46, 33, 28))
    stone_base = _arr_to_mean_rgb(inputs.get("stone_base"), (113, 98, 86))
    stone_light = _arr_to_mean_rgb(inputs.get("stone_light"), (191, 154, 122))
    stone_shadow = _arr_to_mean_rgb(inputs.get("stone_shadow"), (61, 65, 65))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 18, 24))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (32, 35, 53))

    iron_base = _mix_rgb(ink, stone_shadow, 0.40)
    iron_light = _mix_rgb(stone_light, stone_base, 0.45)

    staves = max(1, int(params.get("staves", 8)))
    chime_margin = int(params.get("chime_margin", 16))
    chime_h = int(params.get("chime_height", 30))
    quarter_off = int(params.get("quarter_offset", 130))
    quarter_h = int(params.get("quarter_height", 32))
    rivet_r = int(params.get("rivet_radius", 5))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), (111, 76, 56))

    draw = ImageDraw.Draw(img)
    scale_x = 1.0 if width == 512 else (width / 512.0)
    scale_y = 1.0 if height == 512 else (height / 512.0)

    def _sy(v: float) -> int:
        return int(round(v * scale_y))

    hoops = [
        (_sy(chime_margin), _sy(chime_margin + chime_h)),
        (_sy(quarter_off), _sy(quarter_off + quarter_h)),
        (_sy(512 - quarter_off - quarter_h), _sy(512 - quarter_off)),
        (_sy(512 - chime_margin - chime_h), _sy(512 - chime_margin)),
    ]

    stave_w = width // staves
    w2 = max(1, int(round(2 * scale_y)))
    w3 = max(1, int(round(3 * scale_y)))
    sh_drop = max(1, int(round(7 * scale_y)))
    sh_line_off = max(1, int(round(2 * scale_y)))

    for y0, y1 in hoops:
        h_height = y1 - y0
        draw.rectangle([0, y1, width, y1 + sh_drop], fill=wood_dark)
        draw.line([(0, y1 + sh_line_off), (width, y1 + sh_line_off)], fill=ink_soft, width=w2)

        draw.rectangle([0, y0, width, y1], fill=iron_base)

        sheen_y = y0 + h_height // 3
        draw.line([(0, sheen_y), (width, sheen_y)], fill=iron_light, width=w2)
        draw.line([(0, y0 + 1), (width, y0 + 1)], fill=iron_light, width=w2)
        draw.line([(0, y1 - 1), (width, y1 - 1)], fill=ink, width=w2)

        draw.line([(0, y0), (width, y0)], fill=ink, width=w3)
        draw.line([(0, y1), (width, y1)], fill=ink, width=w3)

        for s in range(staves):
            rx = s * stave_w + stave_w // 2
            ry = (y0 + y1) // 2
            _draw_iron_rivet(draw, rx, ry, rivet_r, iron_base, iron_light, ink, scale=scale_x)

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="BarrelIronHoops",
        category="Stylized",
        header_color=(96, 106, 134),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("wood_dark", "Drop Shadow", "color"),
            PortDef("stone_base", "Stone Base", "color"),
            PortDef("stone_light", "Stone Light", "color"),
            PortDef("stone_shadow", "Stone Shadow", "color"),
            PortDef("ink", "Ink Outline", "color"),
            PortDef("ink_soft", "Soft Shadow", "color"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef("staves", "Rivet Columns", "int", 8, 2, 16, 1),
            ParamDef("chime_margin", "Chime Margin", "int", 16, 2, 80, 2),
            ParamDef("chime_height", "Chime Band H", "int", 30, 8, 80, 2),
            ParamDef("quarter_offset", "Quarter Offset", "int", 130, 40, 220, 2),
            ParamDef("quarter_height", "Quarter Band H", "int", 32, 8, 80, 2),
            ParamDef("rivet_radius", "Rivet Radius", "int", 5, 2, 12, 1),
        ),
        evaluator=eval_barrel_iron_hoops,
        edition="paid",
    )
