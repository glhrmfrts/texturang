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


def eval_barrel_bunghole(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders the carved bunghole, wooden bung plug, bevel highlight arc, and
    central forged iron rivet on a barrel lid.
    """
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (146, 94, 48))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (46, 33, 28))
    stone_base = _arr_to_mean_rgb(inputs.get("stone_base"), (113, 98, 86))
    stone_light = _arr_to_mean_rgb(inputs.get("stone_light"), (191, 154, 122))
    stone_shadow = _arr_to_mean_rgb(inputs.get("stone_shadow"), (61, 65, 65))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 18, 24))

    iron_base = _mix_rgb(ink, stone_shadow, 0.40)
    iron_light = _mix_rgb(stone_light, stone_base, 0.45)

    offset_x = int(params.get("offset_x", -40))
    offset_y = int(params.get("offset_y", -25))
    bung_r = int(params.get("bung_radius", 22))
    rivet_r = int(params.get("rivet_radius", 5))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), (111, 76, 56))

    draw = ImageDraw.Draw(img)
    scale = 1.0 if (width == 512 and height == 512) else (min(width, height) / 512.0)

    cx, cy = width // 2, height // 2
    bx = cx + int(round(offset_x * scale))
    by = cy + int(round(offset_y * scale))
    br = max(2, int(round(bung_r * scale)))
    pad2 = max(1, int(round(2 * scale)))
    pad3 = max(1, int(round(3 * scale)))
    w3 = max(1, int(round(3 * scale)))
    w2 = max(1, int(round(2 * scale)))

    draw.ellipse([bx - br - pad2, by - br - pad2, bx + br + pad2, by + br + pad2], fill=ink)
    draw.ellipse([bx - br, by - br, bx + br, by + br], fill=wood_dark, outline=ink, width=w3)
    draw.arc([bx - br + pad3, by - br + pad3, bx + br - pad3, by + br - pad3], start=140, end=320, fill=wood_light, width=w2)
    _draw_iron_rivet(draw, bx, by, rivet_r, iron_base, iron_light, ink, scale=scale)

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="BarrelBunghole",
        category="Stylized",
        header_color=(96, 106, 134),
        inputs=(
            PortDef("bg", "Barrel Head BG", "color"),
            PortDef("wood_light", "Wood Light", "color"),
            PortDef("wood_dark", "Bung Fill", "color"),
            PortDef("stone_base", "Stone Base", "color"),
            PortDef("stone_light", "Stone Light", "color"),
            PortDef("stone_shadow", "Stone Shadow", "color"),
            PortDef("ink", "Ink Outline", "color"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef("offset_x", "Offset X", "int", -40, -140, 140, 2),
            ParamDef("offset_y", "Offset Y", "int", -25, -140, 140, 2),
            ParamDef("bung_radius", "Bung Radius", "int", 22, 6, 64, 1),
            ParamDef("rivet_radius", "Rivet Radius", "int", 5, 2, 12, 1),
        ),
        evaluator=eval_barrel_bunghole,
        edition="paid",
    )
