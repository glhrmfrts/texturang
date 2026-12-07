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


def eval_barrel_chime_rim(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders the circular outer wooden chime bevel ring and radial stave notches
    for ChurchBarrelLid (512x512).
    """
    wood_base = _arr_to_mean_rgb(inputs.get("wood_base"), (111, 76, 56))
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (146, 94, 48))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (46, 33, 28))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 18, 24))

    r_outer_base = int(params.get("r_outer", 246))
    r_chime_base = int(params.get("r_chime", 216))
    notches = max(4, int(params.get("notches", 16)))

    img = Image.new("RGB", (width, height), ink)
    draw = ImageDraw.Draw(img)

    scale = 1.0 if (width == 512 and height == 512) else (min(width, height) / 512.0)
    cx, cy = width // 2, height // 2
    r_outer = int(round(r_outer_base * scale))
    r_chime = int(round(r_chime_base * scale))

    w4 = max(1, int(round(4 * scale)))
    w3 = max(1, int(round(3 * scale)))
    w2 = max(1, int(round(2 * scale)))
    w1 = max(1, int(round(1 * scale)))
    arc_pad = max(1, int(round(3 * scale)))

    draw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], fill=wood_dark, outline=ink, width=w4)
    draw.ellipse([cx - r_chime, cy - r_chime, cx + r_chime, cy + r_chime], fill=wood_base, outline=ink, width=w2)

    draw.arc(
        [cx - r_outer + arc_pad, cy - r_outer + arc_pad, cx + r_outer - arc_pad, cy + r_outer - arc_pad],
        start=135,
        end=315,
        fill=wood_light,
        width=w3,
    )
    draw.arc(
        [cx - r_outer + arc_pad, cy - r_outer + arc_pad, cx + r_outer - arc_pad, cy + r_outer - arc_pad],
        start=315,
        end=135,
        fill=wood_dark,
        width=w3,
    )

    n_in_off = 4 * scale
    n_out_off = 2 * scale
    for i in range(notches):
        ang = (i / notches) * math.tau
        nx0 = cx + math.cos(ang) * (r_chime - n_in_off)
        ny0 = cy + math.sin(ang) * (r_chime - n_in_off)
        nx1 = cx + math.cos(ang) * (r_outer - n_out_off)
        ny1 = cy + math.sin(ang) * (r_outer - n_out_off)
        draw.line([(nx0, ny0), (nx1, ny1)], fill=ink, width=w3)
        draw.line([(nx0 + 1 * scale, ny0 + 1 * scale), (nx1 + 1 * scale, ny1 + 1 * scale)], fill=wood_light, width=w1)

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="BarrelChimeRim",
        category="Stylized",
        header_color=(148, 92, 54),
        inputs=(
            PortDef("wood_base", "Wood Base", "color"),
            PortDef("wood_light", "Wood Light", "color"),
            PortDef("wood_dark", "Wood Dark", "color"),
            PortDef("ink", "Ink Outline", "color"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef("r_outer", "Outer Radius", "int", 246, 100, 254, 2),
            ParamDef("r_chime", "Chime Radius", "int", 216, 80, 244, 2),
            ParamDef("notches", "Stave Notches", "int", 16, 4, 32, 1),
        ),
        evaluator=eval_barrel_chime_rim,
        edition="paid",
    )
