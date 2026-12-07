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


def eval_gothic_ui_plaque(
    width: int, height: int, params: Dict[str,any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    flesh_highlight = _arr_to_mean_rgb(inputs.get("flesh_highlight"), (232, 118, 122))
    crevice_deep = _arr_to_mean_rgb(inputs.get("crevice_deep"), (58, 18, 38))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 12, 24))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (42, 20, 36))
    seed = int(params.get("seed", 606))
    rng = random.Random(seed)

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), (16, 12, 22))

    draw = ImageDraw.Draw(img)
    scale_x = width / 512.0
    scale_y = height / 512.0
    scale = (scale_x + scale_y) * 0.5

    chipped_bevels = bool(params.get("chipped_bevels", True))
    cross_hatching = bool(params.get("cross_hatching", True))

    radius = width * 0.44
    cx, cy = width * 0.5, height * 0.5
    angles = [22.5 + i * 45 for i in range(8)]
    plaque_pts = [
        (cx + radius * math.cos(math.radians(a)), cy + radius * math.sin(math.radians(a)))
        for a in angles
    ]
    sh_offset = width * 0.025
    sh_pts = [(x, y + sh_offset) for x, y in plaque_pts]
    draw.polygon(sh_pts, fill=_scale_rgb(ink, 0.4))
    draw.polygon(plaque_pts, fill=(24, 20, 30))

    inner_rad = radius * 0.91
    inner_pts = [
        (cx + inner_rad * math.cos(math.radians(a)), cy + inner_rad * math.sin(math.radians(a)))
        for a in angles
    ]
    draw.polygon(inner_pts, fill=(34, 28, 42))

    bevel_col_hl = _mix_rgb((90, 80, 110), flesh_highlight, 0.25)
    for i in range(8):
        p1 = plaque_pts[i]
        p2 = plaque_pts[(i + 1) % 8]
        mid_y = (p1[1] + p2[1]) * 0.5
        b_col = bevel_col_hl if mid_y < cy else ink
        draw.line([p1, p2], fill=b_col, width=max(2, int(round(4 * scale))))

    if chipped_bevels:
        for i in range(8):
            if rng.random() < 0.5:
                p1 = plaque_pts[i]
                p2 = plaque_pts[(i + 1) % 8]
                mx, my = (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5
                ch_w = rng.uniform(4 * scale, 10 * scale)
                draw.line([(mx - ch_w, my), (mx + ch_w, my)], fill=bevel_col_hl, width=max(1, int(round(1.5 * scale))))

    for i in range(8):
        draw_wobbly_line(draw, plaque_pts[i], plaque_pts[(i + 1) % 8], color=ink, width=max(2, int(round(3 * scale))), jitter=0.6 * scale, rng=rng)

    cardinal_angles = [0, 90, 180, 270]
    stud_rad = radius * 0.84
    for ca in cardinal_angles:
        sx = cx + stud_rad * math.cos(math.radians(ca))
        sy = cy + stud_rad * math.sin(math.radians(ca))
        sr = width * 0.024
        draw.ellipse([(sx - sr + 2, sy - sr + 2), (sx + sr + 2, sy + sr + 2)], fill=ink_soft)
        draw.ellipse([(sx - sr, sy - sr), (sx + sr, sy + sr)], fill=crevice_deep, outline=ink, width=max(1, int(round(1.5 * scale))))
        draw.ellipse([(sx - sr * 0.35, sy - sr * 0.35), (sx + sr * 0.35, sy + sr * 0.35)], fill=_mix_rgb(flesh_highlight, (255, 255, 255), 0.7))

    if cross_hatching:
        draw_cross_hatching(
            draw,
            (int(cx - inner_rad), int(cy - inner_rad), int(cx + inner_rad), int(cy + inner_rad)),
            color=ink_soft,
            spacing=max(3, int(round(8 * scale))),
            length=max(3, int(round(9 * scale))),
            width=1,
            border_only=True,
            border_thickness=max(12, int(round(24 * scale))),
        )

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="GothicUIPlaque",
        category="Stylized",
        header_color=(175, 48, 68),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("flesh_highlight", "Flesh Highlight", "color"),
            PortDef("crevice_deep", "Deep Crevice", "color"),
            PortDef("vein_color", "Vein", "color"),
            PortDef("ink", "Ink Outline", "color"),
            PortDef("ink_soft", "Ink Soft", "color"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
             ParamDef("chipped_bevels", "Chipped Bevels", "bool", True),
            ParamDef("cross_hatching", "Cross-Hatching", "bool", True),
            ParamDef("seed", "Seed", "int", 606, 1, 9999, 1),
        ),
        evaluator=eval_gothic_ui_plaque,
        edition="paid",
    )
