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


def eval_barrel_head_disc(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders the recessed circular barrel head disc with 5 masked horizontal wooden
    staves, flowing wood grain, wobbly inked seams, inner rim shadow arc, and
    radial perimeter crevice hatching (matching ChurchBarrelLid).
    """
    wood_base = _arr_to_mean_rgb(inputs.get("wood_base"), (111, 76, 56))
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (146, 94, 48))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (46, 33, 28))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 18, 24))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (32, 35, 53))

    r_inner_base = int(params.get("r_inner", 208))
    planks = max(1, int(params.get("planks", 5)))
    grain_lines = max(1, int(params.get("grain_lines", 5)))
    seed = int(params.get("seed", 1616))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), ink)

    draw = ImageDraw.Draw(img)
    rng = random.Random(seed)
    scale = 1.0 if (width == 512 and height == 512) else (min(width, height) / 512.0)

    cx, cy = width // 2, height // 2
    r_inner = int(round(r_inner_base * scale))
    w4 = max(1, int(round(4 * scale)))
    w5 = max(1, int(round(5 * scale)))
    w3 = max(1, int(round(3 * scale)))
    w2 = max(1, int(round(2 * scale)))
    w1 = max(1, int(round(1 * scale)))

    draw.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], fill=wood_base, outline=ink, width=w4)

    ph = (2 * r_inner) // planks
    top_y = cy - r_inner

    plank_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(plank_layer)

    pad_y = 10.0 * scale
    step_x = max(2, int(round(16 * scale)))
    denom = max(1.0, float(grain_lines - 1))

    for p in range(planks):
        py0 = top_y + p * ph
        py1 = py0 + ph
        pcol = _mix_rgb(wood_base, wood_light, (p % 2) * 0.18 + rng.uniform(-0.04, 0.04))
        pdraw.rectangle([0, py0, width, py1], fill=pcol)

        for g in range(grain_lines):
            gy = py0 + pad_y + g * ((ph - 2.0 * pad_y) / denom) if grain_lines > 1 else py0 + ph * 0.5
            pts: List[Tuple[float, float]] = []
            x_start = int(round(cx - r_inner - 10 * scale))
            x_end = int(round(cx + r_inner + 26 * scale))
            for x in range(x_start, x_end, step_x):
                orig_x = x / scale
                w = math.sin(orig_x * 0.025 + p * 1.5 + g * 0.7) * (3.5 * scale)
                pts.append((float(x), gy + w))
            gcol = wood_dark if g % 2 == 0 else wood_light
            pdraw.line(pts, fill=gcol, width=w2, joint="curve")

        pdraw.line([(0, py0 + 1), (width, py0 + 1)], fill=wood_light, width=w1)
        pdraw.line([(0, py1 - 1), (width, py1 - 1)], fill=wood_dark, width=w2)
        if p > 0:
            draw_wobbly_line(pdraw, (0, py0), (width, py0), ink, width=w3, jitter=1.0 * scale, rng=rng)

    mask = Image.new("L", (width, height), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], fill=255)
    img.paste(plank_layer.convert("RGB"), (0, 0), mask)

    draw = ImageDraw.Draw(img)
    in_pad = max(1, int(round(2 * scale)))
    draw.arc(
        [cx - r_inner + in_pad, cy - r_inner + in_pad, cx + r_inner - in_pad, cy + r_inner - in_pad],
        start=135,
        end=315,
        fill=ink_soft,
        width=w5,
    )
    draw.arc(
        [cx - r_inner + in_pad, cy - r_inner + in_pad, cx + r_inner - in_pad, cy + r_inner - in_pad],
        start=315,
        end=135,
        fill=wood_light,
        width=w2,
    )
    draw.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], outline=ink, width=w4)

    for ang_deg in range(0, 360, 24):
        rad = math.radians(ang_deg)
        hx0 = cx + math.cos(rad) * (r_inner - 16 * scale)
        hy0 = cy + math.sin(rad) * (r_inner - 16 * scale)
        hx1 = cx + math.cos(rad) * (r_inner - 3 * scale)
        hy1 = cy + math.sin(rad) * (r_inner - 3 * scale)
        draw.line([(hx0, hy0), (hx1, hy1)], fill=wood_dark, width=w1)

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="BarrelHeadDisc",
        category="Stylized",
        header_color=(148, 92, 54),
        inputs=(
            PortDef("bg", "Chime Rim BG", "color"),
            PortDef("wood_base", "Wood Base", "color"),
            PortDef("wood_light", "Wood Light", "color"),
            PortDef("wood_dark", "Wood Dark", "color"),
            PortDef("ink", "Ink Outline", "color"),
            PortDef("ink_soft", "Rim Shadow", "color"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef("r_inner", "Inner Radius", "int", 208, 60, 240, 2),
            ParamDef("planks", "Head Planks", "int", 5, 2, 12, 1),
            ParamDef("grain_lines", "Grain Lines", "int", 5, 1, 12, 1),
            ParamDef("seed", "Seed", "int", 1616, 1, 9999, 1),
        ),
        evaluator=eval_barrel_head_disc,
        edition="paid",
    )
