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


def eval_barrel_staves(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders vertical wooden barrel staves with hand-inked wood grain, weathering
    splits/cracks, left/right stave bevels, and wobbly stave seam grooves
    (matching ChurchBarrelWood staves in ref/scripts/GenerateChurchTextures.py).
    """
    wood_base = _arr_to_mean_rgb(inputs.get("wood_base"), (111, 76, 56))
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (146, 94, 48))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (46, 33, 28))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 18, 24))

    staves = max(1, int(params.get("staves", 8)))
    grain_lines = max(1, int(params.get("grain_lines", 5)))
    grain_amp = float(params.get("grain_amp", 3.2))
    seam_width = max(1, int(params.get("seam_width", 3)))
    seed = int(params.get("seed", 1515))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), wood_base)

    draw = ImageDraw.Draw(img)
    rng = random.Random(seed)
    scale_x = 1.0 if width == 512 else (width / 512.0)
    scale_y = 1.0 if height == 512 else (height / 512.0)

    stave_w = width // staves
    pad_x = 8.0 * scale_x
    step_y = max(2, int(round(16 * scale_y)))
    gw = max(1, int(round(2 * scale_x)))
    denom = max(1.0, float(grain_lines - 1))

    for s in range(staves):
        x0 = s * stave_w
        x1 = (s + 1) * stave_w
        stave_tone = (s % 2) * 0.16 + ((s * 3) % 5) * 0.03 - 0.06
        stave_col = (
            _mix_rgb(wood_base, wood_light, max(0.0, stave_tone))
            if stave_tone >= 0
            else _mix_rgb(wood_base, wood_dark, -stave_tone)
        )
        draw.rectangle([x0, 0, x1, height], fill=stave_col)

        for g in range(grain_lines):
            gx = x0 + pad_x + g * ((stave_w - 2.0 * pad_x) / denom) if grain_lines > 1 else x0 + stave_w * 0.5
            pts: List[Tuple[float, float]] = []
            freq = 0.02 + (g % 2) * 0.01
            phase = s * 1.8 + g * 0.9
            for y in range(0, height + step_y, step_y):
                orig_y = y / scale_y
                w = math.sin(orig_y * freq + phase) * (grain_amp * scale_x)
                pts.append((gx + w, float(y)))
            gcol = wood_dark if g % 2 == 0 else wood_light
            draw.line(pts, fill=gcol, width=gw, joint="curve")

        if s in (1, 4, 6):
            sy = (60 + s * 45) * scale_y
            draw_stone_crack(
                draw,
                (x0 + stave_w // 2, sy),
                math.pi * 0.5 + rng.uniform(-0.15, 0.15),
                steps=3,
                step_len=14.0 * scale_y,
                ink_color=ink,
                highlight_color=wood_light,
                rng=rng,
                scale=scale_x,
            )

        draw.line([(x0 + 1, 0), (x0 + 1, height)], fill=wood_light, width=max(1, int(round(1 * scale_x))))
        draw.line([(x1 - 1, 0), (x1 - 1, height)], fill=wood_dark, width=max(1, int(round(2 * scale_x))))

        if s > 0:
            draw_wobbly_line(
                draw,
                (x0, 0),
                (x0, height),
                ink,
                width=max(1, int(round(seam_width * scale_x))),
                jitter=1.2 * scale_x,
                rng=rng,
            )

    bw = max(1, int(round(2 * scale_x)))
    draw.line([(0, 0), (0, height)], fill=ink, width=bw)
    draw.line([(width - 1, 0), (width - 1, height)], fill=ink, width=bw)

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="BarrelStaves",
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
            ParamDef("staves", "Stave Count", "int", 8, 2, 16, 1),
            ParamDef("grain_lines", "Grain Lines", "int", 5, 1, 12, 1),
            ParamDef("grain_amp", "Grain Wave", "float", 3.2, 0.0, 12.0, 0.2),
            ParamDef("seam_width", "Seam Width", "int", 3, 1, 8, 1),
            ParamDef("seed", "Seed", "int", 1515, 1, 9999, 1),
        ),
        evaluator=eval_barrel_staves,
        edition="paid",
    )
