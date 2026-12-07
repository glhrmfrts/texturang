from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from texturang.model import ParamDef, PortDef, RGB
from texturang.nodes import (
    NodeTypeSpec,
    array_to_pil,
    pil_to_color_array,
)
from texturang.paid_nodes._common import (
    _arr_to_mean_rgb,
    _mix_rgb,
    _scale_rgb,
    draw_wobbly_line,
)


def eval_round_timber_tabletop(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders a circular medieval tavern tabletop (or stool top) made of fitted
    beveled planks with flowing hand-drawn wood grain, mug ring stains, knife
    scratches, chamfered outer rim, and bold anime dark-fantasy ink contours.
    """
    wood_base = _arr_to_mean_rgb(inputs.get("wood_base"), (152, 102, 56))
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (214, 158, 92))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (68, 42, 24))
    wood_warm = _arr_to_mean_rgb(inputs.get("wood_warm"), (182, 122, 62))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (20, 16, 20))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (52, 36, 30))

    radius_ratio = max(0.30, min(0.49, float(params.get("radius_ratio", 0.46))))
    planks = max(3, min(12, int(params.get("planks", 6))))
    rim_width = max(4, min(32, int(params.get("rim_width", 14))))
    grain_lines = max(1, min(10, int(params.get("grain_lines", 5))))
    mug_rings = max(0, min(8, int(params.get("mug_rings", 3))))
    knife_marks = max(0, min(16, int(params.get("knife_marks", 5))))
    seed = int(params.get("seed", 1212))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), _scale_rgb(wood_dark, 0.55))

    rng = random.Random(seed)
    scale = min(width, height) / 512.0
    cx, cy = width // 2, height // 2
    r_outer = int(round(min(width, height) * radius_ratio))
    r_inner = max(8, r_outer - int(round(rim_width * scale)))

    w_ink = max(2, int(round(4 * scale)))
    w_seam = max(1, int(round(2.6 * scale)))
    w_grain = max(1, int(round(1.6 * scale)))

    # 1. Plank surface drawn to temp layer and masked to outer disc
    plank_layer = Image.new("RGB", (width, height), wood_base)
    pdraw = ImageDraw.Draw(plank_layer)

    top_y = cy - r_outer
    ph = (2.0 * r_outer) / float(planks)
    step_x = max(2, int(round(14 * scale)))

    for p in range(planks):
        y0 = int(round(top_y + p * ph))
        y1 = int(round(top_y + (p + 1) * ph))
        tone = ((p % 2) * 0.18) + rng.uniform(-0.10, 0.10)
        pcol = _mix_rgb(wood_base, wood_warm, max(0.0, tone)) if tone >= 0 else _mix_rgb(wood_base, wood_dark, -tone)
        pdraw.rectangle([cx - r_outer - 2, y0, cx + r_outer + 2, y1], fill=pcol)

        # Warm polished wear highlight near center of tabletop
        pdraw.line([(cx - r_outer, y0 + 1), (cx + r_outer, y0 + 1)], fill=_mix_rgb(pcol, wood_light, 0.5), width=max(1, int(round(1.5 * scale))))
        pdraw.line([(cx - r_outer, y1 - 1), (cx + r_outer, y1 - 1)], fill=wood_dark, width=max(1, int(round(2 * scale))))

        # Flowing wood grain curves
        pad_y = max(2.0, ph * 0.14)
        denom = max(1.0, float(grain_lines - 1))
        for g in range(grain_lines):
            gy = y0 + pad_y + (g * ((ph - 2.0 * pad_y) / denom) if grain_lines > 1 else ph * 0.5)
            pts: List[Tuple[float, float]] = []
            phase = p * 1.6 + g * 0.85
            for x in range(cx - r_outer - step_x, cx + r_outer + step_x * 2, step_x):
                w = math.sin((x / max(0.2, scale)) * 0.022 + phase) * (3.2 * scale)
                pts.append((float(x), gy + w))
            gcol = _mix_rgb(wood_dark, ink_soft, 0.25) if g % 2 == 0 else _mix_rgb(wood_warm, wood_light, 0.45)
            pdraw.line(pts, fill=gcol, width=w_grain, joint="curve")

        if p > 0:
            draw_wobbly_line(pdraw, (cx - r_outer, y0), (cx + r_outer, y0), ink, width=w_seam, segments=14, jitter=0.9 * scale, rng=rng)

    # 2. Subtle ale mug rings (iconic tavern table detail)
    ring_col = _mix_rgb(wood_dark, ink_soft, 0.45)
    for _ in range(mug_rings):
        ang = rng.uniform(0.0, math.tau)
        dist = rng.uniform(0.15, 0.62) * r_inner
        mx = cx + math.cos(ang) * dist
        my = cy + math.sin(ang) * dist
        mr = rng.uniform(18.0, 28.0) * scale
        pdraw.ellipse([mx - mr, my - mr, mx + mr, my + mr], outline=ring_col, width=max(1, int(round(2.0 * scale))))
        pdraw.arc([mx - mr + 2, my - mr + 2, mx + mr - 2, my + mr - 2], start=rng.randint(0, 180), end=rng.randint(200, 350), fill=wood_dark, width=max(1, int(round(1.2 * scale))))

    # 3. Knife gouges & tavern battle scars
    for _ in range(knife_marks):
        ang_p = rng.uniform(0.0, math.tau)
        dist = rng.uniform(0.1, 0.72) * r_inner
        kx = cx + math.cos(ang_p) * dist
        ky = cy + math.sin(ang_p) * dist
        kl = rng.uniform(10.0, 26.0) * scale
        ka = rng.uniform(-0.7, 0.7)
        p_end = (kx + math.cos(ka) * kl, ky + math.sin(ka) * kl)
        pdraw.line([(kx, ky), p_end], fill=ink, width=max(1, int(round(1.8 * scale))))
        pdraw.line([(kx, ky - max(1, int(round(1.5 * scale)))), (p_end[0], p_end[1] - max(1, int(round(1.5 * scale))))], fill=wood_light, width=1)

    # 4. Mask tabletop onto background
    mask = Image.new("L", (width, height), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], fill=255)
    img.paste(plank_layer, (0, 0), mask)

    # 5. Chamfered bevel rim, directional shading, radial hatching, and bold ink contours
    draw = ImageDraw.Draw(img)
    rim_w_px = max(2, r_outer - r_inner)
    # Top-left highlight arc on beveled rim
    draw.arc(
        [cx - r_outer + 2, cy - r_outer + 2, cx + r_outer - 2, cy + r_outer - 2],
        start=185,
        end=345,
        fill=_mix_rgb(wood_warm, wood_light, 0.65),
        width=max(2, rim_w_px // 2),
    )
    # Bottom-right shadow arc on beveled rim
    draw.arc(
        [cx - r_outer + 2, cy - r_outer + 2, cx + r_outer - 2, cy + r_outer - 2],
        start=5,
        end=175,
        fill=_mix_rgb(wood_dark, ink_soft, 0.45),
        width=max(2, rim_w_px // 2),
    )

    # Subtle radial hand-inked bevel tick hatching around lower rim
    for deg in range(15, 165, 10):
        rad = math.radians(deg)
        x0 = cx + math.cos(rad) * (r_inner + 1)
        y0 = cy + math.sin(rad) * (r_inner + 1)
        x1 = cx + math.cos(rad) * (r_outer - 2)
        y1 = cy + math.sin(rad) * (r_outer - 2)
        draw.line([(x0, y0), (x1, y1)], fill=ink_soft, width=max(1, int(round(1.2 * scale))))

    # Inner chamfer line and bold outer ink ring
    draw.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], outline=ink_soft, width=max(1, int(round(2 * scale))))
    draw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], outline=ink, width=w_ink)

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="RoundTimberTabletop",
    category="Stylized",
    header_color=(162, 104, 52),
    inputs=(
        PortDef("bg", "Background", "color"),
        PortDef("wood_base", "Wood Base", "color"),
        PortDef("wood_light", "Wood Light", "color"),
        PortDef("wood_dark", "Wood Dark", "color"),
        PortDef("wood_warm", "Wood Warm", "color"),
        PortDef("ink", "Ink Outline", "color"),
        PortDef("ink_soft", "Ink Soft", "color"),
    ),
    outputs=(PortDef("out", "Out", "color"),),
    params=(
        ParamDef("radius_ratio", "Table Radius", "float", 0.46, 0.30, 0.49, 0.01),
        ParamDef("planks", "Plank Count", "int", 6, 3, 12, 1),
        ParamDef("rim_width", "Rim Bevel", "int", 14, 4, 32, 2),
        ParamDef("grain_lines", "Grain Lines", "int", 5, 1, 10, 1),
        ParamDef("mug_rings", "Mug Stains", "int", 3, 0, 8, 1),
        ParamDef("knife_marks", "Knife Scars", "int", 5, 0, 16, 1),
        ParamDef("seed", "Seed", "int", 1212, 1, 9999, 1),
    ),
    evaluator=eval_round_timber_tabletop,
    edition="paid",
)
