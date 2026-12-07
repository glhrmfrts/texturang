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


def eval_uniform_aged_brass(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders uniform non-grid aged antique brass with planishing hammer facets,
    hand-inked crease scratches, gothic corner filigree, forged brass studs,
    chipped bevels, and subtle crevice cross-hatching.
    """
    brass_base = _arr_to_mean_rgb(inputs.get("brass_base"), (168, 108, 34))
    brass_light = _arr_to_mean_rgb(inputs.get("brass_light"), (226, 172, 68))
    brass_shadow = _arr_to_mean_rgb(inputs.get("brass_shadow"), (75, 42, 16))
    brass_spec = _arr_to_mean_rgb(inputs.get("brass_spec"), (255, 230, 135))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 14, 26))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (34, 24, 40))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), brass_base)

    draw = ImageDraw.Draw(img)
    scale_x = width / 512.0
    scale_y = height / 512.0
    scale = (scale_x + scale_y) * 0.5

    hammer_facets = max(4, int(params.get("hammer_facets", 16)))
    scratches = max(0, min(32, int(params.get("scratches", 8))))
    filigree = bool(params.get("filigree", True))
    stud_count = max(0, min(16, int(params.get("studs", 4))))
    bevel_w = max(0, int(round(int(params.get("bevel_width", 8)) * scale)))
    chip_bevels = bool(params.get("chip_bevels", True))
    cross_hatching = bool(params.get("cross_hatching", True))
    verdigris_patina = float(params.get("verdigris_patina", 0.25))
    seed = int(params.get("seed", 505))
    rng = random.Random(seed)

    # 1. Hand-hammered planishing facets
    if hammer_facets > 0:
        cols = int(math.ceil(math.sqrt(hammer_facets)))
        rows = cols
        cell_w = width / cols
        cell_h = height / rows
        for r in range(rows):
            for c in range(cols):
                hx = (c + 0.5) * cell_w + rng.uniform(-0.25, 0.25) * cell_w
                hy = (r + 0.5) * cell_h + rng.uniform(-0.25, 0.25) * cell_h
                hrx = rng.uniform(cell_w * 0.32, cell_w * 0.48)
                hry = rng.uniform(cell_h * 0.30, cell_h * 0.45)
                draw.arc([(hx - hrx, hy - hry), (hx + hrx, hy + hry)], start=0, end=140, fill=brass_shadow, width=max(1, int(round(2 * scale))))
                draw.arc([(hx - hrx + 1, hy - hry + 1), (hx + hrx - 1, hy + hry - 1)], start=180, end=320, fill=brass_light, width=max(1, int(round(1.5 * scale))))
                draw.ellipse([(hx - hrx * 0.25, hy - hry * 0.25), (hx + hrx * 0.25, hy + hry * 0.25)], fill=_mix_rgb(brass_base, brass_spec, 0.30))

    # 2. Verdigris oxidation & antique tarnish flecks
    if verdigris_patina > 0.05:
        verdigris_col = (54, 98, 82)
        patina_col = _mix_rgb(brass_shadow, verdigris_col, verdigris_patina)
        for _ in range(int(round(12 * scale))):
            px = rng.uniform(width * 0.05, width * 0.95)
            py = rng.uniform(height * 0.05, height * 0.95)
            prx = rng.uniform(6 * scale, 18 * scale)
            pry = rng.uniform(4 * scale, 12 * scale)
            draw.ellipse([(px - prx, py - pry), (px + prx, py + pry)], fill=patina_col)

    # 3. Hand-engraved gothic corner filigree / scrollwork
    if filigree:
        corner_margin = max(18, int(round(36 * scale)))
        span = max(30, int(round(64 * scale)))
        w_fil = max(1, int(round(2 * scale)))
        for cx, cy, dx, dy in (
            (bevel_w + corner_margin, bevel_w + corner_margin, 1, 1),
            (width - bevel_w - corner_margin, bevel_w + corner_margin, -1, 1),
            (bevel_w + corner_margin, height - bevel_w - corner_margin, 1, -1),
            (width - bevel_w - corner_margin, height - bevel_w - corner_margin, -1, -1),
        ):
            start_ang = 0 if (dx > 0 and dy > 0) else (90 if (dx < 0 and dy > 0) else (180 if (dx < 0 and dy < 0) else 270))
            end_ang = 90 if (dx > 0 and dy > 0) else (180 if (dx < 0 and dy > 0) else (270 if (dx < 0 and dy < 0) else 360))
            draw.arc([min(cx, cx + dx * span), min(cy, cy + dy * span),
                      max(cx, cx + dx * span), max(cy, cy + dy * span)],
                     start=start_ang, end=end_ang, fill=ink, width=w_fil)
            in_span = span * 0.65
            draw.arc([min(cx, cx + dx * in_span), min(cy, cy + dy * in_span),
                      max(cx, cx + dx * in_span), max(cy, cy + dy * in_span)],
                     start=start_ang, end=end_ang, fill=brass_light, width=max(1, int(round(1.5 * scale))))
            leaf_x = cx + dx * (span * 0.35)
            leaf_y = cy + dy * (span * 0.35)
            draw.ellipse([(leaf_x - 3 * scale, leaf_y - 3 * scale), (leaf_x + 3 * scale, leaf_y + 3 * scale)], fill=brass_spec, outline=ink, width=1)

    # 4. Hand-inked battle scratches & crease lines
    for _ in range(scratches):
        sx = rng.uniform(width * 0.08, width * 0.92)
        sy = rng.uniform(height * 0.08, height * 0.92)
        s_len = rng.uniform(14 * scale, 36 * scale)
        ang = rng.uniform(0, math.tau)
        s_end = (sx + math.cos(ang) * s_len, sy + math.sin(ang) * s_len)
        draw.line([(sx, sy), s_end], fill=ink, width=max(1, int(round(2 * scale))))
        hl_off = max(1, int(round(1.5 * scale)))
        draw.line([(sx, sy - hl_off), (s_end[0], s_end[1] - hl_off)], fill=brass_spec, width=max(1, int(round(1.2 * scale))))

    # 5. Forged brass studs / rivets
    if stud_count > 0:
        stud_r = max(2, int(round(5 * scale)))
        stud_pad = bevel_w + max(16, int(round(28 * scale)))
        if stud_count == 4:
            stud_positions = [
                (stud_pad, stud_pad),
                (width - stud_pad, stud_pad),
                (stud_pad, height - stud_pad),
                (width - stud_pad, height - stud_pad),
            ]
        else:
            stud_positions = [
                (stud_pad, stud_pad),
                (width - stud_pad, stud_pad),
                (stud_pad, height - stud_pad),
                (width - stud_pad, height - stud_pad),
                (width // 2, stud_pad),
                (width // 2, height - stud_pad),
                (stud_pad, height // 2),
                (width - stud_pad, height // 2),
            ][:stud_count]

        for sx, sy in stud_positions:
            draw.ellipse([(sx - stud_r + 2, sy - stud_r + 2), (sx + stud_r + 2, sy + stud_r + 2)], fill=ink_soft)
            draw.ellipse([(sx - stud_r, sy - stud_r), (sx + stud_r, sy + stud_r)], fill=brass_shadow, outline=ink, width=max(1, int(round(1.5 * scale))))
            if stud_r > 2:
                draw.ellipse([(sx - stud_r + 1, sy - stud_r + 1), (sx + stud_r - 1, sy + stud_r - 1)], fill=brass_base)
            draw.ellipse([(sx - stud_r * 0.35 - 1, sy - stud_r * 0.35 - 1), (sx - stud_r * 0.35 + 1, sy - stud_r * 0.35 + 1)], fill=brass_spec)

    # 6. Outer chipped bevel & bold dark ink contour boundary
    if bevel_w > 0:
        w_contour = max(2, int(round(3 * scale)))
        for i in range(bevel_w):
            t = 1.0 - (i / bevel_w)
            hl = _mix_rgb(brass_base, brass_light, 0.85 * t)
            draw.line([(i, i), (width - i, i)], fill=hl, width=1)
            draw.line([(i, i), (i, height - i)], fill=hl, width=1)
        draw.line([(bevel_w // 2, bevel_w // 2), (width - bevel_w // 2, bevel_w // 2)], fill=brass_spec, width=1)
        draw.line([(bevel_w // 2, bevel_w // 2), (bevel_w // 2, height - bevel_w // 2)], fill=brass_spec, width=1)

        for i in range(bevel_w):
            t = 1.0 - (i / bevel_w)
            sh = _mix_rgb(brass_base, brass_shadow, 0.90 * t)
            draw.line([(i, height - 1 - i), (width - i, height - 1 - i)], fill=sh, width=1)
            draw.line([(width - 1 - i, i), (width - 1 - i, height - i)], fill=sh, width=1)

        draw.line([(bevel_w, bevel_w), (width - bevel_w, bevel_w)], fill=ink_soft, width=1)
        draw.line([(bevel_w, height - bevel_w), (width - bevel_w, height - bevel_w)], fill=ink_soft, width=1)
        draw.line([(bevel_w, bevel_w), (bevel_w, height - bevel_w)], fill=ink_soft, width=1)
        draw.line([(width - bevel_w, bevel_w), (width - bevel_w, height - bevel_w)], fill=ink_soft, width=1)

        if chip_bevels:
            for _ in range(rng.randint(3, 7)):
                side = rng.choice(["top", "bottom", "left", "right"])
                cw_chip = rng.randint(int(6 * scale), int(16 * scale))
                cd_chip = rng.randint(int(3 * scale), int(bevel_w * 0.9))
                if side == "top":
                    cx = rng.randint(30, width - 30)
                    poly = [(cx - cw_chip, 0), (cx, cd_chip), (cx + cw_chip, 0)]
                    draw.polygon(poly, fill=brass_shadow)
                    draw.line([(cx - cw_chip, 0), (cx, cd_chip)], fill=brass_spec, width=1)
                elif side == "bottom":
                    cx = rng.randint(30, width - 30)
                    poly = [(cx - cw_chip, height), (cx, height - cd_chip), (cx + cw_chip, height)]
                    draw.polygon(poly, fill=ink)
                    draw.line([(cx - cw_chip, height), (cx, height - cd_chip)], fill=brass_light, width=1)
                elif side == "left":
                    cy = rng.randint(30, height - 30)
                    poly = [(0, cy - cw_chip), (cd_chip, cy), (0, cy + cw_chip)]
                    draw.polygon(poly, fill=brass_shadow)
                    draw.line([(0, cy - cw_chip), (cd_chip, cy)], fill=brass_spec, width=1)
                elif side == "right":
                    cy = rng.randint(30, height - 30)
                    poly = [(width, cy - cw_chip), (width - cd_chip, cy), (width, cy + cw_chip)]
                    draw.polygon(poly, fill=ink)
                    draw.line([(width, cy - cw_chip), (width - cd_chip, cy)], fill=brass_light, width=1)

        draw_wobbly_line(draw, (0, 0), (width, 0), color=ink, width=w_contour, jitter=0.7 * scale, rng=rng)
        draw_wobbly_line(draw, (width, 0), (width, height), color=ink, width=w_contour, jitter=0.7 * scale, rng=rng)
        draw_wobbly_line(draw, (width, height), (0, height), color=ink, width=w_contour, jitter=0.7 * scale, rng=rng)
        draw_wobbly_line(draw, (0, height), (0, 0), color=ink, width=w_contour, jitter=0.7 * scale, rng=rng)

        if cross_hatching:
            draw_cross_hatching(
                draw,
                (0, 0, width, height),
                color=ink_soft,
                spacing=max(3, int(round(8 * scale))),
                length=max(3, int(round(10 * scale))),
                width=max(1, int(round(scale))),
                border_only=True,
                border_thickness=bevel_w + max(2, int(round(8 * scale))),
            )

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="UniformAgedBrass",
        category="Stylized",
        header_color=(198, 142, 48),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("brass_base", "Brass Base", "color"),
            PortDef("brass_light", "Brass Light", "color"),
            PortDef("brass_shadow", "Brass Shadow", "color"),
            PortDef("brass_spec", "Brass Specular", "color"),
            PortDef("ink", "Ink Outline", "color"),
            PortDef("ink_soft", "Ink Soft", "color"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef("hammer_facets", "Hammer Facets", "int", 16, 4, 48, 2),
            ParamDef("scratches", "Scratches", "int", 8, 0, 32, 1),
            ParamDef("filigree", "Filigree", "bool", True),
            ParamDef("studs", "Studs", "int", 4, 0, 16, 1),
            ParamDef("bevel_width", "Bevel Width", "int", 8, 0, 32, 1),
            ParamDef("chip_bevels", "Chip Bevels", "bool", True),
            ParamDef("cross_hatching", "Cross-Hatching", "bool", True),
            ParamDef("verdigris_patina", "Verdigris Patina", "float", 0.25, 0.0, 1.0, 0.05),
            ParamDef("seed", "Seed", "int", 505, 1, 9999, 1),
        ),
        evaluator=eval_uniform_aged_brass,
        edition="paid",
    )
