from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from texturang.model import ParamDef, PortDef, RGB
from texturang.nodes import NodeTypeSpec, array_to_pil, pil_to_color_array
from texturang.paid_nodes._common import (
    _arr_to_mean_rgb,
    _mix_rgb,
    _scale_rgb,
    draw_cross_hatching,
    draw_stone_crack,
    draw_wobbly_line,
)


def _draw_ribbed_cable(
    draw: ImageDraw.ImageDraw,
    pts: List[Tuple[float, float]],
    thickness: int,
    cable_base: RGB,
    cable_hi: RGB,
    ink: RGB,
    ribbed: bool = False,
) -> None:
    if len(pts) < 2:
        return
    draw.line(pts, fill=ink, width=thickness + max(2, thickness // 2), joint="curve")
    draw.line(pts, fill=cable_base, width=max(1, thickness), joint="curve")
    # Specular edge highlight along cable
    hi_pts = [(x - 1, y - 1) for x, y in pts]
    draw.line(hi_pts, fill=cable_hi, width=max(1, thickness // 3), joint="curve")

    if ribbed and thickness >= 4:
        for i in range(1, len(pts) - 1):
            p0 = pts[i - 1]
            p1 = pts[i + 1]
            tx, ty = p1[0] - p0[0], p1[1] - p0[1]
            ln = math.hypot(tx, ty)
            if ln > 1e-4:
                nx, ny = -ty / ln, tx / ln
                half = thickness * 0.52
                cx, cy = pts[i]
                draw.line([(cx - nx * half, cy - ny * half), (cx + nx * half, cy + ny * half)], fill=ink, width=1)


def eval_hospital_ceiling_grid(
    width: int,
    height: int,
    params: Dict[str, Any],
    inputs: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """
    Hand-drawn anime gothic hospital ceiling & cursed network cables:
    - AcousticStained: Water-damaged institutional drop-ceiling acoustic tiles & metal T-bar grid
    - CableBreach: Collapsed ceiling panels exposing pitch-dark void and thick tangled black conduits
    - CableTendrils: Dense "Cursed Network" braided electrical cable mass with subtle arcane sparks
    """
    style = str(params.get("style", "CableBreach"))
    cols = max(2, min(8, int(params.get("cols", 4))))
    rows = max(2, min(8, int(params.get("rows", 4))))
    breach_ratio = max(0.0, min(0.75, float(params.get("breach_ratio", 0.25))))
    cable_density = max(2, min(24, int(params.get("cable_density", 10))))
    stain_amount = max(0.0, min(1.0, float(params.get("stain_amount", 0.55))))
    cross_hatching = bool(params.get("cross_hatching", True))
    seed = int(params.get("seed", 505))

    panel_base = _arr_to_mean_rgb(inputs.get("panel_base"), (148, 156, 146))
    panel_shadow = _arr_to_mean_rgb(inputs.get("panel_shadow"), (88, 96, 92))
    frame_color = _arr_to_mean_rgb(inputs.get("frame_color"), (110, 118, 114))
    stain_color = _arr_to_mean_rgb(inputs.get("stain_color"), (116, 78, 52))
    cable_color = _arr_to_mean_rgb(inputs.get("cable_color"), (42, 48, 54))
    spark_color = _arr_to_mean_rgb(inputs.get("spark_color"), (102, 214, 224))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (16, 19, 24))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (44, 50, 56))

    rng = random.Random(seed)
    scale = (width + height) / 1024.0
    lw_main = max(1, int(round(3.0 * scale)))
    lw_thin = max(1, int(round(1.5 * scale)))

    bg_arr = inputs.get("bg")
    if bg_arr is not None:
        img = array_to_pil(bg_arr, width, height).copy()
    else:
        base_fill = _scale_rgb(ink, 1.15) if style == "CableTendrils" else panel_base
        img = Image.new("RGB", (width, height), base_fill)

    draw = ImageDraw.Draw(img)
    cable_hi = _mix_rgb(cable_color, (150, 168, 178), 0.38)

    if style == "CableTendrils":
        # Dark recessed backing with subtle architectural pipe ribs
        for x in range(0, width, max(8, int(round(32 * scale)))):
            draw.line([(x, 0), (x, height)], fill=_mix_rgb(ink, panel_shadow, 0.18), width=lw_thin)
        for y in range(0, height, max(8, int(round(32 * scale)))):
            draw.line([(0, y), (width, y)], fill=_mix_rgb(ink, panel_shadow, 0.18), width=lw_thin)

        # Layered periodic cables running vertically & diagonally (tileable wrap)
        for c_i in range(cable_density * 2):
            vertical = c_i % 3 != 0
            thick = max(2, int(round(rng.uniform(4.0, 13.0) * scale)))
            ribbed = thick >= int(round(8.0 * scale))
            phase = rng.uniform(0.0, math.tau)
            amp = rng.uniform(0.04, 0.16) * (width if vertical else height)
            freq = rng.choice([1, 2])
            base_pos = rng.uniform(0.0, 1.0)
            c_col = _mix_rgb(cable_color, ink, rng.uniform(0.0, 0.45))

            pts: List[Tuple[float, float]] = []
            steps = 28
            for s in range(steps + 1):
                u = s / float(steps)
                wave = math.sin(u * math.tau * freq + phase) * amp
                if vertical:
                    pts.append((base_pos * width + wave, u * height))
                else:
                    pts.append((u * width, base_pos * height + wave))

            # Draw periodic wraps so edges tile seamlessly
            for ox in (-width, 0, width):
                for oy in (-height, 0, height):
                    if ox != 0 and not vertical:
                        continue
                    if oy != 0 and vertical:
                        continue
                    shifted = [(p[0] + ox, p[1] + oy) for p in pts]
                    _draw_ribbed_cable(draw, shifted, thick, c_col, cable_hi, ink, ribbed=ribbed)

        # Corrupted network nodes / subtle cyan sparks & rusted clamps
        for _ in range(max(2, cable_density // 2)):
            sx = rng.uniform(0.1, 0.9) * width
            sy = rng.uniform(0.1, 0.9) * height
            sr = max(2, int(round(rng.uniform(3.0, 6.5) * scale)))
            draw.ellipse([sx - sr * 1.6, sy - sr * 1.6, sx + sr * 1.6, sy + sr * 1.6], fill=_mix_rgb(spark_color, ink, 0.55))
            draw.ellipse([sx - sr * 0.7, sy - sr * 0.7, sx + sr * 0.7, sy + sr * 0.7], fill=spark_color)
        return {"out": pil_to_color_array(img)}

    # AcousticStained or CableBreach drop ceiling grid
    cell_w = width / float(cols)
    cell_h = height / float(rows)
    bar_w = max(2, int(round(6.0 * scale)))

    breach_centers: List[Tuple[float, float, float, float]] = []

    for r in range(rows):
        for c in range(cols):
            x0 = int(round(c * cell_w))
            y0 = int(round(r * cell_h))
            x1 = int(round((c + 1) * cell_w))
            y1 = int(round((r + 1) * cell_h))

            is_breach = style == "CableBreach" and (
                (r == 1 and c == 1) or rng.random() < breach_ratio * 0.55
            )
            if is_breach:
                # Collapsed missing ceiling tile -> dark void cavity
                draw.rectangle([x0 + bar_w, y0 + bar_w, x1 - bar_w, y1 - bar_w], fill=ink)
                # Recessed shadow ducts inside void
                for d_i in range(3):
                    dy = y0 + bar_w + int((y1 - y0 - 2 * bar_w) * (0.25 + d_i * 0.25))
                    draw.line([(x0 + bar_w, dy), (x1 - bar_w, dy)], fill=_mix_rgb(ink, cable_color, 0.4), width=max(2, int(round(5 * scale))))
                breach_centers.append((x0 + cell_w * 0.5, y0 + cell_h * 0.5, cell_w, cell_h))
                continue

            tone = rng.uniform(-0.10, 0.10)
            pcol = _mix_rgb(panel_base, panel_shadow, max(0.0, -tone * 3.0))
            draw.rectangle([x0 + bar_w, y0 + bar_w, x1 - bar_w, y1 - bar_w], fill=pcol)

            # Acoustic pinholes speckles
            for _ in range(max(12, int(24 * scale))):
                px = rng.uniform(x0 + bar_w + 3, x1 - bar_w - 3)
                py = rng.uniform(y0 + bar_w + 3, y1 - bar_w - 3)
                draw.point((px, py), fill=panel_shadow)

            # Soft translucent water-damage ring stain (tea-stain halo + darker tide line)
            if rng.random() < stain_amount:
                scx = rng.uniform(x0 + cell_w * 0.24, x1 - cell_w * 0.24)
                scy = rng.uniform(y0 + cell_h * 0.24, y1 - cell_h * 0.24)
                srx = rng.uniform(0.18, 0.40) * cell_w
                sry = rng.uniform(0.18, 0.40) * cell_h
                stain_ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                sdraw = ImageDraw.Draw(stain_ov)
                base_pts = []
                for i in range(14):
                    ang = (i / 14.0) * math.tau
                    rad_j = rng.uniform(0.78, 1.18)
                    base_pts.append((scx + math.cos(ang) * srx * rad_j, scy + math.sin(ang) * sry * rad_j))
                inner_pts = [(scx + (px - scx) * 0.72, scy + (py - scy) * 0.72) for px, py in base_pts]
                tide_col = _mix_rgb(stain_color, panel_shadow, 0.45)
                sdraw.polygon(base_pts, fill=(stain_color[0], stain_color[1], stain_color[2], 58), outline=(tide_col[0], tide_col[1], tide_col[2], 108))
                sdraw.polygon(inner_pts, fill=(stain_color[0], stain_color[1], stain_color[2], 42))
                img = Image.alpha_composite(img.convert("RGBA"), stain_ov).convert("RGB")
                draw = ImageDraw.Draw(img)

            # Occasional crack across sagging tile
            if rng.random() < 0.35:
                draw_stone_crack(
                    draw,
                    (x0 + bar_w + 4, y0 + rng.uniform(0.2, 0.8) * cell_h),
                    rng.uniform(-0.35, 0.35),
                    4,
                    max(4.0, cell_w * 0.22),
                    ink_soft,
                    _mix_rgb(pcol, (235, 240, 232), 0.4),
                    rng,
                    scale=scale * 0.75,
                )

            if cross_hatching:
                draw_cross_hatching(
                    draw,
                    (x0 + bar_w + 2, y0 + bar_w + 2, x0 + int(cell_w * 0.42), y0 + int(cell_h * 0.35)),
                    ink_soft,
                    spacing=max(5, int(round(9 * scale))),
                    length=max(6, int(round(12 * scale))),
                    seed=seed + r * 17 + c,
                    border_only=False,
                )

    # Metallic T-bar grid frame lines
    bar_hi = _mix_rgb(frame_color, (220, 226, 222), 0.35)
    for c in range(cols + 1):
        gx = int(round(c * cell_w))
        draw.rectangle([gx - bar_w // 2, 0, gx + bar_w // 2, height], fill=frame_color, outline=ink, width=lw_thin)
        draw.line([(gx - bar_w // 4, 0), (gx - bar_w // 4, height)], fill=bar_hi, width=1)
    for r in range(rows + 1):
        gy = int(round(r * cell_h))
        draw.rectangle([0, gy - bar_w // 2, width, gy + bar_w // 2], fill=frame_color, outline=ink, width=lw_thin)
        draw.line([(0, gy - bar_w // 4), (width, gy - bar_w // 4)], fill=bar_hi, width=1)

    # Tangled cables bursting out of breached ceiling panels
    if style == "CableBreach" and breach_centers:
        for bcx, bcy, cw, ch in breach_centers:
            for _ in range(max(3, cable_density // max(1, len(breach_centers)))):
                ang = rng.uniform(0.0, math.tau)
                pts = [(bcx + rng.uniform(-cw * 0.25, cw * 0.25), bcy + rng.uniform(-ch * 0.25, ch * 0.25))]
                px, py = pts[0]
                step_r = min(cw, ch) * rng.uniform(0.28, 0.46)
                for _seg in range(4):
                    ang += rng.uniform(-0.55, 0.55)
                    px += math.cos(ang) * step_r
                    py += math.sin(ang) * step_r
                    pts.append((px, py))
                thick = max(2, int(round(rng.uniform(3.0, 8.0) * scale)))
                _draw_ribbed_cable(draw, pts, thick, cable_color, cable_hi, ink, ribbed=thick >= int(round(6 * scale)))

    return {"out": pil_to_color_array(img)}


SPEC = NodeTypeSpec(
    type_name="HospitalCeilingGrid",
    category="Stylized",
    header_color=(96, 114, 118),
    inputs=(
        PortDef("bg", "Background", "color"),
        PortDef("panel_base", "Panel Base", "color"),
        PortDef("panel_shadow", "Panel Shadow", "color"),
        PortDef("frame_color", "Grid Frame", "color"),
        PortDef("stain_color", "Stain Color", "color"),
        PortDef("cable_color", "Cable Color", "color"),
        PortDef("spark_color", "Spark Accent", "color"),
        PortDef("ink", "Ink", "color"),
        PortDef("ink_soft", "Soft Ink", "color"),
    ),
    outputs=(PortDef("out", "Color", "color"),),
    params=(
        ParamDef("style", "Ceiling Style", "choice", "CableBreach", choices=("AcousticStained", "CableBreach", "CableTendrils")),
        ParamDef("cols", "Grid Columns", "int", 4, 2, 8, 1),
        ParamDef("rows", "Grid Rows", "int", 4, 2, 8, 1),
        ParamDef("breach_ratio", "Breach Ratio", "float", 0.25, 0.0, 0.75, 0.05),
        ParamDef("cable_density", "Cable Density", "int", 10, 2, 24, 1),
        ParamDef("stain_amount", "Water Stains", "float", 0.55, 0.0, 1.0, 0.05),
        ParamDef("cross_hatching", "Cross Hatching", "bool", True),
        ParamDef("seed", "Seed", "int", 505, 0, 99999, 1),
    ),
    evaluator=eval_hospital_ceiling_grid,
    edition="paid",
)
