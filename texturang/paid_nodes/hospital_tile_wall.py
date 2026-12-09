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


def _draw_fissure_burst(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    ink: RGB,
    rust: RGB,
    blood: RGB,
    rng: random.Random,
    scale: float,
) -> None:
    """Draws an eerie dark cable-breach hole with radiating wall cracks and hanging wires."""
    # Staining halo around breach
    for r_mul, col in ((1.75, rust), (1.35, _mix_rgb(rust, blood, 0.45))):
        pts = []
        for i in range(14):
            ang = (i / 14.0) * math.tau
            rad = radius * r_mul * rng.uniform(0.72, 1.25)
            pts.append((cx + math.cos(ang) * rad, cy + math.sin(ang) * rad))
        draw.polygon(pts, fill=col)

    # Radiating jagged plaster cracks
    num_cracks = rng.randint(6, 9)
    for k in range(num_cracks):
        ang = (k / float(num_cracks)) * math.tau + rng.uniform(-0.28, 0.28)
        step_len = radius * rng.uniform(0.45, 0.80)
        x0, y0 = cx + math.cos(ang) * radius * 0.6, cy + math.sin(ang) * radius * 0.6
        draw_stone_crack(draw, (x0, y0), ang, 5, step_len, ink, _scale_rgb(rust, 1.3), rng, scale=scale)

    # Jagged dark void center
    hole_pts = []
    for i in range(12):
        ang = (i / 12.0) * math.tau
        rad = radius * rng.uniform(0.68, 1.12)
        hole_pts.append((cx + math.cos(ang) * rad, cy + math.sin(ang) * rad))
    draw.polygon(hole_pts, fill=ink, outline=ink)

    # Bursting black cables / tendrils emerging from the fissure
    for _ in range(rng.randint(3, 5)):
        pts = [(cx + rng.uniform(-radius * 0.3, radius * 0.3), cy + rng.uniform(-radius * 0.3, radius * 0.3))]
        ang = rng.uniform(0.15 * math.pi, 0.85 * math.pi)
        step_len = radius * rng.uniform(0.7, 1.1)
        px, py = pts[0]
        for seg in range(4):
            ang += rng.uniform(-0.45, 0.45)
            px += math.cos(ang) * step_len
            py += abs(math.sin(ang)) * step_len + radius * 0.25
            pts.append((px, py))
        cw = max(2, int(round(rng.uniform(2.8, 5.2) * scale)))
        draw.line(pts, fill=ink, width=cw + max(1, int(round(2 * scale))), joint="curve")
        draw.line(pts, fill=_scale_rgb(ink, 2.2), width=max(1, cw - 1), joint="curve")


def eval_hospital_tile_wall(
    width: int,
    height: int,
    params: Dict[str, Any],
    inputs: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """
    Hand-drawn anime gothic hospital wall generator:
    - CorridorTiled: Lower cracked ceramic tiles + wooden crash rail + peeling sage plaster
    - PediatricMural: Faded pastel sky/meadow/sun/clouds wallpaper ruptured by dark cable fissures
    - OperatingTiled: Tall clinical pale tiles + steel utility rail + medical outlets + grime/blood
    """
    style = str(params.get("style", "CorridorTiled"))
    tile_cols = max(4, min(24, int(params.get("tile_cols", 10))))
    tile_split = max(0.25, min(0.82, float(params.get("tile_split", 0.50))))
    rail_height = max(0.02, min(0.12, float(params.get("rail_height", 0.055))))
    damage = max(0.0, min(1.0, float(params.get("damage", 0.48))))
    grime = max(0.0, min(1.0, float(params.get("grime", 0.55))))
    cross_hatching = bool(params.get("cross_hatching", True))
    seed = int(params.get("seed", 404))

    plaster_base = _arr_to_mean_rgb(inputs.get("plaster_base"), (166, 178, 158))
    plaster_shadow = _arr_to_mean_rgb(inputs.get("plaster_shadow"), (108, 120, 108))
    tile_base = _arr_to_mean_rgb(inputs.get("tile_base"), (206, 210, 196))
    tile_shadow = _arr_to_mean_rgb(inputs.get("tile_shadow"), (144, 152, 140))
    rail_color = _arr_to_mean_rgb(inputs.get("rail_color"), (136, 102, 76))
    stain_color = _arr_to_mean_rgb(inputs.get("stain_color"), (122, 74, 48))
    blood_color = _arr_to_mean_rgb(inputs.get("blood_color"), (124, 34, 32))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 21, 26))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (46, 52, 58))

    bg_arr = inputs.get("bg")
    if bg_arr is not None:
        img = array_to_pil(bg_arr, width, height).copy()
    else:
        img = Image.new("RGB", (width, height), plaster_base)

    draw = ImageDraw.Draw(img)
    rng = random.Random(seed)
    scale = (width + height) / 1024.0
    lw_main = max(1, int(round(3.0 * scale)))
    lw_thin = max(1, int(round(1.6 * scale)))

    split_y = int(round(height * (1.0 - tile_split)))
    if style == "OperatingTiled":
        split_y = int(round(height * 0.24))
    elif style == "PediatricMural":
        split_y = int(round(height * 0.72))

    # 1. Upper Wall Surface
    if style == "PediatricMural":
        sky_col = _mix_rgb((142, 182, 192), plaster_base, 0.22)
        sky_dark = _mix_rgb(sky_col, plaster_shadow, 0.45)
        meadow_col = _mix_rgb((142, 174, 134), plaster_base, 0.22)
        meadow_dark = _mix_rgb(meadow_col, plaster_shadow, 0.35)
        sun_col = (228, 196, 104)
        cloud_col = _mix_rgb(tile_base, (226, 232, 224), 0.5)

        draw.rectangle([0, 0, width, split_y], fill=sky_col)
        # Ceiling grime gradient band
        for gy in range(0, int(height * 0.14), max(1, int(round(3 * scale)))):
            t = 1.0 - gy / max(1.0, height * 0.14)
            col = _mix_rgb(sky_col, plaster_shadow, t * grime * 0.72)
            draw.line([(0, gy), (width, gy)], fill=col, width=max(1, int(round(3 * scale))))

        # Faded rainbow arc across middle
        arc_colors = [(208, 132, 128), (222, 188, 108), (144, 184, 146), (132, 172, 196)]
        arc_cx = width * 0.52
        arc_cy = split_y + height * 0.08
        for idx, acol in enumerate(arc_colors):
            rad = width * (0.42 - idx * 0.032)
            band_w = max(2, int(round(width * 0.032)))
            muted = _mix_rgb(acol, plaster_base, 0.32)
            draw.arc(
                [arc_cx - rad, arc_cy - rad, arc_cx + rad, arc_cy + rad],
                start=190,
                end=350,
                fill=muted,
                width=band_w,
            )

        # Rolling pastel hills (periodically aligned at x=0 and x=width)
        hill_pts = []
        steps = 48
        for s in range(steps + 1):
            u = s / float(steps)
            x = u * width
            hy = split_y - height * (0.14 + 0.06 * math.sin(u * math.tau + 0.4) + 0.025 * math.cos(u * math.tau * 2.0))
            hill_pts.append((x, hy))
        draw.polygon(hill_pts + [(width, split_y), (0, split_y)], fill=meadow_col)
        draw.line(hill_pts, fill=ink_soft, width=lw_thin)

        # Fluffy hand-drawn clouds
        for cx_r, cy_r, cr in ((0.20, 0.22, 0.055), (0.62, 0.18, 0.048)):
            ccx, ccy, rad = width * cx_r, height * cy_r, width * cr
            for dx, dy, rm in ((-0.9, 0.1, 0.72), (0.0, -0.22, 0.95), (0.95, 0.12, 0.75)):
                bx, by, br = ccx + dx * rad, ccy + dy * rad, rad * rm
                draw.ellipse([bx - br, by - br, bx + br, by + br], fill=cloud_col, outline=ink_soft, width=lw_thin)

        # Hand-drawn smiling sun (top-right, iconic in Pediatric Ward 3D concept!)
        sun_x, sun_y, sun_r = width * 0.83, height * 0.21, width * 0.068
        for ray_i in range(12):
            ang = (ray_i / 12.0) * math.tau
            r0 = sun_r * 1.15
            r1 = sun_r * 1.55
            draw.line(
                [(sun_x + math.cos(ang) * r0, sun_y + math.sin(ang) * r0),
                 (sun_x + math.cos(ang) * r1, sun_y + math.sin(ang) * r1)],
                fill=ink_soft,
                width=lw_thin,
            )
        draw.ellipse(
            [sun_x - sun_r, sun_y - sun_r, sun_x + sun_r, sun_y + sun_r],
            fill=sun_col,
            outline=ink_soft,
            width=lw_main,
        )
        # Cute eerie smile + eyes on sun
        eye_dx, eye_dy = sun_r * 0.30, -sun_r * 0.15
        er = max(1, int(round(sun_r * 0.08)))
        draw.ellipse([sun_x - eye_dx - er, sun_y + eye_dy - er, sun_x - eye_dx + er, sun_y + eye_dy + er], fill=ink_soft)
        draw.ellipse([sun_x + eye_dx - er, sun_y + eye_dy - er, sun_x + eye_dx + er, sun_y + eye_dy + er], fill=ink_soft)
        draw.arc(
            [sun_x - sun_r * 0.42, sun_y - sun_r * 0.25, sun_x + sun_r * 0.42, sun_y + sun_r * 0.45],
            start=20,
            end=160,
            fill=ink_soft,
            width=lw_thin,
        )

        # Simple faded stylized flower/balloon silhouettes on hill
        for fx_r, fy_r, fcol in ((0.14, 0.56, (214, 134, 130)), (0.38, 0.54, (226, 196, 108)), (0.72, 0.58, (214, 134, 130))):
            fx, fy = width * fx_r, height * fy_r
            fr = width * 0.018
            for p_i in range(5):
                ang = (p_i / 5.0) * math.tau
                px, py = fx + math.cos(ang) * fr, fy + math.sin(ang) * fr
                draw.ellipse([px - fr * 0.65, py - fr * 0.65, px + fr * 0.65, py + fr * 0.65], fill=fcol, outline=ink_soft, width=1)
            draw.ellipse([fx - fr * 0.5, fy - fr * 0.5, fx + fr * 0.5, fy + fr * 0.5], fill=sun_col, outline=ink_soft, width=1)

        # Lower wainscoting strip for pediatric ward
        draw.rectangle([0, split_y, width, height], fill=_mix_rgb(meadow_dark, tile_shadow, 0.45))

        # Horizontal medical gas/outlet rail strip across wall (seen in pediatric concept)
        out_y0 = int(round(split_y - height * 0.08))
        out_y1 = int(round(split_y - height * 0.015))
        draw.rectangle([0, out_y0, width, out_y1], fill=tile_base, outline=ink, width=lw_main)
        draw.line([(0, out_y0 + lw_main), (width, out_y0 + lw_main)], fill=_mix_rgb(tile_base, (250, 252, 246), 0.45), width=lw_thin)
        for ox_i in range(6):
            ox = int(round((ox_i + 0.5) * width / 6.0))
            oy = (out_y0 + out_y1) // 2
            r_port = max(2, int(round(6.0 * scale)))
            draw.ellipse([ox - r_port, oy - r_port, ox + r_port, oy + r_port], fill=plaster_shadow, outline=ink, width=lw_thin)

        # Necrotic cable breach fissures bursting through the cheerful mural!
        fissure_count = max(1, int(round(1 + damage * 2.5)))
        for f_i in range(fissure_count):
            fcx = width * (0.28 + 0.44 * (f_i / max(1, fissure_count))) + rng.uniform(-width * 0.08, width * 0.08)
            fcy = height * rng.uniform(0.24, 0.46)
            _draw_fissure_burst(draw, fcx % width, fcy, width * rng.uniform(0.032, 0.052), ink, stain_color, blood_color, rng, scale)
    else:
        # Upper stained institutional plaster
        draw.rectangle([0, 0, width, split_y], fill=plaster_base)
        # Top ceiling damp/mold darkening
        mold_h = int(round(split_y * 0.35))
        for gy in range(0, mold_h, max(1, int(round(2 * scale)))):
            t = 1.0 - gy / max(1.0, float(mold_h))
            col = _mix_rgb(plaster_base, plaster_shadow, t * grime * 0.68)
            draw.line([(0, gy), (width, gy)], fill=col, width=max(1, int(round(2 * scale))))

        # Peeling plaster patches exposing recessed darker concrete beneath (with top shadow rim & curled highlight lip)
        peel_count = int(round(3 + damage * 6))
        for _ in range(peel_count):
            px = rng.uniform(0.06, 0.94) * width
            py = rng.uniform(0.10, 0.85) * split_y
            rx = rng.uniform(0.025, 0.085) * width
            ry = rng.uniform(0.025, 0.11) * max(1, split_y)
            pts = []
            for i in range(11):
                ang = (i / 11.0) * math.tau
                pts.append((px + math.cos(ang) * rx * rng.uniform(0.65, 1.25), py + math.sin(ang) * ry * rng.uniform(0.65, 1.25)))
            # Recessed dark shadow under top peeling edge
            sh_pts = [(x + max(1.0, 2.0 * scale), y + max(1.5, 3.0 * scale)) for x, y in pts]
            draw.polygon(pts, fill=_mix_rgb(plaster_shadow, ink, 0.35))
            draw.polygon(sh_pts, fill=_mix_rgb(plaster_shadow, plaster_base, 0.25), outline=ink_soft)
            # Curled pale paint lip along bottom-right edge
            draw.line(pts[1:6], fill=_mix_rgb(plaster_base, tile_base, 0.55), width=lw_thin)

        # Hairline plaster fracture cracks
        for _ in range(int(round(4 + damage * 8))):
            x0 = rng.uniform(0.04, 0.96) * width
            y0 = rng.uniform(0.04, 0.85) * split_y
            ang = rng.uniform(0.25 * math.pi, 0.75 * math.pi)
            draw_stone_crack(draw, (x0, y0), ang, 5, max(4.0, width * 0.032), ink_soft, _mix_rgb(plaster_base, tile_base, 0.5), rng, scale=scale * 0.85)

        # 2. Lower Cracked Ceramic Wall Tiles
        tile_h_area = height - split_y
        cell_w = width / float(tile_cols)
        tile_rows = max(2, int(round(tile_h_area / max(4.0, cell_w * 0.92))))
        cell_h = tile_h_area / float(tile_rows)

        draw.rectangle([0, split_y, width, height], fill=ink)
        for r in range(tile_rows):
            for c in range(tile_cols):
                tx0 = int(round(c * cell_w))
                ty0 = int(round(split_y + r * cell_h))
                tx1 = int(round((c + 1) * cell_w))
                ty1 = int(round(split_y + (r + 1) * cell_h))

                # Missing / broken ceramic tile exposing raw concrete mortar
                if rng.random() < damage * 0.13:
                    raw_col = _mix_rgb(plaster_shadow, stain_color, 0.32)
                    draw.rectangle([tx0 + lw_thin, ty0 + lw_thin, tx1 - lw_thin, ty1 - lw_thin], fill=raw_col)
                    if cross_hatching:
                        draw_cross_hatching(
                            draw,
                            (tx0 + 4, ty0 + 4, tx1 - 4, ty1 - 4),
                            ink_soft,
                            spacing=max(5, int(round(7 * scale))),
                            length=max(6, int(round(10 * scale))),
                            seed=seed + r * 31 + c,
                            border_only=False,
                        )
                    continue

                tone = rng.uniform(-0.12, 0.10)
                tcol = _mix_rgb(tile_base, tile_shadow, max(0.0, -tone * 3.0))
                if r >= tile_rows - 2:
                    # Floor baseboard grime darkening
                    tcol = _mix_rgb(tcol, stain_color, grime * 0.28 * ((r - (tile_rows - 3)) / 2.0))

                pad = max(1, int(round(1.8 * scale)))
                draw.rectangle([tx0 + pad, ty0 + pad, tx1 - pad, ty1 - pad], fill=tcol)
                # Glazed ceramic bevel highlight (top/left) & shadow (bottom/right)
                hl = _mix_rgb(tcol, (245, 248, 240), 0.45)
                sh = _mix_rgb(tcol, tile_shadow, 0.55)
                draw.line([(tx0 + pad, ty0 + pad), (tx1 - pad, ty0 + pad)], fill=hl, width=lw_thin)
                draw.line([(tx0 + pad, ty0 + pad), (tx0 + pad, ty1 - pad)], fill=hl, width=lw_thin)
                draw.line([(tx0 + pad, ty1 - pad), (tx1 - pad, ty1 - pad)], fill=sh, width=lw_thin)
                draw.line([(tx1 - pad, ty0 + pad), (tx1 - pad, ty1 - pad)], fill=sh, width=lw_thin)

                # Random diagonal hairline tile crack
                if rng.random() < damage * 0.22:
                    draw_stone_crack(
                        draw,
                        (tx0 + pad + 2, ty0 + rng.uniform(0.18, 0.82) * cell_h),
                        rng.uniform(-0.45, 0.45),
                        3,
                        max(3.0, cell_w * 0.28),
                        ink_soft,
                        hl,
                        rng,
                        scale=scale * 0.65,
                    )

        # Ceramic top cap molding along split_y
        cap_h = max(3, int(round(10 * scale)))
        draw.rectangle([0, split_y - cap_h, width, split_y + 2], fill=_mix_rgb(tile_base, tile_shadow, 0.2), outline=ink, width=lw_main)
        draw.line([(0, split_y - cap_h + lw_thin), (width, split_y - cap_h + lw_thin)], fill=_mix_rgb(tile_base, (245, 248, 242), 0.55), width=lw_thin)

        # Horizontal Corridor Crash Handrail (wooden/steel bumper rail with brackets)
        rail_y = int(round(split_y + tile_h_area * (0.28 if style == "CorridorTiled" else 0.18)))
        rh = max(4, int(round(height * rail_height)))
        r_col = rail_color if style == "CorridorTiled" else _mix_rgb(tile_shadow, (120, 134, 142), 0.55)
        r_hl = _mix_rgb(r_col, (235, 228, 212), 0.42)
        r_sh = _mix_rgb(r_col, ink, 0.45)

        # Drop shadow under rail
        draw.rectangle([0, rail_y + rh, width, rail_y + rh + max(3, int(round(9 * scale)))], fill=_mix_rgb(tile_shadow, ink, 0.42))
        # Brackets
        bracket_count = max(2, tile_cols // 3)
        for b_i in range(bracket_count):
            bx = int(round((b_i + 0.5) * width / bracket_count))
            bw = max(3, int(round(10 * scale)))
            bh = max(4, int(round(14 * scale)))
            draw.rectangle([bx - bw, rail_y + rh - 2, bx + bw, rail_y + rh + bh], fill=_scale_rgb(r_sh, 1.15), outline=ink, width=lw_thin)
        # Main rail bar
        draw.rectangle([0, rail_y, width, rail_y + rh], fill=r_col, outline=ink, width=lw_main)
        draw.line([(0, rail_y + lw_main), (width, rail_y + lw_main)], fill=r_hl, width=max(1, int(round(3 * scale))))
        draw.line([(0, rail_y + rh - lw_main), (width, rail_y + rh - lw_main)], fill=r_sh, width=max(1, int(round(3 * scale))))

    # 3. Vertical rust / water-drip grime streaks (across top & seams)
    drip_count = int(round(6 + grime * 16))
    for _ in range(drip_count):
        dx = rng.uniform(0.02, 0.98) * width
        dy0 = rng.choice([0.0, float(split_y), rng.uniform(0.0, height * 0.45)])
        dlen = rng.uniform(0.08, 0.36) * height
        dw = max(1, int(round(rng.uniform(2.0, 5.5) * scale)))
        is_blood = style == "OperatingTiled" and rng.random() < 0.35
        dcol = blood_color if is_blood else _mix_rgb(stain_color, plaster_shadow, rng.uniform(0.15, 0.55))
        draw_wobbly_line(draw, (dx, dy0), (dx + rng.uniform(-6, 6) * scale, min(height, dy0 + dlen)), dcol, width=dw, segments=8, jitter=max(1.0, 2.0 * scale), rng=rng)

    # Baseboard trim along very bottom
    base_h = max(4, int(round(height * 0.045)))
    draw.rectangle([0, height - base_h, width, height], fill=_mix_rgb(plaster_shadow, ink, 0.45), outline=ink, width=lw_main)

    if cross_hatching:
        # Subtle shadow hatching along top ceiling line & bottom baseboard
        draw_cross_hatching(
            draw,
            (0, 0, width, max(8, int(round(height * 0.06)))),
            ink_soft,
            spacing=max(6, int(round(11 * scale))),
            length=max(8, int(round(14 * scale))),
            seed=seed + 71,
            border_only=False,
        )
        draw_cross_hatching(
            draw,
            (0, max(0, height - base_h - int(round(height * 0.06))), width, height - base_h),
            ink_soft,
            spacing=max(6, int(round(11 * scale))),
            length=max(8, int(round(14 * scale))),
            seed=seed + 72,
            border_only=False,
        )

    return {"out": pil_to_color_array(img)}


SPEC = NodeTypeSpec(
    type_name="HospitalTileWall",
    category="Stylized",
    header_color=(112, 138, 126),
    inputs=(
        PortDef("bg", "Background", "color"),
        PortDef("plaster_base", "Plaster Base", "color"),
        PortDef("plaster_shadow", "Plaster Shadow", "color"),
        PortDef("tile_base", "Tile Base", "color"),
        PortDef("tile_shadow", "Tile Shadow", "color"),
        PortDef("rail_color", "Rail Color", "color"),
        PortDef("stain_color", "Stain Color", "color"),
        PortDef("blood_color", "Blood Color", "color"),
        PortDef("ink", "Ink", "color"),
        PortDef("ink_soft", "Soft Ink", "color"),
    ),
    outputs=(PortDef("out", "Color", "color"),),
    params=(
        ParamDef("style", "Wall Style", "choice", "CorridorTiled", choices=("CorridorTiled", "PediatricMural", "OperatingTiled")),
        ParamDef("tile_cols", "Tile Columns", "int", 10, 4, 24, 1),
        ParamDef("tile_split", "Tile Height Ratio", "float", 0.50, 0.25, 0.82, 0.02),
        ParamDef("rail_height", "Rail Height", "float", 0.055, 0.02, 0.12, 0.005),
        ParamDef("damage", "Damage & Cracks", "float", 0.48, 0.0, 1.0, 0.05),
        ParamDef("grime", "Grime & Drips", "float", 0.55, 0.0, 1.0, 0.05),
        ParamDef("cross_hatching", "Cross Hatching", "bool", True),
        ParamDef("seed", "Seed", "int", 404, 0, 99999, 1),
    ),
    evaluator=eval_hospital_tile_wall,
    edition="paid",
)
