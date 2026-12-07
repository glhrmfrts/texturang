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


def eval_uniform_worn_timber(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders uniform (non-grid) well-worn warm timber with flowing organic wood grain,
    annular knots, hand-inked crease splits/checks, chipped bevels, surface battle notches,
    and subtle cross-hatching in crevice recesses.
    """
    wood_base = _arr_to_mean_rgb(inputs.get("wood_base"), (118, 62, 34))
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (220, 156, 96))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (68, 34, 20))
    wood_warm = _arr_to_mean_rgb(inputs.get("wood_warm"), (168, 98, 48))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 14, 26))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (34, 24, 40))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), wood_base)

    draw = ImageDraw.Draw(img)
    scale_x = width / 512.0
    scale_y = height / 512.0
    scale = (scale_x + scale_y) * 0.5

    grain_density = max(6, int(params.get("grain_density", 24)))
    grain_waviness = float(params.get("grain_waviness", 8.0)) * scale_y
    knot_count = max(0, min(6, int(params.get("knots", 2))))
    split_count = max(0, min(12, int(params.get("splits", 4))))
    notch_count = max(0, min(20, int(params.get("notches", 6))))
    bevel_w = max(0, int(round(int(params.get("bevel_width", 8)) * scale)))
    chip_bevels = bool(params.get("chip_bevels", True))
    cross_hatching = bool(params.get("cross_hatching", True))
    wear_polish = float(params.get("wear_polish", 0.40))
    seed = int(params.get("seed", 404))
    rng = random.Random(seed)

    # 1. Hand-rubbed warm polished wear zones
    if wear_polish > 0.05:
        wear_patches = [
            (width * 0.45, height * 0.50, width * 0.35, height * 0.28),
            (width * 0.70, height * 0.35, width * 0.25, height * 0.20),
        ]
        for wx, wy, rx, ry in wear_patches:
            steps = 8
            for s in range(steps, 0, -1):
                frac = s / steps
                cur_rx = rx * frac
                cur_ry = ry * frac
                t = (1.0 - frac) * wear_polish
                p_col = _mix_rgb(wood_base, wood_warm, t * 0.7)
                if frac < 0.4:
                    p_col = _mix_rgb(p_col, wood_light, (0.4 - frac) / 0.4 * wear_polish * 0.6)
                draw.ellipse(
                    [(wx - cur_rx, wy - cur_ry), (wx + cur_rx, wy + cur_ry)],
                    fill=p_col,
                )

    # 2. Knots positions
    knots: List[Tuple[float, float, float, float]] = []
    if knot_count > 0:
        margin = max(40, int(round(60 * scale)))
        step_knot_x = (width - margin * 2) / max(1, knot_count)
        for k in range(knot_count):
            kx = margin + step_knot_x * (k + 0.5) + rng.uniform(-20, 20) * scale_x
            ky = rng.uniform(height * 0.25, height * 0.75)
            krx = rng.uniform(22, 38) * scale_x
            kry = rng.uniform(14, 24) * scale_y
            knots.append((kx, ky, krx, kry))

    # 3. Flowing continuous wood grain
    step_x = max(2, int(round(12 * scale_x)))
    freq = 0.018 / max(0.1, scale_x)
    for g in range(grain_density + 1):
        base_y = g * (height / max(1, grain_density))
        pts: List[Tuple[float, float]] = []
        phase_shift = (g * 1.37) % math.tau
        for x in range(0, width + step_x, step_x):
            wave = math.sin(x * freq + phase_shift) * grain_waviness
            cur_y = base_y + wave
            for kx, ky, krx, kry in knots:
                dx = x - kx
                dy = base_y - ky
                dist = math.hypot(dx / krx, dy / kry)
                if dist < 2.4:
                    sign = 1.0 if dy >= 0 else -1.0
                    cur_y += (2.4 - dist) * kry * sign * 0.75
            pts.append((float(x), float(cur_y)))

        lw = max(1, int(round((2 if g % 3 == 0 else 1) * scale)))
        if g % 4 == 0:
            grain_col = _mix_rgb(wood_dark, ink_soft, 0.40)
        elif g % 2 == 0:
            grain_col = wood_dark
        else:
            grain_col = _mix_rgb(wood_base, wood_warm, 0.65)
        draw.line(pts, fill=grain_col, width=lw, joint="curve")

    # 4. Wood knots (annular whorls & core)
    for kx, ky, krx, kry in knots:
        for ring_idx in range(4, 0, -1):
            r_scale = ring_idx / 4.0
            rx = krx * r_scale
            ry = kry * r_scale
            r_col = _mix_rgb(wood_dark, wood_warm, (ring_idx % 2) * 0.5)
            draw.ellipse([(kx - rx, ky - ry), (kx + rx, ky + ry)], outline=r_col, width=max(1, int(round(1.5 * scale))))
        core_rx = krx * 0.35
        core_ry = kry * 0.35
        draw.ellipse([(kx - core_rx, ky - core_ry), (kx + core_rx, ky + core_ry)], fill=_scale_rgb(wood_dark, 0.7), outline=ink, width=max(1, int(round(2 * scale))))
        draw.arc([(kx - core_rx + 1, ky - core_ry + 1), (kx + core_rx - 1, ky + core_ry - 1)], start=160, end=320, fill=wood_light, width=max(1, int(round(1.5 * scale))))
        for _ in range(rng.randint(2, 4)):
            ang = rng.uniform(0, math.tau)
            r_len = rng.uniform(core_rx * 1.2, krx * 1.2)
            p_end = (kx + math.cos(ang) * r_len, ky + math.sin(ang) * r_len)
            draw_wobbly_line(draw, (kx, ky), p_end, color=ink, width=max(1, int(round(1.5 * scale))), jitter=0.5 * scale, rng=rng)

    # 5. Hand-inked timber splits (drying checks / cracks)
    for _ in range(split_count):
        sx = rng.uniform(width * 0.1, width * 0.8)
        sy = rng.uniform(height * 0.1, height * 0.9)
        split_len = rng.uniform(40 * scale, 120 * scale)
        split_pts = [(sx, sy)]
        curr_x, curr_y = sx, sy
        steps = rng.randint(5, 9)
        step_dist = split_len / steps
        for _ in range(steps):
            curr_x += step_dist * rng.uniform(0.8, 1.2)
            curr_y += rng.uniform(-4, 4) * scale_y
            split_pts.append((curr_x, curr_y))

        sh_pts = [(x, y + max(1, int(round(2 * scale)))) for x, y in split_pts]
        draw.line(sh_pts, fill=wood_dark, width=max(2, int(round(3 * scale))))
        draw.line(split_pts, fill=ink, width=max(1, int(round(2 * scale))))
        hl_pts = [(x, y - max(1, int(round(1.5 * scale)))) for x, y in split_pts]
        draw.line(hl_pts, fill=wood_light, width=max(1, int(round(1.2 * scale))))

        if cross_hatching:
            bx0 = int(min(p[0] for p in split_pts))
            bx1 = int(max(p[0] for p in split_pts))
            by0 = int(min(p[1] for p in split_pts)) - 4
            by1 = int(max(p[1] for p in split_pts)) + 4
            draw_cross_hatching(
                draw,
                (bx0, by0, bx1, by1),
                color=ink_soft,
                spacing=max(3, int(round(6 * scale))),
                length=max(3, int(round(7 * scale))),
                width=1,
            )

    # 6. Surface notches & battle gouges
    for _ in range(notch_count):
        nx = rng.uniform(width * 0.08, width * 0.92)
        ny = rng.uniform(height * 0.08, height * 0.92)
        n_len = rng.uniform(8 * scale, 22 * scale)
        ang = rng.uniform(-0.6, 0.6)
        n_end = (nx + math.cos(ang) * n_len, ny + math.sin(ang) * n_len)
        draw.line([(nx, ny), n_end], fill=ink, width=max(1, int(round(2 * scale))))
        hl_end = (n_end[0], n_end[1] - max(1, int(round(1.5 * scale))))
        draw.line([(nx, ny - max(1, int(round(1.5 * scale)))), hl_end], fill=wood_light, width=max(1, int(round(1.2 * scale))))

    # 7. Outer chipped bevel & bold ink boundary
    if bevel_w > 0:
        w_contour = max(2, int(round(3 * scale)))
        for i in range(bevel_w):
            t = 1.0 - (i / bevel_w)
            hl = _mix_rgb(wood_base, wood_light, 0.75 * t)
            draw.line([(i, i), (width - i, i)], fill=hl, width=1)
            draw.line([(i, i), (i, height - i)], fill=hl, width=1)

        for i in range(bevel_w):
            t = 1.0 - (i / bevel_w)
            sh = _mix_rgb(wood_base, wood_dark, 0.85 * t)
            draw.line([(i, height - 1 - i), (width - i, height - 1 - i)], fill=sh, width=1)
            draw.line([(width - 1 - i, i), (width - 1 - i, height - i)], fill=sh, width=1)

        draw.line([(bevel_w, bevel_w), (width - bevel_w, bevel_w)], fill=ink_soft, width=1)
        draw.line([(bevel_w, height - bevel_w), (width - bevel_w, height - bevel_w)], fill=ink_soft, width=1)

        if chip_bevels:
            for _ in range(rng.randint(3, 7)):
                side = rng.choice(["top", "bottom", "left", "right"])
                cw_chip = rng.randint(int(6 * scale), int(16 * scale))
                cd_chip = rng.randint(int(3 * scale), int(bevel_w * 0.9))
                if side == "top":
                    cx = rng.randint(30, width - 30)
                    poly = [(cx - cw_chip, 0), (cx, cd_chip), (cx + cw_chip, 0)]
                    draw.polygon(poly, fill=wood_dark)
                    draw.line([(cx - cw_chip, 0), (cx, cd_chip)], fill=wood_light, width=1)
                elif side == "bottom":
                    cx = rng.randint(30, width - 30)
                    poly = [(cx - cw_chip, height), (cx, height - cd_chip), (cx + cw_chip, height)]
                    draw.polygon(poly, fill=ink)
                    draw.line([(cx - cw_chip, height), (cx, height - cd_chip)], fill=wood_light, width=1)
                elif side == "left":
                    cy = rng.randint(30, height - 30)
                    poly = [(0, cy - cw_chip), (cd_chip, cy), (0, cy + cw_chip)]
                    draw.polygon(poly, fill=wood_dark)
                    draw.line([(0, cy - cw_chip), (cd_chip, cy)], fill=wood_light, width=1)
                elif side == "right":
                    cy = rng.randint(30, height - 30)
                    poly = [(width, cy - cw_chip), (width - cd_chip, cy), (width, cy + cw_chip)]
                    draw.polygon(poly, fill=ink)
                    draw.line([(width, cy - cw_chip), (width - cd_chip, cy)], fill=wood_light, width=1)

        draw_wobbly_line(draw, (0, 0), (width, 0), color=ink, width=w_contour, jitter=0.8 * scale, rng=rng)
        draw_wobbly_line(draw, (width, 0), (width, height), color=ink, width=w_contour, jitter=0.8 * scale, rng=rng)
        draw_wobbly_line(draw, (width, height), (0, height), color=ink, width=w_contour, jitter=0.8 * scale, rng=rng)
        draw_wobbly_line(draw, (0, height), (0, 0), color=ink, width=w_contour, jitter=0.8 * scale, rng=rng)

        if cross_hatching:
            draw_cross_hatching(
                draw,
                (0, 0, width, height),
                color=ink_soft,
                spacing=max(3, int(round(8 * scale))),
                length=max(3, int(round(10 * scale))),
                width=max(1, int(round(scale))),
                border_only=True,
                border_thickness=bevel_w + max(2, int(round(6 * scale))),
            )

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="UniformWornTimber",
        category="Stylized",
        header_color=(158, 92, 48),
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
            ParamDef("grain_density", "Grain Density", "int", 24, 6, 64, 2),
            ParamDef("grain_waviness", "Grain Waviness", "float", 8.0, 0.0, 30.0, 1.0),
            ParamDef("knots", "Knots", "int", 2, 0, 6, 1),
            ParamDef("splits", "Timber Splits", "int", 4, 0, 12, 1),
            ParamDef("notches", "Gouge Notches", "int", 6, 0, 20, 1),
            ParamDef("bevel_width", "Bevel Width", "int", 8, 0, 32, 1),
            ParamDef("chip_bevels", "Chip Bevels", "bool", True),
            ParamDef("cross_hatching", "Cross-Hatching", "bool", True),
            ParamDef("wear_polish", "Wear Polish", "float", 0.40, 0.0, 1.0, 0.05),
            ParamDef("seed", "Seed", "int", 404, 1, 9999, 1),
        ),
        evaluator=eval_uniform_worn_timber,
        edition="paid",
    )
