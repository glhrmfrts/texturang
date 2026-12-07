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
    _draw_iron_rivet,
    _mix_rgb,
    _scale_rgb,
    draw_cross_hatching,
    draw_wobbly_line,
)


def _draw_beveled_bar(
    draw: ImageDraw.ImageDraw,
    rect: Tuple[int, int, int, int],
    fill: RGB,
    light: RGB,
    dark: RGB,
    ink: RGB,
    scale: float,
    rng: random.Random,
    horizontal_grain: bool = True,
) -> None:
    x0, y0, x1, y1 = rect
    if x1 <= x0 or y1 <= y0:
        return
    draw.rectangle([x0, y0, x1, y1], fill=fill)
    bw = max(1, int(round(3 * scale)))
    hl = max(1, int(round(2.5 * scale)))
    draw.rectangle([x0, y0, x1, min(y1, y0 + hl)], fill=_mix_rgb(fill, light, 0.55))
    draw.rectangle([x0, y0, min(x1, x0 + hl), y1], fill=_mix_rgb(fill, light, 0.45))
    draw.rectangle([x0, max(y0, y1 - hl - 1), x1, y1], fill=_mix_rgb(fill, dark, 0.65))
    draw.rectangle([max(x0, x1 - hl - 1), y0, x1, y1], fill=_mix_rgb(fill, dark, 0.55))

    # Wood grain lines
    if horizontal_grain:
        for i in range(1, 4):
            gy = y0 + int((y1 - y0) * (i / 4.0))
            draw_wobbly_line(draw, (x0 + 3, gy), (x1 - 3, gy), dark if i % 2 == 1 else light, width=max(1, int(round(1.2 * scale))), segments=8, jitter=1.0 * scale, rng=rng)
    else:
        for i in range(1, 4):
            gx = x0 + int((x1 - x0) * (i / 4.0))
            draw_wobbly_line(draw, (gx, y0 + 3), (gx, y1 - 3), dark if i % 2 == 1 else light, width=max(1, int(round(1.2 * scale))), segments=8, jitter=1.0 * scale, rng=rng)

    draw_wobbly_line(draw, (x0, y0), (x1, y0), ink, width=bw, segments=8, jitter=0.7 * scale, rng=rng)
    draw_wobbly_line(draw, (x1, y0), (x1, y1), ink, width=bw, segments=8, jitter=0.7 * scale, rng=rng)
    draw_wobbly_line(draw, (x1, y1), (x0, y1), ink, width=bw, segments=8, jitter=0.7 * scale, rng=rng)
    draw_wobbly_line(draw, (x0, y1), (x0, y0), ink, width=bw, segments=8, jitter=0.7 * scale, rng=rng)


def eval_medieval_timber_panel(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders hand-inked dark-fantasy medieval timber panels for 3D props:
    - CrateZBrace: Slatted supply crate with outer frame, diagonal Z-brace & nails
    - PaneledDoor: Heavy tavern entrance door with recessed panels, iron strap hinges & brass ring handle
    - CabinetFront: Back-bar tavern cabinetry with inset door panels & twin brass/iron pulls
    """
    wood_base = _arr_to_mean_rgb(inputs.get("wood_base"), (132, 86, 48))
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (194, 140, 82))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (60, 36, 22))
    iron_base = _arr_to_mean_rgb(inputs.get("iron_base"), (66, 72, 86))
    brass_base = _arr_to_mean_rgb(inputs.get("brass_base"), (188, 134, 46))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (20, 16, 20))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (46, 36, 34))

    style = str(params.get("style", "CrateZBrace"))
    frame_width = max(14, min(96, int(params.get("frame_width", 46))))
    slats = max(3, min(12, int(params.get("slats", 5))))
    iron_hardware = bool(params.get("iron_hardware", True))
    cross_hatching = bool(params.get("cross_hatching", True))
    seed = int(params.get("seed", 909))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), wood_base)

    draw = ImageDraw.Draw(img)
    rng = random.Random(seed)
    scale = (width + height) / 1024.0
    fw = max(6, int(round(frame_width * scale)))
    bw = max(1, int(round(3 * scale)))
    iron_light = _mix_rgb(iron_base, (190, 204, 226), 0.45)
    brass_light = _mix_rgb(brass_base, (255, 236, 152), 0.55)
    brass_dark = _scale_rgb(brass_base, 0.55)

    if style == "CrateZBrace":
        # 1. Inner slatted wood boards
        ix0, iy0, ix1, iy1 = fw, fw, width - fw, height - fw
        slat_h = (iy1 - iy0) / float(slats)
        for s in range(slats):
            sy0 = int(round(iy0 + s * slat_h))
            sy1 = int(round(iy0 + (s + 1) * slat_h))
            tone = ((s % 2) * 0.16) + rng.uniform(-0.08, 0.08)
            scol = _mix_rgb(wood_base, wood_dark, 0.18 + max(0.0, -tone))
            if tone > 0:
                scol = _mix_rgb(scol, wood_light, tone)
            draw.rectangle([ix0, sy0, ix1, sy1], fill=scol)
            draw.line([(ix0, sy0 + 1), (ix1, sy0 + 1)], fill=_mix_rgb(scol, wood_light, 0.4), width=max(1, int(round(1.5 * scale))))
            draw.line([(ix0, sy1 - 1), (ix1, sy1 - 1)], fill=wood_dark, width=max(1, int(round(2 * scale))))
            # Grain waves
            for g in range(3):
                gy = sy0 + int((sy1 - sy0) * ((g + 1) / 4.0))
                draw_wobbly_line(draw, (ix0 + 2, gy), (ix1 - 2, gy), wood_dark if g % 2 == 0 else _mix_rgb(scol, wood_light, 0.35), width=max(1, int(round(1.2 * scale))), segments=8, jitter=1.5 * scale, rng=rng)
            if s > 0:
                draw_wobbly_line(draw, (ix0, sy0), (ix1, sy0), ink, width=max(1, int(round(2.5 * scale))), segments=10, jitter=0.9 * scale, rng=rng)

        # Recessed inner shadow along frame border
        sh = max(3, int(round(8 * scale)))
        draw.rectangle([ix0, iy0, ix1, iy0 + sh], fill=_scale_rgb(wood_dark, 0.65))
        draw.rectangle([ix0, iy0, ix0 + sh, iy1], fill=_scale_rgb(wood_dark, 0.72))
        if cross_hatching:
            draw_cross_hatching(draw, (ix0, iy0, ix1, iy1), color=ink_soft, spacing=max(4, int(round(9 * scale))), length=max(3, int(round(8 * scale))), width=1, border_only=True, border_thickness=max(6, int(round(14 * scale))))

        # 2. Diagonal Z-brace plank (bottom-left to top-right)
        brace_w = max(8, int(round(fw * 0.82)))
        p0 = (float(ix0 + 4), float(iy1 - 4))
        p1 = (float(ix1 - 4), float(iy0 + 4))
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        ln = max(1.0, math.hypot(dx, dy))
        nx, ny = (-dy / ln) * (brace_w * 0.5), (dx / ln) * (brace_w * 0.5)

        # Drop shadow under diagonal brace
        sh_off = max(2, int(round(6 * scale)))
        sh_poly = [
            (p0[0] + nx + sh_off, p0[1] + ny + sh_off),
            (p1[0] + nx + sh_off, p1[1] + ny + sh_off),
            (p1[0] - nx + sh_off, p1[1] - ny + sh_off),
            (p0[0] - nx + sh_off, p0[1] - ny + sh_off),
        ]
        draw.polygon(sh_poly, fill=_scale_rgb(wood_dark, 0.6))

        b_poly = [
            (p0[0] + nx, p0[1] + ny),
            (p1[0] + nx, p1[1] + ny),
            (p1[0] - nx, p1[1] - ny),
            (p0[0] - nx, p0[1] - ny),
        ]
        brace_col = _mix_rgb(wood_base, wood_light, 0.14)
        draw.polygon(b_poly, fill=brace_col)
        # Highlight & shadow along diagonal edges
        draw.line([b_poly[0], b_poly[1]], fill=_mix_rgb(brace_col, wood_light, 0.55), width=max(1, int(round(3 * scale))))
        draw.line([b_poly[2], b_poly[3]], fill=wood_dark, width=max(1, int(round(3 * scale))))
        # Grain along diagonal
        for t in (-0.35, 0.0, 0.35):
            draw_wobbly_line(
                draw,
                (p0[0] + nx * t, p0[1] + ny * t),
                (p1[0] + nx * t, p1[1] + ny * t),
                wood_dark if t <= 0 else wood_light,
                width=max(1, int(round(1.3 * scale))),
                segments=10,
                jitter=1.2 * scale,
                rng=rng,
            )
        draw_wobbly_line(draw, b_poly[0], b_poly[1], ink, width=bw, segments=10, jitter=0.9 * scale, rng=rng)
        draw_wobbly_line(draw, b_poly[2], b_poly[3], ink, width=bw, segments=10, jitter=0.9 * scale, rng=rng)

        # 3. Heavy outer crate frame (left, right, top, bottom rails)
        frame_col = _mix_rgb(wood_base, wood_light, 0.08)
        _draw_beveled_bar(draw, (0, fw, fw, height - fw), frame_col, wood_light, wood_dark, ink, scale, rng, horizontal_grain=False)
        _draw_beveled_bar(draw, (width - fw, fw, width, height - fw), frame_col, wood_light, wood_dark, ink, scale, rng, horizontal_grain=False)
        _draw_beveled_bar(draw, (0, 0, width, fw), frame_col, wood_light, wood_dark, ink, scale, rng, horizontal_grain=True)
        _draw_beveled_bar(draw, (0, height - fw, width, height), frame_col, wood_light, wood_dark, ink, scale, rng, horizontal_grain=True)

        # 4. Corner iron nails / rivets
        if iron_hardware:
            pad = fw // 2
            r = max(2, int(round(4 * scale)))
            for cx, cy in (
                (pad, pad),
                (width - pad, pad),
                (pad, height - pad),
                (width - pad, height - pad),
                (pad + int(round(16 * scale)), pad),
                (width - pad - int(round(16 * scale)), pad),
                (pad + int(round(16 * scale)), height - pad),
                (width - pad - int(round(16 * scale)), height - pad),
            ):
                _draw_iron_rivet(draw, cx, cy, r, iron_base, iron_light, ink, scale=1.0)

    elif style == "PaneledDoor":
        # Heavy gothic medieval tavern door (recessed panels + stiles/rails + iron hinges + brass knob/ring)
        # 1. Base recessed panel plank background
        draw.rectangle([0, 0, width, height], fill=_mix_rgb(wood_base, wood_dark, 0.22))
        plank_cnt = max(4, slats)
        pw = width / float(plank_cnt)
        for p in range(plank_cnt):
            px0 = int(round(p * pw))
            px1 = int(round((p + 1) * pw))
            pcol = _mix_rgb(wood_base, wood_dark, 0.16 + (p % 2) * 0.10)
            draw.rectangle([px0, 0, px1, height], fill=pcol)
            for g in range(3):
                gx = px0 + int((px1 - px0) * ((g + 1) / 4.0))
                draw_wobbly_line(draw, (gx, 4), (gx, height - 4), wood_dark if g % 2 == 0 else _mix_rgb(pcol, wood_light, 0.3), width=max(1, int(round(1.2 * scale))), segments=10, jitter=1.4 * scale, rng=rng)
            if p > 0:
                draw_wobbly_line(draw, (px0, 0), (px0, height), ink, width=max(1, int(round(2 * scale))), segments=10, jitter=0.8 * scale, rng=rng)

        # 2. Outer stiles & horizontal rails (top, mid lock-rail, bottom kick-rail)
        stile_w = max(fw, int(round(56 * scale)))
        rail_h = max(fw, int(round(52 * scale)))
        mid_y0 = int(height * 0.44)
        mid_y1 = mid_y0 + rail_h
        frame_col = _mix_rgb(wood_base, wood_light, 0.12)

        # Inset shadows around the 2 recessed panels
        sh = max(3, int(round(8 * scale)))
        for (py0, py1) in ((rail_h, mid_y0), (mid_y1, height - rail_h)):
            draw.rectangle([stile_w, py0, width - stile_w, py0 + sh], fill=_scale_rgb(wood_dark, 0.55))
            draw.rectangle([stile_w, py0, stile_w + sh, py1], fill=_scale_rgb(wood_dark, 0.65))
            if cross_hatching:
                draw_cross_hatching(draw, (stile_w, py0, width - stile_w, py1), color=ink_soft, spacing=max(4, int(round(10 * scale))), length=max(3, int(round(7 * scale))), width=1, border_only=True, border_thickness=max(6, int(round(12 * scale))))
            # Raised inner molding frame inside panel
            m_pad = max(6, int(round(14 * scale)))
            if (width - 2 * stile_w - 2 * m_pad) > 16 and (py1 - py0 - 2 * m_pad) > 16:
                draw.rectangle([stile_w + m_pad, py0 + m_pad, width - stile_w - m_pad, py1 - m_pad], outline=wood_light, width=max(1, int(round(2 * scale))))
                draw.rectangle([stile_w + m_pad - 2, py0 + m_pad - 2, width - stile_w - m_pad - 2, py1 - m_pad - 2], outline=ink, width=max(1, int(round(2 * scale))))

        _draw_beveled_bar(draw, (0, 0, stile_w, height), frame_col, wood_light, wood_dark, ink, scale, rng, horizontal_grain=False)
        _draw_beveled_bar(draw, (width - stile_w, 0, width, height), frame_col, wood_light, wood_dark, ink, scale, rng, horizontal_grain=False)
        _draw_beveled_bar(draw, (0, 0, width, rail_h), frame_col, wood_light, wood_dark, ink, scale, rng, horizontal_grain=True)
        _draw_beveled_bar(draw, (stile_w, mid_y0, width - stile_w, mid_y1), frame_col, wood_light, wood_dark, ink, scale, rng, horizontal_grain=True)
        _draw_beveled_bar(draw, (0, height - rail_h, width, height), frame_col, wood_light, wood_dark, ink, scale, rng, horizontal_grain=True)

        # 3. Forged wrought-iron strap hinges & brass doorknob/ring
        if iron_hardware:
            strap_len = int(width * 0.44)
            strap_h = max(10, int(round(24 * scale)))
            for hy in (int(height * 0.18), int(height * 0.78)):
                sy0, sy1 = hy - strap_h // 2, hy + strap_h // 2
                # Shadow
                draw.rectangle([0, sy1, strap_len, sy1 + max(2, int(round(4 * scale)))], fill=_scale_rgb(wood_dark, 0.5))
                # Strap body + tapered gothic spear tip
                tip_x = strap_len + int(round(22 * scale))
                poly = [(0, sy0), (strap_len, sy0), (tip_x, hy), (strap_len, sy1), (0, sy1)]
                draw.polygon(poly, fill=iron_base, outline=ink)
                draw.line([(0, sy0 + 2), (strap_len, sy0 + 2)], fill=iron_light, width=max(1, int(round(2 * scale))))
                draw.polygon(poly, outline=ink)
                # Rivets along hinge
                for rx in (int(stile_w * 0.5), int(strap_len * 0.48), int(strap_len * 0.85)):
                    _draw_iron_rivet(draw, rx, hy, max(2, int(round(4 * scale))), iron_base, iron_light, ink, scale=1.0)

            # Brass handle escutcheon & ring knob on right lock-stile
            kx = width - stile_w // 2
            ky = (mid_y0 + mid_y1) // 2
            esc_rx = max(6, int(round(14 * scale)))
            esc_ry = max(10, int(round(28 * scale)))
            draw.ellipse([kx - esc_rx, ky - esc_ry, kx + esc_rx, ky + esc_ry], fill=iron_base, outline=ink, width=bw)
            kr = max(5, int(round(12 * scale)))
            draw.ellipse([kx - kr + 2, ky - kr + 2, kx + kr + 2, ky + kr + 2], fill=ink)
            draw.ellipse([kx - kr, ky - kr, kx + kr, ky + kr], fill=brass_base, outline=ink, width=bw)
            draw.ellipse([kx - kr * 0.55, ky - kr * 0.55, kx + kr * 0.15, ky + kr * 0.15], fill=brass_light)

    else:  # CabinetFront (back-bar twin cabinet doors with pulls)
        # 2 side-by-side inset cabinet doors inside outer frame
        outer_w = max(8, int(round(fw * 0.65)))
        mid_x = width // 2
        gap = max(3, int(round(6 * scale)))

        # Outer carcass
        draw.rectangle([0, 0, width, height], fill=wood_dark)
        _draw_beveled_bar(draw, (0, 0, width, outer_w), wood_base, wood_light, wood_dark, ink, scale, rng, True)
        _draw_beveled_bar(draw, (0, height - outer_w, width, height), wood_base, wood_light, wood_dark, ink, scale, rng, True)
        _draw_beveled_bar(draw, (0, outer_w, outer_w, height - outer_w), wood_base, wood_light, wood_dark, ink, scale, rng, False)
        _draw_beveled_bar(draw, (width - outer_w, outer_w, width, height - outer_w), wood_base, wood_light, wood_dark, ink, scale, rng, False)

        # Two cabinet doors
        door_rects = [
            (outer_w + gap, outer_w + gap, mid_x - gap // 2, height - outer_w - gap),
            (mid_x + gap // 2, outer_w + gap, width - outer_w - gap, height - outer_w - gap),
        ]
        for idx, (dx0, dy0, dx1, dy1) in enumerate(door_rects):
            door_col = _mix_rgb(wood_base, wood_light, 0.08 if idx == 0 else 0.02)
            _draw_beveled_bar(draw, (dx0, dy0, dx1, dy1), door_col, wood_light, wood_dark, ink, scale, rng, horizontal_grain=False)
            # Recessed inner panel
            pad = max(8, int(round(22 * scale)))
            px0, py0, px1, py1 = dx0 + pad, dy0 + pad, dx1 - pad, dy1 - pad
            if px1 > px0 + 8 and py1 > py0 + 8:
                in_col = _mix_rgb(wood_base, wood_dark, 0.24)
                draw.rectangle([px0, py0, px1, py1], fill=in_col, outline=ink, width=max(1, int(round(2.5 * scale))))
                draw.line([(px0 + 2, py0 + 2), (px1 - 2, py0 + 2)], fill=wood_dark, width=max(1, int(round(3 * scale))))
                draw.line([(px0 + 2, py1 - 2), (px1 - 2, py1 - 2)], fill=wood_light, width=max(1, int(round(2 * scale))))
                if cross_hatching:
                    draw_cross_hatching(draw, (px0, py0, px1, py1), color=ink_soft, spacing=max(4, int(round(9 * scale))), length=max(3, int(round(7 * scale))), width=1, border_only=True, border_thickness=max(5, int(round(10 * scale))))

            # Brass/iron drawer pull near center divider
            if iron_hardware:
                pull_x = (dx1 - max(8, int(round(14 * scale)))) if idx == 0 else (dx0 + max(8, int(round(14 * scale))))
                pull_y = (dy0 + dy1) // 2
                pr = max(3, int(round(7 * scale)))
                draw.ellipse([pull_x - pr + 1, pull_y - pr + 2, pull_x + pr + 1, pull_y + pr + 2], fill=ink)
                draw.ellipse([pull_x - pr, pull_y - pr, pull_x + pr, pull_y + pr], fill=brass_base, outline=ink, width=max(1, int(round(2 * scale))))
                draw.ellipse([pull_x - pr * 0.4, pull_y - pr * 0.4, pull_x + pr * 0.2, pull_y + pr * 0.2], fill=brass_light)

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="MedievalTimberPanel",
    category="Stylized",
    header_color=(142, 86, 48),
    inputs=(
        PortDef("bg", "Background", "color"),
        PortDef("wood_base", "Wood Base", "color"),
        PortDef("wood_light", "Wood Light", "color"),
        PortDef("wood_dark", "Wood Dark", "color"),
        PortDef("iron_base", "Iron Hardware", "color"),
        PortDef("brass_base", "Brass Handle", "color"),
        PortDef("ink", "Ink Outline", "color"),
        PortDef("ink_soft", "Ink Soft", "color"),
    ),
    outputs=(PortDef("out", "Out", "color"),),
    params=(
        ParamDef(
            "style",
            "Panel Style",
            "choice",
            "CrateZBrace",
            choices=("CrateZBrace", "PaneledDoor", "CabinetFront"),
        ),
        ParamDef("frame_width", "Frame Width", "int", 46, 14, 96, 2),
        ParamDef("slats", "Inner Slats", "int", 5, 3, 12, 1),
        ParamDef("iron_hardware", "Hardware / Nails", "bool", True),
        ParamDef("cross_hatching", "Cross-Hatching", "bool", True),
        ParamDef("seed", "Seed", "int", 909, 1, 9999, 1),
    ),
    evaluator=eval_medieval_timber_panel,
    edition="paid",
)
