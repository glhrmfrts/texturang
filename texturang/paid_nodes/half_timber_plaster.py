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
    draw_cross_hatching,
    draw_stone_crack,
    draw_wobbly_line,
    tileable_fbm,
)


def _draw_timber_beam(
    draw: ImageDraw.ImageDraw,
    rect: Tuple[int, int, int, int],
    wood_base: RGB,
    wood_light: RGB,
    wood_dark: RGB,
    ink: RGB,
    ink_soft: RGB,
    horizontal: bool,
    scale: float,
    rng: random.Random,
) -> None:
    x0, y0, x1, y1 = rect
    if x1 <= x0 or y1 <= y0:
        return
    draw.rectangle([x0, y0, x1, y1], fill=wood_base)
    bw = max(1, int(round(3 * scale)))
    hl_w = max(1, int(round(2 * scale)))

    # Bevels
    if horizontal:
        draw.rectangle([x0, y0, x1, min(y1, y0 + hl_w + 1)], fill=_mix_rgb(wood_base, wood_light, 0.55))
        draw.rectangle([x0, max(y0, y1 - hl_w - 2), x1, y1], fill=_mix_rgb(wood_base, wood_dark, 0.65))
        # Subtle grain lines along beam
        span_y = max(1, y1 - y0)
        for i in range(1, 4):
            gy = y0 + int(span_y * (i / 4.0))
            gcol = wood_dark if i % 2 == 1 else _mix_rgb(wood_base, wood_light, 0.35)
            draw_wobbly_line(draw, (x0 + 2, gy), (x1 - 2, gy), gcol, width=max(1, int(round(1.2 * scale))), segments=8, jitter=1.0 * scale, rng=rng)
    else:
        draw.rectangle([x0, y0, min(x1, x0 + hl_w + 1), y1], fill=_mix_rgb(wood_base, wood_light, 0.55))
        draw.rectangle([max(x0, x1 - hl_w - 2), y0, x1, y1], fill=_mix_rgb(wood_base, wood_dark, 0.65))
        span_x = max(1, x1 - x0)
        for i in range(1, 4):
            gx = x0 + int(span_x * (i / 4.0))
            gcol = wood_dark if i % 2 == 1 else _mix_rgb(wood_base, wood_light, 0.35)
            draw_wobbly_line(draw, (gx, y0 + 2), (gx, y1 - 2), gcol, width=max(1, int(round(1.2 * scale))), segments=8, jitter=1.0 * scale, rng=rng)

    # Hand-inked outline
    draw_wobbly_line(draw, (x0, y0), (x1, y0), ink, width=bw, segments=8, jitter=0.7 * scale, rng=rng)
    draw_wobbly_line(draw, (x1, y0), (x1, y1), ink, width=bw, segments=8, jitter=0.7 * scale, rng=rng)
    draw_wobbly_line(draw, (x1, y1), (x0, y1), ink, width=bw, segments=8, jitter=0.7 * scale, rng=rng)
    draw_wobbly_line(draw, (x0, y1), (x0, y0), ink, width=bw, segments=8, jitter=0.7 * scale, rng=rng)


def eval_half_timber_plaster(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders anime dark-fantasy medieval half-timbered lime plaster walls with
    aged stucco mottling, plaster cracks, gothic dark timber beams, optional
    diagonal cross-bracing, or lower wooden wainscoting panels.
    """
    plaster_base = _arr_to_mean_rgb(inputs.get("plaster_base"), (198, 180, 146))
    plaster_shadow = _arr_to_mean_rgb(inputs.get("plaster_shadow"), (126, 108, 86))
    wood_base = _arr_to_mean_rgb(inputs.get("wood_base"), (94, 62, 40))
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (144, 100, 62))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (46, 30, 22))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (22, 18, 22))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (56, 46, 44))

    style = str(params.get("style", "Wainscoted"))
    bays = max(1, min(6, int(params.get("bays", 2))))
    beam_width = max(10, min(64, int(params.get("beam_width", 28))))
    wainscot_ratio = max(0.0, min(0.65, float(params.get("wainscot_ratio", 0.36))))
    plaster_cracks = max(0, min(20, int(params.get("plaster_cracks", 7))))
    stain_amount = max(0.0, min(1.0, float(params.get("stain_amount", 0.38))))
    cross_hatching = bool(params.get("cross_hatching", True))
    seed = int(params.get("seed", 808))

    rng = random.Random(seed)
    scale = (width + height) / 1024.0
    bw = max(6, int(round(beam_width * scale)))

    # 1. Base mottled lime plaster using seamless FBM
    bg_in = inputs.get("bg")
    if bg_in is not None:
        base_arr = np.clip(bg_in[:, :, :3], 0.0, 1.0).astype(np.float32) if bg_in.ndim == 3 else np.stack([bg_in]*3, axis=-1)
    else:
        n_coarse = tileable_fbm(width, height, base_scale=max(8, width // 6), octaves=4, seed=seed)
        n_fine = tileable_fbm(width, height, base_scale=max(4, width // 24), octaves=3, seed=seed + 53)
        stucco = np.clip(0.65 * n_coarse + 0.35 * n_fine, 0.0, 1.0)
        # Subtle vertical damp/soot gradient (darker near floor & ceiling)
        yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        edge_damp = np.clip((np.abs(yy - 0.5) * 2.0) ** 2.2 * stain_amount * 0.65, 0.0, 0.85)
        mix_t = np.clip((1.0 - stucco) * (0.35 + stain_amount * 0.45) + edge_damp, 0.0, 1.0)[:, :, None]
        p_base = np.array(plaster_base, dtype=np.float32)[None, None, :] / 255.0
        p_shad = np.array(plaster_shadow, dtype=np.float32)[None, None, :] / 255.0
        base_arr = np.clip(p_base * (1.0 - mix_t) + p_shad * mix_t, 0.0, 1.0)

    img = array_to_pil(base_arr, width, height)
    draw = ImageDraw.Draw(img)

    # 2. Hand-inked plaster cracks & damp peeling patches
    plaster_hl = _mix_rgb(plaster_base, (248, 240, 224), 0.45)
    for _ in range(plaster_cracks):
        cx = rng.uniform(width * 0.08, width * 0.92)
        cy = rng.uniform(height * 0.08, height * (0.90 if style == "PlasterOnly" else (1.0 - wainscot_ratio - 0.05)))
        ang = rng.uniform(0.0, math.tau)
        draw_stone_crack(
            draw,
            (cx, cy),
            ang,
            steps=rng.randint(3, 6),
            step_len=rng.uniform(10.0, 20.0) * scale,
            ink_color=ink_soft,
            highlight_color=plaster_hl,
            rng=rng,
            scale=scale,
        )

    if style == "PlasterOnly":
        if cross_hatching:
            draw_cross_hatching(
                draw,
                (0, 0, width, height),
                color=ink_soft,
                spacing=max(5, int(round(12 * scale))),
                length=max(3, int(round(8 * scale))),
                width=1,
                border_only=True,
                border_thickness=max(8, int(round(20 * scale))),
            )
        return {"out": pil_to_color_array(img)}

    # 3. Calculate vertical layout
    wainscot_y = int(round(height * (1.0 - wainscot_ratio))) if style == "Wainscoted" else height - bw
    top_beam_y1 = bw

    # Soft shadow cast by beams onto plaster
    sh_drop = max(3, int(round(7 * scale)))
    sh_col = _mix_rgb(plaster_shadow, ink_soft, 0.45)
    draw.rectangle([0, top_beam_y1, width, top_beam_y1 + sh_drop], fill=sh_col)
    if cross_hatching:
        draw_cross_hatching(
            draw,
            (0, top_beam_y1, width, top_beam_y1 + sh_drop * 2),
            color=ink_soft,
            spacing=max(4, int(round(9 * scale))),
            length=max(3, int(round(7 * scale))),
            width=1,
        )

    # 4. Optional diagonal gothic cross-bracing behind main rails
    if style == "CrossBraced":
        bay_w = width / float(bays)
        diag_w = max(6, int(round(bw * 0.72)))
        for b in range(bays):
            bx0 = int(round(b * bay_w)) + bw // 2
            bx1 = int(round((b + 1) * bay_w)) - bw // 2
            by0 = top_beam_y1
            by1 = wainscot_y
            # Draw two diagonal struts forming an X or chevron
            for (p0, p1) in (((bx0, by0), (bx1, by1)), ((bx1, by0), (bx0, by1))):
                dx = p1[0] - p0[0]
                dy = p1[1] - p0[1]
                length = max(1.0, math.hypot(dx, dy))
                nx = (-dy / length) * (diag_w * 0.5)
                ny = (dx / length) * (diag_w * 0.5)
                poly = [
                    (p0[0] + nx, p0[1] + ny),
                    (p1[0] + nx, p1[1] + ny),
                    (p1[0] - nx, p1[1] - ny),
                    (p0[0] - nx, p0[1] - ny),
                ]
                draw.polygon(poly, fill=wood_base)
                # Edge highlight & dark ink edges
                draw.line([poly[0], poly[1]], fill=ink, width=max(1, int(round(2.5 * scale))))
                draw.line([poly[2], poly[3]], fill=ink, width=max(1, int(round(2.5 * scale))))
                draw.line(
                    [(p0[0] + nx * 0.5, p0[1] + ny * 0.5), (p1[0] + nx * 0.5, p1[1] + ny * 0.5)],
                    fill=_mix_rgb(wood_base, wood_light, 0.45),
                    width=max(1, int(round(1.5 * scale))),
                )

    # 5. Lower wainscoting boards (for Wainscoted style)
    if style == "Wainscoted" and wainscot_y < height:
        w_planks = max(4, bays * 5)
        wp_w = width / float(w_planks)
        for p in range(w_planks):
            px0 = int(round(p * wp_w))
            px1 = int(round((p + 1) * wp_w))
            tone = ((p % 3) - 1) * 0.14 + rng.uniform(-0.06, 0.06)
            pcol = _mix_rgb(wood_base, wood_light, tone) if tone >= 0 else _mix_rgb(wood_base, wood_dark, -tone)
            draw.rectangle([px0, wainscot_y, px1, height], fill=pcol)
            # Highlight & shadow bevels on each board
            draw.line([(px0 + 1, wainscot_y), (px0 + 1, height)], fill=_mix_rgb(pcol, wood_light, 0.45), width=max(1, int(round(1.5 * scale))))
            draw.line([(px1 - 1, wainscot_y), (px1 - 1, height)], fill=_mix_rgb(pcol, wood_dark, 0.55), width=max(1, int(round(2 * scale))))
            # Vertical wood grain line
            gx = (px0 + px1) // 2
            draw_wobbly_line(draw, (gx, wainscot_y + 4), (gx, height - 4), _mix_rgb(wood_dark, ink_soft, 0.3), width=1, segments=6, jitter=1.2 * scale, rng=rng)
            draw_wobbly_line(draw, (px0, wainscot_y), (px0, height), ink, width=max(1, int(round(2 * scale))), segments=6, jitter=0.6 * scale, rng=rng)

        # Shadow beneath chair rail
        draw.rectangle([0, wainscot_y, width, wainscot_y + sh_drop], fill=_scale_rgb(wood_dark, 0.7))

    # 6. Vertical structural timber studs (seamless across x=0 and x=width)
    bay_w = width / float(bays)
    half_bw = bw // 2
    # Left & right half-posts at x=0 and x=width so horizontal tiling joins seamlessly
    _draw_timber_beam(draw, (0, 0, half_bw, height), wood_base, wood_light, wood_dark, ink, ink_soft, False, scale, rng)
    _draw_timber_beam(draw, (width - half_bw, 0, width, height), wood_base, wood_light, wood_dark, ink, ink_soft, False, scale, rng)
    for b in range(1, bays):
        cx = int(round(b * bay_w))
        # Cast shadow on plaster to the right of stud
        draw.rectangle([cx + half_bw, top_beam_y1, cx + half_bw + sh_drop, wainscot_y], fill=sh_col)
        _draw_timber_beam(draw, (cx - half_bw, 0, cx + half_bw, height), wood_base, wood_light, wood_dark, ink, ink_soft, False, scale, rng)

    # 7. Horizontal timber rails (top beam, chair rail / mid beam, baseboard)
    _draw_timber_beam(draw, (0, 0, width, top_beam_y1), wood_base, wood_light, wood_dark, ink, ink_soft, True, scale, rng)
    if style == "Wainscoted":
        rail_h = max(6, int(round(bw * 0.78)))
        _draw_timber_beam(draw, (0, wainscot_y - rail_h // 2, width, wainscot_y + rail_h // 2), wood_base, wood_light, wood_dark, ink, ink_soft, True, scale, rng)
        base_h = max(6, int(round(bw * 0.70)))
        _draw_timber_beam(draw, (0, height - base_h, width, height), wood_base, wood_light, wood_dark, ink, ink_soft, True, scale, rng)
    else:
        _draw_timber_beam(draw, (0, height - bw, width, height), wood_base, wood_light, wood_dark, ink, ink_soft, True, scale, rng)

    # 8. Wooden dowels / iron corner pegs at beam intersections
    peg_r = max(2, int(round(3.0 * scale)))
    for b in range(1, bays):
        cx = int(round(b * bay_w))
        for py in (top_beam_y1 // 2, wainscot_y if style == "Wainscoted" else height - bw // 2):
            draw.ellipse([cx - peg_r, py - peg_r, cx + peg_r, py + peg_r], fill=ink)
            if peg_r >= 2:
                draw.point((cx - 1, py - 1), fill=wood_light)

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="HalfTimberPlaster",
    category="Stylized",
    header_color=(166, 134, 92),
    inputs=(
        PortDef("bg", "Background", "color"),
        PortDef("plaster_base", "Plaster Base", "color"),
        PortDef("plaster_shadow", "Plaster Shadow", "color"),
        PortDef("wood_base", "Timber Base", "color"),
        PortDef("wood_light", "Timber Light", "color"),
        PortDef("wood_dark", "Timber Dark", "color"),
        PortDef("ink", "Ink Outline", "color"),
        PortDef("ink_soft", "Ink Soft", "color"),
    ),
    outputs=(PortDef("out", "Out", "color"),),
    params=(
        ParamDef(
            "style",
            "Wall Style",
            "choice",
            "Wainscoted",
            choices=("Wainscoted", "CrossBraced", "VerticalStuds", "PlasterOnly"),
        ),
        ParamDef("bays", "Timber Bays", "int", 2, 1, 6, 1),
        ParamDef("beam_width", "Beam Width", "int", 28, 10, 64, 2),
        ParamDef("wainscot_ratio", "Wainscot Height", "float", 0.36, 0.0, 0.65, 0.02),
        ParamDef("plaster_cracks", "Plaster Cracks", "int", 7, 0, 20, 1),
        ParamDef("stain_amount", "Aging / Soot", "float", 0.38, 0.0, 1.0, 0.05),
        ParamDef("cross_hatching", "Cross-Hatching", "bool", True),
        ParamDef("seed", "Seed", "int", 808, 1, 9999, 1),
    ),
    evaluator=eval_half_timber_plaster,
    edition="paid",
)
