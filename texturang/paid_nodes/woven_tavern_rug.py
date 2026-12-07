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
    draw_wobbly_line,
    tileable_fbm,
)


def eval_woven_tavern_rug(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders a hand-inked medieval dark-fantasy woven rug or frayed doormat with
    warp/weft linen texture, woven decorative stripes & gothic diamond trim,
    optional tattered edge bites, knotted end fringes, and aged wear/stains.
    """
    fabric_base = _arr_to_mean_rgb(inputs.get("fabric_base"), (138, 66, 54))
    fabric_accent = _arr_to_mean_rgb(inputs.get("fabric_accent"), (188, 134, 72))
    fabric_shadow = _arr_to_mean_rgb(inputs.get("fabric_shadow"), (68, 30, 32))
    fringe_color = _arr_to_mean_rgb(inputs.get("fringe_color"), (198, 178, 144))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (22, 16, 20))

    style = str(params.get("style", "HearthStriped"))
    fringe_sides = str(params.get("fringe_sides", "TopBottom"))
    margin_ratio = max(0.02, min(0.22, float(params.get("margin", 0.08))))
    fray_amount = max(0.0, min(1.0, float(params.get("fray_amount", 0.45))))
    wear_amount = max(0.0, min(1.0, float(params.get("wear_amount", 0.40))))
    weave_density = max(16, min(96, int(params.get("weave_density", 48))))
    seed = int(params.get("seed", 1313))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        bg_img = array_to_pil(bg_in, width, height)
    else:
        bg_img = Image.new("RGB", (width, height), (32, 24, 22))

    rng = random.Random(seed)
    scale = min(width, height) / 512.0
    bw = max(1, int(round(3 * scale)))

    # Compute rug rectangle inside margins
    pad_x = int(round(width * margin_ratio))
    pad_y = int(round(height * margin_ratio))
    fringe_len = int(round(26 * scale))
    rx0, ry0 = pad_x, pad_y
    rx1, ry1 = width - pad_x, height - pad_y
    if fringe_sides == "TopBottom":
        ry0 += fringe_len
        ry1 -= fringe_len
    elif fringe_sides == "LeftRight":
        rx0 += fringe_len
        rx1 -= fringe_len

    # 1. Generate woven textile base array (warp/weft + subtle aging mottling)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    freq = float(weave_density)
    warp = np.sin((xx / max(1.0, float(width))) * math.tau * freq)
    weft = np.sin((yy / max(1.0, float(height))) * math.tau * freq * 1.15)
    weave = 0.5 + 0.25 * (warp * 0.55 + weft * 0.45)
    fbm_wear = tileable_fbm(width, height, base_scale=max(6, width // 8), octaves=4, seed=seed)

    base_arr = np.empty((height, width, 3), dtype=np.float32)
    fb = np.array(fabric_base, dtype=np.float32) / 255.0
    fs = np.array(fabric_shadow, dtype=np.float32) / 255.0
    fa = np.array(fabric_accent, dtype=np.float32) / 255.0

    # Modulate fabric color with weave + wear patches
    t_shad = np.clip((1.0 - weave) * 0.45 + (1.0 - fbm_wear) * wear_amount * 0.55, 0.0, 0.85)[:, :, None]
    t_fade = np.clip((fbm_wear - 0.58) * wear_amount * 1.4, 0.0, 0.45)[:, :, None]
    base_arr = fb[None, None, :] * (1.0 - t_shad) + fs[None, None, :] * t_shad
    base_arr = base_arr * (1.0 - t_fade) + fa[None, None, :] * t_fade
    rug_img = array_to_pil(np.clip(base_arr, 0.0, 1.0), width, height)
    rdraw = ImageDraw.Draw(rug_img)

    rug_w = max(8, rx1 - rx0)
    rug_h = max(8, ry1 - ry0)

    # 2. Decorative woven patterns according to style
    if style == "HearthStriped":
        # Horizontal hand-woven bands & gothic diamond borders near top and bottom
        band_positions = [0.10, 0.17, 0.26, 0.74, 0.83, 0.90]
        for idx, frac in enumerate(band_positions):
            by = int(round(ry0 + rug_h * frac))
            bh = max(3, int(round((12 if idx in (1, 4) else 7) * scale)))
            bcol = fabric_accent if idx % 2 == 0 else fabric_shadow
            rdraw.rectangle([rx0, by - bh // 2, rx1, by + bh // 2], fill=bcol)
            draw_wobbly_line(rdraw, (rx0, by - bh // 2), (rx1, by - bh // 2), ink, width=max(1, int(round(1.5 * scale))), segments=14, jitter=0.8 * scale, rng=rng)
            draw_wobbly_line(rdraw, (rx0, by + bh // 2), (rx1, by + bh // 2), ink, width=max(1, int(round(1.5 * scale))), segments=14, jitter=0.8 * scale, rng=rng)

        # Gothic diamonds along center decorative stripe
        dia_r = max(5, int(round(13 * scale)))
        step = max(dia_r * 2 + 4, int(round(36 * scale)))
        for row_y in (int(round(ry0 + rug_h * 0.17)), int(round(ry0 + rug_h * 0.83))):
            for dx in range(rx0 + dia_r + 8, rx1 - dia_r - 8, step):
                poly = [(dx, row_y - dia_r), (dx + dia_r, row_y), (dx, row_y + dia_r), (dx - dia_r, row_y)]
                rdraw.polygon(poly, fill=fabric_accent, outline=ink)

    elif style == "GothicBorder":
        # Inset ornate gothic frame border with corner lozenges
        b_pad = max(10, int(round(26 * scale)))
        bx0, by0, bx1, by1 = rx0 + b_pad, ry0 + b_pad, rx1 - b_pad, ry1 - b_pad
        b_thick = max(6, int(round(14 * scale)))
        rdraw.rectangle([bx0, by0, bx1, by1], outline=fabric_accent, width=b_thick)
        rdraw.rectangle([bx0 - b_thick // 2, by0 - b_thick // 2, bx1 + b_thick // 2, by1 + b_thick // 2], outline=ink, width=max(1, int(round(2 * scale))))
        rdraw.rectangle([bx0 + b_thick // 2, by0 + b_thick // 2, bx1 - b_thick // 2, by1 - b_thick // 2], outline=ink, width=max(1, int(round(2 * scale))))
        # Central subtle diamond medallion
        mx, my = (rx0 + rx1) // 2, (ry0 + ry1) // 2
        mr = int(min(rug_w, rug_h) * 0.18)
        poly = [(mx, my - mr), (mx + mr, my), (mx, my + mr), (mx - mr, my)]
        rdraw.polygon(poly, fill=_mix_rgb(fabric_shadow, fabric_accent, 0.35), outline=ink)
        mr2 = int(mr * 0.55)
        poly2 = [(mx, my - mr2), (mx + mr2, my), (mx, my + mr2), (mx - mr2, my)]
        rdraw.polygon(poly2, fill=fabric_accent, outline=ink)

    else:  # SimpleDoormat
        # Simple stitched inset border matching the tavern entrance mat
        b_pad = max(8, int(round(20 * scale)))
        rdraw.rectangle([rx0 + b_pad, ry0 + b_pad, rx1 - b_pad, ry1 - b_pad], outline=_mix_rgb(fabric_base, fabric_shadow, 0.55), width=max(2, int(round(5 * scale))))
        # Hand-stitched dashed line inside border
        dash = max(4, int(round(10 * scale)))
        s_pad = b_pad + max(4, int(round(8 * scale)))
        for x in range(rx0 + s_pad, rx1 - s_pad, dash * 2):
            rdraw.line([(x, ry0 + s_pad), (min(rx1 - s_pad, x + dash), ry0 + s_pad)], fill=ink, width=max(1, int(round(1.5 * scale))))
            rdraw.line([(x, ry1 - s_pad), (min(rx1 - s_pad, x + dash), ry1 - s_pad)], fill=ink, width=max(1, int(round(1.5 * scale))))

    # Subtle hand-drawn hatching & fabric creases across the rug
    draw_cross_hatching(
        rdraw,
        (rx0, ry0, rx1, ry1),
        color=_mix_rgb(fabric_shadow, ink, 0.5),
        spacing=max(5, int(round(12 * scale))),
        length=max(3, int(round(8 * scale))),
        width=1,
        border_only=True,
        border_thickness=max(8, int(round(18 * scale))),
    )

    # 3. Build organic slightly-tattered rug silhouette polygon
    def _edge_pts(p0: Tuple[float, float], p1: Tuple[float, float], segs: int, allow_tear: bool) -> List[Tuple[float, float]]:
        pts: List[Tuple[float, float]] = []
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        ln = max(1.0, math.hypot(dx, dy))
        nx, ny = -dy / ln, dx / ln
        # Optional tattered notch/bite along edge
        tear_i = rng.randint(3, max(4, segs - 4)) if (allow_tear and fray_amount > 0.25 and rng.random() < fray_amount) else -99
        for i in range(segs):
            t = i / float(segs)
            wobble = rng.uniform(-1.8, 1.8) * scale
            if abs(i - tear_i) <= 1:
                # Notch inward
                inward = (18.0 if i == tear_i else 10.0) * scale * fray_amount
                wobble -= inward
            pts.append((p0[0] + dx * t + nx * wobble, p0[1] + dy * t + ny * wobble))
        return pts

    poly_pts: List[Tuple[float, float]] = []
    poly_pts.extend(_edge_pts((rx0, ry0), (rx1, ry0), 16, allow_tear=False))
    poly_pts.extend(_edge_pts((rx1, ry0), (rx1, ry1), 18, allow_tear=True))
    poly_pts.extend(_edge_pts((rx1, ry1), (rx0, ry1), 16, allow_tear=False))
    poly_pts.extend(_edge_pts((rx0, ry1), (rx0, ry0), 18, allow_tear=True))

    # 4. Draw drop shadow + fringes onto background, then composite masked rug + ink outline
    out_img = bg_img.copy()
    odraw = ImageDraw.Draw(out_img)

    # Drop shadow under rug
    sh_off = max(2, int(round(6 * scale)))
    sh_poly = [(x + sh_off, y + sh_off) for (x, y) in poly_pts]
    odraw.polygon(sh_poly, fill=_scale_rgb(ink, 0.85))

    # Knotted woven fringes along ends
    fringe_step = max(3, int(round(8 * scale)))
    fw = max(1, int(round(2.0 * scale)))
    if fringe_sides == "TopBottom":
        for fx in range(rx0 + 4, rx1 - 4, fringe_step):
            jitter_t = rng.uniform(-3.0, 3.0) * scale
            flen_t = fringe_len * rng.uniform(0.72, 1.05)
            # Top fringe tassel
            odraw.line([(fx, ry0 + 2), (fx + jitter_t, ry0 - flen_t)], fill=ink, width=fw + 2)
            odraw.line([(fx, ry0 + 2), (fx + jitter_t, ry0 - flen_t)], fill=fringe_color, width=fw)
            # Bottom fringe tassel
            jitter_b = rng.uniform(-3.0, 3.0) * scale
            flen_b = fringe_len * rng.uniform(0.72, 1.05)
            odraw.line([(fx, ry1 - 2), (fx + jitter_b, ry1 + flen_b)], fill=ink, width=fw + 2)
            odraw.line([(fx, ry1 - 2), (fx + jitter_b, ry1 + flen_b)], fill=fringe_color, width=fw)
    elif fringe_sides == "LeftRight":
        for fy in range(ry0 + 4, ry1 - 4, fringe_step):
            jitter_l = rng.uniform(-3.0, 3.0) * scale
            flen_l = fringe_len * rng.uniform(0.72, 1.05)
            odraw.line([(rx0 + 2, fy), (rx0 - flen_l, fy + jitter_l)], fill=ink, width=fw + 2)
            odraw.line([(rx0 + 2, fy), (rx0 - flen_l, fy + jitter_l)], fill=fringe_color, width=fw)
            jitter_r = rng.uniform(-3.0, 3.0) * scale
            flen_r = fringe_len * rng.uniform(0.72, 1.05)
            odraw.line([(rx1 - 2, fy), (rx1 + flen_r, fy + jitter_r)], fill=ink, width=fw + 2)
            odraw.line([(rx1 - 2, fy), (rx1 + flen_r, fy + jitter_r)], fill=fringe_color, width=fw)

    # Composite rug body via polygon mask
    mask = Image.new("L", (width, height), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.polygon(poly_pts, fill=255)
    out_img.paste(rug_img, (0, 0), mask)

    # Bold hand-inked rug contour
    odraw = ImageDraw.Draw(out_img)
    odraw.line(poly_pts + [poly_pts[0]], fill=ink, width=bw, joint="curve")

    return {"out": pil_to_color_array(out_img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="WovenTavernRug",
    category="Stylized",
    header_color=(158, 66, 74),
    inputs=(
        PortDef("bg", "Background", "color"),
        PortDef("fabric_base", "Fabric Base", "color"),
        PortDef("fabric_accent", "Accent Trim", "color"),
        PortDef("fabric_shadow", "Fabric Shadow", "color"),
        PortDef("fringe_color", "Fringe Yarn", "color"),
        PortDef("ink", "Ink Outline", "color"),
    ),
    outputs=(PortDef("out", "Out", "color"),),
    params=(
        ParamDef(
            "style",
            "Rug Pattern",
            "choice",
            "HearthStriped",
            choices=("HearthStriped", "GothicBorder", "SimpleDoormat"),
        ),
        ParamDef(
            "fringe_sides",
            "Fringe Sides",
            "choice",
            "TopBottom",
            choices=("TopBottom", "LeftRight", "None"),
        ),
        ParamDef("margin", "Outer Margin", "float", 0.08, 0.02, 0.22, 0.01),
        ParamDef("fray_amount", "Edge Tatter", "float", 0.45, 0.0, 1.0, 0.05),
        ParamDef("wear_amount", "Fabric Wear", "float", 0.40, 0.0, 1.0, 0.05),
        ParamDef("weave_density", "Weave Density", "int", 48, 16, 96, 4),
        ParamDef("seed", "Seed", "int", 1313, 1, 9999, 1),
    ),
    evaluator=eval_woven_tavern_rug,
    edition="paid",
)
