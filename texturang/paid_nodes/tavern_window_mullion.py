from __future__ import annotations

import math
import random
from typing import Any, Dict, Tuple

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
)


def eval_tavern_window_mullion(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders a gothic medieval timber-framed mullioned or diamond-leaded glass
    window with hand-painted anime glass gradients, diagonal specular sheen
    streaks, leaded cames, wood-grained casement frame, and bold ink contours.
    """
    wood_base = _arr_to_mean_rgb(inputs.get("wood_base"), (108, 70, 42))
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (164, 114, 66))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (48, 30, 20))
    glass_base = _arr_to_mean_rgb(inputs.get("glass_base"), (188, 146, 84))
    glass_highlight = _arr_to_mean_rgb(inputs.get("glass_highlight"), (248, 224, 158))
    glass_shadow = _arr_to_mean_rgb(inputs.get("glass_shadow"), (72, 62, 74))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (20, 16, 22))

    style = str(params.get("style", "Grid"))
    panes_x = max(1, min(6, int(params.get("panes_x", 2))))
    panes_y = max(1, min(6, int(params.get("panes_y", 2))))
    frame_width = max(14, min(80, int(params.get("frame_width", 38))))
    mullion_width = max(4, min(28, int(params.get("mullion_width", 14))))
    sheen_strength = max(0.0, min(1.0, float(params.get("sheen_strength", 0.55))))
    seed = int(params.get("seed", 1414))

    rng = random.Random(seed)
    scale = min(width, height) / 512.0
    fw = max(6, int(round(frame_width * scale)))
    mw = max(2, int(round(mullion_width * scale)))
    bw = max(1, int(round(3 * scale)))

    # 1. Painterly gradient glass interior
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = xx / max(1.0, float(width - 1))
    ny = yy / max(1.0, float(height - 1))
    # Radial center warmth + top-left sunlight/moonlight falloff
    rad = np.sqrt((nx - 0.48) ** 2 + (ny - 0.45) ** 2) * 1.45
    t_sh = np.clip(rad, 0.0, 1.0)[:, :, None]
    gb = np.array(glass_base, dtype=np.float32) / 255.0
    gs = np.array(glass_shadow, dtype=np.float32) / 255.0
    gh = np.array(glass_highlight, dtype=np.float32) / 255.0
    glass_arr = gb[None, None, :] * (1.0 - t_sh * 0.72) + gs[None, None, :] * (t_sh * 0.72)
    # Soft warm upper-left glow
    glow = np.clip(1.0 - np.sqrt((nx - 0.32) ** 2 + (ny - 0.28) ** 2) * 1.65, 0.0, 1.0)[:, :, None]
    glass_arr = np.clip(glass_arr * (1.0 - glow * 0.45) + gh[None, None, :] * (glow * 0.45), 0.0, 1.0)

    img = array_to_pil(glass_arr, width, height)
    draw = ImageDraw.Draw(img)

    ix0, iy0, ix1, iy1 = fw, fw, width - fw, height - fw

    # 2. Per-pane subtle tint variation & anime diagonal glass sheen streaks
    pw = (ix1 - ix0) / float(panes_x)
    ph = (iy1 - iy0) / float(panes_y)
    for py in range(panes_y):
        for px in range(panes_x):
            x0 = int(round(ix0 + px * pw))
            y0 = int(round(iy0 + py * ph))
            x1 = int(round(ix0 + (px + 1) * pw))
            y1 = int(round(iy0 + (py + 1) * ph))
            # Subtle per-pane tint
            if (px + py) % 2 == 1:
                pane_tint = _mix_rgb(glass_base, glass_shadow, 0.22)
                draw.rectangle([x0, y0, x1, y1], fill=_mix_rgb(pane_tint, glass_base, 0.55))
            # Diagonal anime specular glass streaks
            if sheen_strength > 0.05:
                s_col = _mix_rgb(glass_base, glass_highlight, min(1.0, 0.45 + sheen_strength * 0.5))
                s_w1 = max(2, int(round(12 * scale)))
                s_w2 = max(1, int(round(5 * scale)))
                cx_p = (x0 + x1) * 0.5
                cy_p = (y0 + y1) * 0.5
                span = min(x1 - x0, y1 - y0) * 0.34
                draw.line([(cx_p - span, cy_p + span * 0.7), (cx_p + span * 0.7, cy_p - span)], fill=s_col, width=s_w1)
                draw.line([(cx_p - span * 0.2, cy_p + span * 0.9), (cx_p + span * 0.95, cy_p - span * 0.25)], fill=s_col, width=s_w2)

    # 3. Diamond leaded cames (for DiamondLead gothic style)
    if style == "DiamondLead":
        lead_col = _mix_rgb(ink, glass_shadow, 0.25)
        step = max(14, int(round(46 * scale)))
        lw = max(1, int(round(2.5 * scale)))
        span = (ix1 - ix0) + (iy1 - iy0)
        for off in range(-span, span, step):
            # Diagonal down-right
            draw.line([(ix0 + off, iy0), (ix0 + off + (iy1 - iy0), iy1)], fill=lead_col, width=lw)
            # Diagonal down-left
            draw.line([(ix0 + off, iy1), (ix0 + off + (iy1 - iy0), iy0)], fill=lead_col, width=lw)

    # 4. Recessed frame shadow cast on glass
    sh_d = max(3, int(round(8 * scale)))
    draw.rectangle([ix0, iy0, ix1, iy0 + sh_d], fill=_scale_rgb(glass_shadow, 0.6))
    draw.rectangle([ix0, iy0, ix0 + sh_d, iy1], fill=_scale_rgb(glass_shadow, 0.65))

    # 5. Internal wooden mullions
    half_m = mw // 2
    for px in range(1, panes_x):
        mx = int(round(ix0 + px * pw))
        draw.rectangle([mx - half_m, iy0, mx + half_m, iy1], fill=wood_base)
        draw.line([(mx - half_m + 1, iy0), (mx - half_m + 1, iy1)], fill=wood_light, width=max(1, int(round(2 * scale))))
        draw.line([(mx + half_m - 1, iy0), (mx + half_m - 1, iy1)], fill=wood_dark, width=max(1, int(round(2 * scale))))
        draw_wobbly_line(draw, (mx - half_m, iy0), (mx - half_m, iy1), ink, width=max(1, int(round(2 * scale))), segments=10, jitter=0.6 * scale, rng=rng)
        draw_wobbly_line(draw, (mx + half_m, iy0), (mx + half_m, iy1), ink, width=max(1, int(round(2 * scale))), segments=10, jitter=0.6 * scale, rng=rng)

    for py in range(1, panes_y):
        my = int(round(iy0 + py * ph))
        draw.rectangle([ix0, my - half_m, ix1, my + half_m], fill=wood_base)
        draw.line([(ix0, my - half_m + 1), (ix1, my - half_m + 1)], fill=wood_light, width=max(1, int(round(2 * scale))))
        draw.line([(ix0, my + half_m - 1), (ix1, my + half_m - 1)], fill=wood_dark, width=max(1, int(round(2 * scale))))
        draw_wobbly_line(draw, (ix0, my - half_m), (ix1, my - half_m), ink, width=max(1, int(round(2 * scale))), segments=10, jitter=0.6 * scale, rng=rng)
        draw_wobbly_line(draw, (ix0, my + half_m), (ix1, my + half_m), ink, width=max(1, int(round(2 * scale))), segments=10, jitter=0.6 * scale, rng=rng)

    # 6. Heavy outer timber casement frame & windowsill
    def _frame_piece(rect: Tuple[int, int, int, int], horiz: bool) -> None:
        x0, y0, x1, y1 = rect
        draw.rectangle([x0, y0, x1, y1], fill=wood_base)
        hl = max(1, int(round(3 * scale)))
        draw.rectangle([x0, y0, x1, min(y1, y0 + hl)], fill=_mix_rgb(wood_base, wood_light, 0.55))
        draw.rectangle([x0, max(y0, y1 - hl), x1, y1], fill=wood_dark)
        if horiz:
            for g in (0.33, 0.66):
                gy = int(y0 + (y1 - y0) * g)
                draw_wobbly_line(draw, (x0 + 2, gy), (x1 - 2, gy), wood_dark, width=1, segments=10, jitter=0.9 * scale, rng=rng)
        else:
            for g in (0.33, 0.66):
                gx = int(x0 + (x1 - x0) * g)
                draw_wobbly_line(draw, (gx, y0 + 2), (gx, y1 - 2), wood_dark, width=1, segments=10, jitter=0.9 * scale, rng=rng)
        draw_wobbly_line(draw, (x0, y0), (x1, y0), ink, width=bw, segments=10, jitter=0.6 * scale, rng=rng)
        draw_wobbly_line(draw, (x1, y0), (x1, y1), ink, width=bw, segments=10, jitter=0.6 * scale, rng=rng)
        draw_wobbly_line(draw, (x1, y1), (x0, y1), ink, width=bw, segments=10, jitter=0.6 * scale, rng=rng)
        draw_wobbly_line(draw, (x0, y1), (x0, y0), ink, width=bw, segments=10, jitter=0.6 * scale, rng=rng)

    _frame_piece((0, fw, fw, height - fw), False)
    _frame_piece((width - fw, fw, width, height - fw), False)
    _frame_piece((0, 0, width, fw), True)
    # Slightly thicker bottom windowsill
    sill_h = max(fw, int(round(fw * 1.25)))
    _frame_piece((0, height - sill_h, width, height), True)

    # Subtle gothic hatching in frame corners
    draw_cross_hatching(
        draw,
        (0, 0, width, height),
        color=_mix_rgb(wood_dark, ink, 0.45),
        spacing=max(4, int(round(9 * scale))),
        length=max(3, int(round(7 * scale))),
        width=1,
        border_only=True,
        border_thickness=max(4, int(round(10 * scale))),
    )

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="TavernWindowMullion",
    category="Stylized",
    header_color=(188, 146, 68),
    inputs=(
        PortDef("wood_base", "Frame Wood", "color"),
        PortDef("wood_light", "Frame Light", "color"),
        PortDef("wood_dark", "Frame Dark", "color"),
        PortDef("glass_base", "Glass Base", "color"),
        PortDef("glass_highlight", "Glass Sheen", "color"),
        PortDef("glass_shadow", "Glass Shadow", "color"),
        PortDef("ink", "Ink Outline", "color"),
    ),
    outputs=(PortDef("out", "Out", "color"),),
    params=(
        ParamDef("style", "Glass Style", "choice", "Grid", choices=("Grid", "DiamondLead")),
        ParamDef("panes_x", "Panes X", "int", 2, 1, 6, 1),
        ParamDef("panes_y", "Panes Y", "int", 2, 1, 6, 1),
        ParamDef("frame_width", "Frame Width", "int", 38, 14, 80, 2),
        ParamDef("mullion_width", "Mullion Width", "int", 14, 4, 28, 2),
        ParamDef("sheen_strength", "Glass Sheen", "float", 0.55, 0.0, 1.0, 0.05),
        ParamDef("seed", "Seed", "int", 1414, 1, 9999, 1),
    ),
    evaluator=eval_tavern_window_mullion,
    edition="paid",
)
