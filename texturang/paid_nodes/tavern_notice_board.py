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
)


def _rotate_pts(
    pts: List[Tuple[float, float]], cx: float, cy: float, angle_rad: float
) -> List[Tuple[float, float]]:
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    out: List[Tuple[float, float]] = []
    for x, y in pts:
        dx, dy = x - cx, y - cy
        out.append((cx + dx * ca - dy * sa, cy + dx * sa + dy * ca))
    return out


def eval_tavern_notice_board(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders a framed medieval tavern bounty & quest notice board backed with
    dark timber slats/cork and pinned with overlapping deckled parchment flyers,
    hand-inked calligraphy lines, bounty portrait boxes, red wax seals, and
    forged iron tacks.
    """
    wood_base = _arr_to_mean_rgb(inputs.get("wood_base"), (102, 66, 40))
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (156, 108, 64))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (48, 30, 20))
    board_back = _arr_to_mean_rgb(inputs.get("board_back"), (126, 94, 62))
    parchment = _arr_to_mean_rgb(inputs.get("parchment"), (224, 206, 168))
    wax_seal = _arr_to_mean_rgb(inputs.get("wax_seal"), (154, 34, 38))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (22, 18, 20))

    frame_width = max(14, min(72, int(params.get("frame_width", 34))))
    paper_count = max(2, min(14, int(params.get("paper_count", 7))))
    seed = int(params.get("seed", 1515))

    rng = random.Random(seed)
    scale = min(width, height) / 512.0
    fw = max(6, int(round(frame_width * scale)))
    bw = max(1, int(round(3 * scale)))

    # 1. Board backing (warm cork/weathered plank backing)
    img = Image.new("RGB", (width, height), board_back)
    draw = ImageDraw.Draw(img)

    ix0, iy0, ix1, iy1 = fw, fw, width - fw, height - fw
    slats = 6
    sh = (iy1 - iy0) / float(slats)
    for s in range(slats):
        sy0 = int(round(iy0 + s * sh))
        sy1 = int(round(iy0 + (s + 1) * sh))
        scol = _mix_rgb(board_back, wood_dark, 0.14 if s % 2 == 0 else 0.04)
        draw.rectangle([ix0, sy0, ix1, sy1], fill=scol)
        if s > 0:
            draw_wobbly_line(draw, (ix0, sy0), (ix1, sy0), _mix_rgb(wood_dark, ink, 0.5), width=max(1, int(round(1.5 * scale))), segments=10, jitter=0.8 * scale, rng=rng)

    # Recessed shadow inside board frame
    sh_d = max(3, int(round(9 * scale)))
    draw.rectangle([ix0, iy0, ix1, iy0 + sh_d], fill=_scale_rgb(wood_dark, 0.65))
    draw.rectangle([ix0, iy0, ix0 + sh_d, iy1], fill=_scale_rgb(wood_dark, 0.72))
    draw_cross_hatching(
        draw,
        (ix0, iy0, ix1, iy1),
        color=_mix_rgb(wood_dark, ink, 0.4),
        spacing=max(4, int(round(10 * scale))),
        length=max(3, int(round(8 * scale))),
        width=1,
        border_only=True,
        border_thickness=max(6, int(round(14 * scale))),
    )

    # 2. Pinned parchment notices & bounty flyers
    parchment_dark = _mix_rgb(parchment, wood_base, 0.28)
    parchment_light = _mix_rgb(parchment, (252, 246, 232), 0.35)
    ink_faint = _mix_rgb(ink, parchment_dark, 0.45)

    # Spread notices nicely across a loose grid so they look intentional & readable
    grid_cols = 3 if paper_count >= 5 else 2
    grid_rows = max(2, int(math.ceil(paper_count / float(grid_cols))))
    cell_w = (ix1 - ix0 - 20 * scale) / float(grid_cols)
    cell_h = (iy1 - iy0 - 20 * scale) / float(grid_rows)

    slots = [(r, c) for r in range(grid_rows) for c in range(grid_cols)]
    rng.shuffle(slots)

    for idx in range(paper_count):
        r, c = slots[idx % len(slots)]
        cx = ix0 + 10 * scale + (c + 0.5) * cell_w + rng.uniform(-0.18, 0.18) * cell_w
        cy = iy0 + 10 * scale + (r + 0.5) * cell_h + rng.uniform(-0.16, 0.16) * cell_h
        pw = rng.uniform(0.72, 0.98) * min(cell_w, 128 * scale)
        ph = rng.uniform(0.76, 1.05) * min(cell_h, 152 * scale)
        cx = max(ix0 + pw * 0.52, min(ix1 - pw * 0.52, cx))
        cy = max(iy0 + ph * 0.52, min(iy1 - ph * 0.52, cy))
        ang = rng.uniform(-0.14, 0.14)

        pcol = _mix_rgb(parchment, parchment_dark, rng.uniform(0.0, 0.35))
        if idx % 3 == 0:
            pcol = _mix_rgb(pcol, parchment_light, 0.30)

        corners = [
            (cx - pw * 0.5, cy - ph * 0.5),
            (cx + pw * 0.5, cy - ph * 0.5),
            (cx + pw * 0.5, cy + ph * 0.5),
            (cx - pw * 0.5, cy + ph * 0.5),
        ]
        rot_corners = _rotate_pts(corners, cx, cy, ang)

        # Curled paper drop shadow
        sh_off = max(2, int(round(5 * scale)))
        sh_poly = [(x + sh_off, y + sh_off) for (x, y) in rot_corners]
        draw.polygon(sh_poly, fill=_scale_rgb(wood_dark, 0.55))

        # Parchment sheet fill & aged bottom edge
        draw.polygon(rot_corners, fill=pcol)
        draw.line(rot_corners + [rot_corners[0]], fill=ink, width=max(1, int(round(2.2 * scale))), joint="curve")

        # Faux calligraphy header & text lines inside the parchment
        margin_p = pw * 0.14
        # Bold header line
        h_p0, h_p1 = _rotate_pts(
            [(cx - pw * 0.34, cy - ph * 0.32), (cx + pw * 0.34, cy - ph * 0.32)],
            cx,
            cy,
            ang,
        )
        draw.line([h_p0, h_p1], fill=ink, width=max(1, int(round(2.5 * scale))))

        # Optional small bounty sketch box on every 2nd flyer
        start_y_frac = -0.18
        if idx % 2 == 0 and ph >= 48 * scale:
            box_pts = _rotate_pts(
                [
                    (cx - pw * 0.24, cy - ph * 0.22),
                    (cx + pw * 0.24, cy - ph * 0.22),
                    (cx + pw * 0.24, cy + ph * 0.08),
                    (cx - pw * 0.24, cy + ph * 0.08),
                ],
                cx,
                cy,
                ang,
            )
            draw.polygon(box_pts, fill=_mix_rgb(pcol, parchment_dark, 0.35), outline=ink)
            # Tiny gothic emblem cross/skull silhouette inside box
            eb_c = _rotate_pts([(cx, cy - ph * 0.07)], cx, cy, ang)[0]
            er = max(2, int(round(min(pw, ph) * 0.08)))
            draw.ellipse([eb_c[0] - er, eb_c[1] - er, eb_c[0] + er, eb_c[1] + er], fill=ink_faint)
            start_y_frac = 0.16

        # Text scribbles
        num_lines = 4 if start_y_frac < 0 else 2
        for ln in range(num_lines):
            ly = cy + ph * (start_y_frac + ln * 0.13)
            if ly > cy + ph * 0.38:
                break
            line_w = rng.uniform(0.50, 0.72) * pw
            lp0, lp1 = _rotate_pts(
                [(cx - pw * 0.36, ly), (cx - pw * 0.36 + line_w, ly)],
                cx,
                cy,
                ang,
            )
            draw.line([lp0, lp1], fill=ink_faint, width=max(1, int(round(1.5 * scale))))

        # Crimson wax seal on bottom-right corner of some notices
        if idx % 2 == 1:
            sx, sy = _rotate_pts([(cx + pw * 0.22, cy + ph * 0.28)], cx, cy, ang)[0]
            sr = max(3, int(round(7.5 * scale)))
            draw.ellipse([sx - sr + 1, sy - sr + 1, sx + sr + 1, sy + sr + 1], fill=ink)
            draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=wax_seal, outline=ink, width=max(1, int(round(1.5 * scale))))
            draw.ellipse([sx - sr * 0.45, sy - sr * 0.45, sx + sr * 0.15, sy + sr * 0.15], fill=_mix_rgb(wax_seal, (248, 168, 148), 0.45))

        # Forged iron pin / tack at top center
        px, py = _rotate_pts([(cx, cy - ph * 0.41)], cx, cy, ang)[0]
        pr = max(2, int(round(4.0 * scale)))
        draw.ellipse([px - pr + 1, py - pr + 1, px + pr + 1, py + pr + 1], fill=ink)
        draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(92, 98, 112), outline=ink, width=1)
        draw.point((px - 1, py - 1), fill=(220, 228, 240))

    # 3. Heavy timber outer border frame
    def _frame_bar(rect: Tuple[int, int, int, int], horiz: bool) -> None:
        x0, y0, x1, y1 = rect
        draw.rectangle([x0, y0, x1, y1], fill=wood_base)
        hl = max(1, int(round(3 * scale)))
        draw.rectangle([x0, y0, x1, min(y1, y0 + hl)], fill=_mix_rgb(wood_base, wood_light, 0.55))
        draw.rectangle([x0, max(y0, y1 - hl), x1, y1], fill=wood_dark)
        if horiz:
            for g in (0.35, 0.68):
                gy = int(y0 + (y1 - y0) * g)
                draw_wobbly_line(draw, (x0 + 2, gy), (x1 - 2, gy), wood_dark, width=1, segments=10, jitter=0.8 * scale, rng=rng)
        else:
            for g in (0.35, 0.68):
                gx = int(x0 + (x1 - x0) * g)
                draw_wobbly_line(draw, (gx, y0 + 2), (gx, y1 - 2), wood_dark, width=1, segments=10, jitter=0.8 * scale, rng=rng)
        draw_wobbly_line(draw, (x0, y0), (x1, y0), ink, width=bw, segments=10, jitter=0.6 * scale, rng=rng)
        draw_wobbly_line(draw, (x1, y0), (x1, y1), ink, width=bw, segments=10, jitter=0.6 * scale, rng=rng)
        draw_wobbly_line(draw, (x1, y1), (x0, y1), ink, width=bw, segments=10, jitter=0.6 * scale, rng=rng)
        draw_wobbly_line(draw, (x0, y1), (x0, y0), ink, width=bw, segments=10, jitter=0.6 * scale, rng=rng)

    _frame_bar((0, fw, fw, height - fw), False)
    _frame_bar((width - fw, fw, width, height - fw), False)
    _frame_bar((0, 0, width, fw), True)
    _frame_bar((0, height - fw, width, height), True)

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="TavernNoticeBoard",
    category="Stylized",
    header_color=(168, 128, 76),
    inputs=(
        PortDef("wood_base", "Frame Wood", "color"),
        PortDef("wood_light", "Frame Light", "color"),
        PortDef("wood_dark", "Frame Dark", "color"),
        PortDef("board_back", "Board Backing", "color"),
        PortDef("parchment", "Parchment", "color"),
        PortDef("wax_seal", "Wax Seal", "color"),
        PortDef("ink", "Ink Outline", "color"),
    ),
    outputs=(PortDef("out", "Out", "color"),),
    params=(
        ParamDef("frame_width", "Frame Width", "int", 34, 14, 72, 2),
        ParamDef("paper_count", "Notice Count", "int", 7, 2, 14, 1),
        ParamDef("seed", "Seed", "int", 1515, 1, 9999, 1),
    ),
    evaluator=eval_tavern_notice_board,
    edition="paid",
)
