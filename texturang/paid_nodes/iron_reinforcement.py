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


def eval_iron_reinforcement(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders forged wrought-iron reinforcement straps, corner angle brackets,
    and forged steel rivets with chipped bevels, hand-inked creases, bold ink contours,
    and crevice cross-hatching across worn dungeon slate slabs.
    """
    iron_base = _arr_to_mean_rgb(inputs.get("iron_base"), (78, 88, 110))
    iron_light = _arr_to_mean_rgb(inputs.get("iron_light"), (156, 172, 204))
    iron_dark = _arr_to_mean_rgb(inputs.get("iron_dark"), (42, 46, 60))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 18, 24))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (32, 35, 53))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), (70, 75, 95))

    draw = ImageDraw.Draw(img)
    scale_x = width / 512.0
    scale_y = height / 512.0
    scale = (scale_x + scale_y) * 0.5

    style = str(params.get("style", "CrossGrid"))
    cols = max(1, int(params.get("columns", 2)))
    rows = max(1, int(params.get("rows", 2)))
    strap_w = max(4, int(round(int(params.get("strap_width", 26)) * scale)))
    rivet_spacing = max(16, int(round(int(params.get("rivet_spacing", 52)) * scale)))
    rivet_r = max(2, int(round(int(params.get("rivet_radius", 5)) * scale)))
    bevel_w = max(1, int(round(int(params.get("bevel_width", 4)) * scale)))
    chip_bevels = bool(params.get("chip_bevels", True))
    cross_hatching = bool(params.get("cross_hatching", True))
    seed = int(params.get("seed", 301))
    rng = random.Random(seed)

    def draw_horiz_strap(y0: int, y1: int) -> None:
        if y1 <= y0:
            return
        h_strap = y1 - y0
        sh_drop = max(2, int(round(6 * scale)))
        w_contour = max(2, int(round(2.5 * scale)))
        w_crease = max(1, int(round(1.5 * scale)))

        # 1. Cast shadow onto underlying slate
        draw.rectangle([0, y1, width, y1 + sh_drop], fill=_scale_rgb(ink_soft, 0.7))
        draw.line([(0, y1 + 1), (width, y1 + 1)], fill=ink_soft, width=w_crease)

        # 2. Main iron plate body
        draw.rectangle([0, y0, width, y1], fill=iron_base)

        # 3. Lit bevel on top, shadow bevel on bottom
        cur_bw = min(bevel_w, h_strap // 2)
        for i in range(cur_bw):
            t = 1.0 - (i / max(1, cur_bw))
            hl = _mix_rgb(iron_base, iron_light, 0.85 * t)
            sh = _mix_rgb(iron_base, iron_dark, 0.90 * t)
            draw.line([(0, y0 + i), (width, y0 + i)], fill=hl, width=1)
            draw.line([(0, y1 - i), (width, y1 - i)], fill=sh, width=1)

        # 4. Specular gleam highlight
        sheen_y = y0 + max(cur_bw, h_strap // 3)
        gleam_col = _mix_rgb(iron_light, (255, 255, 255), 0.45)
        draw.line([(0, sheen_y), (width, sheen_y)], fill=gleam_col, width=w_crease)

        # 5. Hand-inked inner crease lines
        draw.line([(0, y0 + cur_bw), (width, y0 + cur_bw)], fill=ink_soft, width=1)
        draw.line([(0, y1 - cur_bw), (width, y1 - cur_bw)], fill=ink_soft, width=1)

        # 6. Chipped bevels
        if chip_bevels:
            for _ in range(rng.randint(2, 5)):
                cx = rng.randint(20, width - 20)
                is_top = rng.random() < 0.5
                cy = y0 if is_top else y1
                cw_chip = rng.randint(int(6 * scale), int(14 * scale))
                cd_chip = rng.randint(int(3 * scale), int(6 * scale))
                if is_top:
                    poly = [(cx - cw_chip, cy), (cx, cy + cd_chip), (cx + cw_chip, cy)]
                    draw.polygon(poly, fill=iron_dark)
                    draw.line([(cx - cw_chip, cy), (cx, cy + cd_chip)], fill=gleam_col, width=1)
                else:
                    poly = [(cx - cw_chip, cy), (cx, cy - cd_chip), (cx + cw_chip, cy)]
                    draw.polygon(poly, fill=ink)
                    draw.line([(cx - cw_chip, cy), (cx, cy - cd_chip)], fill=iron_light, width=1)

        # 7. Bold dark ink contour lines with wobble
        draw_wobbly_line(draw, (0, y0), (width, y0), color=ink, width=w_contour, jitter=0.7 * scale, rng=rng)
        draw_wobbly_line(draw, (0, y1), (width, y1), color=ink, width=w_contour, jitter=0.7 * scale, rng=rng)

        # 8. Subtle cross-hatching in recesses
        if cross_hatching:
            draw_cross_hatching(
                draw,
                (0, y0, width, y1),
                color=ink_soft,
                spacing=max(3, int(round(8 * scale))),
                length=max(3, int(round(10 * scale))),
                width=max(1, int(round(scale))),
                border_only=True,
                border_thickness=max(3, int(round(6 * scale))),
            )

    def draw_vert_strap(x0: int, x1: int) -> None:
        if x1 <= x0:
            return
        w_strap = x1 - x0
        sh_drop = max(2, int(round(6 * scale)))
        w_contour = max(2, int(round(2.5 * scale)))
        w_crease = max(1, int(round(1.5 * scale)))

        # 1. Cast shadow to right
        draw.rectangle([x1, 0, x1 + sh_drop, height], fill=_scale_rgb(ink_soft, 0.7))
        draw.line([(x1 + 1, 0), (x1 + 1, height)], fill=ink_soft, width=w_crease)

        # 2. Main iron plate body
        draw.rectangle([x0, 0, x1, height], fill=iron_base)

        # 3. Lit bevel on left, shadow bevel on right
        cur_bw = min(bevel_w, w_strap // 2)
        for i in range(cur_bw):
            t = 1.0 - (i / max(1, cur_bw))
            hl = _mix_rgb(iron_base, iron_light, 0.85 * t)
            sh = _mix_rgb(iron_base, iron_dark, 0.90 * t)
            draw.line([(x0 + i, 0), (x0 + i, height)], fill=hl, width=1)
            draw.line([(x1 - i, 0), (x1 - i, height)], fill=sh, width=1)

        # 4. Specular gleam highlight
        sheen_x = x0 + max(cur_bw, w_strap // 3)
        gleam_col = _mix_rgb(iron_light, (255, 255, 255), 0.45)
        draw.line([(sheen_x, 0), (sheen_x, height)], fill=gleam_col, width=w_crease)

        # 5. Hand-inked inner crease lines
        draw.line([(x0 + cur_bw, 0), (x0 + cur_bw, height)], fill=ink_soft, width=1)
        draw.line([(x1 - cur_bw, 0), (x1 - cur_bw, height)], fill=ink_soft, width=1)

        # 6. Chipped bevels
        if chip_bevels:
            for _ in range(rng.randint(2, 5)):
                cy = rng.randint(20, height - 20)
                is_left = rng.random() < 0.5
                cx = x0 if is_left else x1
                ch_h = rng.randint(int(6 * scale), int(14 * scale))
                cd = rng.randint(int(3 * scale), int(6 * scale))
                if is_left:
                    poly = [(cx, cy - ch_h), (cx + cd, cy), (cx, cy + ch_h)]
                    draw.polygon(poly, fill=iron_dark)
                    draw.line([(cx, cy - ch_h), (cx + cd, cy)], fill=gleam_col, width=1)
                else:
                    poly = [(cx, cy - ch_h), (cx - cd, cy), (cx, cy + ch_h)]
                    draw.polygon(poly, fill=ink)
                    draw.line([(cx, cy - ch_h), (cx - cd, cy)], fill=iron_light, width=1)

        # 7. Bold dark ink contour lines
        draw_wobbly_line(draw, (x0, 0), (x0, height), color=ink, width=w_contour, jitter=0.7 * scale, rng=rng)
        draw_wobbly_line(draw, (x1, 0), (x1, height), color=ink, width=w_contour, jitter=0.7 * scale, rng=rng)

        # 8. Subtle cross-hatching in recesses
        if cross_hatching:
            draw_cross_hatching(
                draw,
                (x0, 0, x1, height),
                color=ink_soft,
                spacing=max(3, int(round(8 * scale))),
                length=max(3, int(round(10 * scale))),
                width=max(1, int(round(scale))),
                border_only=True,
                border_thickness=max(3, int(round(6 * scale))),
            )

    def draw_corner_bracket(cx: int, cy: int, dx: int, dy: int) -> None:
        arm_len = max(18, int(round(40 * scale)))
        arm_w = max(8, int(round(16 * scale)))
        w_contour = max(2, int(round(2.5 * scale)))

        p0 = (cx, cy)
        p1 = (cx + dx * arm_len, cy)
        p2 = (cx + dx * arm_len, cy + dy * arm_w)
        p3 = (cx + dx * arm_w, cy + dy * arm_w)
        p4 = (cx + dx * arm_w, cy + dy * arm_len)
        p5 = (cx, cy + dy * arm_len)
        pts = [p0, p1, p2, p3, p4, p5]

        sh_off = max(2, int(round(4 * scale)))
        sh_pts = [(x + sh_off, y + sh_off) for x, y in pts]
        draw.polygon(sh_pts, fill=_scale_rgb(ink_soft, 0.7))

        draw.polygon(pts, fill=iron_base)

        hl_pts = [p0, p1, p2] if dy > 0 else [p5, p0, p1]
        draw.line(hl_pts, fill=iron_light, width=max(1, int(round(1.5 * scale))))
        sh_pts_in = [p2, p3, p4]
        draw.line(sh_pts_in, fill=iron_dark, width=max(1, int(round(1.5 * scale))))

        draw.line([p0, p3], fill=ink_soft, width=1)

        for i in range(len(pts)):
            pt_a = pts[i]
            pt_b = pts[(i + 1) % len(pts)]
            draw.line([pt_a, pt_b], fill=ink, width=w_contour)

        if cross_hatching:
            bx_min = min(cx, cx + dx * arm_w)
            bx_max = max(cx, cx + dx * arm_w)
            by_min = min(cy, cy + dy * arm_w)
            by_max = max(cy, cy + dy * arm_w)
            draw_cross_hatching(
                draw,
                (bx_min, by_min, bx_max, by_max),
                color=ink_soft,
                spacing=max(3, int(round(6 * scale))),
                length=max(3, int(round(7 * scale))),
                width=1,
            )

        rx1 = cx + dx * (arm_len * 0.65)
        ry1 = cy + dy * (arm_w * 0.50)
        _draw_iron_rivet(draw, rx1, ry1, rivet_r, iron_base, iron_light, ink, scale=scale)

        rx2 = cx + dx * (arm_w * 0.50)
        ry2 = cy + dy * (arm_len * 0.65)
        _draw_iron_rivet(draw, rx2, ry2, rivet_r, iron_base, iron_light, ink, scale=scale)

    cw = width // cols
    ch = height // rows
    half_sw = strap_w // 2

    if style == "CrossGrid":
        for r in range(rows + 1):
            y_mid = (r * ch) % height
            draw_horiz_strap(y_mid - half_sw, y_mid + half_sw)

        for c in range(cols + 1):
            x_mid = (c * cw) % width
            draw_vert_strap(x_mid - half_sw, x_mid + half_sw)

        for r in range(rows + 1):
            y_mid = (r * ch) % height
            for sx in range(rivet_spacing // 2, width, rivet_spacing):
                if not any(abs(sx - (c * cw % width)) < strap_w for c in range(cols + 1)):
                    _draw_iron_rivet(draw, sx, y_mid, rivet_r, iron_base, iron_light, ink, scale=scale)

        for c in range(cols + 1):
            x_mid = (c * cw) % width
            for sy in range(rivet_spacing // 2, height, rivet_spacing):
                if not any(abs(sy - (r * ch % height)) < strap_w for r in range(rows + 1)):
                    _draw_iron_rivet(draw, x_mid, sy, rivet_r, iron_base, iron_light, ink, scale=scale)

        for r in range(rows + 1):
            y_mid = (r * ch) % height
            for c in range(cols + 1):
                x_mid = (c * cw) % width
                d_size = strap_w + max(4, int(round(8 * scale)))
                half_d = d_size // 2
                pts_sq = [
                    (x_mid - half_d, y_mid - half_d),
                    (x_mid + half_d, y_mid - half_d),
                    (x_mid + half_d, y_mid + half_d),
                    (x_mid - half_d, y_mid + half_d),
                ]
                draw.polygon(pts_sq, fill=iron_base)
                draw.line([pts_sq[0], pts_sq[1]], fill=iron_light, width=max(1, int(round(1.5 * scale))))
                draw.line([pts_sq[0], pts_sq[3]], fill=iron_light, width=max(1, int(round(1.5 * scale))))
                draw.line([pts_sq[1], pts_sq[2]], fill=iron_dark, width=max(1, int(round(1.5 * scale))))
                draw.line([pts_sq[3], pts_sq[2]], fill=iron_dark, width=max(1, int(round(1.5 * scale))))
                for i in range(4):
                    draw.line([pts_sq[i], pts_sq[(i + 1) % 4]], fill=ink, width=max(2, int(round(2 * scale))))
                _draw_iron_rivet(draw, x_mid, y_mid, rivet_r + 1, iron_base, iron_light, ink, scale=scale)

        for r in range(rows):
            for c in range(cols):
                bx0 = c * cw + half_sw + max(2, int(round(4 * scale)))
                by0 = r * ch + half_sw + max(2, int(round(4 * scale)))
                bx1 = (c + 1) * cw - half_sw - max(2, int(round(4 * scale)))
                by1 = (r + 1) * ch - half_sw - max(2, int(round(4 * scale)))
                draw_corner_bracket(bx0, by0, 1, 1)
                draw_corner_bracket(bx1, by0, -1, 1)
                draw_corner_bracket(bx0, by1, 1, -1)
                draw_corner_bracket(bx1, by1, -1, -1)

    elif style == "Straps":
        for r in range(rows):
            y_mid = int((r + 0.5) * ch)
            draw_horiz_strap(y_mid - half_sw, y_mid + half_sw)
            for sx in range(rivet_spacing // 2, width, rivet_spacing):
                _draw_iron_rivet(draw, sx, y_mid, rivet_r, iron_base, iron_light, ink, scale=scale)

    elif style == "CornerBrackets":
        for r in range(rows):
            for c in range(cols):
                bx0 = c * cw + max(2, int(round(4 * scale)))
                by0 = r * ch + max(2, int(round(4 * scale)))
                bx1 = (c + 1) * cw - max(2, int(round(4 * scale)))
                by1 = (r + 1) * ch - max(2, int(round(4 * scale)))
                draw_corner_bracket(bx0, by0, 1, 1)
                draw_corner_bracket(bx1, by0, -1, 1)
                draw_corner_bracket(bx0, by1, 1, -1)
                draw_corner_bracket(bx1, by1, -1, -1)

    elif style == "BorderFramed":
        draw_horiz_strap(0, strap_w)
        draw_horiz_strap(height - strap_w, height)
        draw_vert_strap(0, strap_w)
        draw_vert_strap(width - strap_w, width)
        for sx in range(rivet_spacing, width - rivet_spacing // 2, rivet_spacing):
            _draw_iron_rivet(draw, sx, half_sw, rivet_r, iron_base, iron_light, ink, scale=scale)
            _draw_iron_rivet(draw, sx, height - half_sw, rivet_r, iron_base, iron_light, ink, scale=scale)
        for sy in range(rivet_spacing, height - rivet_spacing // 2, rivet_spacing):
            _draw_iron_rivet(draw, half_sw, sy, rivet_r, iron_base, iron_light, ink, scale=scale)
            _draw_iron_rivet(draw, width - half_sw, sy, rivet_r, iron_base, iron_light, ink, scale=scale)
        draw_corner_bracket(strap_w + 4, strap_w + 4, 1, 1)
        draw_corner_bracket(width - strap_w - 4, strap_w + 4, -1, 1)
        draw_corner_bracket(strap_w + 4, height - strap_w - 4, 1, -1)
        draw_corner_bracket(width - strap_w - 4, height - strap_w - 4, -1, -1)

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="IronReinforcement",
        category="Stylized",
        header_color=(92, 108, 138),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("iron_base", "Iron Base", "color"),
            PortDef("iron_light", "Iron Light", "color"),
            PortDef("iron_dark", "Iron Dark", "color"),
            PortDef("ink", "Ink Outline", "color"),
            PortDef("ink_soft", "Ink Soft", "color"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef("style", "Style", "choice", "CrossGrid", choices=("CrossGrid", "Straps", "CornerBrackets", "BorderFramed")),
            ParamDef("columns", "Columns", "int", 2, 1, 8, 1),
            ParamDef("rows", "Rows", "int", 2, 1, 8, 1),
            ParamDef("strap_width", "Strap Width", "int", 26, 8, 80, 2),
            ParamDef("rivet_spacing", "Rivet Spacing", "int", 52, 16, 160, 2),
            ParamDef("rivet_radius", "Rivet Radius", "int", 5, 2, 16, 1),
            ParamDef("bevel_width", "Bevel Width", "int", 4, 1, 12, 1),
            ParamDef("chip_bevels", "Chip Bevels", "bool", True),
            ParamDef("cross_hatching", "Cross-Hatching", "bool", True),
            ParamDef("seed", "Seed", "int", 301, 1, 9999, 1),
        ),
        evaluator=eval_iron_reinforcement,
        edition="paid",
    )
