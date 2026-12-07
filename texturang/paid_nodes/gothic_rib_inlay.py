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


def eval_gothic_rib_inlay(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders interlocking Gothic pointed arch / vesica piscis stone ribs and
    vertical border curbs with ink outlines, bevel edges, and transverse segment joints.
    """
    stone_inlay = _arr_to_mean_rgb(inputs.get("stone_inlay"), (222, 188, 152))
    stone_light = _arr_to_mean_rgb(inputs.get("stone_light"), (191, 154, 122))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 18, 24))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), (61, 65, 65))

    draw = ImageDraw.Draw(img)

    cycles = max(1, int(params.get("cycles", 4)))
    curb_margin_base = int(params.get("curb_margin", 36))
    curb_width_base = int(params.get("curb_width", 32))
    rib_width_base = int(params.get("rib_width", 30))
    arch_reach = float(params.get("arch_reach", 0.58))
    arch_span = float(params.get("arch_span", 1.50))
    joint_divs = max(2, int(params.get("joint_divisions", 9)))
    side_curbs = bool(params.get("side_curbs", True))

    scale = 1.0 if width == 512 else (width / 512.0)

    def _sc(val: float) -> int:
        return max(1, int(round(val * scale)))

    def draw_rib_curve(pts: List[Tuple[float, float]], rib_width: int = 34) -> None:
        rw_ink = _sc(rib_width + 10)
        rw_light = _sc(rib_width + 2)
        rw_inlay = _sc(max(2, rib_width - 6))
        j_width = _sc(3)
        half = (rib_width + 4) * 0.5 * scale

        draw.line(pts, fill=ink, width=rw_ink, joint="curve")
        draw.line(pts, fill=stone_light, width=rw_light, joint="curve")
        draw.line(pts, fill=stone_inlay, width=rw_inlay, joint="curve")

        step = max(2, len(pts) // joint_divs)
        for idx in range(step, len(pts) - 1, step):
            p_prev = pts[idx - 1]
            p_next = pts[idx + 1]
            tx, ty = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
            ln = math.hypot(tx, ty)
            if ln > 1e-4:
                nx, ny = -ty / ln, tx / ln
                cx, cy = pts[idx]
                draw.line(
                    [(cx - nx * half, cy - ny * half), (cx + nx * half, cy + ny * half)],
                    fill=ink,
                    width=j_width,
                )

    x_margin = int(round(curb_margin_base * scale))
    if side_curbs:
        y_step = max(2, int(round(16 * (height / 1024.0))))
        for x_border in (x_margin, width - x_margin):
            border_pts = [(float(x_border), float(y)) for y in range(0, height + y_step, y_step)]
            draw_rib_curve(border_pts, rib_width=curb_width_base)

    period = height // cycles if height >= cycles else height
    for cycle in range(-1, height // max(1, period) + 2):
        y_base = cycle * period
        left_arch: List[Tuple[float, float]] = []
        right_arch: List[Tuple[float, float]] = []
        steps = 48
        for i in range(steps + 1):
            t = i / steps
            y = y_base + t * period * arch_span
            arch_wave = math.sin(t * math.pi)
            lx = x_margin + arch_wave * (width * arch_reach)
            rx = (width - x_margin) - arch_wave * (width * arch_reach)
            left_arch.append((lx, y))
            right_arch.append((rx, y))

        draw_rib_curve(left_arch, rib_width=rib_width_base)
        draw_rib_curve(right_arch, rib_width=rib_width_base)

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="GothicRibInlay",
        category="Stylized",
        header_color=(72, 152, 118),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("stone_inlay", "Inlay Fill", "color"),
            PortDef("stone_light", "Rib Bevel", "color"),
            PortDef("ink", "Ink Outline", "color"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef("cycles", "Arch Cycles", "int", 4, 1, 12, 1),
            ParamDef("curb_margin", "Curb Margin", "int", 36, 8, 120, 2),
            ParamDef("curb_width", "Curb Width", "int", 32, 8, 80, 2),
            ParamDef("rib_width", "Arch Rib Width", "int", 30, 8, 80, 2),
            ParamDef("arch_reach", "Arch Reach", "float", 0.58, 0.15, 0.90, 0.02),
            ParamDef("arch_span", "Arch Span", "float", 1.50, 0.50, 2.50, 0.05),
            ParamDef("joint_divisions", "Joint Divisions", "int", 9, 2, 20, 1),
            ParamDef("side_curbs", "Side Curbs", "bool", True),
        ),
        evaluator=eval_gothic_rib_inlay,
        edition="paid",
    )
