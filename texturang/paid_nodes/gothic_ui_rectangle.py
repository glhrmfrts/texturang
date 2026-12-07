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


def eval_gothic_ui_rectangle(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders an ornate Gothic UI Frame / Rectangle container in Anime Hand-Drawn
    Dark Fantasy style (matching GothicUIPlaque):
    - Deep drop shadow, dark iron/stone outer frame, and elevated inner velvet slab.
    - Directional light bevels (highlight on top/lit edges, deep ink on bottom/shadow edges).
    - Optional chipped stone/metal bevel nicks.
    - Hand-drawn wobbly ink linework and crevice hatching along inner margins.
    - Metallic corner studs with specular highlights.
    - Returns both colored texture ('out') and grayscale mask ('mask').
    """
    flesh_highlight = _arr_to_mean_rgb(inputs.get("flesh_highlight"), (232, 118, 122))
    crevice_deep = _arr_to_mean_rgb(inputs.get("crevice_deep"), (58, 18, 38))
    vein_color = _arr_to_mean_rgb(inputs.get("vein_color"), (186, 42, 64))
    fill = _arr_to_mean_rgb(inputs.get("fill"), (34, 28, 42))
    frame = _arr_to_mean_rgb(inputs.get("frame"), (24, 20, 30))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 12, 24))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (42, 20, 36))
    seed = int(params.get("seed", 606))
    rng = random.Random(seed)

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), (16, 12, 22))

    draw = ImageDraw.Draw(img)
    mask_img = Image.new("L", (width, height), 0)
    draw_mask = ImageDraw.Draw(mask_img)

    scale_x = width / 512.0
    scale_y = height / 512.0
    scale = (scale_x + scale_y) * 0.5

    cx = float(params.get("cx", 0.50)) * width
    cy = float(params.get("cy", 0.50)) * height
    rw = max(16.0, float(params.get("rect_w", params.get("width", 0.76))) * width)
    rh = max(16.0, float(params.get("rect_h", params.get("height", 0.54))) * height)
    hw = rw * 0.5
    hh = rh * 0.5

    chamfer_param = float(params.get("corner_chamfer", 0.06))
    chamfer = max(0.0, min(min(hw, hh) * 0.5, chamfer_param * min(width, height)))

    border_param = float(params.get("border_width", 0.06))
    border_w = max(4.0, border_param * min(width, height))

    chipped_bevels = bool(params.get("chipped_bevels", True))
    cross_hatching = bool(params.get("cross_hatching", True))
    studs = bool(params.get("studs", True))

    x0 = cx - hw
    x1 = cx + hw
    y0 = cy - hh
    y1 = cy + hh

    if chamfer > 1.0:
        rect_pts = [
            (x0 + chamfer, y0),
            (x1 - chamfer, y0),
            (x1, y0 + chamfer),
            (x1, y1 - chamfer),
            (x1 - chamfer, y1),
            (x0 + chamfer, y1),
            (x0, y1 - chamfer),
            (x0, y0 + chamfer),
        ]
    else:
        rect_pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    # 1. Drop shadow beneath the frame
    sh_offset = height * 0.022
    sh_pts = [(x, y + sh_offset) for x, y in rect_pts]
    draw.polygon(sh_pts, fill=_scale_rgb(ink, 0.4))

    # 2. Outer frame fill and mask
    draw.polygon(rect_pts, fill=frame)
    draw_mask.polygon(rect_pts, fill=255)

    # 3. Inner elevated panel fill
    in_hw = max(4.0, hw - border_w)
    in_hh = max(4.0, hh - border_w)
    in_x0 = cx - in_hw
    in_x1 = cx + in_hw
    in_y0 = cy - in_hh
    in_y1 = cy + in_hh
    in_chamfer = max(0.0, chamfer - border_w * 0.45)

    if in_chamfer > 1.0:
        inner_pts = [
            (in_x0 + in_chamfer, in_y0),
            (in_x1 - in_chamfer, in_y0),
            (in_x1, in_y0 + in_chamfer),
            (in_x1, in_y1 - in_chamfer),
            (in_x1 - in_chamfer, in_y1),
            (in_x0 + in_chamfer, in_y1),
            (in_x0, in_y1 - in_chamfer),
            (in_x0, in_y0 + in_chamfer),
        ]
    else:
        inner_pts = [(in_x0, in_y0), (in_x1, in_y0), (in_x1, in_y1), (in_x0, in_y1)]

    draw.polygon(inner_pts, fill=fill)

    # Inner crevice border
    draw.polygon(inner_pts, outline=ink, width=max(1, int(round(2 * scale))))

    # 4. Bevel Highlights on outer edges (directional lighting)
    num_pts = len(rect_pts)
    bevel_col_hl = _mix_rgb((90, 80, 110), flesh_highlight, 0.25)
    for i in range(num_pts):
        p1 = rect_pts[i]
        p2 = rect_pts[(i + 1) % num_pts]
        mid_y = (p1[1] + p2[1]) * 0.5
        b_col = bevel_col_hl if mid_y < cy else ink
        draw.line([p1, p2], fill=b_col, width=max(2, int(round(4 * scale))))

    # 5. Chipped bevel nicks
    if chipped_bevels:
        for i in range(num_pts):
            if rng.random() < 0.5:
                p1 = rect_pts[i]
                p2 = rect_pts[(i + 1) % num_pts]
                mx = (p1[0] + p2[0]) * 0.5
                my = (p1[1] + p2[1]) * 0.5
                ch_w = rng.uniform(4 * scale, 10 * scale)
                draw.line(
                    [(mx - ch_w, my), (mx + ch_w, my)],
                    fill=bevel_col_hl,
                    width=max(1, int(round(1.5 * scale))),
                )

    # 6. Wobbly hand-inked line around the outer frame
    for i in range(num_pts):
        draw_wobbly_line(
            draw,
            rect_pts[i],
            rect_pts[(i + 1) % num_pts],
            color=ink,
            width=max(2, int(round(3 * scale))),
            jitter=0.6 * scale,
            rng=rng,
        )

    # 7. Corner Studs / Rivets
    if studs:
        sr = min(width, height) * 0.022
        stud_inset_x = hw - border_w * 0.5
        stud_inset_y = hh - border_w * 0.5
        stud_positions = [
            (cx - stud_inset_x, cy - stud_inset_y),
            (cx + stud_inset_x, cy - stud_inset_y),
            (cx + stud_inset_x, cy + stud_inset_y),
            (cx - stud_inset_x, cy + stud_inset_y),
        ]
        if rw > rh * 1.5:
            stud_positions.append((cx, cy - stud_inset_y))
            stud_positions.append((cx, cy + stud_inset_y))
        elif rh > rw * 1.5:
            stud_positions.append((cx - stud_inset_x, cy))
            stud_positions.append((cx + stud_inset_x, cy))

        for sx, sy in stud_positions:
            draw.ellipse(
                [(sx - sr + 2, sy - sr + 2), (sx + sr + 2, sy + sr + 2)],
                fill=ink_soft,
            )
            draw.ellipse(
                [(sx - sr, sy - sr), (sx + sr, sy + sr)],
                fill=crevice_deep,
                outline=ink,
                width=max(1, int(round(1.5 * scale))),
            )
            draw.ellipse(
                [(sx - sr * 0.35, sy - sr * 0.35), (sx + sr * 0.35, sy + sr * 0.35)],
                fill=_mix_rgb(flesh_highlight, (255, 255, 255), 0.7),
            )

    # 8. Cross-Hatching along inner crevice border
    if cross_hatching:
        draw_cross_hatching(
            draw,
            (int(in_x0), int(in_y0), int(in_x1), int(in_y1)),
            color=ink_soft,
            spacing=max(3, int(round(8 * scale))),
            length=max(3, int(round(9 * scale))),
            width=1,
            seed=seed,
            border_only=True,
            border_thickness=max(12, int(round(24 * scale))),
        )

    mask_arr = np.asarray(mask_img, dtype=np.float32) / 255.0
    return {"out": pil_to_color_array(img), "mask": mask_arr}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="GothicUIRectangle",
        category="Stylized",
        header_color=(175, 48, 68),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("fill", "Fill", "color"),
            PortDef("frame", "Frame", "color"),
            PortDef("flesh_highlight", "Flesh Highlight", "color"),
            PortDef("crevice_deep", "Deep Crevice", "color"),
            PortDef("vein_color", "Vein", "color"),
            PortDef("ink", "Ink Outline", "color"),
            PortDef("ink_soft", "Ink Soft", "color"),
        ),
        outputs=(
            PortDef("out", "Out", "color"),
            PortDef("mask", "Mask", "height"),
        ),
        params=(
            ParamDef("cx", "Center X", "float", 0.50, 0.0, 1.0, 0.01),
            ParamDef("cy", "Center Y", "float", 0.50, 0.0, 1.0, 0.01),
            ParamDef("rect_w", "Width", "float", 0.76, 0.05, 1.0, 0.01),
            ParamDef("rect_h", "Height", "float", 0.54, 0.05, 1.0, 0.01),
            ParamDef("corner_chamfer", "Corner Chamfer", "float", 0.06, 0.0, 0.25, 0.01),
            ParamDef("border_width", "Frame Width", "float", 0.06, 0.02, 0.20, 0.01),
            ParamDef("studs", "Corner Studs", "bool", True),
            ParamDef("chipped_bevels", "Chipped Bevels", "bool", True),
            ParamDef("cross_hatching", "Cross-Hatching", "bool", True),
            ParamDef("seed", "Seed", "int", 606, 1, 9999, 1),
        ),
        evaluator=eval_gothic_ui_rectangle,
        edition="paid",
    )
