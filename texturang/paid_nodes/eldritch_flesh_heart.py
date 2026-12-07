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

from texturang.paid_nodes.gothic_ui_plaque import eval_gothic_ui_plaque


def eval_eldritch_flesh_heart(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders an Eldritch Flesh Heart UI icon in Anime Hand-Drawn Dark Fantasy style:
    - Eldritch anatomical heart with muscle lobing, aortic arch vessels, sinewy striations
    - Pulsating arterial veins with eldritch energy glow
    - Central occult feature: peering slit eye, pulsing energy fissure, or slumbering fold
    - Wet anime-style specular highlights & hand-inked crease lines
    - Framed within an ornate dark fantasy dungeon slot plaque with chipped bevels, studs, and cross-hatching
    """
    flesh_base = _arr_to_mean_rgb(inputs.get("flesh_base"), (156, 38, 56))
    flesh_dark = _arr_to_mean_rgb(inputs.get("flesh_dark"), (104, 26, 46))
    flesh_bright = _arr_to_mean_rgb(inputs.get("flesh_bright"), (198, 62, 74))
    flesh_highlight = _arr_to_mean_rgb(inputs.get("flesh_highlight"), (232, 118, 122))
    crevice_deep = _arr_to_mean_rgb(inputs.get("crevice_deep"), (58, 18, 38))
    vein_color = _arr_to_mean_rgb(inputs.get("vein_color"), (125, 18, 38))
    eldritch_glow = _arr_to_mean_rgb(inputs.get("eldritch_glow"), (110, 210, 245))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 12, 24))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (42, 20, 36))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), (16, 12, 22))

    draw = ImageDraw.Draw(img)
    scale_x = width / 512.0
    scale_y = height / 512.0
    scale = (scale_x + scale_y) * 0.5

    style = str(params.get("style", "OccultEyeHeart"))
    show_frame = bool(params.get("show_frame", True))
    heart_scale = float(params.get("heart_scale", 0.76))
    vein_density = max(0, min(16, int(params.get("vein_density", 6))))
    chipped_bevels = bool(params.get("chipped_bevels", True))
    cross_hatching = bool(params.get("cross_hatching", True))
    wet_sheen = float(params.get("wet_sheen", 0.55))
    seed = int(params.get("seed", 606))
    rng = random.Random(seed)

    # 1. Dungeon UI Slot Plaque
    if show_frame:
        radius = width * 0.44
        cx, cy = width * 0.5, height * 0.5
        angles = [22.5 + i * 45 for i in range(8)]
        plaque_pts = [
            (cx + radius * math.cos(math.radians(a)), cy + radius * math.sin(math.radians(a)))
            for a in angles
        ]
        sh_offset = width * 0.025
        sh_pts = [(x, y + sh_offset) for x, y in plaque_pts]
        draw.polygon(sh_pts, fill=_scale_rgb(ink, 0.4))
        draw.polygon(plaque_pts, fill=(24, 20, 30))

        inner_rad = radius * 0.91
        inner_pts = [
            (cx + inner_rad * math.cos(math.radians(a)), cy + inner_rad * math.sin(math.radians(a)))
            for a in angles
        ]
        draw.polygon(inner_pts, fill=(34, 28, 42))

        bevel_col_hl = _mix_rgb((90, 80, 110), flesh_highlight, 0.25)
        for i in range(8):
            p1 = plaque_pts[i]
            p2 = plaque_pts[(i + 1) % 8]
            mid_y = (p1[1] + p2[1]) * 0.5
            b_col = bevel_col_hl if mid_y < cy else ink
            draw.line([p1, p2], fill=b_col, width=max(2, int(round(4 * scale))))

        if chipped_bevels:
            for i in range(8):
                if rng.random() < 0.5:
                    p1 = plaque_pts[i]
                    p2 = plaque_pts[(i + 1) % 8]
                    mx, my = (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5
                    ch_w = rng.uniform(4 * scale, 10 * scale)
                    draw.line([(mx - ch_w, my), (mx + ch_w, my)], fill=bevel_col_hl, width=max(1, int(round(1.5 * scale))))

        for i in range(8):
            draw_wobbly_line(draw, plaque_pts[i], plaque_pts[(i + 1) % 8], color=ink, width=max(2, int(round(3 * scale))), jitter=0.6 * scale, rng=rng)

        cardinal_angles = [0, 90, 180, 270]
        stud_rad = radius * 0.84
        for ca in cardinal_angles:
            sx = cx + stud_rad * math.cos(math.radians(ca))
            sy = cy + stud_rad * math.sin(math.radians(ca))
            sr = width * 0.024
            draw.ellipse([(sx - sr + 2, sy - sr + 2), (sx + sr + 2, sy + sr + 2)], fill=ink_soft)
            draw.ellipse([(sx - sr, sy - sr), (sx + sr, sy + sr)], fill=crevice_deep, outline=ink, width=max(1, int(round(1.5 * scale))))
            draw.ellipse([(sx - sr * 0.35, sy - sr * 0.35), (sx + sr * 0.35, sy + sr * 0.35)], fill=_mix_rgb(flesh_highlight, (255, 255, 255), 0.7))

        if cross_hatching:
            draw_cross_hatching(
                draw,
                (int(cx - inner_rad), int(cy - inner_rad), int(cx + inner_rad), int(cy + inner_rad)),
                color=ink_soft,
                spacing=max(3, int(round(8 * scale))),
                length=max(3, int(round(9 * scale))),
                width=1,
                border_only=True,
                border_thickness=max(12, int(round(24 * scale))),
            )

    # 2. Eldritch Flesh Heart Silhouette & Geometry
    cx_h = width * 0.50
    cy_h = height * 0.54 if show_frame else height * 0.50
    base_r = width * 0.38 * heart_scale

    def get_heart_curve(center_x: float, center_y: float, rad: float, scale_mult: float = 1.0) -> List[Tuple[float, float]]:
        c_pts: List[Tuple[float, float]] = []
        r_cur = rad * scale_mult
        for deg in range(0, 360, 4):
            t = math.radians(deg)
            x = center_x + r_cur * (16.0 * (math.sin(t) ** 3)) / 16.0
            y = center_y - r_cur * (13.0 * math.cos(t) - 5.0 * math.cos(2 * t) - 2.0 * math.cos(3 * t) - math.cos(4 * t)) / 16.0
            c_pts.append((x, y))
        return c_pts

    cleft_x = cx_h
    cleft_y = cy_h - base_r * 0.32
    aorta_w = max(10, int(round(22 * scale * heart_scale)))

    # Aorta drop shadow
    aorta_shadow = [
        (cleft_x - aorta_w * 0.8 + 4, cleft_y + 6),
        (cleft_x - aorta_w * 0.5 + 4, cleft_y - base_r * 0.65 + 6),
        (cleft_x + aorta_w * 0.8 + 4, cleft_y - base_r * 0.55 + 6),
        (cleft_x + aorta_w * 0.9 + 4, cleft_y + 6),
    ]
    draw.polygon(aorta_shadow, fill=_scale_rgb(ink, 0.4))

    # Aorta main trunk
    aorta_pts = [
        (cleft_x - aorta_w * 0.8, cleft_y),
        (cleft_x - aorta_w * 0.5, cleft_y - base_r * 0.65),
        (cleft_x + aorta_w * 0.7, cleft_y - base_r * 0.58),
        (cleft_x + aorta_w * 0.8, cleft_y),
    ]
    draw.polygon(aorta_pts, fill=flesh_dark, outline=ink)
    draw.line([aorta_pts[0], aorta_pts[1], aorta_pts[2]], fill=flesh_highlight, width=max(1, int(round(2 * scale))))
    draw.line([(cleft_x - aorta_w * 0.2, cleft_y - base_r * 0.60), (cleft_x - aorta_w * 0.4, cleft_y - base_r * 0.82)], fill=flesh_dark, width=max(2, int(round(6 * scale))))
    draw.line([(cleft_x + aorta_w * 0.2, cleft_y - base_r * 0.55), (cleft_x + aorta_w * 0.4, cleft_y - base_r * 0.78)], fill=flesh_dark, width=max(2, int(round(6 * scale))))

    pulm_pts = [
        (cleft_x - aorta_w * 1.5, cleft_y - base_r * 0.15),
        (cleft_x - aorta_w * 2.2, cleft_y - base_r * 0.45),
        (cleft_x - aorta_w * 1.6, cleft_y - base_r * 0.48),
        (cleft_x - aorta_w * 1.0, cleft_y - base_r * 0.20),
    ]
    draw.polygon(pulm_pts, fill=crevice_deep, outline=ink)

    # Heart Ambient Occlusion Drop Shadow
    h_shadow = get_heart_curve(cx_h + max(3, int(round(8 * scale))), cy_h + max(4, int(round(12 * scale))), base_r)
    draw.polygon(h_shadow, fill=_scale_rgb(ink, 0.45))

    # Concentric visceral muscle layers
    for frac, col in [
        (1.00, crevice_deep),
        (0.96, flesh_dark),
        (0.88, flesh_base),
        (0.76, flesh_bright),
    ]:
        draw.polygon(get_heart_curve(cx_h, cy_h, base_r, frac), fill=col)

    # Sinewy muscle striations
    apex_x = cx_h
    apex_y = cy_h + base_r * (17.0 / 16.0)
    for s_lane in [-0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8]:
        s_pts: List[Tuple[float, float]] = []
        steps = 14
        start_x = cx_h + s_lane * base_r * 0.65
        start_y = cy_h - base_r * 0.35 + abs(s_lane) * base_r * 0.20
        for st in range(steps + 1):
            t_ratio = st / float(steps)
            curr_x = start_x + (apex_x - start_x) * (t_ratio ** 1.3) + math.sin(t_ratio * math.pi) * (s_lane * 14 * scale)
            curr_y = start_y + (apex_y - start_y) * t_ratio
            s_pts.append((curr_x, curr_y))
        s_col = _mix_rgb(flesh_bright, flesh_highlight, 0.45) if abs(s_lane) < 0.5 else flesh_dark
        draw.line(s_pts, fill=s_col, width=max(1, int(round(1.5 * scale))), joint="curve")

    # Central sulcus groove
    sulcus_pts = [
        (cleft_x, cleft_y),
        (cx_h - base_r * 0.08, cy_h),
        (cx_h - base_r * 0.04, cy_h + base_r * 0.50),
        (apex_x, apex_y),
    ]
    draw.line(sulcus_pts, fill=crevice_deep, width=max(2, int(round(4 * scale))), joint="curve")
    draw.line(sulcus_pts, fill=ink, width=max(1, int(round(2 * scale))), joint="curve")
    sulcus_hl = [(x + max(1, int(round(2 * scale))), y) for x, y in sulcus_pts]
    draw.line(sulcus_hl, fill=flesh_highlight, width=max(1, int(round(1.5 * scale))), joint="curve")

    # Branching arterial veins
    if vein_density > 0:
        for v_idx in range(vein_density):
            v_seed = seed + v_idx * 17
            v_rng = random.Random(v_seed)
            vx = cx_h + v_rng.uniform(-base_r * 0.55, base_r * 0.55)
            vy = cy_h - base_r * 0.15 + v_rng.uniform(-base_r * 0.2, base_r * 0.3)
            v_pts = [(vx, vy)]
            v_steps = v_rng.randint(4, 8)
            cur_vx, cur_vy = vx, vy
            ang = math.atan2(apex_y - vy, apex_x - vx) + v_rng.uniform(-0.4, 0.4)
            for _ in range(v_steps):
                ang += v_rng.uniform(-0.35, 0.35)
                cur_vx += math.cos(ang) * (base_r * 0.12)
                cur_vy += math.sin(ang) * (base_r * 0.12)
                v_pts.append((cur_vx, cur_vy))

            draw.line(v_pts, fill=crevice_deep, width=max(2, int(round(3 * scale))), joint="curve")
            draw.line(v_pts, fill=vein_color, width=max(1, int(round(2 * scale))), joint="curve")
            v_hl = [(x, y - max(1, int(round(1 * scale)))) for x, y in v_pts]
            draw.line(v_hl, fill=eldritch_glow, width=max(1, int(round(1 * scale))), joint="curve")

    # Occult Eldritch Center Feature
    if style == "OccultEyeHeart":
        eye_cx = cx_h
        eye_cy = cy_h + base_r * 0.10
        eye_w = base_r * 0.28
        eye_h = base_r * 0.16
        draw.ellipse([(eye_cx - eye_w - 4, eye_cy - eye_h - 4), (eye_cx + eye_w + 4, eye_cy + eye_h + 4)], fill=crevice_deep, outline=ink, width=max(2, int(round(2.5 * scale))))
        draw.ellipse([(eye_cx - eye_w, eye_cy - eye_h), (eye_cx + eye_w, eye_cy + eye_h)], fill=eldritch_glow, outline=ink, width=max(1, int(round(2 * scale))))
        in_w, in_h = eye_w * 0.65, eye_h * 0.65
        draw.ellipse([(eye_cx - in_w, eye_cy - in_h), (eye_cx + in_w, eye_cy + in_h)], fill=_mix_rgb(eldritch_glow, (255, 255, 255), 0.4))
        pupil_w = max(2, int(round(4 * scale)))
        draw.ellipse([(eye_cx - pupil_w, eye_cy - eye_h + 2), (eye_cx + pupil_w, eye_cy + eye_h - 2)], fill=ink)
        draw.ellipse([(eye_cx - eye_w * 0.35, eye_cy - eye_h * 0.35), (eye_cx - eye_w * 0.15, eye_cy - eye_h * 0.15)], fill=(255, 255, 255))
    elif style == "EldritchCoreHeart":
        core_cx = cx_h
        core_cy = cy_h + base_r * 0.10
        for c_rad, c_col in [
            (base_r * 0.28, crevice_deep),
            (base_r * 0.22, eldritch_glow),
            (base_r * 0.14, (255, 255, 255)),
        ]:
            draw.ellipse([(core_cx - c_rad, core_cy - c_rad), (core_cx + c_rad, core_cy + c_rad)], fill=c_col)
        for r_ang in [0.4, 1.8, 3.2, 4.6]:
            rx = core_cx + math.cos(r_ang) * (base_r * 0.28)
            ry = core_cy + math.sin(r_ang) * (base_r * 0.28)
            draw_wobbly_line(draw, (core_cx, core_cy), (rx, ry), color=ink, width=max(1, int(round(2 * scale))), jitter=0.5 * scale, rng=rng)
    elif style == "SlumberHeart":
        eye_cx = cx_h
        eye_cy = cy_h + base_r * 0.10
        eye_w = base_r * 0.25
        lash_pts = [
            (eye_cx - eye_w, eye_cy),
            (eye_cx - eye_w * 0.5, eye_cy + base_r * 0.08),
            (eye_cx, eye_cy + base_r * 0.10),
            (eye_cx + eye_w * 0.5, eye_cy + base_r * 0.08),
            (eye_cx + eye_w, eye_cy),
        ]
        draw.line(lash_pts, fill=ink, width=max(2, int(round(3.5 * scale))), joint="curve")
        draw.line(lash_pts, fill=flesh_highlight, width=max(1, int(round(1.5 * scale))), joint="curve")

    # Wet anime-style specular highlights
    if wet_sheen > 0.1:
        left_hl = [
            (cx_h - base_r * 0.65, cy_h - base_r * 0.35),
            (cx_h - base_r * 0.52, cy_h - base_r * 0.60),
            (cx_h - base_r * 0.30, cy_h - base_r * 0.55),
        ]
        draw.line(left_hl, fill=_mix_rgb(flesh_highlight, (255, 255, 255), wet_sheen), width=max(2, int(round(4 * scale))), joint="curve")
        draw.line(left_hl, fill=(255, 255, 255), width=max(1, int(round(2 * scale))), joint="curve")

        right_hl = [
            (cx_h + base_r * 0.28, cy_h - base_r * 0.50),
            (cx_h + base_r * 0.48, cy_h - base_r * 0.52),
            (cx_h + base_r * 0.60, cy_h - base_r * 0.30),
        ]
        draw.line(right_hl, fill=_mix_rgb(flesh_highlight, (255, 255, 255), wet_sheen), width=max(2, int(round(3.5 * scale))), joint="curve")
        draw.line(right_hl, fill=(255, 255, 255), width=max(1, int(round(1.5 * scale))), joint="curve")

    # Bold dark ink silhouette contour boundary
    heart_contour = get_heart_curve(cx_h, cy_h, base_r)
    for i in range(len(heart_contour)):
        p1 = heart_contour[i]
        p2 = heart_contour[(i + 1) % len(heart_contour)]
        draw.line([p1, p2], fill=ink, width=max(2, int(round(3 * scale))))

    # Localized cross-hatching in heart cleft
    if cross_hatching:
        cleft_box = (
            int(cx_h - base_r * 0.25),
            int(cy_h - base_r * 0.45),
            int(cx_h + base_r * 0.25),
            int(cy_h - base_r * 0.15),
        )
        draw_cross_hatching(
            draw,
            cleft_box,
            color=ink_soft,
            spacing=max(3, int(round(5 * scale))),
            length=max(3, int(round(7 * scale))),
            width=1,
            border_only=False,
        )

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="EldritchFleshHeart",
        category="Stylized",
        header_color=(175, 48, 68),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("flesh_base", "Flesh Base", "color"),
            PortDef("flesh_dark", "Flesh Dark", "color"),
            PortDef("flesh_bright", "Flesh Bright", "color"),
            PortDef("flesh_highlight", "Flesh Highlight", "color"),
            PortDef("crevice_deep", "Deep Crevice", "color"),
            PortDef("vein_color", "Vein", "color"),
            PortDef("eldritch_glow", "Eldritch Glow", "color"),
            PortDef("ink", "Ink Outline", "color"),
            PortDef("ink_soft", "Ink Soft", "color"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef(
                "style",
                "Style",
                "choice",
                "OccultEyeHeart",
                choices=("OccultEyeHeart", "EldritchCoreHeart", "SlumberHeart", "FleshHeart"),
            ),
            ParamDef("show_frame", "Show Plaque Frame", "bool", True),
            ParamDef("heart_scale", "Heart Scale", "float", 0.76, 0.40, 1.20, 0.02),
            ParamDef("vein_density", "Vein Density", "int", 6, 0, 16, 1),
            ParamDef("chipped_bevels", "Chipped Bevels", "bool", True),
            ParamDef("cross_hatching", "Cross-Hatching", "bool", True),
            ParamDef("wet_sheen", "Wet Sheen", "float", 0.55, 0.0, 1.0, 0.05),
            ParamDef("seed", "Seed", "int", 606, 1, 9999, 1),
        ),
        evaluator=eval_eldritch_flesh_heart,
        edition="paid",
    )
