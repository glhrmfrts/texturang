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


def eval_eldritch_stomach(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders an Eldritch Stomach Organ UI icon in Anime Hand-Drawn Dark Fantasy style:
    - Eldritch anatomical stomach pouch with esophagus sphincter, fundus dome, greater and lesser curvatures, and pyloric duodenum exit
    - Intricate mucosal gastric rugae folds and sinewy muscular striations
    - Branching gastroepiploic veins with eldritch caustic glow
    - Wet anime-style mucosal specular sheen & hand-inked crease lines
    - Occult central features: peering eldritch slit eye, caustic acid maw, glowing acid core, or raw visceral folds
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

    style = str(params.get("style", "OccultEyeStomach"))
    show_frame = bool(params.get("show_frame", True))
    stomach_scale = float(params.get("stomach_scale", 0.78))
    vein_density = max(0, min(16, int(params.get("vein_density", 6))))
    chipped_bevels = bool(params.get("chipped_bevels", True))
    cross_hatching = bool(params.get("cross_hatching", True))
    wet_sheen = float(params.get("wet_sheen", 0.55))
    seed = int(params.get("seed", 606))
    rng = random.Random(seed)

    # 1. Dungeon UI Slot Plaque Frame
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

    # 2. Stomach Silhouette Coordinates
    cx_s = width * 0.50
    cy_s = height * 0.52 if show_frame else height * 0.50
    base_r = width * 0.36 * stomach_scale

    # 3. Ambient Occlusion Drop Shadow
    sh_pts = get_stomach_contour(cx_s + max(3, int(round(7 * scale))), cy_s + max(4, int(round(10 * scale))), base_r, 1.0)
    draw.polygon(sh_pts, fill=_scale_rgb(ink, 0.45))

    # 4. Concentric Visceral Muscle Layers
    for frac, col in [
        (1.00, crevice_deep),
        (0.96, flesh_dark),
        (0.88, flesh_base),
        (0.74, flesh_bright),
    ]:
        c_pts = get_stomach_contour(cx_s, cy_s, base_r, frac)
        draw.polygon(c_pts, fill=col)

    # 5. Esophagus Conduit & Duodenum Sphincter Appendages
    eso_cx = cx_s - 0.03 * base_r
    eso_cy = cy_s - 0.74 * base_r
    eso_w = 0.22 * base_r
    eso_h = 0.28 * base_r
    eso_pts = [
        (eso_cx - eso_w * 0.5, eso_cy + eso_h * 0.4),
        (eso_cx - eso_w * 0.65, eso_cy - eso_h * 0.7),
        (eso_cx + eso_w * 0.45, eso_cy - eso_h * 0.8),
        (eso_cx + eso_w * 0.5, eso_cy + eso_h * 0.4),
    ]
    draw.polygon(eso_pts, fill=flesh_dark, outline=ink)
    for ring_i in [0.2, 0.5, 0.8]:
        ry = eso_cy - eso_h * (0.8 - ring_i)
        draw.line(
            [(eso_cx - eso_w * 0.55, ry), (eso_cx + eso_w * 0.45, ry - 3 * scale)],
            fill=flesh_highlight,
            width=max(1, int(round(2 * scale))),
        )
    draw.ellipse(
        [
            (eso_cx - eso_w * 0.65, eso_cy - eso_h * 0.8 - 4 * scale),
            (eso_cx + eso_w * 0.45, eso_cy - eso_h * 0.6),
        ],
        fill=crevice_deep,
        outline=ink,
        width=max(1, int(round(1.5 * scale))),
    )

    duo_cx = cx_s + 0.72 * base_r
    duo_cy = cy_s + 0.18 * base_r
    duo_w = 0.20 * base_r
    duo_h = 0.22 * base_r
    duo_pts = [
        (duo_cx - duo_w * 0.4, duo_cy + duo_h * 0.4),
        (duo_cx + duo_w * 0.6, duo_cy - duo_h * 0.3),
        (duo_cx + duo_w * 0.3, duo_cy - duo_h * 0.7),
        (duo_cx - duo_w * 0.5, duo_cy - duo_h * 0.1),
    ]
    draw.polygon(duo_pts, fill=flesh_dark, outline=ink)
    draw.ellipse(
        [
            (duo_cx + duo_w * 0.1, duo_cy - duo_h * 0.75),
            (duo_cx + duo_w * 0.65, duo_cy - duo_h * 0.25),
        ],
        fill=crevice_deep,
        outline=ink,
        width=max(1, int(round(1.5 * scale))),
    )
    draw.line(
        [(duo_cx + duo_w * 0.38, duo_cy - duo_h * 0.5), (duo_cx + duo_w * 0.42, duo_cy + duo_h * 0.2)],
        fill=eldritch_glow,
        width=max(1, int(round(2 * scale))),
    )

    # 6. Gastric Rugae Folds (Mucosal Ridges & Creases)
    rugae_lanes = [
        [
            (cx_s - 0.45 * base_r, cy_s - 0.70 * base_r),
            (cx_s - 0.55 * base_r, cy_s - 0.45 * base_r),
            (cx_s - 0.65 * base_r, cy_s - 0.15 * base_r),
        ],
        [
            (cx_s - 0.25 * base_r, cy_s - 0.65 * base_r),
            (cx_s - 0.38 * base_r, cy_s - 0.35 * base_r),
            (cx_s - 0.48 * base_r, cy_s + 0.05 * base_r),
            (cx_s - 0.50 * base_r, cy_s + 0.35 * base_r),
        ],
        [
            (cx_s - 0.08 * base_r, cy_s - 0.50 * base_r),
            (cx_s - 0.18 * base_r, cy_s - 0.18 * base_r),
            (cx_s - 0.22 * base_r, cy_s + 0.18 * base_r),
            (cx_s - 0.25 * base_r, cy_s + 0.52 * base_r),
        ],
        [
            (cx_s + 0.05 * base_r, cy_s - 0.25 * base_r),
            (cx_s - 0.02 * base_r, cy_s + 0.05 * base_r),
            (cx_s + 0.02 * base_r, cy_s + 0.38 * base_r),
            (cx_s - 0.05 * base_r, cy_s + 0.65 * base_r),
        ],
        [
            (cx_s + 0.15 * base_r, cy_s + 0.15 * base_r),
            (cx_s + 0.22 * base_r, cy_s + 0.42 * base_r),
            (cx_s + 0.38 * base_r, cy_s + 0.52 * base_r),
        ],
        [
            (cx_s + 0.28 * base_r, cy_s + 0.28 * base_r),
            (cx_s + 0.42 * base_r, cy_s + 0.38 * base_r),
            (cx_s + 0.55 * base_r, cy_s + 0.35 * base_r),
        ],
    ]

    for lane in rugae_lanes:
        draw.line(lane, fill=crevice_deep, width=max(2, int(round(5 * scale))), joint="curve")
        draw.line(lane, fill=ink_soft, width=max(1, int(round(2.5 * scale))), joint="curve")
        hl_lane = [(x - 1.5 * scale, y - 1.5 * scale) for x, y in lane]
        draw.line(hl_lane, fill=flesh_highlight, width=max(1, int(round(1.5 * scale))), joint="curve")

    # 7. Branching Gastric Veins
    if vein_density > 0:
        for v_idx in range(vein_density):
            v_seed = seed + v_idx * 23
            v_rng = random.Random(v_seed)
            vx = cx_s + v_rng.uniform(-base_r * 0.65, base_r * 0.50)
            vy = cy_s + v_rng.uniform(-base_r * 0.45, base_r * 0.45)
            v_pts = [(vx, vy)]
            v_steps = v_rng.randint(4, 7)
            cur_vx, cur_vy = vx, vy
            ang = v_rng.uniform(0, 2 * math.pi)
            for _ in range(v_steps):
                ang += v_rng.uniform(-0.4, 0.4)
                cur_vx += math.cos(ang) * (base_r * 0.10)
                cur_vy += math.sin(ang) * (base_r * 0.10)
                v_pts.append((cur_vx, cur_vy))

            draw.line(v_pts, fill=crevice_deep, width=max(2, int(round(3 * scale))), joint="curve")
            draw.line(v_pts, fill=vein_color, width=max(1, int(round(2 * scale))), joint="curve")
            v_hl = [(x, y - max(1, int(round(1 * scale)))) for x, y in v_pts]
            draw.line(v_hl, fill=eldritch_glow, width=max(1, int(round(1 * scale))), joint="curve")

    # 8. Eldritch Occult Center Feature
    corpus_cx = cx_s - 0.15 * base_r
    corpus_cy = cy_s + 0.10 * base_r

    if style == "OccultEyeStomach":
        eye_w = base_r * 0.28
        eye_h = base_r * 0.16
        draw.ellipse([(corpus_cx - eye_w - 5, corpus_cy - eye_h - 5), (corpus_cx + eye_w + 5, corpus_cy + eye_h + 5)], fill=crevice_deep, outline=ink, width=max(2, int(round(2.5 * scale))))
        draw.ellipse([(corpus_cx - eye_w, corpus_cy - eye_h), (corpus_cx + eye_w, corpus_cy + eye_h)], fill=eldritch_glow, outline=ink, width=max(1, int(round(2 * scale))))
        in_w, in_h = eye_w * 0.65, eye_h * 0.65
        draw.ellipse([(corpus_cx - in_w, corpus_cy - in_h), (corpus_cx + in_w, corpus_cy + in_h)], fill=_mix_rgb(eldritch_glow, (255, 255, 255), 0.45))
        pupil_w = max(2, int(round(4 * scale)))
        draw.ellipse([(corpus_cx - pupil_w, corpus_cy - eye_h + 2), (corpus_cx + pupil_w, corpus_cy + eye_h - 2)], fill=ink)
        draw.ellipse([(corpus_cx - eye_w * 0.35, corpus_cy - eye_h * 0.35), (corpus_cx - eye_w * 0.15, corpus_cy - eye_h * 0.15)], fill=(255, 255, 255))
        draw_wobbly_line(draw, (corpus_cx - eye_w * 1.1, corpus_cy - eye_h * 0.8), (corpus_cx + eye_w * 1.1, corpus_cy - eye_h * 0.8), color=ink, width=max(1, int(round(2 * scale))), jitter=0.5 * scale, rng=rng)

    elif style == "CausticMawStomach":
        maw_w = base_r * 0.32
        maw_h = base_r * 0.18
        maw_box = [(corpus_cx - maw_w, corpus_cy - maw_h), (corpus_cx + maw_w, corpus_cy + maw_h)]
        draw.ellipse(maw_box, fill=crevice_deep, outline=ink, width=max(2, int(round(3 * scale))))
        draw.ellipse([(corpus_cx - maw_w * 0.7, corpus_cy - maw_h * 0.6), (corpus_cx + maw_w * 0.7, corpus_cy + maw_h * 0.6)], fill=_mix_rgb(crevice_deep, eldritch_glow, 0.4))
        num_teeth = 7
        for t_i in range(num_teeth):
            tx = corpus_cx - maw_w * 0.65 + t_i * (maw_w * 1.3 / (num_teeth - 1))
            draw.polygon([(tx - 3 * scale, corpus_cy - maw_h * 0.5), (tx + 3 * scale, corpus_cy - maw_h * 0.5), (tx, corpus_cy - maw_h * 0.05)], fill=(240, 235, 215), outline=ink)
            draw.polygon([(tx - 3 * scale, corpus_cy + maw_h * 0.5), (tx + 3 * scale, corpus_cy + maw_h * 0.5), (tx, corpus_cy + maw_h * 0.05)], fill=(240, 235, 215), outline=ink)
        draw.ellipse([(corpus_cx - 2 * scale, corpus_cy - 2 * scale), (corpus_cx + 2 * scale, corpus_cy + 2 * scale)], fill=eldritch_glow)

    elif style == "AcidCoreStomach":
        core_r = base_r * 0.28
        for c_rad, c_col in [
            (core_r, crevice_deep),
            (core_r * 0.82, _mix_rgb(crevice_deep, eldritch_glow, 0.6)),
            (core_r * 0.65, eldritch_glow),
            (core_r * 0.40, _mix_rgb(eldritch_glow, (255, 255, 255), 0.6)),
            (core_r * 0.18, (255, 255, 255)),
        ]:
            draw.ellipse([(corpus_cx - c_rad, corpus_cy - c_rad), (corpus_cx + c_rad, corpus_cy + c_rad)], fill=c_col)
        for r_ang in [0.5, 1.8, 3.4, 4.8]:
            rx = corpus_cx + math.cos(r_ang) * core_r
            ry = corpus_cy + math.sin(r_ang) * core_r
            draw_wobbly_line(draw, (corpus_cx, corpus_cy), (rx, ry), color=ink, width=max(1, int(round(2 * scale))), jitter=0.5 * scale, rng=rng)

    elif style == "VisceralStomach":
        fissure_pts = [
            (corpus_cx - base_r * 0.28, corpus_cy - base_r * 0.12),
            (corpus_cx - base_r * 0.10, corpus_cy + base_r * 0.04),
            (corpus_cx + base_r * 0.05, corpus_cy - base_r * 0.02),
            (corpus_cx + base_r * 0.22, corpus_cy + base_r * 0.10),
        ]
        draw.line(fissure_pts, fill=crevice_deep, width=max(3, int(round(8 * scale))), joint="curve")
        draw.line(fissure_pts, fill=ink, width=max(2, int(round(4 * scale))), joint="curve")
        fissure_hl = [(x, y - max(1, int(round(2 * scale)))) for x, y in fissure_pts]
        draw.line(fissure_hl, fill=flesh_highlight, width=max(1, int(round(2 * scale))), joint="curve")

    # 9. Wet Anime-Style Specular Sheen
    if wet_sheen > 0.1:
        fundus_hl = [
            (cx_s - 0.72 * base_r, cy_s - 0.42 * base_r),
            (cx_s - 0.60 * base_r, cy_s - 0.68 * base_r),
            (cx_s - 0.35 * base_r, cy_s - 0.76 * base_r),
        ]
        draw.line(fundus_hl, fill=_mix_rgb(flesh_highlight, (255, 255, 255), wet_sheen), width=max(2, int(round(4 * scale))), joint="curve")
        draw.line(fundus_hl, fill=(255, 255, 255), width=max(1, int(round(2 * scale))), joint="curve")

        curvature_hl = [
            (cx_s - 0.78 * base_r, cy_s - 0.05 * base_r),
            (cx_s - 0.80 * base_r, cy_s + 0.22 * base_r),
            (cx_s - 0.65 * base_r, cy_s + 0.50 * base_r),
            (cx_s - 0.38 * base_r, cy_s + 0.68 * base_r),
        ]
        draw.line(curvature_hl, fill=_mix_rgb(flesh_highlight, (255, 255, 255), wet_sheen * 0.9), width=max(2, int(round(3.5 * scale))), joint="curve")
        draw.line(curvature_hl, fill=(255, 255, 255), width=max(1, int(round(1.5 * scale))), joint="curve")

        ant_cx = cx_s + 0.35 * base_r
        ant_cy = cy_s + 0.52 * base_r
        draw.ellipse([(ant_cx - 4 * scale, ant_cy - 4 * scale), (ant_cx + 4 * scale, ant_cy + 4 * scale)], fill=_mix_rgb(flesh_highlight, (255, 255, 255), 0.8))
        draw.ellipse([(ant_cx - 2 * scale, ant_cy - 2 * scale), (ant_cx + 2 * scale, ant_cy + 2 * scale)], fill=(255, 255, 255))

    # 10. Bold Dark Ink Contour Boundary
    stomach_contour = get_stomach_contour(cx_s, cy_s, base_r, 1.0)
    for i in range(len(stomach_contour)):
        p1 = stomach_contour[i]
        p2 = stomach_contour[(i + 1) % len(stomach_contour)]
        draw.line([p1, p2], fill=ink, width=max(2, int(round(3.2 * scale))))

    # 11. Subtle Cross-Hatching in Crevices
    if cross_hatching:
        lesser_box = (
            int(cx_s),
            int(cy_s - base_r * 0.30),
            int(cx_s + base_r * 0.40),
            int(cy_s + base_r * 0.35),
        )
        draw_cross_hatching(
            draw,
            lesser_box,
            color=ink_soft,
            spacing=max(3, int(round(6 * scale))),
            length=max(3, int(round(8 * scale))),
            width=1,
            border_only=False,
        )

        pylorus_box = (
            int(cx_s + base_r * 0.25),
            int(cy_s + base_r * 0.25),
            int(cx_s + base_r * 0.70),
            int(cy_s + base_r * 0.65),
        )
        draw_cross_hatching(
            draw,
            pylorus_box,
            color=ink_soft,
            spacing=max(3, int(round(6 * scale))),
            length=max(3, int(round(8 * scale))),
            width=1,
            border_only=False,
        )

    # 12. Output Mask
    mask_img = Image.new("L", (width, height), 0)
    mask_draw = ImageDraw.Draw(mask_img)
    mask_draw.polygon(stomach_contour, fill=255)
    mask_draw.polygon(eso_pts, fill=255)
    mask_draw.polygon(duo_pts, fill=255)
    mask_arr = np.array(mask_img, dtype=np.float32) / 255.0

    return {
        "out": pil_to_color_array(img),
        "mask": mask_arr,
    }


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="EldritchStomach",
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
        outputs=(
            PortDef("out", "Out", "color"),
            PortDef("mask", "Mask", "height"),
        ),
        params=(
            ParamDef(
                "style",
                "Style",
                "choice",
                "OccultEyeStomach",
                choices=("OccultEyeStomach", "CausticMawStomach", "AcidCoreStomach", "VisceralStomach"),
            ),
            ParamDef("show_frame", "Show Plaque Frame", "bool", True),
            ParamDef("stomach_scale", "Stomach Scale", "float", 0.78, 0.40, 1.20, 0.02),
            ParamDef("vein_density", "Vein Density", "int", 6, 0, 16, 1),
            ParamDef("chipped_bevels", "Chipped Bevels", "bool", True),
            ParamDef("cross_hatching", "Cross-Hatching", "bool", True),
            ParamDef("wet_sheen", "Wet Sheen", "float", 0.55, 0.0, 1.0, 0.05),
            ParamDef("seed", "Seed", "int", 606, 1, 9999, 1),
        ),
        evaluator=eval_eldritch_stomach,
        edition="paid",
    )
