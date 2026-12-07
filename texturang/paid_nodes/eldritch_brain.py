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


def eval_eldritch_brain(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders an Eldritch Brain UI icon in Anime Hand-Drawn Dark Fantasy style:
    - Eldritch anatomical brain with convoluted left and right cerebral hemispheres, longitudinal fissure, cerebellar folia, and brainstem cord
    - Meandering cortical gyri ridges and hand-inked deep sulci creases
    - Pulsating branching cerebral veins with eldritch energy glow
    - Wet anime-style specular highlights & hand-inked contour lines
    - Occult central features: peering eldritch occult slit eyes, glowing psionic core, writhing neuro-tentacles, or raw visceral convolutions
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

    style = str(params.get("style", "OccultEyeBrain"))
    show_frame = bool(params.get("show_frame", True))
    brain_scale = float(params.get("brain_scale", 0.78))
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

    # 2. Brain Silhouette & Center Coordinates
    cx_b = width * 0.50
    cy_b = height * 0.51 if show_frame else height * 0.50
    base_r = width * 0.37 * brain_scale

    # 3. Ambient Occlusion Drop Shadow
    sh_pts = get_brain_contour(cx_b + max(3, int(round(6 * scale))), cy_b + max(4, int(round(9 * scale))), base_r, 1.0)
    draw.polygon(sh_pts, fill=_scale_rgb(ink, 0.45))

    # 4. Concentric Cerebral Tissue Shading Layers
    for frac, col in [
        (1.00, crevice_deep),
        (0.96, flesh_dark),
        (0.88, flesh_base),
        (0.75, flesh_bright),
    ]:
        c_pts = get_brain_contour(cx_b, cy_b, base_r, frac)
        draw.polygon(c_pts, fill=col)

    # 5. Cerebellar Folia (Layered horizontal lamellae on lower lateral cerebellum lobes)
    cerebellar_lobes = [
        # Left cerebellum lobe
        (cx_b - 0.48 * base_r, cy_b + 0.56 * base_r, -1),
        # Right cerebellum lobe
        (cx_b + 0.48 * base_r, cy_b + 0.56 * base_r, 1),
    ]
    for cl_x, cl_y, sgn in cerebellar_lobes:
        for f_i in range(5):
            fy = cl_y - 0.12 * base_r + f_i * (0.06 * base_r)
            f_p0 = (cl_x - sgn * 0.18 * base_r, fy - 0.02 * base_r)
            f_p1 = (cl_x, fy)
            f_p2 = (cl_x + sgn * 0.18 * base_r, fy + 0.02 * base_r)
            folia_pts = catmull_rom(f_p0, f_p0, f_p1, f_p2, num_pts=6) + catmull_rom(f_p0, f_p1, f_p2, f_p2, num_pts=6)
            draw.line(folia_pts, fill=crevice_deep, width=max(2, int(round(3.5 * scale))), joint="curve")
            draw.line(folia_pts, fill=ink_soft, width=max(1, int(round(1.8 * scale))), joint="curve")
            f_hl = [(x, y - max(1, int(round(1.2 * scale)))) for x, y in folia_pts]
            draw.line(f_hl, fill=flesh_highlight, width=max(1, int(round(1.2 * scale))), joint="curve")

    # 6. Brainstem / Medulla Oblongata Rings & Columns
    stem_x = cx_b
    stem_y0 = cy_b + 0.65 * base_r
    stem_y1 = cy_b + 0.95 * base_r
    for ring_step in [0.25, 0.50, 0.75]:
        ry = stem_y0 + (stem_y1 - stem_y0) * ring_step
        rw = 0.16 * base_r
        draw.line([(stem_x - rw, ry), (stem_x + rw, ry)], fill=crevice_deep, width=max(2, int(round(3 * scale))))
        draw.line([(stem_x - rw, ry), (stem_x + rw, ry)], fill=ink, width=max(1, int(round(1.5 * scale))))
        draw.line([(stem_x - rw, ry - 1.5 * scale), (stem_x + rw * 0.5, ry - 1.5 * scale)], fill=flesh_highlight, width=max(1, int(round(1.5 * scale))))

    # 7. Longitudinal (Interhemispheric) Fissure along Midline
    fissure_pts = [
        (cx_b, cy_b - 0.74 * base_r),
        (cx_b - 0.02 * base_r, cy_b - 0.55 * base_r),
        (cx_b + 0.02 * base_r, cy_b - 0.35 * base_r),
        (cx_b - 0.01 * base_r, cy_b - 0.15 * base_r),
        (cx_b, cy_b + 0.05 * base_r),
        (cx_b - 0.02 * base_r, cy_b + 0.25 * base_r),
        (cx_b + 0.01 * base_r, cy_b + 0.45 * base_r),
        (cx_b, cy_b + 0.65 * base_r),
    ]
    draw.line(fissure_pts, fill=crevice_deep, width=max(3, int(round(7 * scale))), joint="curve")
    draw.line(fissure_pts, fill=ink, width=max(2, int(round(3.5 * scale))), joint="curve")
    fissure_hl = [(x - max(1, int(round(1.5 * scale))), y) for x, y in fissure_pts]
    draw.line(fissure_hl, fill=flesh_highlight, width=max(1, int(round(1.5 * scale))), joint="curve")

    # 8. Meandering Cerebral Gyri & Sulci
    gyri_lanes = [
        # Left Superior Frontal Gyrus
        [
            (cx_b - 0.04 * base_r, cy_b - 0.68 * base_r),
            (cx_b - 0.18 * base_r, cy_b - 0.76 * base_r),
            (cx_b - 0.38 * base_r, cy_b - 0.72 * base_r),
            (cx_b - 0.28 * base_r, cy_b - 0.58 * base_r),
            (cx_b - 0.05 * base_r, cy_b - 0.52 * base_r),
        ],
        # Left Middle Frontal Gyrus
        [
            (cx_b - 0.28 * base_r, cy_b - 0.58 * base_r),
            (cx_b - 0.52 * base_r, cy_b - 0.60 * base_r),
            (cx_b - 0.68 * base_r, cy_b - 0.44 * base_r),
            (cx_b - 0.46 * base_r, cy_b - 0.38 * base_r),
        ],
        # Left Precentral / Central Sulcus
        [
            (cx_b - 0.06 * base_r, cy_b - 0.38 * base_r),
            (cx_b - 0.28 * base_r, cy_b - 0.38 * base_r),
            (cx_b - 0.52 * base_r, cy_b - 0.22 * base_r),
            (cx_b - 0.74 * base_r, cy_b - 0.16 * base_r),
        ],
        # Left Sylvian / Lateral Sulcus
        [
            (cx_b - 0.08 * base_r, cy_b - 0.22 * base_r),
            (cx_b - 0.30 * base_r, cy_b - 0.18 * base_r),
            (cx_b - 0.56 * base_r, cy_b - 0.02 * base_r),
            (cx_b - 0.78 * base_r, cy_b + 0.06 * base_r),
        ],
        # Left Temporal Gyri
        [
            (cx_b - 0.08 * base_r, cy_b - 0.02 * base_r),
            (cx_b - 0.32 * base_r, cy_b + 0.06 * base_r),
            (cx_b - 0.60 * base_r, cy_b + 0.16 * base_r),
            (cx_b - 0.70 * base_r, cy_b + 0.32 * base_r),
        ],
        [
            (cx_b - 0.08 * base_r, cy_b + 0.16 * base_r),
            (cx_b - 0.28 * base_r, cy_b + 0.24 * base_r),
            (cx_b - 0.50 * base_r, cy_b + 0.36 * base_r),
            (cx_b - 0.35 * base_r, cy_b + 0.48 * base_r),
        ],
        # Right Superior Frontal Gyrus
        [
            (cx_b + 0.04 * base_r, cy_b - 0.68 * base_r),
            (cx_b + 0.18 * base_r, cy_b - 0.76 * base_r),
            (cx_b + 0.38 * base_r, cy_b - 0.72 * base_r),
            (cx_b + 0.28 * base_r, cy_b - 0.58 * base_r),
            (cx_b + 0.05 * base_r, cy_b - 0.52 * base_r),
        ],
        # Right Middle Frontal Gyrus
        [
            (cx_b + 0.28 * base_r, cy_b - 0.58 * base_r),
            (cx_b + 0.52 * base_r, cy_b - 0.60 * base_r),
            (cx_b + 0.68 * base_r, cy_b - 0.44 * base_r),
            (cx_b + 0.46 * base_r, cy_b - 0.38 * base_r),
        ],
        # Right Precentral / Central Sulcus
        [
            (cx_b + 0.06 * base_r, cy_b - 0.38 * base_r),
            (cx_b + 0.28 * base_r, cy_b - 0.38 * base_r),
            (cx_b + 0.52 * base_r, cy_b - 0.22 * base_r),
            (cx_b + 0.74 * base_r, cy_b - 0.16 * base_r),
        ],
        # Right Sylvian / Lateral Sulcus
        [
            (cx_b + 0.08 * base_r, cy_b - 0.22 * base_r),
            (cx_b + 0.30 * base_r, cy_b - 0.18 * base_r),
            (cx_b + 0.56 * base_r, cy_b - 0.02 * base_r),
            (cx_b + 0.78 * base_r, cy_b + 0.06 * base_r),
        ],
        # Right Temporal Gyri
        [
            (cx_b + 0.08 * base_r, cy_b - 0.02 * base_r),
            (cx_b + 0.32 * base_r, cy_b + 0.06 * base_r),
            (cx_b + 0.60 * base_r, cy_b + 0.16 * base_r),
            (cx_b + 0.70 * base_r, cy_b + 0.32 * base_r),
        ],
        [
            (cx_b + 0.08 * base_r, cy_b + 0.16 * base_r),
            (cx_b + 0.28 * base_r, cy_b + 0.24 * base_r),
            (cx_b + 0.50 * base_r, cy_b + 0.36 * base_r),
            (cx_b + 0.35 * base_r, cy_b + 0.48 * base_r),
        ],
    ]

    for g_pts in gyri_lanes:
        draw.line(g_pts, fill=crevice_deep, width=max(2, int(round(5.5 * scale))), joint="curve")
        draw.line(g_pts, fill=ink_soft, width=max(1, int(round(2.6 * scale))), joint="curve")
        hl_lane = [(x - 1.5 * scale, y - 1.5 * scale) for x, y in g_pts]
        draw.line(hl_lane, fill=flesh_highlight, width=max(1, int(round(1.5 * scale))), joint="curve")

    # 9. Pulsating Branching Cerebral Veins
    if vein_density > 0:
        for v_idx in range(vein_density):
            v_seed = seed + v_idx * 31
            v_rng = random.Random(v_seed)
            side = -1 if v_idx % 2 == 0 else 1
            vx = cx_b + side * v_rng.uniform(base_r * 0.15, base_r * 0.65)
            vy = cy_b + v_rng.uniform(-base_r * 0.55, base_r * 0.40)
            v_pts = [(vx, vy)]
            v_steps = v_rng.randint(4, 7)
            cur_vx, cur_vy = vx, vy
            ang = v_rng.uniform(0, 2 * math.pi)
            for _ in range(v_steps):
                ang += v_rng.uniform(-0.45, 0.45)
                cur_vx += math.cos(ang) * (base_r * 0.09)
                cur_vy += math.sin(ang) * (base_r * 0.09)
                v_pts.append((cur_vx, cur_vy))

            draw.line(v_pts, fill=crevice_deep, width=max(2, int(round(3 * scale))), joint="curve")
            draw.line(v_pts, fill=vein_color, width=max(1, int(round(1.8 * scale))), joint="curve")
            v_hl = [(x, y - max(1, int(round(1 * scale)))) for x, y in v_pts]
            draw.line(v_hl, fill=eldritch_glow, width=max(1, int(round(1 * scale))), joint="curve")

    # 10. Eldritch Occult Center Feature Styles
    feat_cx = cx_b
    feat_cy = cy_b - 0.02 * base_r

    tentacle_polys: List[List[Tuple[float, float]]] = []

    if style == "OccultEyeBrain":
        # Central peering eldritch slit eye
        eye_w = base_r * 0.28
        eye_h = base_r * 0.16
        draw.ellipse([(feat_cx - eye_w - 5, feat_cy - eye_h - 5), (feat_cx + eye_w + 5, feat_cy + eye_h + 5)], fill=crevice_deep, outline=ink, width=max(2, int(round(2.5 * scale))))
        draw.ellipse([(feat_cx - eye_w, feat_cy - eye_h), (feat_cx + eye_w, feat_cy + eye_h)], fill=eldritch_glow, outline=ink, width=max(1, int(round(2 * scale))))
        in_w, in_h = eye_w * 0.65, eye_h * 0.65
        draw.ellipse([(feat_cx - in_w, feat_cy - in_h), (feat_cx + in_w, feat_cy + in_h)], fill=_mix_rgb(eldritch_glow, (255, 255, 255), 0.45))
        pupil_w = max(2, int(round(4 * scale)))
        draw.ellipse([(feat_cx - pupil_w, feat_cy - eye_h + 2), (feat_cx + pupil_w, feat_cy + eye_h - 2)], fill=ink)
        draw.ellipse([(feat_cx - eye_w * 0.35, feat_cy - eye_h * 0.35), (feat_cx - eye_w * 0.15, feat_cy - eye_h * 0.15)], fill=(255, 255, 255))
        draw_wobbly_line(draw, (feat_cx - eye_w * 1.1, feat_cy - eye_h * 0.8), (feat_cx + eye_w * 1.1, feat_cy - eye_h * 0.8), color=ink, width=max(1, int(round(2 * scale))), jitter=0.5 * scale, rng=rng)

        # Auxiliary peering eyes in lateral sulci
        aux_eyes = [
            (cx_b - 0.46 * base_r, cy_b - 0.16 * base_r),
            (cx_b + 0.46 * base_r, cy_b - 0.16 * base_r),
        ]
        for a_x, a_y in aux_eyes:
            a_w = eye_w * 0.55
            a_h = eye_h * 0.55
            draw.ellipse([(a_x - a_w - 2, a_y - a_h - 2), (a_x + a_w + 2, a_y + a_h + 2)], fill=crevice_deep, outline=ink)
            draw.ellipse([(a_x - a_w, a_y - a_h), (a_x + a_w, a_y + a_h)], fill=eldritch_glow, outline=ink)
            p_w = max(1, int(round(2 * scale)))
            draw.ellipse([(a_x - p_w, a_y - a_h + 1), (a_x + p_w, a_y + a_h - 1)], fill=ink)
            draw.ellipse([(a_x - a_w * 0.3, a_y - a_h * 0.3), (a_x - a_w * 0.1, a_y - a_h * 0.1)], fill=(255, 255, 255))

    elif style == "PsionicCoreBrain":
        core_r = base_r * 0.28
        # Exposed radiating psionic singularity
        for c_rad, c_col in [
            (core_r, crevice_deep),
            (core_r * 0.82, _mix_rgb(crevice_deep, eldritch_glow, 0.6)),
            (core_r * 0.65, eldritch_glow),
            (core_r * 0.40, _mix_rgb(eldritch_glow, (255, 255, 255), 0.6)),
            (core_r * 0.18, (255, 255, 255)),
        ]:
            draw.ellipse([(feat_cx - c_rad, feat_cy - c_rad), (feat_cx + c_rad, feat_cy + c_rad)], fill=c_col)

        # Crackling psychic energy lightning filaments
        lightning_filaments = [
            [(feat_cx - core_r * 1.3, feat_cy - core_r * 0.8), (feat_cx - core_r * 0.5, feat_cy - core_r * 0.3), (feat_cx, feat_cy), (feat_cx + core_r * 0.6, feat_cy + core_r * 0.4), (feat_cx + core_r * 1.3, feat_cy + core_r * 0.8)],
            [(feat_cx + core_r * 1.2, feat_cy - core_r * 0.9), (feat_cx + core_r * 0.4, feat_cy - core_r * 0.2), (feat_cx, feat_cy), (feat_cx - core_r * 0.5, feat_cy + core_r * 0.3), (feat_cx - core_r * 1.2, feat_cy + core_r * 0.9)],
        ]
        for fil in lightning_filaments:
            draw.line(fil, fill=eldritch_glow, width=max(2, int(round(3 * scale))), joint="curve")
            draw.line(fil, fill=(255, 255, 255), width=max(1, int(round(1.5 * scale))), joint="curve")

    elif style == "SynapticTentaclesBrain":
        # Neuro-tentacles extending from stem and lower lobes
        tentacle_defs = [
            # Base left downward reaching
            [(cx_b - 0.12 * base_r, cy_b + 0.85 * base_r), (cx_b - 0.30 * base_r, cy_b + 1.10 * base_r), (cx_b - 0.55 * base_r, cy_b + 1.20 * base_r), (cx_b - 0.72 * base_r, cy_b + 1.15 * base_r)],
            # Base right downward reaching
            [(cx_b + 0.12 * base_r, cy_b + 0.85 * base_r), (cx_b + 0.30 * base_r, cy_b + 1.10 * base_r), (cx_b + 0.55 * base_r, cy_b + 1.20 * base_r), (cx_b + 0.72 * base_r, cy_b + 1.15 * base_r)],
            # Lateral left cerebellum curling outward
            [(cx_b - 0.55 * base_r, cy_b + 0.60 * base_r), (cx_b - 0.80 * base_r, cy_b + 0.72 * base_r), (cx_b - 1.05 * base_r, cy_b + 0.65 * base_r), (cx_b - 1.15 * base_r, cy_b + 0.45 * base_r)],
            # Lateral right cerebellum curling outward
            [(cx_b + 0.55 * base_r, cy_b + 0.60 * base_r), (cx_b + 0.80 * base_r, cy_b + 0.72 * base_r), (cx_b + 1.05 * base_r, cy_b + 0.65 * base_r), (cx_b + 1.15 * base_r, cy_b + 0.45 * base_r)],
        ]
        for t_pts in tentacle_defs:
            full_t: List[Tuple[float, float]] = []
            for i in range(len(t_pts) - 1):
                p0 = t_pts[max(0, i - 1)]
                p1 = t_pts[i]
                p2 = t_pts[i + 1]
                p3 = t_pts[min(len(t_pts) - 1, i + 2)]
                full_t.extend(catmull_rom(p0, p1, p2, p3, num_pts=8))
            tentacle_polys.append(full_t)
            draw.line(full_t, fill=crevice_deep, width=max(4, int(round(10 * scale))), joint="curve")
            draw.line(full_t, fill=flesh_dark, width=max(3, int(round(8 * scale))), joint="curve")
            draw.line(full_t, fill=flesh_base, width=max(2, int(round(5 * scale))), joint="curve")
            t_hl = [(x - 1.5 * scale, y - 1.5 * scale) for x, y in full_t]
            draw.line(t_hl, fill=flesh_highlight, width=max(1, int(round(2 * scale))), joint="curve")
            # Glowing synaptic suction nodes along tentacle
            for node_idx in [len(full_t) // 4, len(full_t) // 2, (3 * len(full_t)) // 4]:
                nx, ny = full_t[node_idx]
                draw.ellipse([(nx - 3 * scale, ny - 3 * scale), (nx + 3 * scale, ny + 3 * scale)], fill=crevice_deep, outline=ink)
                draw.ellipse([(nx - 2 * scale, ny - 2 * scale), (nx + 2 * scale, ny + 2 * scale)], fill=eldritch_glow)

    elif style == "VisceralBrain":
        # Deep raw visceral cranial fissure & oozing synaptic pustules
        fissure_pts_visc = [
            (feat_cx - base_r * 0.28, feat_cy - base_r * 0.12),
            (feat_cx - base_r * 0.10, feat_cy + base_r * 0.04),
            (feat_cx + base_r * 0.05, feat_cy - base_r * 0.02),
            (feat_cx + base_r * 0.24, feat_cy + base_r * 0.12),
        ]
        draw.line(fissure_pts_visc, fill=crevice_deep, width=max(4, int(round(10 * scale))), joint="curve")
        draw.line(fissure_pts_visc, fill=ink, width=max(2, int(round(5 * scale))), joint="curve")
        fissure_hl = [(x, y - max(1, int(round(2 * scale)))) for x, y in fissure_pts_visc]
        draw.line(fissure_hl, fill=flesh_highlight, width=max(1, int(round(2 * scale))), joint="curve")

        # Pulsating synaptic vesicles
        vesicle_nodes = [
            (cx_b - 0.25 * base_r, cy_b - 0.25 * base_r),
            (cx_b + 0.25 * base_r, cy_b - 0.25 * base_r),
            (cx_b - 0.35 * base_r, cy_b + 0.10 * base_r),
            (cx_b + 0.35 * base_r, cy_b + 0.10 * base_r),
            (cx_b, cy_b + 0.25 * base_r),
        ]
        for vn_x, vn_y in vesicle_nodes:
            vn_r = 4 * scale
            draw.ellipse([(vn_x - vn_r - 2, vn_y - vn_r - 2), (vn_x + vn_r + 2, vn_y + vn_r + 2)], fill=crevice_deep, outline=ink)
            draw.ellipse([(vn_x - vn_r, vn_y - vn_r), (vn_x + vn_r, vn_y + vn_r)], fill=eldritch_glow, outline=ink)
            draw.ellipse([(vn_x - vn_r * 0.4, vn_y - vn_r * 0.4), (vn_x + vn_r * 0.4, vn_y + vn_r * 0.4)], fill=(255, 255, 255))

    # 11. Wet Anime-Style Specular Sheen
    if wet_sheen > 0.1:
        # Frontal pole specular ribbons
        left_frontal_hl = [
            (cx_b - 0.50 * base_r, cy_b - 0.70 * base_r),
            (cx_b - 0.32 * base_r, cy_b - 0.79 * base_r),
            (cx_b - 0.15 * base_r, cy_b - 0.72 * base_r),
        ]
        draw.line(left_frontal_hl, fill=_mix_rgb(flesh_highlight, (255, 255, 255), wet_sheen), width=max(2, int(round(4 * scale))), joint="curve")
        draw.line(left_frontal_hl, fill=(255, 255, 255), width=max(1, int(round(2 * scale))), joint="curve")

        right_frontal_hl = [
            (cx_b + 0.15 * base_r, cy_b - 0.72 * base_r),
            (cx_b + 0.32 * base_r, cy_b - 0.79 * base_r),
            (cx_b + 0.50 * base_r, cy_b - 0.70 * base_r),
        ]
        draw.line(right_frontal_hl, fill=_mix_rgb(flesh_highlight, (255, 255, 255), wet_sheen), width=max(2, int(round(4 * scale))), joint="curve")
        draw.line(right_frontal_hl, fill=(255, 255, 255), width=max(1, int(round(2 * scale))), joint="curve")

        # Temporal wet sheen glints
        for s_x, s_y in [
            (cx_b - 0.72 * base_r, cy_b - 0.12 * base_r),
            (cx_b + 0.72 * base_r, cy_b - 0.12 * base_r),
            (cx_b - 0.55 * base_r, cy_b + 0.25 * base_r),
            (cx_b + 0.55 * base_r, cy_b + 0.25 * base_r),
        ]:
            draw.ellipse([(s_x - 3 * scale, s_y - 3 * scale), (s_x + 3 * scale, s_y + 3 * scale)], fill=_mix_rgb(flesh_highlight, (255, 255, 255), 0.8))
            draw.ellipse([(s_x - 1.5 * scale, s_y - 1.5 * scale), (s_x + 1.5 * scale, s_y + 1.5 * scale)], fill=(255, 255, 255))

    # 12. Bold Dark Ink Contour Boundary
    brain_contour = get_brain_contour(cx_b, cy_b, base_r, 1.0)
    for i in range(len(brain_contour)):
        p1 = brain_contour[i]
        p2 = brain_contour[(i + 1) % len(brain_contour)]
        draw.line([p1, p2], fill=ink, width=max(2, int(round(3.4 * scale))))

    # 13. Subtle Hand-Inked Cross-Hatching in Crevices
    if cross_hatching:
        left_hatch_box = (
            int(cx_b - base_r * 0.75),
            int(cy_b + base_r * 0.35),
            int(cx_b - base_r * 0.25),
            int(cy_b + base_r * 0.70),
        )
        draw_cross_hatching(
            draw,
            left_hatch_box,
            color=ink_soft,
            spacing=max(3, int(round(6 * scale))),
            length=max(3, int(round(8 * scale))),
            width=1,
            border_only=False,
        )

        right_hatch_box = (
            int(cx_b + base_r * 0.25),
            int(cy_b + base_r * 0.35),
            int(cx_b + base_r * 0.75),
            int(cy_b + base_r * 0.70),
        )
        draw_cross_hatching(
            draw,
            right_hatch_box,
            color=ink_soft,
            spacing=max(3, int(round(6 * scale))),
            length=max(3, int(round(8 * scale))),
            width=1,
            border_only=False,
        )

    # 14. Output Mask
    mask_img = Image.new("L", (width, height), 0)
    mask_draw = ImageDraw.Draw(mask_img)
    mask_draw.polygon(brain_contour, fill=255)
    for t_pts in tentacle_polys:
        mask_draw.line(t_pts, fill=255, width=max(4, int(round(10 * scale))))
    mask_arr = np.array(mask_img, dtype=np.float32) / 255.0

    return {
        "out": pil_to_color_array(img),
        "mask": mask_arr,
    }


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="EldritchBrain",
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
                "OccultEyeBrain",
                choices=("OccultEyeBrain", "PsionicCoreBrain", "SynapticTentaclesBrain", "VisceralBrain"),
            ),
            ParamDef("show_frame", "Show Plaque Frame", "bool", True),
            ParamDef("brain_scale", "Brain Scale", "float", 0.78, 0.40, 1.20, 0.02),
            ParamDef("vein_density", "Vein Density", "int", 6, 0, 16, 1),
            ParamDef("chipped_bevels", "Chipped Bevels", "bool", True),
            ParamDef("cross_hatching", "Cross-Hatching", "bool", True),
            ParamDef("wet_sheen", "Wet Sheen", "float", 0.55, 0.0, 1.0, 0.05),
            ParamDef("seed", "Seed", "int", 606, 1, 9999, 1),
        ),
        evaluator=eval_eldritch_brain,
        edition="paid",
    )
