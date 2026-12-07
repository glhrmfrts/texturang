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

from texturang.paid_nodes.rat_ears_top_down import eval_rat_ears_top_down
from texturang.paid_nodes.rat_limbs_top_down import eval_rat_limbs_top_down


def eval_rat_top_down(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders top-down view of a nasty Rat's main body in Anime Hand-Drawn Dark Fantasy,
    Gothic, Medieval, Dungeon Crawler illustration style:
    - Pure black background for UV mapping
    - Bold dark ink contour lines and hand-inked crease lines
    - Pointed snout with curved bone incisors, rhinarium, whiskers, and glinting beady eyes
    - Hunched dorsal spine with vertebra notches and coarse directional anime fur
    - Long sinuous scaly tail with annular segments
    - Asymmetric mangy necrotic bare skin sores and decaying animal matter grime/crusts
    - Draws strictly the rat's main body; limbs and ears are rendered via RatLimbsTopDown and RatEarsTopDown
    """
    fur_base = _arr_to_mean_rgb(inputs.get("fur_base"), (78, 64, 52))
    fur_dark = _arr_to_mean_rgb(inputs.get("fur_dark"), (42, 34, 28))
    fur_light = _arr_to_mean_rgb(inputs.get("fur_light"), (124, 106, 88))
    flesh_raw = _arr_to_mean_rgb(inputs.get("flesh_raw"), (148, 52, 64))
    flesh_highlight = _arr_to_mean_rgb(inputs.get("flesh_highlight"), (216, 138, 142))
    decay_color = _arr_to_mean_rgb(inputs.get("decay_color"), (128, 134, 54))
    bone_incisor = _arr_to_mean_rgb(inputs.get("bone_incisor"), (228, 218, 192))
    eye_color = _arr_to_mean_rgb(inputs.get("eye_color"), (210, 32, 38))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (14, 12, 18))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (38, 30, 42))

    seed = int(params.get("seed", 707))
    rng = random.Random(seed)

    style = str(params.get("style", "DungeonScavenger"))
    rat_scale = float(params.get("rat_scale", 0.88))
    mange_severity = float(params.get("mange_severity", 0.35))
    decay_matter = float(params.get("decay_matter", 0.40))
    fur_coarseness = float(params.get("fur_coarseness", 0.60))
    cross_hatching = bool(params.get("cross_hatching", True))
    eye_glow = float(params.get("eye_glow", 0.75))
    tail_curve = float(params.get("tail_curve", 0.30))

    if style == "PlagueCarrier":
        decay_color = _mix_rgb(decay_color, (138, 162, 48), 0.60)
        flesh_raw = _mix_rgb(flesh_raw, (135, 62, 58), 0.50)
        eye_color = _mix_rgb(eye_color, (185, 192, 40), 0.60)
    elif style == "CryptGhoulish":
        fur_base = _mix_rgb(fur_base, (58, 62, 74), 0.60)
        fur_dark = _mix_rgb(fur_dark, (32, 35, 46), 0.60)
        fur_light = _mix_rgb(fur_light, (98, 105, 124), 0.60)
        flesh_raw = _mix_rgb(flesh_raw, (96, 44, 72), 0.60)
        eye_color = _mix_rgb(eye_color, (130, 45, 165), 0.60)
    elif style == "AlbinoMutant":
        fur_base = _mix_rgb(fur_base, (195, 190, 188), 0.75)
        fur_dark = _mix_rgb(fur_dark, (142, 136, 134), 0.75)
        fur_light = _mix_rgb(fur_light, (235, 230, 228), 0.75)
        flesh_raw = _mix_rgb(flesh_raw, (205, 95, 115), 0.60)
        eye_color = (235, 25, 45)

    bg_in = inputs.get("bg")
    bg_mask_in = inputs.get("bg_mask")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), (0, 0, 0))

    draw = ImageDraw.Draw(img)
    mask_img = Image.new("L", (width, height), 0)
    mask_draw = ImageDraw.Draw(mask_img)
    fur_mask_img = Image.new("L", (width, height), 0)
    fur_mask_draw = ImageDraw.Draw(fur_mask_img)

    scale_x = width / 512.0
    scale_y = height / 512.0
    scale = (scale_x + scale_y) * 0.5 * rat_scale

    cx = width * 0.5
    cy = height * 0.44

    # 1. Sinuous Tail
    tail_base_x = cx
    tail_base_y = cy + 115 * scale
    tail_tip_y = cy + 280 * scale
    t_ctrl1 = (cx + tail_curve * 55 * scale, cy + 165 * scale)
    t_ctrl2 = (cx - tail_curve * 45 * scale, cy + 225 * scale)
    t_tip = (cx + tail_curve * 25 * scale, min(height - 12 * scale, tail_tip_y))

    tail_steps = 44
    tail_pts: List[Tuple[float, float]] = []
    tail_widths: List[float] = []
    for s in range(tail_steps + 1):
        t = s / float(tail_steps)
        bx = (1-t)**3 * tail_base_x + 3*(1-t)**2*t * t_ctrl1[0] + 3*(1-t)*t**2 * t_ctrl2[0] + t**3 * t_tip[0]
        by = (1-t)**3 * tail_base_y + 3*(1-t)**2*t * t_ctrl1[1] + 3*(1-t)*t**2 * t_ctrl2[1] + t**3 * t_tip[1]
        tail_pts.append((bx, by))
        tw = (1.0 - t * 0.84) * 14.0 * scale
        tail_widths.append(max(2.0 * scale, tw))

    for i in range(len(tail_pts) - 1):
        p_a = tail_pts[i]
        p_b = tail_pts[i + 1]
        w_cur = tail_widths[i]
        t_prog = i / float(len(tail_pts))
        skin_c = _mix_rgb(flesh_raw, fur_dark, 0.45 + t_prog * 0.3)
        draw.line([p_a, p_b], fill=skin_c, width=max(2, int(round(w_cur))))
        mask_draw.line([p_a, p_b], fill=255, width=max(2, int(round(w_cur))))

    for i in range(1, len(tail_pts) - 1, 2):
        p_prev = tail_pts[i - 1]
        p_next = tail_pts[i + 1]
        dx = p_next[0] - p_prev[0]
        dy = p_next[1] - p_prev[1]
        ln = math.hypot(dx, dy)
        if ln > 1e-4:
            nx = -dy / ln
            ny = dx / ln
            w = tail_widths[i] * 0.55
            pt1 = (tail_pts[i][0] + nx * w, tail_pts[i][1] + ny * w)
            pt2 = (tail_pts[i][0] - nx * w, tail_pts[i][1] - ny * w)
            draw.line([pt1, pt2], fill=ink_soft, width=max(1, int(round(1.2 * scale))))

    tail_left_pts: List[Tuple[float, float]] = []
    tail_right_pts: List[Tuple[float, float]] = []
    for i in range(len(tail_pts)):
        if i == 0:
            dx = tail_pts[1][0] - tail_pts[0][0]
            dy = tail_pts[1][1] - tail_pts[0][1]
        else:
            dx = tail_pts[i][0] - tail_pts[i - 1][0]
            dy = tail_pts[i][1] - tail_pts[i - 1][1]
        ln = math.hypot(dx, dy)
        if ln > 1e-4:
            nx = -dy / ln
            ny = dx / ln
            w = tail_widths[i] * 0.55
            tail_left_pts.append((tail_pts[i][0] + nx * w, tail_pts[i][1] + ny * w))
            tail_right_pts.append((tail_pts[i][0] - nx * w, tail_pts[i][1] - ny * w))

    draw.line(tail_left_pts, fill=ink, width=max(2, int(round(2.6 * scale))), joint="curve")
    draw.line(tail_right_pts, fill=ink, width=max(2, int(round(2.6 * scale))), joint="curve")
    mask_draw.line(tail_left_pts, fill=255, width=max(2, int(round(2.6 * scale))), joint="curve")
    mask_draw.line(tail_right_pts, fill=255, width=max(2, int(round(2.6 * scale))), joint="curve")

    # 2. Main Torso & Spine
    body_profile = [
        (-120, 22),
        (-95, 36),
        (-60, 48),
        (-30, 68),
        (10, 78),
        (55, 82),
        (90, 72),
        (115, 32),
    ]

    left_body: List[Tuple[float, float]] = []
    right_body: List[Tuple[float, float]] = []
    for sy, hw in body_profile:
        y_pos = cy + sy * scale
        w_pos = hw * scale
        left_body.append((cx - w_pos, y_pos))
        right_body.append((cx + w_pos, y_pos))

    body_contour = left_body + right_body[::-1]

    draw.polygon(body_contour, fill=fur_dark, outline=ink)
    mask_draw.polygon(body_contour, fill=255, outline=255)
    fur_mask_draw.polygon(body_contour, fill=255)

    inner_body_contour = [
        (cx + (px - cx) * 0.86, cy + (py - cy) * 0.92)
        for px, py in body_contour
    ]
    draw.polygon(inner_body_contour, fill=fur_base)

    spine_crest = [
        (cx + (px - cx) * 0.45, cy + (py - cy) * 0.88)
        for px, py in body_contour
    ]
    draw.polygon(spine_crest, fill=_mix_rgb(fur_base, fur_light, 0.45))

    spine_start_y = cy - 80 * scale
    spine_end_y = cy + 105 * scale
    spine_steps = 18
    spine_pts: List[Tuple[float, float]] = []
    for s in range(spine_steps + 1):
        t = s / float(spine_steps)
        sy = spine_start_y + (spine_end_y - spine_start_y) * t
        sx = cx + math.sin(t * math.pi * 2.5) * (1.5 * scale)
        spine_pts.append((sx, sy))

    draw.line(spine_pts, fill=fur_light, width=max(2, int(round(3.5 * scale))), joint="curve")
    draw.line(spine_pts, fill=ink_soft, width=max(1, int(round(1.5 * scale))), joint="curve")

    for s in range(2, spine_steps - 1):
        sp = spine_pts[s]
        notch_w = (math.sin(s / float(spine_steps) * math.pi) ** 0.8) * 16 * scale
        draw.line([(sp[0] - notch_w, sp[1]), (sp[0] + notch_w, sp[1])], fill=ink_soft, width=max(1, int(round(1.2 * scale))))
        draw.line([(sp[0] - notch_w * 0.8, sp[1] - 1), (sp[0] + notch_w * 0.8, sp[1] - 1)], fill=fur_light, width=1)

    fur_count = int(120 * fur_coarseness)
    for _ in range(fur_count):
        fy = rng.uniform(cy - 65 * scale, cy + 95 * scale)
        approx_w = (65 + math.sin((fy - (cy - 65 * scale)) / (160 * scale) * math.pi) * 22) * scale
        fx = cx + rng.uniform(-approx_w * 0.85, approx_w * 0.85)

        side_sign = 1 if fx >= cx else -1
        f_len = rng.uniform(8 * scale, 18 * scale)
        f_ang = math.atan2(fy - cy, fx - cx) * 0.35 + math.pi * 0.5 + side_sign * rng.uniform(0.1, 0.4)
        fx2 = fx + math.cos(f_ang) * f_len
        fy2 = fy + math.sin(f_ang) * f_len

        f_col = fur_light if abs(fx - cx) < approx_w * 0.4 else (fur_base if rng.random() > 0.3 else fur_dark)
        draw.line([(fx, fy), (fx2, fy2)], fill=f_col, width=max(1, int(round(1.4 * scale))))
        if rng.random() < 0.4:
            draw.line([(fx, fy), (fx2, fy2)], fill=ink_soft, width=1)

    # 3. Cross-Hatching
    if cross_hatching:
        for side in (-1, 1):
            hatch_center_x = cx + side * 58 * scale
            for hy in range(int(cy - 25 * scale), int(cy + 80 * scale), int(max(4, 7 * scale))):
                hx1 = hatch_center_x - side * 14 * scale
                hx2 = hatch_center_x + side * 18 * scale
                draw.line([(hx1, hy), (hx2, hy + side * 8 * scale)], fill=ink_soft, width=1)

    # 4. Mange Patches & Decaying Matter
    num_sores = int(round(2 + mange_severity * 5))
    sore_locations = [
        (cx - 38 * scale, cy + 20 * scale, 18 * scale),
        (cx + 42 * scale, cy + 65 * scale, 22 * scale),
        (cx - 18 * scale, cy + 78 * scale, 14 * scale),
        (cx + 26 * scale, cy - 25 * scale, 16 * scale),
        (cx, cy + 45 * scale, 12 * scale),
    ]
    for idx in range(min(num_sores, len(sore_locations))):
        sx, sy, sr = sore_locations[idx]
        sr_curr = sr * (0.7 + mange_severity * 0.6)

        sore_pts = []
        for deg in range(0, 360, 30):
            rad = math.radians(deg)
            r_jit = sr_curr * rng.uniform(0.75, 1.25)
            sore_pts.append((sx + math.cos(rad) * r_jit, sy + math.sin(rad) * r_jit * 0.75))

        draw.polygon(sore_pts, fill=flesh_raw, outline=ink)
        mask_draw.polygon(sore_pts, fill=255)

        inner_sore = [(sx + (px - sx) * 0.65, sy + (py - sy) * 0.65) for px, py in sore_pts]
        draw.polygon(inner_sore, fill=_mix_rgb(flesh_raw, (45, 12, 18), 0.55))

        draw_wobbly_line(draw, sore_pts[0], sore_pts[6], ink_soft, width=1, jitter=1.0 * scale, rng=rng)
        draw_wobbly_line(draw, sore_pts[3], sore_pts[9], ink_soft, width=1, jitter=1.0 * scale, rng=rng)

        for _ in range(int(4 + decay_matter * 8)):
            cx_scab = sx + rng.uniform(-sr_curr * 0.6, sr_curr * 0.6)
            cy_scab = sy + rng.uniform(-sr_curr * 0.4, sr_curr * 0.4)
            scab_rad = rng.uniform(1.5 * scale, 3.5 * scale)
            scab_c = decay_color if rng.random() < 0.5 else (50, 15, 20)
            draw.ellipse([(cx_scab - scab_rad, cy_scab - scab_rad), (cx_scab + scab_rad, cy_scab + scab_rad)], fill=scab_c, outline=ink)

    if decay_matter > 0.05:
        gore_count = int(25 * decay_matter)
        for _ in range(gore_count):
            gx = cx + rng.uniform(-65 * scale, 65 * scale)
            gy = cy + rng.uniform(-130 * scale, 90 * scale)
            gr = rng.uniform(1.2 * scale, 3.2 * scale)
            gc = decay_color if rng.random() > 0.4 else (85, 20, 28)
            draw.ellipse([(gx - gr, gy - gr), (gx + gr, gy + gr)], fill=gc)

    # 5. Head, Eyes, Whiskers & Incisors (Limbs and ears drawn in separate nodes)
    snout_y = cy - 148 * scale
    head_pts = [
        (cx - 38 * scale, cy - 65 * scale),
        (cx - 28 * scale, cy - 105 * scale),
        (cx - 10 * scale, snout_y),
        (cx + 10 * scale, snout_y),
        (cx + 28 * scale, cy - 105 * scale),
        (cx + 38 * scale, cy - 65 * scale),
    ]
    draw.polygon(head_pts, fill=fur_base, outline=ink)
    mask_draw.polygon(head_pts, fill=255, outline=255)
    fur_mask_draw.polygon(head_pts, fill=255)

    draw.line([(cx, cy - 68 * scale), (cx, snout_y + 4 * scale)], fill=fur_light, width=max(2, int(round(4.0 * scale))))
    draw.line([(cx, cy - 68 * scale), (cx, snout_y + 4 * scale)], fill=ink_soft, width=1)

    for side in (-1, 1):
        tooth_base = (cx + side * 3.5 * scale, snout_y + 1 * scale)
        tooth_tip = (cx + side * 4.5 * scale, snout_y - 12 * scale)
        tooth_pts = [
            (cx + side * 2.0 * scale, tooth_base[1]),
            (cx + side * 5.0 * scale, tooth_base[1]),
            tooth_tip,
        ]
        draw.polygon(tooth_pts, fill=bone_incisor, outline=ink)
        mask_draw.polygon(tooth_pts, fill=255, outline=255)
        draw.line([(cx + side * 3.2 * scale, tooth_base[1]), (tooth_tip[0], tooth_tip[1] + 2)], fill=(255, 255, 255), width=1)

    rhinarium = [
        (cx - 6 * scale, snout_y),
        (cx + 6 * scale, snout_y),
        (cx + 4 * scale, snout_y + 6 * scale),
        (cx - 4 * scale, snout_y + 6 * scale),
    ]
    draw.polygon(rhinarium, fill=flesh_highlight, outline=ink)
    mask_draw.polygon(rhinarium, fill=255, outline=255)
    draw.point((cx - 2.5 * scale, snout_y + 3 * scale), fill=ink)
    draw.point((cx + 2.5 * scale, snout_y + 3 * scale), fill=ink)

    for side in (-1, 1):
        for wi in range(5):
            w_start = (cx + side * 7 * scale, snout_y + 8 * scale + wi * 3 * scale)
            w_ang = -math.pi * 0.5 + side * (math.pi * 0.45 + wi * 0.12) + rng.uniform(-0.06, 0.06)
            w_len = rng.uniform(32 * scale, 58 * scale)
            w_end = (w_start[0] + math.cos(w_ang) * w_len, w_start[1] + math.sin(w_ang) * w_len)
            draw.line([w_start, w_end], fill=ink, width=max(1, int(round(1.2 * scale))))
            mask_draw.line([w_start, w_end], fill=255, width=max(1, int(round(1.2 * scale))))

    for side in (-1, 1):
        eye_x = cx + side * 20 * scale
        eye_y = cy - 102 * scale
        erx = 6.5 * scale
        ery = 9.5 * scale

        draw.ellipse([(eye_x - erx - 2, eye_y - ery - 2), (eye_x + erx + 2, eye_y + ery + 2)], fill=ink)
        mask_draw.ellipse([(eye_x - erx - 2, eye_y - ery - 2), (eye_x + erx + 2, eye_y + ery + 2)], fill=255)

        draw.ellipse([(eye_x - erx, eye_y - ery), (eye_x + erx, eye_y + ery)], fill=eye_color)
        draw.ellipse([(eye_x - erx * 0.5, eye_y - ery * 0.6), (eye_x + erx * 0.5, eye_y + ery * 0.6)], fill=(20, 5, 8))

        if eye_glow > 0.1:
            glint_x = eye_x - side * 2 * scale
            glint_y = eye_y - 3 * scale
            glint_rad = max(1.0, 2.2 * scale * eye_glow)
            draw.ellipse([(glint_x - glint_rad, glint_y - glint_rad), (glint_x + glint_rad, glint_y + glint_rad)], fill=(255, 255, 255))

    draw.line(body_contour + [body_contour[0]], fill=ink, width=max(3, int(round(3.5 * scale))), joint="curve")
    mask_draw.line(body_contour + [body_contour[0]], fill=255, width=max(3, int(round(3.5 * scale))), joint="curve")

    arr = np.asarray(img, dtype=np.float32) / 255.0
    mask_arr = np.asarray(mask_img, dtype=np.float32) / 255.0
    fur_mask_arr = np.asarray(fur_mask_img, dtype=np.float32) / 255.0

    if bg_mask_in is not None:
        mask_arr = np.maximum(mask_arr, np.clip(bg_mask_in, 0.0, 1.0))
    elif bg_in is not None:
        bg_lum = np.max(bg_in[:, :, :3], axis=-1)
        mask_arr = np.maximum(mask_arr, (bg_lum > 0.01).astype(np.float32))

    if bg_in is None:
        arr = np.where(mask_arr[:, :, None] > 0.02, arr, 0.0)

    out_arr = apply_xy_offset(arr, width, height, params, inputs)
    return {
        "out": out_arr,
        "mask": mask_arr,
        "fur_mask": fur_mask_arr,
    }


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="RatTopDown",
        category="Stylized",
        header_color=(128, 68, 52),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("bg_mask", "Background Mask", "height"),
            PortDef("fur_base", "Fur Base", "color"),
            PortDef("fur_dark", "Fur Dark", "color"),
            PortDef("fur_light", "Fur Light", "color"),
            PortDef("flesh_raw", "Raw Flesh / Mange", "color"),
            PortDef("flesh_highlight", "Skin Highlight / Ear", "color"),
            PortDef("decay_color", "Decaying Matter", "color"),
            PortDef("bone_incisor", "Bone Incisor / Claws", "color"),
            PortDef("eye_color", "Rodent Eye", "color"),
            PortDef("ink", "Ink Outline", "color"),
            PortDef("ink_soft", "Ink Soft Creases", "color"),
        ),
        outputs=(
            PortDef("out", "Out", "color"),
            PortDef("mask", "Mask", "height"),
            PortDef("fur_mask", "Fur Mask", "height"),
        ),
        params=(
            ParamDef(
                "style",
                "Style",
                "choice",
                "DungeonScavenger",
                choices=("DungeonScavenger", "PlagueCarrier", "CryptGhoulish", "AlbinoMutant"),
            ),
            ParamDef("rat_scale", "Rat Scale", "float", 0.88, 0.40, 1.20, 0.02),
            ParamDef("mange_severity", "Mange Severity", "float", 0.35, 0.0, 1.0, 0.05),
            ParamDef("decay_matter", "Decaying Matter", "float", 0.40, 0.0, 1.0, 0.05),
            ParamDef("fur_coarseness", "Fur Coarseness", "float", 0.60, 0.0, 1.0, 0.05),
            ParamDef("cross_hatching", "Cross-Hatching", "bool", True),
            ParamDef("eye_glow", "Eye Glint / Glow", "float", 0.75, 0.0, 1.0, 0.05),
            ParamDef("tail_curve", "Tail Curve", "float", 0.30, -1.0, 1.0, 0.05),
            ParamDef("seed", "Seed", "int", 707, 1, 9999, 1),
        ),
        evaluator=eval_rat_top_down,
        edition="paid",
    )
