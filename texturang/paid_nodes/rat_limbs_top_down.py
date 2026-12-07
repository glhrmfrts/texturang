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


def eval_rat_limbs_top_down(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders top-down view of a rat's limbs in Anime Hand-Drawn Dark Fantasy style:
    - Pure black background for clean UV layering / compositing
    - Splayed front forelegs (4 digits) with sharp scavenger claws
    - Muscular hind haunches / thighs (5 digits) with sharp scavenger claws
    - Directional fur hatching strokes and hand-inked crease lines
    """
    fur_base = _arr_to_mean_rgb(inputs.get("fur_base"), (78, 64, 52))
    fur_dark = _arr_to_mean_rgb(inputs.get("fur_dark"), (42, 34, 28))
    fur_light = _arr_to_mean_rgb(inputs.get("fur_light"), (124, 106, 88))
    flesh_highlight = _arr_to_mean_rgb(inputs.get("flesh_highlight"), (216, 138, 142))
    bone_incisor = _arr_to_mean_rgb(inputs.get("bone_incisor"), (228, 218, 192))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (14, 12, 18))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (38, 30, 42))

    seed = int(params.get("seed", 707))
    rng = random.Random(seed)

    style = str(params.get("style", "DungeonScavenger"))
    rat_scale = float(params.get("rat_scale", 0.88))
    draw_forelegs = bool(params.get("draw_forelegs", True))
    draw_hindlegs = bool(params.get("draw_hindlegs", True))
    claw_scale = float(params.get("claw_length", 1.0))

    if style == "CryptGhoulish":
        fur_base = _mix_rgb(fur_base, (58, 62, 74), 0.60)
        fur_dark = _mix_rgb(fur_dark, (32, 35, 46), 0.60)
        fur_light = _mix_rgb(fur_light, (98, 105, 124), 0.60)
    elif style == "AlbinoMutant":
        fur_base = _mix_rgb(fur_base, (195, 190, 188), 0.75)
        fur_dark = _mix_rgb(fur_dark, (142, 136, 134), 0.75)
        fur_light = _mix_rgb(fur_light, (235, 230, 228), 0.75)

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

    # 1. Hind Limbs (Haunches & Paws)
    if draw_hindlegs:
        for side in (-1, 1):
            hip_x = cx + side * 45 * scale
            hip_y = cy + 50 * scale
            knee_x = cx + side * 115 * scale
            knee_y = cy + 78 * scale
            paw_x = cx + side * 125 * scale
            paw_y = cy + 130 * scale

            thigh_pts = [
                (hip_x, hip_y - 25 * scale),
                (knee_x, knee_y - 15 * scale),
                (knee_x + side * 12 * scale, knee_y + 15 * scale),
                (paw_x, paw_y),
                (paw_x - side * 18 * scale, paw_y - 8 * scale),
                (hip_x - side * 10 * scale, hip_y + 35 * scale),
            ]
            draw.polygon(thigh_pts, fill=fur_dark, outline=ink)
            mask_draw.polygon(thigh_pts, fill=255, outline=255)
            fur_mask_draw.polygon(thigh_pts, fill=255)

            inner_thigh = [
                (hip_x, hip_y - 12 * scale),
                (knee_x - side * 10 * scale, knee_y),
                (paw_x - side * 10 * scale, paw_y - 15 * scale),
                (hip_x, hip_y + 20 * scale),
            ]
            draw.polygon(inner_thigh, fill=fur_base)

            for fi in range(7):
                fx1 = hip_x + side * fi * 9 * scale
                fy1 = hip_y - 10 * scale + fi * 8 * scale
                fx2 = fx1 + side * 18 * scale
                fy2 = fy1 + 14 * scale
                draw.line([(fx1, fy1), (fx2, fy2)], fill=fur_light, width=max(1, int(round(1.5 * scale))))
                draw.line([(fx1 - side * 2, fy1 + 2), (fx2 - side * 2, fy2 + 2)], fill=ink_soft, width=1)

            digit_angles = [55, 75, 95, 115, 135] if side == 1 else [125, 105, 85, 65, 45]
            for da in digit_angles:
                rad = math.radians(da)
                d_len = rng.uniform(18 * scale, 26 * scale)
                d_mid = (paw_x + math.cos(rad) * d_len * 0.55, paw_y + math.sin(rad) * d_len * 0.55)
                d_tip = (paw_x + math.cos(rad) * d_len, paw_y + math.sin(rad) * d_len)
                claw_tip = (paw_x + math.cos(rad) * (d_len + 7 * scale * claw_scale), paw_y + math.sin(rad) * (d_len + 7 * scale * claw_scale) + 3 * scale)

                draw.line([(paw_x, paw_y), d_tip], fill=flesh_highlight, width=max(2, int(round(3.5 * scale))))
                mask_draw.line([(paw_x, paw_y), d_tip], fill=255, width=max(2, int(round(3.5 * scale))))
                draw.line([(d_mid[0] - 2, d_mid[1]), (d_mid[0] + 2, d_mid[1])], fill=ink_soft, width=1)
                draw.line([d_tip, claw_tip], fill=bone_incisor, width=max(1, int(round(2.2 * scale))))
                draw.line([d_tip, claw_tip], fill=ink, width=1)
                mask_draw.line([d_tip, claw_tip], fill=255, width=max(2, int(round(2.5 * scale))))

            draw.line([thigh_pts[0], thigh_pts[1], thigh_pts[2], thigh_pts[3]], fill=ink, width=max(2, int(round(3.0 * scale))), joint="curve")
            mask_draw.line([thigh_pts[0], thigh_pts[1], thigh_pts[2], thigh_pts[3]], fill=255, width=max(2, int(round(3.0 * scale))), joint="curve")

    # 2. Front Forelegs & Paws
    if draw_forelegs:
        for side in (-1, 1):
            sh_x = cx + side * 36 * scale
            sh_y = cy - 45 * scale
            elbow_x = cx + side * 85 * scale
            elbow_y = cy - 55 * scale
            f_paw_x = cx + side * 105 * scale
            f_paw_y = cy - 105 * scale

            foreleg_pts = [
                (sh_x, sh_y - 20 * scale),
                (elbow_x, elbow_y - 12 * scale),
                (f_paw_x, f_paw_y),
                (f_paw_x - side * 15 * scale, f_paw_y + 10 * scale),
                (elbow_x - side * 15 * scale, elbow_y + 15 * scale),
                (sh_x, sh_y + 25 * scale),
            ]
            draw.polygon(foreleg_pts, fill=fur_dark, outline=ink)
            mask_draw.polygon(foreleg_pts, fill=255, outline=255)
            fur_mask_draw.polygon(foreleg_pts, fill=255)

            draw.polygon([
                (sh_x + side * 5 * scale, sh_y - 10 * scale),
                (elbow_x - side * 5 * scale, elbow_y),
                (f_paw_x - side * 8 * scale, f_paw_y + 5 * scale),
                (sh_x + side * 5 * scale, sh_y + 12 * scale),
            ], fill=fur_base)

            front_angles = [-110, -85, -60, -35] if side == 1 else [-70, -95, -120, -145]
            for fa in front_angles:
                rad = math.radians(fa)
                flen = rng.uniform(15 * scale, 22 * scale)
                ftip = (f_paw_x + math.cos(rad) * flen, f_paw_y + math.sin(rad) * flen)
                fclaw = (f_paw_x + math.cos(rad) * (flen + 7 * scale * claw_scale), f_paw_y + math.sin(rad) * (flen + 7 * scale * claw_scale) - 2 * scale)

                draw.line([(f_paw_x, f_paw_y), ftip], fill=flesh_highlight, width=max(2, int(round(3.0 * scale))))
                mask_draw.line([(f_paw_x, f_paw_y), ftip], fill=255, width=max(2, int(round(3.0 * scale))))
                draw.line([ftip, fclaw], fill=bone_incisor, width=max(1, int(round(2.2 * scale))))
                draw.line([ftip, fclaw], fill=ink, width=1)
                mask_draw.line([ftip, fclaw], fill=255, width=max(2, int(round(2.5 * scale))))

            draw.line([foreleg_pts[0], foreleg_pts[1], foreleg_pts[2]], fill=ink, width=max(2, int(round(3.0 * scale))), joint="curve")
            mask_draw.line([foreleg_pts[0], foreleg_pts[1], foreleg_pts[2]], fill=255, width=max(2, int(round(3.0 * scale))), joint="curve")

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
        type_name="RatLimbsTopDown",
        category="Stylized",
        header_color=(128, 68, 52),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("bg_mask", "Background Mask", "height"),
            PortDef("fur_base", "Fur Base", "color"),
            PortDef("fur_dark", "Fur Dark", "color"),
            PortDef("fur_light", "Fur Light", "color"),
            PortDef("flesh_highlight", "Skin Highlight / Paws", "color"),
            PortDef("bone_incisor", "Bone Incisor / Claws", "color"),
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
            ParamDef("draw_forelegs", "Draw Forelegs", "bool", True),
            ParamDef("draw_hindlegs", "Draw Hind Haunches", "bool", True),
            ParamDef("claw_length", "Claw Scale", "float", 1.0, 0.20, 2.0, 0.05),
            ParamDef("seed", "Seed", "int", 707, 1, 9999, 1),
        ),
        evaluator=eval_rat_limbs_top_down,
        edition="paid",
    )
