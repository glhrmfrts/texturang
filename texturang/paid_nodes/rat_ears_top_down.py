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


def eval_rat_ears_top_down(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders the ears of a top-down Rat in Anime Hand-Drawn Dark Fantasy style:
    - Pure black background for UV mapping
    - Pointy, elongated rodent ears (less circular, tapered to sharp acute apex)
    - Dark fur outer rim with bold ink contour lines
    - Soft pinkish flesh interior with branching cartilage fold creases and ink veins
    """
    fur_base = _arr_to_mean_rgb(inputs.get("fur_base"), (78, 64, 52))
    fur_dark = _arr_to_mean_rgb(inputs.get("fur_dark"), (42, 34, 28))
    fur_light = _arr_to_mean_rgb(inputs.get("fur_light"), (124, 106, 88))
    flesh_raw = _arr_to_mean_rgb(inputs.get("flesh_raw"), (148, 52, 64))
    flesh_highlight = _arr_to_mean_rgb(inputs.get("flesh_highlight"), (216, 138, 142))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (14, 12, 18))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (38, 30, 42))

    seed = int(params.get("seed", 707))
    rng = random.Random(seed)

    style = str(params.get("style", "DungeonScavenger"))
    rat_scale = float(params.get("rat_scale", 0.88))
    pointiness = float(params.get("pointiness", 0.85))
    draw_left = bool(params.get("draw_left", True))
    draw_right = bool(params.get("draw_right", True))

    if style == "PlagueCarrier":
        flesh_raw = _mix_rgb(flesh_raw, (135, 62, 58), 0.50)
    elif style == "CryptGhoulish":
        fur_base = _mix_rgb(fur_base, (58, 62, 74), 0.60)
        fur_dark = _mix_rgb(fur_dark, (32, 35, 46), 0.60)
        fur_light = _mix_rgb(fur_light, (98, 105, 124), 0.60)
        flesh_raw = _mix_rgb(flesh_raw, (96, 44, 72), 0.60)
    elif style == "AlbinoMutant":
        fur_base = _mix_rgb(fur_base, (195, 190, 188), 0.75)
        fur_dark = _mix_rgb(fur_dark, (142, 136, 134), 0.75)
        fur_light = _mix_rgb(fur_light, (235, 230, 228), 0.75)
        flesh_raw = _mix_rgb(flesh_raw, (205, 95, 115), 0.60)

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

    for side in (-1, 1):
        if side == -1 and not draw_left:
            continue
        if side == 1 and not draw_right:
            continue

        tip_dx = (68.0 + pointiness * 14.0) * scale
        tip_dy = (-112.0 - pointiness * 14.0) * scale
        outer_dx = (84.0 + pointiness * 4.0) * scale
        outer_dy = -82.0 * scale
        lower_dx = 66.0 * scale
        lower_dy = -62.0 * scale
        inner_dx = (46.0 + pointiness * 3.0) * scale
        inner_dy = -102.0 * scale

        ear_pts = [
            (cx + side * 34 * scale, cy - 68 * scale),
            (cx + side * 48 * scale, cy - 60 * scale),
            (cx + side * lower_dx, cy + lower_dy),
            (cx + side * 78 * scale, cy - 70 * scale),
            (cx + side * outer_dx, cy + outer_dy),
            (cx + side * 86 * scale, cy - 96 * scale),
            (cx + side * (tip_dx + 3 * scale), cy + tip_dy + 12 * scale),
            (cx + side * tip_dx, cy + tip_dy),
            (cx + side * (tip_dx - 12 * scale), cy + tip_dy + 10 * scale),
            (cx + side * inner_dx, cy + inner_dy),
            (cx + side * 40 * scale, cy - 90 * scale),
            (cx + side * 32 * scale, cy - 82 * scale),
        ]

        draw.polygon(ear_pts, fill=fur_dark, outline=ink)
        mask_draw.polygon(ear_pts, fill=255, outline=255)
        fur_mask_draw.polygon(ear_pts, fill=255)

        c_ear_x = cx + side * 58 * scale
        c_ear_y = cy - 86 * scale
        inner_ear = [(c_ear_x + (px - c_ear_x) * 0.70, c_ear_y + (py - c_ear_y) * 0.70) for px, py in ear_pts]
        draw.polygon(inner_ear, fill=flesh_highlight)

        draw_wobbly_line(draw, (cx + side * 44 * scale, cy - 76 * scale), (cx + side * (tip_dx - 3 * scale), cy + tip_dy + 8 * scale), ink_soft, width=1, jitter=1.0 * scale, rng=rng)
        draw_wobbly_line(draw, (cx + side * 54 * scale, cy - 82 * scale), (cx + side * 76 * scale, cy - 82 * scale), flesh_raw, width=1, jitter=0.8 * scale, rng=rng)

        draw.line(ear_pts + [ear_pts[0]], fill=ink, width=max(2, int(round(3.0 * scale))), joint="curve")
        mask_draw.line(ear_pts + [ear_pts[0]], fill=255, width=max(2, int(round(3.0 * scale))), joint="curve")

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
        type_name="RatEarsTopDown",
        category="Stylized",
        header_color=(128, 68, 52),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("bg_mask", "Background Mask", "height"),
            PortDef("fur_base", "Fur Base", "color"),
            PortDef("fur_dark", "Fur Dark", "color"),
            PortDef("fur_light", "Fur Light", "color"),
            PortDef("flesh_raw", "Raw Flesh / Vein", "color"),
            PortDef("flesh_highlight", "Skin Highlight / Ear", "color"),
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
            ParamDef("pointiness", "Ear Pointiness", "float", 0.85, 0.0, 1.50, 0.05),
            ParamDef("draw_left", "Draw Left Ear", "bool", True),
            ParamDef("draw_right", "Draw Right Ear", "bool", True),
            ParamDef("seed", "Seed", "int", 707, 1, 9999, 1),
        ),
        evaluator=eval_rat_ears_top_down,
        edition="paid",
    )
