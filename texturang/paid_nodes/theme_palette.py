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


def eval_theme_palette(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Evaluates a project palette into the architectural material color roles
    used by Church stone & wood textures.
    """
    palettes: List[ProjectPalette] = params.get("_palettes", [])
    roles = resolve_theme_palette_roles(params, palettes)
    return {
        "stone_base": _rgb_to_arr(roles["stone_base"], width, height),
        "stone_light": _rgb_to_arr(roles["stone_light"], width, height),
        "stone_shadow": _rgb_to_arr(roles["stone_shadow"], width, height),
        "stone_inlay": _rgb_to_arr(roles["stone_inlay"], width, height),
        "wood_base": _rgb_to_arr(roles["wood_base"], width, height),
        "wood_light": _rgb_to_arr(roles["wood_light"], width, height),
        "wood_dark": _rgb_to_arr(roles["wood_dark"], width, height),
        "wood_warm": _rgb_to_arr(roles["wood_warm"], width, height),
        "ink": _rgb_to_arr(roles["ink"], width, height),
        "ink_soft": _rgb_to_arr(roles["ink_soft"], width, height),
        "iron_base": _rgb_to_arr(roles["iron_base"], width, height),
        "iron_light": _rgb_to_arr(roles["iron_light"], width, height),
        "iron_dark": _rgb_to_arr(roles["iron_dark"], width, height),
        "brass_base": _rgb_to_arr(roles["brass_base"], width, height),
        "brass_light": _rgb_to_arr(roles["brass_light"], width, height),
        "brass_shadow": _rgb_to_arr(roles["brass_shadow"], width, height),
        "brass_spec": _rgb_to_arr(roles["brass_spec"], width, height),
        "flesh_base": _rgb_to_arr(roles["flesh_base"], width, height),
        "flesh_dark": _rgb_to_arr(roles["flesh_dark"], width, height),
        "flesh_bright": _rgb_to_arr(roles["flesh_bright"], width, height),
        "flesh_highlight": _rgb_to_arr(roles["flesh_highlight"], width, height),
        "crevice_deep": _rgb_to_arr(roles["crevice_deep"], width, height),
        "vein_color": _rgb_to_arr(roles["vein_color"], width, height),
        "eldritch_glow": _rgb_to_arr(roles["eldritch_glow"], width, height),
        "fur_base": _rgb_to_arr(roles.get("fur_base", (78, 64, 52)), width, height),
        "fur_dark": _rgb_to_arr(roles.get("fur_dark", (42, 34, 28)), width, height),
        "fur_light": _rgb_to_arr(roles.get("fur_light", (124, 106, 88)), width, height),
        "flesh_raw": _rgb_to_arr(roles.get("flesh_raw", (148, 52, 64)), width, height),
        "decay_color": _rgb_to_arr(roles.get("decay_color", (118, 126, 52)), width, height),
        "bone_incisor": _rgb_to_arr(roles.get("bone_incisor", (224, 214, 188)), width, height),
        "eye_color": _rgb_to_arr(roles.get("eye_color", (195, 34, 42)), width, height),
        "peel_base": _rgb_to_arr(roles.get("peel_base", (236, 196, 42)), width, height),
        "peel_dark": _rgb_to_arr(roles.get("peel_dark", (142, 105, 26)), width, height),
        "peel_bright": _rgb_to_arr(roles.get("peel_bright", (252, 224, 76)), width, height),
        "peel_highlight": _rgb_to_arr(roles.get("peel_highlight", (255, 246, 178)), width, height),
        "stem_color": _rgb_to_arr(roles.get("stem_color", (66, 54, 28)), width, height),
        "pulp_base": _rgb_to_arr(roles.get("pulp_base", (246, 238, 208)), width, height),
    }


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="ThemePalette",
        category="Generator",
        header_color=(214, 142, 46),
        inputs=(),
        outputs=(
            PortDef("stone_base", "Stone Base", "color"),
            PortDef("stone_light", "Stone Light", "color"),
            PortDef("stone_shadow", "Stone Shadow", "color"),
            PortDef("stone_inlay", "Stone Inlay", "color"),
            PortDef("wood_base", "Wood Base", "color"),
            PortDef("wood_light", "Wood Light", "color"),
            PortDef("wood_dark", "Wood Dark", "color"),
            PortDef("wood_warm", "Wood Warm", "color"),
            PortDef("ink", "Ink", "color"),
            PortDef("ink_soft", "Ink Soft", "color"),
            PortDef("iron_base", "Iron Base", "color"),
            PortDef("iron_light", "Iron Light", "color"),
            PortDef("iron_dark", "Iron Dark", "color"),
            PortDef("brass_base", "Brass Base", "color"),
            PortDef("brass_light", "Brass Light", "color"),
            PortDef("brass_shadow", "Brass Shadow", "color"),
            PortDef("brass_spec", "Brass Specular", "color"),
            PortDef("flesh_base", "Flesh Base", "color"),
            PortDef("flesh_dark", "Flesh Dark", "color"),
            PortDef("flesh_bright", "Flesh Bright", "color"),
            PortDef("flesh_highlight", "Flesh Highlight", "color"),
            PortDef("crevice_deep", "Deep Crevice", "color"),
            PortDef("vein_color", "Vein", "color"),
            PortDef("eldritch_glow", "Eldritch Glow", "color"),
            PortDef("fur_base", "Fur Base", "color"),
            PortDef("fur_dark", "Fur Dark", "color"),
            PortDef("fur_light", "Fur Light", "color"),
            PortDef("flesh_raw", "Raw Flesh / Mange", "color"),
            PortDef("decay_color", "Decaying Matter", "color"),
            PortDef("bone_incisor", "Bone Incisor / Claws", "color"),
            PortDef("eye_color", "Rodent Eye", "color"),
            PortDef("peel_base", "Peel Base", "color"),
            PortDef("peel_dark", "Peel Dark", "color"),
            PortDef("peel_bright", "Peel Bright", "color"),
            PortDef("peel_highlight", "Peel Highlight", "color"),
            PortDef("stem_color", "Stem / Blossom", "color"),
            PortDef("pulp_base", "Pulp Base", "color"),
        ),
        params=(
            ParamDef("palette_id", "Palette", "palette_ref", "pal_palette_amber"),
            ParamDef("role_blend", "Canonical Blend", "float", 1.0, 0.0, 1.0, 0.05),
        ),
        evaluator=eval_theme_palette,
        edition="paid",
    )
