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


def eval_plank_end_caps(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders dark carved wood / wrought-iron end-cap brackets on the left and
    right edges of each horizontal plank.
    """
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (46, 33, 28))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 18, 24))

    planks = max(1, int(params.get("planks", 4)))
    cap_w_base = int(params.get("cap_width", 34))
    margin_x_base = int(params.get("margin_x", 4))
    margin_y_base = int(params.get("margin_y", 6))
    outline_w_base = int(params.get("outline_width", 4))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), (111, 76, 56))

    draw = ImageDraw.Draw(img)
    scale_x = 1.0 if width == 512 else (width / 512.0)
    scale_y = 1.0 if height == 512 else (height / 512.0)

    cap_w = max(2, int(round(cap_w_base * scale_x)))
    mx = max(0, int(round(margin_x_base * scale_x)))
    my = max(0, int(round(margin_y_base * scale_y)))
    ow = max(1, int(round(outline_w_base * scale_x)))

    ph = height // planks
    for p in range(planks):
        y0 = p * ph
        y1 = (p + 1) * ph
        for bx0, bx1 in ((mx, cap_w), (width - cap_w, width - mx)):
            if bx1 > bx0 and (y1 - my) > (y0 + my):
                draw.rectangle(
                    [bx0, y0 + my, bx1, y1 - my],
                    fill=wood_dark,
                    outline=ink,
                    width=ow,
                )

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="PlankEndCaps",
        category="Stylized",
        header_color=(148, 92, 54),
        inputs=(
            PortDef("bg", "Background", "color"),
            PortDef("wood_dark", "Cap Fill", "color"),
            PortDef("ink", "Ink Outline", "color"),
        ),
        outputs=(PortDef("out", "Out", "color"),),
        params=(
            ParamDef("planks", "Plank Rows", "int", 4, 1, 16, 1),
            ParamDef("cap_width", "Cap Width", "int", 34, 8, 120, 2),
            ParamDef("margin_x", "Edge Margin X", "int", 4, 0, 24, 1),
            ParamDef("margin_y", "Plank Inset Y", "int", 6, 0, 24, 1),
            ParamDef("outline_width", "Outline Width", "int", 4, 1, 10, 1),
        ),
        evaluator=eval_plank_end_caps,
        edition="paid",
    )
