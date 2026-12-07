from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from texturang.basic_nodes._common import (
    _resize_rgb_array,
    _tile_offsets,
)
from texturang.model import BrushStroke, ParamDef, PortDef, hex_to_rgb
from texturang.nodes import NodeTypeSpec, ensure_color


def _resolve_canvas_paint_array(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> np.ndarray:
    """
    Resolves the paint color array (H, W, 3) float32 [0, 1] from the optional
    'color' input socket, falling back to the node's 'color' parameter.
    """
    in_col = inputs.get("color")
    if in_col is not None:
        rgb = ensure_color(in_col, width, height)
        if rgb.shape[0] != height or rgb.shape[1] != width:
            rgb = _resize_rgb_array(rgb, width, height)
        return rgb

    raw_col: Any = params.get("color", (235, 240, 250))
    if isinstance(raw_col, str):
        try:
            r, g, b = hex_to_rgb(raw_col)
            rgb_norm = (r / 255.0, g / 255.0, b / 255.0)
        except ValueError:
            rgb_norm = (235 / 255.0, 240 / 255.0, 250 / 255.0)
    elif isinstance(raw_col, (list, tuple, np.ndarray)) and len(raw_col) >= 3:
        r_v, g_v, b_v = float(raw_col[0]), float(raw_col[1]), float(raw_col[2])
        if (
            all(isinstance(x, (float, np.floating)) for x in (raw_col[0], raw_col[1], raw_col[2]))
            and max(r_v, g_v, b_v) <= 1.0
        ):
            rgb_norm = (
                max(0.0, min(1.0, r_v)),
                max(0.0, min(1.0, g_v)),
                max(0.0, min(1.0, b_v)),
            )
        else:
            rgb_norm = (
                max(0.0, min(255.0, r_v)) / 255.0,
                max(0.0, min(255.0, g_v)) / 255.0,
                max(0.0, min(255.0, b_v)) / 255.0,
            )
    else:
        rgb_norm = (235 / 255.0, 240 / 255.0, 250 / 255.0)

    paint_arr = np.empty((height, width, 3), dtype=np.float32)
    paint_arr[:, :, 0] = rgb_norm[0]
    paint_arr[:, :, 1] = rgb_norm[1]
    paint_arr[:, :, 2] = rgb_norm[2]
    return paint_arr


def _rasterize_strokes_mask(
    width: int, height: int, strokes_raw: Any, tile_wrap: bool
) -> np.ndarray:
    """
    Non-destructively rasterizes stored brush strokes onto an (H, W) float32 [0, 1] mask.
    """
    mask_pil = Image.new("L", (width, height), 0)
    if not strokes_raw or not isinstance(strokes_raw, (list, tuple)):
        return np.zeros((height, width), dtype=np.float32)

    draw_m = ImageDraw.Draw(mask_pil)
    min_dim = float(max(1, min(width, height)))
    offsets = _tile_offsets(width, height, tile_wrap)

    for item in strokes_raw:
        if isinstance(item, BrushStroke):
            stroke = item
        elif isinstance(item, dict):
            stroke = BrushStroke.from_dict(item)
        else:
            continue

        if not stroke.points:
            continue

        fill_val = 0 if stroke.mode == "erase" else 255
        diameter = max(1, int(round(stroke.size * min_dim)))
        radius = diameter * 0.5

        for ox, oy in offsets:
            pts_px: List[Tuple[float, float]] = [
                (u * width + ox, v * height + oy) for u, v in stroke.points
            ]
            if len(pts_px) == 1:
                px, py = pts_px[0]
                if diameter <= 1:
                    draw_m.point((px, py), fill=fill_val)
                else:
                    draw_m.ellipse(
                        [px - radius, py - radius, px + radius, py + radius],
                        fill=fill_val,
                    )
            else:
                draw_m.line(pts_px, fill=fill_val, width=diameter, joint="curve")
                if diameter > 1:
                    for px, py in pts_px:
                        draw_m.ellipse(
                            [px - radius, py - radius, px + radius, py + radius],
                            fill=fill_val,
                        )

    return np.asarray(mask_pil, dtype=np.float32) / 255.0


def eval_canvas(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Evaluates a non-destructive single-color painting Canvas node.
    Reapplies stored brush strokes to produce the color and mask outputs.
    """
    tile_wrap = bool(params.get("tile_wrap", False))
    strokes_raw = params.get("strokes", [])

    mask_arr = _rasterize_strokes_mask(width, height, strokes_raw, tile_wrap)
    paint_arr = _resolve_canvas_paint_array(width, height, params, inputs)

    base_in = inputs.get("base")
    if base_in is not None:
        base_arr = ensure_color(base_in, width, height)
        if base_arr.shape[0] != height or base_arr.shape[1] != width:
            base_arr = _resize_rgb_array(base_arr, width, height)
    else:
        base_arr = np.zeros((height, width, 3), dtype=np.float32)

    m3 = mask_arr[:, :, None]
    out_color = np.clip(base_arr * (1.0 - m3) + paint_arr * m3, 0.0, 1.0).astype(np.float32)

    return {
        "color": out_color,
        "out": out_color,
        "mask": mask_arr,
    }


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="Canvas",
    category="Primitive",
    header_color=(42, 168, 148),
    inputs=(
        PortDef("base", "Base", "color"),
        PortDef("color", "Color", "color"),
    ),
    outputs=(
        PortDef("color", "Color", "color"),
        PortDef("mask", "Mask", "height"),
    ),
    params=(
        ParamDef("color", "Paint Color", "color", (235, 240, 250)),
        ParamDef("brush_size", "Brush Size", "float", 0.05, 0.005, 0.50, 0.005),
        ParamDef("tile_wrap", "Tile Wrap", "bool", False),
        ParamDef("strokes", "Strokes", "strokes", ()),
    ),
    evaluator=eval_canvas,
    edition="basic",
)
