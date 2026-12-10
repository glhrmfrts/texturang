from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from texturang.basic_nodes._common import (
    _input_points,
    _prepare_draw_canvases,
    _resolve_input_or_param_rgb,
    _tile_offsets,
    _to_point_array,
    resolve_asset,
)
from texturang.model import ParamDef, PortDef, RGB, is_asset_url
from texturang.nodes import (
    NodeTypeSpec,
    pil_to_color_array,
)

_FONT_CACHE: Dict[Tuple[Any, ...], Any] = {}

_FONT_FAMILY_CANDIDATES: Dict[Tuple[str, bool, bool], Tuple[str, ...]] = {
    # Sans-Serif
    ("Sans-Serif", False, False): ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Helvetica.ttc"),
    ("Sans-Serif", True, False): ("arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "Helvetica.ttc"),
    ("Sans-Serif", False, True): ("ariali.ttf", "segoeuii.ttf", "DejaVuSans-Oblique.ttf", "LiberationSans-Italic.ttf", "Helvetica.ttc"),
    ("Sans-Serif", True, True): ("arialbi.ttf", "segoeuiz.ttf", "DejaVuSans-BoldOblique.ttf", "LiberationSans-BoldItalic.ttf", "Helvetica.ttc"),
    # Serif
    ("Serif", False, False): ("times.ttf", "georgia.ttf", "DejaVuSerif.ttf", "LiberationSerif-Regular.ttf", "Times.ttc"),
    ("Serif", True, False): ("timesbd.ttf", "georgiab.ttf", "DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf", "Times.ttc"),
    ("Serif", False, True): ("timesi.ttf", "georgiai.ttf", "DejaVuSerif-Italic.ttf", "LiberationSerif-Italic.ttf", "Times.ttc"),
    ("Serif", True, True): ("timesbi.ttf", "georgiaz.ttf", "DejaVuSerif-BoldItalic.ttf", "LiberationSerif-BoldItalic.ttf", "Times.ttc"),
    # Monospace
    ("Monospace", False, False): ("consola.ttf", "cour.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "Courier.dfont"),
    ("Monospace", True, False): ("consolab.ttf", "courbd.ttf", "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf", "Courier.dfont"),
    ("Monospace", False, True): ("consolai.ttf", "couri.ttf", "DejaVuSansMono-Oblique.ttf", "LiberationMono-Italic.ttf", "Courier.dfont"),
    ("Monospace", True, True): ("consolaz.ttf", "courbi.ttf", "DejaVuSansMono-BoldOblique.ttf", "LiberationMono-BoldItalic.ttf", "Courier.dfont"),
    # Impact / Gothic Display
    ("Impact", False, False): ("impact.ttf", "ariblk.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"),
    ("Impact", True, False): ("impact.ttf", "ariblk.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"),
    ("Impact", False, True): ("impact.ttf", "arialbi.ttf", "DejaVuSans-BoldOblique.ttf"),
    ("Impact", True, True): ("impact.ttf", "arialbi.ttf", "DejaVuSans-BoldOblique.ttf"),
    # Script / Handwritten
    ("Script", False, False): ("comic.ttf", "gabriola.ttf", "segoepr.ttf", "ariali.ttf", "DejaVuSans-Oblique.ttf"),
    ("Script", True, False): ("comicbd.ttf", "segoepb.ttf", "arialbi.ttf", "DejaVuSans-BoldOblique.ttf"),
    ("Script", False, True): ("comici.ttf", "segoepr.ttf", "ariali.ttf", "DejaVuSans-Oblique.ttf"),
    ("Script", True, True): ("comicz.ttf", "segoepb.ttf", "arialbi.ttf", "DejaVuSans-BoldOblique.ttf"),
}


def _resolve_font(
    font_family: str,
    font_path: str,
    bold: bool,
    italic: bool,
    px_size: int,
    assets: Optional[Any] = None,
) -> Any:
    """Loads and caches a PIL ImageFont for the requested family/path/asset, style, and pixel size."""
    px_size = max(4, int(px_size))
    clean_path = str(font_path or "").strip()
    clean_fam = str(font_family or "Sans-Serif").strip()

    # Allow passing a direct file path or asset:// URL in `font` parameter as well
    if not clean_path and (
        is_asset_url(clean_fam)
        or clean_fam.lower().endswith((".ttf", ".otf", ".ttc", ".fon"))
        or os.path.isfile(clean_fam)
    ):
        clean_path = clean_fam

    # Handle embedded asset:// font URL with content-hash caching
    if clean_path and is_asset_url(clean_path):
        asset = resolve_asset(clean_path, assets)
        if asset is not None:
            raw_bytes = asset.get_bytes()
            if raw_bytes:
                digest = hashlib.sha1(raw_bytes).digest()
                asset_key: Tuple[Any, ...] = ("asset", asset.id, digest, px_size)
                cached = _FONT_CACHE.get(asset_key)
                if cached is not None:
                    return cached
                if len(_FONT_CACHE) > 128:
                    _FONT_CACHE.clear()
                try:
                    loaded_asset_font = ImageFont.truetype(io.BytesIO(raw_bytes), size=px_size)
                    _FONT_CACHE[asset_key] = loaded_asset_font
                    return loaded_asset_font
                except Exception:
                    pass
        # If asset missing or invalid, fall through to family/default fallback
        clean_path = ""

    cache_key: Tuple[Any, ...] = (clean_fam, clean_path, bool(bold), bool(italic), px_size)
    cached = _FONT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if len(_FONT_CACHE) > 128:
        _FONT_CACHE.clear()

    loaded_font: Any = None

    # 1. Try custom font file path if provided
    if clean_path:
        p = Path(clean_path)
        if p.is_file():
            try:
                loaded_font = ImageFont.truetype(str(p.resolve()), size=px_size)
            except Exception:
                loaded_font = None
        if loaded_font is None:
            try:
                loaded_font = ImageFont.truetype(clean_path, size=px_size)
            except Exception:
                loaded_font = None

    # 2. Try family candidates across system font directories
    if loaded_font is None:
        fam_norm = clean_fam
        if fam_norm in ("Gothic / Impact", "Gothic", "Display"):
            fam_norm = "Impact"
        elif fam_norm in ("Script / Italic", "Handwritten"):
            fam_norm = "Script"
        elif fam_norm.lower() in ("sans", "sans-serif", "arial", "helvetica", "default"):
            fam_norm = "Sans-Serif"
        elif fam_norm.lower() in ("serif", "times", "times new roman", "georgia"):
            fam_norm = "Serif"
        elif fam_norm.lower() in ("mono", "monospace", "courier", "consolas"):
            fam_norm = "Monospace"

        candidates = list(
            _FONT_FAMILY_CANDIDATES.get(
                (fam_norm, bool(bold), bool(italic)),
                _FONT_FAMILY_CANDIDATES[("Sans-Serif", bool(bold), bool(italic))],
            )
        )
        # If caller passed a specific system font name like "verdana" or "tahoma", try it first
        if fam_norm not in _FONT_FAMILY_CANDIDATES and fam_norm != "Custom File":
            candidates.insert(0, fam_norm if "." in fam_norm else f"{fam_norm}.ttf")
            candidates.insert(1, fam_norm)

        win_fonts_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        for cand in candidates:
            try:
                loaded_font = ImageFont.truetype(cand, size=px_size)
                break
            except Exception:
                if win_fonts_dir.is_dir():
                    cand_p = win_fonts_dir / cand
                    if cand_p.is_file():
                        try:
                            loaded_font = ImageFont.truetype(str(cand_p), size=px_size)
                            break
                        except Exception:
                            pass

    # 3. Fallback to Pillow's built-in scalable default font
    if loaded_font is None:
        try:
            loaded_font = ImageFont.load_default(size=px_size)
        except TypeError:
            loaded_font = ImageFont.load_default()

    _FONT_CACHE[cache_key] = loaded_font
    return loaded_font


def _resolve_points_list(
    inputs: Dict[str, np.ndarray], default_x: float, default_y: float
) -> List[Tuple[float, float]]:
    """Extracts a list of normalized (x, y) coordinates from 'points' input or fallback (x, y)."""
    raw_pts = inputs.get("points")
    if raw_pts is not None:
        arr = _to_point_array(raw_pts)
        if arr.size >= 2 and arr.shape[0] >= 1:
            return [(float(pt[0]), float(pt[1])) for pt in arr[:, :2]]
    fallback = _input_points(inputs, "points", (default_x, default_y))
    arr_fb = _to_point_array(fallback)
    if arr_fb.size >= 2:
        return [(float(pt[0]), float(pt[1])) for pt in arr_fb[:, :2]]
    return [(default_x, default_y)]


def eval_draw_text(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Draws text at the specified position(s) (from the 'points' input port or 'x'/'y' parameters)
    with configurable font family/file, font size, horizontal & vertical alignment, fill/outline
    colors, rotation, and tile wrapping. Outputs 'out' (RGB color) and 'mask' (height mask).
    """
    raw_text = params.get(
        "text",
        params.get("string", params.get("value", params.get("label", "Texturang"))),
    )
    text_str = str(raw_text if raw_text is not None else "").replace("\\n", "\n")

    x_val = float(
        params.get(
            "x",
            params.get("cx", params.get("pos_x", params.get("center_x", 0.50))),
        )
    )
    y_val = float(
        params.get(
            "y",
            params.get("cy", params.get("pos_y", params.get("center_y", 0.50))),
        )
    )

    font_family = str(
        params.get(
            "font",
            params.get("font_family", params.get("font_name", "Sans-Serif")),
        )
    )
    font_path = str(
        params.get(
            "font_path",
            params.get("font_file", params.get("path", "")),
        )
    )

    raw_size = float(params.get("size", params.get("font_size", 64)))
    min_dim = max(1, min(width, height))
    if 0.0 < raw_size <= 1.5:
        px_size = max(4, int(round(raw_size * min_dim)))
    else:
        px_size = max(4, int(round(raw_size * min_dim / 512.0)))

    align_h = str(
        params.get(
            "align",
            params.get(
                "align_h",
                params.get("horizontal_align", params.get("h_align", "Center")),
            ),
        )
    ).strip()
    align_v = str(
        params.get(
            "valign",
            params.get(
                "align_v",
                params.get("vertical_align", params.get("v_align", "Middle")),
            ),
        )
    ).strip()

    bold = bool(params.get("bold", False))
    italic = bool(params.get("italic", False))
    filled = bool(params.get("filled", True))
    raw_outline_w = int(params.get("outline_width", params.get("stroke_width", 0)))
    outline_w = (
        max(1, int(round(raw_outline_w * min_dim / 256.0)))
        if raw_outline_w > 0
        else 0
    )
    raw_spacing = int(params.get("spacing", params.get("line_spacing", 4)))
    px_spacing = int(round(raw_spacing * min_dim / 512.0))
    rotation = float(params.get("rotation", params.get("angle", 0.0)))
    tile_wrap = bool(params.get("tile_wrap", False))

    fill_col = _resolve_input_or_param_rgb(
        inputs, "fill_color", params, "fill_color", (235, 238, 245)
    )
    outline_col = _resolve_input_or_param_rgb(
        inputs, "outline_color", params, "outline_color", (28, 34, 48)
    )

    color_pil, mask_pil = _prepare_draw_canvases(width, height, inputs)
    if not text_str or (not filled and outline_w <= 0):
        mask_arr = np.asarray(mask_pil, dtype=np.float32) / 255.0
        return {"out": pil_to_color_array(color_pil), "mask": mask_arr}

    font = _resolve_font(font_family, font_path, bold, italic, px_size, assets=params.get("_assets"))

    align_h_low = align_h.lower()
    if align_h_low.startswith("l"):
        pil_align = "left"
    elif align_h_low.startswith("r"):
        pil_align = "right"
    else:
        pil_align = "center"

    align_v_low = align_v.lower()

    # Measure text bounding box relative to (0, 0)
    measure_draw = ImageDraw.Draw(color_pil)
    bbox = measure_draw.multiline_textbbox(
        (0, 0),
        text_str,
        font=font,
        spacing=px_spacing,
        align=pil_align,
        stroke_width=outline_w,
    )
    b_left, b_top, b_right, b_bottom = (
        float(bbox[0]),
        float(bbox[1]),
        float(bbox[2]),
        float(bbox[3]),
    )
    b_w = max(1.0, b_right - b_left)
    b_h = max(1.0, b_bottom - b_top)

    if pil_align == "left":
        dx_anchor = -b_left
    elif pil_align == "right":
        dx_anchor = -b_right
    else:
        dx_anchor = -(b_left + b_w * 0.5)

    if align_v_low.startswith("t"):
        dy_anchor = -b_top
    elif align_v_low.startswith("b") and not align_v_low.startswith("ba"):
        dy_anchor = -b_bottom
    elif align_v_low.startswith("ba"):
        # Baseline alignment
        try:
            ascent, _ = font.getmetrics()
            dy_anchor = -float(ascent)
        except Exception:
            dy_anchor = -b_bottom
    else:
        dy_anchor = -(b_top + b_h * 0.5)

    rgba_canvas = color_pil.convert("RGBA")
    text_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    c_fill_rgba: Optional[Tuple[int, int, int, int]] = (
        (fill_col[0], fill_col[1], fill_col[2], 255) if filled else (0, 0, 0, 0)
    )
    c_stroke_rgba: Optional[Tuple[int, int, int, int]] = (
        (outline_col[0], outline_col[1], outline_col[2], 255) if outline_w > 0 else None
    )

    points_list = _resolve_points_list(inputs, x_val, y_val)

    if abs(rotation) <= 1e-3:
        draw_t = ImageDraw.Draw(text_layer)
        for pt_x, pt_y in points_list:
            base_px = pt_x * width
            base_py = pt_y * height
            for ox, oy in _tile_offsets(width, height, tile_wrap):
                tx = base_px + ox + dx_anchor
                ty = base_py + oy + dy_anchor
                draw_t.multiline_text(
                    (tx, ty),
                    text_str,
                    font=font,
                    fill=c_fill_rgba,
                    spacing=px_spacing,
                    align=pil_align,
                    stroke_width=outline_w,
                    stroke_fill=c_stroke_rgba,
                )
    else:
        # Render text once into a local stamp and rotate around the alignment anchor point
        pad = int(max(b_w, b_h)) + outline_w * 2 + 12
        stamp_w = max(8, pad * 2)
        stamp_h = max(8, pad * 2)
        stamp_cx = stamp_w * 0.5
        stamp_cy = stamp_h * 0.5

        stamp_rgba = Image.new("RGBA", (stamp_w, stamp_h), (0, 0, 0, 0))
        sd_rgba = ImageDraw.Draw(stamp_rgba)

        sd_rgba.multiline_text(
            (stamp_cx + dx_anchor, stamp_cy + dy_anchor),
            text_str,
            font=font,
            fill=c_fill_rgba,
            spacing=px_spacing,
            align=pil_align,
            stroke_width=outline_w,
            stroke_fill=c_stroke_rgba,
        )

        rot_rgba = stamp_rgba.rotate(
            -rotation, resample=Image.Resampling.BICUBIC, expand=False
        )

        for pt_x, pt_y in points_list:
            base_px = pt_x * width
            base_py = pt_y * height
            for ox, oy in _tile_offsets(width, height, tile_wrap):
                paste_x = int(round(base_px + ox - stamp_cx))
                paste_y = int(round(base_py + oy - stamp_cy))
                text_layer.alpha_composite(rot_rgba, dest=(paste_x, paste_y))

    composited = Image.alpha_composite(rgba_canvas, text_layer).convert("RGB")
    mask_arr = np.asarray(text_layer.getchannel("A"), dtype=np.float32) / 255.0
    return {"out": pil_to_color_array(composited), "mask": mask_arr}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="DrawText",
    category="Primitive",
    header_color=(48, 152, 168),
    inputs=(
        PortDef("in", "Base", "color"),
        PortDef("fill_color", "Fill", "color"),
        PortDef("outline_color", "Outline", "color"),
        PortDef("points", "Points", "points"),
    ),
    outputs=(
        PortDef("out", "Out", "color"),
        PortDef("mask", "Mask", "height"),
    ),
    params=(
        ParamDef("text", "Text", "string", "Texturang"),
        ParamDef("x", "Position X", "float", 0.50, 0.0, 1.0, 0.01),
        ParamDef("y", "Position Y", "float", 0.50, 0.0, 1.0, 0.01),
        ParamDef(
            "font",
            "Font",
            "choice",
            "Sans-Serif",
            choices=(
                "Sans-Serif",
                "Serif",
                "Monospace",
                "Impact",
                "Script",
                "Custom File",
            ),
        ),
        ParamDef("font_path", "Font File", "font_file", ""),
        ParamDef("size", "Font Size", "int", 64, 6, 360, 1),
        ParamDef(
            "align",
            "Horizontal Align",
            "choice",
            "Center",
            choices=("Left", "Center", "Right"),
        ),
        ParamDef(
            "valign",
            "Vertical Align",
            "choice",
            "Middle",
            choices=("Top", "Middle", "Bottom", "Baseline"),
        ),
        ParamDef("bold", "Bold", "bool", False),
        ParamDef("italic", "Italic", "bool", False),
        ParamDef("filled", "Filled", "bool", True),
        ParamDef("fill_color", "Fill Color", "color", (235, 238, 245)),
        ParamDef("outline_width", "Outline Width", "int", 0, 0, 48, 1),
        ParamDef("outline_color", "Outline Color", "color", (28, 34, 48)),
        ParamDef("spacing", "Line Spacing", "int", 4, -32, 128, 1),
        ParamDef("rotation", "Rotation", "float", 0.0, -180.0, 180.0, 1.0),
        ParamDef("tile_wrap", "Tile Wrap", "bool", False),
    ),
    evaluator=eval_draw_text,
    edition="basic",
)
