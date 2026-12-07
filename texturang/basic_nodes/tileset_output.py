from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from texturang.model import ParamDef, PortDef
from texturang.nodes import NodeTypeSpec, ensure_color
from texturang.basic_nodes.output import eval_output


def get_tile_dimensions(
    width: int, height: int, params: Dict[str, Any]
) -> Tuple[int, int, int, int]:
    """
    Returns (tile_width, tile_height, cols, rows).
    Arranges tiles for a 9-slice image by default (3x3 grid).
    """
    raw_tw = params.get(
        "tile_width",
        params.get(
            "tileWidth",
            params.get("TileWidth", params.get("tile_w", params.get("tileW", 170))),
        ),
    )
    raw_th = params.get(
        "tile_height",
        params.get(
            "tileHeight",
            params.get("TileHeight", params.get("tile_h", params.get("tileH", 170))),
        ),
    )
    try:
        tw = int(raw_tw)
    except (TypeError, ValueError):
        tw = 170
    try:
        th = int(raw_th)
    except (TypeError, ValueError):
        th = 170

    # Default parameters should arrange tiles for a nine-slice image:
    # If unconfigured / <= 0, or default 170 on a non-512 texture, default to 3x3 slices
    if tw <= 0 or (tw == 170 and width != 512):
        tw = max(1, width // 3)
    if th <= 0 or (th == 170 and height != 512):
        th = max(1, height // 3)

    cols = max(1, width // tw)
    rows = max(1, height // th)
    return tw, th, cols, rows


def slice_into_tiles(
    img_or_arr: Union[Image.Image, np.ndarray],
    tile_width: int,
    tile_height: int,
    cols: Optional[int] = None,
    rows: Optional[int] = None,
) -> List[Tuple[int, int, Any]]:
    """
    Divides the image or numpy array into tiles.
    Returns list of (x, y, tile) where x is the column index and y is the row index.
    """
    if isinstance(img_or_arr, Image.Image):
        width, height = img_or_arr.size
        c = cols if cols is not None else max(1, width // tile_width)
        r = rows if rows is not None else max(1, height // tile_height)
        tiles: List[Tuple[int, int, Any]] = []
        for y in range(r):
            for x in range(c):
                box = (
                    x * tile_width,
                    y * tile_height,
                    (x + 1) * tile_width,
                    (y + 1) * tile_height,
                )
                tile_crop = img_or_arr.crop(box)
                tiles.append((x, y, tile_crop))
        return tiles
    else:
        h, w = img_or_arr.shape[:2]
        c = cols if cols is not None else max(1, w // tile_width)
        r = rows if rows is not None else max(1, h // tile_height)
        arr_tiles: List[Tuple[int, int, Any]] = []
        for y in range(r):
            for x in range(c):
                arr_slice = img_or_arr[
                    y * tile_height : (y + 1) * tile_height,
                    x * tile_width : (x + 1) * tile_width,
                ]
                arr_tiles.append((x, y, arr_slice))
        return arr_tiles


def generate_tsx(
    name: str,
    image_source: str,
    image_width: int,
    image_height: int,
    tile_width: int,
    tile_height: int,
    columns: Optional[int] = None,
    tile_count: Optional[int] = None,
    trans_color: Optional[str] = None,
) -> str:
    """Generates Tiled XML tileset (.tsx) format string."""
    cols = columns if columns is not None else max(1, image_width // tile_width)
    rows = max(1, image_height // tile_height)
    count = tile_count if tile_count is not None else cols * rows
    trans_attr = f' trans="{trans_color}"' if trans_color else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<tileset version="1.10" tiledversion="1.10.2" name="{name}" '
        f'tilewidth="{tile_width}" tileheight="{tile_height}" '
        f'tilecount="{count}" columns="{cols}">\n'
        f' <image source="{image_source}"{trans_attr} width="{image_width}" height="{image_height}"/>\n'
        '</tileset>\n'
    )


def export_tileset_node(
    img: Image.Image,
    target_path: Union[str, Path],
    params: Dict[str, Any],
    texture_name: str = "",
    format_name: str = "PNG",
) -> List[Path]:
    """
    Exports the evaluated texture image according to TilesetOutput parameters.
    - If output_mode is 'Multiple Images': divides into tiles and saves each as {stem}_tile_{X}_{Y}.ext
    - If output_mode is 'Tiled .tsx': saves the full image and a corresponding Tiled .tsx tileset file.
    """
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    w, h = img.size
    tw, th, cols, rows = get_tile_dimensions(w, h, params)

    mode_raw = str(
        params.get(
            "output_mode",
            params.get(
                "outputMode",
                params.get(
                    "OutputMode",
                    params.get(
                        "mode",
                        params.get("Mode", params.get("format", "Multiple Images")),
                    ),
                ),
            ),
        )
    ).lower()

    is_tsx = "tsx" in mode_raw or "tiled" in mode_raw
    saved_files: List[Path] = []

    if is_tsx:
        # 1. Save the main texture image
        img_path = target if target.suffix.lower() != ".tsx" else target.with_suffix(f".{format_name.lower()}")
        img_to_save = img
        if format_name.upper() in ("JPEG", "JPG", "BMP") and img_to_save.mode in ("RGBA", "LA"):
            img_to_save = img_to_save.convert("RGB")
        img_to_save.save(img_path, format=format_name)
        saved_files.append(img_path)

        # 2. Save the .tsx tileset file
        tsx_path = target.with_suffix(".tsx")
        tileset_name = texture_name or target.stem

        trans_hex = None
        if bool(params.get("enable_alpha", False)):
            ac = params.get("alpha_color", (0, 0, 0))
            if isinstance(ac, (tuple, list)) and len(ac) >= 3:
                r = int(round(ac[0] * 255.0)) if isinstance(ac[0], float) and ac[0] <= 1.0 else int(ac[0])
                g = int(round(ac[1] * 255.0)) if isinstance(ac[1], float) and ac[1] <= 1.0 else int(ac[1])
                b = int(round(ac[2] * 255.0)) if isinstance(ac[2], float) and ac[2] <= 1.0 else int(ac[2])
                trans_hex = f"{r:02x}{g:02x}{b:02x}"

        tsx_content = generate_tsx(
            name=tileset_name,
            image_source=img_path.name,
            image_width=w,
            image_height=h,
            tile_width=tw,
            tile_height=th,
            columns=cols,
            tile_count=cols * rows,
            trans_color=trans_hex,
        )
        tsx_path.write_text(tsx_content, encoding="utf-8")
        saved_files.append(tsx_path)
    else:
        # Multiple Images mode: append tile_{X}_{Y} to image filename
        stem = target.stem
        ext = target.suffix if target.suffix else f".{format_name.lower()}"
        sep = "_" if not stem.endswith("_") else ""

        tiles = slice_into_tiles(img, tw, th, cols, rows)
        for x, y, tile_img in tiles:
            tile_filename = f"{stem}{sep}tile_{x}_{y}{ext}"
            tile_path = target.parent / tile_filename
            save_tile = tile_img
            if format_name.upper() in ("JPEG", "JPG", "BMP") and save_tile.mode in ("RGBA", "LA"):
                save_tile = save_tile.convert("RGB")
            save_tile.save(tile_path, format=format_name)
            saved_files.append(tile_path)

    return saved_files


def eval_tileset_output(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, Any]:
    """
    Evaluator for TilesetOutput.
    Supports the same AlphaColor setup as Output node and divides the final image into tiles.
    """
    # 1. Process AlphaColor identically to regular Output node
    base_res = eval_output(width, height, params, inputs)
    out_arr = base_res["out"]

    tw, th, cols, rows = get_tile_dimensions(width, height, params)
    res: Dict[str, Any] = {
        "out": out_arr,
        "tile_width": tw,
        "tile_height": th,
        "cols": cols,
        "rows": rows,
        "tile_count": cols * rows,
    }

    tiles_list = []
    for y in range(rows):
        for x in range(cols):
            tile_slice = out_arr[
                y * th : (y + 1) * th,
                x * tw : (x + 1) * tw,
            ]
            res[f"tile_{x}_{y}"] = tile_slice
            tiles_list.append(tile_slice)

    res["tiles"] = tiles_list
    return res


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="TilesetOutput",
    category="Output",
    header_color=(188, 62, 74),
    inputs=(
        PortDef("in", "Surface", "color"),
        PortDef("alpha_color", "AlphaColor", "color"),
    ),
    outputs=(),
    params=(
        ParamDef("tile_width", "Tile Width", "int", 170, 1, 4096, 1),
        ParamDef("tile_height", "Tile Height", "int", 170, 1, 4096, 1),
        ParamDef(
            "output_mode",
            "Output Mode",
            "choice",
            "Multiple Images",
            choices=("Multiple Images", "Tiled .tsx"),
        ),
        ParamDef("enable_alpha", "Enable Alpha", "bool", False),
        ParamDef("alpha_color", "AlphaColor", "color", (0, 0, 0)),
        ParamDef("threshold", "Threshold", "float", 0.0, 0.0, 1.0, 0.01),
    ),
    evaluator=eval_tileset_output,
    edition="basic",
)
