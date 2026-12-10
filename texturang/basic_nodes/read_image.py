from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

from texturang.model import ParamDef, PortDef, RGB
from texturang.nodes import (
    NodeTypeSpec,
    apply_xy_offset,
    array_to_pil,
    ensure_color,
    ensure_height,
    evaluate_subgraph_arrays,
    periodic_fbm,
    periodic_grid_noise,
    periodic_worley,
    pil_to_color_array,
)
from texturang.basic_nodes._common import (
    MATH_HEADER_COLOR,
    _BAYER_4X4,
    _GRAD3,
    _GRAD4,
    _IMAGE_CACHE,
    _ONNX_SESSION_CACHE,
    _generate_fallback_checker,
    _input_points,
    _math_broadcast,
    _math_get_operand,
    _math_output,
    _math_safe_pow,
    _normalize_matte_array,
    _prepare_draw_canvases,
    _quantize_scalar_array,
    _resize_mask_array,
    _resize_rgb_array,
    _resolve_input_or_param_rgb,
    _resolve_matting_bg_array,
    _tile_offsets,
    _to_point_array,
    load_cached_image,
    load_cached_onnx_session,
    simplex_noise_2d,
    simplex_noise_3d,
    simplex_noise_4d,
)


def eval_read_image(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Reads an image from disk using Pillow, optionally crops it when `crop_enabled` is True,
    scales/fits it according to `fit_mode`, and outputs:
    - 'out': RGB color array (H, W, 3) float32 in [0, 1]
    - 'alpha': Alpha channel mask (H, W) float32 in [0, 1]
    - 'height': Luminance / grayscale height map (H, W) float32 in [0, 1]
    """
    path_str = str(params.get("path", "")).strip()
    fit_mode = str(params.get("fit_mode", "Stretch"))
    invert = bool(params.get("invert", False))

    crop_enabled = bool(
        params.get(
            "crop_enabled",
            params.get("Crop Enabled", params.get("cropEnabled", False)),
        )
    )
    crop_x = int(params.get("crop_x", params.get("Crop X", params.get("cropX", 0))))
    crop_y = int(params.get("crop_y", params.get("Crop Y", params.get("cropY", 0))))
    crop_width = max(
        1,
        int(
            params.get(
                "crop_width",
                params.get("Crop Width", params.get("cropWidth", params.get("crop_w", 512))),
            )
        ),
    )
    crop_height = max(
        1,
        int(
            params.get(
                "crop_height",
                params.get("Crop Height", params.get("cropHeight", params.get("crop_h", 512))),
            )
        ),
    )

    raw_img = load_cached_image(path_str, assets=params.get("_assets"))

    if raw_img is None:
        # Placeholder pattern when no image file is loaded
        grid = ((np.arange(height)[:, None] // 32) + (np.arange(width)[None, :] // 32)) % 2
        ph = (0.20 + 0.08 * grid).astype(np.float32)
        out = np.stack([ph * 0.9, ph * 1.0, ph * 1.15], axis=-1)
        alpha = np.ones((height, width), dtype=np.float32)
        h_arr = ph
    else:
        if crop_enabled:
            raw_img = raw_img.crop((crop_x, crop_y, crop_x + crop_width, crop_y + crop_height))

        orig_w, orig_h = raw_img.width, raw_img.height

        if fit_mode == "Stretch":
            canvas = raw_img.resize((width, height), Image.Resampling.BILINEAR)
        elif fit_mode == "Fit Aspect":
            scale = min(width / max(1, orig_w), height / max(1, orig_h))
            nw = max(1, int(round(orig_w * scale)))
            nh = max(1, int(round(orig_h * scale)))
            resized = raw_img.resize((nw, nh), Image.Resampling.BILINEAR)
            canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            canvas.paste(resized, ((width - nw) // 2, (height - nh) // 2))
        elif fit_mode == "Fill Crop":
            scale = max(width / max(1, orig_w), height / max(1, orig_h))
            nw = max(1, int(round(orig_w * scale)))
            nh = max(1, int(round(orig_h * scale)))
            resized = raw_img.resize((nw, nh), Image.Resampling.BILINEAR)
            left = max(0, (nw - width) // 2)
            top = max(0, (nh - height) // 2)
            canvas = resized.crop((left, top, left + width, top + height))
        elif fit_mode == "Tile":
            canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            for ty in range(0, height, max(1, orig_h)):
                for tx in range(0, width, max(1, orig_w)):
                    canvas.paste(raw_img, (tx, ty))
        else:
            canvas = raw_img.resize((width, height), Image.Resampling.BILINEAR)

        # Ensure exact canvas dimensions
        if canvas.size != (width, height):
            canvas = canvas.resize((width, height), Image.Resampling.BILINEAR)

        rgba_arr = np.asarray(canvas, dtype=np.float32) / 255.0
        out = rgba_arr[:, :, :3]
        alpha = (
            rgba_arr[:, :, 3]
            if rgba_arr.shape[2] >= 4
            else np.ones((height, width), dtype=np.float32)
        )
        h_arr = 0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]

    if invert:
        out = 1.0 - out
        h_arr = 1.0 - h_arr

    # Apply X/Y offsets and input sockets
    out = apply_xy_offset(out, width, height, params, inputs)
    alpha = apply_xy_offset(alpha, width, height, params, inputs)
    h_arr = apply_xy_offset(h_arr, width, height, params, inputs)

    return {
        "out": out.astype(np.float32),
        "alpha": alpha.astype(np.float32),
        "height": h_arr.astype(np.float32),
    }


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="ReadImage",
        category="Input",
        header_color=(52, 136, 180),
        inputs=(
            PortDef("offset_x", "Offset X", "height"),
            PortDef("offset_y", "Offset Y", "height"),
        ),
        outputs=(
            PortDef("out", "Color", "color"),
            PortDef("alpha", "Alpha", "height"),
            PortDef("height", "Height", "height"),
        ),
        params=(
            ParamDef("path", "Image File", "file_path", ""),
            ParamDef(
                "fit_mode",
                "Fit Mode",
                "choice",
                "Stretch",
                choices=("Stretch", "Fit Aspect", "Fill Crop", "Tile"),
            ),
            ParamDef("crop_enabled", "Crop Enabled", "bool", False),
            ParamDef("crop_x", "Crop X", "int", 0, 0, 4096, 1),
            ParamDef("crop_y", "Crop Y", "int", 0, 0, 4096, 1),
            ParamDef("crop_width", "Crop Width", "int", 512, 1, 4096, 1),
            ParamDef("crop_height", "Crop Height", "int", 512, 1, 4096, 1),
            ParamDef("offset_x", "Offset X", "float", 0.0, -1.0, 1.0, 0.01),
            ParamDef("offset_y", "Offset Y", "float", 0.0, -1.0, 1.0, 0.01),
            ParamDef("invert", "Invert", "bool", False),
        ),
        evaluator=eval_read_image,
        edition="basic",
    )
