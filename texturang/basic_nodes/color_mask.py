from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
from scipy import ndimage

from texturang.basic_nodes._common import _resize_mask_array, _resize_rgb_array
from texturang.model import ParamDef, PortDef, hex_to_rgb
from texturang.nodes import (
    NodeTypeSpec,
    ensure_color,
    ensure_height,
)


def _resolve_target_color(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> np.ndarray:
    """
    Resolves the target color as a float32 [0, 1] array of shape (1, 1, 3) or (height, width, 3).
    Checks the 'target_color' input port first, falling back to the 'target_color' parameter.
    """
    in_col = None
    for key in (
        "target_color",
        "targetColor",
        "TargetColor",
        "key_color",
        "KeyColor",
        "Target Color",
        "color",
    ):
        if key in inputs and inputs[key] is not None:
            in_col = inputs[key]
            break

    if in_col is not None:
        arr = np.asarray(in_col, dtype=np.float32)
        if arr.ndim == 1 and arr.shape[0] >= 3:
            c = arr[:3].copy()
            if c.max() > 1.0:
                c = c / 255.0
            return np.clip(c, 0.0, 1.0).reshape(1, 1, 3).astype(np.float32)
        if arr.ndim == 2:
            resized_m = _resize_mask_array(arr, width, height)
            return ensure_color(resized_m, width, height)
        if arr.ndim >= 3 and arr.shape[2] >= 3:
            rgb = np.clip(arr[:, :, :3], 0.0, 1.0).astype(np.float32)
            return _resize_rgb_array(rgb, width, height)

    raw_col: Any = (255, 255, 255)
    for key in (
        "target_color",
        "color",
        "Color",
        "Target Color",
        "targetColor",
        "TargetColor",
        "key_color",
        "KeyColor",
    ):
        if key in params and params[key] is not None:
            raw_col = params[key]
            break

    if isinstance(raw_col, str):
        try:
            r, g, b = hex_to_rgb(raw_col)
            rgb_norm = (r / 255.0, g / 255.0, b / 255.0)
        except ValueError:
            rgb_norm = (1.0, 1.0, 1.0)
    elif isinstance(raw_col, (list, tuple, np.ndarray)) and len(raw_col) >= 3:
        r_raw, g_raw, b_raw = raw_col[0], raw_col[1], raw_col[2]
        r_v, g_v, b_v = float(r_raw), float(g_raw), float(b_raw)
        if (
            all(isinstance(x, (float, np.floating)) for x in (r_raw, g_raw, b_raw))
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
        rgb_norm = (1.0, 1.0, 1.0)

    return np.array(rgb_norm, dtype=np.float32).reshape(1, 1, 3)


def _resolve_threshold(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> float | np.ndarray:
    """Resolves the similarity threshold in [0.0, 1.0] from input port or parameter."""
    in_thresh = inputs.get("threshold", inputs.get("Threshold"))
    if in_thresh is not None:
        arr_t = np.asarray(in_thresh, dtype=np.float32)
        if arr_t.ndim == 0 or arr_t.size == 1:
            return max(0.0, min(1.0, float(arr_t.flat[0])))
        if arr_t.ndim == 3:
            arr_t = ensure_height(arr_t, width, height)
        if arr_t.shape != (height, width):
            if arr_t.ndim == 2 and arr_t.shape[0] > 0 and arr_t.shape[1] > 0:
                zy = float(height) / float(arr_t.shape[0])
                zx = float(width) / float(arr_t.shape[1])
                arr_t = ndimage.zoom(arr_t, (zy, zx), order=1).astype(np.float32)
                arr_t = arr_t[:height, :width]
            else:
                arr_t = np.broadcast_to(arr_t, (height, width)).astype(np.float32)
        return np.clip(arr_t, 0.0, 1.0).astype(np.float32)

    raw_thresh = params.get(
        "threshold",
        params.get(
            "Threshold",
            params.get(
                "tolerance",
                params.get("Tolerance", params.get("similarity", params.get("Similarity", 0.15))),
            ),
        ),
    )
    return max(0.0, min(1.0, float(raw_thresh)))


def eval_color_mask(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Outputs a 2D mask (height, width) in [0, 1] representing a selection-by-color
    of the input image using a similarity threshold and optional soft feathering.
    """
    src = inputs.get("in")
    if src is None:
        empty = np.zeros((height, width), dtype=np.float32)
        return {"out": empty, "mask": empty}

    src_arr = np.asarray(src, dtype=np.float32)
    if src_arr.ndim == 2:
        src_rgb = ensure_color(_resize_mask_array(src_arr, width, height), width, height)
    elif src_arr.ndim >= 3 and src_arr.shape[2] >= 3:
        src_rgb = _resize_rgb_array(
            np.clip(src_arr[:, :, :3], 0.0, 1.0).astype(np.float32), width, height
        )
    else:
        src_rgb = ensure_color(src_arr, width, height)

    target_rgb = _resolve_target_color(width, height, params, inputs)
    threshold = _resolve_threshold(width, height, params, inputs)

    raw_softness = params.get(
        "softness",
        params.get(
            "Softness",
            params.get(
                "feather",
                params.get("Feather", params.get("falloff", params.get("fuzziness", 0.0))),
            ),
        ),
    )
    softness = max(0.0, min(1.0, float(raw_softness)))
    metric = str(params.get("metric", params.get("Metric", "Euclidean"))).strip().lower()
    invert = bool(params.get("invert", params.get("Invert", False)))

    diff = src_rgb - target_rgb
    if metric in ("max channel", "max_channel", "max", "chebyshev", "linf"):
        dist = np.max(np.abs(diff), axis=-1)
    elif metric in ("manhattan", "l1", "cityblock", "sum"):
        dist = np.mean(np.abs(diff), axis=-1)
    elif metric in ("perceptual", "redmean", "weighted"):
        r_mean = 0.5 * (src_rgb[:, :, 0] + target_rgb[:, :, 0])
        d2 = (
            (2.0 + r_mean) * (diff[:, :, 0] * diff[:, :, 0])
            + 4.0 * (diff[:, :, 1] * diff[:, :, 1])
            + (3.0 - r_mean) * (diff[:, :, 2] * diff[:, :, 2])
        )
        dist = np.sqrt(np.maximum(0.0, d2)) / 3.0
    else:
        # Default: Normalized Euclidean distance in RGB space [0, 1]
        dist = np.sqrt(np.sum(diff * diff, axis=-1)) / math.sqrt(3.0)

    if softness <= 1e-6:
        mask = (dist <= threshold + 1e-6).astype(np.float32)
    else:
        t = np.clip((dist - threshold) / softness, 0.0, 1.0)
        mask = (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)

    if invert:
        mask = 1.0 - mask

    mask = np.clip(mask, 0.0, 1.0).astype(np.float32)
    return {"out": mask, "mask": mask}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="ColorMask",
    category="Color",
    header_color=(142, 72, 168),
    inputs=(
        PortDef("in", "Input", "color"),
        PortDef("target_color", "Target Color", "color"),
        PortDef("threshold", "Threshold", "height"),
    ),
    outputs=(
        PortDef("out", "Mask", "height"),
    ),
    params=(
        ParamDef("target_color", "Target Color", "color", (255, 255, 255)),
        ParamDef("threshold", "Threshold", "float", 0.15, 0.0, 1.0, 0.01),
        ParamDef("softness", "Softness", "float", 0.0, 0.0, 1.0, 0.01),
        ParamDef(
            "metric",
            "Metric",
            "choice",
            "Euclidean",
            choices=("Euclidean", "Max Channel", "Perceptual", "Manhattan"),
        ),
        ParamDef("invert", "Invert", "bool", False),
    ),
    evaluator=eval_color_mask,
    edition="basic",
)
