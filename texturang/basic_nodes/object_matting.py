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


def eval_object_matting(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Performs object matting / background removal on an input image using an ONNX model,
    compositing the foreground over the input BG Color (or parameter BG Color fallback,
    default = black).
    """
    bg_arr = _resolve_matting_bg_array(width, height, params, inputs)

    src_in = None
    for key in ("in", "image", "img", "Image"):
        if key in inputs and inputs[key] is not None:
            src_in = inputs[key]
            break

    if src_in is None:
        empty_mask = np.zeros((height, width), dtype=np.float32)
        return {"out": bg_arr, "mask": empty_mask, "alpha": empty_mask}

    if src_in.ndim == 2:
        src_rgb = ensure_color(_resize_mask_array(src_in, width, height), width, height)
    else:
        src_rgb = _resize_rgb_array(
            np.clip(src_in[:, :, :3], 0.0, 1.0).astype(np.float32), width, height
        )

    model_path = ""
    for key in ("model_path", "path", "onnx_model_path", "onnx_path", "model"):
        val = params.get(key)
        if val:
            model_path = str(val).strip()
            break

    session = load_cached_onnx_session(model_path, assets=params.get("_assets"))
    if session is None:
        if src_in.ndim == 3 and src_in.shape[2] == 4:
            alpha_in = _resize_mask_array(
                np.clip(src_in[:, :, 3], 0.0, 1.0).astype(np.float32), width, height
            )
            out_arr = np.clip(
                src_rgb * alpha_in[:, :, None] + bg_arr * (1.0 - alpha_in[:, :, None]),
                0.0,
                1.0,
            ).astype(np.float32)
            return {"out": out_arr, "mask": alpha_in, "alpha": alpha_in}
        ones_mask = np.ones((height, width), dtype=np.float32)
        return {"out": src_rgb, "mask": ones_mask, "alpha": ones_mask}

    try:
        sess_inputs = session.get_inputs()
        if not sess_inputs:
            ones_mask = np.ones((height, width), dtype=np.float32)
            return {"out": src_rgb, "mask": ones_mask, "alpha": ones_mask}

        inp_meta = sess_inputs[0]
        inp_shape = list(inp_meta.shape) if inp_meta.shape else [1, 3, height, width]
        inp_type = str(getattr(inp_meta, "type", "tensor(float)"))

        layout = "NCHW"
        model_h, model_w, model_c = height, width, 3

        if len(inp_shape) == 4:
            if inp_shape[1] in (1, 3, 4):
                layout = "NCHW"
                model_c = int(inp_shape[1])
                if isinstance(inp_shape[2], int) and inp_shape[2] > 0:
                    model_h = int(inp_shape[2])
                if isinstance(inp_shape[3], int) and inp_shape[3] > 0:
                    model_w = int(inp_shape[3])
            elif inp_shape[3] in (1, 3, 4):
                layout = "NHWC"
                model_c = int(inp_shape[3])
                if isinstance(inp_shape[1], int) and inp_shape[1] > 0:
                    model_h = int(inp_shape[1])
                if isinstance(inp_shape[2], int) and inp_shape[2] > 0:
                    model_w = int(inp_shape[2])
            else:
                if isinstance(inp_shape[2], int) and inp_shape[2] > 0:
                    model_h = int(inp_shape[2])
                if isinstance(inp_shape[3], int) and inp_shape[3] > 0:
                    model_w = int(inp_shape[3])
        elif len(inp_shape) == 3:
            if inp_shape[0] in (1, 3, 4):
                layout = "CHW"
                model_c = int(inp_shape[0])
                if isinstance(inp_shape[1], int) and inp_shape[1] > 0:
                    model_h = int(inp_shape[1])
                if isinstance(inp_shape[2], int) and inp_shape[2] > 0:
                    model_w = int(inp_shape[2])
            else:
                layout = "HWC"
                if inp_shape[2] in (1, 3, 4):
                    model_c = int(inp_shape[2])
                if isinstance(inp_shape[0], int) and inp_shape[0] > 0:
                    model_h = int(inp_shape[0])
                if isinstance(inp_shape[1], int) and inp_shape[1] > 0:
                    model_w = int(inp_shape[1])
        elif len(inp_shape) == 2:
            layout = "HW"
            model_c = 1
            if isinstance(inp_shape[0], int) and inp_shape[0] > 0:
                model_h = int(inp_shape[0])
            if isinstance(inp_shape[1], int) and inp_shape[1] > 0:
                model_w = int(inp_shape[1])

        prep_rgb = _resize_rgb_array(src_rgb, model_w, model_h)
        if model_c == 1:
            hwc_arr = ensure_height(prep_rgb, model_w, model_h)[:, :, None]
        elif model_c == 4:
            alpha_ch = np.ones((model_h, model_w, 1), dtype=np.float32)
            hwc_arr = np.concatenate([prep_rgb, alpha_ch], axis=-1)
        else:
            hwc_arr = prep_rgb

        if layout == "NCHW":
            tensor = np.transpose(hwc_arr, (2, 0, 1))[None, ...]
        elif layout == "NHWC":
            tensor = hwc_arr[None, ...]
        elif layout == "CHW":
            tensor = np.transpose(hwc_arr, (2, 0, 1))
        elif layout == "HWC":
            tensor = hwc_arr
        else:  # HW
            tensor = hwc_arr[:, :, 0]

        if "uint8" in inp_type:
            tensor = np.clip(np.round(tensor * 255.0), 0, 255).astype(np.uint8)
        elif "float16" in inp_type:
            tensor = tensor.astype(np.float16)
        else:
            tensor = tensor.astype(np.float32)

        feed_dict: Dict[str, Any] = {inp_meta.name: tensor}
        for extra_inp in sess_inputs[1:]:
            ex_shape = [
                d if (isinstance(d, int) and d > 0) else 1
                for d in (extra_inp.shape or [1])
            ]
            ex_type = str(getattr(extra_inp, "type", "tensor(float)"))
            ex_dtype = (
                np.uint8
                if "uint8" in ex_type
                else (np.float16 if "float16" in ex_type else np.float32)
            )
            feed_dict[extra_inp.name] = np.zeros(ex_shape, dtype=ex_dtype)

        raw_outputs = session.run(None, feed_dict)
        if not raw_outputs:
            ones_mask = np.ones((height, width), dtype=np.float32)
            return {"out": src_rgb, "mask": ones_mask, "alpha": ones_mask}

        first_raw = np.asarray(raw_outputs[0])
        raw_dtype = first_raw.dtype
        out0 = np.asarray(first_raw, dtype=np.float32)
        if out0.ndim == 4 and out0.shape[0] == 1:
            out0 = out0[0]

        fg_rgb = src_rgb
        alpha_mask: Optional[np.ndarray] = None

        # Check dual-output [fgr, pha] models (e.g. BackgroundMattingV2 / RVM)
        if len(raw_outputs) >= 2:
            second_raw = np.asarray(raw_outputs[1])
            out1 = np.asarray(second_raw, dtype=np.float32)
            if out1.ndim == 4 and out1.shape[0] == 1:
                out1 = out1[0]
            out0_is_rgb = out0.ndim == 3 and (out0.shape[0] == 3 or out0.shape[2] == 3)
            out1_is_mask = out1.ndim == 2 or (
                out1.ndim == 3 and (out1.shape[0] == 1 or out1.shape[2] == 1)
            )
            if out0_is_rgb and out1_is_mask:
                fg_hwc = (
                    np.transpose(out0, (1, 2, 0))
                    if (out0.shape[0] == 3 and out0.shape[2] != 3)
                    else out0
                )
                fg_norm = _normalize_matte_array(fg_hwc, raw_dtype)
                fg_rgb = _resize_rgb_array(fg_norm, width, height)
                m2d = (
                    out1
                    if out1.ndim == 2
                    else (out1[0] if out1.shape[0] == 1 else out1[:, :, 0])
                )
                alpha_mask = _resize_mask_array(
                    _normalize_matte_array(m2d, second_raw.dtype), width, height
                )

        if alpha_mask is None:
            if out0.ndim == 2:
                alpha_mask = _resize_mask_array(
                    _normalize_matte_array(out0, raw_dtype), width, height
                )
            elif out0.ndim == 3:
                if out0.shape[0] == 1:
                    alpha_mask = _resize_mask_array(
                        _normalize_matte_array(out0[0], raw_dtype), width, height
                    )
                elif out0.shape[2] == 1:
                    alpha_mask = _resize_mask_array(
                        _normalize_matte_array(out0[:, :, 0], raw_dtype), width, height
                    )
                elif out0.shape[0] == 2 or out0.shape[2] == 2:
                    two_ch = (
                        out0
                        if out0.shape[0] == 2
                        else np.transpose(out0, (2, 0, 1))
                    )
                    if two_ch.min() < 0.0 or two_ch.max() > 1.0:
                        exp_c = np.exp(two_ch - np.max(two_ch, axis=0, keepdims=True))
                        fg_prob = exp_c[1] / np.maximum(1e-6, np.sum(exp_c, axis=0))
                    else:
                        fg_prob = np.clip(two_ch[1], 0.0, 1.0)
                    alpha_mask = _resize_mask_array(fg_prob.astype(np.float32), width, height)
                elif out0.shape[0] == 4 or out0.shape[2] == 4:
                    rgba = (
                        np.transpose(out0, (1, 2, 0))
                        if (out0.shape[0] == 4 and out0.shape[2] != 4)
                        else out0
                    )
                    rgba_norm = _normalize_matte_array(rgba, raw_dtype)
                    fg_rgb = _resize_rgb_array(rgba_norm[:, :, :3], width, height)
                    alpha_mask = _resize_mask_array(rgba_norm[:, :, 3], width, height)
                elif out0.shape[0] == 3 or out0.shape[2] == 3:
                    rgb_out = (
                        np.transpose(out0, (1, 2, 0))
                        if (out0.shape[0] == 3 and out0.shape[2] != 3)
                        else out0
                    )
                    rgb_norm = _normalize_matte_array(rgb_out, raw_dtype)
                    # Check if all 3 channels are a replicated grayscale matte
                    if np.allclose(rgb_norm[:, :, 0], rgb_norm[:, :, 1], atol=1e-4) and np.allclose(
                        rgb_norm[:, :, 1], rgb_norm[:, :, 2], atol=1e-4
                    ):
                        alpha_mask = _resize_mask_array(rgb_norm[:, :, 0], width, height)
                    else:
                        fg_rgb = _resize_rgb_array(rgb_norm, width, height)
                        fg_Mask = np.any(fg_rgb > 1e-4, axis=-1).astype(np.float32)
                        alpha_mask = fg_Mask
                else:
                    alpha_mask = _resize_mask_array(
                        _normalize_matte_array(out0[0], raw_dtype), width, height
                    )
            else:
                squeezed = np.squeeze(out0)
                if squeezed.ndim >= 2:
                    m2d = squeezed if squeezed.ndim == 2 else squeezed[0]
                    alpha_mask = _resize_mask_array(
                        _normalize_matte_array(m2d, raw_dtype), width, height
                    )
                else:
                    alpha_mask = np.ones((height, width), dtype=np.float32)

        alpha_3d = alpha_mask[:, :, None]
        composited = np.clip(fg_rgb * alpha_3d + bg_arr * (1.0 - alpha_3d), 0.0, 1.0).astype(
            np.float32
        )
        return {"out": composited, "mask": alpha_mask, "alpha": alpha_mask}
    except Exception:
        ones_mask = np.ones((height, width), dtype=np.float32)
        return {"out": src_rgb, "mask": ones_mask, "alpha": ones_mask}


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="ObjectMatting",
        category="Modifier",
        header_color=(158, 106, 52),
        inputs=(
            PortDef("in", "Image", "color"),
            PortDef("bg_color", "BG Color", "color"),
        ),
        outputs=(
            PortDef("out", "Out", "color"),
            PortDef("mask", "Mask", "height"),
        ),
        params=(
            ParamDef("model_path", "ONNX Model", "file_path", ""),
            ParamDef("bg_color", "BG Color", "color", (0, 0, 0)),
        ),
        evaluator=eval_object_matting,
        edition="basic",
    )
