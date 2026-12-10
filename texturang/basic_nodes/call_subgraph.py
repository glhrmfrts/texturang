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


def eval_call_subgraph(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Evaluates a reusable Subgraph with the provided Color and Mask inputs
    and outputs the resulting Color and Mask.
    """
    in_col = inputs.get("color")
    in_mask = inputs.get("mask")

    sub_id = str(
        params.get("subgraph_id")
        or params.get("subgraph")
        or params.get("subgraph_name")
        or ""
    ).strip()
    subgraphs_list = params.get("_subgraphs") or []
    call_stack = set(params.get("_call_stack") or ())

    target_sub_dict: Optional[Dict[str, Any]] = None
    if sub_id and isinstance(subgraphs_list, list):
        for sd in subgraphs_list:
            if isinstance(sd, dict) and (
                str(sd.get("id", "")) == sub_id or str(sd.get("name", "")) == sub_id
            ):
                target_sub_dict = sd
                break

    if target_sub_dict is None or str(target_sub_dict.get("id", "")) in call_stack:
        out_col = (
            ensure_color(in_col, width, height)
            if in_col is not None
            else np.zeros((height, width, 3), dtype=np.float32)
        )
        out_mask = (
            ensure_height(in_mask, width, height)
            if in_mask is not None
            else np.ones((height, width), dtype=np.float32)
        )
        return {"color": out_col, "mask": out_mask, "out": out_col}

    caller_col_arr = ensure_color(in_col, width, height) if in_col is not None else None
    caller_mask_arr = ensure_height(in_mask, width, height) if in_mask is not None else None

    return evaluate_subgraph_arrays(
        subgraph_dict=target_sub_dict,
        width=width,
        height=height,
        caller_color=caller_col_arr,
        caller_mask=caller_mask_arr,
        graph_time=float(params.get("_time", 0.0)),
        graph_fps=int(params.get("_fps", 30)),
        palettes=params.get("_palettes"),
        subgraphs_raw=subgraphs_list,
        call_stack=call_stack,
        assets=params.get("_assets"),
    )


SPEC: NodeTypeSpec = NodeTypeSpec(
        type_name="CallSubGraph",
        category="Subgraph",
        header_color=(112, 82, 184),
        inputs=(
            PortDef("color", "Color", "color"),
            PortDef("mask", "Mask", "height"),
        ),
        outputs=(
            PortDef("color", "Color", "color"),
            PortDef("mask", "Mask", "height"),
        ),
        params=(
            ParamDef("subgraph_id", "Subgraph", "subgraph_ref", ""),
        ),
        evaluator=eval_call_subgraph,
        edition="basic",
    )
