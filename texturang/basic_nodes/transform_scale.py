from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy import ndimage

from texturang.model import ParamDef, PortDef
from texturang.nodes import (
    NodeTypeSpec,
    ensure_height,
)


def _map_edge_mode(raw_mode: Any) -> str:
    mode = str(raw_mode or "Constant").strip().lower()
    if mode in ("tile", "wrap", "repeat", "periodic"):
        return "grid-wrap"
    if mode in ("clamp", "nearest", "edge", "extend"):
        return "nearest"
    if mode in ("mirror", "reflect", "symmetric"):
        return "reflect"
    return "grid-constant"


def _map_interpolation_order(raw_interp: Any) -> int:
    interp = str(raw_interp or "Bilinear").strip().lower()
    if interp in ("nearest", "point", "box", "0"):
        return 0
    if interp in ("bicubic", "cubic", "3"):
        return 3
    return 1


def eval_transform_scale(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Scales or zooms an input image or heightmap around (Center X, Center Y)
    while always outputting at the graph's (width, height) resolution.

    - scale > 1.0 zooms in (enlarges features).
    - scale < 1.0 zooms out (shrinks features; outer region follows Edge Mode).
    - Supports both scalar/2D 'scale' input port (multiplicative) and uniform/anisotropic parameters.
    """
    src = inputs.get("in")
    if src is None:
        empty = np.zeros((height, width, 3), dtype=np.float32)
        empty_mask = np.zeros((height, width), dtype=np.float32)
        return {"out": empty, "mask": empty_mask}

    src_arr = np.asarray(src, dtype=np.float32)
    if src_arr.ndim < 2:
        val = float(src_arr.flat[0]) if src_arr.size > 0 else 0.0
        out_2d = np.full((height, width), np.clip(val, 0.0, 1.0), dtype=np.float32)
        return {"out": out_2d, "mask": out_2d}

    base_scale = max(
        1e-4,
        float(
            params.get(
                "scale",
                params.get("Scale", params.get("zoom", params.get("Zoom", 1.0))),
            )
        ),
    )
    scale_x_param = max(
        1e-4,
        float(
            params.get(
                "scale_x",
                params.get(
                    "Scale X",
                    params.get("scaleX", params.get("ScaleX", params.get("zoom_x", params.get("sx", 1.0)))),
                ),
            )
        ),
    )
    scale_y_param = max(
        1e-4,
        float(
            params.get(
                "scale_y",
                params.get(
                    "Scale Y",
                    params.get("scaleY", params.get("ScaleY", params.get("zoom_y", params.get("sy", 1.0)))),
                ),
            )
        ),
    )
    center_x = float(
        params.get(
            "center_x",
            params.get(
                "Center X",
                params.get("centerX", params.get("CenterX", params.get("pivot_x", params.get("cx", 0.5)))),
            ),
        )
    )
    center_y = float(
        params.get(
            "center_y",
            params.get(
                "Center Y",
                params.get("centerY", params.get("CenterY", params.get("pivot_y", params.get("cy", 0.5)))),
            ),
        )
    )
    edge_mode = _map_edge_mode(
        params.get(
            "edge_mode",
            params.get(
                "Edge Mode",
                params.get(
                    "edgeMode",
                    params.get("wrap_mode", params.get("wrap", params.get("mode", "Constant"))),
                ),
            ),
        )
    )
    interp_order = _map_interpolation_order(
        params.get(
            "interpolation",
            params.get(
                "Interpolation",
                params.get("filter", params.get("resample", params.get("sampling", "Bilinear"))),
            ),
        )
    )

    in_scale = inputs.get("scale", inputs.get("Scale"))

    uniform_sx: float | None = base_scale * scale_x_param
    uniform_sy: float | None = base_scale * scale_y_param
    scale_field: np.ndarray | None = None

    if in_scale is not None:
        arr_s = np.asarray(in_scale, dtype=np.float32)
        if arr_s.ndim == 0 or arr_s.size == 1:
            s_val = max(1e-4, float(arr_s.flat[0]))
            uniform_sx = max(1e-4, base_scale * scale_x_param * s_val)
            uniform_sy = max(1e-4, base_scale * scale_y_param * s_val)
        else:
            if arr_s.ndim == 3:
                arr_s = ensure_height(arr_s, width, height)
            if arr_s.shape != (height, width):
                if arr_s.ndim == 2 and arr_s.shape[0] > 0 and arr_s.shape[1] > 0:
                    zy = float(height) / float(arr_s.shape[0])
                    zx = float(width) / float(arr_s.shape[1])
                    arr_s = ndimage.zoom(arr_s, (zy, zx), order=1).astype(np.float32)
                    arr_s = arr_s[:height, :width]
                else:
                    arr_s = np.broadcast_to(arr_s, (height, width)).astype(np.float32)
            min_s = float(arr_s.min())
            max_s = float(arr_s.max())
            if abs(max_s - min_s) < 1e-5:
                s_val = max(1e-4, min_s)
                uniform_sx = max(1e-4, base_scale * scale_x_param * s_val)
                uniform_sy = max(1e-4, base_scale * scale_y_param * s_val)
            else:
                uniform_sx = None
                uniform_sy = None
                scale_field = np.maximum(1e-4, arr_s)

    src_h, src_w = src_arr.shape[0], src_arr.shape[1]

    # Fast exact identity path
    if (
        uniform_sx is not None
        and uniform_sy is not None
        and abs(uniform_sx - 1.0) < 1e-5
        and abs(uniform_sy - 1.0) < 1e-5
        and src_h == height
        and src_w == width
    ):
        out_contig = np.ascontiguousarray(np.clip(src_arr, 0.0, 1.0), dtype=np.float32)
        if out_contig.ndim == 2:
            return {"out": out_contig, "mask": out_contig}
        return {"out": out_contig, "mask": ensure_height(out_contig, width, height)}

    # Pixel-center normalized UV coordinates in [0, 1)
    u = (np.arange(width, dtype=np.float32) + 0.5) / float(max(1, width))
    v = (np.arange(height, dtype=np.float32) + 0.5) / float(max(1, height))
    du = (u - center_x)[None, :]
    dv = (v - center_y)[:, None]

    if uniform_sx is not None and uniform_sy is not None:
        su = center_x + du / float(uniform_sx)
        sv = center_y + dv / float(uniform_sy)
        # Broadcast to (height, width)
        sx = np.broadcast_to(su * float(src_w) - 0.5, (height, width))
        sy = np.broadcast_to(sv * float(src_h) - 0.5, (height, width))
    else:
        assert scale_field is not None
        eff_sx = np.maximum(1e-4, (base_scale * scale_x_param) * scale_field)
        eff_sy = np.maximum(1e-4, (base_scale * scale_y_param) * scale_field)
        su = center_x + du / eff_sx
        sv = center_y + dv / eff_sy
        sx = su * float(src_w) - 0.5
        sy = sv * float(src_h) - 0.5

    if src_arr.ndim == 2:
        scaled = ndimage.map_coordinates(
            src_arr, [sy, sx], order=interp_order, mode=edge_mode, cval=0.0
        )
        out_arr = np.clip(scaled, 0.0, 1.0).astype(np.float32)
        return {"out": out_arr, "mask": out_arr}

    channels = [
        ndimage.map_coordinates(
            src_arr[:, :, ch], [sy, sx], order=interp_order, mode=edge_mode, cval=0.0
        )
        for ch in range(src_arr.shape[2])
    ]
    out_col = np.clip(np.stack(channels, axis=-1), 0.0, 1.0).astype(np.float32)
    out_mask = ensure_height(out_col, width, height)
    return {"out": out_col, "mask": out_mask}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="TransformScale",
    category="Modifier",
    header_color=(158, 106, 52),
    inputs=(
        PortDef("in", "Input", "color"),
        PortDef("scale", "Scale", "height"),
    ),
    outputs=(
        PortDef("out", "Out", "color"),
        PortDef("mask", "Mask", "height"),
    ),
    params=(
        ParamDef("scale", "Scale", "float", 1.0, 0.01, 16.0, 0.05),
        ParamDef("scale_x", "Scale X", "float", 1.0, 0.01, 16.0, 0.05),
        ParamDef("scale_y", "Scale Y", "float", 1.0, 0.01, 16.0, 0.05),
        ParamDef("center_x", "Center X", "float", 0.5, 0.0, 1.0, 0.01),
        ParamDef("center_y", "Center Y", "float", 0.5, 0.0, 1.0, 0.01),
        ParamDef(
            "edge_mode",
            "Edge Mode",
            "choice",
            "Constant",
            choices=("Constant", "Tile", "Clamp", "Mirror"),
        ),
        ParamDef(
            "interpolation",
            "Interpolation",
            "choice",
            "Bilinear",
            choices=("Bilinear", "Nearest", "Bicubic"),
        ),
    ),
    evaluator=eval_transform_scale,
    edition="basic",
)
