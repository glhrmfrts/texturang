from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
from scipy import ndimage

from texturang.model import ParamDef, PortDef
from texturang.nodes import (
    NodeTypeSpec,
    ensure_height,
)


def eval_transform_rotate(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Rotates an input image or heightmap around its center by Angle (in degrees).
    Supports both the 'angle' parameter and the 'angle' input port (scalar or 2D field).
    """
    src = inputs.get("in")
    if src is None:
        empty = np.zeros((height, width, 3), dtype=np.float32)
        empty_mask = np.zeros((height, width), dtype=np.float32)
        return {"out": empty, "mask": empty_mask}

    base_angle = float(
        params.get(
            "angle",
            params.get("degrees", params.get("rotation", params.get("Angle", 0.0))),
        )
    )
    in_angle = inputs.get("angle", inputs.get("Angle"))

    # Check if angle is uniform across the image or spatially varying
    uniform_angle: float | None = base_angle
    angle_field: np.ndarray | None = None

    if in_angle is not None:
        arr_a = np.asarray(in_angle, dtype=np.float32)
        if arr_a.ndim == 0 or arr_a.size == 1:
            uniform_angle = base_angle + float(arr_a.flat[0])
        else:
            if arr_a.ndim == 3:
                arr_a = ensure_height(arr_a, width, height)
            elif arr_a.shape != (height, width):
                arr_a = np.broadcast_to(arr_a, (height, width)).astype(np.float32)
            min_a = float(arr_a.min())
            max_a = float(arr_a.max())
            if abs(max_a - min_a) < 1e-5:
                uniform_angle = base_angle + min_a
            else:
                uniform_angle = None
                angle_field = base_angle + arr_a

    # Fast exact path for 0 / 90 / 180 / 270 degree uniform rotations on square textures
    if uniform_angle is not None:
        mod_a = uniform_angle % 360.0
        if abs(mod_a) < 1e-5 or abs(mod_a - 360.0) < 1e-5:
            out_contig = np.ascontiguousarray(src, dtype=np.float32)
            return {"out": out_contig, "mask": ensure_height(out_contig, width, height)}
        if width == height:
            if abs(mod_a - 90.0) < 1e-5:
                out_contig = np.ascontiguousarray(np.rot90(src, k=-1, axes=(0, 1)), dtype=np.float32)
                return {"out": out_contig, "mask": ensure_height(out_contig, width, height)}
            if abs(mod_a - 180.0) < 1e-5:
                out_contig = np.ascontiguousarray(np.rot90(src, k=2, axes=(0, 1)), dtype=np.float32)
                return {"out": out_contig, "mask": ensure_height(out_contig, width, height)}
            if abs(mod_a - 270.0) < 1e-5:
                out_contig = np.ascontiguousarray(np.rot90(src, k=1, axes=(0, 1)), dtype=np.float32)
                return {"out": out_contig, "mask": ensure_height(out_contig, width, height)}

    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = xx - cx
    dy = yy - cy

    if uniform_angle is not None:
        rad = math.radians(uniform_angle)
        cos_a = float(math.cos(rad))
        sin_a = float(math.sin(rad))
        sx = cx + dx * cos_a + dy * sin_a
        sy = cy - dx * sin_a + dy * cos_a
    else:
        assert angle_field is not None
        rad_field = np.deg2rad(angle_field)
        cos_f = np.cos(rad_field)
        sin_f = np.sin(rad_field)
        sx = cx + dx * cos_f + dy * sin_f
        sy = cy - dx * sin_f + dy * cos_f

    if src.ndim == 2:
        rotated = ndimage.map_coordinates(src, [sy, sx], order=1, mode="constant", cval=0.0)
        out_arr = np.clip(rotated, 0.0, 1.0).astype(np.float32)
        return {"out": out_arr, "mask": out_arr}
    else:
        channels = [
            ndimage.map_coordinates(src[:, :, ch], [sy, sx], order=1, mode="constant", cval=0.0)
            for ch in range(src.shape[2])
        ]
        out_col = np.clip(np.stack(channels, axis=-1), 0.0, 1.0).astype(np.float32)
        out_mask = ensure_height(out_col, width, height)
        return {"out": out_col, "mask": out_mask}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="TransformRotate",
    category="Modifier",
    header_color=(158, 106, 52),
    inputs=(
        PortDef("in", "Input", "color"),
        PortDef("angle", "Angle", "height"),
    ),
    outputs=(
        PortDef("out", "Out", "color"),
        PortDef("mask", "Mask", "height"),
    ),
    params=(
        ParamDef("angle", "Angle", "float", 0.0, -360.0, 360.0, 1.0),
    ),
    evaluator=eval_transform_rotate,
    edition="basic",
)
