from __future__ import annotations

from typing import Any, Dict

import numpy as np

from texturang.model import ParamDef, PortDef
from texturang.nodes import (
    NodeTypeSpec,
    ensure_height,
)


def eval_transform_flip(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Flips an input image or heightmap horizontally (Flip X) and/or vertically (Flip Y).
    Preserves 2D (heightmap/mask) or 3D (RGB/RGBA color) array dimensionality.
    """
    src = inputs.get("in")
    if src is None:
        empty = np.zeros((height, width, 3), dtype=np.float32)
        empty_mask = np.zeros((height, width), dtype=np.float32)
        return {"out": empty, "mask": empty_mask}

    flip_x = bool(
        params.get(
            "flip_x",
            params.get("x", params.get("horizontal", params.get("Flip X", False))),
        )
    )
    flip_y = bool(
        params.get(
            "flip_y",
            params.get("y", params.get("vertical", params.get("Flip Y", False))),
        )
    )

    out = src
    if flip_x:
        out = out[:, ::-1, ...] if out.ndim >= 2 else out[::-1]
    if flip_y:
        out = out[::-1, :, ...] if out.ndim >= 2 else out[::-1]

    out_contig = np.ascontiguousarray(out, dtype=np.float32)
    out_mask = ensure_height(out_contig, width, height)
    return {"out": out_contig, "mask": out_mask}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="TransformFlip",
    category="Modifier",
    header_color=(158, 106, 52),
    inputs=(
        PortDef("in", "Input", "color"),
    ),
    outputs=(
        PortDef("out", "Out", "color"),
        PortDef("mask", "Mask", "height"),
    ),
    params=(
        ParamDef("flip_x", "Flip X", "bool", False),
        ParamDef("flip_y", "Flip Y", "bool", False),
    ),
    evaluator=eval_transform_flip,
    edition="basic",
)
