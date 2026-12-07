from __future__ import annotations
from typing import Dict, Any
import numpy as np
from texturang.nodes import NodeTypeSpec,PortDef,ParamDef,array_to_pil,pil_to_color_array
from PIL import ImageFilter

def eval_find_edges(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]):
  in_rgb = array_to_pil(inputs.get("input", None), width, height)
  blur_radius = float(params.get("blur", 0.0))
  intensity = max(0.01,float(params.get("intensity", 1.0)))

  edges = in_rgb.filter(ImageFilter.FIND_EDGES)
  if blur_radius > 0.0:
    edges_arr = np.array(edges.filter(ImageFilter.GaussianBlur(radius=blur_radius))).astype(np.float32)
  else:
    edges_arr = np.array(edges).astype(np.float32)

  ink_lines = np.clip(edges_arr / intensity, 0.0, 1.0)
  return {"out": ink_lines}

SPEC = NodeTypeSpec(
  type_name='FindEdges',
  category='Modifier',
  header_color=(158, 106, 52),
  inputs=(PortDef("input", "Input", "color"),),
  outputs=(PortDef("out", "Output", "color"),),
  params=(
    ParamDef("blur", "Blur", "float", 0.0, 0.01, 10.0, 0.01),
    ParamDef("intensity", "Intensity", "float", 1.0, 0.01, 100.0, 0.01),
    ),
  evaluator=eval_find_edges,
)