from __future__ import annotations
from typing import Dict, Any
import numpy as np
from texturang.nodes import NodeTypeSpec,PortDef,ParamDef,array_to_pil,pil_to_color_array

def eval_luminance(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]):
  arr = inputs.get("input", None)
  if arr is not None:
    lum = 0.299 * arr[:,:,0] + 0.587 * arr[:,:,1] + 0.114 * arr[:,:,2]
    lum_norm = np.clip((lum - 50.0) / 160.0, 0.0, 1.0)
  else:
    lum_norm = np.full((width,height), 1.0, dtype=np.float32)
  return {"out": lum_norm, "height": lum_norm}

SPEC = NodeTypeSpec(
  type_name='Luminance',
  category='Modifier',
  header_color=(158, 106, 52),
  inputs=(PortDef("input", "Input", "color"),),
  outputs=(PortDef("out", "Output", "color"),PortDef("height", "Height", "height"),),
  params=(),
  evaluator=eval_luminance,
)