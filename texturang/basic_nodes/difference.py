from __future__ import annotations
from typing import Dict, Any
import numpy as np
from texturang.nodes import NodeTypeSpec,PortDef,ParamDef,array_to_pil,pil_to_color_array

def eval_difference(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]):
  a = inputs.get("a", None)
  b = inputs.get("b", None)
  if (a is not None) and (b is not None):
    scale = max(0.01, float(params.get("scale", 1.0)))
    diff = np.clip((a - b) / scale, 0.0, 1.0)
  else:
    diff = np.full((width, height), 0.0, dtype=np.float32)
  return {'out': diff}

SPEC = NodeTypeSpec(
  type_name='Difference',
  category='Modifier',
  header_color=(158, 106, 52),
  inputs=(PortDef("a", "A", "height"),PortDef("b", "B", "height"),),
  outputs=(PortDef("out", "Output", "height"),),
  params=(ParamDef("scale", "Scale", "float", 1.0, 0.01, 100.0, 0.01),),
  evaluator=eval_difference,
)