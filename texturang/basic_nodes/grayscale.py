from __future__ import annotations
from typing import Dict, Any
import numpy as np
from texturang.nodes import NodeTypeSpec,PortDef,array_to_pil, pil_to_color_array

def eval_grayscale(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]):
  in_rgb = array_to_pil(inputs.get("rgb", None), width, height)
  grayscale = in_rgb.convert('L')
  return {'out': pil_to_color_array(grayscale), 'height': np.asarray(grayscale, dtype=np.float32) / 255.0}

SPEC = NodeTypeSpec(
  type_name='Grayscale',
  category='Modifier',
  header_color=(158, 106, 52),
  inputs=(PortDef("rgb", "RGB", "color"),),
  outputs=(PortDef("out", "Color", "color"),PortDef("height", "Height", "height"),),
  params=(),
  evaluator=eval_grayscale,
)