from __future__ import annotations
from typing import Dict, Any
import numpy as np
from texturang.nodes import NodeTypeSpec,PortDef,ParamDef,array_to_pil,pil_to_color_array
from PIL import ImageFilter

def eval_gaussian_blur(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]):
  in_rgb = array_to_pil(inputs.get("input", None), width, height)
  radius_x = float(params.get("radius_x", 2))
  radius_y = float(params.get("radius_y", 2))
  blur = in_rgb.filter(ImageFilter.GaussianBlur(radius=(radius_x, radius_y)))
  return {'out': pil_to_color_array(blur)}

SPEC = NodeTypeSpec(
  type_name='GaussianBlur',
  category='Modifier',
  header_color=(158, 106, 52),
  inputs=(PortDef("input", "Input", "color"),),
  outputs=(PortDef("out", "Output", "color"),),
  params=(ParamDef("radius_x", "Radius X", "float", 2, 0, 50, 0.1),
          ParamDef("radius_y", "Radius Y", "float", 2, 0, 50, 0.1)),
  evaluator=eval_gaussian_blur,
)