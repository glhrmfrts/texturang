from __future__ import annotations
from typing import Dict, Any
import numpy as np
from texturang.nodes import NodeTypeSpec,PortDef,ParamDef,array_to_pil,array_to_pil_unnorm
from PIL import ImageFilter

def eval_slab_stylized(width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]):
  ainput = inputs.get("input", None)
  arr = np.clip(ainput * 255.0, 0, 255)

  if arr is None:
    arr = np.zeros((width,height,3), dtype=np.float32)

  slab = array_to_pil_unnorm(ainput, width, height)

  # Luminance normalization
  lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
  lum_norm = np.clip((lum - 45.0) / 165.0, 0.0, 1.0)

  # Carved letter mask: incisions are darker than local stone neighborhood
  gray = slab.convert("L")
  blurred = gray.filter(ImageFilter.GaussianBlur(radius=int(height * 0.007)))
  diff = np.array(blurred).astype(np.float32) - np.array(gray).astype(np.float32)
  letter_mask = np.clip(diff / 26.0, 0.0, 1.0)

  # Dark ink contour and crease lines
  edges = gray.filter(ImageFilter.FIND_EDGES)
  edges_arr = np.array(edges.filter(ImageFilter.GaussianBlur(radius=1.0))).astype(np.float32)
  ink_lines = np.clip(edges_arr / 40.0, 0.0, 1.0)

  # Anime Hand-Drawn Dark Fantasy palette tones
  c_ink = np.array([20, 22, 34], dtype=np.float32)
  c_slate_dark = np.array([55, 62, 94], dtype=np.float32)
  c_slate_mid = np.array([105, 115, 155], dtype=np.float32)
  c_slate_light = np.array([170, 180, 215], dtype=np.float32)
  c_rubric_deep = np.array([52, 14, 22], dtype=np.float32)
  c_rubric_mid = np.array([142, 42, 56], dtype=np.float32)

  front_stylized = np.zeros_like(arr)
  for ch in range(3):
    low = c_slate_dark[ch] + (c_slate_mid[ch] - c_slate_dark[ch]) * (lum_norm / 0.5)
    high = c_slate_mid[ch] + (c_slate_light[ch] - c_slate_mid[ch]) * ((lum_norm - 0.5) / 0.5)
    stone_ch = np.where(lum_norm < 0.5, low, high)

    rubric_ch = c_rubric_deep[ch] + (c_rubric_mid[ch] - c_rubric_deep[ch]) * lum_norm
    mixed = stone_ch * (1.0 - letter_mask * 0.78) + rubric_ch * (letter_mask * 0.78)

    inked = mixed * (1.0 - ink_lines * 0.65) + c_ink[ch] * (ink_lines * 0.65)
    front_stylized[:, :, ch] = np.clip(inked, 0, 255)

  return {"out": np.clip(front_stylized/255.0, 0.0, 1.0)}

SPEC = NodeTypeSpec(
  type_name='SlabStylized',
  category='Stylized',
  header_color=(64, 148, 112),
  inputs=(PortDef("input", "Input", "color"),),
  outputs=(PortDef("out", "Output", "color"),),
  params=(),
  evaluator=eval_slab_stylized,
)