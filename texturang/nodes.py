from __future__ import annotations

import copy
import importlib
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

from texturang.model import (
    Connection,
    Node,
    PaletteColor,
    ParamDef,
    PortDef,
    Project,
    ProjectAsset,
    ProjectPalette,
    RGB,
    TextureGraph,
)


# ---------------------------------------------------------------------------
# Procedural Math & Image Primitives (NumPy + SciPy + Pillow)
# ---------------------------------------------------------------------------

def ensure_height(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Converts any node output (H,W) or (H,W,3) float32 [0,1] into (H,W) float32 [0,1]."""
    if arr is None:
        return np.zeros((height, width), dtype=np.float32)
    if arr.ndim == 3:
        # Luminance conversion
        return np.clip(
            0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2],
            0.0,
            1.0,
        ).astype(np.float32)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def ensure_color(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Converts any node output (H,W) or (H,W,3) float32 [0,1] into (H,W,3) float32 [0,1]."""
    if arr is None:
        return np.zeros((height, width, 3), dtype=np.float32)
    if arr.ndim == 2:
        c = np.clip(arr, 0.0, 1.0).astype(np.float32)
        return np.stack([c, c, c], axis=-1)
    return np.clip(arr[:, :, :3], 0.0, 1.0).astype(np.float32)


def array_to_pil(arr: np.ndarray, width: int, height: int) -> Image.Image:
    """Converts a node output array to a Pillow RGB or RGBA Image."""
    if arr is None:
        return Image.new("RGB", (width, height), (0, 0, 0))
    if arr.ndim == 3 and arr.shape[2] == 4:
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(u8, mode="RGBA")
    col = ensure_color(arr, width, height)
    u8 = np.clip(np.round(col * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def array_to_pil_unnorm(arr: np.ndarray, width: int, height: int) -> Image.Image:
    """Converts a node output array to a Pillow RGB or RGBA Image."""
    if arr is None:
        return Image.new("RGB", (width, height), (0, 0, 0))
    if arr.ndim == 3 and arr.shape[2] == 4:
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(u8, mode="RGBA")
    col = ensure_color(arr, width, height)
    u8 = np.clip(np.round(col * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def pil_to_color_array(img: Image.Image) -> np.ndarray:
    """Converts a Pillow Image to (H, W, 3) float32 [0, 1]."""
    rgb = img.convert("RGB")
    return np.asarray(rgb, dtype=np.float32) / 255.0


def periodic_grid_noise(width: int, height: int, freq_x: int, freq_y: int, seed: int) -> np.ndarray:
    """
    Generates 100% seamlessly tileable smooth 2D noise on [0, 1] with exact
    periods (width, height) using vectorized quintic-interpolated lattice values.
    """
    freq_x = max(1, int(freq_x))
    freq_y = max(1, int(freq_y))
    rng = np.random.default_rng(int(seed))
    lattice = rng.random((freq_y, freq_x), dtype=np.float32)

    y = np.arange(height, dtype=np.float32) * (freq_y / float(height))
    x = np.arange(width, dtype=np.float32) * (freq_x / float(width))

    yi0 = np.floor(y).astype(np.int32) % freq_y
    xi0 = np.floor(x).astype(np.int32) % freq_x
    yi1 = (yi0 + 1) % freq_y
    xi1 = (xi0 + 1) % freq_x

    fy = y - np.floor(y)
    fx = x - np.floor(x)

    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)

    v00 = lattice[yi0[:, None], xi0[None, :]]
    v10 = lattice[yi0[:, None], xi1[None, :]]
    v01 = lattice[yi1[:, None], xi0[None, :]]
    v11 = lattice[yi1[:, None], xi1[None, :]]

    top = v00 + ux[None, :] * (v10 - v00)
    bot = v01 + ux[None, :] * (v11 - v01)
    return top + uy[:, None] * (bot - top)


def periodic_fbm(
    width: int,
    height: int,
    base_freq: int = 4,
    octaves: int = 5,
    persistence: float = 0.5,
    seed: int = 42,
    ridge: bool = False,
) -> np.ndarray:
    """Multi-octave strictly periodic fractal Brownian motion in [0, 1]."""
    base_freq = max(1, int(base_freq))
    octaves = max(1, min(8, int(octaves)))
    total = np.zeros((height, width), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    for i in range(octaves):
        freq = base_freq * (2 ** i)
        n = periodic_grid_noise(width, height, freq, freq, int(seed) + i * 137)
        if ridge:
            n = 1.0 - np.abs(n * 2.0 - 1.0)
            n = n * n
        total += n * amp
        amp_sum += amp
        amp *= float(persistence)
    if amp_sum > 0:
        total /= amp_sum
    mn, mx = float(total.min()), float(total.max())
    if mx > mn:
        total = (total - mn) / (mx - mn)
    return total


def periodic_worley(
    width: int,
    height: int,
    cells_x: int,
    cells_y: int,
    jitter: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes toroidal Voronoi / Worley distances (d1, d2, edge_dist, cell_tone)
    normalized to [0, 1] using fast 3x3 toroidal grid neighborhood lookup.
    """
    cells_x = max(2, min(32, int(cells_x)))
    cells_y = max(2, min(32, int(cells_y)))
    rng = np.random.default_rng(int(seed))

    jit = float(jitter) * 0.45
    off_x = 0.5 + rng.uniform(-jit, jit, size=(cells_y, cells_x)).astype(np.float32)
    off_y = 0.5 + rng.uniform(-jit, jit, size=(cells_y, cells_x)).astype(np.float32)
    tones = rng.uniform(0.05, 0.95, size=(cells_y, cells_x)).astype(np.float32)

    y = np.arange(height, dtype=np.float32) * (cells_y / float(height))
    x = np.arange(width, dtype=np.float32) * (cells_x / float(width))
    gy = np.floor(y).astype(np.int32)
    gx = np.floor(x).astype(np.int32)
    fy = (y - gy)[:, None]
    fx = (x - gx)[None, :]

    aspect_x = float(width) / cells_x
    aspect_y = float(height) / cells_y

    d1 = np.full((height, width), 1e9, dtype=np.float32)
    d2 = np.full((height, width), 1e9, dtype=np.float32)
    best_tone = np.zeros((height, width), dtype=np.float32)

    for oy in (-1, 0, 1):
        ny_idx = (gy + oy) % cells_y
        for ox in (-1, 0, 1):
            nx_idx = (gx + ox) % cells_x
            px = ox + off_x[ny_idx[:, None], nx_idx[None, :]]
            py = oy + off_y[ny_idx[:, None], nx_idx[None, :]]
            ct = tones[ny_idx[:, None], nx_idx[None, :]]

            dx = (px - fx) * aspect_x
            dy = (py - fy) * aspect_y
            dist = np.sqrt(dx * dx + dy * dy)

            closer = dist < d1
            d2 = np.where(closer, d1, np.minimum(d2, dist))
            d1 = np.where(closer, dist, d1)
            best_tone = np.where(closer, ct, best_tone)

    max_d = max(1e-5, math.hypot(aspect_x, aspect_y) * 0.75)
    d1_norm = np.clip(d1 / max_d, 0.0, 1.0)
    d2_norm = np.clip(d2 / max_d, 0.0, 1.0)
    edge = np.clip((d2 - d1) / (max_d * 0.65), 0.0, 1.0)
    return d1_norm, d2_norm, edge, best_tone


def apply_xy_offset(
    arr: np.ndarray,
    width: int,
    height: int,
    params: Dict[str, Any],
    inputs: Dict[str, np.ndarray],
) -> np.ndarray:
    """
    Applies normalized X Offset and Y Offset parameters (`offset_x`, `offset_y`)
    plus optional 2D input socket fields (`inputs['offset_x']`, `inputs['offset_y']`)
    with seamless periodic wrapping.
    """
    ox_param = float(params.get("offset_x", 0.0))
    oy_param = float(params.get("offset_y", 0.0))
    in_ox = inputs.get("offset_x")
    in_oy = inputs.get("offset_y")

    if abs(ox_param) < 1e-6 and abs(oy_param) < 1e-6 and in_ox is None and in_oy is None:
        return arr

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    shift_x: Any = ox_param * width
    shift_y: Any = oy_param * height
    if in_ox is not None:
        ox_field = (
            np.clip(in_ox, -1.0, 1.0).astype(np.float32)
            if in_ox.ndim == 2
            else ensure_height(in_ox, width, height)
        )
        shift_x = shift_x + ox_field * width
    if in_oy is not None:
        oy_field = (
            np.clip(in_oy, -1.0, 1.0).astype(np.float32)
            if in_oy.ndim == 2
            else ensure_height(in_oy, width, height)
        )
        shift_y = shift_y + oy_field * height

    wx = np.mod(xx - shift_x, float(width))
    wy = np.mod(yy - shift_y, float(height))

    if arr.ndim == 2:
        shifted = ndimage.map_coordinates(arr, [wy, wx], order=1, mode="wrap")
        return np.clip(shifted, 0.0, 1.0).astype(np.float32)
    channels = [
        ndimage.map_coordinates(arr[:, :, ch], [wy, wx], order=1, mode="wrap")
        for ch in range(arr.shape[2])
    ]
    return np.clip(np.stack(channels, axis=-1), 0.0, 1.0).astype(np.float32)


def resolve_palette_color_params(
    params: Dict[str, Any], palettes: List[ProjectPalette]
) -> RGB:
    """
    Resolves a PaletteColor node's parameters against a list of ProjectPalettes.
    Falls back to params['color'] if the palette or color is not found.
    """
    fallback_raw = params.get("color", (220, 133, 31))
    if isinstance(fallback_raw, (list, tuple)) and len(fallback_raw) == 3:
        fallback: RGB = (int(fallback_raw[0]), int(fallback_raw[1]), int(fallback_raw[2]))
    else:
        fallback = (220, 133, 31)

    if not palettes:
        return fallback

    pal_id = str(params.get("palette_id", ""))
    color_name = str(params.get("color_name", ""))

    target_pal: Optional[ProjectPalette] = None
    for p in palettes:
        if p.id == pal_id or p.name == pal_id:
            target_pal = p
            break
    if target_pal is None:
        target_pal = palettes[0]

    if not target_pal.colors:
        return fallback

    for c in target_pal.colors:
        if c.name == color_name:
            return c.color
    return target_pal.colors[0].color


# ---------------------------------------------------------------------------
# Base Node Definition Classes & Dynamic Registry
# ---------------------------------------------------------------------------

NodeEvaluator = Callable[
    [int, int, Dict[str, Any], Dict[str, np.ndarray]], Dict[str, np.ndarray]
]


@dataclass(frozen=True)
class NodeTypeSpec:
    type_name: str
    category: str
    header_color: RGB
    inputs: Tuple[PortDef, ...]
    outputs: Tuple[PortDef, ...]
    params: Tuple[ParamDef, ...]
    evaluator: NodeEvaluator
    edition: str = "basic"


class BaseNodeDefinition:
    """
    Optional class-based node definition base class that converts into a
    NodeTypeSpec and registers itself in NODE_SPECS.
    """

    type_name: str = ""
    category: str = "Generator"
    header_color: RGB = (56, 118, 178)
    inputs: Tuple[PortDef, ...] = ()
    outputs: Tuple[PortDef, ...] = ()
    params: Tuple[ParamDef, ...] = ()
    edition: str = "basic"

    @classmethod
    def evaluate(
        cls, width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    @classmethod
    def to_spec(cls) -> NodeTypeSpec:
        return NodeTypeSpec(
            type_name=cls.type_name,
            category=cls.category,
            header_color=cls.header_color,
            inputs=cls.inputs,
            outputs=cls.outputs,
            params=cls.params,
            evaluator=cls.evaluate,
            edition=cls.edition,
        )


NODE_SPECS: Dict[str, NodeTypeSpec] = {}


def register_node_type(spec: NodeTypeSpec) -> NodeTypeSpec:
    """Dynamically registers a NodeTypeSpec into the global NODE_SPECS registry."""
    if not spec.type_name:
        raise ValueError("NodeTypeSpec must have a non-empty type_name.")
    NODE_SPECS[spec.type_name] = spec
    return spec


def register_node_class(cls: type[BaseNodeDefinition]) -> type[BaseNodeDefinition]:
    """Class decorator to register a BaseNodeDefinition subclass into NODE_SPECS."""
    register_node_type(cls.to_spec())
    return cls


def unregister_node_type(type_name: str) -> None:
    """Removes a registered node type from NODE_SPECS if present."""
    NODE_SPECS.pop(type_name, None)


def get_node_spec(type_name: str) -> Optional[NodeTypeSpec]:
    """Returns the registered NodeTypeSpec for type_name, or None if not registered."""
    spec = NODE_SPECS.get(type_name)
    if spec is not None:
        return spec
    if type_name == "ImageRead":
        return NODE_SPECS.get("ReadImage")
    if type_name == "ReadImage":
        return NODE_SPECS.get("ImageRead")
    if type_name in ("RatLimbs", "RatLimbsTopDown"):
        return NODE_SPECS.get("RatLimbsTopDown") or NODE_SPECS.get("RatLimbs")
    if type_name in ("RatEars", "RatEarsTopDown"):
        return NODE_SPECS.get("RatEarsTopDown") or NODE_SPECS.get("RatEars")
    if type_name in (
        "ObjectMatting",
        "ONNXObjectMatting",
        "ONNXMatting",
        "Matting",
        "BackgroundRemoval",
    ):
        return NODE_SPECS.get("ObjectMatting")
    if type_name in ("Kuwahara", "KuwaharaFilter"):
        return NODE_SPECS.get("Kuwahara")
    if type_name in ("Quantize", "Quantization", "Posterize"):
        return NODE_SPECS.get("Quantize")
    if type_name in ("SobelOutline", "Sobel", "SobelEdge"):
        return NODE_SPECS.get("SobelOutline")
    if type_name in ("XDoGLines", "XDoG", "InkLines"):
        return NODE_SPECS.get("XDoGLines")
    if type_name in ("CrossHatch", "TonalHatching"):
        return NODE_SPECS.get("CrossHatch")
    if type_name in ("PaperGrain", "PaperTexture"):
        return NODE_SPECS.get("PaperGrain")
    if type_name in ("SubGraphInput", "SubgraphInput"):
        return NODE_SPECS.get("SubGraphInput")
    if type_name in ("SubGraphOutput", "SubgraphOutput"):
        return NODE_SPECS.get("SubGraphOutput")
    if type_name in ("CallSubGraph", "CallSubgraph", "SubGraph", "Subgraph"):
        return NODE_SPECS.get("CallSubGraph")
    if type_name in ("SampleColor", "ColorSampler", "PickColor", "Eyedropper"):
        return NODE_SPECS.get("SampleColor")
    if type_name in ("TransformFlip", "Flip", "Mirror"):
        return NODE_SPECS.get("TransformFlip")
    if type_name in ("TransformRotate", "Rotate"):
        return NODE_SPECS.get("TransformRotate")
    if type_name in ("TransformScale", "Scale", "TransformZoom", "Zoom"):
        return NODE_SPECS.get("TransformScale")
    if type_name in ("ColorMask", "ColorKey", "SelectByColor", "ColorSelection", "ChromaKey"):
        return NODE_SPECS.get("ColorMask")
    if type_name in ("ShaderToy", "Shadertoy", "GLSLShader", "Shader"):
        return NODE_SPECS.get("ShaderToy")
    if type_name in ("GothicPictureFrame", "PictureFrame"):
        return NODE_SPECS.get("GothicPictureFrame")
    if type_name in ("DrawText", "Text", "RenderText"):
        return NODE_SPECS.get("DrawText")
    if type_name in ("TextureBombing", "TextureBomb", "Bombing", "GrainScatter", "TileSampler"):
        return NODE_SPECS.get("TextureBombing")
    if type_name in ("TilesetOutput", "Tileset", "TileOutput", "TilesetOut", "Tileset_Output"):
        return NODE_SPECS.get("TilesetOutput")
    if type_name in ("Vignette", "Vignetting", "VignetteNode"):
        return NODE_SPECS.get("Vignette")
    if type_name in ("Canvas", "PaintCanvas", "BrushCanvas", "DrawCanvas"):
        return NODE_SPECS.get("Canvas")
    return None


def load_node_modules(include_paid: bool = True) -> Dict[str, NodeTypeSpec]:
    """
    Dynamically imports and registers node types from nodes_basic and
    (optionally) nodes_paid.
    """
    basic_mod = importlib.import_module("texturang.nodes_basic")
    if hasattr(basic_mod, "register_basic_nodes"):
        basic_mod.register_basic_nodes()

    if include_paid:
        paid_mod = importlib.import_module("texturang.nodes_paid")
        if hasattr(paid_mod, "register_paid_nodes"):
            paid_mod.register_paid_nodes()

    return NODE_SPECS


# ---------------------------------------------------------------------------
# Node Instantiation & Graph Evaluation
# ---------------------------------------------------------------------------

def create_node(
    node_type: str,
    x: float,
    y: float,
    title: Optional[str] = None,
    /,
    **override_params: Any,
) -> Node:
    if not NODE_SPECS:
        load_node_modules()
    spec = get_node_spec(node_type)
    if spec is None:
        raise KeyError(f"Unknown node type '{node_type}'. Known: {list(NODE_SPECS.keys())}")
    params = {
        p.name: (list(copy.deepcopy(p.default)) if p.param_type == "strokes" else copy.deepcopy(p.default))
        for p in spec.params
    }
    params.update(override_params)
    if node_type in ("Output", "TilesetOutput") or spec.type_name in ("Output", "TilesetOutput"):
        if "AlphaColor" in override_params and "alpha_color" not in override_params:
            params["alpha_color"] = override_params["AlphaColor"]
        if "alpha_color" in override_params and "AlphaColor" not in override_params:
            params["AlphaColor"] = override_params["alpha_color"]
        if "enable_alpha" in override_params and "Alpha" not in override_params:
            params["Alpha"] = override_params["enable_alpha"]
        if "Alpha" in override_params and "enable_alpha" not in override_params:
            params["enable_alpha"] = override_params["Alpha"]
        if "alpha" in override_params and "enable_alpha" not in override_params:
            params["enable_alpha"] = override_params["alpha"]
        for alt_thresh in ("Threshold", "alpha_threshold", "alphaThreshold", "AlphaThreshold"):
            if alt_thresh in override_params and "threshold" not in override_params:
                params["threshold"] = float(override_params[alt_thresh])
                break
        if "alpha_color" in params and "AlphaColor" not in params:
            params["AlphaColor"] = params["alpha_color"]
        if "enable_alpha" in params and "Alpha" not in params:
            params["Alpha"] = params["enable_alpha"]
        if "threshold" in params and "Threshold" not in params:
            params["Threshold"] = params["threshold"]

        if node_type == "TilesetOutput" or spec.type_name == "TilesetOutput":
            for alt_tw in ("tileWidth", "TileWidth", "tile_w", "tileW"):
                if alt_tw in override_params and "tile_width" not in override_params:
                    params["tile_width"] = int(override_params[alt_tw])
                    break
            for alt_th in ("tileHeight", "TileHeight", "tile_h", "tileH"):
                if alt_th in override_params and "tile_height" not in override_params:
                    params["tile_height"] = int(override_params[alt_th])
                    break
            for alt_mode in ("outputMode", "OutputMode", "mode", "Mode", "export_mode", "format"):
                if alt_mode in override_params and "output_mode" not in override_params:
                    params["output_mode"] = str(override_params[alt_mode])
                    break
    elif spec.type_name == "ObjectMatting":
        for alt_p in ("path", "onnx_model_path", "onnx_path", "model"):
            if alt_p in override_params and "model_path" not in override_params:
                params["model_path"] = override_params[alt_p]
                break
        for alt_bg in ("bgColor", "BGColor", "bg", "background_color", "BG Color"):
            if alt_bg in override_params and "bg_color" not in override_params:
                params["bg_color"] = override_params[alt_bg]
                break
    elif spec.type_name == "ReadImage":
        for canonical, alts in (
            ("crop_enabled", ("Crop Enabled", "cropEnabled")),
            ("crop_x", ("Crop X", "cropX")),
            ("crop_y", ("Crop Y", "cropY")),
            ("crop_width", ("Crop Width", "cropWidth", "crop_w")),
            ("crop_height", ("Crop Height", "cropHeight", "crop_h")),
        ):
            for alt in alts:
                if alt in override_params and canonical not in override_params:
                    params[canonical] = override_params[alt]
                    break
    elif spec.type_name == "SubGraphInput":
        for alt in ("file_path", "path", "template", "image_path"):
            if alt in override_params and "template_path" not in override_params:
                params["template_path"] = override_params[alt]
                break
    elif spec.type_name == "CallSubGraph":
        for alt in ("subgraph", "subgraph_name", "target_subgraph", "graph_id"):
            if alt in override_params and "subgraph_id" not in override_params:
                params["subgraph_id"] = override_params[alt]
                break
    elif spec.type_name == "SampleColor":
        for canonical, alts in (
            ("sample_x", ("Sample X", "sampleX", "x", "cx")),
            ("sample_y", ("Sample Y", "sampleY", "y", "cy")),
        ):
            for alt in alts:
                if alt in override_params and canonical not in override_params:
                    params[canonical] = override_params[alt]
                    break
    elif spec.type_name == "TransformFlip":
        for canonical, alts in (
            ("flip_x", ("Flip X", "flipX", "x", "horizontal")),
            ("flip_y", ("Flip Y", "flipY", "y", "vertical")),
        ):
            for alt in alts:
                if alt in override_params and canonical not in override_params:
                    params[canonical] = bool(override_params[alt])
                    break
    elif spec.type_name == "TransformRotate":
        for alt in ("Angle", "degrees", "rotation"):
            if alt in override_params and "angle" not in override_params:
                params["angle"] = float(override_params[alt])
                break
    elif spec.type_name == "TransformScale":
        for canonical, alts in (
            ("scale", ("Scale", "zoom", "Zoom")),
            ("scale_x", ("Scale X", "scaleX", "ScaleX", "zoom_x", "sx")),
            ("scale_y", ("Scale Y", "scaleY", "ScaleY", "zoom_y", "sy")),
            ("center_x", ("Center X", "centerX", "CenterX", "pivot_x", "cx")),
            ("center_y", ("Center Y", "centerY", "CenterY", "pivot_y", "cy")),
            ("edge_mode", ("Edge Mode", "edgeMode", "wrap_mode", "wrap", "mode")),
            ("interpolation", ("Interpolation", "filter", "resample", "sampling")),
        ):
            for alt in alts:
                if alt in override_params and canonical not in override_params:
                    params[canonical] = override_params[alt]
                    break
    elif spec.type_name == "ColorMask":
        for canonical, alts in (
            (
                "target_color",
                ("color", "Color", "Target Color", "targetColor", "TargetColor", "key_color", "KeyColor"),
            ),
            ("threshold", ("Threshold", "tolerance", "Tolerance", "similarity", "Similarity")),
            ("softness", ("Softness", "feather", "Feather", "falloff", "fuzziness")),
            ("metric", ("Metric",)),
            ("invert", ("Invert", "inverted", "Inverted")),
        ):
            for alt in alts:
                if alt in override_params and canonical not in override_params:
                    params[canonical] = override_params[alt]
                    break
    elif spec.type_name == "ShaderToy":
        for alt in ("shader_path", "file_path", "glsl_path", "shader_file", "file"):
            if alt in override_params and "path" not in override_params:
                params["path"] = str(override_params[alt])
                break
    elif spec.type_name == "DrawText":
        for canonical, alts in (
            ("text", ("string", "value", "label", "content", "Text")),
            ("x", ("cx", "pos_x", "center_x", "X", "Position X", "Center X")),
            ("y", ("cy", "pos_y", "center_y", "Y", "Position Y", "Center Y")),
            ("font", ("font_family", "font_name", "typeface", "Font")),
            ("font_path", ("font_file", "ttf_path", "path", "Font File")),
            ("size", ("font_size", "pt_size", "Font Size", "Size")),
            ("align", ("align_h", "horizontal_align", "h_align", "alignment", "Align")),
            ("valign", ("align_v", "vertical_align", "v_align", "Vertical Align")),
            ("outline_width", ("stroke_width", "outline", "Outline Width")),
            ("outline_color", ("stroke_color", "Outline Color")),
            ("spacing", ("line_spacing", "Line Spacing")),
            ("rotation", ("angle", "Rotation")),
        ):
            for alt in alts:
                if alt in override_params and canonical not in override_params:
                    params[canonical] = override_params[alt]
                    break
    elif spec.type_name == "Vignette":
        for canonical, alts in (
            ("radius", ("Radius", "size", "Size")),
            ("softness", ("Softness", "feather", "Feather", "smoothness", "Smoothness")),
            ("intensity", ("Intensity", "amount", "Amount", "strength", "Strength")),
            ("shape", ("Shape", "mode", "Mode")),
            ("color", ("Color", "vignette_color", "Vignette Color", "tint")),
            ("center_x", ("centerX", "CenterX", "cx", "Center X", "x")),
            ("center_y", ("centerY", "CenterY", "cy", "Center Y", "y")),
            ("invert", ("Invert", "inverted", "Inverted")),
        ):
            for alt in alts:
                if alt in override_params and canonical not in override_params:
                    params[canonical] = override_params[alt]
                    break
    elif spec.type_name == "Canvas":
        for canonical, alts in (
            ("color", ("Color", "paint_color", "Paint Color", "brush_color", "Brush Color")),
            ("brush_size", ("Brush Size", "brushSize", "BrushSize", "size", "Size")),
            ("tile_wrap", ("Tile Wrap", "tileWrap", "wrap")),
            ("strokes", ("Strokes", "brush_strokes")),
        ):
            for alt in alts:
                if alt in override_params and canonical not in override_params:
                    params[canonical] = override_params[alt]
                    break
        raw_strokes = params.get("strokes")
        if raw_strokes is None:
            params["strokes"] = []
        elif not isinstance(raw_strokes, list):
            params["strokes"] = list(raw_strokes)
    return Node(
        id=uuid.uuid4().hex[:8],
        node_type=spec.type_name if node_type not in NODE_SPECS else node_type,
        title=title or spec.type_name,
        x=x,
        y=y,
        params=params,
    )


def _resolve_node_inputs_for_eval(
    nid: str,
    spec: NodeTypeSpec,
    incoming: Dict[Tuple[str, str], Connection],
    outputs_by_node: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, np.ndarray]:
    node_inputs: Dict[str, np.ndarray] = {}
    for port in spec.inputs:
        conn = incoming.get((nid, port.name))
        if not conn:
            # Case-insensitive or alias fallback
            for (to_id, to_p), c_cand in incoming.items():
                if to_id == nid and to_p.lower() == port.name.lower():
                    conn = c_cand
                    break
        if not conn:
            if port.name in ("alpha_color", "AlphaColor", "alphaColor"):
                for alt in ("alpha_color", "AlphaColor", "alphaColor"):
                    if (nid, alt) in incoming:
                        conn = incoming[(nid, alt)]
                        break
            elif port.name in ("in", "image", "color"):
                for alt in ("in", "image", "img", "Image", "color", "Color"):
                    if (nid, alt) in incoming:
                        conn = incoming[(nid, alt)]
                        break
            elif port.name == "bg_color":
                for alt in (
                    "bg_color",
                    "bgColor",
                    "BGColor",
                    "bg",
                    "background_color",
                    "BG Color",
                ):
                    if (nid, alt) in incoming:
                        conn = incoming[(nid, alt)]
                        break
            elif port.name == "target_color":
                for alt in (
                    "target_color",
                    "targetColor",
                    "TargetColor",
                    "key_color",
                    "KeyColor",
                    "Target Color",
                ):
                    if (nid, alt) in incoming:
                        conn = incoming[(nid, alt)]
                        break
        if conn and conn.from_node_id in outputs_by_node:
            src_outs = outputs_by_node[conn.from_node_id]
            out_val = src_outs.get(conn.from_port)
            if out_val is None:
                out_val = src_outs.get(conn.from_port.lower())
            if out_val is None and conn.from_port.lower() in ("out", "color"):
                out_val = src_outs.get("out") if "out" in src_outs else src_outs.get("color")
            if out_val is not None:
                node_inputs[port.name] = out_val
                if port.name == "alpha_color":
                    node_inputs["AlphaColor"] = out_val
    return node_inputs


def _normalize_assets_map(raw_assets: Any) -> Dict[str, ProjectAsset]:
    """Converts a serialized list or dict of project assets into an {asset_id: ProjectAsset} map."""
    out: Dict[str, ProjectAsset] = {}
    if not raw_assets:
        return out
    if isinstance(raw_assets, dict):
        for aid, item in raw_assets.items():
            if isinstance(item, ProjectAsset):
                out[item.id] = item
            elif isinstance(item, dict):
                item_copy = dict(item)
                item_copy.setdefault("id", str(aid))
                asset = ProjectAsset.from_dict(item_copy)
                out[asset.id] = asset
    elif isinstance(raw_assets, (list, tuple)):
        for item in raw_assets:
            if isinstance(item, ProjectAsset):
                out[item.id] = item
            elif isinstance(item, dict):
                asset = ProjectAsset.from_dict(item)
                out[asset.id] = asset
    return out


def evaluate_subgraph_arrays(
    subgraph_dict: Dict[str, Any],
    width: int,
    height: int,
    caller_color: Optional[np.ndarray],
    caller_mask: Optional[np.ndarray],
    graph_time: float = 0.0,
    graph_fps: int = 30,
    palettes: Optional[List[ProjectPalette]] = None,
    subgraphs_raw: Optional[List[Dict[str, Any]]] = None,
    call_stack: Optional[set] = None,
    assets: Optional[Any] = None,
) -> Dict[str, np.ndarray]:
    """
    Evaluates a subgraph dictionary with the given caller color and mask arrays
    and returns {"color": (H,W,3), "mask": (H,W), "out": (H,W,3)}.
    """
    if not NODE_SPECS:
        load_node_modules()

    subgraph = TextureGraph.from_dict(subgraph_dict)
    assets_map = _normalize_assets_map(assets)
    active_stack = set(call_stack or ()) | {subgraph.id}
    order = subgraph.topological_order()
    outputs_by_node: Dict[str, Dict[str, np.ndarray]] = {}

    incoming: Dict[Tuple[str, str], Connection] = {}
    for c in subgraph.connections:
        incoming[(c.to_node_id, c.to_port)] = c

    for nid in order:
        node = subgraph.nodes[nid]
        spec = get_node_spec(node.node_type)
        if spec is None:
            continue

        node_inputs = _resolve_node_inputs_for_eval(nid, spec, incoming, outputs_by_node)
        eval_params = dict(node.params)
        eval_params["_time"] = graph_time
        eval_params["_fps"] = graph_fps
        eval_params["_subgraphs"] = subgraphs_raw or []
        eval_params["_call_stack"] = active_stack
        if assets_map:
            eval_params["_assets"] = assets_map
        if palettes:
            eval_params["_palettes"] = palettes
            if node.node_type == "PaletteColor":
                eval_params["color"] = resolve_palette_color_params(eval_params, palettes)
        if spec.type_name == "SubGraphInput":
            eval_params["_is_subgraph_call"] = True
            eval_params["_caller_color"] = caller_color
            eval_params["_caller_mask"] = caller_mask

        outputs_by_node[nid] = spec.evaluator(width, height, eval_params, node_inputs)

    out_node = subgraph.get_subgraph_output_node() or subgraph.get_output_node()
    if out_node and out_node.id in outputs_by_node:
        res = outputs_by_node[out_node.id]
        col = ensure_color(res.get("color", res.get("out")), width, height)
        mask = ensure_height(res.get("mask"), width, height)
    else:
        col = (
            ensure_color(caller_color, width, height)
            if caller_color is not None
            else np.zeros((height, width, 3), dtype=np.float32)
        )
        mask = (
            ensure_height(caller_mask, width, height)
            if caller_mask is not None
            else np.ones((height, width), dtype=np.float32)
        )
    return {"color": col, "mask": mask, "out": col}


def evaluate_graph(
    graph_dict: Dict[str, Any],
    preview_size: int = 64,
    override_width: Optional[int] = None,
    override_height: Optional[int] = None,
) -> Tuple[bytes, int, int, Dict[str, bytes], int]:
    """
    Evaluates a serialized TextureGraph dictionary at full resolution and generates:
    - final_rgb_bytes: raw RGB bytes of size (width * height * 3)
    - width, height
    - node_previews: dict mapping node_id -> raw RGB bytes of size (preview_size * preview_size * 3)
    - preview_size
    """
    if not NODE_SPECS:
        load_node_modules()

    graph = TextureGraph.from_dict(graph_dict)
    palettes = [ProjectPalette.from_dict(pd) for pd in graph_dict.get("palettes", [])]
    subgraphs_raw = list(graph_dict.get("subgraphs", []))
    assets_map = _normalize_assets_map(graph_dict.get("assets"))
    width = int(override_width or graph.width)
    height = int(override_height or graph.height)
    graph_fps = max(1, int(graph_dict.get("fps", 30)))
    graph_time = max(0.0, float(graph.time))

    order = graph.topological_order()
    outputs_by_node: Dict[str, Dict[str, np.ndarray]] = {}
    node_previews: Dict[str, bytes] = {}

    # Pre-index incoming connections per (to_node_id, to_port)
    incoming: Dict[Tuple[str, str], Connection] = {}
    for c in graph.connections:
        incoming[(c.to_node_id, c.to_port)] = c

    for nid in order:
        node = graph.nodes[nid]
        spec = get_node_spec(node.node_type)
        if spec is None:
            continue

        node_inputs = _resolve_node_inputs_for_eval(nid, spec, incoming, outputs_by_node)

        eval_params = dict(node.params)
        eval_params["_time"] = graph_time
        eval_params["_fps"] = graph_fps
        eval_params["_subgraphs"] = subgraphs_raw
        eval_params["_call_stack"] = {graph.id}
        if assets_map:
            eval_params["_assets"] = assets_map
        if palettes:
            eval_params["_palettes"] = palettes
            if node.node_type == "PaletteColor":
                eval_params["color"] = resolve_palette_color_params(eval_params, palettes)

        res = spec.evaluator(width, height, eval_params, node_inputs)
        outputs_by_node[nid] = res

        # Build mini thumbnail preview for this node
        out_port = next(
            iter([port for port in spec.outputs if port.name in ("out", "color")]),
            None,
        )
        if out_port and out_port.port_type != "points":
            first_out = res.get("out") if "out" in res else res.get("color", next(iter(res.values()), None))
            if first_out is not None:
                pil_img = array_to_pil(first_out, width, height)
                thumb = pil_img.resize((preview_size, preview_size), resample=Image.Resampling.BILINEAR)
                node_previews[nid] = thumb.tobytes()

    out_node = graph.get_output_node()
    if out_node and out_node.id in outputs_by_node:
        out_dict = outputs_by_node[out_node.id]
        final_arr = out_dict.get("out") if "out" in out_dict else out_dict.get("color")
    else:
        final_arr = None

    final_pil = array_to_pil(final_arr, width, height)
    return final_pil.tobytes(), width, height, node_previews, preview_size


# ---------------------------------------------------------------------------
# Starter Project Factory (Multi-Texture Showcase)
# ---------------------------------------------------------------------------

def build_cobblestone_graph() -> TextureGraph:
    g = TextureGraph(id="tex_cobble", name="Church Cobblestone", width=512, height=512, folder="church/stone")
    n_brick = create_node("BrickGrid", 40, 35, "Stone Slabs", columns=4, rows=6, mortar=0.11, bevel=0.26, variation=0.32, seed=42)
    n_warp = create_node("DomainWarp", 230, 35, "Organic Warp", strength=0.04, frequency=4, seed=108)
    n_fbm = create_node("FBMNoise", 40, 195, "Surface Grain", frequency=6, octaves=5, persistence=0.55, seed=73)
    n_blend_h = create_node("Blend", 420, 90, "Combine Height", mode="Overlay", opacity=0.42)
    n_relief = create_node("BevelRelief", 610, 30, "Chisel Relief", azimuth=130.0, elevation=45.0, strength=6.5, ambient=0.28)
    n_ramp = create_node(
        "ColorRamp",
        795,
        85,
        "Slate Palette",
        color_low=(34, 38, 62),
        color_mid=(96, 108, 152),
        color_high=(176, 188, 224),
        mid_pos=0.48,
    )
    n_hatch = create_node("HatchingCracks", 980, 85, "Ink & Cracks", ink_color=(18, 19, 30), hatch_freq=40, hatch_opacity=0.38, cracks=12, seed=91)
    n_out = create_node("Output", 1165, 85, "Final Output")

    for n in (n_brick, n_warp, n_fbm, n_blend_h, n_relief, n_ramp, n_hatch, n_out):
        g.add_node(n)

    g.connect(n_brick.id, "out", n_warp.id, "in")
    g.connect(n_warp.id, "out", n_blend_h.id, "a")
    g.connect(n_fbm.id, "out", n_blend_h.id, "b")
    g.connect(n_blend_h.id, "out", n_relief.id, "in")
    g.connect(n_relief.id, "out", n_ramp.id, "in")
    g.connect(n_ramp.id, "out", n_hatch.id, "in")
    g.connect(n_hatch.id, "out", n_out.id, "in")
    g.selected_node_id = n_brick.id
    return g


def build_slime_graph() -> TextureGraph:
    g = TextureGraph(id="tex_slime", name="Eldritch Slime", width=512, height=512, folder="slime")
    n_worley = create_node("WorleyNoise", 45, 45, "Cellular Lobes", cells_x=6, cells_y=6, jitter=0.85, mode="F1 (Cells)", invert=True, seed=202)
    n_warp = create_node("DomainWarp", 245, 45, "Fluid Warp", strength=0.11, frequency=3, seed=404)
    n_veins = create_node("WorleyNoise", 45, 200, "Membrane Veins", cells_x=8, cells_y=8, jitter=0.9, mode="F2-F1 (Borders)", invert=True, seed=202)
    n_blend = create_node("Blend", 445, 95, "Merge Veins", mode="Max", opacity=0.65)
    n_relief = create_node("BevelRelief", 635, 95, "Wet Shading", azimuth=120.0, elevation=50.0, strength=8.0, ambient=0.22)
    n_ramp = create_node(
        "ColorRamp",
        825,
        95,
        "Bio Palette",
        color_low=(38, 16, 48),
        color_mid=(138, 42, 92),
        color_high=(232, 132, 168),
        mid_pos=0.45,
    )
    n_out = create_node("Output", 1015, 95, "Final Output")

    for n in (n_worley, n_warp, n_veins, n_blend, n_relief, n_ramp, n_out):
        g.add_node(n)

    g.connect(n_worley.id, "out", n_warp.id, "in")
    g.connect(n_warp.id, "out", n_blend.id, "a")
    g.connect(n_veins.id, "out", n_blend.id, "b")
    g.connect(n_blend.id, "out", n_relief.id, "in")
    g.connect(n_relief.id, "out", n_ramp.id, "in")
    g.connect(n_ramp.id, "out", n_out.id, "in")
    g.selected_node_id = n_worley.id
    return g


def build_wood_graph() -> TextureGraph:
    g = TextureGraph(id="tex_wood", name="Carved Timber", width=512, height=512, folder="church/wood")
    n_grad = create_node("Gradient", 45, 45, "Plank Bands", mode="Mirror Y", repeat=6, invert=False)
    n_fbm = create_node("FBMNoise", 45, 195, "Wood Fibers", frequency=8, octaves=5, persistence=0.6, ridge=True, seed=312)
    n_warp = create_node("DomainWarp", 250, 195, "Knot Swirl", strength=0.07, frequency=3, seed=88)
    n_blend = create_node("Blend", 455, 105, "Combine Grain", mode="Multiply", opacity=0.65)
    n_ramp = create_node(
        "ColorRamp",
        650,
        105,
        "Oak Stain",
        color_low=(42, 24, 22),
        color_mid=(118, 68, 52),
        color_high=(182, 128, 96),
        mid_pos=0.52,
    )
    n_hatch = create_node("HatchingCracks", 845, 105, "Ink Grain", ink_color=(22, 14, 16), hatch_freq=48, hatch_opacity=0.28, cracks=6, seed=19)
    n_out = create_node("Output", 1040, 105, "Final Output")

    for n in (n_grad, n_fbm, n_warp, n_blend, n_ramp, n_hatch, n_out):
        g.add_node(n)

    g.connect(n_fbm.id, "out", n_warp.id, "in")
    g.connect(n_grad.id, "out", n_blend.id, "a")
    g.connect(n_warp.id, "out", n_blend.id, "b")
    g.connect(n_blend.id, "out", n_ramp.id, "in")
    g.connect(n_ramp.id, "out", n_hatch.id, "in")
    g.connect(n_hatch.id, "out", n_out.id, "in")
    g.selected_node_id = n_fbm.id
    return g


def build_marble_graph() -> TextureGraph:
    g = TextureGraph(id="tex_marble", name="Runic Celestite", width=512, height=512, folder="crystals")
    n_fbm = create_node("FBMNoise", 50, 60, "Ridge Veins", frequency=4, octaves=6, persistence=0.58, ridge=True, seed=707)
    n_warp = create_node("DomainWarp", 255, 60, "Crystalline Twist", strength=0.14, frequency=3, seed=909)
    n_levels = create_node("Levels", 460, 60, "Sharpen Veins", in_min=0.15, in_max=0.92, gamma=1.25, contrast=1.35)
    n_ramp = create_node(
        "ColorRamp",
        665,
        60,
        "Celestite Glow",
        color_low=(20, 28, 54),
        color_mid=(64, 138, 196),
        color_high=(210, 245, 255),
        mid_pos=0.55,
    )
    n_out = create_node("Output", 870, 60, "Final Output")

    for n in (n_fbm, n_warp, n_levels, n_ramp, n_out):
        g.add_node(n)

    g.connect(n_fbm.id, "out", n_warp.id, "in")
    g.connect(n_warp.id, "out", n_levels.id, "in")
    g.connect(n_levels.id, "out", n_ramp.id, "in")
    g.connect(n_ramp.id, "out", n_out.id, "in")
    g.selected_node_id = n_fbm.id
    return g


def build_default_palettes() -> List[ProjectPalette]:
    """Loads starter palettes from 'ref/palette_*.json' if available, or returns built-in defaults."""
    ref_dir = Path("ref")
    loaded: List[ProjectPalette] = []
    if ref_dir.is_dir():
        for idx, pfile in enumerate(sorted(ref_dir.glob("palette_*.json"))):
            try:
                pal = ProjectPalette.import_from_ref_file(pfile)
                pal.id = f"pal_{pfile.stem}"
                loaded.append(pal)
            except Exception:
                pass
    if loaded:
        return loaded

    return [
        ProjectPalette.from_ref_json_dict(
            {
                "Graphite": "343330",
                "Dark Khaki": "45462a",
                "Olive Bark": "7e5920",
                "Amber Earth": "dc851f",
                "Amber Glow": "ffa737",
            },
            palette_name="Amber",
            palette_id="pal_palette_amber",
        ),
        ProjectPalette.from_ref_json_dict(
            {
                "Dark Magenta": "822e81",
                "Rosewood": "aa6373",
                "Vanilla Custard": "f0f2a6",
                "Dark Amethyst": "392061",
                "Shadow Grey": "1a1b25",
            },
            palette_name="Magic",
            palette_id="pal_palette_magic",
        ),
        ProjectPalette.from_ref_json_dict(
            {
                "Snow": "fffbfe",
                "Grey": "7a7d7d",
                "Dust Grey": "d0cfcf",
                "Charcoal": "565254",
                "White": "ffffff",
            },
            palette_name="Snow",
            palette_id="pal_palette_snow",
        ),
        ProjectPalette.from_ref_json_dict(
            {
                "Stone Brown": "594f3b",
                "Ash Brown": "776258",
                "Dusty Lavender": "896279",
                "Amethyst Smoke": "9c7ca5",
                "Periwinkle": "adb2d3",
            },
            palette_name="Mine Neutral",
            palette_id="pal_palette_mine_neutral",
        ),
    ]


def create_church_aisle_inlay_project() -> Project:
    """
    Creates a dedicated Texturang project for ChurchAisleInlay (512x1024)
    with Amber, Magic, and Snow palette variations matching ref/textures/church/*/ChurchAisleInlay.png.
    """
    from texturang.nodes_paid import build_church_aisle_inlay_graph

    proj = Project(name="ChurchAisleInlay Project", palettes=build_default_palettes())
    proj.add_texture(
        build_church_aisle_inlay_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_aisle_amber",
            name="ChurchAisleInlay",
            folder="church/amber",
        )
    )
    proj.add_texture(
        build_church_aisle_inlay_graph(
            palette_id="pal_palette_magic",
            tex_id="tex_aisle_magic",
            name="ChurchAisleInlay",
            folder="church/magic",
        )
    )
    proj.add_texture(
        build_church_aisle_inlay_graph(
            palette_id="pal_palette_snow",
            tex_id="tex_aisle_snow",
            name="ChurchAisleInlay",
            folder="church/snow",
        )
    )
    proj.active_texture_id = proj.textures[0].id
    proj.selected_folder = proj.textures[0].folder
    return proj


def create_church_pew_wood_project() -> Project:
    """
    Creates a dedicated Texturang project for ChurchPewWood (512x512)
    with Amber, Magic, and Snow palette variations matching ref/textures/church/*/ChurchPewWood.png.
    """
    from texturang.nodes_paid import build_church_pew_wood_graph

    proj = Project(name="ChurchPewWood Project", palettes=build_default_palettes())
    proj.add_texture(
        build_church_pew_wood_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_pew_amber",
            name="ChurchPewWood",
            folder="church/amber",
        )
    )
    proj.add_texture(
        build_church_pew_wood_graph(
            palette_id="pal_palette_magic",
            tex_id="tex_pew_magic",
            name="ChurchPewWood",
            folder="church/magic",
        )
    )
    proj.add_texture(
        build_church_pew_wood_graph(
            palette_id="pal_palette_snow",
            tex_id="tex_pew_snow",
            name="ChurchPewWood",
            folder="church/snow",
        )
    )
    proj.active_texture_id = proj.textures[0].id
    proj.selected_folder = proj.textures[0].folder
    return proj


def create_church_barrel_project() -> Project:
    """
    Creates a dedicated Texturang project for ChurchBarrelWood and ChurchBarrelLid (512x512)
    with Amber, Magic, and Snow palette variations matching ref/textures/church/*/ChurchBarrel*.png.
    """
    from texturang.nodes_paid import (
        build_church_barrel_lid_graph,
        build_church_barrel_wood_graph,
    )

    proj = Project(name="ChurchBarrel Project", palettes=build_default_palettes())
    for variant, pid in (
        ("amber", "pal_palette_amber"),
        ("magic", "pal_palette_magic"),
        ("snow", "pal_palette_snow"),
    ):
        proj.add_texture(
            build_church_barrel_wood_graph(
                palette_id=pid,
                tex_id=f"tex_barrel_wood_{variant}",
                name="ChurchBarrelWood",
                folder=f"church/{variant}",
            )
        )
        proj.add_texture(
            build_church_barrel_lid_graph(
                palette_id=pid,
                tex_id=f"tex_barrel_lid_{variant}",
                name="ChurchBarrelLid",
                folder=f"church/{variant}",
            )
        )
    proj.active_texture_id = proj.textures[0].id
    proj.selected_folder = proj.textures[0].folder
    return proj


def create_iron_worn_slate_project() -> Project:
    """
    Creates a dedicated Texturang project for IronWornSlate (512x512)
    following Anime Hand-Drawn Dark Fantasy, Gothic, Medieval Dungeon Crawler theme
    with moody iron/slate steel across neutral, amber, and magic palettes.
    """
    from texturang.nodes_paid import (
        build_iron_worn_slate_graph,
        build_iron_worn_slate_tiles_graph,
    )

    proj = Project(name="IronWornSlate Project", palettes=build_default_palettes())
    for variant, pid in (
        ("neutral", "pal_palette_mine_neutral"),
        ("amber", "pal_palette_amber"),
        ("magic", "pal_palette_magic"),
        ("snow", "pal_palette_snow"),
    ):
        proj.add_texture(
            build_iron_worn_slate_graph(
                palette_id=pid,
                tex_id=f"tex_iron_worn_slate_{variant}",
                name="IronWornSlate",
                folder=f"dungeon/{variant}",
            )
        )
        proj.add_texture(
            build_iron_worn_slate_tiles_graph(
                palette_id=pid,
                tex_id=f"tex_iron_worn_slate_tiles_{variant}",
                name="IronWornSlateTiles",
                folder=f"dungeon/{variant}",
            )
        )
    proj.active_texture_id = proj.textures[0].id
    proj.selected_folder = proj.textures[0].folder
    proj.active_palette_id = "pal_palette_mine_neutral"
    return proj


def create_timber_worn_project() -> Project:
    """
    Creates a dedicated Texturang project for TimberWorn (512x512)
    following Anime Hand-Drawn Dark Fantasy, Gothic, Medieval Dungeon Crawler theme
    with uniform (non-grid) well-worn warm timber across amber, neutral, magic, and snow palettes.
    """
    from texturang.nodes_paid import (
        build_timber_worn_graph,
        build_timber_worn_beam_graph,
    )

    proj = Project(name="TimberWorn Project", palettes=build_default_palettes())
    for variant, pid in (
        ("amber", "pal_palette_amber"),
        ("neutral", "pal_palette_mine_neutral"),
        ("magic", "pal_palette_magic"),
        ("snow", "pal_palette_snow"),
    ):
        proj.add_texture(
            build_timber_worn_graph(
                palette_id=pid,
                tex_id=f"tex_timber_worn_{variant}",
                name="TimberWorn",
                folder=f"dungeon/{variant}",
            )
        )
        proj.add_texture(
            build_timber_worn_beam_graph(
                palette_id=pid,
                tex_id=f"tex_timber_worn_beam_{variant}",
                name="TimberWornBeam",
                folder=f"dungeon/{variant}",
            )
        )
    proj.active_texture_id = proj.textures[0].id
    proj.selected_folder = proj.textures[0].folder
    proj.active_palette_id = "pal_palette_amber"
    return proj


def create_brass_aged_project() -> Project:
    """
    Creates a dedicated Texturang project for BrassAged (512x512)
    following Anime Hand-Drawn Dark Fantasy, Gothic, Medieval Dungeon Crawler theme
    with uniform non-grid aged brass across amber, neutral, magic, and snow palettes.
    """
    from texturang.nodes_paid import (
        build_brass_aged_graph,
        build_brass_aged_plain_graph,
    )

    proj = Project(name="BrassAged Project", palettes=build_default_palettes())
    for variant, pid in (
        ("amber", "pal_palette_amber"),
        ("neutral", "pal_palette_mine_neutral"),
        ("magic", "pal_palette_magic"),
        ("snow", "pal_palette_snow"),
    ):
        proj.add_texture(
            build_brass_aged_graph(
                palette_id=pid,
                tex_id=f"tex_brass_aged_{variant}",
                name="BrassAged",
                folder=f"dungeon/{variant}",
            )
        )
        proj.add_texture(
            build_brass_aged_plain_graph(
                palette_id=pid,
                tex_id=f"tex_brass_aged_plain_{variant}",
                name="BrassAgedPlain",
                folder=f"dungeon/{variant}",
            )
        )
    proj.active_texture_id = proj.textures[0].id
    proj.selected_folder = proj.textures[0].folder
    proj.active_palette_id = "pal_palette_amber"
    return proj


def create_ui_heart_project() -> Project:
    """
    Creates a dedicated Texturang project for UI_Heart (512x512)
    following Anime Hand-Drawn Dark Fantasy, Gothic, Medieval Dungeon Crawler theme
    with eldritch anatomical heart icon in framed and pure variants across amber, neutral, magic, and snow palettes.
    """
    from texturang.nodes_paid import (
        build_ui_heart_graph,
        build_ui_heart_pure_graph,
    )

    proj = Project(name="UI_Heart Project", palettes=build_default_palettes())
    for variant, pid in (
        ("amber", "pal_palette_amber"),
        ("neutral", "pal_palette_mine_neutral"),
        ("magic", "pal_palette_magic"),
        ("snow", "pal_palette_snow"),
    ):
        proj.add_texture(
            build_ui_heart_graph(
                palette_id=pid,
                tex_id=f"tex_ui_heart_{variant}",
                name="UI_Heart",
                folder=f"dungeon/{variant}",
            )
        )
        proj.add_texture(
            build_ui_heart_pure_graph(
                palette_id=pid,
                tex_id=f"tex_ui_heart_pure_{variant}",
                name="UI_Heart_Pure",
                folder=f"dungeon/{variant}",
            )
        )
    proj.active_texture_id = proj.textures[0].id
    proj.selected_folder = proj.textures[0].folder
    proj.active_palette_id = "pal_palette_amber"
    return proj


def create_ui_brain_project() -> Project:
    """
    Creates a dedicated Texturang project for UI_Brain (512x512)
    following Anime Hand-Drawn Dark Fantasy, Gothic, Medieval Dungeon Crawler theme
    with eldritch anatomical brain icon in framed and pure variants across amber, neutral, magic, and snow palettes.
    """
    from texturang.nodes_paid import build_ui_brain_project

    return build_ui_brain_project()


def create_ui_banana_project() -> Project:
    """
    Creates a dedicated Texturang project for UI_Banana (512x512)
    following Anime Hand-Drawn Dark Fantasy, Gothic, Medieval Dungeon Crawler theme
    with single banana icon in framed and pure variants across amber, neutral, magic, and snow palettes.
    """
    from texturang.nodes_paid import build_ui_banana_project

    return build_ui_banana_project()


def create_opensimplex_project() -> Project:
    """
    Creates a dedicated Texturang project reproducing and exploring
    OpenSimplex noise and pastel topographic plateau artwork from ref/opensimplexnoise.
    """
    proj = Project(name="OpenSimplex Project", palettes=build_default_palettes())

    # Texture 1: SimplexTopography (matching sketch_2026_10_18.png)
    g1 = TextureGraph(id="tex_simplex_topography", name="SimplexTopography", width=600, height=600, folder="opensimplex")
    n1_noise = create_node("OpenSimplexNoise", 50, 60, scale=0.005, dimension="4D (Z + Time)", output_mode="Height", seed=1)
    n1_plat = create_node("SimplexPlateau", 320, 60, noise_scale=0.005, delta=0.5, threshold=0.50, plateau_color=(255, 255, 204), base_tint=(204, 204, 204), contour_lines=False, seed=1)
    n1_out = create_node("Output", 590, 60)
    g1.add_node(n1_noise)
    g1.add_node(n1_plat)
    g1.add_node(n1_out)
    g1.connect(n1_plat.id, "out", n1_out.id, "in")
    g1.selected_node_id = n1_plat.id
    proj.add_texture(g1)

    # Texture 2: SimplexTopography_Contours (with contour boundaries)
    g2 = TextureGraph(id="tex_simplex_contours", name="SimplexContours", width=600, height=600, folder="opensimplex")
    n2_noise = create_node("OpenSimplexNoise", 50, 60, scale=0.005, dimension="4D (Z + Time)", output_mode="Height", seed=1)
    n2_plat = create_node("SimplexPlateau", 320, 60, noise_scale=0.005, delta=0.5, threshold=0.50, plateau_color=(255, 255, 204), base_tint=(204, 204, 204), contour_lines=True, contour_color=(38, 34, 48), contour_width=1, seed=1)
    n2_out = create_node("Output", 590, 60)
    g2.add_node(n2_noise)
    g2.add_node(n2_plat)
    g2.add_node(n2_out)
    g2.connect(n2_plat.id, "out", n2_out.id, "in")
    g2.selected_node_id = n2_plat.id
    proj.add_texture(g2)

    # Texture 3: OpenSimplex_DualSlice (Raw vector noise)
    g3 = TextureGraph(id="tex_simplex_dual_slice", name="OpenSimplex_DualSlice", width=600, height=600, folder="opensimplex")
    n3_noise = create_node("OpenSimplexNoise", 80, 60, scale=0.005, dimension="4D (Z + Time)", output_mode="Dual Slice RGB", seed=1)
    n3_out = create_node("Output", 420, 60)
    g3.add_node(n3_noise)
    g3.add_node(n3_out)
    g3.connect(n3_noise.id, "color", n3_out.id, "in")
    g3.selected_node_id = n3_noise.id
    proj.add_texture(g3)

    # Texture 4: OpenSimplex_Height (Single-channel smooth organic heightmap)
    g4 = TextureGraph(id="tex_simplex_height", name="OpenSimplex_Height", width=600, height=600, folder="opensimplex")
    n4_noise = create_node("OpenSimplexNoise", 80, 60, scale=0.008, octaves=4, persistence=0.5, dimension="4D (Z + Time)", output_mode="Height", seed=1)
    n4_out = create_node("Output", 420, 60)
    g4.add_node(n4_noise)
    g4.add_node(n4_out)
    g4.connect(n4_noise.id, "out", n4_out.id, "in")
    g4.selected_node_id = n4_noise.id
    proj.add_texture(g4)

    proj.active_texture_id = proj.textures[0].id
    proj.selected_folder = proj.textures[0].folder
    return proj


def create_starter_project() -> Project:
    from texturang.nodes_paid import (
        build_church_aisle_inlay_graph,
        build_church_barrel_lid_graph,
        build_church_barrel_wood_graph,
        build_church_pew_wood_graph,
    )

    proj = Project(name="Texturang Studio Project", palettes=build_default_palettes())
    proj.add_texture(
        build_church_barrel_wood_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_barrel_wood",
            name="ChurchBarrelWood",
            folder="church/amber",
        )
    )
    proj.add_texture(
        build_church_barrel_lid_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_barrel_lid",
            name="ChurchBarrelLid",
            folder="church/amber",
        )
    )
    proj.add_texture(
        build_church_pew_wood_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_pew_wood",
            name="ChurchPewWood",
            folder="church/amber",
        )
    )
    proj.add_texture(
        build_church_aisle_inlay_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_aisle_inlay",
            name="ChurchAisleInlay",
            folder="church/amber",
        )
    )
    proj.add_texture(build_cobblestone_graph())
    proj.add_texture(build_wood_graph())
    proj.add_texture(build_slime_graph())
    proj.add_texture(build_marble_graph())
    proj.active_texture_id = proj.textures[0].id
    proj.selected_folder = proj.textures[0].folder
    return proj


def load_starter_project() -> Project:
    """
    Loads the bundled Starter.txproj as the initial project on app startup,
    clearing file_path so saving prompts for a user destination instead of
    overwriting the bundled template. Falls back to create_starter_project().
    """
    from texturang.paths import resource_path

    starter_path = resource_path("Starter.txproj")
    if starter_path.is_file():
        try:
            proj = Project.load_from_file(starter_path)
            proj.file_path = None
            return proj
        except Exception:
            pass
    return create_starter_project()


# Dynamically load basic and paid node modules on import
load_node_modules()
