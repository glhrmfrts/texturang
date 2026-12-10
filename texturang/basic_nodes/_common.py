from __future__ import annotations

import hashlib
import io
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

from texturang.model import (
    ParamDef,
    PortDef,
    ProjectAsset,
    RGB,
    is_asset_url,
    parse_asset_url,
)
from texturang.nodes import (
    NodeTypeSpec,
    apply_xy_offset,
    array_to_pil,
    ensure_color,
    ensure_height,
    evaluate_subgraph_arrays,
    periodic_fbm,
    periodic_grid_noise,
    periodic_worley,
    pil_to_color_array,
    register_node_type,
)



_GRAD3 = np.array([
    [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
    [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
    [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1]
], dtype=np.float32)


_GRAD4 = np.array([
    [0, 1, 1, 1], [0, 1, 1, -1], [0, 1, -1, 1], [0, 1, -1, -1],
    [0, -1, 1, 1], [0, -1, 1, -1], [0, -1, -1, 1], [0, -1, -1, -1],
    [1, 0, 1, 1], [1, 0, 1, -1], [1, 0, -1, 1], [1, 0, -1, -1],
    [-1, 0, 1, 1], [-1, 0, 1, -1], [-1, 0, -1, 1], [-1, 0, -1, -1],
    [1, 1, 0, 1], [1, 1, 0, -1], [1, -1, 0, 1], [1, -1, 0, -1],
    [-1, 1, 0, 1], [-1, 1, 0, -1], [-1, -1, 0, 1], [-1, -1, 0, -1],
    [1, 1, 1, 0], [1, 1, -1, 0], [1, -1, 1, 0], [1, -1, -1, 0],
    [-1, 1, 1, 0], [-1, 1, -1, 0], [-1, -1, 1, 0], [-1, -1, -1, 0]
], dtype=np.float32)


def simplex_noise_2d(x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Vectorized 2D Simplex noise in range [-1, 1]."""
    F2 = 0.5 * (math.sqrt(3.0) - 1.0)
    G2 = (3.0 - math.sqrt(3.0)) / 6.0

    s = (x + y) * F2
    i = np.floor(x + s).astype(np.int32)
    j = np.floor(y + s).astype(np.int32)

    t = (i + j) * G2
    x0 = x - (i - t)
    y0 = y - (j - t)

    i1 = np.where(x0 > y0, 1, 0)
    j1 = np.where(x0 > y0, 0, 1)

    x1 = x0 - i1 + G2
    y1 = y0 - j1 + G2
    x2 = x0 - 1.0 + 2.0 * G2
    y2 = y0 - 1.0 + 2.0 * G2

    rng = np.random.default_rng(seed)
    p = rng.permutation(256)
    perm = np.concatenate([p, p])

    ii = i & 255
    jj = j & 255
    gi0 = perm[ii + perm[jj]] % 12
    gi1 = perm[ii + i1 + perm[jj + j1]] % 12
    gi2 = perm[ii + 1 + perm[jj + 1]] % 12

    g0 = _GRAD3[gi0, :2]
    g1 = _GRAD3[gi1, :2]
    g2 = _GRAD3[gi2, :2]

    t0 = np.maximum(0.0, 0.5 - x0 * x0 - y0 * y0)
    t1 = np.maximum(0.0, 0.5 - x1 * x1 - y1 * y1)
    t2 = np.maximum(0.0, 0.5 - x2 * x2 - y2 * y2)

    n0 = (t0 ** 4) * (g0[..., 0] * x0 + g0[..., 1] * y0)
    n1 = (t1 ** 4) * (g1[..., 0] * x1 + g1[..., 1] * y1)
    n2 = (t2 ** 4) * (g2[..., 0] * x2 + g2[..., 1] * y2)

    return 70.0 * (n0 + n1 + n2)


def simplex_noise_3d(x: np.ndarray, y: np.ndarray, z_val: float, seed: int = 0) -> np.ndarray:
    """Vectorized 3D Simplex noise evaluated on a 2D spatial slice at z_val in range [-1, 1]."""
    F3 = 1.0 / 3.0
    G3 = 1.0 / 6.0

    s = (x + y + z_val) * F3
    i = np.floor(x + s).astype(np.int32)
    j = np.floor(y + s).astype(np.int32)
    k = np.floor(z_val + s).astype(np.int32)

    t = (i + j + k) * G3
    x0 = x - (i - t)
    y0 = y - (j - t)
    z0 = z_val - (k - t)

    x0_ge_y0 = (x0 >= y0)
    y0_ge_z0 = (y0 >= z0)
    x0_ge_z0 = (x0 >= z0)

    i1 = np.where(x0_ge_y0 & x0_ge_z0, 1, 0)
    j1 = np.where(~x0_ge_y0 & y0_ge_z0, 1, 0)
    k1 = np.where(~x0_ge_z0 & ~y0_ge_z0, 1, 0)

    i2 = np.where(x0_ge_y0 | x0_ge_z0, 1, 0)
    j2 = np.where(~x0_ge_y0 | y0_ge_z0, 1, 0)
    k2 = np.where(~x0_ge_z0 | ~y0_ge_z0, 1, 0)

    x1 = x0 - i1 + G3
    y1 = y0 - j1 + G3
    z1 = z0 - k1 + G3

    x2 = x0 - i2 + 2.0 * G3
    y2 = y0 - j2 + 2.0 * G3
    z2 = z0 - k2 + 2.0 * G3

    x3 = x0 - 1.0 + 3.0 * G3
    y3 = y0 - 1.0 + 3.0 * G3
    z3 = z0 - 1.0 + 3.0 * G3

    rng = np.random.default_rng(seed)
    p = rng.permutation(256)
    perm = np.concatenate([p, p, p])

    ii = i & 255
    jj = j & 255
    kk = k & 255

    gi0 = perm[ii + perm[jj + perm[kk]]] % 12
    gi1 = perm[ii + i1 + perm[jj + j1 + perm[kk + k1]]] % 12
    gi2 = perm[ii + i2 + perm[jj + j2 + perm[kk + k2]]] % 12
    gi3 = perm[ii + 1 + perm[jj + 1 + perm[kk + 1]]] % 12

    g0 = _GRAD3[gi0]
    g1 = _GRAD3[gi1]
    g2 = _GRAD3[gi2]
    g3 = _GRAD3[gi3]

    t0 = np.maximum(0.0, 0.6 - x0 * x0 - y0 * y0 - z0 * z0)
    t1 = np.maximum(0.0, 0.6 - x1 * x1 - y1 * y1 - z1 * z1)
    t2 = np.maximum(0.0, 0.6 - x2 * x2 - y2 * y2 - z2 * z2)
    t3 = np.maximum(0.0, 0.6 - x3 * x3 - y3 * y3 - z3 * z3)

    n0 = (t0 ** 4) * (g0[..., 0] * x0 + g0[..., 1] * y0 + g0[..., 2] * z0)
    n1 = (t1 ** 4) * (g1[..., 0] * x1 + g1[..., 1] * y1 + g1[..., 2] * z1)
    n2 = (t2 ** 4) * (g2[..., 0] * x2 + g2[..., 1] * y2 + g2[..., 2] * z2)
    n3 = (t3 ** 4) * (g3[..., 0] * x3 + g3[..., 1] * y3 + g3[..., 2] * z3)

    return 32.0 * (n0 + n1 + n2 + n3)


def simplex_noise_4d(
    x: np.ndarray, y: np.ndarray, z_val: float, w_val: float, seed: int = 0
) -> np.ndarray:
    """Vectorized 4D Simplex / OpenSimplex noise on a 2D spatial slice at (z_val, w_val) in range [-1, 1]."""
    F4 = (math.sqrt(5.0) - 1.0) / 4.0
    G4 = (5.0 - math.sqrt(5.0)) / 20.0

    s = (x + y + z_val + w_val) * F4
    i = np.floor(x + s).astype(np.int32)
    j = np.floor(y + s).astype(np.int32)
    k = np.floor(z_val + s).astype(np.int32)
    l = np.floor(w_val + s).astype(np.int32)

    t = (i + j + k + l) * G4
    x0 = x - (i - t)
    y0 = y - (j - t)
    z0 = z_val - (k - t)
    w0 = w_val - (l - t)

    coords = np.stack(
        [x0, y0, np.broadcast_to(z0, x0.shape), np.broadcast_to(w0, x0.shape)], axis=-1
    )
    order = np.argsort(-coords, axis=-1)

    c1 = np.zeros_like(coords, dtype=np.int32)
    c2 = np.zeros_like(coords, dtype=np.int32)
    c3 = np.zeros_like(coords, dtype=np.int32)
    np.put_along_axis(c1, order[..., :1], 1, axis=-1)
    np.put_along_axis(c2, order[..., :2], 1, axis=-1)
    np.put_along_axis(c3, order[..., :3], 1, axis=-1)

    d0 = coords
    d1 = coords - c1 + G4
    d2 = coords - c2 + 2.0 * G4
    d3 = coords - c3 + 3.0 * G4
    d4 = coords - 1.0 + 4.0 * G4

    rng = np.random.default_rng(seed)
    p = rng.permutation(256)
    perm = np.concatenate([p, p, p, p])

    def hash4(i_arr, j_arr, k_arr, l_arr):
        idx = (
            perm[
                (i_arr & 255)
                + perm[(j_arr & 255) + perm[(k_arr & 255) + perm[l_arr & 255]]]
            ]
            % 32
        )
        return _GRAD4[idx]

    g0 = hash4(i, j, k, l)
    g1 = hash4(i + c1[..., 0], j + c1[..., 1], k + c1[..., 2], l + c1[..., 3])
    g2 = hash4(i + c2[..., 0], j + c2[..., 1], k + c2[..., 2], l + c2[..., 3])
    g3 = hash4(i + c3[..., 0], j + c3[..., 1], k + c3[..., 2], l + c3[..., 3])
    g4 = hash4(i + 1, j + 1, k + 1, l + 1)

    t0 = np.maximum(0.0, 0.6 - np.sum(d0 * d0, axis=-1))
    t1 = np.maximum(0.0, 0.6 - np.sum(d1 * d1, axis=-1))
    t2 = np.maximum(0.0, 0.6 - np.sum(d2 * d2, axis=-1))
    t3 = np.maximum(0.0, 0.6 - np.sum(d3 * d3, axis=-1))
    t4 = np.maximum(0.0, 0.6 - np.sum(d4 * d4, axis=-1))

    n0 = (t0 ** 4) * np.sum(g0 * d0, axis=-1)
    n1 = (t1 ** 4) * np.sum(g1 * d1, axis=-1)
    n2 = (t2 ** 4) * np.sum(g2 * d2, axis=-1)
    n3 = (t3 ** 4) * np.sum(g3 * d3, axis=-1)
    n4 = (t4 ** 4) * np.sum(g4 * d4, axis=-1)

    return 27.0 * (n0 + n1 + n2 + n3 + n4)


def _to_point_array(data: Any) -> np.ndarray:
    if data is None:
        return np.empty((0, 2), dtype=np.float32)
    arr = np.asarray(data, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] == 2:
            return arr.reshape(1, 2)
        elif arr.shape[0] % 2 == 0:
            return arr.reshape(-1, 2)
        else:
            return np.empty((0, 2), dtype=np.float32)
    elif arr.ndim == 2:
        if arr.shape[1] >= 2:
            return arr
        else:
            return np.empty((0, 2), dtype=np.float32)
    else:
        arr = arr.reshape(-1, arr.shape[-1])
        if arr.shape[1] >= 2:
            return arr
        return np.empty((0, 2), dtype=np.float32)


_IMAGE_CACHE: Dict[str, Tuple[float, Image.Image]] = {}
_ASSET_IMAGE_CACHE: Dict[Tuple[str, bytes], Image.Image] = {}


def resolve_asset(path_or_url: str, assets: Optional[Any] = None) -> Optional[ProjectAsset]:
    """Resolves an 'asset://<uuid>' URL against a dict/list of ProjectAsset objects or dicts."""
    asset_id = parse_asset_url(path_or_url)
    if not asset_id or not assets:
        return None
    if isinstance(assets, dict):
        item = assets.get(asset_id)
        if isinstance(item, ProjectAsset):
            return item
        if isinstance(item, dict):
            return ProjectAsset.from_dict(item)
        return None
    if isinstance(assets, (list, tuple)):
        for item in assets:
            if isinstance(item, ProjectAsset) and item.id == asset_id:
                return item
            if isinstance(item, dict) and str(item.get("id", "")) == asset_id:
                return ProjectAsset.from_dict(item)
    return None


def load_cached_image(path_str: str, assets: Optional[Any] = None) -> Optional[Image.Image]:
    """Loads an image from an embedded 'asset://' URL or disk path using Pillow with caching."""
    if not path_str:
        return None
    if is_asset_url(path_str):
        asset = resolve_asset(path_str, assets)
        if asset is None:
            return None
        raw_bytes = asset.get_bytes()
        if not raw_bytes:
            return None
        digest = hashlib.sha1(raw_bytes).digest()
        cache_key = (asset.id, digest)
        cached = _ASSET_IMAGE_CACHE.get(cache_key)
        if cached is not None:
            return cached.copy()
        try:
            if len(_ASSET_IMAGE_CACHE) > 64:
                _ASSET_IMAGE_CACHE.clear()
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                loaded = img.convert("RGBA")
                _ASSET_IMAGE_CACHE[cache_key] = loaded
                return loaded.copy()
        except Exception:
            return None

    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        resolved = str(p.resolve())
        mtime = os.path.getmtime(resolved)
        if resolved in _IMAGE_CACHE:
            cached_mtime, cached_img = _IMAGE_CACHE[resolved]
            if cached_mtime == mtime:
                return cached_img.copy()
        with Image.open(resolved) as img:
            img.load()
            loaded = img.convert("RGBA")
            _IMAGE_CACHE[resolved] = (mtime, loaded)
            return loaded.copy()
    except Exception:
        return None


_ONNX_SESSION_CACHE: Dict[str, Tuple[float, Any]] = {}
_ASSET_ONNX_SESSION_CACHE: Dict[Tuple[str, bytes], Any] = {}


def load_cached_onnx_session(path_str: str, assets: Optional[Any] = None) -> Optional[Any]:
    """Loads an ONNX model from an embedded 'asset://' URL or disk path using onnxruntime."""
    if not path_str:
        return None
    if is_asset_url(path_str):
        asset = resolve_asset(path_str, assets)
        if asset is None:
            return None
        raw_bytes = asset.get_bytes()
        if not raw_bytes:
            return None
        try:
            import onnxruntime as ort

            digest = hashlib.sha1(raw_bytes).digest()
            cache_key = (asset.id, digest)
            if cache_key in _ASSET_ONNX_SESSION_CACHE:
                return _ASSET_ONNX_SESSION_CACHE[cache_key]
            if len(_ASSET_ONNX_SESSION_CACHE) > 8:
                _ASSET_ONNX_SESSION_CACHE.clear()
            sess = ort.InferenceSession(raw_bytes, providers=["CPUExecutionProvider"])
            _ASSET_ONNX_SESSION_CACHE[cache_key] = sess
            return sess
        except Exception:
            return None

    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        import onnxruntime as ort

        resolved = str(p.resolve())
        mtime = os.path.getmtime(resolved)
        if resolved in _ONNX_SESSION_CACHE:
            cached_mtime, cached_sess = _ONNX_SESSION_CACHE[resolved]
            if cached_mtime == mtime:
                return cached_sess
        sess = ort.InferenceSession(resolved, providers=["CPUExecutionProvider"])
        _ONNX_SESSION_CACHE[resolved] = (mtime, sess)
        return sess
    except Exception:
        return None


def _resize_rgb_array(arr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resizes an (H, W, 3) float32 [0, 1] array to (target_h, target_w, 3)."""
    if arr.shape[0] == target_h and arr.shape[1] == target_w:
        return arr
    pil_img = array_to_pil(arr, arr.shape[1], arr.shape[0]).resize(
        (target_w, target_h), Image.Resampling.BILINEAR
    )
    return pil_to_color_array(pil_img)


def _resize_mask_array(mask: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resizes an (H, W) float32 [0, 1] mask to (target_h, target_w)."""
    if mask.shape[0] == target_h and mask.shape[1] == target_w:
        return mask
    pil_m = Image.fromarray(np.clip(mask, 0.0, 1.0).astype(np.float32), mode="F").resize(
        (target_w, target_h), Image.Resampling.BILINEAR
    )
    return np.clip(np.asarray(pil_m, dtype=np.float32), 0.0, 1.0)


def _normalize_matte_array(arr: np.ndarray, raw_dtype: Any) -> np.ndarray:
    """Normalizes a raw ONNX matte output array into [0, 1] float32."""
    f_arr = np.asarray(arr, dtype=np.float32)
    if raw_dtype == np.uint8 or (f_arr.min() >= 0.0 and 1.05 < f_arr.max() <= 255.0):
        return np.clip(f_arr / 255.0, 0.0, 1.0).astype(np.float32)
    if f_arr.min() >= -1e-3 and f_arr.max() <= 1.0 + 1e-3:
        return np.clip(f_arr, 0.0, 1.0).astype(np.float32)
    return (1.0 / (1.0 + np.exp(-np.clip(f_arr, -50.0, 50.0)))).astype(np.float32)


def _resolve_matting_bg_array(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> np.ndarray:
    """
    Resolves the background color array (H, W, 3) float32 [0, 1] from the BG Color input
    port, falling back to the BG Color parameter (default = black (0, 0, 0)).
    """
    in_bg = None
    for key in ("bg_color", "bgColor", "BGColor", "bg", "background_color", "BG Color"):
        if key in inputs and inputs[key] is not None:
            in_bg = inputs[key]
            break

    if in_bg is not None:
        if in_bg.ndim == 1 and in_bg.shape[0] >= 3:
            c = np.clip(in_bg[:3], 0.0, 255.0).astype(np.float32)
            if c.max() > 1.0:
                c = c / 255.0
            return np.broadcast_to(c[None, None, :], (height, width, 3)).copy()
        elif in_bg.ndim == 2:
            resized_m = _resize_mask_array(in_bg, width, height)
            return ensure_color(resized_m, width, height)
        else:
            rgb = np.clip(in_bg[:, :, :3], 0.0, 1.0).astype(np.float32)
            return _resize_rgb_array(rgb, width, height)

    raw_col: Any = (0, 0, 0)
    for key in ("bg_color", "bgColor", "BGColor", "bg", "background_color", "BG Color"):
        if key in params and params[key] is not None:
            raw_col = params[key]
            break

    if isinstance(raw_col, str):
        from texturang.model import hex_to_rgb

        try:
            r, g, b = hex_to_rgb(raw_col)
            rgb_norm = (r / 255.0, g / 255.0, b / 255.0)
        except ValueError:
            rgb_norm = (0.0, 0.0, 0.0)
    elif isinstance(raw_col, (list, tuple, np.ndarray)) and len(raw_col) >= 3:
        r_v, g_v, b_v = float(raw_col[0]), float(raw_col[1]), float(raw_col[2])
        if (
            all(isinstance(x, (float, np.floating)) for x in (raw_col[0], raw_col[1], raw_col[2]))
            and max(r_v, g_v, b_v) <= 1.0
        ):
            rgb_norm = (
                max(0.0, min(1.0, r_v)),
                max(0.0, min(1.0, g_v)),
                max(0.0, min(1.0, b_v)),
            )
        else:
            rgb_norm = (
                max(0.0, min(255.0, r_v)) / 255.0,
                max(0.0, min(255.0, g_v)) / 255.0,
                max(0.0, min(255.0, b_v)) / 255.0,
            )
    else:
        rgb_norm = (0.0, 0.0, 0.0)

    bg_arr = np.empty((height, width, 3), dtype=np.float32)
    bg_arr[:, :, 0] = rgb_norm[0]
    bg_arr[:, :, 1] = rgb_norm[1]
    bg_arr[:, :, 2] = rgb_norm[2]
    return bg_arr


_BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)


def _quantize_scalar_array(
    arr: np.ndarray, levels: int, softness: float
) -> np.ndarray:
    """Quantizes a normalized [0, 1] array into `levels` bands with optional soft tanh transitions."""
    n_steps = float(max(1, levels - 1))
    if softness <= 1e-4:
        return np.clip(np.round(arr * n_steps) / n_steps, 0.0, 1.0).astype(np.float32)
    s = max(0.02, min(1.0, softness * 0.5))
    u = np.clip(arr, 0.0, 1.0 - 1e-6) * n_steps
    idx = np.floor(u)
    frac = u - idx
    norm_tanh = math.tanh(0.5 / s)
    smooth_f = 0.5 * (1.0 + np.tanh((frac - 0.5) / s) / max(1e-5, norm_tanh))
    return np.clip((idx + smooth_f) / n_steps, 0.0, 1.0).astype(np.float32)


def _resolve_input_or_param_rgb(
    inputs: Dict[str, np.ndarray],
    port_name: str,
    params: Dict[str, Any],
    param_name: str,
    default_rgb: RGB,
) -> RGB:
    """Resolves an RGB tuple from an optional color input port or falls back to a color parameter."""
    arr = inputs.get(port_name)
    if arr is not None:
        if arr.ndim == 3 and arr.shape[2] >= 3:
            r = int(np.clip(np.mean(arr[:, :, 0]) * 255.0, 0, 255))
            g = int(np.clip(np.mean(arr[:, :, 1]) * 255.0, 0, 255))
            b = int(np.clip(np.mean(arr[:, :, 2]) * 255.0, 0, 255))
            return (r, g, b)
        elif arr.ndim == 2:
            v = int(np.clip(np.mean(arr) * 255.0, 0, 255))
            return (v, v, v)
    raw = params.get(param_name, default_rgb)
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        return (int(raw[0]), int(raw[1]), int(raw[2]))
    return default_rgb


def _prepare_draw_canvases(
    width: int, height: int, inputs: Dict[str, np.ndarray]
) -> Tuple[Image.Image, Image.Image]:
    """Creates (color_pil, mask_pil) for ImageDraw primitive nodes."""
    base_in = inputs.get("in")
    if base_in is not None:
        color_pil = array_to_pil(base_in, width, height)
    else:
        color_pil = Image.new("RGB", (width, height), (0, 0, 0))
    mask_pil = Image.new("L", (width, height), 0)
    return color_pil, mask_pil


def _tile_offsets(width: int, height: int, tile_wrap: bool) -> Tuple[Tuple[int, int], ...]:
    if not tile_wrap:
        return ((0, 0),)
    return (
        (-width, -height),
        (0, -height),
        (width, -height),
        (-width, 0),
        (0, 0),
        (width, 0),
        (-width, height),
        (0, height),
        (width, height),
    )


def _input_points(inputs: Dict[str, np.ndarray], key: str, def_pt: Tuple[float,float]) -> np.ndarray:
    in_points = inputs.get("points", None)
    if in_points is not None:
        return in_points
    else:
        return np.array([def_pt])


def _generate_fallback_checker(width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generates a fallback checkerboard color image (H,W,3) and mask (H,W) in [0, 1]."""
    yy, xx = np.mgrid[0:height, 0:width]
    cell_w = max(1, width // 8)
    cell_h = max(1, height // 8)
    parity = ((xx // cell_w) + (yy // cell_h)) % 2
    col_a = np.array([0.28, 0.31, 0.38], dtype=np.float32)
    col_b = np.array([0.62, 0.66, 0.74], dtype=np.float32)
    color = np.where(parity[:, :, None] == 0, col_a, col_b).astype(np.float32)
    mask = np.where(parity == 0, 0.0, 1.0).astype(np.float32)
    return color, mask


def _math_get_operand(val: Any, fallback: float, width: int, height: int) -> Any:
    if val is None:
        return float(fallback)
    if isinstance(val, (int, float)):
        return float(val)
    arr = np.asarray(val, dtype=np.float32)
    if arr.ndim >= 2 and (arr.shape[0] != height or arr.shape[1] != width):
        if arr.ndim == 2:
            pil = Image.fromarray(arr).resize((width, height), Image.Resampling.BILINEAR)
            return np.asarray(pil, dtype=np.float32)
        elif arr.ndim == 3:
            pil = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(
                (width, height), Image.Resampling.BILINEAR
            )
            return np.asarray(pil, dtype=np.float32) / 255.0
    return arr


def _math_broadcast(a: Any, b: Any) -> Tuple[Any, Any]:
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.ndim == 3 and b.ndim == 2:
            return a, b[:, :, None]
        if a.ndim == 2 and b.ndim == 3:
            return a[:, :, None], b
    return a, b


def _math_output(res: Any, width: int, height: int, clamp: bool = False) -> Dict[str, np.ndarray]:
    if isinstance(res, (int, float)):
        arr = np.full((height, width), float(res), dtype=np.float32)
    else:
        arr = np.asarray(res, dtype=np.float32)
        if arr.ndim == 0:
            arr = np.full((height, width), float(arr), dtype=np.float32)
    if clamp:
        arr = np.clip(arr, 0.0, 1.0)
    return {"out": arr}


def _math_safe_pow(a: Any, b: Any) -> Any:
    is_arr_a = isinstance(a, np.ndarray)
    is_arr_b = isinstance(b, np.ndarray)
    if not is_arr_a and not is_arr_b:
        if a >= 0:
            return float(a ** b)
        if int(b) == b:
            return float((-1.0 if (int(b) % 2 != 0) else 1.0) * (abs(a) ** b))
        return float(np.sign(a) * (abs(a) ** b))
    sign_a = np.sign(a) if is_arr_a else (1.0 if a >= 0 else -1.0)
    abs_a = np.abs(a) if is_arr_a else abs(a)
    int_b = (np.floor(b) == b) if is_arr_b else (int(b) == b)
    powered = np.power(abs_a, b)
    if is_arr_a or is_arr_b:
        neg_res = np.where(int_b, np.where((b % 2) != 0, -powered, powered), sign_a * powered)
        res = np.where(a >= 0, powered, neg_res)
        return np.nan_to_num(res, nan=0.0, posinf=1e4, neginf=-1e4)
    return np.nan_to_num(powered, nan=0.0)


MATH_HEADER_COLOR: RGB = (70, 130, 180)
