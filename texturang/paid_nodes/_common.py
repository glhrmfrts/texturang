from __future__ import annotations

import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from texturang.model import (
    ParamDef,
    PortDef,
    Project,
    ProjectPalette,
    RGB,
    TextureGraph,
)
from texturang.nodes import (
    NodeTypeSpec,
    apply_xy_offset,
    array_to_pil,
    create_node,
    pil_to_color_array,
    register_node_type,
)



def _clamp_byte(v: float) -> int:
    return max(0, min(255, int(round(v))))


def _mix_rgb(a: RGB, b: RGB, t: float) -> RGB:
    return (
        _clamp_byte(a[0] + (b[0] - a[0]) * t),
        _clamp_byte(a[1] + (b[1] - a[1]) * t),
        _clamp_byte(a[2] + (b[2] - a[2]) * t),
    )


def _scale_rgb(c: RGB, factor: float) -> RGB:
    return (
        _clamp_byte(c[0] * factor),
        _clamp_byte(c[1] * factor),
        _clamp_byte(c[2] * factor),
    )


def _luminance(c: RGB) -> float:
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def _saturation(c: RGB) -> float:
    mx = max(c) / 255.0
    mn = min(c) / 255.0
    if mx == 0:
        return 0.0
    return (mx - mn) / mx


def _rgb_to_arr(color: RGB, width: int, height: int) -> np.ndarray:
    arr = np.empty((height, width, 3), dtype=np.float32)
    arr[:, :, 0] = color[0] / 255.0
    arr[:, :, 1] = color[1] / 255.0
    arr[:, :, 2] = color[2] / 255.0
    return arr


def _arr_to_mean_rgb(arr: Optional[np.ndarray], fallback: RGB) -> RGB:
    if arr is None:
        return fallback
    if arr.ndim == 2:
        v = _clamp_byte(float(arr.mean()) * 255.0)
        return (v, v, v)
    return (
        _clamp_byte(float(arr[:, :, 0].mean()) * 255.0),
        _clamp_byte(float(arr[:, :, 1].mean()) * 255.0),
        _clamp_byte(float(arr[:, :, 2].mean()) * 255.0),
    )


def compute_theme_palette_roles(
    palette_colors: List[RGB], role_blend: float = 1.0
) -> Dict[str, RGB]:
    """
    Maps a list of palette RGB colors into the dark-fantasy architectural material
    roles defined in ref/scripts/TextureGenLib.py (ThemePalette).
    """
    if not palette_colors:
        palette_colors = [
            (52, 51, 48),
            (69, 70, 42),
            (126, 89, 32),
            (220, 133, 31),
            (255, 167, 55),
        ]

    by_lum = sorted(palette_colors, key=_luminance)
    by_sat = sorted(palette_colors, key=_saturation, reverse=True)

    darkest = by_lum[0]
    dark_mid = by_lum[1] if len(by_lum) > 1 else darkest
    mid = by_lum[len(by_lum) // 2]
    light_mid = by_lum[-2] if len(by_lum) > 1 else mid
    lightest = by_lum[-1]
    most_saturated = by_sat[0]

    ref_ink = (18, 19, 30)
    ref_slate_dark = (52, 58, 92)
    ref_slate_mid = (98, 108, 152)
    ref_slate_light = (162, 174, 214)
    ref_inlay = (195, 205, 232)
    ref_parchment = (196, 174, 154)
    ref_maroon = (108, 44, 64)
    ref_wood = (128, 78, 62)
    ref_iron_dark = (42, 46, 60)
    ref_iron_base = (78, 88, 110)
    ref_iron_light = (156, 172, 204)

    rb = max(0.0, min(1.0, float(role_blend)))

    ink = _mix_rgb(ref_ink, _scale_rgb(darkest, 0.35), 0.45 * rb + (1.0 - rb))
    ink_soft = _mix_rgb(ink, ref_slate_dark, 0.42 * rb)

    stone_shadow = _mix_rgb(ref_slate_dark, dark_mid, 0.55 * rb + (1.0 - rb))
    stone_base = _mix_rgb(ref_slate_mid, mid, 0.55 * rb + (1.0 - rb))
    stone_light = _mix_rgb(ref_slate_light, light_mid, 0.50 * rb + (1.0 - rb))
    stone_inlay = _mix_rgb(ref_inlay, lightest, 0.45 * rb + (1.0 - rb))
    parchment = _mix_rgb(ref_parchment, lightest, 0.35 * rb + (1.0 - rb))
    maroon = _mix_rgb(ref_maroon, most_saturated, 0.45 * rb + (1.0 - rb))

    wood_base = _mix_rgb(ref_wood, dark_mid, 0.28 * rb + (1.0 - rb))
    wood_light = _mix_rgb(wood_base, light_mid, 0.32 * rb + (1.0 - rb))
    wood_dark = _mix_rgb(_scale_rgb(wood_base, 0.55), ink, 0.35 * rb)
    ref_wood_warm = (168, 98, 48)
    wood_warm = _mix_rgb(ref_wood_warm, wood_light, 0.45 * rb + (1.0 - rb))

    iron_dark = _mix_rgb(ref_iron_dark, darkest, 0.35 * rb + (1.0 - rb))
    iron_base = _mix_rgb(ref_iron_base, dark_mid, 0.30 * rb + (1.0 - rb))
    iron_light = _mix_rgb(ref_iron_light, light_mid, 0.35 * rb + (1.0 - rb))

    ref_brass_shadow = (75, 42, 16)
    ref_brass_base = (168, 108, 34)
    ref_brass_light = (226, 172, 68)
    ref_brass_spec = (255, 230, 135)

    brass_shadow = _mix_rgb(ref_brass_shadow, darkest, 0.30 * rb + (1.0 - rb))
    brass_base = _mix_rgb(ref_brass_base, most_saturated, 0.25 * rb + (1.0 - rb))
    brass_light = _mix_rgb(ref_brass_light, lightest, 0.30 * rb + (1.0 - rb))
    brass_spec = _mix_rgb(ref_brass_spec, (255, 255, 255), 0.25)

    ref_flesh_dark = (104, 26, 46)
    ref_flesh_mid = (156, 38, 56)
    ref_flesh_bright = (198, 62, 74)
    ref_flesh_highlight = (232, 118, 122)
    ref_crevice_deep = (58, 18, 38)
    ref_vein = (125, 18, 38)
    ref_eldritch_glow = (110, 210, 245)

    flesh_dark = _mix_rgb(ref_flesh_dark, darkest, 0.35 * rb + (1.0 - rb))
    flesh_base = _mix_rgb(ref_flesh_mid, most_saturated, 0.30 * rb + (1.0 - rb))
    flesh_bright = _mix_rgb(ref_flesh_bright, most_saturated, 0.35 * rb + (1.0 - rb))
    flesh_highlight = _mix_rgb(ref_flesh_highlight, lightest, 0.30 * rb + (1.0 - rb))
    crevice_deep = _mix_rgb(ref_crevice_deep, darkest, 0.40 * rb + (1.0 - rb))
    vein_color = _mix_rgb(ref_vein, dark_mid, 0.30 * rb + (1.0 - rb))
    eldritch_glow = _mix_rgb(ref_eldritch_glow, lightest, 0.40 * rb + (1.0 - rb))

    ref_fur_dark = (42, 34, 28)
    ref_fur_base = (78, 64, 52)
    ref_fur_light = (124, 106, 88)
    ref_decay = (118, 126, 52)
    ref_bone = (224, 214, 188)
    ref_eye = (195, 34, 42)

    fur_dark = _mix_rgb(ref_fur_dark, darkest, 0.40 * rb + (1.0 - rb))
    fur_base = _mix_rgb(ref_fur_base, dark_mid, 0.35 * rb + (1.0 - rb))
    fur_light = _mix_rgb(ref_fur_light, light_mid, 0.35 * rb + (1.0 - rb))
    flesh_raw = _mix_rgb(flesh_base, crevice_deep, 0.30)
    decay_color = _mix_rgb(ref_decay, most_saturated, 0.40 * rb + (1.0 - rb))
    bone_incisor = _mix_rgb(ref_bone, lightest, 0.30 * rb + (1.0 - rb))
    eye_color = _mix_rgb(ref_eye, most_saturated, 0.35 * rb + (1.0 - rb))

    ref_peel_dark = (142, 105, 26)
    ref_peel_base = (236, 196, 42)
    ref_peel_bright = (252, 224, 76)
    ref_peel_highlight = (255, 246, 178)
    ref_stem = (66, 54, 28)
    ref_pulp = (246, 238, 208)

    peel_dark = _mix_rgb(ref_peel_dark, darkest, 0.35 * rb + (1.0 - rb))
    peel_base = _mix_rgb(ref_peel_base, most_saturated, 0.30 * rb + (1.0 - rb))
    peel_bright = _mix_rgb(ref_peel_bright, light_mid, 0.35 * rb + (1.0 - rb))
    peel_highlight = _mix_rgb(ref_peel_highlight, lightest, 0.30 * rb + (1.0 - rb))
    stem_color = _mix_rgb(ref_stem, dark_mid, 0.35 * rb + (1.0 - rb))
    pulp_base = _mix_rgb(ref_pulp, lightest, 0.25 * rb + (1.0 - rb))

    return {
        "stone_base": stone_base,
        "stone_light": stone_light,
        "stone_shadow": stone_shadow,
        "stone_inlay": stone_inlay,
        "wood_base": wood_base,
        "wood_light": wood_light,
        "wood_dark": wood_dark,
        "wood_warm": wood_warm,
        "ink": ink,
        "ink_soft": ink_soft,
        "parchment": parchment,
        "maroon": maroon,
        "iron_base": iron_base,
        "iron_light": iron_light,
        "iron_dark": iron_dark,
        "brass_base": brass_base,
        "brass_light": brass_light,
        "brass_shadow": brass_shadow,
        "brass_spec": brass_spec,
        "flesh_base": flesh_base,
        "flesh_dark": flesh_dark,
        "flesh_bright": flesh_bright,
        "flesh_highlight": flesh_highlight,
        "crevice_deep": crevice_deep,
        "vein_color": vein_color,
        "eldritch_glow": eldritch_glow,
        "fur_base": fur_base,
        "fur_dark": fur_dark,
        "fur_light": fur_light,
        "flesh_raw": flesh_raw,
        "decay_color": decay_color,
        "bone_incisor": bone_incisor,
        "eye_color": eye_color,
        "peel_base": peel_base,
        "peel_dark": peel_dark,
        "peel_bright": peel_bright,
        "peel_highlight": peel_highlight,
        "stem_color": stem_color,
        "pulp_base": pulp_base,
    }


def resolve_theme_palette_roles(
    params: Dict[str, Any], palettes: List[ProjectPalette]
) -> Dict[str, RGB]:
    pal_id = str(params.get("palette_id", "pal_palette_amber"))
    role_blend = float(params.get("role_blend", 1.0))

    target_pal: Optional[ProjectPalette] = None
    for p in palettes:
        if p.id == pal_id or p.name.lower() == pal_id.lower():
            target_pal = p
            break
    if target_pal is None and palettes:
        target_pal = palettes[0]

    cols = [c.color for c in target_pal.colors] if (target_pal and target_pal.colors) else []
    return compute_theme_palette_roles(cols, role_blend=role_blend)


def tileable_value_noise(width: int, height: int, scale: int, seed: int) -> np.ndarray:
    """Generates smooth, seamlessly tileable 2D value noise in [0, 1] via bicubic grid upsampling."""
    scale = max(1, int(scale))
    rng = np.random.default_rng(int(seed))
    grid_w = max(2, width // scale)
    grid_h = max(2, height // scale)
    grid = rng.random((grid_h, grid_w), dtype=np.float32)

    padded = np.pad(grid, pad_width=2, mode="wrap")
    pil_grid = Image.fromarray((padded * 255.0).astype(np.uint8), mode="L")
    resized = pil_grid.resize(
        (width + 4 * scale, height + 4 * scale),
        resample=Image.Resampling.BICUBIC,
    )
    cropped = resized.crop((2 * scale, 2 * scale, 2 * scale + width, 2 * scale + height))
    return np.asarray(cropped, dtype=np.float32) / 255.0


def tileable_fbm(
    width: int, height: int, base_scale: int, octaves: int = 4, seed: int = 42
) -> np.ndarray:
    """Multi-octave seamless fractal Brownian motion in [0, 1]."""
    total = np.zeros((height, width), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    for i in range(max(1, int(octaves))):
        sc = max(2, base_scale // (2 ** i))
        total += tileable_value_noise(width, height, sc, int(seed) + i * 101) * amp
        amp_sum += amp
        amp *= 0.5
    if amp_sum > 0:
        total /= amp_sum
    mn, mx = float(total.min()), float(total.max())
    if mx > mn:
        total = (total - mn) / (mx - mn)
    return total


def draw_wobbly_line(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: RGB,
    width: int = 3,
    segments: int = 12,
    jitter: float = 1.8,
    rng: Optional[random.Random] = None,
) -> None:
    """Draws a hand-inked line with organic midpoint displacement wobble."""
    r = rng or random
    pts: List[Tuple[float, float]] = []
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    nx = -dy / length if length > 1e-5 else 0.0
    ny = dx / length if length > 1e-5 else 0.0

    for i in range(segments + 1):
        t = i / segments
        envelope = math.sin(t * math.pi)
        offset = (r.random() - 0.5) * 2.0 * jitter * envelope
        x = p0[0] + dx * t + nx * offset
        y = p0[1] + dy * t + ny * offset
        pts.append((x, y))

    draw.line(pts, fill=color, width=max(1, int(width)), joint="curve")


def draw_cross_hatching(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    color: RGB,
    spacing: int = 9,
    length: int = 14,
    width: int = 1,
    seed: int = 1,
    border_only: bool = True,
    border_thickness: int = 22,
) -> None:
    """Adds subtle hand-drawn diagonal ink cross-hatching in block crevices."""
    rng = random.Random(seed)
    x0, y0, x1, y1 = box
    spacing = max(2, int(spacing))
    for y in range(y0 + 3, y1 - 3, spacing):
        for x in range(x0 + 3, x1 - 3, spacing):
            if border_only:
                dist = min(x - x0, x1 - x, y - y0, y1 - y)
                if dist > border_thickness:
                    continue
                prob = 1.0 - (dist / max(1, border_thickness))
                if rng.random() > prob * 0.85:
                    continue
            else:
                if rng.random() > 0.35:
                    continue

            jx = x + rng.uniform(-2.0, 2.0)
            jy = y + rng.uniform(-2.0, 2.0)
            half = length * rng.uniform(0.35, 0.6)
            draw.line(
                [(jx - half, jy + half), (jx + half, jy - half)],
                fill=color,
                width=max(1, int(width)),
            )


def draw_stone_crack(
    draw: ImageDraw.ImageDraw,
    start: Tuple[float, float],
    angle: float,
    steps: int,
    step_len: float,
    ink_color: RGB,
    highlight_color: RGB,
    rng: random.Random,
    scale: float = 1.0,
) -> None:
    """Draws a jagged hand-inked surface crack with a faint bevel highlight."""
    pts = [start]
    curr = start
    curr_angle = angle
    for _ in range(steps):
        curr_angle += rng.uniform(-0.55, 0.55)
        nx = curr[0] + math.cos(curr_angle) * step_len * rng.uniform(0.6, 1.3)
        ny = curr[1] + math.sin(curr_angle) * step_len * rng.uniform(0.6, 1.3)
        pts.append((nx, ny))
        curr = (nx, ny)

    off = 1.5 * scale
    hl_pts = [(p[0] + off, p[1] + off) for p in pts]
    draw.line(hl_pts, fill=highlight_color, width=max(1, int(round(1 * scale))))
    draw.line(pts, fill=ink_color, width=max(1, int(round(2 * scale))))


def draw_stone_block(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    fill_color: RGB,
    bevel_light: RGB,
    bevel_shadow: RGB,
    ink_color: RGB,
    ink_soft: RGB,
    rng: random.Random,
    mortar_width: int = 5,
    chip_corners: bool = True,
    scale: float = 1.0,
) -> None:
    """Draws a single hand-painted stone slab/block with bevels, chips, cracks, and cross-hatching."""
    x0, y0, x1, y1 = box
    mw = max(1, int(round(mortar_width * scale)))
    pad = mw // 2 + max(1, int(round(scale)))
    bx0, by0, bx1, by1 = x0 + pad, y0 + pad, x1 - pad, y1 - pad
    min_span = max(2, int(round(8 * scale)))
    if bx1 <= bx0 + min_span or by1 <= by0 + min_span:
        return

    draw.rectangle([bx0, by0, bx1, by1], fill=fill_color)

    bevel_w = max(
        max(1, int(round(3 * scale))),
        min(max(1, int(round(10 * scale))), (bx1 - bx0) // 18),
    )
    for i in range(bevel_w):
        t = 1.0 - (i / bevel_w)
        hl = _mix_rgb(fill_color, bevel_light, 0.55 * t)
        sh = _mix_rgb(fill_color, bevel_shadow, 0.65 * t)
        draw.line([(bx0 + i, by0 + i), (bx1 - i, by0 + i)], fill=hl, width=1)
        draw.line([(bx0 + i, by0 + i), (bx0 + i, by1 - i)], fill=hl, width=1)
        draw.line([(bx0 + i, by1 - i), (bx1 - i, by1 - i)], fill=sh, width=1)
        draw.line([(bx1 - i, by0 + i), (bx1 - i, by1 - i)], fill=sh, width=1)

    draw_cross_hatching(
        draw,
        (bx0, by0, bx1, by1),
        color=ink_soft,
        spacing=max(2, int(round(10 * scale))),
        length=max(2, int(round(11 * scale))),
        width=max(1, int(round(scale))),
        seed=rng.randint(0, 99999),
        border_only=True,
        border_thickness=max(max(2, int(round(12 * scale))), (bx1 - bx0) // 7),
    )

    margin = max(2, int(round(16 * scale)))
    if rng.random() < 0.55 and (bx1 - bx0) > margin * 2 and (by1 - by0) > margin * 2:
        cx = rng.uniform(bx0 + margin, bx1 - margin)
        cy = rng.uniform(by0 + margin, by1 - margin)
        draw_stone_crack(
            draw,
            (cx, cy),
            rng.uniform(0, math.tau),
            steps=rng.randint(3, 6),
            step_len=rng.uniform(8 * scale, 16 * scale),
            ink_color=ink_soft,
            highlight_color=bevel_light,
            rng=rng,
            scale=scale,
        )

    if chip_corners:
        for cx, cy, dx, dy in (
            (bx0, by0, 1, 1),
            (bx1, by0, -1, 1),
            (bx0, by1, 1, -1),
            (bx1, by1, -1, -1),
        ):
            if rng.random() < 0.65:
                ch_x = max(1, int(round(rng.randint(6, 16) * scale)))
                ch_y = max(1, int(round(rng.randint(6, 16) * scale)))
                poly = [
                    (cx, cy),
                    (cx + dx * ch_x, cy),
                    (cx, cy + dy * ch_y),
                ]
                draw.polygon(poly, fill=ink_color)

    jit = 1.4 * scale
    draw_wobbly_line(draw, (bx0, by0), (bx1, by0), ink_color, width=mw, jitter=jit, rng=rng)
    draw_wobbly_line(draw, (bx1, by0), (bx1, by1), ink_color, width=mw, jitter=jit, rng=rng)
    draw_wobbly_line(draw, (bx1, by1), (bx0, by1), ink_color, width=mw, jitter=jit, rng=rng)
    draw_wobbly_line(draw, (bx0, by1), (bx0, by0), ink_color, width=mw, jitter=jit, rng=rng)


def _draw_iron_rivet(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r: int,
    iron_base: RGB,
    iron_light: RGB,
    ink_color: RGB,
    scale: float = 1.0,
) -> None:
    """Draws a hand-forged circular iron stud/rivet with ink outline, shadow and bevel highlight."""
    rad = max(1, int(round(r * scale)))
    off = max(1, int(round(1 * scale)))
    ow = max(1, int(round(2 * scale)))
    draw.ellipse([cx - rad + off, cy - rad + off, cx + rad + off, cy + rad + off], fill=ink_color)
    draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=iron_base, outline=ink_color, width=ow)
    hl_r = max(1, rad - max(1, int(round(2 * scale))))
    draw.ellipse([cx - rad + off, cy - rad + off, cx - rad + off + hl_r, cy - rad + off + hl_r], fill=iron_light)


def catmull_rom(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    num_pts: int = 8,
) -> List[Tuple[float, float]]:
    pts = []
    for i in range(num_pts):
        t = i / float(num_pts)
        t2 = t * t
        t3 = t2 * t
        x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
        y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
        pts.append((x, y))
    return pts


def get_stomach_contour(
    cx: float, cy: float, r: float, scale_mult: float = 1.0, offset_x: float = 0.0, offset_y: float = 0.0
) -> List[Tuple[float, float]]:
    cur_r = r * scale_mult
    ccx = cx + offset_x
    ccy = cy + offset_y
    ctrl = [
        (ccx + 0.06 * cur_r, ccy - 0.75 * cur_r),  # Esophagus right
        (ccx - 0.12 * cur_r, ccy - 0.72 * cur_r),  # Cardiac notch
        (ccx - 0.38 * cur_r, ccy - 0.82 * cur_r),  # Fundus apex
        (ccx - 0.68 * cur_r, ccy - 0.62 * cur_r),  # Fundus shoulder
        (ccx - 0.85 * cur_r, ccy - 0.25 * cur_r),  # Greater curvature upper
        (ccx - 0.88 * cur_r, ccy + 0.15 * cur_r),  # Greater curvature mid
        (ccx - 0.72 * cur_r, ccy + 0.52 * cur_r),  # Greater curvature lower
        (ccx - 0.45 * cur_r, ccy + 0.76 * cur_r),  # Inferior pole
        (ccx - 0.08 * cur_r, ccy + 0.80 * cur_r),  # Pyloric antrum bottom
        (ccx + 0.32 * cur_r, ccy + 0.66 * cur_r),  # Pyloric antrum lower sweep
        (ccx + 0.62 * cur_r, ccy + 0.46 * cur_r),  # Pyloric canal lower
        (ccx + 0.76 * cur_r, ccy + 0.26 * cur_r),  # Duodenal exit lower
        (ccx + 0.78 * cur_r, ccy + 0.14 * cur_r),  # Duodenal cap tip
        (ccx + 0.68 * cur_r, ccy + 0.10 * cur_r),  # Duodenal exit upper
        (ccx + 0.52 * cur_r, ccy + 0.22 * cur_r),  # Pyloric canal upper
        (ccx + 0.28 * cur_r, ccy + 0.24 * cur_r),  # Angular notch
        (ccx + 0.12 * cur_r, ccy + 0.02 * cur_r),  # Lesser curvature mid
        (ccx + 0.08 * cur_r, ccy - 0.35 * cur_r),  # Lesser curvature upper
        (ccx + 0.14 * cur_r, ccy - 0.62 * cur_r),  # Esophagus right junction
    ]
    n = len(ctrl)
    full_pts: List[Tuple[float, float]] = []
    for i in range(n):
        p0 = ctrl[(i - 1) % n]
        p1 = ctrl[i]
        p2 = ctrl[(i + 1) % n]
        p3 = ctrl[(i + 2) % n]
        full_pts.extend(catmull_rom(p0, p1, p2, p3, num_pts=8))
    return full_pts


def get_brain_contour(
    cx: float, cy: float, r: float, scale_mult: float = 1.0, offset_x: float = 0.0, offset_y: float = 0.0
) -> List[Tuple[float, float]]:
    cur_r = r * scale_mult
    ccx = cx + offset_x
    ccy = cy + offset_y
    ctrl = [
        (ccx, ccy - 0.74 * cur_r),                    # Superior longitudinal cleft
        (ccx - 0.22 * cur_r, ccy - 0.85 * cur_r),     # Left superior frontal gyrus apex
        (ccx - 0.48 * cur_r, ccy - 0.82 * cur_r),     # Left frontal-parietal dome
        (ccx - 0.72 * cur_r, ccy - 0.65 * cur_r),     # Left upper parietal curvature
        (ccx - 0.88 * cur_r, ccy - 0.35 * cur_r),     # Left superior temporal bulge
        (ccx - 0.90 * cur_r, ccy - 0.02 * cur_r),     # Left middle temporal maximum span
        (ccx - 0.82 * cur_r, ccy + 0.28 * cur_r),     # Left inferior temporal sulcus indent
        (ccx - 0.66 * cur_r, ccy + 0.52 * cur_r),     # Left cerebellar hemisphere lateral bulge
        (ccx - 0.45 * cur_r, ccy + 0.68 * cur_r),     # Left cerebellar inferior pole
        (ccx - 0.22 * cur_r, ccy + 0.65 * cur_r),     # Left cerebello-medullary junction
        (ccx - 0.18 * cur_r, ccy + 0.86 * cur_r),     # Brainstem / medulla left flank
        (ccx - 0.08 * cur_r, ccy + 0.96 * cur_r),     # Brainstem base left
        (ccx + 0.08 * cur_r, ccy + 0.96 * cur_r),     # Brainstem base right
        (ccx + 0.18 * cur_r, ccy + 0.86 * cur_r),     # Brainstem / medulla right flank
        (ccx + 0.22 * cur_r, ccy + 0.65 * cur_r),     # Right cerebello-medullary junction
        (ccx + 0.45 * cur_r, ccy + 0.68 * cur_r),     # Right cerebellar inferior pole
        (ccx + 0.66 * cur_r, ccy + 0.52 * cur_r),     # Right cerebellar hemisphere lateral bulge
        (ccx + 0.82 * cur_r, ccy + 0.28 * cur_r),     # Right inferior temporal sulcus indent
        (ccx + 0.90 * cur_r, ccy - 0.02 * cur_r),     # Right middle temporal maximum span
        (ccx + 0.88 * cur_r, ccy - 0.35 * cur_r),     # Right superior temporal bulge
        (ccx + 0.72 * cur_r, ccy - 0.65 * cur_r),     # Right upper parietal curvature
        (ccx + 0.48 * cur_r, ccy - 0.82 * cur_r),     # Right frontal-parietal dome
        (ccx + 0.22 * cur_r, ccy - 0.85 * cur_r),     # Right superior frontal gyrus apex
    ]
    n = len(ctrl)
    full_pts: List[Tuple[float, float]] = []
    for i in range(n):
        p0 = ctrl[(i - 1) % n]
        p1 = ctrl[i]
        p2 = ctrl[(i + 1) % n]
        p3 = ctrl[(i + 2) % n]
        full_pts.extend(catmull_rom(p0, p1, p2, p3, num_pts=8))
    return full_pts
