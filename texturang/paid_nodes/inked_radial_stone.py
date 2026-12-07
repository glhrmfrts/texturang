from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from texturang.model import ParamDef, PortDef, RGB
from texturang.nodes import NodeTypeSpec, array_to_pil, pil_to_color_array
from texturang.paid_nodes._common import (
    _arr_to_mean_rgb,
    _mix_rgb,
    draw_stone_crack,
)


def _world_to_px(
    wx: float,
    wy: float,
    wx_min: float,
    wy_min: float,
    world_span: float,
    width: int,
    height: int,
) -> Tuple[float, float]:
    px = (wx - wx_min) / world_span * width
    py = (wy - wy_min) / world_span * height
    return (px, py)


def _wobbly_arc_world(
    r: float,
    a0: float,
    a1: float,
    steps: int,
    jitter_world: float,
    rng: random.Random,
) -> List[Tuple[float, float]]:
    """Generates a deterministic hand-inked wobbly arc in world coordinates."""
    pts: List[Tuple[float, float]] = []
    steps = max(3, int(steps))
    for i in range(steps + 1):
        t = i / steps
        ang = a0 + (a1 - a0) * t
        env = math.sin(t * math.pi)
        dr = (rng.random() - 0.5) * 2.0 * jitter_world * env
        rr = max(0.0, r + dr)
        pts.append((math.cos(ang) * rr, math.sin(ang) * rr))
    return pts


def _wobbly_radial_world(
    r0: float,
    r1: float,
    ang: float,
    steps: int,
    jitter_world: float,
    rng: random.Random,
) -> List[Tuple[float, float]]:
    """Generates a deterministic hand-inked wobbly radial segment in world coordinates."""
    pts: List[Tuple[float, float]] = []
    steps = max(3, int(steps))
    ca, sa = math.cos(ang), math.sin(ang)
    nx, ny = -sa, ca
    for i in range(steps + 1):
        t = i / steps
        r = r0 + (r1 - r0) * t
        env = math.sin(t * math.pi)
        off = (rng.random() - 0.5) * 2.0 * jitter_world * env
        pts.append((ca * r + nx * off, sa * r + ny * off))
    return pts


def _wedge_polygon_world(
    r_in: float,
    r_out: float,
    a0: float,
    a1: float,
    arc_steps: int,
) -> List[Tuple[float, float]]:
    """Returns a closed world-space polygon for an annular wedge."""
    pts: List[Tuple[float, float]] = []
    steps = max(4, int(arc_steps))
    for i in range(steps + 1):
        ang = a0 + (a1 - a0) * (i / steps)
        pts.append((math.cos(ang) * r_out, math.sin(ang) * r_out))
    for i in range(steps, -1, -1):
        ang = a0 + (a1 - a0) * (i / steps)
        pts.append((math.cos(ang) * r_in, math.sin(ang) * r_in))
    return pts


def _circle_polygon_world(r: float, steps: int) -> List[Tuple[float, float]]:
    """Returns a closed world-space polygon for the center circular medallion."""
    steps = max(16, int(steps))
    return [
        (math.cos(math.tau * i / steps) * r, math.sin(math.tau * i / steps) * r)
        for i in range(steps)
    ]


def _draw_beveled_polygon(
    draw: ImageDraw.ImageDraw,
    pts_px: List[Tuple[float, float]],
    fill_color: RGB,
    bevel_light: RGB,
    bevel_shadow: RGB,
    bevel_w: int,
) -> None:
    """Draws a filled stone polygon with directional top-left bevel highlights and bottom-right shadows."""
    if len(pts_px) < 3:
        return
    draw.polygon(pts_px, fill=fill_color)

    # Light comes from top-left (-0.707, -0.707)
    lx, ly = -0.7071, -0.7071
    cx = sum(p[0] for p in pts_px) / len(pts_px)
    cy = sum(p[1] for p in pts_px) / len(pts_px)

    n = len(pts_px)
    for b in range(bevel_w):
        t = 1.0 - (b / max(1, bevel_w))
        inset = b * 1.15 + 0.5
        for i in range(n):
            p0 = pts_px[i]
            p1 = pts_px[(i + 1) % n]
            ex = p1[0] - p0[0]
            ey = p1[1] - p0[1]
            elen = math.hypot(ex, ey)
            if elen < 1e-4:
                continue
            # Outward edge normal (determined by pointing away from polygon centroid)
            mx = 0.5 * (p0[0] + p1[0])
            my = 0.5 * (p0[1] + p1[1])
            nx, ny = -ey / elen, ex / elen
            if nx * (mx - cx) + ny * (my - cy) < 0:
                nx, ny = -nx, -ny

            # Inward shift for bevel layer
            ix0 = p0[0] - nx * inset
            iy0 = p0[1] - ny * inset
            ix1 = p1[0] - nx * inset
            iy1 = p1[1] - ny * inset

            dot = nx * lx + ny * ly
            if dot >= 0.0:
                col = _mix_rgb(fill_color, bevel_light, 0.58 * t * (0.25 + 0.75 * dot))
            else:
                col = _mix_rgb(fill_color, bevel_shadow, 0.68 * t * (0.25 + 0.75 * (-dot)))
            draw.line([(ix0, iy0), (ix1, iy1)], fill=col, width=1)


def _draw_radial_hatching_world(
    draw: ImageDraw.ImageDraw,
    r_in: float,
    r_out: float,
    a0: float,
    a1: float,
    ink_soft: RGB,
    rng: random.Random,
    wx_min: float,
    wy_min: float,
    world_span: float,
    width: int,
    height: int,
    scale: float,
) -> None:
    """Draws deterministic hand-inked cross-hatching near the borders of a radial stone wedge."""
    dr = r_out - r_in
    da = a1 - a0
    if dr <= 1e-5 or da <= 1e-5:
        return

    r_mid = 0.5 * (r_in + r_out)
    arc_len = r_mid * da
    # Hatch spacing in world coordinates
    px_per_world = width / world_span
    spacing_w = max(8.0 * scale, 5.0) / px_per_world
    hatch_len_px = max(3.0, 9.0 * scale)

    n_r = max(2, int(dr / spacing_w))
    n_a = max(2, int(arc_len / spacing_w))
    # Cap iterations for performance on very large stones
    n_r = min(n_r, 18)
    n_a = min(n_a, 24)

    for ir in range(n_r):
        tr = (ir + 0.5) / n_r
        r = r_in + tr * dr
        edge_r = min(tr, 1.0 - tr)
        for ia in range(n_a):
            ta = (ia + 0.5) / n_a
            edge_a = min(ta, 1.0 - ta)
            edge_dist = min(edge_r, edge_a)
            if edge_dist > 0.24:
                continue
            prob = (1.0 - edge_dist / 0.24) * 0.72
            if rng.random() > prob:
                continue

            ang = a0 + ta * da
            wx = math.cos(ang) * r
            wy = math.sin(ang) * r
            px, py = _world_to_px(wx, wy, wx_min, wy_min, world_span, width, height)
            jx = px + rng.uniform(-1.8, 1.8) * scale
            jy = py + rng.uniform(-1.8, 1.8) * scale
            half = hatch_len_px * rng.uniform(0.32, 0.55)
            if -half <= jx <= width + half and -half <= jy <= height + half:
                draw.line(
                    [(jx - half, jy + half), (jx + half, jy - half)],
                    fill=ink_soft,
                    width=max(1, int(round(scale))),
                )


def _draw_circle_hatching_world(
    draw: ImageDraw.ImageDraw,
    radius: float,
    ink_soft: RGB,
    rng: random.Random,
    wx_min: float,
    wy_min: float,
    world_span: float,
    width: int,
    height: int,
    scale: float,
) -> None:
    """Draws deterministic border cross-hatching inside the central circular medallion."""
    if radius <= 1e-5:
        return
    px_per_world = width / world_span
    spacing_w = max(9.0 * scale, 5.0) / px_per_world
    hatch_len_px = max(3.0, 9.0 * scale)
    n_ang = min(36, max(10, int(math.tau * radius / spacing_w)))
    n_rad = min(8, max(2, int(radius * 0.35 / spacing_w)))

    for ir in range(n_rad):
        tr = 0.72 + 0.24 * ((ir + 0.5) / n_rad)
        r = radius * tr
        for ia in range(n_ang):
            if rng.random() > 0.52:
                continue
            ang = math.tau * (ia + 0.5) / n_ang
            px, py = _world_to_px(
                math.cos(ang) * r,
                math.sin(ang) * r,
                wx_min,
                wy_min,
                world_span,
                width,
                height,
            )
            jx = px + rng.uniform(-1.8, 1.8) * scale
            jy = py + rng.uniform(-1.8, 1.8) * scale
            half = hatch_len_px * rng.uniform(0.32, 0.55)
            if -half <= jx <= width + half and -half <= jy <= height + half:
                draw.line(
                    [(jx - half, jy + half), (jx + half, jy - half)],
                    fill=ink_soft,
                    width=max(1, int(round(scale))),
                )


def _viewport_radius_bounds(
    wx_min: float, wx_max: float, wy_min: float, wy_max: float
) -> Tuple[float, float]:
    """Returns (min_radius, max_radius) from the origin (0,0) to the viewport rectangle."""
    closest_x = min(max(0.0, wx_min), wx_max)
    closest_y = min(max(0.0, wy_min), wy_max)
    r_min = math.hypot(closest_x, closest_y)

    corners = (
        (wx_min, wy_min),
        (wx_max, wy_min),
        (wx_min, wy_max),
        (wx_max, wy_max),
    )
    r_max = max(math.hypot(cx, cy) for cx, cy in corners)
    return (r_min, r_max)


def _wedge_intersects_viewport(
    r_in: float,
    r_out: float,
    a0: float,
    a1: float,
    wx_min: float,
    wx_max: float,
    wy_min: float,
    wy_max: float,
    margin: float,
) -> bool:
    """Fast conservative AABB intersection test between an annular wedge and the viewport."""
    # Sample boundary points (corners + arc midpoints) to build a tight AABB
    xs: List[float] = []
    ys: List[float] = []
    for k in range(5):
        ang = a0 + (a1 - a0) * (k / 4.0)
        ca, sa = math.cos(ang), math.sin(ang)
        xs.append(ca * r_in)
        ys.append(sa * r_in)
        xs.append(ca * r_out)
        ys.append(sa * r_out)
    return not (
        max(xs) < wx_min - margin
        or min(xs) > wx_max + margin
        or max(ys) < wy_min - margin
        or min(ys) > wy_max + margin
    )


def eval_inked_radial_stone(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders concentric rings of hand-inked radial cobblestones around a central
    stone medallion, with directional bevels, crevice cross-hatching, surface
    cracks, corner chips, and wobbly mortar outlines.

    Supports seamless multi-tile floor generation via `zoom`, `tile_x`, and `tile_y`:
    all stone geometry and randomness are deterministic in world pattern space so
    adjacent tiles align pixel-for-pixel across boundaries.
    """
    stone_base = _arr_to_mean_rgb(inputs.get("stone_base"), (98, 110, 124))
    stone_light = _arr_to_mean_rgb(inputs.get("stone_light"), (152, 166, 180))
    stone_shadow = _arr_to_mean_rgb(inputs.get("stone_shadow"), (54, 64, 76))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 22, 30))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (32, 38, 50))

    rings = max(1, int(params.get("rings", 4)))
    base_segments = max(3, int(params.get("base_segments", 8)))
    center_radius = max(0.0, min(0.42, float(params.get("center_radius", 0.14))))
    ring_shift = float(params.get("ring_shift", 0.5)) % 1.0
    zoom = max(0.1, float(params.get("zoom", 1.0)))
    tile_x = float(params.get("tile_x", 0.0))
    tile_y = float(params.get("tile_y", 0.0))
    mortar_width = max(1, int(params.get("mortar_width", 4)))
    tone_min = float(params.get("tone_min", 0.30))
    tone_max = float(params.get("tone_max", 0.72))
    chip_corners = bool(params.get("chip_corners", True))
    seed = int(params.get("seed", 305))

    bg_in = inputs.get("bg")
    if bg_in is not None:
        img = array_to_pil(bg_in, width, height)
    else:
        img = Image.new("RGB", (width, height), ink)

    draw = ImageDraw.Draw(img)

    # World-space viewport: at zoom=1.0, tile=(0,0) covers [-0.5, 0.5] x [-0.5, 0.5].
    # At zoom=N, each tile covers a (1/N) x (1/N) region; stepping tile_x/tile_y by 1.0
    # moves by exactly one tile width/height with zero overlap and zero seam gaps.
    world_span = 1.0 / zoom
    wx_min = (tile_x - 0.5) * world_span
    wx_max = (tile_x + 0.5) * world_span
    wy_min = (tile_y - 0.5) * world_span
    wy_max = (tile_y + 0.5) * world_span

    px_per_world = width / world_span
    scale = width / 512.0
    mw = max(1, int(round(mortar_width * scale)))
    bevel_w = max(2, int(round(5 * scale)))
    # Mortar inset in world coordinates so dark mortar shows cleanly between stones
    pad_world = (mw * 0.55 + 1.0 * scale) / px_per_world
    jitter_world = (1.35 * scale) / px_per_world

    # Constant radial thickness per ring in world units
    ring_width = max(0.02, (0.5 - center_radius) / rings)
    r_ref = center_radius + 0.5 * ring_width

    r_min_vp, r_max_vp = _viewport_radius_bounds(wx_min, wx_max, wy_min, wy_max)
    margin_w = pad_world * 3.0 + jitter_world * 3.0

    # 1. Center circular medallion (ring 0)
    if center_radius > 0.005 and r_min_vp <= center_radius + margin_w:
        rng_c = random.Random((seed * 73856093) ^ 19349663)
        sub_col = _mix_rgb(stone_shadow, stone_base, rng_c.uniform(tone_min, tone_max))
        r_med = max(0.002, center_radius - pad_world)
        steps_c = max(24, min(96, int(round(math.tau * r_med * px_per_world / 10.0))))
        poly_w = _circle_polygon_world(r_med, steps_c)
        poly_px = [_world_to_px(x, y, wx_min, wy_min, world_span, width, height) for x, y in poly_w]

        _draw_beveled_polygon(draw, poly_px, sub_col, stone_light, stone_shadow, bevel_w)
        _draw_circle_hatching_world(
            draw, r_med, ink_soft, rng_c, wx_min, wy_min, world_span, width, height, scale
        )

        # Surface crack on center medallion
        if rng_c.random() < 0.70:
            ca = rng_c.uniform(0.0, math.tau)
            cr = rng_c.uniform(0.0, r_med * 0.45)
            start_px = _world_to_px(
                math.cos(ca) * cr, math.sin(ca) * cr, wx_min, wy_min, world_span, width, height
            )
            draw_stone_crack(
                draw,
                start_px,
                rng_c.uniform(0.0, math.tau),
                steps=rng_c.randint(3, 6),
                step_len=rng_c.uniform(7.0 * scale, 14.0 * scale),
                ink_color=ink_soft,
                highlight_color=stone_light,
                rng=rng_c,
                scale=scale,
            )

        # Wobbly ink outline around the center medallion
        arc_w = _wobbly_arc_world(r_med, 0.0, math.tau, steps_c, jitter_world, rng_c)
        arc_px = [_world_to_px(x, y, wx_min, wy_min, world_span, width, height) for x, y in arc_w]
        if len(arc_px) >= 2:
            draw.line(arc_px, fill=ink, width=mw, joint="curve")

    # 2. Concentric radial stone rings covering the viewport
    ring_start = max(1, int(math.floor((r_min_vp - center_radius - margin_w) / ring_width)) + 1)
    ring_end = max(ring_start, int(math.ceil((r_max_vp - center_radius + margin_w) / ring_width)) + 1)

    for k in range(ring_start, ring_end + 1):
        r_in_full = center_radius + (k - 1) * ring_width
        r_out_full = center_radius + k * ring_width
        r_mid = 0.5 * (r_in_full + r_out_full)

        # Scale segment count proportionally with ring circumference so cobblestones stay well-proportioned
        n_seg = max(4, int(round(base_segments * (r_mid / max(0.01, r_ref)))))
        da_full = math.tau / n_seg
        # Alternate ring angular stagger
        ang_offset = ((k - 1) % 2) * ring_shift * da_full

        r_in = r_in_full + pad_world
        r_out = r_out_full - pad_world
        if r_out <= r_in + 1e-4:
            continue

        # Angular inset equivalent to pad_world at r_mid
        ang_pad = min(da_full * 0.28, pad_world / max(0.01, r_mid))

        for s in range(n_seg):
            a0_full = ang_offset + s * da_full
            a1_full = ang_offset + (s + 1) * da_full
            if not _wedge_intersects_viewport(
                r_in_full, r_out_full, a0_full, a1_full, wx_min, wx_max, wy_min, wy_max, margin_w
            ):
                continue

            a0 = a0_full + ang_pad
            a1 = a1_full - ang_pad
            if a1 <= a0 + 1e-4:
                continue

            # Deterministic per-stone RNG independent of viewport tile_x/tile_y/zoom
            stone_seed = (
                (seed * 73856093) ^ (k * 19349663) ^ (s * 83492791)
            ) & 0x7FFFFFFF
            rng_s = random.Random(stone_seed)

            sub_col = _mix_rgb(stone_shadow, stone_base, rng_s.uniform(tone_min, tone_max))
            arc_px_len = r_out * (a1 - a0) * px_per_world
            arc_steps = max(4, min(20, int(round(arc_px_len / 14.0))))

            poly_w = _wedge_polygon_world(r_in, r_out, a0, a1, arc_steps)
            poly_px = [
                _world_to_px(x, y, wx_min, wy_min, world_span, width, height) for x, y in poly_w
            ]

            _draw_beveled_polygon(draw, poly_px, sub_col, stone_light, stone_shadow, bevel_w)
            _draw_radial_hatching_world(
                draw, r_in, r_out, a0, a1, ink_soft, rng_s, wx_min, wy_min, world_span, width, height, scale
            )

            # Optional surface crack inside stone
            if rng_s.random() < 0.50:
                cr = rng_s.uniform(r_in + (r_out - r_in) * 0.28, r_out - (r_out - r_in) * 0.28)
                ca = rng_s.uniform(a0 + (a1 - a0) * 0.28, a1 - (a1 - a0) * 0.28)
                start_px = _world_to_px(
                    math.cos(ca) * cr, math.sin(ca) * cr, wx_min, wy_min, world_span, width, height
                )
                stone_thick_px = (r_out - r_in) * px_per_world
                max_step = min(13.0 * scale, max(2.5 * scale, stone_thick_px * 0.16))
                min_step = min(6.0 * scale, max_step * 0.55)
                draw_stone_crack(
                    draw,
                    start_px,
                    rng_s.uniform(0.0, math.tau),
                    steps=rng_s.randint(2, 4),
                    step_len=rng_s.uniform(min_step, max_step),
                    ink_color=ink_soft,
                    highlight_color=stone_light,
                    rng=rng_s,
                    scale=scale,
                )

            # Optional chipped corners at wedge vertices
            if chip_corners:
                chip_r = min((r_out - r_in) * 0.22, (11.0 * scale) / px_per_world)
                chip_a = min((a1 - a0) * 0.22, (11.0 * scale) / max(1.0, r_mid * px_per_world))
                corners_spec = (
                    (r_in, a0, 1.0, 1.0),
                    (r_in, a1, 1.0, -1.0),
                    (r_out, a0, -1.0, 1.0),
                    (r_out, a1, -1.0, -1.0),
                )
                for cr_c, ca_c, dr_dir, da_dir in corners_spec:
                    if rng_s.random() < 0.55:
                        cr_len = chip_r * rng_s.uniform(0.5, 1.0)
                        ca_len = chip_a * rng_s.uniform(0.5, 1.0)
                        c_pts_w = [
                            (math.cos(ca_c) * cr_c, math.sin(ca_c) * cr_c),
                            (math.cos(ca_c) * (cr_c + dr_dir * cr_len), math.sin(ca_c) * (cr_c + dr_dir * cr_len)),
                            (math.cos(ca_c + da_dir * ca_len) * cr_c, math.sin(ca_c + da_dir * ca_len) * cr_c),
                        ]
                        c_pts_px = [
                            _world_to_px(x, y, wx_min, wy_min, world_span, width, height)
                            for x, y in c_pts_w
                        ]
                        draw.polygon(c_pts_px, fill=ink)

            # Wobbly hand-inked outlines for all 4 edges of the stone wedge
            rad_steps = max(4, min(14, int(round((r_out - r_in) * px_per_world / 14.0))))
            edge_outer = _wobbly_arc_world(r_out, a0, a1, arc_steps, jitter_world, rng_s)
            edge_inner = _wobbly_arc_world(r_in, a0, a1, arc_steps, jitter_world, rng_s)
            edge_a0 = _wobbly_radial_world(r_in, r_out, a0, rad_steps, jitter_world, rng_s)
            edge_a1 = _wobbly_radial_world(r_in, r_out, a1, rad_steps, jitter_world, rng_s)

            for edge_w in (edge_outer, edge_inner, edge_a0, edge_a1):
                edge_px = [
                    _world_to_px(x, y, wx_min, wy_min, world_span, width, height) for x, y in edge_w
                ]
                draw.line(edge_px, fill=ink, width=mw, joint="curve")

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="InkedRadialStone",
    category="Stylized",
    header_color=(72, 152, 118),
    inputs=(
        PortDef("bg", "Background", "color"),
        PortDef("stone_base", "Stone Base", "color"),
        PortDef("stone_light", "Bevel Light", "color"),
        PortDef("stone_shadow", "Bevel Shadow", "color"),
        PortDef("ink", "Ink", "color"),
        PortDef("ink_soft", "Ink Soft", "color"),
    ),
    outputs=(PortDef("out", "Out", "color"),),
    params=(
        ParamDef("rings", "Rings", "int", 4, 1, 16, 1),
        ParamDef("base_segments", "Base Segments", "int", 8, 3, 32, 1),
        ParamDef("center_radius", "Center Radius", "float", 0.14, 0.0, 0.35, 0.02),
        ParamDef("ring_shift", "Ring Shift", "float", 0.5, 0.0, 1.0, 0.05),
        ParamDef("zoom", "Zoom", "float", 1.0, 0.25, 8.0, 0.25),
        ParamDef("tile_x", "Tile X", "float", 0.0, -8.0, 8.0, 0.5),
        ParamDef("tile_y", "Tile Y", "float", 0.0, -8.0, 8.0, 0.5),
        ParamDef("mortar_width", "Mortar Width", "int", 4, 1, 12, 1),
        ParamDef("tone_min", "Tone Min", "float", 0.30, 0.0, 1.0, 0.05),
        ParamDef("tone_max", "Tone Max", "float", 0.72, 0.0, 1.0, 0.05),
        ParamDef("chip_corners", "Chip Corners", "bool", True),
        ParamDef("seed", "Seed", "int", 305, 1, 9999, 1),
    ),
    evaluator=eval_inked_radial_stone,
    edition="paid",
)
