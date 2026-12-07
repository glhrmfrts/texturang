from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from texturang.model import (
    ParamDef,
    PortDef,
    RGB,
)
from texturang.nodes import (
    NodeTypeSpec,
    array_to_pil,
    ensure_height,
    pil_to_color_array,
)
from texturang.paid_nodes._common import (
    _arr_to_mean_rgb,
    _draw_iron_rivet,
    _mix_rgb,
    _scale_rgb,
    draw_cross_hatching,
    draw_stone_crack,
    draw_wobbly_line,
    tileable_fbm,
)


def eval_gothic_picture_frame(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Renders a Gothic Picture Frame in Anime Hand-Drawn Dark Fantasy, Gothic,
    Medieval, Dungeon Crawler illustration style, simultaneously generating a
    geometrically synchronized 3D Height Map ('height'), Color Map ('out'),
    and Frame Silhouette Mask ('mask').

    Architectural Molding Anatomy (from outer perimeter t=0 to inner aperture t=1):
    1. Outer Carved Rim (t in [0.00, 0.15]):
       - Raised gilded/stone torus lip with repeating hand-carved Gothic leaf/gouge notches,
         directional bevel highlights, chipped bevel nicks, and bold dark ink contour lines.
    2. Outer Recessed Cove (t in [0.15, 0.24]):
       - Deep stepped shadow channel with hand-inked crease lines and crevice cross-hatching.
    3. Wide Mitered Frieze / Fascia Board (t in [0.24, 0.65]):
       - Cambered wide timber/stone panel joined at 45-degree corner miter seams,
         featuring rail-aligned longitudinal grain waves, weathered patina flecks,
         hand-inked crease cracks, and corner cross-hatching.
    4. Inner Carved Gothic Bead & Scallop Molding (t in [0.65, 0.80]):
       - Elevated inner molding ridge with repeating carved Gothic arch/scoop notches,
         specular bevel highlights, and bold ink contours.
    5. Inner Liner / Passe-Partout & Sight-Edge Bevel (t in [0.80, 1.00]):
       - Recessed parchment/inlay mat slip stepping down via a crisp 45-degree sight-edge
         bevel into the recessed central canvas aperture (t > 1.00).
    """
    wood_base = _arr_to_mean_rgb(inputs.get("wood_base"), (116, 114, 96))
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (166, 162, 138))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (62, 58, 48))
    brass_base = _arr_to_mean_rgb(inputs.get("brass_base"), (174, 116, 38))
    brass_light = _arr_to_mean_rgb(inputs.get("brass_light"), (232, 180, 74))
    brass_shadow = _arr_to_mean_rgb(inputs.get("brass_shadow"), (78, 46, 18))
    brass_spec = _arr_to_mean_rgb(inputs.get("brass_spec"), (255, 234, 148))
    stone_light = _arr_to_mean_rgb(inputs.get("stone_light"), (168, 174, 196))
    stone_shadow = _arr_to_mean_rgb(inputs.get("stone_shadow"), (58, 62, 84))
    stone_inlay = _arr_to_mean_rgb(inputs.get("stone_inlay"), (218, 212, 198))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 16, 26))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (40, 36, 52))

    style = str(params.get("style", "GildedMiteredFrame"))
    frame_thickness = max(0.10, min(0.45, float(params.get("frame_thickness", 0.26))))
    margin = max(0.0, min(0.20, float(params.get("margin", 0.0))))
    outer_notches = max(4, min(40, int(params.get("outer_notches", 18))))
    inner_notches = max(4, min(40, int(params.get("inner_notches", 12))))
    miter_depth = max(0.0, min(1.0, float(params.get("miter_depth", 0.75))))
    grain_strength = max(0.0, min(1.0, float(params.get("grain_strength", 0.55))))
    chipped_bevels = bool(params.get("chipped_bevels", True))
    cross_hatching = bool(params.get("cross_hatching", True))
    corner_clasps = bool(params.get("corner_clasps", False))
    seed = int(params.get("seed", 808))
    rng = random.Random(seed)

    scale_x = width / 512.0
    scale_y = height / 512.0
    scale = (scale_x + scale_y) * 0.5

    # Style-specific material palette adjustments
    if style in ("CarvedStoneFrame", "CathedralCarvedOak"):
        frieze_base = _mix_rgb(wood_base, stone_light, 0.55)
        frieze_light = _mix_rgb(wood_light, stone_inlay, 0.65)
        frieze_dark = _mix_rgb(wood_dark, stone_shadow, 0.65)
        rim_base = _mix_rgb(stone_light, brass_base, 0.35)
        rim_light = _mix_rgb(stone_inlay, brass_light, 0.45)
        rim_shadow = _mix_rgb(stone_shadow, brass_shadow, 0.40)
        rim_spec = _mix_rgb(stone_inlay, brass_spec, 0.55)
        liner_col = _mix_rgb(stone_inlay, (235, 230, 220), 0.35)
    elif style in ("IronBoundTimberFrame", "CryptTarnishedBronze"):
        frieze_base = _mix_rgb(wood_base, wood_dark, 0.25)
        frieze_light = wood_light
        frieze_dark = _scale_rgb(wood_dark, 0.80)
        rim_base = _mix_rgb(stone_shadow, brass_base, 0.30)
        rim_light = _mix_rgb(stone_light, brass_light, 0.35)
        rim_shadow = _scale_rgb(stone_shadow, 0.75)
        rim_spec = _mix_rgb(stone_inlay, (255, 255, 255), 0.40)
        liner_col = _mix_rgb(stone_inlay, wood_light, 0.30)
        corner_clasps = True
    elif style in ("CathedralReliquaryFrame", "EldritchReliquary"):
        frieze_base = _mix_rgb(wood_base, stone_shadow, 0.40)
        frieze_light = _mix_rgb(wood_light, brass_light, 0.40)
        frieze_dark = _mix_rgb(wood_dark, ink_soft, 0.45)
        rim_base = brass_base
        rim_light = brass_light
        rim_shadow = brass_shadow
        rim_spec = brass_spec
        liner_col = _mix_rgb(stone_inlay, brass_light, 0.20)
    else:  # "GildedMiteredFrame" / "GothicGildedTimber" (matches PictureFrame.jpeg aesthetic in Gothic Dark Fantasy style)
        sage_tint = _mix_rgb(wood_base, stone_light, 0.42)
        frieze_base = _mix_rgb(sage_tint, wood_light, 0.28)
        frieze_light = _mix_rgb(frieze_base, stone_inlay, 0.45)
        frieze_dark = _mix_rgb(wood_dark, stone_shadow, 0.45)
        rim_base = brass_base
        rim_light = brass_light
        rim_shadow = brass_shadow
        rim_spec = brass_spec
        liner_col = _mix_rgb(stone_inlay, (242, 238, 228), 0.50)

    # -----------------------------------------------------------------------
    # 1. Coordinate System & Concentric Rectangular Frame Profile (Vectorized)
    # -----------------------------------------------------------------------
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    pad_x = margin * width
    pad_y = margin * height
    x0, x1 = pad_x, width - pad_x
    y0, y1 = pad_y, height - pad_y
    span_w = max(16.0, x1 - x0)
    span_h = max(16.0, y1 - y0)

    fw = max(12.0, frame_thickness * min(span_w, span_h))

    dx_left = xx - x0
    dx_right = x1 - xx
    dy_top = yy - y0
    dy_bot = y1 - yy

    # Chebyshev distance inward from outer frame perimeter
    d_outer = np.minimum(np.minimum(dx_left, dx_right), np.minimum(dy_top, dy_bot))
    # Normalized molding profile coordinate t: 0.0 at outer edge, 1.0 at inner aperture edge
    t = d_outer / fw

    in_outer = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
    in_frame = in_outer & (t <= 1.0)
    in_aperture = in_outer & (t > 1.0)

    # Identify which rail/stile each pixel belongs to (for rail-aligned grain & lighting)
    # 0 = top rail, 1 = bottom rail, 2 = left stile, 3 = right stile
    min_horiz = np.minimum(dy_top, dy_bot)
    min_vert = np.minimum(dx_left, dx_right)
    is_horiz_rail = min_horiz <= min_vert
    is_top_rail = is_horiz_rail & (dy_top <= dy_bot)
    is_bot_rail = is_horiz_rail & (dy_top > dy_bot)
    is_left_stile = (~is_horiz_rail) & (dx_left <= dx_right)
    is_right_stile = (~is_horiz_rail) & (dx_left > dx_right)

    # Distance to the four 45-degree corner miter diagonals
    d_miter_tl = np.where((dx_left < fw * 1.15) & (dy_top < fw * 1.15), np.abs(dx_left - dy_top), 1e6)
    d_miter_tr = np.where((dx_right < fw * 1.15) & (dy_top < fw * 1.15), np.abs(dx_right - dy_top), 1e6)
    d_miter_bl = np.where((dx_left < fw * 1.15) & (dy_bot < fw * 1.15), np.abs(dx_left - dy_bot), 1e6)
    d_miter_br = np.where((dx_right < fw * 1.15) & (dy_bot < fw * 1.15), np.abs(dx_right - dy_bot), 1e6)
    d_miter = np.minimum(np.minimum(d_miter_tl, d_miter_tr), np.minimum(d_miter_bl, d_miter_br))

    # -----------------------------------------------------------------------
    # 2. Continuous 3D Molding Height Map Profile H(t)
    # -----------------------------------------------------------------------
    tc = np.clip(t, 0.0, 1.2)
    h_map = np.zeros((height, width), dtype=np.float32)

    # Band 1: Outer Bevel & Carved Torus Rim (t in [0.00, 0.15])
    m_b1_up = (tc >= 0.00) & (tc < 0.03)
    h_map = np.where(m_b1_up, 0.35 + 0.53 * (tc / 0.03), h_map)

    m_b1_torus = (tc >= 0.03) & (tc < 0.13)
    torus_phase = np.clip((tc - 0.03) / 0.10, 0.0, 1.0)
    h_map = np.where(m_b1_torus, 0.86 + 0.12 * np.sin(torus_phase * math.pi), h_map)

    m_b1_down = (tc >= 0.13) & (tc < 0.16)
    down1_phase = np.clip((tc - 0.13) / 0.03, 0.0, 1.0)
    h_map = np.where(m_b1_down, 0.86 - 0.44 * down1_phase, h_map)

    # Band 2: Outer Recessed Cove / Shadow Channel (t in [0.16, 0.24])
    m_b2_cove = (tc >= 0.16) & (tc < 0.22)
    cove_phase = np.clip((tc - 0.16) / 0.06, 0.0, 1.0)
    h_map = np.where(m_b2_cove, 0.42 - 0.07 * np.sin(cove_phase * math.pi), h_map)

    m_b2_step = (tc >= 0.22) & (tc < 0.25)
    step2_phase = np.clip((tc - 0.22) / 0.03, 0.0, 1.0)
    h_map = np.where(m_b2_step, 0.42 + 0.22 * step2_phase, h_map)

    # Band 3: Wide Mitered Frieze / Fascia Board (t in [0.25, 0.65])
    m_b3_frieze = (tc >= 0.25) & (tc < 0.65)
    frieze_phase = np.clip((tc - 0.25) / 0.40, 0.0, 1.0)
    h_map = np.where(m_b3_frieze, 0.64 + 0.08 * np.sin(frieze_phase * math.pi), h_map)

    # Band 4: Inner Carved Gothic Bead & Scallop Molding (t in [0.65, 0.80])
    m_b4_up = (tc >= 0.65) & (tc < 0.68)
    up4_phase = np.clip((tc - 0.65) / 0.03, 0.0, 1.0)
    h_map = np.where(m_b4_up, 0.64 + 0.14 * up4_phase, h_map)

    m_b4_bead = (tc >= 0.68) & (tc < 0.77)
    bead_phase = np.clip((tc - 0.68) / 0.09, 0.0, 1.0)
    h_map = np.where(m_b4_bead, 0.78 + 0.11 * np.sin(bead_phase * math.pi), h_map)

    m_b4_down = (tc >= 0.77) & (tc < 0.80)
    down4_phase = np.clip((tc - 0.77) / 0.03, 0.0, 1.0)
    h_map = np.where(m_b4_down, 0.78 - 0.38 * down4_phase, h_map)

    # Band 5: Inner Liner / Mat (Passe-Partout) & Sight-Edge Bevel (t in [0.80, 1.00])
    m_b5_liner = (tc >= 0.80) & (tc < 0.93)
    liner_phase = np.clip((tc - 0.80) / 0.13, 0.0, 1.0)
    h_map = np.where(m_b5_liner, 0.40 - 0.04 * liner_phase, h_map)

    m_b5_lip = (tc >= 0.93) & (tc < 0.96)
    lip_phase = np.clip((tc - 0.93) / 0.03, 0.0, 1.0)
    h_map = np.where(m_b5_lip, 0.36 + 0.06 * np.sin(lip_phase * math.pi), h_map)

    m_b5_bevel = (tc >= 0.96) & (tc <= 1.00)
    bevel_phase = np.clip((tc - 0.96) / 0.04, 0.0, 1.0)
    h_map = np.where(m_b5_bevel, 0.36 * (1.0 - bevel_phase) + 0.04 * bevel_phase, h_map)

    # Zero outside frame or inside central aperture
    h_map = np.where(in_frame, h_map, 0.0)

    # -----------------------------------------------------------------------
    # 3. Rail-Aligned Longitudinal Grain & Surface Relief on Height Map
    # -----------------------------------------------------------------------
    grain_in = inputs.get("grain")
    if grain_in is not None:
        ext_grain = ensure_height(grain_in, width, height) - 0.5
    else:
        ext_grain = tileable_fbm(width, height, base_scale=max(8, width // 16), octaves=4, seed=seed) - 0.5

    # Construct directional grain waves: horizontal along top/bottom rails, vertical along left/right stiles
    u_norm = xx / float(max(1, width))
    v_norm = yy / float(max(1, height))
    wobble_field = tileable_fbm(width, height, base_scale=max(12, width // 10), octaves=3, seed=seed + 31)

    horiz_wave = (
        0.55 * np.sin((v_norm * 42.0 + wobble_field * 1.8) * math.tau)
        + 0.45 * np.sin((v_norm * 96.0 + ext_grain * 1.4) * math.tau)
    )
    vert_wave = (
        0.55 * np.sin((u_norm * 42.0 + wobble_field * 1.8) * math.tau)
        + 0.45 * np.sin((u_norm * 96.0 + ext_grain * 1.4) * math.tau)
    )
    rail_grain = np.where(is_horiz_rail, horiz_wave, vert_wave).astype(np.float32)

    # Pitting / mottled age flecks on the wide frieze
    pitting_noise = tileable_fbm(width, height, base_scale=max(4, width // 32), octaves=3, seed=seed + 77)
    pitting_dips = np.where(pitting_noise < 0.28, -0.06 * ((0.28 - pitting_noise) / 0.28), 0.0).astype(np.float32)

    # Apply strongest grain & pitting on the wide frieze, subtler on outer/inner moldings
    grain_weight = np.where(m_b3_frieze, 0.045, np.where(m_b5_liner, 0.012, 0.022)) * grain_strength
    h_map = np.where(
        in_frame,
        h_map + rail_grain * grain_weight + ext_grain * (0.04 * grain_strength) + np.where(m_b3_frieze, pitting_dips * grain_strength, 0.0),
        0.0,
    )

    # -----------------------------------------------------------------------
    # 4. Carved Gothic Gouge / Scallop Notches (Synchronized Height + Coordinates)
    # -----------------------------------------------------------------------
    # Collect notch centers & dimensions for both Height Map carving and Pillow ink/highlight drawing
    # Each entry: (cx, cy, rx, ry, angle_deg, is_outer)
    carved_notches: List[Tuple[float, float, float, float, float, bool]] = []

    # Outer rim notches along top, bottom, left, right rails (spanning cleanly between the 45-degree corner miters)
    outer_t_center = 0.082
    outer_offset = outer_t_center * fw
    outer_corner_guard = outer_offset + fw * 0.10
    outer_rx = max(3.5 * scale, (span_w - 2.0 * outer_corner_guard) / max(4.0, outer_notches * 2.55))
    outer_ry = max(2.2 * scale, fw * 0.036)

    for i in range(outer_notches):
        frac = (i + 0.5) / float(outer_notches)
        sx = x0 + outer_corner_guard + frac * max(8.0, span_w - 2.0 * outer_corner_guard)
        sy = y0 + outer_corner_guard + frac * max(8.0, span_h - 2.0 * outer_corner_guard)
        # Top & Bottom rail notches
        carved_notches.append((sx, y0 + outer_offset, outer_rx, outer_ry, 18.0, True))
        carved_notches.append((sx, y1 - outer_offset, outer_rx, outer_ry, -18.0, True))
        # Left & Right stile notches
        carved_notches.append((x0 + outer_offset, sy, outer_ry, outer_rx, 18.0, True))
        carved_notches.append((x1 - outer_offset, sy, outer_ry, outer_rx, -18.0, True))

    # Inner bead molding notches along top, bottom, left, right inner rails
    inner_t_center = 0.725
    inner_offset = inner_t_center * fw
    inner_span_w = max(16.0, span_w - 2.0 * inner_offset)
    inner_span_h = max(16.0, span_h - 2.0 * inner_offset)
    inner_corner_guard = fw * 0.10
    inner_rx = max(3.0 * scale, (inner_span_w - 2.0 * inner_corner_guard) / max(4.0, inner_notches * 2.65))
    inner_ry = max(2.0 * scale, fw * 0.032)

    for i in range(inner_notches):
        frac = (i + 0.5) / float(inner_notches)
        sx = (x0 + inner_offset) + inner_corner_guard + frac * max(8.0, inner_span_w - 2.0 * inner_corner_guard)
        sy = (y0 + inner_offset) + inner_corner_guard + frac * max(8.0, inner_span_h - 2.0 * inner_corner_guard)
        # Top & Bottom inner notches
        carved_notches.append((sx, y0 + inner_offset, inner_rx, inner_ry, -16.0, False))
        carved_notches.append((sx, y1 - inner_offset, inner_rx, inner_ry, 16.0, False))
        # Left & Right inner notches
        carved_notches.append((x0 + inner_offset, sy, inner_ry, inner_rx, -16.0, False))
        carved_notches.append((x1 - inner_offset, sy, inner_ry, inner_rx, 16.0, False))

    # Carve concave gouge scoops into h_map using fast local bounding-box slices
    for n_cx, n_cy, n_rx, n_ry, n_ang, is_outer in carved_notches:
        pad_r = int(math.ceil(max(n_rx, n_ry) * 1.45)) + 2
        ix0 = max(0, int(math.floor(n_cx)) - pad_r)
        ix1 = min(width, int(math.ceil(n_cx)) + pad_r)
        iy0 = max(0, int(math.floor(n_cy)) - pad_r)
        iy1 = min(height, int(math.ceil(n_cy)) + pad_r)
        if ix1 <= ix0 or iy1 <= iy0:
            continue

        sub_x = xx[iy0:iy1, ix0:ix1] - n_cx
        sub_y = yy[iy0:iy1, ix0:ix1] - n_cy
        rad = math.radians(n_ang)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        rx_rot = sub_x * cos_a + sub_y * sin_a
        ry_rot = -sub_x * sin_a + sub_y * cos_a

        dist_sq = (rx_rot / max(1.0, n_rx)) ** 2 + (ry_rot / max(1.0, n_ry)) ** 2
        scoop_depth = 0.20 if is_outer else 0.16
        scoop = np.where(dist_sq < 1.0, -scoop_depth * (np.maximum(0.0, 1.0 - dist_sq) ** 1.35), 0.0)
        rim_ridge = np.where((dist_sq >= 1.0) & (dist_sq < 1.45), 0.035 * (1.0 - (dist_sq - 1.0) / 0.45), 0.0)
        h_map[iy0:iy1, ix0:ix1] += (scoop + rim_ridge).astype(np.float32)

    # 45-Degree Miter Seam V-Groove in Height Map
    miter_sigma = max(1.2, 2.2 * scale)
    miter_groove = -0.18 * miter_depth * np.exp(-((d_miter / miter_sigma) ** 2))
    h_map = np.where(in_frame, h_map + miter_groove.astype(np.float32), 0.0)

    # Optional Corner Clasps / Reliquary Bosses in Height Map
    if corner_clasps or style == "CathedralReliquaryFrame":
        clasp_inset = fw * 0.45
        clasp_r = fw * 0.22
        for c_cx, c_cy in (
            (x0 + clasp_inset, y0 + clasp_inset),
            (x1 - clasp_inset, y0 + clasp_inset),
            (x0 + clasp_inset, y1 - clasp_inset),
            (x1 - clasp_inset, y1 - clasp_inset),
        ):
            cd = np.hypot(xx - c_cx, yy - c_cy)
            boss = np.where(cd < clasp_r, 0.16 * np.cos((cd / max(1.0, clasp_r)) * (math.pi * 0.5)), 0.0)
            h_map = np.where(in_frame, np.maximum(h_map, 0.72 + boss.astype(np.float32)), 0.0)

    # -----------------------------------------------------------------------
    # 5. Base Color Synthesis (Synchronized with Molding Bands & Directional Light)
    # -----------------------------------------------------------------------
    bg_in = inputs.get("bg")
    if bg_in is not None:
        base_pil = array_to_pil(bg_in, width, height)
        bg_arr = pil_to_color_array(base_pil)
    else:
        bg_arr = np.zeros((height, width, 3), dtype=np.float32)
        bg_arr[:, :, 0] = ink[0] / 255.0
        bg_arr[:, :, 1] = ink[1] / 255.0
        bg_arr[:, :, 2] = ink[2] / 255.0

    # Directional lighting factor per rail (top-left light source: top rail & left stile receive more light on outer slopes,
    # bottom rail & right stile receive more light on inner slopes facing top-left)
    rail_lit_bias = np.where(
        is_top_rail,
        0.12,
        np.where(is_left_stile, 0.08, np.where(is_right_stile, -0.08, -0.12)),
    ).astype(np.float32)

    col_arr = bg_arr.copy()

    def _rgb_norm(c: RGB) -> np.ndarray:
        return np.array([c[0] / 255.0, c[1] / 255.0, c[2] / 255.0], dtype=np.float32)[None, None, :]

    c_rim_base = _rgb_norm(rim_base)
    c_rim_light = _rgb_norm(rim_light)
    c_rim_shadow = _rgb_norm(rim_shadow)
    c_frieze_base = _rgb_norm(frieze_base)
    c_frieze_light = _rgb_norm(frieze_light)
    c_frieze_dark = _rgb_norm(frieze_dark)
    c_liner = _rgb_norm(liner_col)
    c_ink_soft = _rgb_norm(ink_soft)
    c_ink = _rgb_norm(ink)

    # Band 1: Outer Gilded / Carved Rim (t in [0.00, 0.16])
    m_band1 = in_frame & (tc < 0.16)
    b1_shade = np.clip((h_map - 0.55) / 0.42 + rail_lit_bias, 0.0, 1.0)[:, :, None]
    b1_col = c_rim_shadow * (1.0 - b1_shade) + c_rim_light * b1_shade
    # Enrich midtones with rim_base
    b1_mid = (1.0 - np.abs(b1_shade - 0.5) * 2.0) * 0.45
    b1_col = b1_col * (1.0 - b1_mid) + c_rim_base * b1_mid
    col_arr = np.where(m_band1[:, :, None], b1_col, col_arr)

    # Band 2: Outer Recessed Cove (t in [0.16, 0.25])
    m_band2 = in_frame & (tc >= 0.16) & (tc < 0.25)
    b2_shade = np.clip((h_map - 0.32) / 0.30 + rail_lit_bias * 0.5, 0.0, 1.0)[:, :, None]
    b2_col = c_ink_soft * (1.0 - b2_shade) + c_frieze_dark * b2_shade
    col_arr = np.where(m_band2[:, :, None], b2_col, col_arr)

    # Band 3: Wide Mitered Frieze (t in [0.25, 0.65])
    m_band3 = in_frame & (tc >= 0.25) & (tc < 0.65)
    frieze_tone = np.clip(0.52 + rail_grain * 0.18 + ext_grain * 0.22 + rail_lit_bias * 0.85, 0.0, 1.0)[:, :, None]
    b3_col = np.where(
        frieze_tone < 0.5,
        c_frieze_dark * (1.0 - frieze_tone * 2.0) + c_frieze_base * (frieze_tone * 2.0),
        c_frieze_base * (1.0 - (frieze_tone - 0.5) * 2.0) + c_frieze_light * ((frieze_tone - 0.5) * 2.0),
    )
    # Mottled weathered paint/stone flecks on the frieze (matching PictureFrame.jpeg's distressed texture)
    fleck_mask = (pitting_noise < 0.30) & m_band3
    b3_col = np.where(fleck_mask[:, :, None], b3_col * 0.72 + c_frieze_dark * 0.28, b3_col)
    col_arr = np.where(m_band3[:, :, None], b3_col, col_arr)

    # Band 4: Inner Carved Gothic Molding (t in [0.65, 0.80])
    m_band4 = in_frame & (tc >= 0.65) & (tc < 0.80)
    b4_shade = np.clip((h_map - 0.52) / 0.38 - rail_lit_bias * 0.6, 0.0, 1.0)[:, :, None]
    c_inner_mold_base = _rgb_norm(_mix_rgb(frieze_base, rim_base, 0.55))
    c_inner_mold_light = _rgb_norm(_mix_rgb(frieze_light, rim_light, 0.65))
    c_inner_mold_dark = _rgb_norm(_mix_rgb(frieze_dark, rim_shadow, 0.60))
    b4_col = c_inner_mold_dark * (1.0 - b4_shade) + c_inner_mold_light * b4_shade
    b4_mid = (1.0 - np.abs(b4_shade - 0.5) * 2.0) * 0.40
    b4_col = b4_col * (1.0 - b4_mid) + c_inner_mold_base * b4_mid
    col_arr = np.where(m_band4[:, :, None], b4_col, col_arr)

    # Band 5: Inner Liner / Mat & Sight-Edge Bevel (t in [0.80, 1.00])
    m_band5 = in_frame & (tc >= 0.80) & (tc <= 1.00)
    b5_shade = np.clip(0.75 + ext_grain * 0.14 - rail_lit_bias * 0.45, 0.0, 1.0)[:, :, None]
    b5_col = c_frieze_dark * (1.0 - b5_shade) + c_liner * b5_shade
    # Sight-edge bevel shading (t in [0.95, 1.00])
    m_sight = in_frame & (tc >= 0.95)
    sight_lit = np.where(is_bot_rail | is_right_stile, 0.88, 0.28)[:, :, None]
    sight_col = c_ink_soft * (1.0 - sight_lit) + _rgb_norm(_mix_rgb(liner_col, (255, 255, 255), 0.35)) * sight_lit
    b5_col = np.where(m_sight[:, :, None], sight_col, b5_col)
    col_arr = np.where(m_band5[:, :, None], b5_col, col_arr)

    # Central Recessed Aperture (t > 1.00)
    if np.any(in_aperture):
        ap_x0 = x0 + fw
        ap_x1 = x1 - fw
        ap_y0 = y0 + fw
        ap_y1 = y1 - fw
        ap_d = np.minimum(
            np.minimum(xx - ap_x0, ap_x1 - xx),
            np.minimum(yy - ap_y0, ap_y1 - yy),
        )
        ap_vig = np.clip(ap_d / max(8.0, min(span_w, span_h) * 0.12), 0.0, 1.0)[:, :, None]
        recess_col = c_ink * (1.0 - ap_vig * 0.35) + (c_ink_soft * 0.65) * (ap_vig * 0.35)
        col_arr = np.where(in_aperture[:, :, None], recess_col, col_arr)

    # -----------------------------------------------------------------------
    # 6. Hand-Inked Linework, Carved Notch Details, Chipped Bevels & Cross-Hatching (Pillow)
    # -----------------------------------------------------------------------
    img = array_to_pil(np.clip(col_arr, 0.0, 1.0), width, height)
    draw = ImageDraw.Draw(img)

    w_bold = max(2, int(round(3.0 * scale)))
    w_med = max(1, int(round(2.0 * scale)))
    w_thin = max(1, int(round(1.2 * scale)))

    # Draw carved Gothic gouge notches (warm gilded concave recess + rim highlight + hand-inked contour)
    notch_shadow_col = _mix_rgb(rim_base, rim_shadow, 0.58)
    notch_core_col = _mix_rgb(ink_soft, rim_shadow, 0.65)
    notch_hl_col = _mix_rgb(rim_light, rim_spec, 0.65)
    for n_cx, n_cy, n_rx, n_ry, n_ang, is_outer in carved_notches:
        pts_notch: List[Tuple[float, float]] = []
        pts_inner: List[Tuple[float, float]] = []
        pts_hl: List[Tuple[float, float]] = []
        rad = math.radians(n_ang)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        steps_n = 12
        for k in range(steps_n):
            theta = (k / float(steps_n)) * math.tau
            # Pointed Gothic leaf-tip profile
            sharpen = 1.0 + 0.18 * math.cos(2.0 * theta)
            lx = math.cos(theta) * n_rx * sharpen
            ly = math.sin(theta) * n_ry
            px = n_cx + lx * cos_a - ly * sin_a
            py = n_cy + lx * sin_a + ly * cos_a
            pts_notch.append((px, py))
            pts_inner.append((n_cx - 0.5 * scale + lx * 0.52 * cos_a - ly * 0.52 * sin_a, n_cy - 0.5 * scale + lx * 0.52 * sin_a + ly * 0.52 * cos_a))
            if math.sin(theta) > 0.0:
                pts_hl.append((px, py + 1.0 * scale))

        draw.polygon(pts_notch, fill=notch_shadow_col, outline=ink)
        draw.polygon(pts_inner, fill=notch_core_col)
        if len(pts_hl) >= 2:
            draw.line(pts_hl, fill=notch_hl_col, width=w_thin)

    # Draw concentric rectangular molding step contours & directional bevel highlights
    # Step positions in t:
    #   0.00 (outer boundary)
    #   0.15 (outer rim inner edge)
    #   0.24 (outer cove inner edge / frieze outer edge)
    #   0.65 (frieze inner edge / inner molding outer edge)
    #   0.80 (inner molding inner edge / liner outer edge)
    #   0.95 (sight-edge bevel outer lip)
    #   1.00 (inner aperture sight edge)
    step_specs = [
        (0.00, w_bold, rim_spec, ink, 0.85),
        (0.15, w_med, frieze_dark, rim_light, 0.65),
        (0.24, w_med, frieze_light, ink_soft, 0.70),
        (0.65, w_med, rim_light, ink_soft, 0.75),
        (0.80, w_med, liner_col, ink, 0.70),
        (0.95, w_thin, _mix_rgb(liner_col, (255, 255, 255), 0.5), ink_soft, 0.55),
        (1.00, w_bold, ink_soft, _mix_rgb(liner_col, (255, 255, 255), 0.4), 0.85),
    ]

    for t_step, line_w, top_left_hl, bot_right_sh, jit_mult in step_specs:
        off = t_step * fw
        rx0, ry0 = x0 + off, y0 + off
        rx1, ry1 = x1 - off, y1 - off
        if rx1 <= rx0 + 4 or ry1 <= ry0 + 4:
            continue

        hl_off = max(1.0, 1.8 * scale)
        # Bevel highlight/shadow lines adjacent to the step contour
        draw.line([(rx0 + hl_off, ry0 + hl_off), (rx1 - hl_off, ry0 + hl_off)], fill=top_left_hl, width=w_thin)
        draw.line([(rx0 + hl_off, ry0 + hl_off), (rx0 + hl_off, ry1 - hl_off)], fill=top_left_hl, width=w_thin)
        draw.line([(rx0 + hl_off, ry1 - hl_off), (rx1 - hl_off, ry1 - hl_off)], fill=bot_right_sh, width=w_thin)
        draw.line([(rx1 - hl_off, ry0 + hl_off), (rx1 - hl_off, ry1 - hl_off)], fill=bot_right_sh, width=w_thin)

        # Hand-inked wobbly contour lines
        jit = jit_mult * scale
        segs = max(10, int(round((rx1 - rx0) / max(16.0, 28.0 * scale))))
        draw_wobbly_line(draw, (rx0, ry0), (rx1, ry0), color=ink, width=line_w, segments=segs, jitter=jit, rng=rng)
        draw_wobbly_line(draw, (rx1, ry0), (rx1, ry1), color=ink, width=line_w, segments=segs, jitter=jit, rng=rng)
        draw_wobbly_line(draw, (rx1, ry1), (rx0, ry1), color=ink, width=line_w, segments=segs, jitter=jit, rng=rng)
        draw_wobbly_line(draw, (rx0, ry1), (rx0, ry0), color=ink, width=line_w, segments=segs, jitter=jit, rng=rng)

    # 45-Degree Corner Miter Seams (Hand-inked crease + bevel highlight)
    in_x0, in_y0 = x0 + fw, y0 + fw
    in_x1, in_y1 = x1 - fw, y1 - fw
    miter_corners = [
        ((x0, y0), (in_x0, in_y0), (1.5 * scale, -1.5 * scale)),
        ((x1, y0), (in_x1, in_y0), (1.5 * scale, 1.5 * scale)),
        ((x0, y1), (in_x0, in_y1), (-1.5 * scale, -1.5 * scale)),
        ((x1, y1), (in_x1, in_y1), (-1.5 * scale, 1.5 * scale)),
    ]
    for p_out, p_in, (hx_off, hy_off) in miter_corners:
        draw.line(
            [(p_out[0] + hx_off, p_out[1] + hy_off), (p_in[0] + hx_off, p_in[1] + hy_off)],
            fill=frieze_light,
            width=w_thin,
        )
        draw_wobbly_line(
            draw,
            p_out,
            p_in,
            color=ink,
            width=w_bold,
            segments=10,
            jitter=0.75 * scale,
            rng=rng,
        )

    # Hand-inked longitudinal wood/stone crease lines & surface cracks on the wide frieze
    frieze_t_min = 0.28 * fw
    frieze_t_max = 0.62 * fw
    num_creases = 5
    for i in range(num_creases):
        c_off = frieze_t_min + ((i + 0.5) / float(num_creases)) * (frieze_t_max - frieze_t_min)
        crease_col = ink_soft if i % 2 == 0 else _mix_rgb(frieze_dark, ink_soft, 0.5)
        # Top & Bottom horizontal frieze grain creases (stopping cleanly at the 45-deg miter lines!)
        for ry_c in (y0 + c_off, y1 - c_off):
            seg_x0 = x0 + c_off + rng.uniform(6 * scale, 24 * scale)
            seg_x1 = x1 - c_off - rng.uniform(6 * scale, 24 * scale)
            if seg_x1 > seg_x0 + 20 * scale:
                mid_x = 0.5 * (seg_x0 + seg_x1) + rng.uniform(-20 * scale, 20 * scale)
                draw_wobbly_line(draw, (seg_x0, ry_c), (mid_x, ry_c), color=crease_col, width=w_thin, segments=8, jitter=0.9 * scale, rng=rng)
                if rng.random() < 0.75:
                    draw_wobbly_line(draw, (mid_x + 14 * scale, ry_c), (seg_x1, ry_c), color=crease_col, width=w_thin, segments=8, jitter=0.9 * scale, rng=rng)
        # Left & Right vertical stile grain creases (stopping cleanly at the 45-deg miter lines!)
        for rx_c in (x0 + c_off, x1 - c_off):
            seg_y0 = y0 + c_off + rng.uniform(6 * scale, 24 * scale)
            seg_y1 = y1 - c_off - rng.uniform(6 * scale, 24 * scale)
            if seg_y1 > seg_y0 + 20 * scale:
                mid_y = 0.5 * (seg_y0 + seg_y1) + rng.uniform(-20 * scale, 20 * scale)
                draw_wobbly_line(draw, (rx_c, seg_y0), (rx_c, mid_y), color=crease_col, width=w_thin, segments=8, jitter=0.9 * scale, rng=rng)
                if rng.random() < 0.75:
                    draw_wobbly_line(draw, (rx_c, mid_y + 14 * scale), (rx_c, seg_y1), color=crease_col, width=w_thin, segments=8, jitter=0.9 * scale, rng=rng)

    # Fine surface cracks on the frieze
    for _ in range(6):
        side = rng.choice(["top", "bottom", "left", "right"])
        f_mid = 0.45 * fw
        if side == "top":
            cx_cr = rng.uniform(x0 + fw, x1 - fw)
            cy_cr = y0 + f_mid + rng.uniform(-0.12 * fw, 0.12 * fw)
        elif side == "bottom":
            cx_cr = rng.uniform(x0 + fw, x1 - fw)
            cy_cr = y1 - f_mid + rng.uniform(-0.12 * fw, 0.12 * fw)
        elif side == "left":
            cx_cr = x0 + f_mid + rng.uniform(-0.12 * fw, 0.12 * fw)
            cy_cr = rng.uniform(y0 + fw, y1 - fw)
        else:
            cx_cr = x1 - f_mid + rng.uniform(-0.12 * fw, 0.12 * fw)
            cy_cr = rng.uniform(y0 + fw, y1 - fw)
        draw_stone_crack(
            draw,
            (cx_cr, cy_cr),
            rng.uniform(0, math.tau),
            steps=rng.randint(3, 5),
            step_len=rng.uniform(6 * scale, 12 * scale),
            ink_color=ink_soft,
            highlight_color=frieze_light,
            rng=rng,
            scale=scale,
        )

    # Optional Corner Clasps / Rivets / Reliquary Rosettes
    if corner_clasps or style == "CathedralReliquaryFrame":
        clasp_inset = fw * 0.45
        clasp_r = max(4, int(round(fw * 0.18)))
        for c_cx, c_cy in (
            (x0 + clasp_inset, y0 + clasp_inset),
            (x1 - clasp_inset, y0 + clasp_inset),
            (x0 + clasp_inset, y1 - clasp_inset),
            (x1 - clasp_inset, y1 - clasp_inset),
        ):
            # Diamond/quatrefoil rosette plate
            plate_r = clasp_r * 1.35
            diamond = [
                (c_cx, c_cy - plate_r),
                (c_cx + plate_r, c_cy),
                (c_cx, c_cy + plate_r),
                (c_cx - plate_r, c_cy),
            ]
            draw.polygon(diamond, fill=rim_shadow, outline=ink)
            _draw_iron_rivet(
                draw,
                c_cx,
                c_cy,
                r=max(3, int(round(clasp_r * 0.55 / max(0.25, scale)))),
                iron_base=rim_base,
                iron_light=rim_spec,
                ink_color=ink,
                scale=scale,
            )

    # Chipped Bevel Nicks (Synchronized in both Color Map and Height Map!)
    if chipped_bevels:
        chip_bands = [0.00, 0.15, 0.24, 0.65, 0.80, 1.00]
        for b_t in chip_bands:
            b_off = b_t * fw
            bx0, by0 = x0 + b_off, y0 + b_off
            bx1, by1 = x1 - b_off, y1 - b_off
            if bx1 - bx0 < 40 * scale or by1 - by0 < 40 * scale:
                continue
            num_chips = rng.randint(2, 4)
            for _ in range(num_chips):
                side = rng.choice(["top", "bottom", "left", "right"])
                cw_chip = max(3, int(round(rng.uniform(5.0, 12.0) * scale)))
                cd_chip = max(2, int(round(rng.uniform(3.0, 7.5) * scale)))
                if side == "top":
                    cx_ch = rng.uniform(bx0 + 20 * scale, bx1 - 20 * scale)
                    cy_ch = by0
                    poly = [(cx_ch - cw_chip, cy_ch), (cx_ch, cy_ch + cd_chip), (cx_ch + cw_chip, cy_ch)]
                    hl_line = [(cx_ch - cw_chip, cy_ch), (cx_ch, cy_ch + cd_chip)]
                elif side == "bottom":
                    cx_ch = rng.uniform(bx0 + 20 * scale, bx1 - 20 * scale)
                    cy_ch = by1
                    poly = [(cx_ch - cw_chip, cy_ch), (cx_ch, cy_ch - cd_chip), (cx_ch + cw_chip, cy_ch)]
                    hl_line = [(cx_ch - cw_chip, cy_ch), (cx_ch, cy_ch - cd_chip)]
                elif side == "left":
                    cx_ch = bx0
                    cy_ch = rng.uniform(by0 + 20 * scale, by1 - 20 * scale)
                    poly = [(cx_ch, cy_ch - cw_chip), (cx_ch + cd_chip, cy_ch), (cx_ch, cy_ch + cw_chip)]
                    hl_line = [(cx_ch, cy_ch - cw_chip), (cx_ch + cd_chip, cy_ch)]
                else:
                    cx_ch = bx1
                    cy_ch = rng.uniform(by0 + 20 * scale, by1 - 20 * scale)
                    poly = [(cx_ch, cy_ch - cw_chip), (cx_ch - cd_chip, cy_ch), (cx_ch, cy_ch + cw_chip)]
                    hl_line = [(cx_ch, cy_ch - cw_chip), (cx_ch - cd_chip, cy_ch)]

                draw.polygon(poly, fill=ink)
                draw.line(hl_line, fill=rim_spec if b_t < 0.2 else frieze_light, width=w_thin)

                # Carve smooth radial/wedge chip nick into Height Map
                ix0 = max(0, int(min(p[0] for p in poly)) - 1)
                ix1 = min(width, int(max(p[0] for p in poly)) + 2)
                iy0 = max(0, int(min(p[1] for p in poly)) - 1)
                iy1 = min(height, int(max(p[1] for p in poly)) + 2)
                if ix1 > ix0 and iy1 > iy0:
                    rad_ch = max(2.0, float(max(cw_chip, cd_chip)))
                    ch_dist = np.hypot(xx[iy0:iy1, ix0:ix1] - cx_ch, yy[iy0:iy1, ix0:ix1] - cy_ch) / rad_ch
                    ch_dip = np.where(ch_dist < 1.0, 0.16 * (1.0 - ch_dist), 0.0).astype(np.float32)
                    h_map[iy0:iy1, ix0:ix1] = np.maximum(0.0, h_map[iy0:iy1, ix0:ix1] - ch_dip)

    # Subtle Crevice Cross-Hatching along the Recessed Cove, Frieze Margins & Inner Sight Edge
    if cross_hatching:
        cove_pad = int(round(0.16 * fw))
        draw_cross_hatching(
            draw,
            (int(x0 + cove_pad), int(y0 + cove_pad), int(x1 - cove_pad), int(y1 - cove_pad)),
            color=ink_soft,
            spacing=max(3, int(round(8 * scale))),
            length=max(3, int(round(9 * scale))),
            width=w_thin,
            seed=seed + 19,
            border_only=True,
            border_thickness=max(6, int(round(0.14 * fw))),
        )
        inner_pad = int(round(0.65 * fw))
        draw_cross_hatching(
            draw,
            (int(x0 + inner_pad), int(y0 + inner_pad), int(x1 - inner_pad), int(y1 - inner_pad)),
            color=ink_soft,
            spacing=max(3, int(round(9 * scale))),
            length=max(3, int(round(8 * scale))),
            width=w_thin,
            seed=seed + 43,
            border_only=True,
            border_thickness=max(5, int(round(0.12 * fw))),
        )

    # Finalize outputs
    h_out = np.clip(h_map, 0.0, 1.0).astype(np.float32)
    mask_out = np.where(in_frame, 1.0, 0.0).astype(np.float32)
    col_out = pil_to_color_array(img)

    return {
        "out": col_out,
        "height": h_out,
        "mask": mask_out,
    }


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="GothicPictureFrame",
    category="Stylized",
    header_color=(188, 128, 48),
    inputs=(
        PortDef("bg", "Background", "color"),
        PortDef("grain", "Surface Grain", "height"),
        PortDef("wood_base", "Wood Base", "color"),
        PortDef("wood_light", "Wood Light", "color"),
        PortDef("wood_dark", "Wood Dark", "color"),
        PortDef("brass_base", "Brass Base", "color"),
        PortDef("brass_light", "Brass Light", "color"),
        PortDef("brass_shadow", "Brass Shadow", "color"),
        PortDef("brass_spec", "Brass Specular", "color"),
        PortDef("stone_light", "Stone Light", "color"),
        PortDef("stone_shadow", "Stone Shadow", "color"),
        PortDef("stone_inlay", "Liner Inlay", "color"),
        PortDef("ink", "Ink Outline", "color"),
        PortDef("ink_soft", "Ink Soft", "color"),
    ),
    outputs=(
        PortDef("out", "Color", "color"),
        PortDef("height", "Height Map", "height"),
        PortDef("mask", "Frame Mask", "height"),
    ),
    params=(
        ParamDef(
            "style",
            "Frame Style",
            "choice",
            "GildedMiteredFrame",
            choices=(
                "GildedMiteredFrame",
                "CarvedStoneFrame",
                "IronBoundTimberFrame",
                "CathedralReliquaryFrame",
            ),
        ),
        ParamDef("frame_thickness", "Molding Width", "float", 0.26, 0.10, 0.45, 0.01),
        ParamDef("margin", "Outer Margin", "float", 0.00, 0.00, 0.20, 0.01),
        ParamDef("outer_notches", "Outer Carvings", "int", 14, 4, 36, 1),
        ParamDef("inner_notches", "Inner Carvings", "int", 10, 4, 32, 1),
        ParamDef("miter_depth", "Miter Groove", "float", 0.75, 0.0, 1.0, 0.05),
        ParamDef("grain_strength", "Grain Relief", "float", 0.55, 0.0, 1.0, 0.05),
        ParamDef("corner_clasps", "Corner Clasps", "bool", False),
        ParamDef("chipped_bevels", "Chipped Bevels", "bool", True),
        ParamDef("cross_hatching", "Cross-Hatching", "bool", True),
        ParamDef("seed", "Seed", "int", 808, 1, 9999, 1),
    ),
    evaluator=eval_gothic_picture_frame,
    edition="paid",
)
