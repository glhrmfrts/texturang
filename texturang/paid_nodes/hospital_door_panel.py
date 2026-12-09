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
    _scale_rgb,
    draw_cross_hatching,
    draw_stone_crack,
    draw_wobbly_line,
)


def _draw_caution_tape_band(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    tape_w: float,
    tape_yellow: RGB,
    ink: RGB,
    scale: float,
) -> None:
    """Draws a hand-inked yellow-and-black diagonal hazard tape strip between p0 and p1."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    ln = math.hypot(dx, dy)
    if ln < 1e-4:
        return
    ux, uy = dx / ln, dy / ln
    nx, ny = -uy, ux
    hw = tape_w * 0.5

    quad = [
        (p0[0] - nx * hw, p0[1] - ny * hw),
        (p1[0] - nx * hw, p1[1] - ny * hw),
        (p1[0] + nx * hw, p1[1] + ny * hw),
        (p0[0] + nx * hw, p0[1] + ny * hw),
    ]
    # Subtle drop shadow
    shadow_quad = [(x, y + max(2.0, 4.0 * scale)) for x, y in quad]
    draw.polygon(shadow_quad, fill=_scale_rgb(ink, 1.15))
    draw.polygon(quad, fill=tape_yellow, outline=ink)

    # Alternating diagonal black hazard stripes clipped along band length
    stripe_pitch = max(8.0, tape_w * 1.15)
    stripe_w = stripe_pitch * 0.45
    skew = tape_w * 0.55
    pos = -stripe_pitch
    while pos < ln + stripe_pitch:
        s0 = max(0.0, pos)
        s1 = min(ln, pos + stripe_w)
        s2 = min(ln, pos + stripe_w + skew)
        s3 = max(0.0, pos + skew)
        if s1 > s0 and s2 > s3:
            spoly = [
                (p0[0] + ux * s0 - nx * hw, p0[1] + uy * s0 - ny * hw),
                (p0[0] + ux * s1 - nx * hw, p0[1] + uy * s1 - ny * hw),
                (p0[0] + ux * s2 + nx * hw, p0[1] + uy * s2 + ny * hw),
                (p0[0] + ux * s3 + nx * hw, p0[1] + uy * s3 + ny * hw),
            ]
            draw.polygon(spoly, fill=ink)
        pos += stripe_pitch

    # Crisp ink border edges
    lw = max(1, int(round(2.2 * scale)))
    draw.line([quad[0], quad[1]], fill=ink, width=lw)
    draw.line([quad[2], quad[3]], fill=ink, width=lw)


def _draw_frosted_pane(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    glass_col: RGB,
    ink: RGB,
    ink_soft: RGB,
    rng: random.Random,
    scale: float,
) -> None:
    x0, y0, x1, y1 = box
    lw = max(1, int(round(2.8 * scale)))
    draw.rectangle([x0, y0, x1, y1], fill=glass_col, outline=ink, width=lw)
    # Diagonal anime glass sheen streaks
    hi = _mix_rgb(glass_col, (238, 246, 242), 0.52)
    w = x1 - x0
    h = y1 - y0
    draw.polygon(
        [(x0 + w * 0.12, y0 + h * 0.08), (x0 + w * 0.38, y0 + h * 0.08),
         (x0 + w * 0.12, y0 + h * 0.48)],
        fill=hi,
    )
    draw.line(
        [(x0 + w * 0.25, y0 + h * 0.72), (x0 + w * 0.78, y0 + h * 0.18)],
        fill=hi,
        width=max(2, int(round(4.0 * scale))),
    )
    # Crack inside glass
    draw_stone_crack(
        draw,
        (x0 + w * 0.72, y0 + h * 0.22),
        math.pi * 0.72,
        4,
        max(4.0, min(w, h) * 0.16),
        ink_soft,
        hi,
        rng,
        scale=scale * 0.75,
    )
    draw.rectangle([x0, y0, x1, y1], outline=ink, width=lw)


def eval_hospital_door_panel(
    width: int,
    height: int,
    params: Dict[str, Any],
    inputs: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """
    Hand-drawn anime gothic hospital doors:
    - SingleWardDoor: Patient room door with frosted observation window, handle, kickplate & grime
    - DoubleOperatingDoor: Swinging double hospital doors with twin panes & stainless push plates
    - ElevatorCautionDoors: Rusted steel elevator doors crisscrossed with yellow/black caution tape
    """
    style = str(params.get("style", "SingleWardDoor"))
    frame_ratio = max(0.03, min(0.14, float(params.get("frame_ratio", 0.075))))
    rust_amount = max(0.0, min(1.0, float(params.get("rust_amount", 0.55))))
    caution_tape = bool(params.get("caution_tape", style == "ElevatorCautionDoors"))
    cross_hatching = bool(params.get("cross_hatching", True))
    seed = int(params.get("seed", 606))

    door_base = _arr_to_mean_rgb(inputs.get("door_base"), (152, 162, 150))
    door_shadow = _arr_to_mean_rgb(inputs.get("door_shadow"), (88, 98, 92))
    frame_color = _arr_to_mean_rgb(inputs.get("frame_color"), (78, 86, 84))
    metal_color = _arr_to_mean_rgb(inputs.get("metal_color"), (126, 136, 138))
    glass_color = _arr_to_mean_rgb(inputs.get("glass_color"), (104, 134, 138))
    rust_color = _arr_to_mean_rgb(inputs.get("rust_color"), (122, 72, 46))
    tape_color = _arr_to_mean_rgb(inputs.get("tape_color"), (218, 178, 56))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (18, 21, 26))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (46, 52, 58))

    rng = random.Random(seed)
    scale = (width + height) / 1024.0
    lw_main = max(1, int(round(3.2 * scale)))
    lw_thin = max(1, int(round(1.6 * scale)))

    bg_arr = inputs.get("bg")
    if bg_arr is not None:
        img = array_to_pil(bg_arr, width, height).copy()
    else:
        img = Image.new("RGB", (width, height), frame_color)

    draw = ImageDraw.Draw(img)

    fx = max(4, int(round(width * frame_ratio)))
    fy = max(4, int(round(height * frame_ratio * 0.75)))
    dx0, dy0, dx1, dy1 = fx, fy, width - fx, height - 2

    # Outer metal frame bevels
    draw.rectangle([0, 0, width - 1, height - 1], fill=frame_color, outline=ink, width=lw_main)
    draw.line([(lw_main, lw_main), (width - lw_main, lw_main)], fill=_mix_rgb(frame_color, (220, 224, 218), 0.35), width=lw_thin)
    draw.rectangle([dx0, dy0, dx1, dy1], fill=door_base, outline=ink, width=lw_main)

    # Door highlight/shadow bevel
    d_hl = _mix_rgb(door_base, (238, 240, 232), 0.36)
    d_sh = _mix_rgb(door_base, door_shadow, 0.58)
    draw.line([(dx0 + lw_main, dy0 + lw_main), (dx1 - lw_main, dy0 + lw_main)], fill=d_hl, width=lw_thin)
    draw.line([(dx0 + lw_main, dy0 + lw_main), (dx0 + lw_main, dy1 - lw_main)], fill=d_hl, width=lw_thin)
    draw.line([(dx1 - lw_main, dy0 + lw_main), (dx1 - lw_main, dy1 - lw_main)], fill=d_sh, width=lw_thin)

    dw = dx1 - dx0
    dh = dy1 - dy0

    if style == "SingleWardDoor":
        # Frosted tall observation window
        wx0 = dx0 + int(dw * 0.24)
        wx1 = dx0 + int(dw * 0.76)
        wy0 = dy0 + int(dh * 0.11)
        wy1 = dy0 + int(dh * 0.42)
        _draw_frosted_pane(draw, (wx0, wy0, wx1, wy1), glass_color, ink, ink_soft, rng, scale)

        # Recessed lower decorative panel
        px0, px1 = dx0 + int(dw * 0.15), dx0 + int(dw * 0.85)
        py0, py1 = dy0 + int(dh * 0.50), dy0 + int(dh * 0.76)
        draw.rectangle([px0, py0, px1, py1], fill=_mix_rgb(door_base, door_shadow, 0.16), outline=ink_soft, width=lw_thin)

        # Metal kickplate at bottom
        ky0 = dy0 + int(dh * 0.82)
        draw.rectangle([dx0 + lw_main, ky0, dx1 - lw_main, dy1 - lw_main], fill=metal_color, outline=ink, width=lw_thin)
        # Handle + lock plate
        hx = dx0 + int(dw * 0.82)
        hy = dy0 + int(dh * 0.54)
        draw.rectangle([hx - int(dw * 0.045), hy - int(dh * 0.05), hx + int(dw * 0.045), hy + int(dh * 0.06)], fill=metal_color, outline=ink, width=lw_thin)
        draw.rectangle([hx - int(dw * 0.14), hy - int(dh * 0.012), hx + int(dw * 0.02), hy + int(dh * 0.012)], fill=_mix_rgb(metal_color, (230, 224, 200), 0.35), outline=ink, width=lw_thin)

    elif style == "DoubleOperatingDoor":
        mid_x = (dx0 + dx1) // 2
        # Left & right observation windows
        for side in (0, 1):
            lx0 = dx0 if side == 0 else mid_x
            lw_half = dw // 2
            wx0 = lx0 + int(lw_half * 0.26)
            wx1 = lx0 + int(lw_half * 0.74)
            wy0 = dy0 + int(dh * 0.14)
            wy1 = dy0 + int(dh * 0.38)
            _draw_frosted_pane(draw, (wx0, wy0, wx1, wy1), glass_color, ink, ink_soft, rng, scale)

            # Vertical stainless push-plate
            ppx = lx0 + (int(lw_half * 0.78) if side == 0 else int(lw_half * 0.22))
            ppw = max(4, int(lw_half * 0.11))
            draw.rectangle([ppx - ppw, dy0 + int(dh * 0.45), ppx + ppw, dy0 + int(dh * 0.68)], fill=metal_color, outline=ink, width=lw_thin)

        # Bottom stainless kickplates
        ky0 = dy0 + int(dh * 0.78)
        draw.rectangle([dx0 + lw_main, ky0, dx1 - lw_main, dy1 - lw_main], fill=metal_color, outline=ink, width=lw_thin)
        # Center vertical meeting seam
        draw.line([(mid_x, dy0), (mid_x, dy1)], fill=ink, width=max(2, int(round(5.0 * scale))))

    else:  # ElevatorCautionDoors
        mid_x = (dx0 + dx1) // 2
        # Vertical brushed steel streaks
        for _ in range(int(round(28 * scale))):
            sx = rng.uniform(dx0 + 4, dx1 - 4)
            col = _mix_rgb(door_base, metal_color, rng.uniform(0.15, 0.65))
            draw.line([(sx, dy0 + 4), (sx, dy1 - 4)], fill=col, width=max(1, int(round(2 * scale))))

        # Top elevator floor indicator panel inside frame header
        ind_w = int(width * 0.26)
        ind_h = max(6, int(fy * 0.68))
        ix0, iy0 = width // 2 - ind_w // 2, max(2, (fy - ind_h) // 2)
        draw.rectangle([ix0, iy0, ix0 + ind_w, iy0 + ind_h], fill=ink, outline=ink_soft, width=lw_thin)
        # Glowing indicator dot ("2F")
        dot_r = max(2, int(ind_h * 0.26))
        draw.ellipse([width // 2 - dot_r, iy0 + ind_h // 2 - dot_r, width // 2 + dot_r, iy0 + ind_h // 2 + dot_r], fill=(218, 92, 68))

        # Subtle recessed door panels
        for side_x0, side_x1 in ((dx0 + int(dw * 0.06), mid_x - int(dw * 0.04)), (mid_x + int(dw * 0.04), dx1 - int(dw * 0.06))):
            draw.rectangle([side_x0, dy0 + int(dh * 0.05), side_x1, dy1 - int(dh * 0.05)], outline=ink_soft, width=lw_thin)

        # Heavy center split seam
        draw.line([(mid_x, dy0), (mid_x, dy1)], fill=ink, width=max(3, int(round(7.0 * scale))))

    # Soft layered rust & grime wash along bottom, corners & seams (RGBA blended so it never looks like flat cutouts)
    grime_overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grime_overlay)

    # Bottom damp gradient wash near kickplate/floor
    wash_h = max(12, int(dh * 0.28))
    for wy in range(dy1 - wash_h, dy1, max(1, int(round(2 * scale)))):
        t = (wy - (dy1 - wash_h)) / max(1.0, float(wash_h))
        alpha = int(round(t * t * rust_amount * 115))
        gdraw.line([(dx0, wy), (dx1, wy)], fill=(rust_color[0], rust_color[1], rust_color[2], alpha), width=max(1, int(round(2 * scale))))

    # Subtle translucent rust blotches & dry-brush streaks concentrated near edges & seams
    for _ in range(int(round(6 + rust_amount * 16))):
        rx = rng.uniform(dx0 + 6, dx1 - 6)
        ry = rng.uniform(dy0 + dh * 0.35, dy1 - 6)
        rrx = rng.uniform(0.025, 0.09) * dw
        rry = rng.uniform(0.03, 0.11) * dh
        for layer_i, (rmul, a_val) in enumerate(((1.25, 42), (0.85, 68), (0.50, 88))):
            pts = []
            for i in range(12):
                ang = (i / 12.0) * math.tau
                pts.append((
                    rx + math.cos(ang) * rrx * rmul * rng.uniform(0.7, 1.25),
                    ry + math.sin(ang) * rry * rmul * rng.uniform(0.7, 1.25),
                ))
            rc = _mix_rgb(rust_color, door_shadow, 0.35 if layer_i == 0 else 0.15)
            gdraw.polygon(pts, fill=(rc[0], rc[1], rc[2], int(a_val * rust_amount)))

    # Vertical rust drip lines under window sills, handle & hinges
    for _ in range(int(round(6 + rust_amount * 12))):
        rx = rng.uniform(dx0 + 8, dx1 - 8)
        ry0 = rng.uniform(dy0 + dh * 0.15, dy0 + dh * 0.65)
        drip_len = rng.uniform(0.10, 0.28) * dh
        rc = _mix_rgb(rust_color, ink_soft, 0.35)
        gdraw.line(
            [(rx, ry0), (rx + rng.uniform(-3, 3) * scale, min(dy1, ry0 + drip_len))],
            fill=(rc[0], rc[1], rc[2], int(125 * rust_amount)),
            width=max(1, int(round(2.2 * scale))),
        )

    img = Image.alpha_composite(img.convert("RGBA"), grime_overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Re-stroke crisp door frame & center seam over grime
    draw.rectangle([dx0, dy0, dx1, dy1], outline=ink, width=lw_main)
    if style in ("DoubleOperatingDoor", "ElevatorCautionDoors"):
        mid_x = (dx0 + dx1) // 2
        draw.line([(mid_x, dy0), (mid_x, dy1)], fill=ink, width=max(2, int(round(5.5 * scale))))

    if cross_hatching:
        draw_cross_hatching(draw, (dx0 + 4, dy1 - int(dh * 0.16), dx1 - 4, dy1 - 4), ink_soft, spacing=max(5, int(round(9 * scale))), length=max(6, int(round(12 * scale))), seed=seed + 1, border_only=False)
        draw_cross_hatching(draw, (dx0 + 4, dy0 + 4, dx1 - 4, dy0 + int(dh * 0.08)), ink_soft, spacing=max(5, int(round(9 * scale))), length=max(6, int(round(12 * scale))), seed=seed + 2, border_only=False)

    # Diagonal yellow/black caution tape crisscrossing the door (iconic Elevator Shaft look)
    if caution_tape:
        tw = max(10.0, min(width, height) * 0.068)
        _draw_caution_tape_band(draw, (0, height * 0.34), (width, height * 0.58), tw, tape_color, ink, scale)
        _draw_caution_tape_band(draw, (0, height * 0.64), (width, height * 0.40), tw, tape_color, ink, scale)

    return {"out": pil_to_color_array(img)}


SPEC = NodeTypeSpec(
    type_name="HospitalDoorPanel",
    category="Stylized",
    header_color=(104, 122, 128),
    inputs=(
        PortDef("bg", "Background", "color"),
        PortDef("door_base", "Door Base", "color"),
        PortDef("door_shadow", "Door Shadow", "color"),
        PortDef("frame_color", "Frame Color", "color"),
        PortDef("metal_color", "Metal Hardware", "color"),
        PortDef("glass_color", "Glass Color", "color"),
        PortDef("rust_color", "Rust Color", "color"),
        PortDef("tape_color", "Caution Tape", "color"),
        PortDef("ink", "Ink", "color"),
        PortDef("ink_soft", "Soft Ink", "color"),
    ),
    outputs=(PortDef("out", "Color", "color"),),
    params=(
        ParamDef("style", "Door Style", "choice", "SingleWardDoor", choices=("SingleWardDoor", "DoubleOperatingDoor", "ElevatorCautionDoors")),
        ParamDef("frame_ratio", "Frame Width", "float", 0.075, 0.03, 0.14, 0.005),
        ParamDef("rust_amount", "Rust & Grime", "float", 0.55, 0.0, 1.0, 0.05),
        ParamDef("caution_tape", "Caution Tape", "bool", False),
        ParamDef("cross_hatching", "Cross Hatching", "bool", True),
        ParamDef("seed", "Seed", "int", 606, 0, 99999, 1),
    ),
    evaluator=eval_hospital_door_panel,
    edition="paid",
)
