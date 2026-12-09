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
)


def eval_hospital_monitor_screen(
    width: int,
    height: int,
    params: Dict[str, Any],
    inputs: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """
    Hand-drawn anime dark-fantasy medical CRT / diagnostic monitor screen:
    - VitalECGGlitch: Phosphor ECG waveform corrupting into cyan/magenta glitch bars + cracked glass
    - MRIDiagnosticScan: Glowing arcane-cyan ring diagnostic scan with telemetry bars + glitch tears
    - StaticCracked: Haunted static snow with spiderweb fracture cracks & dark metallic housing
    """
    style = str(params.get("style", "VitalECGGlitch"))
    bezel_ratio = max(0.04, min(0.18, float(params.get("bezel_ratio", 0.09))))
    glitch_intensity = max(0.0, min(1.0, float(params.get("glitch_intensity", 0.65))))
    cracks = max(0, min(14, int(params.get("cracks", 7))))
    scanlines = bool(params.get("scanlines", True))
    seed = int(params.get("seed", 707))

    bezel_color = _arr_to_mean_rgb(inputs.get("bezel_color"), (76, 84, 88))
    screen_bg = _arr_to_mean_rgb(inputs.get("screen_bg"), (18, 30, 36))
    glow_primary = _arr_to_mean_rgb(inputs.get("glow_primary"), (100, 218, 224))
    glow_glitch = _arr_to_mean_rgb(inputs.get("glow_glitch"), (224, 96, 126))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (14, 17, 22))

    rng = random.Random(seed)
    scale = (width + height) / 1024.0
    lw_main = max(1, int(round(3.0 * scale)))
    lw_thin = max(1, int(round(1.6 * scale)))

    bg_arr = inputs.get("bg")
    if bg_arr is not None:
        img = array_to_pil(bg_arr, width, height).copy()
    else:
        img = Image.new("RGB", (width, height), bezel_color)

    draw = ImageDraw.Draw(img)

    bx = max(4, int(round(width * bezel_ratio)))
    by = max(4, int(round(height * bezel_ratio)))
    sx0, sy0, sx1, sy1 = bx, by, width - bx, height - int(by * 1.25)
    sw, sh = max(8, sx1 - sx0), max(8, sy1 - sy0)

    # Outer monitor casing with bevel & corner bolts
    draw.rectangle([0, 0, width - 1, height - 1], fill=bezel_color, outline=ink, width=lw_main)
    draw.line([(lw_main, lw_main), (width - lw_main, lw_main)], fill=_mix_rgb(bezel_color, (215, 224, 226), 0.35), width=lw_thin)
    draw.line([(lw_main, lw_main), (lw_main, height - lw_main)], fill=_mix_rgb(bezel_color, (215, 224, 226), 0.35), width=lw_thin)
    draw.line([(lw_main, height - lw_main), (width - lw_main, height - lw_main)], fill=_scale_rgb(bezel_color, 0.55), width=lw_thin)

    # Recessed dark screen cavity
    draw.rectangle([sx0 - lw_main, sy0 - lw_main, sx1 + lw_main, sy1 + lw_main], fill=ink)
    draw.rectangle([sx0, sy0, sx1, sy1], fill=screen_bg, outline=ink, width=lw_thin)

    # Status LEDs & buttons along bottom bezel
    btn_y = (sy1 + height) // 2
    for b_i in range(4):
        btn_x = sx0 + int(sw * (0.12 + b_i * 0.08))
        br = max(2, int(round(5.0 * scale)))
        draw.rectangle([btn_x - br, btn_y - br // 2, btn_x + br, btn_y + br // 2], fill=_scale_rgb(bezel_color, 0.72), outline=ink, width=1)
    led_x = sx1 - int(sw * 0.08)
    led_r = max(2, int(round(5.5 * scale)))
    draw.ellipse([led_x - led_r, btn_y - led_r, led_x + led_r, btn_y + led_r], fill=glow_glitch, outline=ink, width=1)

    # Phosphor background grid
    grid_col = _mix_rgb(screen_bg, glow_primary, 0.16)
    g_step = max(8, int(round(sw / 10.0)))
    for gx in range(sx0, sx1, g_step):
        draw.line([(gx, sy0), (gx, sy1)], fill=grid_col, width=1)
    for gy in range(sy0, sy1, g_step):
        draw.line([(sx0, gy), (sx1, gy)], fill=grid_col, width=1)

    if style == "VitalECGGlitch":
        # Three stacked ECG vital waveforms
        for lane, (y_frac, col) in enumerate(((0.30, glow_primary), (0.56, (156, 224, 146)), (0.78, glow_glitch))):
            base_y = sy0 + sh * y_frac
            pts: List[Tuple[float, float]] = []
            steps = 72
            for s in range(steps + 1):
                u = s / float(steps)
                px = sx0 + u * sw
                # Heartbeat pulse cycles + corruption spikes on right half
                cyc = (u * 3.0 + lane * 0.25) % 1.0
                if 0.38 < cyc < 0.44:
                    py = base_y - sh * 0.04
                elif 0.44 <= cyc < 0.48:
                    py = base_y + sh * 0.04
                elif 0.48 <= cyc < 0.53:
                    py = base_y - sh * (0.14 if lane == 0 else 0.09)
                elif 0.53 <= cyc < 0.57:
                    py = base_y + sh * 0.06
                else:
                    py = base_y
                if u > 0.58 and glitch_intensity > 0.2:
                    py += rng.uniform(-sh * 0.07, sh * 0.07) * glitch_intensity
                pts.append((px, max(sy0 + 4, min(sy1 - 4, py))))
            # Outer soft glow + crisp core trace
            draw.line(pts, fill=_mix_rgb(col, screen_bg, 0.52), width=max(3, int(round(6.0 * scale))), joint="curve")
            draw.line(pts, fill=col, width=max(1, int(round(2.4 * scale))), joint="curve")

    elif style == "MRIDiagnosticScan":
        # Glowing MRI ring cross-section (matching bottom-right MRI concept!)
        cx = sx0 + sw * 0.36
        cy = sy0 + sh * 0.50
        r_out = min(sw, sh) * 0.32
        for r_mul, col, w_mul in (
            (1.12, _mix_rgb(glow_primary, screen_bg, 0.65), 10.0),
            (0.95, glow_primary, 4.5),
            (0.68, _mix_rgb(glow_glitch, glow_primary, 0.45), 3.0),
            (0.42, glow_glitch, 2.5),
        ):
            rr = r_out * r_mul
            draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col, width=max(1, int(round(w_mul * scale))))
        # Crosshair ticks
        draw.line([(cx - r_out * 1.25, cy), (cx + r_out * 1.25, cy)], fill=grid_col, width=lw_thin)
        draw.line([(cx, cy - r_out * 1.25), (cx, cy + r_out * 1.25)], fill=grid_col, width=lw_thin)

        # Telemetry bar readouts on right side of screen
        bar_x0 = sx0 + int(sw * 0.68)
        bar_max_w = int(sw * 0.24)
        for i in range(9):
            by_bar = sy0 + int(sh * (0.14 + i * 0.082))
            bw = int(bar_max_w * rng.uniform(0.25, 0.96))
            bcol = glow_glitch if (i in (2, 6) and glitch_intensity > 0.3) else glow_primary
            draw.rectangle([bar_x0, by_bar, bar_x0 + bw, by_bar + max(3, int(round(8 * scale)))], fill=bcol)

    else:  # StaticCracked
        # Coarse anime static snow blocks
        cell = max(3, int(round(6.0 * scale)))
        for yy in range(sy0, sy1, cell):
            for xx in range(sx0, sx1, cell):
                v = rng.random()
                if v > 0.52:
                    c = _mix_rgb(screen_bg, (206, 218, 222), (v - 0.52) * 1.8)
                    draw.rectangle([xx, yy, min(sx1, xx + cell), min(sy1, yy + cell)], fill=c)

    # Horizontal RGB chromatic glitch tear bars
    num_glitches = int(round(4 + glitch_intensity * 14))
    for _ in range(num_glitches):
        gy = rng.randint(sy0 + 2, max(sy0 + 3, sy1 - 6))
        gh = max(2, int(round(rng.uniform(2.0, 10.0) * scale)))
        gx0 = rng.randint(sx0, sx0 + sw // 2)
        gx1 = min(sx1, gx0 + rng.randint(sw // 5, int(sw * 0.75)))
        gcol = rng.choice([glow_primary, glow_glitch, (236, 240, 246), ink])
        draw.rectangle([gx0, gy, gx1, min(sy1, gy + gh)], fill=gcol)

    # CRT Scanlines
    if scanlines:
        step_y = max(2, int(round(4.0 * scale)))
        for yy in range(sy0, sy1, step_y):
            draw.line([(sx0, yy), (sx1, yy)], fill=_scale_rgb(ink, 1.15), width=1)

    # Spiderweb cracked glass impact point
    if cracks > 0:
        icx = sx0 + sw * rng.uniform(0.32, 0.72)
        icy = sy0 + sh * rng.uniform(0.28, 0.68)
        for k in range(cracks):
            ang = (k / float(cracks)) * math.tau + rng.uniform(-0.22, 0.22)
            step_len = min(sw, sh) * rng.uniform(0.06, 0.13)
            draw_stone_crack(draw, (icx, icy), ang, 4, step_len, ink, (220, 232, 236), rng, scale=scale * 0.85)

    # Re-stroke inner screen frame
    draw.rectangle([sx0, sy0, sx1, sy1], outline=ink, width=lw_main)
    draw_cross_hatching(draw, (lw_main, height - by, width - lw_main, height - lw_main), ink, spacing=max(5, int(round(9 * scale))), length=max(6, int(round(12 * scale))), seed=seed + 19, border_only=False)

    return {"out": pil_to_color_array(img)}


SPEC = NodeTypeSpec(
    type_name="HospitalMonitorScreen",
    category="Stylized",
    header_color=(68, 128, 142),
    inputs=(
        PortDef("bg", "Background", "color"),
        PortDef("bezel_color", "Bezel Color", "color"),
        PortDef("screen_bg", "Screen BG", "color"),
        PortDef("glow_primary", "Primary Glow", "color"),
        PortDef("glow_glitch", "Glitch Accent", "color"),
        PortDef("ink", "Ink", "color"),
    ),
    outputs=(PortDef("out", "Color", "color"),),
    params=(
        ParamDef("style", "Monitor Style", "choice", "VitalECGGlitch", choices=("VitalECGGlitch", "MRIDiagnosticScan", "StaticCracked")),
        ParamDef("bezel_ratio", "Bezel Width", "float", 0.09, 0.04, 0.18, 0.005),
        ParamDef("glitch_intensity", "Glitch Intensity", "float", 0.65, 0.0, 1.0, 0.05),
        ParamDef("cracks", "Glass Cracks", "int", 7, 0, 14, 1),
        ParamDef("scanlines", "CRT Scanlines", "bool", True),
        ParamDef("seed", "Seed", "int", 707, 0, 99999, 1),
    ),
    evaluator=eval_hospital_monitor_screen,
    edition="paid",
)
