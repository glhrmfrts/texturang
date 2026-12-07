from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from texturang.model import ParamDef, PortDef, RGB
from texturang.nodes import (
    NodeTypeSpec,
    array_to_pil,
    pil_to_color_array,
)
from texturang.paid_nodes._common import (
    _arr_to_mean_rgb,
    _mix_rgb,
    _scale_rgb,
    draw_cross_hatching,
    draw_wobbly_line,
)


def _draw_horizontal_staggered_planks(
    width: int,
    height: int,
    wood_base: RGB,
    wood_light: RGB,
    wood_dark: RGB,
    wood_warm: RGB,
    ink: RGB,
    ink_soft: RGB,
    planks: int,
    joints_per_plank: int,
    seam_width: int,
    grain_lines: int,
    nail_heads: bool,
    knots_prob: float,
    tone_variance: float,
    cross_hatching: bool,
    seed: int,
    bg_img: Image.Image | None,
) -> Image.Image:
    if bg_img is not None:
        img = bg_img.copy()
    else:
        img = Image.new("RGB", (width, height), wood_base)

    draw = ImageDraw.Draw(img)
    rng = random.Random(seed)
    scale_x = width / 512.0
    scale_y = height / 512.0
    scale = (scale_x + scale_y) * 0.5

    plank_h = height / float(planks)
    sw = max(1, int(round(seam_width * scale)))
    hl_w = max(1, int(round(2 * scale)))
    sh_w = max(1, int(round(3 * scale)))
    gw = max(1, int(round(1.6 * scale)))
    nail_r = max(1, int(round(2.6 * scale)))
    step_x = max(2, int(round(14 * scale_x)))

    for p in range(planks):
        y0 = int(round(p * plank_h))
        y1 = int(round((p + 1) * plank_h))
        ph = max(2, y1 - y0)

        # Compute seamless toroidal butt joint positions along X for this plank row
        if joints_per_plank > 0:
            base_span = width / float(joints_per_plank)
            row_phase = ((p * 0.6180339887) % 1.0) * base_span
            joints = []
            for j in range(joints_per_plank):
                jitter = rng.uniform(-0.18, 0.18) * base_span
                jx = (row_phase + j * base_span + jitter) % width
                joints.append(jx)
            joints.sort()
        else:
            joints = []

        # Build wrapped board intervals [sx0, sx1) across [0, width]
        # Each board segment gets a consistent tone (wrapping across x=0/width)
        if joints:
            seg_tones = [rng.uniform(-1.0, 1.0) * tone_variance for _ in range(len(joints))]
            # Segment 0 wraps from joints[-1]..width and 0..joints[0]
            intervals: List[Tuple[float, float, float]] = []
            intervals.append((0.0, joints[0], seg_tones[0]))
            for idx in range(len(joints) - 1):
                intervals.append((joints[idx], joints[idx + 1], seg_tones[idx + 1]))
            intervals.append((joints[-1], float(width), seg_tones[0]))
        else:
            intervals = [(0.0, float(width), rng.uniform(-1.0, 1.0) * tone_variance)]

        # 1. Fill each board segment + bevels + subtle cross-hatching near seams
        for x0f, x1f, tone in intervals:
            ix0 = int(round(x0f))
            ix1 = int(round(x1f))
            if ix1 <= ix0:
                continue
            if tone >= 0.0:
                bcol = _mix_rgb(wood_base, wood_warm, min(1.0, tone * 0.85))
                if tone > 0.25:
                    bcol = _mix_rgb(bcol, wood_light, min(1.0, (tone - 0.25) * 0.55))
            else:
                bcol = _mix_rgb(wood_base, wood_dark, min(1.0, -tone * 0.85))

            draw.rectangle([ix0, y0, ix1, y1], fill=bcol)

            # Top highlight bevel and bottom shadow bevel
            hl_col = _mix_rgb(bcol, wood_light, 0.55)
            sh_col = _mix_rgb(bcol, wood_dark, 0.65)
            draw.rectangle([ix0, y0, ix1, min(y1, y0 + hl_w + 1)], fill=hl_col)
            draw.rectangle([ix0, max(y0, y1 - sh_w - 1), ix1, y1], fill=sh_col)

        # 2. Flowing periodic wood grain along the plank (wraps seamlessly at x=0 and x=width)
        if grain_lines > 0:
            pad_y = max(2.0, ph * 0.14)
            denom = max(1.0, float(grain_lines - 1))
            for g in range(grain_lines):
                gy = y0 + pad_y + (g * ((ph - 2.0 * pad_y) / denom) if grain_lines > 1 else ph * 0.5)
                cycles = rng.choice([1, 2])
                phase = rng.uniform(0.0, math.tau)
                amp = rng.uniform(1.5, 3.8) * scale_y
                pts: List[Tuple[float, float]] = []
                for x in range(0, width + step_x, step_x):
                    ang = (x / float(width)) * math.tau * cycles + phase
                    wave = math.sin(ang) * amp + math.sin(ang * 2.0 + p) * (amp * 0.3)
                    cy = max(y0 + 2.0, min(y1 - 2.0, gy + wave))
                    pts.append((float(x), cy))
                gcol = _mix_rgb(wood_dark, ink_soft, 0.25) if g % 2 == 0 else _mix_rgb(wood_warm, wood_light, 0.45)
                draw.line(pts, fill=gcol, width=gw, joint="curve")

        # 3. Occasional organic wood knot
        if rng.random() < knots_prob and ph >= 14:
            kx = rng.uniform(width * 0.12, width * 0.88)
            ky = rng.uniform(y0 + ph * 0.28, y1 - ph * 0.28)
            krx = rng.uniform(9.0, 17.0) * scale_x
            kry = min(ph * 0.26, rng.uniform(4.5, 8.5) * scale_y)
            for ring in (1.0, 0.65, 0.35):
                rx = krx * ring
                ry = kry * ring
                col = _scale_rgb(wood_dark, 0.72) if ring < 0.5 else wood_dark
                if ring < 0.5:
                    draw.ellipse([kx - rx, ky - ry, kx + rx, ky + ry], fill=col, outline=ink, width=max(1, int(round(1.5 * scale))))
                else:
                    draw.ellipse([kx - rx, ky - ry, kx + rx, ky + ry], outline=col, width=max(1, int(round(1.2 * scale))))

        # 4. Crevice cross-hatching along lower plank edge
        if cross_hatching and ph >= 16:
            hatch_h = max(4, int(round(min(ph * 0.22, 10 * scale_y))))
            draw_cross_hatching(
                draw,
                (0, max(y0, y1 - hatch_h - sh_w), width, y1),
                color=ink_soft,
                spacing=max(4, int(round(10 * scale_x))),
                length=max(3, int(round(6 * scale))),
                width=1,
            )

        # 5. Butt joints + forged iron pegs / nail heads
        for jx in joints:
            ix = int(round(jx))
            # Dark shadow & highlight flanking joint
            draw.line([(ix + sw, y0 + 1), (ix + sw, y1 - 1)], fill=_mix_rgb(wood_base, wood_light, 0.45), width=max(1, hl_w // 2))
            draw.line([(ix - sw, y0 + 1), (ix - sw, y1 - 1)], fill=wood_dark, width=max(1, hl_w // 2))
            draw_wobbly_line(
                draw,
                (float(ix), float(y0)),
                (float(ix), float(y1)),
                color=ink,
                width=sw,
                segments=max(4, int(ph // 12)),
                jitter=0.9 * scale_x,
                rng=rng,
            )
            if nail_heads and ph >= 14:
                peg_off = max(4, int(round(10 * scale_x)))
                ny_top = y0 + max(4, int(round(ph * 0.26)))
                ny_bot = y1 - max(4, int(round(ph * 0.26)))
                for side in (-peg_off, peg_off):
                    nx = (ix + side) % width
                    for ny in (ny_top, ny_bot):
                        draw.ellipse([nx - nail_r, ny - nail_r, nx + nail_r, ny + nail_r], fill=ink)
                        if nail_r >= 2:
                            draw.point((nx - 1, ny - 1), fill=wood_light)

        # 6. Horizontal wobbly ink plank seam (wraps across x=0/width cleanly)
        draw_wobbly_line(
            draw,
            (0.0, float(y0)),
            (float(width), float(y0)),
            color=ink,
            width=sw,
            segments=max(8, int(width // 24)),
            jitter=0.9 * scale_y,
            rng=rng,
        )

    # Bottom border seam for crisp tile wrap
    draw.line([(0, height - 1), (width, height - 1)], fill=ink, width=max(1, sw // 2))
    return img


def eval_staggered_wood_planks(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Seamlessly tiling hand-inked staggered floorboards / planking with per-plank
    tone variance, flowing periodic wood grain, knots, butt joints, nail pegs,
    and crevice hatching. Supports vertical or horizontal plank orientation.
    """
    wood_base = _arr_to_mean_rgb(inputs.get("wood_base"), (134, 86, 48))
    wood_light = _arr_to_mean_rgb(inputs.get("wood_light"), (198, 144, 84))
    wood_dark = _arr_to_mean_rgb(inputs.get("wood_dark"), (62, 38, 22))
    wood_warm = _arr_to_mean_rgb(inputs.get("wood_warm"), (168, 108, 52))
    ink = _arr_to_mean_rgb(inputs.get("ink"), (22, 16, 18))
    ink_soft = _arr_to_mean_rgb(inputs.get("ink_soft"), (48, 34, 30))

    orientation = str(params.get("orientation", "Vertical"))
    planks = max(2, min(24, int(params.get("planks", 8))))
    joints_per_plank = max(0, min(6, int(params.get("joints_per_plank", 2))))
    seam_width = max(1, min(10, int(params.get("seam_width", 3))))
    grain_lines = max(0, min(12, int(params.get("grain_lines", 5))))
    nail_heads = bool(params.get("nail_heads", True))
    knots_prob = max(0.0, min(1.0, float(params.get("knots_prob", 0.35))))
    tone_variance = max(0.0, min(1.0, float(params.get("tone_variance", 0.42))))
    cross_hatching = bool(params.get("cross_hatching", True))
    seed = int(params.get("seed", 707))

    bg_in = inputs.get("bg")
    bg_pil = array_to_pil(bg_in, width, height) if bg_in is not None else None

    if orientation.lower() == "vertical":
        # Render horizontally on transposed dimensions, then rotate 90 degrees
        bg_rot = bg_pil.transpose(Image.Transpose.ROTATE_270) if bg_pil is not None else None
        rendered = _draw_horizontal_staggered_planks(
            width=height,
            height=width,
            wood_base=wood_base,
            wood_light=wood_light,
            wood_dark=wood_dark,
            wood_warm=wood_warm,
            ink=ink,
            ink_soft=ink_soft,
            planks=planks,
            joints_per_plank=joints_per_plank,
            seam_width=seam_width,
            grain_lines=grain_lines,
            nail_heads=nail_heads,
            knots_prob=knots_prob,
            tone_variance=tone_variance,
            cross_hatching=cross_hatching,
            seed=seed,
            bg_img=bg_rot,
        )
        img = rendered.transpose(Image.Transpose.ROTATE_90)
    else:
        img = _draw_horizontal_staggered_planks(
            width=width,
            height=height,
            wood_base=wood_base,
            wood_light=wood_light,
            wood_dark=wood_dark,
            wood_warm=wood_warm,
            ink=ink,
            ink_soft=ink_soft,
            planks=planks,
            joints_per_plank=joints_per_plank,
            seam_width=seam_width,
            grain_lines=grain_lines,
            nail_heads=nail_heads,
            knots_prob=knots_prob,
            tone_variance=tone_variance,
            cross_hatching=cross_hatching,
            seed=seed,
            bg_img=bg_pil,
        )

    return {"out": pil_to_color_array(img)}


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="StaggeredWoodPlanks",
    category="Stylized",
    header_color=(156, 98, 52),
    inputs=(
        PortDef("bg", "Background", "color"),
        PortDef("wood_base", "Wood Base", "color"),
        PortDef("wood_light", "Wood Light", "color"),
        PortDef("wood_dark", "Wood Dark", "color"),
        PortDef("wood_warm", "Wood Warm", "color"),
        PortDef("ink", "Ink Outline", "color"),
        PortDef("ink_soft", "Ink Soft", "color"),
    ),
    outputs=(PortDef("out", "Out", "color"),),
    params=(
        ParamDef("orientation", "Orientation", "choice", "Vertical", choices=("Vertical", "Horizontal")),
        ParamDef("planks", "Plank Count", "int", 8, 2, 24, 1),
        ParamDef("joints_per_plank", "Joints / Plank", "int", 2, 0, 6, 1),
        ParamDef("seam_width", "Seam Width", "int", 3, 1, 10, 1),
        ParamDef("grain_lines", "Grain Lines", "int", 5, 0, 12, 1),
        ParamDef("nail_heads", "Iron Pegs", "bool", True),
        ParamDef("knots_prob", "Knot Chance", "float", 0.35, 0.0, 1.0, 0.05),
        ParamDef("tone_variance", "Tone Variance", "float", 0.42, 0.0, 1.0, 0.05),
        ParamDef("cross_hatching", "Cross-Hatching", "bool", True),
        ParamDef("seed", "Seed", "int", 707, 1, 9999, 1),
    ),
    evaluator=eval_staggered_wood_planks,
    edition="paid",
)
