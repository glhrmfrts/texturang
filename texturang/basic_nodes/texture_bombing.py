from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter

from texturang.model import ParamDef, PortDef
from texturang.nodes import (
    NodeTypeSpec,
    ensure_color,
    ensure_height,
    periodic_fbm,
    periodic_worley,
)


def make_hann_envelope_1d(length: int, feather: int) -> np.ndarray:
    """Creates a 1D smooth Hann window with specified feather margin."""
    feather = min(feather, length // 2)
    if feather <= 0:
        return np.ones(length, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, feather, dtype=np.float32)))
    env = np.ones(length, dtype=np.float32)
    env[:feather] = ramp
    env[-feather:] = ramp[::-1]
    return env


def get_wrapped_slices(
    start: int, length: int, canvas_dim: int
) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """
    Computes toroidal wrapping slices along one dimension.
    Returns a list of ((canvas_start, canvas_end), (patch_start, patch_end)).
    """
    start = start % canvas_dim
    end = start + length
    if end <= canvas_dim:
        return [((start, end), (0, length))]
    else:
        part1_len = canvas_dim - start
        part2_len = min(length - part1_len, canvas_dim)
        return [
            ((start, canvas_dim), (0, part1_len)),
            ((0, part2_len), (part1_len, part1_len + part2_len)),
        ]


def get_clamped_slices(
    start: int, length: int, canvas_dim: int
) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """
    Computes clamped slices along one dimension when not wrapping.
    Returns a list of ((canvas_start, canvas_end), (patch_start, patch_end)).
    """
    c0 = max(0, start)
    c1 = min(canvas_dim, start + length)
    if c1 <= c0:
        return []
    p0 = c0 - start
    p1 = p0 + (c1 - c0)
    return [((c0, c1), (p0, p1))]


def eval_texture_bombing(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Texture Bombing / Stochastic Grain Splatting Node.
    Samples multiple rectangular patches from the source texture(s), applies
    randomized transformations (rotation, scale, position jitter, soft edge envelope),
    and blends them across the canvas using height-blending or alpha-over with seamless
    toroidal wrapping.
    """
    seed_val = int(params.get("seed", 42))
    rng = np.random.default_rng(seed_val)

    # 1. Resolve Primary Source A
    src_in = inputs.get("in")
    height_in = inputs.get("height_in")

    if src_in is None:
        # Generate an organic procedural earth/stone texture as self-contained default
        fbm = periodic_fbm(width, height, base_freq=4, octaves=4, seed=seed_val)
        worley, _, _, _ = periodic_worley(width, height, cells_x=6, cells_y=6, jitter=0.8, seed=seed_val + 7)
        r = np.clip(0.45 * fbm + 0.35 * worley + 0.10, 0.0, 1.0)
        g = np.clip(0.38 * fbm + 0.30 * worley + 0.08, 0.0, 1.0)
        b = np.clip(0.28 * fbm + 0.22 * worley + 0.06, 0.0, 1.0)
        src_a_c = np.stack([r, g, b], axis=-1).astype(np.float32)
        src_a_h = np.clip(0.6 * fbm + 0.4 * worley, 0.0, 1.0).astype(np.float32)
    else:
        if src_in.ndim == 2:
            src_a_c = ensure_color(src_in, src_in.shape[1], src_in.shape[0])
            src_a_h = src_in.astype(np.float32)
        else:
            src_a_c = src_in[:, :, :3].astype(np.float32)
            src_a_h = ensure_height(src_a_c, src_in.shape[1], src_in.shape[0])

    if height_in is not None:
        src_a_h = ensure_height(height_in, src_a_c.shape[1], src_a_c.shape[0])

    # 2. Resolve Secondary Source B (if connected)
    src_b_in = inputs.get("in_b")
    has_b = False
    src_b_c: np.ndarray | None = None
    src_b_h: np.ndarray | None = None

    if src_b_in is not None:
        has_b = True
        if src_b_in.ndim == 2:
            src_b_c = ensure_color(src_b_in, src_b_in.shape[1], src_b_in.shape[0])
            src_b_h = src_b_in.astype(np.float32)
        else:
            src_b_c = src_b_in[:, :, :3].astype(np.float32)
            src_b_h = ensure_height(src_b_c, src_b_in.shape[1], src_b_in.shape[0])

    # 3. Parameters
    cells = max(1, min(64, int(params.get("cells", 8))))
    grain_size = max(0.02, min(1.0, float(params.get("grain_size", 0.25))))
    grain_aspect = max(0.1, min(10.0, float(params.get("grain_aspect", 1.0))))
    jitter = max(0.0, min(1.0, float(params.get("jitter", 0.75))))
    rotation_range = float(params.get("rotation_range", 180.0))
    scale_jitter = max(0.0, min(0.9, float(params.get("scale_jitter", 0.3))))
    edge_feather = max(0.01, min(0.5, float(params.get("edge_feather", 0.35))))
    blend_mode = str(params.get("blend_mode", "Height Blend"))
    blend_softness = max(0.001, float(params.get("blend_softness", 0.1)))
    background_mode = str(params.get("background_mode", "Source Texture"))
    source_mix = max(0.0, min(1.0, float(params.get("source_mix", 0.5))))
    tileable = bool(params.get("tileable", True))

    # 4. Optional Density Mask and Direction / Flow Map
    density_mask = inputs.get("density_mask")
    d_map = ensure_height(density_mask, width, height) if density_mask is not None else None

    direction = inputs.get("direction")
    dir_map = ensure_height(direction, width, height) if direction is not None else None

    # 5. Initialize Output Canvas and Coverage
    if background_mode == "Source Texture":
        if src_a_c.shape[:2] != (height, width):
            pil_c = Image.fromarray(
                np.clip(src_a_c * 255.0, 0, 255).astype(np.uint8), mode="RGB"
            ).resize((width, height), Image.Resampling.BILINEAR)
            canvas_c = np.asarray(pil_c, dtype=np.float32) / 255.0
            canvas_h = ensure_height(canvas_c, width, height)
        else:
            canvas_c = src_a_c.copy()
            canvas_h = src_a_h.copy()
        canvas_cov = np.ones((height, width), dtype=np.float32)

    elif background_mode == "Blurred Source":
        pil_c = Image.fromarray(
            np.clip(src_a_c * 255.0, 0, 255).astype(np.uint8), mode="RGB"
        )
        if pil_c.size != (width, height):
            pil_c = pil_c.resize((width, height), Image.Resampling.BILINEAR)
        blurred = pil_c.filter(ImageFilter.GaussianBlur(radius=max(2.0, width * 0.02)))
        canvas_c = np.asarray(blurred, dtype=np.float32) / 255.0
        canvas_h = ensure_height(canvas_c, width, height)
        canvas_cov = np.ones((height, width), dtype=np.float32)

    elif background_mode == "Solid Color":
        mean_rgb = src_a_c.mean(axis=(0, 1))
        canvas_c = np.full((height, width, 3), mean_rgb, dtype=np.float32)
        canvas_h = np.full((height, width), float(src_a_h.mean()), dtype=np.float32)
        canvas_cov = np.zeros((height, width), dtype=np.float32)

    else:  # "Transparent Black"
        canvas_c = np.zeros((height, width, 3), dtype=np.float32)
        canvas_h = np.zeros((height, width), dtype=np.float32)
        canvas_cov = np.zeros((height, width), dtype=np.float32)

    # 6. Scatter Grains across Cellular Grid
    cell_w = width / float(cells)
    cell_h = height / float(cells)

    for i in range(cells):
        row_offset = (0.5 * cell_w) if (i % 2 == 1 and tileable) else 0.0
        for j in range(cells):
            cx = (j + 0.5) * cell_w + row_offset
            cy = (i + 0.5) * cell_h
            if tileable and cx >= width:
                cx -= width

            dx = rng.uniform(-0.5, 0.5) * cell_w * jitter
            dy = rng.uniform(-0.5, 0.5) * cell_h * jitter
            pos_x = int(round(cx + dx))
            pos_y = int(round(cy + dy))

            sample_x = (pos_x % width) if tileable else max(0, min(width - 1, pos_x))
            sample_y = (pos_y % height) if tileable else max(0, min(height - 1, pos_y))

            # Density gate
            if d_map is not None:
                prob = float(d_map[sample_y, sample_x])
                if rng.random() > prob:
                    continue

            # Select source (A or B)
            use_b = has_b and (rng.random() < source_mix)
            cur_src_c = src_b_c if (use_b and src_b_c is not None) else src_a_c
            cur_src_h = src_b_h if (use_b and src_b_h is not None) else src_a_h
            src_h_dim, src_w_dim = cur_src_c.shape[:2]

            # Grain dimensions
            scale_factor = max(0.1, 1.0 + rng.uniform(-scale_jitter, scale_jitter))
            gw = max(
                8,
                min(
                    width,
                    int(round(width * grain_size * math.sqrt(grain_aspect) * scale_factor)),
                ),
            )
            gh = max(
                8,
                min(
                    height,
                    int(round(height * grain_size / math.sqrt(grain_aspect) * scale_factor)),
                ),
            )

            # Sample rectangular patch from source (with toroidal wrap sampling)
            xs = rng.integers(0, src_w_dim)
            ys = rng.integers(0, src_h_dim)
            idx_x = (xs + np.arange(gw)) % src_w_dim
            idx_y = (ys + np.arange(gh)) % src_h_dim
            patch_c = cur_src_c[idx_y[:, None], idx_x[None, :]]
            patch_h = cur_src_h[idx_y[:, None], idx_x[None, :]]

            # 2D Hann envelope
            fx = max(2, int(round(gw * edge_feather)))
            fy = max(2, int(round(gh * edge_feather)))
            env_x = make_hann_envelope_1d(gw, fx)
            env_y = make_hann_envelope_1d(gh, fy)
            env_2d = env_y[:, None] * env_x[None, :]

            # Rotation
            rand_rot = rng.uniform(-rotation_range, rotation_range)
            if dir_map is not None:
                dir_angle = float(dir_map[sample_y, sample_x]) * 360.0
                total_angle = (dir_angle + rand_rot) % 360.0
            else:
                total_angle = rand_rot % 360.0

            if abs(total_angle) > 0.5:
                # Rotate Color & Alpha via Pillow
                u8_c = np.clip(patch_c * 255.0, 0, 255).astype(np.uint8)
                u8_a = np.clip(env_2d * 255.0, 0, 255).astype(np.uint8)
                rgba_u8 = np.dstack([u8_c, u8_a])
                rot_rgba_pil = Image.fromarray(rgba_u8, mode="RGBA").rotate(
                    total_angle, resample=Image.Resampling.BILINEAR, expand=True
                )
                rot_rgba = np.asarray(rot_rgba_pil, dtype=np.float32) / 255.0
                p_c = rot_rgba[:, :, :3]
                p_a = rot_rgba[:, :, 3]

                # Rotate Height via Pillow
                u8_h = np.clip(patch_h * 255.0, 0, 255).astype(np.uint8)
                rot_h_pil = Image.fromarray(u8_h, mode="L").rotate(
                    total_angle, resample=Image.Resampling.BILINEAR, expand=True
                )
                p_h = np.asarray(rot_h_pil, dtype=np.float32) / 255.0
            else:
                p_c = patch_c
                p_h = patch_h
                p_a = env_2d

            # Blit onto Canvas
            p_h_dim, p_w_dim = p_c.shape[:2]
            y0 = pos_y - p_h_dim // 2
            x0 = pos_x - p_w_dim // 2

            if tileable:
                y_slices = get_wrapped_slices(y0, p_h_dim, height)
                x_slices = get_wrapped_slices(x0, p_w_dim, width)
            else:
                y_slices = get_clamped_slices(y0, p_h_dim, height)
                x_slices = get_clamped_slices(x0, p_w_dim, width)

            for (cy0, cy1), (py0, py1) in y_slices:
                for (cx0, cx1), (px0, px1) in x_slices:
                    sub_c = p_c[py0:py1, px0:px1]
                    sub_h = p_h[py0:py1, px0:px1]
                    sub_a = p_a[py0:py1, px0:px1]

                    c_c = canvas_c[cy0:cy1, cx0:cx1]
                    c_h = canvas_h[cy0:cy1, cx0:cx1]
                    c_cov = canvas_cov[cy0:cy1, cx0:cx1]

                    if blend_mode == "Height Blend":
                        dh = sub_h - c_h
                        w_h = np.clip((dh + blend_softness) / (2.0 * blend_softness), 0.0, 1.0)
                        w = np.where(c_cov > 0.0, w_h * sub_a, sub_a)
                        canvas_c[cy0:cy1, cx0:cx1] = (
                            c_c * (1.0 - w[:, :, None]) + sub_c * w[:, :, None]
                        )
                        canvas_h[cy0:cy1, cx0:cx1] = c_h * (1.0 - w) + sub_h * w
                        canvas_cov[cy0:cy1, cx0:cx1] = np.clip(
                            c_cov + sub_a * (1.0 - c_cov), 0.0, 1.0
                        )

                    elif blend_mode == "Alpha Over":
                        w = sub_a
                        canvas_c[cy0:cy1, cx0:cx1] = (
                            c_c * (1.0 - w[:, :, None]) + sub_c * w[:, :, None]
                        )
                        canvas_h[cy0:cy1, cx0:cx1] = c_h * (1.0 - w) + sub_h * w
                        canvas_cov[cy0:cy1, cx0:cx1] = np.clip(
                            c_cov + sub_a * (1.0 - c_cov), 0.0, 1.0
                        )

                    elif blend_mode == "Max":
                        canvas_c[cy0:cy1, cx0:cx1] = np.maximum(
                            c_c, sub_c * sub_a[:, :, None]
                        )
                        canvas_h[cy0:cy1, cx0:cx1] = np.maximum(c_h, sub_h * sub_a)
                        canvas_cov[cy0:cy1, cx0:cx1] = np.maximum(c_cov, sub_a)

                    elif blend_mode == "Min":
                        sub_c_eff = sub_c * sub_a[:, :, None] + c_c * (1.0 - sub_a[:, :, None])
                        sub_h_eff = sub_h * sub_a + c_h * (1.0 - sub_a)
                        canvas_c[cy0:cy1, cx0:cx1] = np.where(
                            c_cov[:, :, None] > 0.0,
                            np.minimum(c_c, sub_c_eff),
                            sub_c * sub_a[:, :, None],
                        )
                        canvas_h[cy0:cy1, cx0:cx1] = np.where(
                            c_cov > 0.0,
                            np.minimum(c_h, sub_h_eff),
                            sub_h * sub_a,
                        )
                        canvas_cov[cy0:cy1, cx0:cx1] = np.maximum(c_cov, sub_a)

    return {
        "out": np.clip(canvas_c, 0.0, 1.0).astype(np.float32),
        "height": np.clip(canvas_h, 0.0, 1.0).astype(np.float32),
        "mask": np.clip(canvas_cov, 0.0, 1.0).astype(np.float32),
    }


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="TextureBombing",
    category="Modifier",
    header_color=(158, 106, 52),
    inputs=(
        PortDef("in", "Input", "color"),
        PortDef("in_b", "Input B", "color"),
        PortDef("height_in", "Height / Depth", "height"),
        PortDef("density_mask", "Density Mask", "height"),
        PortDef("direction", "Direction / Flow", "height"),
    ),
    outputs=(
        PortDef("out", "Out", "color"),
        PortDef("height", "Height", "height"),
        PortDef("mask", "Coverage Mask", "height"),
    ),
    params=(
        ParamDef("cells", "Grid Cells", "int", 8, 2, 32, 1),
        ParamDef("grain_size", "Grain Size", "float", 0.25, 0.05, 1.0, 0.01),
        ParamDef("grain_aspect", "Grain Aspect", "float", 1.0, 0.2, 5.0, 0.05),
        ParamDef("jitter", "Position Jitter", "float", 0.75, 0.0, 1.0, 0.05),
        ParamDef("rotation_range", "Random Rotation", "float", 180.0, 0.0, 180.0, 5.0),
        ParamDef("scale_jitter", "Scale Variance", "float", 0.3, 0.0, 0.8, 0.05),
        ParamDef("edge_feather", "Edge Feather", "float", 0.35, 0.01, 0.5, 0.01),
        ParamDef(
            "blend_mode",
            "Blend Mode",
            "choice",
            "Height Blend",
            choices=("Height Blend", "Alpha Over", "Max", "Min"),
        ),
        ParamDef("blend_softness", "Blend Softness", "float", 0.1, 0.01, 0.5, 0.01),
        ParamDef(
            "background_mode",
            "Background",
            "choice",
            "Source Texture",
            choices=(
                "Source Texture",
                "Blurred Source",
                "Transparent Black",
                "Solid Color",
            ),
        ),
        ParamDef("source_mix", "Source B Mix", "float", 0.5, 0.0, 1.0, 0.05),
        ParamDef("tileable", "Seamless Tiling", "bool", True),
        ParamDef("seed", "Seed", "int", 42, 1, 9999, 1),
    ),
    evaluator=eval_texture_bombing,
    edition="basic",
)
