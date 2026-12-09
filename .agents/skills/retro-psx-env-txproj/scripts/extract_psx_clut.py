#!/usr/bin/env python3
"""
Extract an authentic PlayStation 1 (PSX) 16-color RGB555 CLUT palette from one
or more top-down map and 3D concept images for use in Texturang (.txproj).

Every extracted swatch is snapped to 5-bit RGB555 hardware steps (multiples of 8
from 0 to 248) so it works natively with Quantize(mode="Project Palette", dither=...).

Examples:
    python .agents/skills/retro-psx-env-txproj/scripts/extract_psx_clut.py ^
        --images ref/Hospital/HospitalTopDown2F.jpeg ref/Hospital/Hospital3DConcepts.jpeg ^
        --name "Hospital PSX CLUT" --id pal_hospital_psx_clut ^
        --colors 16 --out-json output/psx_clut.json --out-swatch output/psx_clut.png
"""

from __future__ import annotations

import argparse
import colorsys
import json
import sys
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from texturang.model import PaletteColor, ProjectPalette, RGB, rgb_to_hex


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


def snap_rgb555(rgb: Tuple[float, float, float]) -> RGB:
    """Snaps an RGB triplet to authentic PS1 5-bit-per-channel RGB555 steps (0..248)."""
    return (
        max(0, min(248, int(round(float(rgb[0]) / 8.0)) * 8)),
        max(0, min(248, int(round(float(rgb[1]) / 8.0)) * 8)),
        max(0, min(248, int(round(float(rgb[2]) / 8.0)) * 8)),
    )


def _luminance(rgb: RGB) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _hsv(rgb: RGB) -> Tuple[float, float, float]:
    return colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)


def _dist(a: RGB, b: RGB) -> float:
    return float(np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2))


def _kmeans_rgb(pixels: np.ndarray, k: int, seed: int = 42, iters: int = 28) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = pixels.shape[0]
    k = min(k, n)

    centers = np.empty((k, 3), dtype=np.float32)
    centers[0] = pixels[rng.integers(0, n)]
    dist_sq = np.sum((pixels - centers[0]) ** 2, axis=1)
    for i in range(1, k):
        total = float(dist_sq.sum())
        if total <= 1e-6:
            centers[i] = pixels[rng.integers(0, n)]
        else:
            centers[i] = pixels[rng.choice(n, p=dist_sq / total)]
        dist_sq = np.minimum(dist_sq, np.sum((pixels - centers[i]) ** 2, axis=1))

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        dists = np.sum((pixels[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                centers[j] = pixels[mask].mean(axis=0)

    counts = np.bincount(labels, minlength=k)
    return centers, counts


def extract_psx_clut(
    image_paths: List[Path],
    palette_name: str,
    palette_id: str,
    total_colors: int = 16,
    accent_slots: int = 4,
    seed: int = 42,
) -> ProjectPalette:
    """
    Extracts an RGB555-snapped PS1 CLUT palette combining a dark-to-light
    architectural value ramp with key survival-horror chromatic accents.
    """
    total_colors = max(6, min(32, int(total_colors)))
    accent_slots = max(1, min(total_colors - 5, int(accent_slots)))

    chunks: List[np.ndarray] = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        img.thumbnail((320, 320), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32).reshape(-1, 3)
        lum = 0.2126 * arr[:, 0] + 0.7152 * arr[:, 1] + 0.0722 * arr[:, 2]
        valid = (lum > 8.0) & (lum < 248.0)
        if np.any(valid):
            arr = arr[valid]
        chunks.append(arr)

    if not chunks:
        raise ValueError("No valid pixels found in input images.")

    pixels = np.concatenate(chunks, axis=0)
    if pixels.shape[0] > 40000:
        rng = np.random.default_rng(seed)
        pixels = pixels[rng.choice(pixels.shape[0], size=40000, replace=False)]

    k_clusters = max(24, total_colors * 2)
    centers, counts = _kmeans_rgb(pixels, k=k_clusters, seed=seed)
    total_px = float(counts.sum())

    candidates: List[Tuple[RGB, float, float, float]] = []
    seen_raw: Set[RGB] = set()
    for c, cnt in zip(centers, counts):
        rgb = snap_rgb555((c[0], c[1], c[2]))
        if rgb in seen_raw:
            continue
        seen_raw.add(rgb)
        _, sat, _ = _hsv(rgb)
        candidates.append((rgb, _luminance(rgb), sat, float(cnt) / total_px))

    # 1. Always start with a murky PS1 void/crevice shadow anchored to the image's shadow hue
    by_lum = sorted(candidates, key=lambda x: x[1])
    darkest_src = by_lum[0][0]
    void_shadow = snap_rgb555((max(8, darkest_src[0] * 0.6), max(8, darkest_src[1] * 0.6), max(12, darkest_src[2] * 0.65)))

    body_needed = total_colors - accent_slots - 1
    body_pool = [c for c in by_lum if c[3] >= 0.008 and _dist(c[0], void_shadow) >= 14.0]
    if len(body_pool) < body_needed:
        body_pool = [c for c in by_lum if _dist(c[0], void_shadow) >= 12.0]

    ramp_colors: List[RGB] = [void_shadow]
    if body_pool:
        idxs = np.linspace(0, len(body_pool) - 1, body_needed).round().astype(int)
        for idx in idxs:
            cand = body_pool[int(idx)][0]
            if cand not in ramp_colors:
                ramp_colors.append(cand)

    # 2. Pick top distinct chromatic accents (rust, dried blood, moss, caution, arcane/CRT glow)
    accent_pool = sorted(
        candidates,
        key=lambda x: x[2] * (0.4 + 0.6 * min(1.0, x[1] / 145.0)) * (1.0 if x[3] >= 0.002 else 0.25),
        reverse=True,
    )
    accents: List[RGB] = []
    for rgb, lum, sat, _ in accent_pool:
        if len(accents) >= accent_slots:
            break
        if sat < 0.18 or lum < 24.0:
            continue
        if all(_dist(rgb, existing) >= 34.0 for existing in ramp_colors + accents):
            accents.append(rgb)

    # Backfill if deduplication left fewer than total_colors
    for rgb, _, _, _ in sorted(candidates, key=lambda x: x[3], reverse=True):
        if len(ramp_colors) + len(accents) >= total_colors:
            break
        if all(_dist(rgb, existing) >= 18.0 for existing in ramp_colors + accents):
            ramp_colors.append(rgb)

    ramp_colors = sorted(ramp_colors, key=_luminance)
    swatches: List[PaletteColor] = []
    for idx, col in enumerate(ramp_colors):
        if idx == 0:
            name = "CLUT Void Shadow"
        elif idx == len(ramp_colors) - 1:
            name = "CLUT Highlight"
        else:
            name = f"CLUT Tone {idx:02d}"
        swatches.append(PaletteColor(name=name, color=col))

    for idx, col in enumerate(accents, 1):
        swatches.append(PaletteColor(name=f"CLUT Accent {idx:02d}", color=col))

    return ProjectPalette(id=palette_id, name=palette_name, colors=swatches)


def save_clut_swatch_preview(palette: ProjectPalette, out_path: Path) -> None:
    cols = min(8, len(palette.colors))
    rows = (len(palette.colors) + cols - 1) // cols
    sw = 116
    sh = 64
    pad = 16
    dither_bar_h = 56
    w = pad * 2 + cols * sw
    h = 46 + rows * (sh + 34) + dither_bar_h + 36

    img = Image.new("RGB", (w, h), (16, 16, 24))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    draw.text(
        (pad, 12),
        f"PSX RGB555 CLUT: {palette.name} ({len(palette.colors)} colors | id={palette.id})",
        fill=(232, 232, 240),
        font=font,
    )

    for idx, c in enumerate(palette.colors):
        r = idx // cols
        col_i = idx % cols
        x0 = pad + col_i * sw
        y0 = 40 + r * (sh + 34)
        draw.rectangle([x0, y0, x0 + sw - 10, y0 + sh], fill=c.color, outline=(200, 204, 216), width=1)
        draw.text((x0 + 2, y0 + sh + 4), c.name[:16], fill=(224, 224, 232), font=font)
        draw.text((x0 + 2, y0 + sh + 16), f"#{c.hex_value}", fill=(152, 160, 176), font=font)

    # Render a simulated 4x4 Bayer dithered gradient strip mapped through this CLUT (nearest-neighbor 2x)
    bar_y = 44 + rows * (sh + 34)
    draw.text((pad, bar_y), "Simulated 4x4 Bayer Dither Ramp (CLUT Preview, 2x Nearest):", fill=(196, 204, 218), font=font)
    bar_w_px = max(64, (w - pad * 2) // 2)
    bar_h_px = 20
    ramp_src = np.linspace(0.05, 0.92, bar_w_px, dtype=np.float32)[None, :, None]
    grad = np.broadcast_to(ramp_src, (bar_h_px, bar_w_px, 3)).copy()
    yy, xx = np.mgrid[0:bar_h_px, 0:bar_w_px]
    bayer = _BAYER_4X4[yy % 4, xx % 4] * 0.14
    work = np.clip(grad + bayer[:, :, None], 0.0, 1.0)
    pal_arr = np.array([c.color for c in palette.colors], dtype=np.float32) / 255.0
    diff = work[:, :, None, :] - pal_arr[None, None, :, :]
    nearest = np.argmin(np.sum(diff * diff, axis=-1), axis=-1)
    dithered = (pal_arr[nearest] * 255.0).astype(np.uint8)
    d_img = Image.fromarray(dithered, mode="RGB").resize((bar_w_px * 2, bar_h_px * 2), Image.Resampling.NEAREST)
    img.paste(d_img, (pad, bar_y + 18))
    draw.rectangle([pad, bar_y + 18, pad + d_img.width, bar_y + 18 + d_img.height], outline=(168, 176, 192), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract a PS1 RGB555 CLUT palette from reference images.")
    parser.add_argument("--images", nargs="+", required=True, help="One or more reference image paths (map + 3D concepts).")
    parser.add_argument("--name", type=str, default="Environment PSX CLUT", help="Display name for the CLUT palette.")
    parser.add_argument("--id", type=str, default="pal_env_psx_clut", help="Palette ID for Texturang.")
    parser.add_argument("--colors", type=int, default=16, help="Total CLUT colors (default: 16 for authentic 4-bit PS1 CLUT).")
    parser.add_argument("--accents", type=int, default=4, help="Chromatic accent slots reserved inside CLUT (default: 4).")
    parser.add_argument("--out-json", type=str, default=None, help="Optional path to save ProjectPalette JSON.")
    parser.add_argument("--out-ref-json", type=str, default=None, help="Optional path to save ref/palette_*.json mapping.")
    parser.add_argument("--out-swatch", type=str, default=None, help="Optional path to save a visual CLUT + Bayer preview PNG.")
    args = parser.parse_args()

    paths = [Path(p) for p in args.images]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        print(f"[ERROR] Missing image file(s): {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)

    palette = extract_psx_clut(
        paths,
        palette_name=args.name,
        palette_id=args.id,
        total_colors=args.colors,
        accent_slots=args.accents,
    )

    print(json.dumps(palette.to_dict(), indent=2))

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(palette.to_dict(), indent=2), encoding="utf-8")
        print(f"[OK] Saved PSX CLUT ProjectPalette JSON -> {p}")

    if args.out_ref_json:
        palette.export_to_ref_file(args.out_ref_json)
        print(f"[OK] Saved ref palette JSON -> {args.out_ref_json}")

    if args.out_swatch:
        save_clut_swatch_preview(palette, Path(args.out_swatch))
        print(f"[OK] Saved PSX CLUT swatch PNG -> {args.out_swatch}")


if __name__ == "__main__":
    main()
