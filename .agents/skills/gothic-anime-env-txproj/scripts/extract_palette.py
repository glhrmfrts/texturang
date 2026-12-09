#!/usr/bin/env python3
"""
Extract a cohesive anime hand-drawn gothic dark-fantasy palette from one or more
top-down map and 3D concept images for use in Texturang (.txproj).

Uses only numpy, scipy, Pillow, and Texturang's own palette helpers.

Examples:
    python .agents/skills/gothic-anime-env-txproj/scripts/extract_palette.py ^
        --images ref/Dungeon/003-The-Cellar-Prison.jpg ^
        --name "Cellar Prison" --id pal_cellar_prison ^
        --out-json output/cellar_palette.json ^
        --out-swatch output/cellar_palette_swatch.png
"""

from __future__ import annotations

import argparse
import colorsys
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Ensure Texturang repo root is importable regardless of CWD
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from texturang.model import PaletteColor, ProjectPalette, RGB, rgb_to_hex
from texturang.paid_nodes._common import compute_theme_palette_roles


def _luminance(rgb: RGB) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _hsv(rgb: RGB) -> Tuple[float, float, float]:
    return colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)


def _kmeans_rgb(pixels: np.ndarray, k: int, seed: int = 42, iters: int = 25) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic NumPy k-means++ clustering on (N, 3) float32 RGB in [0, 255]."""
    rng = np.random.default_rng(seed)
    n = pixels.shape[0]
    k = min(k, n)

    # k-means++ initialization
    centers = np.empty((k, 3), dtype=np.float32)
    centers[0] = pixels[rng.integers(0, n)]
    dist_sq = np.sum((pixels - centers[0]) ** 2, axis=1)
    for i in range(1, k):
        total = float(dist_sq.sum())
        if total <= 1e-6:
            centers[i] = pixels[rng.integers(0, n)]
        else:
            probs = dist_sq / total
            centers[i] = pixels[rng.choice(n, p=probs)]
        new_d = np.sum((pixels - centers[i]) ** 2, axis=1)
        dist_sq = np.minimum(dist_sq, new_d)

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


def _color_dist(a: RGB, b: RGB) -> float:
    return float(np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2))


def _clamp_rgb(vals: np.ndarray | Tuple[float, float, float]) -> RGB:
    return (
        max(0, min(255, int(round(float(vals[0]))))),
        max(0, min(255, int(round(float(vals[1]))))),
        max(0, min(255, int(round(float(vals[2]))))),
    )


def _derive_tinted_ink(darkest: RGB) -> RGB:
    """
    Produces a rich gothic colored ink (never pure #000000) biased toward the
    image's shadow hue, sitting cleanly in the dark ink luminance band (18..34).
    """
    ref_ink = (18, 19, 30)
    scaled = (darkest[0] * 0.42, darkest[1] * 0.42, darkest[2] * 0.42)
    ink = (
        ref_ink[0] * 0.45 + scaled[0] * 0.55,
        ref_ink[1] * 0.45 + scaled[1] * 0.55,
        ref_ink[2] * 0.45 + scaled[2] * 0.55,
    )
    return (
        max(12, min(42, int(round(ink[0])))),
        max(12, min(42, int(round(ink[1])))),
        max(14, min(48, int(round(ink[2])))),
    )


def extract_palette_from_images(
    image_paths: List[Path],
    palette_name: str,
    palette_id: str,
    num_accents: int = 2,
    seed: int = 42,
) -> Tuple[ProjectPalette, List[Tuple[str, RGB]]]:
    """
    Samples pixels across all reference images (top-down map + 3D concepts),
    clusters them, and selects a 5-stop architectural value ramp (Ink Shadow ->
    Highlight) plus up to `num_accents` distinct chromatic accent swatches.
    """
    sample_chunks: List[np.ndarray] = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        img.thumbnail((320, 320), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32).reshape(-1, 3)
        # Drop near-pure-black letterbox/border pixels and pure-white watermark pixels
        lum = 0.2126 * arr[:, 0] + 0.7152 * arr[:, 1] + 0.0722 * arr[:, 2]
        valid = (lum > 10.0) & (lum < 248.0)
        if np.any(valid):
            arr = arr[valid]
        sample_chunks.append(arr)

    if not sample_chunks:
        raise ValueError("No valid pixels found in input images.")

    pixels = np.concatenate(sample_chunks, axis=0)
    if pixels.shape[0] > 35000:
        rng = np.random.default_rng(seed)
        idx = rng.choice(pixels.shape[0], size=35000, replace=False)
        pixels = pixels[idx]

    centers, counts = _kmeans_rgb(pixels, k=14, seed=seed)
    total_px = float(counts.sum())

    candidates: List[Tuple[RGB, float, float, float]] = []
    for c, cnt in zip(centers, counts):
        rgb = _clamp_rgb(c)
        _, sat, _ = _hsv(rgb)
        candidates.append((rgb, _luminance(rgb), sat, float(cnt) / total_px))

    # Architectural body clusters: ignore ultra-tiny noise clusters (<1.5%)
    body = [c for c in candidates if c[3] >= 0.015]
    if len(body) < 5:
        body = candidates

    body_sorted = sorted(body, key=lambda x: x[1])
    # Pick 5 evenly spaced luminance tiers across the environment's tonal range
    indices = np.linspace(0, len(body_sorted) - 1, 5).round().astype(int)
    ramp_rgbs = [body_sorted[i][0] for i in indices]

    ink_rgb = _derive_tinted_ink(ramp_rgbs[0])

    # Select distinct chromatic accents (e.g., moss, torch amber, arcane blue, crimson rug)
    accent_pool = sorted(
        candidates,
        key=lambda x: x[2] * (0.45 + 0.55 * min(1.0, x[1] / 140.0)) * (1.0 if x[3] >= 0.004 else 0.2),
        reverse=True,
    )
    selected_accents: List[RGB] = []
    for rgb, lum, sat, _ in accent_pool:
        if len(selected_accents) >= num_accents:
            break
        if sat < 0.22 or lum < 30.0:
            continue
        if all(_color_dist(rgb, r) > 42.0 for r in ramp_rgbs + selected_accents):
            selected_accents.append(rgb)

    swatches: List[PaletteColor] = [
        PaletteColor(name="Gothic Ink", color=ink_rgb),
        PaletteColor(name="Deep Shadow", color=ramp_rgbs[0]),
        PaletteColor(name="Dark Midtone", color=ramp_rgbs[1]),
        PaletteColor(name="Base Midtone", color=ramp_rgbs[2]),
        PaletteColor(name="Bevel Light", color=ramp_rgbs[3]),
        PaletteColor(name="Highlight Trim", color=ramp_rgbs[4]),
    ]
    for idx, acc in enumerate(selected_accents, 1):
        swatches.append(PaletteColor(name=f"Accent {idx}", color=acc))

    palette = ProjectPalette(id=palette_id, name=palette_name, colors=swatches)

    # Preview ThemePalette architectural roles computed from the 5-color core ramp
    theme_roles = compute_theme_palette_roles([c.color for c in swatches[1:6]], role_blend=1.0)
    role_preview = [
        ("ink", theme_roles["ink"]),
        ("stone_shadow", theme_roles["stone_shadow"]),
        ("stone_base", theme_roles["stone_base"]),
        ("stone_light", theme_roles["stone_light"]),
        ("stone_inlay", theme_roles["stone_inlay"]),
        ("wood_dark", theme_roles["wood_dark"]),
        ("wood_base", theme_roles["wood_base"]),
        ("wood_light", theme_roles["wood_light"]),
        ("iron_base", theme_roles["iron_base"]),
        ("brass_base", theme_roles["brass_base"]),
    ]
    return palette, role_preview


def save_swatch_preview(
    palette: ProjectPalette,
    role_preview: List[Tuple[str, RGB]],
    out_path: Path,
) -> None:
    cols = max(len(palette.colors), len(role_preview))
    sw = 118
    sh = 76
    pad = 16
    w = pad * 2 + cols * sw
    h = 260
    img = Image.new("RGB", (w, h), (22, 23, 30))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    draw.text((pad, 10), f"Extracted Palette: {palette.name} ({palette.id})", fill=(235, 235, 240), font=font)
    for idx, c in enumerate(palette.colors):
        x0 = pad + idx * sw
        y0 = 32
        draw.rectangle([x0, y0, x0 + sw - 10, y0 + sh], fill=c.color, outline=(210, 210, 220), width=1)
        draw.text((x0 + 2, y0 + sh + 4), c.name[:16], fill=(225, 225, 230), font=font)
        draw.text((x0 + 2, y0 + sh + 16), f"#{c.hex_value}", fill=(165, 170, 185), font=font)

    draw.text((pad, 138), "Derived ThemePalette Architectural Roles:", fill=(210, 215, 230), font=font)
    for idx, (rname, rcol) in enumerate(role_preview):
        x0 = pad + idx * sw
        y0 = 158
        draw.rectangle([x0, y0, x0 + sw - 10, y0 + 56], fill=rcol, outline=(140, 145, 160), width=1)
        draw.text((x0 + 2, y0 + 60), rname[:16], fill=(205, 210, 220), font=font)
        draw.text((x0 + 2, y0 + 72), f"#{rgb_to_hex(rcol)}", fill=(150, 155, 170), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract a gothic dark-fantasy palette from reference images.")
    parser.add_argument("--images", nargs="+", required=True, help="One or more reference image paths (map + 3D concepts).")
    parser.add_argument("--name", type=str, default="Environment Primary", help="Display name for the extracted palette.")
    parser.add_argument("--id", type=str, default="pal_env_primary", help="Palette ID for Texturang.")
    parser.add_argument("--accents", type=int, default=2, help="Number of chromatic accent swatches to extract (default: 2).")
    parser.add_argument("--out-json", type=str, default=None, help="Optional path to save ProjectPalette JSON.")
    parser.add_argument("--out-ref-json", type=str, default=None, help="Optional path to save ref/palette_*.json mapping.")
    parser.add_argument("--out-swatch", type=str, default=None, help="Optional path to save a visual palette swatch PNG.")
    args = parser.parse_args()

    paths = [Path(p) for p in args.images]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        print(f"[ERROR] Missing image file(s): {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)

    palette, role_preview = extract_palette_from_images(
        paths,
        palette_name=args.name,
        palette_id=args.id,
        num_accents=max(0, args.accents),
    )

    print(json.dumps(palette.to_dict(), indent=2))

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(palette.to_dict(), indent=2), encoding="utf-8")
        print(f"[OK] Saved ProjectPalette JSON -> {p}")

    if args.out_ref_json:
        palette.export_to_ref_file(args.out_ref_json)
        print(f"[OK] Saved ref palette JSON -> {args.out_ref_json}")

    if args.out_swatch:
        save_swatch_preview(palette, role_preview, Path(args.out_swatch))
        print(f"[OK] Saved palette swatch PNG -> {args.out_swatch}")


if __name__ == "__main__":
    main()
