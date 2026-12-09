#!/usr/bin/env python3
"""
Headlessly render all native-resolution Retro PSX textures from a Texturang
(.txproj) project and build a crisp NEAREST-NEIGHBOR upscaled contact sheet PNG
showing the active CLUT swatch bar, native resolution, and unique color count
for every texture.

Examples:
    python .agents/skills/retro-psx-env-txproj/scripts/render_psx_contact_sheet.py ^
        --project projects/MyEnvPSX.txproj ^
        --output-dir exports ^
        --sheet-out exports/MyEnvPSX/MyEnvPSX_ContactSheet.png
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from texturang.model import Project, TextureGraph
from texturang.nodes import evaluate_graph, load_node_modules


def _nearest_fit(img: Image.Image, max_size: int) -> Image.Image:
    """Scales a low-res PSX image up or down using crisp NEAREST-NEIGHBOR resampling."""
    w, h = img.size
    scale = max_size / float(max(w, h))
    if scale >= 1.0:
        # Prefer exact integer magnification (2x, 3x, 4x) when possible so pixels stay 100% uniform
        int_scale = max(1, int(math.floor(scale)))
        nw, nh = w * int_scale, h * int_scale
    else:
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
    return img.resize((nw, nh), Image.Resampling.NEAREST)


def render_psx_and_build_sheet(
    project_path: Path,
    output_dir: Optional[Path] = None,
    sheet_out: Optional[Path] = None,
    folder_filter: Optional[str] = None,
    columns: int = 4,
    thumb_size: int = 256,
) -> Path:
    load_node_modules(include_paid=True)
    project = Project.load_from_file(project_path)

    targets: List[TextureGraph] = [t for t in project.textures if not t.is_subgraph]
    if folder_filter:
        norm = folder_filter.replace("\\", "/").strip("/")
        targets = [
            t for t in targets
            if t.folder == norm or t.folder.startswith(norm + "/")
        ]

    if not targets:
        raise ValueError("No matching top-level textures found to render.")

    palettes_raw = [p.to_dict() for p in project.palettes]
    subgraphs_raw = [s.to_dict() for s in project.textures if s.is_subgraph]

    rendered: List[Tuple[TextureGraph, Image.Image, int, int, int]] = []
    for idx, tex in enumerate(targets, 1):
        gdict = tex.to_dict()
        gdict["palettes"] = palettes_raw
        gdict["subgraphs"] = subgraphs_raw

        rgb_bytes, w, h, _, _ = evaluate_graph(gdict, preview_size=32)
        mode = "RGBA" if len(rgb_bytes) == w * h * 4 else "RGB"
        img = Image.frombytes(mode, (w, h), rgb_bytes)

        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        unique_colors = int(np.unique(arr.reshape(-1, 3), axis=0).shape[0])
        rendered.append((tex, img, w, h, unique_colors))

        if output_dir is not None:
            sub_parts = [output_dir, project.name]
            if tex.folder:
                sub_parts.extend([p for p in tex.folder.split("/") if p])
            out_file = Path(*sub_parts) / f"{tex.name}.png"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            img.save(out_file, format="PNG")
            print(f"  [{idx}/{len(targets)}] Saved {tex.full_path} ({w}x{h}, {unique_colors}c) -> {out_file}")

    # Build crisp nearest-neighbor contact sheet
    cols = max(1, min(columns, len(rendered)))
    rows = math.ceil(len(rendered) / cols)
    pad = 20
    active_pal = project.active_palette
    pal_count = len(active_pal.colors) if (active_pal and active_pal.colors) else 0
    caption_h = 34
    cell_w = thumb_size
    cell_h = thumb_size + caption_h

    sheet_w = pad + cols * (cell_w + pad)
    sw = 22
    gap = 4
    swatch_row_w = pal_count * (sw + gap)
    stack_swatches = sheet_w < (460 + swatch_row_w)
    header_h = 98 if (stack_swatches and pal_count > 0) else 72
    sheet_h = header_h + pad + rows * (cell_h + pad)

    sheet = Image.new("RGB", (sheet_w, sheet_h), (16, 17, 22))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    pal_label = f" | CLUT: {active_pal.name} ({pal_count}c)" if active_pal else ""
    draw.text(
        (pad, 16),
        f"{project.name} - Retro PSX Contact Sheet ({len(rendered)} textures, Nearest-Neighbor){pal_label}",
        fill=(232, 234, 240),
        font=font,
    )
    draw.text(
        (pad, 34),
        f"Source: {project_path.name}",
        fill=(146, 152, 170),
        font=font,
    )

    if active_pal and active_pal.colors:
        if stack_swatches:
            start_x = pad
            swatch_y = 56
        else:
            start_x = sheet_w - pad - swatch_row_w + gap
            swatch_y = 20
        for i, c in enumerate(active_pal.colors):
            sx = start_x + i * (sw + gap)
            draw.rectangle([sx, swatch_y, sx + sw, swatch_y + sw], fill=c.color, outline=(212, 216, 226), width=1)

    for idx, (tex, img, w, h, unique_c) in enumerate(rendered):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)

        # Dark checkerboard matte for RGBA cutouts
        draw.rectangle([x0, y0, x0 + cell_w, y0 + thumb_size], fill=(12, 13, 18), outline=(66, 70, 86), width=1)
        if img.mode == "RGBA":
            sq = 16
            for cy in range(y0 + 2, y0 + thumb_size - 2, sq):
                for cx in range(x0 + 2, x0 + cell_w - 2, sq):
                    if ((cx - x0) // sq + (cy - y0) // sq) % 2 == 0:
                        draw.rectangle([cx, cy, min(x0 + cell_w - 2, cx + sq), min(y0 + thumb_size - 2, cy + sq)], fill=(22, 24, 32))

        thumb = _nearest_fit(img, thumb_size)
        tx = x0 + (thumb_size - thumb.width) // 2
        ty = y0 + (thumb_size - thumb.height) // 2
        if thumb.mode == "RGBA":
            sheet.paste(thumb, (tx, ty), thumb)
        else:
            sheet.paste(thumb, (tx, ty))

        draw.rectangle([x0, y0, x0 + cell_w, y0 + thumb_size], outline=(94, 98, 114), width=1)

        folder_prefix = f"{tex.folder}/" if tex.folder else ""
        line1 = f"{folder_prefix}{tex.name}"
        line2 = f"{w}x{h} | {unique_c} colors"
        draw.text((x0 + 2, y0 + thumb_size + 5), line1[:40], fill=(228, 230, 236), font=font)
        draw.text((x0 + 2, y0 + thumb_size + 18), line2, fill=(144, 152, 170), font=font)

    if sheet_out is None:
        base = output_dir if output_dir is not None else Path("exports")
        sheet_out = base / project.name / f"{project.name}_PSX_ContactSheet.png"
    sheet_out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_out, format="PNG")
    print(f"[OK] Saved nearest-neighbor PSX contact sheet ({sheet_w}x{sheet_h}) -> {sheet_out}")
    return sheet_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a Retro PSX .txproj project and build a nearest-neighbor contact sheet.")
    parser.add_argument("--project", required=True, help="Path to the .txproj file.")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional directory to also export pixel-exact PNGs.")
    parser.add_argument("--sheet-out", type=str, default=None, help="Output path for the contact sheet PNG.")
    parser.add_argument("--folder", type=str, default=None, help="Optional folder prefix filter.")
    parser.add_argument("--columns", type=int, default=4, help="Columns in contact sheet grid (default: 4).")
    parser.add_argument("--thumb-size", type=int, default=256, help="Nearest-neighbor tile size in px (default: 256).")
    args = parser.parse_args()

    render_psx_and_build_sheet(
        project_path=Path(args.project),
        output_dir=Path(args.output_dir) if args.output_dir else None,
        sheet_out=Path(args.sheet_out) if args.sheet_out else None,
        folder_filter=args.folder,
        columns=args.columns,
        thumb_size=args.thumb_size,
    )


if __name__ == "__main__":
    main()
