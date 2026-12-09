#!/usr/bin/env python3
"""
Render all top-level textures in a Texturang (.txproj) project headlessly and
assemble a labeled visual contact-sheet PNG (with palette swatches, folder
paths, and resolutions) for rapid visual QA.

Examples:
    python .agents/skills/gothic-anime-env-txproj/scripts/render_contact_sheet.py ^
        --project projects/MyEnv.txproj ^
        --output-dir exports ^
        --sheet-out exports/MyEnv/ContactSheet.png
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

# Ensure Texturang repo root is importable regardless of CWD
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from texturang.model import Project, TextureGraph
from texturang.nodes import evaluate_graph, load_node_modules


def render_and_build_sheet(
    project_path: Path,
    output_dir: Optional[Path] = None,
    sheet_out: Optional[Path] = None,
    folder_filter: Optional[str] = None,
    columns: int = 4,
    thumb_size: int = 320,
    eval_scale: float = 1.0,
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

    rendered: List[Tuple[TextureGraph, Image.Image, int, int]] = []
    for idx, tex in enumerate(targets, 1):
        gdict = tex.to_dict()
        gdict["palettes"] = palettes_raw
        gdict["subgraphs"] = subgraphs_raw

        ow = max(64, int(round(tex.width * eval_scale))) if eval_scale != 1.0 else None
        oh = max(64, int(round(tex.height * eval_scale))) if eval_scale != 1.0 else None

        rgb_bytes, w, h, _, _ = evaluate_graph(
            gdict,
            preview_size=32,
            override_width=ow,
            override_height=oh,
        )
        mode = "RGBA" if len(rgb_bytes) == w * h * 4 else "RGB"
        img = Image.frombytes(mode, (w, h), rgb_bytes)
        rendered.append((tex, img, tex.width, tex.height))

        if output_dir is not None:
            sub_parts = [output_dir, project.name]
            if tex.folder:
                sub_parts.extend([p for p in tex.folder.split("/") if p])
            out_file = Path(*sub_parts) / f"{tex.name}.png"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            img.save(out_file, format="PNG")
            print(f"  [{idx}/{len(targets)}] Saved {tex.full_path} ({w}x{h}) -> {out_file}")

    # Build labeled contact sheet
    cols = max(1, min(columns, len(rendered)))
    rows = math.ceil(len(rendered) / cols)
    pad = 22
    active_pal = project.active_palette
    pal_count = len(active_pal.colors) if (active_pal and active_pal.colors) else 0
    caption_h = 34
    cell_w = thumb_size
    cell_h = thumb_size + caption_h

    sheet_w = pad + cols * (cell_w + pad)
    sw = 28
    gap = 6
    swatch_row_w = pal_count * (sw + gap)
    stack_swatches = sheet_w < (420 + swatch_row_w)
    header_h = 104 if (stack_swatches and pal_count > 0) else 72
    sheet_h = header_h + pad + rows * (cell_h + pad)

    sheet = Image.new("RGB", (sheet_w, sheet_h), (20, 21, 27))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    pal_label = f" | Palette: {active_pal.name}" if active_pal else ""
    draw.text(
        (pad, 16),
        f"{project.name} - Texture Contact Sheet ({len(rendered)} textures){pal_label}",
        fill=(235, 236, 242),
        font=font,
    )
    draw.text(
        (pad, 34),
        f"Source: {project_path.name}",
        fill=(150, 156, 175),
        font=font,
    )

    # Render active palette swatches cleanly without overlapping header text
    if active_pal and active_pal.colors:
        if stack_swatches:
            start_x = pad
            swatch_y = 56
        else:
            start_x = sheet_w - pad - swatch_row_w + gap
            swatch_y = 18
        for i, c in enumerate(active_pal.colors):
            sx = start_x + i * (sw + gap)
            draw.rectangle([sx, swatch_y, sx + sw, swatch_y + sw], fill=c.color, outline=(220, 222, 232), width=1)

    for idx, (tex, img, nat_w, nat_h) in enumerate(rendered):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)

        # Dark card background (also acts as matte behind RGBA textures)
        draw.rectangle([x0, y0, x0 + cell_w, y0 + thumb_size], fill=(14, 16, 24), outline=(72, 76, 94), width=1)

        # Aspect-preserving thumbnail centered inside tile
        thumb = img.copy()
        thumb.thumbnail((thumb_size - 4, thumb_size - 4), Image.Resampling.LANCZOS)
        tx = x0 + (thumb_size - thumb.width) // 2
        ty = y0 + (thumb_size - thumb.height) // 2
        if thumb.mode == "RGBA":
            sheet.paste(thumb, (tx, ty), thumb)
        else:
            sheet.paste(thumb, (tx, ty))

        # Re-draw crisp border
        draw.rectangle([x0, y0, x0 + cell_w, y0 + thumb_size], outline=(98, 92, 84), width=1)

        # Caption
        folder_prefix = f"{tex.folder}/" if tex.folder else ""
        line1 = f"{folder_prefix}{tex.name}"
        line2 = f"{nat_w}x{nat_h}"
        draw.text((x0 + 2, y0 + thumb_size + 5), line1[:46], fill=(228, 226, 220), font=font)
        draw.text((x0 + 2, y0 + thumb_size + 18), line2, fill=(148, 154, 172), font=font)

    if sheet_out is None:
        base = output_dir if output_dir is not None else Path("exports")
        sheet_out = base / project.name / f"{project.name}_ContactSheet.png"
    sheet_out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_out, format="PNG")
    print(f"[OK] Saved contact sheet ({sheet_w}x{sheet_h}) -> {sheet_out}")
    return sheet_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a .txproj project and build a visual contact sheet PNG.")
    parser.add_argument("--project", required=True, help="Path to the .txproj file.")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional directory to also export individual PNGs.")
    parser.add_argument("--sheet-out", type=str, default=None, help="Output path for the contact sheet PNG.")
    parser.add_argument("--folder", type=str, default=None, help="Optional folder prefix filter inside the project.")
    parser.add_argument("--columns", type=int, default=4, help="Columns in contact sheet grid (default: 4).")
    parser.add_argument("--thumb-size", type=int, default=320, help="Thumbnail tile size in px (default: 320).")
    parser.add_argument(
        "--eval-scale",
        type=float,
        default=1.0,
        help="Optional scale multiplier for fast draft preview renders (e.g., 0.5).",
    )
    args = parser.parse_args()

    render_and_build_sheet(
        project_path=Path(args.project),
        output_dir=Path(args.output_dir) if args.output_dir else None,
        sheet_out=Path(args.sheet_out) if args.sheet_out else None,
        folder_filter=args.folder,
        columns=args.columns,
        thumb_size=args.thumb_size,
        eval_scale=args.eval_scale,
    )


if __name__ == "__main__":
    main()
