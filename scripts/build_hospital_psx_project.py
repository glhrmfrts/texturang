#!/usr/bin/env python3
"""
Programmatic builder for projects/HospitalPSX.txproj — "The Cursed Network:
Floor 2 (General Inpatient & Pediatric Ward)" in an authentic Retro PSX
(PlayStation 1) pixelated survival-horror style derived from
ref/Hospital/HospitalTopDown2F.jpeg and ref/Hospital/Hospital3DConcepts.jpeg.

Features:
- Native PS1 texel resolutions (64x64, 128x64, 128x128, 128x256, 256x128)
- Exact 5-bit RGB555 16-color CLUT palette + extended RGB555 accent palette
- Reusable PSX Subgraphs (PSXClutDither, PSXRGB555Dither, PSXGrimeAndAO)
- Ordered 4x4 Bayer dithering, baked wall/crevice AO, and scanned pixel grit

Usage:
    python scripts/build_hospital_psx_project.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from texturang.model import (
    GraphComment,
    PaletteColor,
    Project,
    ProjectPalette,
    ProjectRenderJob,
    RGB,
    TextureGraph,
)
from texturang.nodes import create_node, load_node_modules


PAL_CLUT_ID = "pal_hospital_psx_clut"
PAL_ACCENTS_ID = "pal_hospital_psx_accents"

SUB_CLUT_ID = "sub_psx_clut_dither"
SUB_RGB555_ID = "sub_psx_rgb555_dither"
SUB_GRIME_ID = "sub_psx_grime_ao"


# 16-color PS1 4-bit CLUT (every value strictly snapped to 5-bit RGB555 multiples of 8)
PSX_CLUT_SWATCHES: List[Tuple[str, RGB]] = [
    ("CLUT Void Shadow", (8, 16, 16)),
    ("CLUT Deep Slate", (24, 32, 32)),
    ("CLUT Dark Shadow", (40, 48, 40)),
    ("CLUT Deep Ichor", (48, 16, 24)),
    ("CLUT Dried Blood", (120, 32, 32)),
    ("CLUT Dark Rust", (80, 56, 40)),
    ("CLUT Rust Decay", (120, 72, 48)),
    ("CLUT Dark Sage", (56, 72, 64)),
    ("CLUT Grime Mid", (88, 96, 80)),
    ("CLUT Steel Slate", (96, 112, 112)),
    ("CLUT Plaster Sage", (136, 152, 136)),
    ("CLUT Aged Ivory", (168, 176, 160)),
    ("CLUT Ceramic Light", (200, 208, 192)),
    ("CLUT Highlight", (232, 232, 224)),
    ("CLUT Caution Ochre", (208, 168, 56)),
    ("CLUT Arcane Cyan", (112, 208, 216)),
]

# Extended RGB555 accent swatches for murals, CRT monitors, sigils & linens
PSX_ACCENT_SWATCHES: List[Tuple[str, RGB]] = [
    ("PSX Ink", (16, 16, 24)),
    ("PSX Soft Ink", (40, 48, 56)),
    ("Linen Slate Blue", (104, 136, 152)),
    ("Fluorescent Mint", (216, 240, 184)),
    ("Glitch Magenta", (224, 96, 128)),
    ("Occult Sigil Rose", (224, 128, 112)),
    ("Pediatric Sky", (144, 184, 192)),
    ("Pediatric Meadow", (144, 176, 136)),
    ("Pediatric Sun", (224, 192, 104)),
    ("Pediatric Coral", (208, 128, 128)),
    ("Rail Wood", (136, 96, 72)),
    ("Steel Frame", (72, 80, 80)),
    ("Glass Slate", (96, 128, 136)),
]

CLUT_MAP: Dict[str, RGB] = dict(PSX_CLUT_SWATCHES)
ACCENT_MAP: Dict[str, RGB] = dict(PSX_ACCENT_SWATCHES)


def _pal_node(
    graph: TextureGraph,
    palette_id: str,
    color_name: str,
    x: float,
    y: float,
    title: str | None = None,
):
    fallback = CLUT_MAP.get(color_name) or ACCENT_MAP.get(color_name) or (128, 128, 128)
    node = create_node(
        "PaletteColor",
        x,
        y,
        title or color_name,
        palette_id=palette_id,
        color_name=color_name,
        color=fallback,
    )
    graph.add_node(node)
    return node


def _build_palettes() -> List[ProjectPalette]:
    palettes: List[ProjectPalette] = [
        ProjectPalette(
            id=PAL_CLUT_ID,
            name="Hospital PSX 16c CLUT",
            colors=[PaletteColor(name=n, color=c) for n, c in PSX_CLUT_SWATCHES],
        ),
        ProjectPalette(
            id=PAL_ACCENTS_ID,
            name="Hospital PSX Accents RGB555",
            colors=[PaletteColor(name=n, color=c) for n, c in PSX_ACCENT_SWATCHES],
        ),
    ]

    ref_dir = _REPO_ROOT / "ref"
    for fname, pid in (
        ("palette_mine_neutral.json", "pal_palette_mine_neutral"),
        ("palette_amber.json", "pal_palette_amber"),
        ("palette_magic.json", "pal_palette_magic"),
        ("palette_snow.json", "pal_palette_snow"),
    ):
        fpath = ref_dir / fname
        if fpath.exists():
            p = ProjectPalette.import_from_ref_file(fpath)
            p.id = pid
            palettes.append(p)
    return palettes


# ---------------------------------------------------------------------------
# Reusable PSX Subgraphs (_subgraphs/)
# ---------------------------------------------------------------------------

def _build_sub_clut_dither() -> TextureGraph:
    """Strict 16-color PS1 CLUT lock with ordered 4x4 Bayer dithering."""
    g = TextureGraph(
        id=SUB_CLUT_ID,
        name="PSXClutDither",
        width=128,
        height=128,
        folder="_subgraphs",
        is_subgraph=True,
    )
    s_in = create_node("SubGraphInput", 40, 100, "SubGraph Input")
    n_sharp = create_node("Filter", 270, 100, "PSX Edge Sharpen", mode="Sharpen", radius=1.0, amount=0.45)
    n_quant = create_node(
        "Quantize",
        510,
        100,
        "16c CLUT + Bayer 4x4",
        mode="Project Palette",
        palette_id=PAL_CLUT_ID,
        levels=16,
        softness=0.0,
        dither=0.52,
        mix=1.0,
    )
    s_out = create_node("SubGraphOutput", 760, 100, "SubGraph Output")

    for n in (s_in, n_sharp, n_quant, s_out):
        g.add_node(n)

    g.connect(s_in.id, "color", n_sharp.id, "in")
    g.connect(n_sharp.id, "out", n_quant.id, "in")
    g.connect(n_quant.id, "out", s_out.id, "color")
    g.connect(s_in.id, "mask", s_out.id, "mask")
    g.add_comment(GraphComment(id="cmt_psx_clut", text="Strict <=16 color PS1 CLUT with ordered 4x4 Bayer dithering", x=270, y=20))
    return g


def _build_sub_rgb555_dither() -> TextureGraph:
    """15-bit RGB555 Bayer dithering + strict 24-color local CLUT (for murals, monitors, caution tape)."""
    g = TextureGraph(
        id=SUB_RGB555_ID,
        name="PSXRGB555Dither",
        width=128,
        height=128,
        folder="_subgraphs",
        is_subgraph=True,
    )
    s_in = create_node("SubGraphInput", 40, 100, "SubGraph Input")
    n_sharp = create_node("Filter", 270, 100, "Crisp Sharpen", mode="Sharpen", radius=1.0, amount=0.35)
    n_q1 = create_node(
        "Quantize",
        500,
        100,
        "RGB555 Bayer Step",
        mode="RGB Channels",
        levels=12,
        softness=0.0,
        dither=0.48,
        mix=1.0,
    )
    n_q2 = create_node(
        "Quantize",
        740,
        100,
        "24c Local CLUT",
        mode="Adaptive Colors",
        levels=24,
        softness=0.0,
        dither=0.35,
        mix=1.0,
    )
    s_out = create_node("SubGraphOutput", 980, 100, "SubGraph Output")

    for n in (s_in, n_sharp, n_q1, n_q2, s_out):
        g.add_node(n)

    g.connect(s_in.id, "color", n_sharp.id, "in")
    g.connect(n_sharp.id, "out", n_q1.id, "in")
    g.connect(n_q1.id, "out", n_q2.id, "in")
    g.connect(n_q2.id, "out", s_out.id, "color")
    g.connect(s_in.id, "mask", s_out.id, "mask")
    g.add_comment(GraphComment(id="cmt_psx_rgb", text="Preserves focal accent hues in <=24 colors with Bayer dither", x=270, y=20))
    return g


def _build_sub_grime_ao() -> TextureGraph:
    """Adds gritty 1990s scanned surface noise + damp rust/mold stains prior to CLUT dithering."""
    g = TextureGraph(
        id=SUB_GRIME_ID,
        name="PSXGrimeAndAO",
        width=128,
        height=128,
        folder="_subgraphs",
        is_subgraph=True,
    )
    s_in = create_node("SubGraphInput", 40, 80, "SubGraph Input")
    n_rust = _pal_node(g, PAL_CLUT_ID, "CLUT Rust Decay", 40, 320, "Rust Stain")

    n_grit = create_node("FBMNoise", 260, 200, "Scanned Pixel Grit", frequency=12, octaves=3, persistence=0.65, seed=801)
    n_grit_l = create_node("Levels", 480, 200, "Grit Contrast", in_min=0.22, in_max=0.82, contrast=1.25)
    n_grit_b = create_node("Blend", 700, 90, "Multiply Grit", mode="Multiply", opacity=0.26)

    n_damp = create_node("FBMNoise", 260, 380, "Damp Stain Patches", frequency=3, octaves=4, persistence=0.58, seed=804)
    n_warp = create_node("DomainWarp", 480, 380, "Stain Warp", strength=0.06, frequency=3, seed=805)
    n_mask = create_node("Levels", 700, 380, "Stain Mask", in_min=0.50, in_max=0.76, contrast=1.35)
    n_damp_b = create_node("Blend", 940, 110, "Apply Rust Grime", mode="Multiply", opacity=0.40)

    s_out = create_node("SubGraphOutput", 1180, 110, "SubGraph Output")

    for n in (s_in, n_grit, n_grit_l, n_grit_b, n_damp, n_warp, n_mask, n_damp_b, s_out):
        g.add_node(n)

    g.connect(n_grit.id, "out", n_grit_l.id, "in")
    g.connect(s_in.id, "color", n_grit_b.id, "a")
    g.connect(n_grit_l.id, "out", n_grit_b.id, "b")

    g.connect(n_damp.id, "out", n_warp.id, "in")
    g.connect(n_warp.id, "out", n_mask.id, "in")
    g.connect(n_grit_b.id, "out", n_damp_b.id, "a")
    g.connect(n_rust.id, "out", n_damp_b.id, "b")
    g.connect(n_mask.id, "out", n_damp_b.id, "mask")

    g.connect(n_damp_b.id, "out", s_out.id, "color")
    g.connect(s_in.id, "mask", s_out.id, "mask")
    return g


# ---------------------------------------------------------------------------
# FLOORS (5 native 128x128 PSX textures)
# ---------------------------------------------------------------------------

def _build_floor_linoleum_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_floor_linoleum", name="HospitalFloorLinoleumPSX", width=128, height=128, folder="floors")
    n_low = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 40, "Grout Shadow")
    n_mid = _pal_node(g, PAL_CLUT_ID, "CLUT Plaster Sage", 30, 140, "Tile Midtone")
    n_hi = _pal_node(g, PAL_CLUT_ID, "CLUT Ceramic Light", 30, 240, "Tile Highlight")

    n_grid = create_node("BrickGrid", 260, 60, "4x4 Floor Tiles", columns=4, rows=4, row_offset=0.0, mortar=0.06, bevel=0.14, variation=0.35, seed=101)
    n_bev = create_node("BevelRelief", 480, 60, "Baked Tile Bevel", azimuth=135.0, elevation=38.0, strength=4.2, ambient=0.36)
    n_grit = create_node("FBMNoise", 480, 240, "Scuff Grit", frequency=7, octaves=4, persistence=0.60, seed=102)
    n_mul = create_node("Blend", 700, 80, "Scuffed Relief", mode="Multiply", opacity=0.32)
    n_ramp = create_node("ColorRamp", 920, 80, "Hospital Floor Tone", mid_pos=0.46)
    n_ao = create_node("CallSubGraph", 1140, 80, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_clut = create_node("CallSubGraph", 1360, 80, "PSX 16c CLUT", subgraph_id=SUB_CLUT_ID)
    n_out = create_node("Output", 1580, 80, "Final Output")

    for n in (n_grid, n_bev, n_grit, n_mul, n_ramp, n_ao, n_clut, n_out):
        g.add_node(n)

    g.connect(n_grid.id, "out", n_bev.id, "in")
    g.connect(n_bev.id, "out", n_mul.id, "a")
    g.connect(n_grit.id, "out", n_mul.id, "b")
    g.connect(n_mul.id, "out", n_ramp.id, "in")
    g.connect(n_low.id, "out", n_ramp.id, "color_low")
    g.connect(n_mid.id, "out", n_ramp.id, "color_mid")
    g.connect(n_hi.id, "out", n_ramp.id, "color_high")
    g.connect(n_ramp.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_clut.id, "color")
    g.connect(n_clut.id, "color", n_out.id, "in")
    g.add_comment(GraphComment(id="cmt_fl_lin_psx", text="128x128 tileable linoleum floor (strict 16c CLUT + Bayer)", x=260, y=10))
    return g


def _build_floor_bloody_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_floor_bloody", name="HospitalFloorBloodyPSX", width=128, height=128, folder="floors")
    n_low = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 30, "Grout Shadow")
    n_mid = _pal_node(g, PAL_CLUT_ID, "CLUT Grime Mid", 30, 120, "Dirty Tile")
    n_hi = _pal_node(g, PAL_CLUT_ID, "CLUT Aged Ivory", 30, 210, "Tile Bevel")
    n_ichor = _pal_node(g, PAL_CLUT_ID, "CLUT Deep Ichor", 30, 310, "Deep Ichor")
    n_blood = _pal_node(g, PAL_CLUT_ID, "CLUT Dried Blood", 30, 400, "Dried Blood")
    n_rust = _pal_node(g, PAL_CLUT_ID, "CLUT Rust Decay", 30, 490, "Blood Edge")

    n_grid = create_node("BrickGrid", 260, 60, "4x4 Ward Tiles", columns=4, rows=4, row_offset=0.0, mortar=0.07, bevel=0.16, variation=0.40, seed=111)
    n_bev = create_node("BevelRelief", 480, 60, "Tile Relief", azimuth=135.0, elevation=38.0, strength=4.2, ambient=0.35)
    n_ramp = create_node("ColorRamp", 700, 60, "Grimy Tile Tone", mid_pos=0.48)

    n_bn = create_node("FBMNoise", 260, 320, "Blood Pool Noise", frequency=3, octaves=4, persistence=0.58, seed=114)
    n_bw = create_node("DomainWarp", 480, 320, "Splat Warp", strength=0.08, frequency=3, seed=115)
    n_bm = create_node("Levels", 700, 320, "Blood Mask", in_min=0.52, in_max=0.68, contrast=1.55)
    n_bc = create_node("ColorRamp", 700, 480, "Blood & Ichor Tone", mid_pos=0.50)

    n_blend = create_node("Blend", 940, 100, "Composite Blood Pool", mode="Mix", opacity=0.92)
    n_ao = create_node("CallSubGraph", 1160, 100, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_clut = create_node("CallSubGraph", 1380, 100, "PSX 16c CLUT", subgraph_id=SUB_CLUT_ID)
    n_out = create_node("Output", 1600, 100, "Final Output")

    for n in (n_grid, n_bev, n_ramp, n_bn, n_bw, n_bm, n_bc, n_blend, n_ao, n_clut, n_out):
        g.add_node(n)

    g.connect(n_grid.id, "out", n_bev.id, "in")
    g.connect(n_bev.id, "out", n_ramp.id, "in")
    g.connect(n_low.id, "out", n_ramp.id, "color_low")
    g.connect(n_mid.id, "out", n_ramp.id, "color_mid")
    g.connect(n_hi.id, "out", n_ramp.id, "color_high")

    g.connect(n_bn.id, "out", n_bw.id, "in")
    g.connect(n_bw.id, "out", n_bm.id, "in")
    g.connect(n_bw.id, "out", n_bc.id, "in")
    g.connect(n_ichor.id, "out", n_bc.id, "color_low")
    g.connect(n_blood.id, "out", n_bc.id, "color_mid")
    g.connect(n_rust.id, "out", n_bc.id, "color_high")

    g.connect(n_ramp.id, "out", n_blend.id, "a")
    g.connect(n_bc.id, "out", n_blend.id, "b")
    g.connect(n_bm.id, "out", n_blend.id, "mask")
    g.connect(n_blend.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_clut.id, "color")
    g.connect(n_clut.id, "color", n_out.id, "in")
    return g


def _build_floor_stairs_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_floor_stairs", name="HospitalStairwellConcretePSX", width=128, height=128, folder="floors")
    n_low = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 40, "Tread Crevice")
    n_mid = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Sage", 30, 140, "Concrete Mid")
    n_hi = _pal_node(g, PAL_CLUT_ID, "CLUT Steel Slate", 30, 240, "Worn Step Edge")

    n_grid = create_node("BrickGrid", 260, 60, "Stair Treads (2x8)", columns=2, rows=8, row_offset=0.0, mortar=0.09, bevel=0.22, variation=0.35, seed=121)
    n_bev = create_node("BevelRelief", 480, 60, "Step Nose Relief", azimuth=120.0, elevation=34.0, strength=5.0, ambient=0.30)
    n_ramp = create_node("ColorRamp", 700, 60, "Damp Concrete Tone", mid_pos=0.50)
    n_ao = create_node("CallSubGraph", 940, 60, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_clut = create_node("CallSubGraph", 1160, 60, "PSX 16c CLUT", subgraph_id=SUB_CLUT_ID)
    n_out = create_node("Output", 1380, 60, "Final Output")

    for n in (n_grid, n_bev, n_ramp, n_ao, n_clut, n_out):
        g.add_node(n)

    g.connect(n_grid.id, "out", n_bev.id, "in")
    g.connect(n_bev.id, "out", n_ramp.id, "in")
    g.connect(n_low.id, "out", n_ramp.id, "color_low")
    g.connect(n_mid.id, "out", n_ramp.id, "color_mid")
    g.connect(n_hi.id, "out", n_ramp.id, "color_high")
    g.connect(n_ramp.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_clut.id, "color")
    g.connect(n_clut.id, "color", n_out.id, "in")
    return g


def _build_floor_pediatric_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_floor_pediatric", name="HospitalPediatricFloorPSX", width=128, height=128, folder="floors")
    n_low = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 30, "Grout")
    n_mid = _pal_node(g, PAL_CLUT_ID, "CLUT Aged Ivory", 30, 120, "Tile Base")
    n_hi = _pal_node(g, PAL_CLUT_ID, "CLUT Ceramic Light", 30, 210, "Tile Light")
    n_sky = _pal_node(g, PAL_ACCENTS_ID, "Pediatric Sky", 30, 310, "Chalk Sky")
    n_sun = _pal_node(g, PAL_ACCENTS_ID, "Pediatric Sun", 30, 400, "Chalk Sun")
    n_cor = _pal_node(g, PAL_ACCENTS_ID, "Pediatric Coral", 30, 490, "Chalk Coral")

    n_grid = create_node("BrickGrid", 260, 60, "4x4 Pediatric Tiles", columns=4, rows=4, row_offset=0.0, mortar=0.06, bevel=0.14, variation=0.28, seed=131)
    n_bev = create_node("BevelRelief", 480, 60, "Tile Relief", azimuth=135.0, elevation=40.0, strength=3.6, ambient=0.42)
    n_ramp = create_node("ColorRamp", 700, 60, "Warm Tile Tone", mid_pos=0.45)

    n_cn = create_node("FBMNoise", 260, 320, "Chalk Scuff Noise", frequency=4, octaves=4, seed=134)
    n_cm = create_node("Levels", 480, 320, "Chalk Patch Mask", in_min=0.52, in_max=0.72, contrast=1.45)
    n_cc = create_node("ColorRamp", 480, 480, "Pastel Chalk Ramp", mid_pos=0.50)

    n_blend = create_node("Blend", 940, 90, "Worn Crayon Smudge", mode="Mix", opacity=0.55)
    n_ao = create_node("CallSubGraph", 1160, 90, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_dith = create_node("CallSubGraph", 1380, 90, "PSX RGB555 24c", subgraph_id=SUB_RGB555_ID)
    n_out = create_node("Output", 1600, 90, "Final Output")

    for n in (n_grid, n_bev, n_ramp, n_cn, n_cm, n_cc, n_blend, n_ao, n_dith, n_out):
        g.add_node(n)

    g.connect(n_grid.id, "out", n_bev.id, "in")
    g.connect(n_bev.id, "out", n_ramp.id, "in")
    g.connect(n_low.id, "out", n_ramp.id, "color_low")
    g.connect(n_mid.id, "out", n_ramp.id, "color_mid")
    g.connect(n_hi.id, "out", n_ramp.id, "color_high")

    g.connect(n_cn.id, "out", n_cm.id, "in")
    g.connect(n_cn.id, "out", n_cc.id, "in")
    g.connect(n_sky.id, "out", n_cc.id, "color_low")
    g.connect(n_sun.id, "out", n_cc.id, "color_mid")
    g.connect(n_cor.id, "out", n_cc.id, "color_high")

    g.connect(n_ramp.id, "out", n_blend.id, "a")
    g.connect(n_cc.id, "out", n_blend.id, "b")
    g.connect(n_cm.id, "out", n_blend.id, "mask")
    g.connect(n_blend.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_dith.id, "color")
    g.connect(n_dith.id, "color", n_out.id, "in")
    return g


def _build_floor_sigil_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_floor_sigil", name="HospitalOccultSigilPSX", width=128, height=128, folder="floors")
    n_low = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 30, "Void Tile")
    n_mid = _pal_node(g, PAL_CLUT_ID, "CLUT Deep Slate", 30, 120, "Dark Tile")
    n_hi = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Sage", 30, 210, "Tile Edge")
    n_sig = _pal_node(g, PAL_ACCENTS_ID, "Occult Sigil Rose", 30, 320, "Ritual Glow")

    n_grid = create_node("BrickGrid", 260, 60, "Dark Ritual Floor", columns=4, rows=4, row_offset=0.0, mortar=0.07, bevel=0.14, variation=0.35, seed=141)
    n_bev = create_node("BevelRelief", 480, 60, "Floor Relief", azimuth=135.0, elevation=38.0, strength=4.0, ambient=0.35)
    n_ramp = create_node("ColorRamp", 700, 60, "Dark Stone Tone", mid_pos=0.50)

    n_blk = create_node("ConstantColor", 260, 300, "Black Matte", color=(0, 0, 0))
    n_c1 = create_node("DrawCircle", 480, 300, "Outer Ring", cx=0.5, cy=0.5, radius=0.41, filled=False, outline_width=3, outline_color=ACCENT_MAP["Occult Sigil Rose"])
    n_p1 = create_node("DrawPolygon", 700, 300, "Star Up", cx=0.5, cy=0.5, radius=0.34, sides=3, rotation=-90.0, filled=False, outline_width=2, outline_color=ACCENT_MAP["Occult Sigil Rose"])
    n_p2 = create_node("DrawPolygon", 920, 300, "Star Down", cx=0.5, cy=0.5, radius=0.34, sides=3, rotation=90.0, filled=False, outline_width=2, outline_color=ACCENT_MAP["Occult Sigil Rose"])
    n_c2 = create_node("DrawCircle", 1140, 300, "Inner Ring", cx=0.5, cy=0.5, radius=0.15, filled=False, outline_width=2, outline_color=ACCENT_MAP["Occult Sigil Rose"])
    n_blur = create_node("GaussianBlur", 1140, 460, "Ditherable Halo", radius_x=5.0, radius_y=5.0)
    n_add = create_node("Blend", 1360, 320, "Sigil + Halo", mode="Add", opacity=1.0)

    n_comp = create_node("Blend", 1360, 80, "Screen Sigil", mode="Screen", opacity=0.95)
    n_dith = create_node("CallSubGraph", 1580, 80, "PSX RGB555 24c", subgraph_id=SUB_RGB555_ID)
    n_out = create_node("Output", 1800, 80, "Final Output")

    for n in (n_grid, n_bev, n_ramp, n_blk, n_c1, n_p1, n_p2, n_c2, n_blur, n_add, n_comp, n_dith, n_out):
        g.add_node(n)

    g.connect(n_grid.id, "out", n_bev.id, "in")
    g.connect(n_bev.id, "out", n_ramp.id, "in")
    g.connect(n_low.id, "out", n_ramp.id, "color_low")
    g.connect(n_mid.id, "out", n_ramp.id, "color_mid")
    g.connect(n_hi.id, "out", n_ramp.id, "color_high")

    g.connect(n_blk.id, "out", n_c1.id, "in")
    g.connect(n_sig.id, "out", n_c1.id, "outline_color")
    g.connect(n_c1.id, "out", n_p1.id, "in")
    g.connect(n_sig.id, "out", n_p1.id, "outline_color")
    g.connect(n_p1.id, "out", n_p2.id, "in")
    g.connect(n_sig.id, "out", n_p2.id, "outline_color")
    g.connect(n_p2.id, "out", n_c2.id, "in")
    g.connect(n_sig.id, "out", n_c2.id, "outline_color")

    g.connect(n_c2.id, "out", n_blur.id, "input")
    g.connect(n_c2.id, "out", n_add.id, "a")
    g.connect(n_blur.id, "out", n_add.id, "b")
    g.connect(n_ramp.id, "out", n_comp.id, "a")
    g.connect(n_add.id, "out", n_comp.id, "b")
    g.connect(n_comp.id, "out", n_dith.id, "color")
    g.connect(n_dith.id, "color", n_out.id, "in")
    return g


# ---------------------------------------------------------------------------
# WALLS & CEILINGS (6 native PSX textures)
# ---------------------------------------------------------------------------

def _build_wall_corridor_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_wall_corridor", name="HospitalCorridorWallPSX", width=128, height=128, folder="walls")
    n_pl = _pal_node(g, PAL_CLUT_ID, "CLUT Plaster Sage", 30, 30, "Plaster Sage")
    n_pl_sh = _pal_node(g, PAL_CLUT_ID, "CLUT Grime Mid", 30, 120, "Plaster Shadow")
    n_tile = _pal_node(g, PAL_CLUT_ID, "CLUT Ceramic Light", 30, 210, "Ceramic Tile")
    n_t_sh = _pal_node(g, PAL_CLUT_ID, "CLUT Plaster Sage", 30, 300, "Tile Shadow")
    n_rail = _pal_node(g, PAL_ACCENTS_ID, "Rail Wood", 30, 390, "Crash Rail")
    n_rust = _pal_node(g, PAL_CLUT_ID, "CLUT Rust Decay", 30, 480, "Rust Drips")
    n_blood = _pal_node(g, PAL_CLUT_ID, "CLUT Dried Blood", 30, 570, "Blood Drip")
    n_ink = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 660, "PSX Seam Dark")
    n_ink_s = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 750, "Soft Seam")

    n_wall = create_node(
        "HospitalTileWall",
        360,
        120,
        "Corridor Split Wall",
        style="CorridorTiled",
        tile_cols=6,
        tile_split=0.50,
        rail_height=0.065,
        damage=0.55,
        grime=0.68,
        cross_hatching=False,
        seed=201,
    )
    n_ao = create_node("CallSubGraph", 640, 120, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_clut = create_node("CallSubGraph", 880, 120, "PSX 16c CLUT", subgraph_id=SUB_CLUT_ID)
    n_out = create_node("Output", 1120, 120, "Final Output")

    for n in (n_wall, n_ao, n_clut, n_out):
        g.add_node(n)

    g.connect(n_pl.id, "out", n_wall.id, "plaster_base")
    g.connect(n_pl_sh.id, "out", n_wall.id, "plaster_shadow")
    g.connect(n_tile.id, "out", n_wall.id, "tile_base")
    g.connect(n_t_sh.id, "out", n_wall.id, "tile_shadow")
    g.connect(n_rail.id, "out", n_wall.id, "rail_color")
    g.connect(n_rust.id, "out", n_wall.id, "stain_color")
    g.connect(n_blood.id, "out", n_wall.id, "blood_color")
    g.connect(n_ink.id, "out", n_wall.id, "ink")
    g.connect(n_ink_s.id, "out", n_wall.id, "ink_soft")

    g.connect(n_wall.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_clut.id, "color")
    g.connect(n_clut.id, "color", n_out.id, "in")
    return g


def _build_wall_pediatric_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_wall_pediatric", name="HospitalPediatricMuralPSX", width=256, height=128, folder="walls")
    n_pl = _pal_node(g, PAL_CLUT_ID, "CLUT Plaster Sage", 30, 30, "Plaster Tint")
    n_pl_sh = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Sage", 30, 120, "Mold Shadow")
    n_tile = _pal_node(g, PAL_CLUT_ID, "CLUT Ceramic Light", 30, 210, "Outlet Rail")
    n_t_sh = _pal_node(g, PAL_CLUT_ID, "CLUT Grime Mid", 30, 300, "Dado Shadow")
    n_rust = _pal_node(g, PAL_CLUT_ID, "CLUT Rust Decay", 30, 390, "Breach Rust")
    n_blood = _pal_node(g, PAL_CLUT_ID, "CLUT Dried Blood", 30, 480, "Breach Blood")
    n_ink = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 570, "PSX Void")
    n_ink_s = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 660, "Soft Seam")

    n_wall = create_node(
        "HospitalTileWall",
        360,
        120,
        "Pediatric Mural + Fissures",
        style="PediatricMural",
        damage=0.65,
        grime=0.68,
        cross_hatching=False,
        seed=212,
    )
    n_ao = create_node("CallSubGraph", 640, 120, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_dith = create_node("CallSubGraph", 880, 120, "PSX RGB555 24c", subgraph_id=SUB_RGB555_ID)
    n_out = create_node("Output", 1120, 120, "Final Output")

    for n in (n_wall, n_ao, n_dith, n_out):
        g.add_node(n)

    g.connect(n_pl.id, "out", n_wall.id, "plaster_base")
    g.connect(n_pl_sh.id, "out", n_wall.id, "plaster_shadow")
    g.connect(n_tile.id, "out", n_wall.id, "tile_base")
    g.connect(n_t_sh.id, "out", n_wall.id, "tile_shadow")
    g.connect(n_rust.id, "out", n_wall.id, "stain_color")
    g.connect(n_blood.id, "out", n_wall.id, "blood_color")
    g.connect(n_ink.id, "out", n_wall.id, "ink")
    g.connect(n_ink_s.id, "out", n_wall.id, "ink_soft")

    g.connect(n_wall.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_dith.id, "color")
    g.connect(n_dith.id, "color", n_out.id, "in")
    return g


def _build_wall_operating_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_wall_operating", name="HospitalOperatingWallPSX", width=128, height=128, folder="walls")
    n_pl = _pal_node(g, PAL_CLUT_ID, "CLUT Plaster Sage", 30, 30, "Upper Plaster")
    n_pl_sh = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Sage", 30, 120, "Ceiling Mold")
    n_tile = _pal_node(g, PAL_CLUT_ID, "CLUT Aged Ivory", 30, 210, "Clinical Tile")
    n_t_sh = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Sage", 30, 300, "Tile Shadow")
    n_rust = _pal_node(g, PAL_CLUT_ID, "CLUT Rust Decay", 30, 390, "Rust Drips")
    n_blood = _pal_node(g, PAL_CLUT_ID, "CLUT Dried Blood", 30, 480, "Blood Streaks")
    n_ink = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 570, "Seam Dark")
    n_ink_s = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 660, "Soft Seam")

    n_wall = create_node(
        "HospitalTileWall",
        360,
        120,
        "Operating Room Tiled Wall",
        style="OperatingTiled",
        tile_cols=6,
        tile_split=0.76,
        rail_height=0.055,
        damage=0.60,
        grime=0.74,
        cross_hatching=False,
        seed=222,
    )
    n_ao = create_node("CallSubGraph", 640, 120, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_clut = create_node("CallSubGraph", 880, 120, "PSX 16c CLUT", subgraph_id=SUB_CLUT_ID)
    n_out = create_node("Output", 1120, 120, "Final Output")

    for n in (n_wall, n_ao, n_clut, n_out):
        g.add_node(n)

    g.connect(n_pl.id, "out", n_wall.id, "plaster_base")
    g.connect(n_pl_sh.id, "out", n_wall.id, "plaster_shadow")
    g.connect(n_tile.id, "out", n_wall.id, "tile_base")
    g.connect(n_t_sh.id, "out", n_wall.id, "tile_shadow")
    g.connect(n_rust.id, "out", n_wall.id, "stain_color")
    g.connect(n_blood.id, "out", n_wall.id, "blood_color")
    g.connect(n_ink.id, "out", n_wall.id, "ink")
    g.connect(n_ink_s.id, "out", n_wall.id, "ink_soft")

    g.connect(n_wall.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_clut.id, "color")
    g.connect(n_clut.id, "color", n_out.id, "in")
    return g


def _build_wall_plaster_psx() -> TextureGraph:
    """Peeling institutional plaster with baked top/bottom ceiling & floor contact AO for PS1 Gouraud shading."""
    g = TextureGraph(id="tex_psx_wall_plaster", name="HospitalPlasterDecayPSX", width=128, height=128, folder="walls")
    n_sh = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Sage", 30, 40, "Exposed Concrete")
    n_mid = _pal_node(g, PAL_CLUT_ID, "CLUT Plaster Sage", 30, 140, "Painted Plaster")
    n_hi = _pal_node(g, PAL_CLUT_ID, "CLUT Ceramic Light", 30, 240, "Peel Highlight")
    n_ao_col = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 340, "Wall Edge AO")

    n_fbm = create_node("FBMNoise", 260, 80, "Peeling Plaster Field", frequency=4, octaves=5, persistence=0.56, seed=231)
    n_warp = create_node("DomainWarp", 480, 80, "Flake Warp", strength=0.075, frequency=3, seed=232)
    n_ramp = create_node("ColorRamp", 700, 80, "Plaster Value Ramp", mid_pos=0.46)

    # Baked ceiling & floor baseboard AO gradient (top + bottom edges darkened, horizontally seamless)
    n_grad = create_node("Gradient", 260, 300, "Vertical Wall Height", mode="Vertical", repeat=1, invert=False)
    n_sub = create_node("MathSub", 480, 300, "Center at 0.5", value_b=0.5, clamp=False)
    n_abs = create_node("MathAbs", 700, 300, "Edge Proximity", clamp=True)
    n_ao_l = create_node("Levels", 920, 300, "Top/Bottom AO Band", in_min=0.22, in_max=0.50, contrast=1.35)
    n_ao_b = create_node("Blend", 940, 100, "Bake Wall Edge AO", mode="Mix", opacity=0.48)

    n_grime = create_node("CallSubGraph", 1160, 100, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_clut = create_node("CallSubGraph", 1380, 100, "PSX 16c CLUT", subgraph_id=SUB_CLUT_ID)
    n_out = create_node("Output", 1600, 100, "Final Output")

    for n in (n_fbm, n_warp, n_ramp, n_grad, n_sub, n_abs, n_ao_l, n_ao_b, n_grime, n_clut, n_out):
        g.add_node(n)

    g.connect(n_fbm.id, "out", n_warp.id, "in")
    g.connect(n_warp.id, "out", n_ramp.id, "in")
    g.connect(n_sh.id, "out", n_ramp.id, "color_low")
    g.connect(n_mid.id, "out", n_ramp.id, "color_mid")
    g.connect(n_hi.id, "out", n_ramp.id, "color_high")

    g.connect(n_grad.id, "out", n_sub.id, "a")
    g.connect(n_sub.id, "out", n_abs.id, "in")
    g.connect(n_abs.id, "out", n_ao_l.id, "in")

    g.connect(n_ramp.id, "out", n_ao_b.id, "a")
    g.connect(n_ao_col.id, "out", n_ao_b.id, "b")
    g.connect(n_ao_l.id, "out", n_ao_b.id, "mask")

    g.connect(n_ao_b.id, "out", n_grime.id, "color")
    g.connect(n_grime.id, "color", n_clut.id, "color")
    g.connect(n_clut.id, "color", n_out.id, "in")
    return g


def _build_ceiling_psx(tex_id: str, name: str, style: str, seed: int) -> TextureGraph:
    g = TextureGraph(id=tex_id, name=name, width=128, height=128, folder="walls")
    n_base = _pal_node(g, PAL_CLUT_ID, "CLUT Aged Ivory", 30, 30, "Acoustic Panel")
    n_sh = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Sage", 30, 120, "Panel Shadow")
    n_frame = _pal_node(g, PAL_CLUT_ID, "CLUT Grime Mid", 30, 210, "T-Bar Grid")
    n_rust = _pal_node(g, PAL_CLUT_ID, "CLUT Rust Decay", 30, 300, "Water Stain")
    n_cable = _pal_node(g, PAL_CLUT_ID, "CLUT Deep Slate", 30, 390, "Cable Color")
    n_spark = _pal_node(g, PAL_CLUT_ID, "CLUT Arcane Cyan", 30, 480, "Spark Accent")
    n_ink = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 570, "Void Dark")
    n_ink_s = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 660, "Soft Seam")

    n_ceil = create_node(
        "HospitalCeilingGrid",
        360,
        120,
        name,
        style=style,
        cols=3,
        rows=3,
        breach_ratio=0.35 if style == "CableBreach" else 0.0,
        cable_density=10,
        stain_amount=0.68,
        cross_hatching=False,
        seed=seed,
    )
    n_ao = create_node("CallSubGraph", 640, 120, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_clut = create_node("CallSubGraph", 880, 120, "PSX 16c CLUT", subgraph_id=SUB_CLUT_ID)
    n_out = create_node("Output", 1120, 120, "Final Output")

    for n in (n_ceil, n_ao, n_clut, n_out):
        g.add_node(n)

    g.connect(n_base.id, "out", n_ceil.id, "panel_base")
    g.connect(n_sh.id, "out", n_ceil.id, "panel_shadow")
    g.connect(n_frame.id, "out", n_ceil.id, "frame_color")
    g.connect(n_rust.id, "out", n_ceil.id, "stain_color")
    g.connect(n_cable.id, "out", n_ceil.id, "cable_color")
    g.connect(n_spark.id, "out", n_ceil.id, "spark_color")
    g.connect(n_ink.id, "out", n_ceil.id, "ink")
    g.connect(n_ink_s.id, "out", n_ceil.id, "ink_soft")

    g.connect(n_ceil.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_clut.id, "color")
    g.connect(n_clut.id, "color", n_out.id, "in")
    return g


# ---------------------------------------------------------------------------
# WOODWORK & DOORS (4 native PSX textures)
# ---------------------------------------------------------------------------

def _build_wood_nurse_desk_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_wood_desk", name="HospitalNurseDeskWoodPSX", width=128, height=128, folder="woodwork")
    n_base = _pal_node(g, PAL_CLUT_ID, "CLUT Rust Decay", 30, 40, "Timber Base")
    n_light = _pal_node(g, PAL_ACCENTS_ID, "Rail Wood", 30, 130, "Timber Highlight")
    n_dark = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Rust", 30, 220, "Timber Dark")
    n_warm = _pal_node(g, PAL_ACCENTS_ID, "Rail Wood", 30, 310, "Timber Warm")
    n_ink = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 400, "Seam Dark")
    n_ink_s = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 490, "Grain Dark")

    n_planks = create_node(
        "StaggeredWoodPlanks",
        340,
        100,
        "Chunky Desk Planks (5)",
        orientation="Horizontal",
        planks=5,
        joints_per_plank=2,
        seam_width=3,
        grain_lines=4,
        nail_heads=False,
        knots_prob=0.25,
        tone_variance=0.38,
        cross_hatching=False,
        seed=301,
    )
    n_ao = create_node("CallSubGraph", 620, 100, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_clut = create_node("CallSubGraph", 860, 100, "PSX 16c CLUT", subgraph_id=SUB_CLUT_ID)
    n_out = create_node("Output", 1100, 100, "Final Output")

    for n in (n_planks, n_ao, n_clut, n_out):
        g.add_node(n)

    g.connect(n_base.id, "out", n_planks.id, "wood_base")
    g.connect(n_light.id, "out", n_planks.id, "wood_light")
    g.connect(n_dark.id, "out", n_planks.id, "wood_dark")
    g.connect(n_warm.id, "out", n_planks.id, "wood_warm")
    g.connect(n_ink.id, "out", n_planks.id, "ink")
    g.connect(n_ink_s.id, "out", n_planks.id, "ink_soft")

    g.connect(n_planks.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_clut.id, "color")
    g.connect(n_clut.id, "color", n_out.id, "in")
    return g


def _build_door_psx(
    tex_id: str,
    name: str,
    folder: str,
    width: int,
    height: int,
    style: str,
    door_swatch: str,
    caution_tape: bool,
    use_rgb555: bool,
    seed: int,
) -> TextureGraph:
    g = TextureGraph(id=tex_id, name=name, width=width, height=height, folder=folder)
    n_door = _pal_node(g, PAL_CLUT_ID, door_swatch, 30, 30, "Door Leaf")
    n_sh = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Sage", 30, 120, "Door Shadow")
    n_frame = _pal_node(g, PAL_ACCENTS_ID, "Steel Frame", 30, 210, "Door Frame")
    n_metal = _pal_node(g, PAL_CLUT_ID, "CLUT Steel Slate", 30, 300, "Metal Hardware")
    n_glass = _pal_node(g, PAL_ACCENTS_ID, "Glass Slate", 30, 390, "Observation Glass")
    n_rust = _pal_node(g, PAL_CLUT_ID, "CLUT Rust Decay", 30, 480, "Rust Wash")
    n_tape = _pal_node(g, PAL_CLUT_ID, "CLUT Caution Ochre", 30, 570, "Caution Tape")
    n_ink = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 660, "Seam Dark")
    n_ink_s = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 750, "Soft Seam")

    n_panel = create_node(
        "HospitalDoorPanel",
        360,
        120,
        name,
        style=style,
        frame_ratio=0.075,
        rust_amount=0.65,
        caution_tape=caution_tape,
        cross_hatching=False,
        seed=seed,
    )
    n_ao = create_node("CallSubGraph", 640, 120, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_fin = create_node(
        "CallSubGraph",
        880,
        120,
        "PSX RGB555 24c" if use_rgb555 else "PSX 16c CLUT",
        subgraph_id=SUB_RGB555_ID if use_rgb555 else SUB_CLUT_ID,
    )
    n_out = create_node("Output", 1120, 120, "Final Output")

    for n in (n_panel, n_ao, n_fin, n_out):
        g.add_node(n)

    g.connect(n_door.id, "out", n_panel.id, "door_base")
    g.connect(n_sh.id, "out", n_panel.id, "door_shadow")
    g.connect(n_frame.id, "out", n_panel.id, "frame_color")
    g.connect(n_metal.id, "out", n_panel.id, "metal_color")
    g.connect(n_glass.id, "out", n_panel.id, "glass_color")
    g.connect(n_rust.id, "out", n_panel.id, "rust_color")
    g.connect(n_tape.id, "out", n_panel.id, "tape_color")
    g.connect(n_ink.id, "out", n_panel.id, "ink")
    g.connect(n_ink_s.id, "out", n_panel.id, "ink_soft")

    g.connect(n_panel.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


def _build_storage_crate_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_wood_crate", name="HospitalStorageCratePSX", width=64, height=64, folder="woodwork")
    n_base = _pal_node(g, PAL_CLUT_ID, "CLUT Rust Decay", 30, 40, "Crate Wood")
    n_light = _pal_node(g, PAL_ACCENTS_ID, "Rail Wood", 30, 130, "Wood Highlight")
    n_dark = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Rust", 30, 220, "Wood Shadow")
    n_iron = _pal_node(g, PAL_CLUT_ID, "CLUT Steel Slate", 30, 310, "Corner Brackets")
    n_ink = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 400, "Seam Dark")
    n_ink_s = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 490, "Soft Seam")

    n_crate = create_node(
        "MedievalTimberPanel",
        340,
        100,
        "64px Supply Crate",
        style="CrateZBrace",
        frame_width=52,
        slats=4,
        iron_hardware=True,
        cross_hatching=False,
        seed=321,
    )
    n_ao = create_node("CallSubGraph", 620, 100, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_clut = create_node("CallSubGraph", 860, 100, "PSX 16c CLUT", subgraph_id=SUB_CLUT_ID)
    n_out = create_node("Output", 1100, 100, "Final Output")

    for n in (n_crate, n_ao, n_clut, n_out):
        g.add_node(n)

    g.connect(n_base.id, "out", n_crate.id, "wood_base")
    g.connect(n_light.id, "out", n_crate.id, "wood_light")
    g.connect(n_dark.id, "out", n_crate.id, "wood_dark")
    g.connect(n_iron.id, "out", n_crate.id, "iron_base")
    g.connect(n_light.id, "out", n_crate.id, "brass_base")
    g.connect(n_ink.id, "out", n_crate.id, "ink")
    g.connect(n_ink_s.id, "out", n_crate.id, "ink_soft")

    g.connect(n_crate.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_clut.id, "color")
    g.connect(n_clut.id, "color", n_out.id, "in")
    return g


# ---------------------------------------------------------------------------
# METALWORK & INDUSTRIAL (4 native PSX textures)
# ---------------------------------------------------------------------------

def _build_rusted_steel_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_metal_steel", name="HospitalRustedSteelPSX", width=128, height=128, folder="metalwork")
    n_dark = _pal_node(g, PAL_CLUT_ID, "CLUT Deep Slate", 30, 30, "Steel Shadow")
    n_mid = _pal_node(g, PAL_CLUT_ID, "CLUT Steel Slate", 30, 120, "Steel Mid")
    n_hi = _pal_node(g, PAL_CLUT_ID, "CLUT Aged Ivory", 30, 210, "Steel Edge")
    n_rust = _pal_node(g, PAL_CLUT_ID, "CLUT Rust Decay", 30, 310, "Rust Corrosion")
    n_ink = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 400, "Seam Dark")
    n_ink_s = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 490, "Soft Seam")

    n_grid = create_node("BrickGrid", 260, 60, "2x2 Steel Plates", columns=2, rows=2, row_offset=0.0, mortar=0.05, bevel=0.18, variation=0.25, seed=401)
    n_bev = create_node("BevelRelief", 480, 60, "Plate Relief", azimuth=135.0, elevation=40.0, strength=4.5, ambient=0.34)
    n_ramp = create_node("ColorRamp", 700, 60, "Cold Steel Tone", mid_pos=0.48)
    n_iron = create_node(
        "IronReinforcement",
        920,
        60,
        "Bolted Rim & Rivets",
        style="BorderFramed",
        columns=2,
        rows=2,
        strap_width=24,
        rivet_spacing=64,
        rivet_radius=6,
        bevel_width=4,
        chip_bevels=True,
        cross_hatching=False,
        seed=401,
    )
    n_rn = create_node("FBMNoise", 700, 300, "Corrosion Noise", frequency=5, octaves=5, persistence=0.60, seed=405)
    n_rm = create_node("Levels", 920, 300, "Rust Mask", in_min=0.45, in_max=0.75, contrast=1.25)
    n_blend = create_node("Blend", 1160, 100, "Apply Dithered Rust", mode="Multiply", opacity=0.78)
    n_ao = create_node("CallSubGraph", 1380, 100, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_clut = create_node("CallSubGraph", 1600, 100, "PSX 16c CLUT", subgraph_id=SUB_CLUT_ID)
    n_out = create_node("Output", 1820, 100, "Final Output")

    for n in (n_grid, n_bev, n_ramp, n_iron, n_rn, n_rm, n_blend, n_ao, n_clut, n_out):
        g.add_node(n)

    g.connect(n_grid.id, "out", n_bev.id, "in")
    g.connect(n_bev.id, "out", n_ramp.id, "in")
    g.connect(n_dark.id, "out", n_ramp.id, "color_low")
    g.connect(n_mid.id, "out", n_ramp.id, "color_mid")
    g.connect(n_hi.id, "out", n_ramp.id, "color_high")

    g.connect(n_ramp.id, "out", n_iron.id, "bg")
    g.connect(n_mid.id, "out", n_iron.id, "iron_base")
    g.connect(n_hi.id, "out", n_iron.id, "iron_light")
    g.connect(n_dark.id, "out", n_iron.id, "iron_dark")
    g.connect(n_ink.id, "out", n_iron.id, "ink")
    g.connect(n_ink_s.id, "out", n_iron.id, "ink_soft")

    g.connect(n_rn.id, "out", n_rm.id, "in")
    g.connect(n_iron.id, "out", n_blend.id, "a")
    g.connect(n_rust.id, "out", n_blend.id, "b")
    g.connect(n_rm.id, "out", n_blend.id, "mask")
    g.connect(n_blend.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_clut.id, "color")
    g.connect(n_clut.id, "color", n_out.id, "in")
    return g


def _build_cable_cluster_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_metal_cables", name="HospitalCableClusterPSX", width=128, height=128, folder="metalwork")
    n_sh = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 40, "Backplate")
    n_cab = _pal_node(g, PAL_CLUT_ID, "CLUT Deep Slate", 30, 140, "Cable Sheath")
    n_spk = _pal_node(g, PAL_CLUT_ID, "CLUT Arcane Cyan", 30, 240, "Network Spark")
    n_ink = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 340, "Void Dark")
    n_ink_s = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 440, "Soft Seam")

    n_cables = create_node(
        "HospitalCeilingGrid",
        340,
        120,
        "Cursed Network Cables",
        style="CableTendrils",
        cable_density=10,
        seed=412,
    )
    n_clut = create_node("CallSubGraph", 620, 120, "PSX 16c CLUT", subgraph_id=SUB_CLUT_ID)
    n_out = create_node("Output", 880, 120, "Final Output")

    for n in (n_cables, n_clut, n_out):
        g.add_node(n)

    g.connect(n_sh.id, "out", n_cables.id, "panel_shadow")
    g.connect(n_cab.id, "out", n_cables.id, "cable_color")
    g.connect(n_spk.id, "out", n_cables.id, "spark_color")
    g.connect(n_ink.id, "out", n_cables.id, "ink")
    g.connect(n_ink_s.id, "out", n_cables.id, "ink_soft")

    g.connect(n_cables.id, "out", n_clut.id, "color")
    g.connect(n_clut.id, "color", n_out.id, "in")
    return g


def _build_fluorescent_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_metal_light", name="HospitalFluorescentLightPSX", width=128, height=64, folder="metalwork")
    n_frame = _pal_node(g, PAL_ACCENTS_ID, "Steel Frame", 30, 40, "Housing")
    n_mint = _pal_node(g, PAL_ACCENTS_ID, "Fluorescent Mint", 30, 140, "Lit Tube")
    n_dim = _pal_node(g, PAL_CLUT_ID, "CLUT Plaster Sage", 30, 240, "Flickering Tube")
    n_ink = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 340, "Void Dark")

    n_bg = create_node("NoiseLayer", 260, 40, "Grimy Housing", variance=0.10, seed=420)
    n_trough = create_node("DrawRectangle", 480, 60, "Light Trough", cx=0.5, cy=0.5, rect_w=0.88, rect_h=0.68, corner_radius=0.0, filled=True, fill_color=(24, 32, 32), outline_width=2, outline_color=CLUT_MAP["CLUT Void Shadow"])
    n_t1 = create_node("DrawRectangle", 700, 60, "Active Tube", cx=0.5, cy=0.36, rect_w=0.80, rect_h=0.18, corner_radius=0.0, filled=True, fill_color=ACCENT_MAP["Fluorescent Mint"], outline_width=1, outline_color=CLUT_MAP["CLUT Void Shadow"])
    n_t2 = create_node("DrawRectangle", 920, 60, "Dimmed Tube", cx=0.5, cy=0.64, rect_w=0.80, rect_h=0.18, corner_radius=0.0, filled=True, fill_color=CLUT_MAP["CLUT Plaster Sage"], outline_width=1, outline_color=CLUT_MAP["CLUT Void Shadow"])
    n_blur = create_node("GaussianBlur", 920, 240, "Tube Bloom", radius_x=3.5, radius_y=3.5)
    n_scr = create_node("Blend", 1160, 80, "Screen Glow", mode="Screen", opacity=0.65)
    n_dith = create_node("CallSubGraph", 1380, 80, "PSX RGB555 24c", subgraph_id=SUB_RGB555_ID)
    n_out = create_node("Output", 1600, 80, "Final Output")

    for n in (n_bg, n_trough, n_t1, n_t2, n_blur, n_scr, n_dith, n_out):
        g.add_node(n)

    g.connect(n_frame.id, "out", n_bg.id, "base_color")
    g.connect(n_bg.id, "out", n_trough.id, "in")
    g.connect(n_ink.id, "out", n_trough.id, "outline_color")
    g.connect(n_trough.id, "out", n_t1.id, "in")
    g.connect(n_mint.id, "out", n_t1.id, "fill_color")
    g.connect(n_ink.id, "out", n_t1.id, "outline_color")
    g.connect(n_t1.id, "out", n_t2.id, "in")
    g.connect(n_dim.id, "out", n_t2.id, "fill_color")
    g.connect(n_ink.id, "out", n_t2.id, "outline_color")

    g.connect(n_t2.id, "out", n_blur.id, "input")
    g.connect(n_t2.id, "out", n_scr.id, "a")
    g.connect(n_blur.id, "out", n_scr.id, "b")
    g.connect(n_scr.id, "out", n_dith.id, "color")
    g.connect(n_dith.id, "color", n_out.id, "in")
    return g


# ---------------------------------------------------------------------------
# PROPS, FABRICS & MEDICAL TECH (5 native PSX textures)
# ---------------------------------------------------------------------------

def _build_bed_linen_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_prop_linen", name="HospitalBedLinenPSX", width=128, height=128, folder="props")
    n_sh = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Shadow", 30, 30, "Fold Shadow")
    n_blue = _pal_node(g, PAL_ACCENTS_ID, "Linen Slate Blue", 30, 120, "Blanket Blue")
    n_hi = _pal_node(g, PAL_CLUT_ID, "CLUT Ceramic Light", 30, 210, "Fold Highlight")
    n_ichor = _pal_node(g, PAL_CLUT_ID, "CLUT Deep Ichor", 30, 310, "Deep Stain")
    n_blood = _pal_node(g, PAL_CLUT_ID, "CLUT Dried Blood", 30, 400, "Dried Blood")
    n_rust = _pal_node(g, PAL_CLUT_ID, "CLUT Rust Decay", 30, 490, "Stain Halo")

    n_f = create_node("FBMNoise", 260, 60, "Cloth Folds", frequency=4, octaves=4, persistence=0.54, seed=502)
    n_w = create_node("DomainWarp", 480, 60, "Draped Warp", strength=0.065, frequency=3, seed=503)
    n_ramp = create_node("ColorRamp", 700, 60, "Blanket Tone", mid_pos=0.48)
    n_rel = create_node("BevelRelief", 700, 240, "Fold Shading", azimuth=135.0, elevation=36.0, strength=4.2, ambient=0.45)
    n_fb = create_node("Blend", 940, 80, "Shade Blanket", mode="Multiply", opacity=0.46)

    n_bn = create_node("FBMNoise", 480, 420, "Blood Stain Field", frequency=3, octaves=4, seed=506)
    n_bm = create_node("Levels", 700, 420, "Stain Mask", in_min=0.58, in_max=0.72, contrast=1.5)
    n_bc = create_node("ColorRamp", 940, 420, "Blood Tone", mid_pos=0.50)

    n_comp = create_node("Blend", 1160, 100, "Composite Stain", mode="Mix", opacity=0.88)
    n_dith = create_node("CallSubGraph", 1380, 100, "PSX RGB555 24c", subgraph_id=SUB_RGB555_ID)
    n_out = create_node("Output", 1600, 100, "Final Output")

    for n in (n_f, n_w, n_ramp, n_rel, n_fb, n_bn, n_bm, n_bc, n_comp, n_dith, n_out):
        g.add_node(n)

    g.connect(n_f.id, "out", n_w.id, "in")
    g.connect(n_w.id, "out", n_ramp.id, "in")
    g.connect(n_sh.id, "out", n_ramp.id, "color_low")
    g.connect(n_blue.id, "out", n_ramp.id, "color_mid")
    g.connect(n_hi.id, "out", n_ramp.id, "color_high")

    g.connect(n_w.id, "out", n_rel.id, "in")
    g.connect(n_ramp.id, "out", n_fb.id, "a")
    g.connect(n_rel.id, "out", n_fb.id, "b")

    g.connect(n_bn.id, "out", n_bm.id, "in")
    g.connect(n_bn.id, "out", n_bc.id, "in")
    g.connect(n_ichor.id, "out", n_bc.id, "color_low")
    g.connect(n_blood.id, "out", n_bc.id, "color_mid")
    g.connect(n_rust.id, "out", n_bc.id, "color_high")

    g.connect(n_fb.id, "out", n_comp.id, "a")
    g.connect(n_bc.id, "out", n_comp.id, "b")
    g.connect(n_bm.id, "out", n_comp.id, "mask")
    g.connect(n_comp.id, "out", n_dith.id, "color")
    g.connect(n_dith.id, "color", n_out.id, "in")
    return g


def _build_broken_window_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_prop_window", name="HospitalBrokenWindowPSX", width=128, height=128, folder="props")
    n_frame = _pal_node(g, PAL_ACCENTS_ID, "Steel Frame", 30, 30, "Steel Frame")
    n_f_hi = _pal_node(g, PAL_CLUT_ID, "CLUT Steel Slate", 30, 120, "Frame Highlight")
    n_f_dk = _pal_node(g, PAL_CLUT_ID, "CLUT Deep Slate", 30, 210, "Frame Shadow")
    n_glass = _pal_node(g, PAL_ACCENTS_ID, "Glass Slate", 30, 300, "Glass Base")
    n_g_hi = _pal_node(g, PAL_CLUT_ID, "CLUT Arcane Cyan", 30, 390, "Glass Sheen")
    n_g_sh = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 480, "Glass Void")
    n_ink = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 570, "Seam Dark")

    n_win = create_node(
        "TavernWindowMullion",
        340,
        120,
        "Observation Window",
        style="Grid",
        panes_x=2,
        panes_y=2,
        frame_width=36,
        mullion_width=16,
        sheen_strength=0.62,
        seed=511,
    )
    n_ao = create_node("CallSubGraph", 620, 120, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_clut = create_node("CallSubGraph", 860, 120, "PSX 16c CLUT", subgraph_id=SUB_CLUT_ID)
    n_out = create_node("Output", 1100, 120, "Final Output")

    for n in (n_win, n_ao, n_clut, n_out):
        g.add_node(n)

    g.connect(n_frame.id, "out", n_win.id, "wood_base")
    g.connect(n_f_hi.id, "out", n_win.id, "wood_light")
    g.connect(n_f_dk.id, "out", n_win.id, "wood_dark")
    g.connect(n_glass.id, "out", n_win.id, "glass_base")
    g.connect(n_g_hi.id, "out", n_win.id, "glass_highlight")
    g.connect(n_g_sh.id, "out", n_win.id, "glass_shadow")
    g.connect(n_ink.id, "out", n_win.id, "ink")

    g.connect(n_win.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_clut.id, "color")
    g.connect(n_clut.id, "color", n_out.id, "in")
    return g


def _build_monitor_psx(tex_id: str, name: str, style: str, seed: int) -> TextureGraph:
    g = TextureGraph(id=tex_id, name=name, width=64, height=64, folder="props")
    n_bezel = _pal_node(g, PAL_ACCENTS_ID, "Steel Frame", 30, 40, "CRT Bezel")
    n_bg = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 140, "Screen Void")
    n_cyan = _pal_node(g, PAL_CLUT_ID, "CLUT Arcane Cyan", 30, 240, "Phosphor Cyan")
    n_mag = _pal_node(g, PAL_ACCENTS_ID, "Glitch Magenta", 30, 340, "Glitch Magenta")
    n_ink = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 440, "Seam Dark")

    n_mon = create_node(
        "HospitalMonitorScreen",
        340,
        120,
        name,
        style=style,
        bezel_ratio=0.10,
        glitch_intensity=0.72,
        cracks=5,
        scanlines=True,
        seed=seed,
    )
    n_dith = create_node("CallSubGraph", 620, 120, "PSX RGB555 24c", subgraph_id=SUB_RGB555_ID)
    n_out = create_node("Output", 880, 120, "Final Output")

    for n in (n_mon, n_dith, n_out):
        g.add_node(n)

    g.connect(n_bezel.id, "out", n_mon.id, "bezel_color")
    g.connect(n_bg.id, "out", n_mon.id, "screen_bg")
    g.connect(n_cyan.id, "out", n_mon.id, "glow_primary")
    g.connect(n_mag.id, "out", n_mon.id, "glow_glitch")
    g.connect(n_ink.id, "out", n_mon.id, "ink")

    g.connect(n_mon.id, "out", n_dith.id, "color")
    g.connect(n_dith.id, "color", n_out.id, "in")
    return g


def _build_chart_board_psx() -> TextureGraph:
    g = TextureGraph(id="tex_psx_prop_charts", name="HospitalChartBoardPSX", width=128, height=128, folder="props")
    n_w_base = _pal_node(g, PAL_CLUT_ID, "CLUT Rust Decay", 30, 30, "Frame Wood")
    n_w_hi = _pal_node(g, PAL_CLUT_ID, "CLUT Caution Ochre", 30, 120, "Frame Light")
    n_w_dk = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Rust", 30, 210, "Frame Dark")
    n_back = _pal_node(g, PAL_CLUT_ID, "CLUT Dark Sage", 30, 300, "Board Back")
    n_paper = _pal_node(g, PAL_CLUT_ID, "CLUT Ceramic Light", 30, 390, "Chart Paper")
    n_pin = _pal_node(g, PAL_CLUT_ID, "CLUT Dried Blood", 30, 480, "Red Stamp")
    n_ink = _pal_node(g, PAL_CLUT_ID, "CLUT Void Shadow", 30, 570, "Seam Dark")

    n_board = create_node(
        "TavernNoticeBoard",
        340,
        120,
        "Nurse Chart Board",
        frame_width=34,
        paper_count=6,
        seed=540,
    )
    n_ao = create_node("CallSubGraph", 620, 120, "PSX Grime & AO", subgraph_id=SUB_GRIME_ID)
    n_clut = create_node("CallSubGraph", 860, 120, "PSX 16c CLUT", subgraph_id=SUB_CLUT_ID)
    n_out = create_node("Output", 1100, 120, "Final Output")

    for n in (n_board, n_ao, n_clut, n_out):
        g.add_node(n)

    g.connect(n_w_base.id, "out", n_board.id, "wood_base")
    g.connect(n_w_hi.id, "out", n_board.id, "wood_light")
    g.connect(n_w_dk.id, "out", n_board.id, "wood_dark")
    g.connect(n_back.id, "out", n_board.id, "board_back")
    g.connect(n_paper.id, "out", n_board.id, "parchment")
    g.connect(n_pin.id, "out", n_board.id, "wax_seal")
    g.connect(n_ink.id, "out", n_board.id, "ink")

    g.connect(n_board.id, "out", n_ao.id, "color")
    g.connect(n_ao.id, "color", n_clut.id, "color")
    g.connect(n_clut.id, "color", n_out.id, "in")
    return g


def build_hospital_psx_project() -> Project:
    load_node_modules(include_paid=True)
    palettes = _build_palettes()

    project = Project(
        name="HospitalPSX",
        palettes=palettes,
        active_palette_id=PAL_CLUT_ID,
    )

    graphs: List[TextureGraph] = [
        # Reusable PSX Subgraphs
        _build_sub_clut_dither(),
        _build_sub_rgb555_dither(),
        _build_sub_grime_ao(),
        # Floors (128x128)
        _build_floor_linoleum_psx(),
        _build_floor_bloody_psx(),
        _build_floor_stairs_psx(),
        _build_floor_pediatric_psx(),
        _build_floor_sigil_psx(),
        # Walls & Ceilings (128x128 & 256x128)
        _build_wall_corridor_psx(),
        _build_wall_pediatric_psx(),
        _build_wall_operating_psx(),
        _build_wall_plaster_psx(),
        _build_ceiling_psx("tex_psx_ceil_acoustic", "HospitalCeilingAcousticPSX", "AcousticStained", seed=241),
        _build_ceiling_psx("tex_psx_ceil_breach", "HospitalCeilingBreachPSX", "CableBreach", seed=242),
        # Woodwork & Doors (64x64, 128x128, 128x256)
        _build_wood_nurse_desk_psx(),
        _build_door_psx("tex_psx_door_patient", "HospitalPatientDoorPSX", "woodwork", 128, 256, "SingleWardDoor", "CLUT Plaster Sage", False, False, seed=310),
        _build_door_psx("tex_psx_door_operating", "HospitalDoubleDoorPSX", "woodwork", 128, 128, "DoubleOperatingDoor", "CLUT Ceramic Light", False, False, seed=311),
        _build_storage_crate_psx(),
        # Metalwork & Industrial (128x128 & 128x64)
        _build_door_psx("tex_psx_metal_elevator", "HospitalElevatorDoorsPSX", "metalwork", 128, 128, "ElevatorCautionDoors", "CLUT Steel Slate", True, True, seed=410),
        _build_rusted_steel_psx(),
        _build_cable_cluster_psx(),
        _build_fluorescent_psx(),
        # Props & Medical Tech (64x64 & 128x128)
        _build_bed_linen_psx(),
        _build_broken_window_psx(),
        _build_monitor_psx("tex_psx_mon_ecg", "HospitalMonitorECGPSX", "VitalECGGlitch", seed=520),
        _build_monitor_psx("tex_psx_mon_mri", "HospitalMonitorMRIPSX", "MRIDiagnosticScan", seed=521),
        _build_chart_board_psx(),
    ]

    for g in graphs:
        project.add_texture(g)

    project.active_texture_id = "tex_psx_wall_corridor"
    project.selected_folder = "walls"

    top_level_ids = [t.id for t in project.textures if not t.is_subgraph]
    project.add_render_job(
        ProjectRenderJob(
            id="job_hospital_psx_all",
            name="Export All Hospital PSX Textures",
            texture_ids=top_level_ids,
            output_format="PNG",
            start_time=0.0,
            end_time=0.0,
            fps=30,
            enabled=True,
            override_width=None,
            override_height=None,
            sub_directory=False,
        )
    )
    return project


def main() -> None:
    proj = build_hospital_psx_project()
    out_path = _REPO_ROOT / "projects" / "HospitalPSX.txproj"
    proj.save_to_file(out_path)
    top_count = sum(1 for t in proj.textures if not t.is_subgraph)
    sub_count = sum(1 for t in proj.textures if t.is_subgraph)
    print(f"[OK] Saved {out_path} ({top_count} top-level PSX textures, {sub_count} subgraphs, {len(proj.palettes)} palettes)")


if __name__ == "__main__":
    main()
