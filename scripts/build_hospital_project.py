#!/usr/bin/env python3
"""
Programmatic builder for projects/Hospital.txproj — "The Cursed Network:
Floor 2 (General Inpatient & Pediatric Ward)" in an anime hand-drawn gothic
dark fantasy style, derived from ref/Hospital/HospitalTopDown2F.jpeg and
ref/Hospital/Hospital3DConcepts.jpeg.

Usage:
    python scripts/build_hospital_project.py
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


PAL_PRIMARY_ID = "pal_hospital_primary"
PAL_ACCENTS_ID = "pal_hospital_accents"

SUB_WEATHER_ID = "sub_gothic_weather_finish"
SUB_INK_ID = "sub_gothic_ink_finish"
SUB_BLOOD_ID = "sub_blood_grime_overlay"


# Exact extracted swatches from ref/Hospital/HospitalTopDown2F.jpeg & Hospital3DConcepts.jpeg
PRIMARY_SWATCHES: List[Tuple[str, RGB]] = [
    ("Gothic Ink", (14, 15, 20)),
    ("Deep Shadow", (25, 28, 27)),
    ("Dark Midtone", (68, 73, 69)),
    ("Base Midtone", (109, 112, 100)),
    ("Bevel Light", (154, 165, 156)),
    ("Highlight Trim", (192, 200, 188)),
]

ACCENT_SWATCHES: List[Tuple[str, RGB]] = [
    ("Gothic Ink", (18, 21, 26)),
    ("Soft Ink", (46, 52, 58)),
    ("Dried Blood", (125, 34, 31)),
    ("Deep Ichor", (46, 18, 20)),
    ("Rust Decay", (125, 77, 49)),
    ("Ceramic Ivory", (210, 214, 198)),
    ("Tile Shadow", (144, 152, 140)),
    ("Plaster Sage", (162, 174, 154)),
    ("Plaster Shadow", (102, 114, 104)),
    ("Linen Slate Blue", (108, 137, 153)),
    ("Hazard Caution", (218, 178, 56)),
    ("Fluorescent Mint", (216, 240, 190)),
    ("MRI Arcane Cyan", (100, 218, 224)),
    ("Glitch Magenta", (224, 96, 126)),
    ("Occult Sigil Rose", (226, 130, 112)),
    ("Pediatric Sky", (143, 182, 194)),
    ("Pediatric Meadow", (145, 176, 136)),
    ("Pediatric Sun", (228, 196, 104)),
    ("Pediatric Coral", (212, 130, 126)),
    ("Hospital Rail Wood", (134, 98, 72)),
    ("Steel Frame", (78, 86, 84)),
    ("Glass Slate", (98, 128, 132)),
]

ACCENT_MAP: Dict[str, RGB] = dict(ACCENT_SWATCHES)
PRIMARY_MAP: Dict[str, RGB] = dict(PRIMARY_SWATCHES)


def _pal_node(
    graph: TextureGraph,
    palette_id: str,
    color_name: str,
    x: float,
    y: float,
    title: str | None = None,
):
    fallback = ACCENT_MAP.get(color_name) or PRIMARY_MAP.get(color_name) or (128, 128, 128)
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
            id=PAL_PRIMARY_ID,
            name="Cursed Hospital Primary",
            colors=[PaletteColor(name=n, color=c) for n, c in PRIMARY_SWATCHES],
        ),
        ProjectPalette(
            id=PAL_ACCENTS_ID,
            name="Cursed Hospital Accents",
            colors=[PaletteColor(name=n, color=c) for n, c in ACCENT_SWATCHES],
        ),
    ]

    # Attach curated built-in biome themes from ref/palette_*.json for non-destructive theme swapping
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
# Reusable Style Subgraphs (_subgraphs/)
# ---------------------------------------------------------------------------

def _build_sub_weather_finish() -> TextureGraph:
    """Gentle anime dark-fantasy paper tooth & shadow cross-hatching for already-inked paid nodes."""
    g = TextureGraph(
        id=SUB_WEATHER_ID,
        name="GothicWeatherFinish",
        width=512,
        height=512,
        folder="_subgraphs",
        is_subgraph=True,
    )
    s_in = create_node("SubGraphInput", 40, 120, "SubGraph Input")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 40, 310, "Gothic Ink")
    n_hatch = create_node(
        "CrossHatch",
        300,
        100,
        "Shadow Cross-Hatch",
        density=44,
        angle=45.0,
        flow_align=0.35,
        levels=2,
        threshold=0.36,
        line_width=0.32,
        wobble=0.26,
        composite=True,
        opacity=0.28,
        seed=81,
    )
    n_paper = create_node(
        "PaperGrain",
        560,
        100,
        "Tactile Paper Tooth",
        grain_strength=0.13,
        fiber_scale=12,
        ink_bleed=0.12,
        vignette=0.0,
        tint_amount=0.04,
        seed=108,
    )
    s_out = create_node("SubGraphOutput", 820, 120, "SubGraph Output")

    for n in (s_in, n_hatch, n_paper, s_out):
        g.add_node(n)

    g.connect(s_in.id, "color", n_hatch.id, "in")
    g.connect(n_ink.id, "out", n_hatch.id, "ink_color")
    g.connect(n_hatch.id, "out", n_paper.id, "in")
    g.connect(n_paper.id, "out", s_out.id, "color")
    g.connect(s_in.id, "mask", s_out.id, "mask")
    g.add_comment(GraphComment(id="cmt_sub_w", text="Shared tile-safe finishing pass (vignette=0.0)", x=290, y=20))
    return g


def _build_sub_ink_finish() -> TextureGraph:
    """Full anime hand-drawn NPR stack (Kuwahara -> Quantize -> CrossHatch -> XDoGLines -> PaperGrain)."""
    g = TextureGraph(
        id=SUB_INK_ID,
        name="GothicInkFinish",
        width=512,
        height=512,
        folder="_subgraphs",
        is_subgraph=True,
    )
    s_in = create_node("SubGraphInput", 40, 120, "SubGraph Input")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 40, 320, "Gothic Ink")
    n_kuw = create_node("Kuwahara", 270, 100, "Painterly Planes", radius=2, sharpness=9.0, mix=0.65)
    n_quant = create_node("Quantize", 500, 100, "Cel Value Banding", mode="Luminance", levels=5, softness=0.22, dither=0.04, mix=0.68)
    n_hatch = create_node(
        "CrossHatch",
        740,
        100,
        "Ink Hatching",
        density=46,
        angle=45.0,
        flow_align=0.40,
        levels=2,
        threshold=0.42,
        line_width=0.34,
        wobble=0.28,
        composite=True,
        opacity=0.38,
        seed=73,
    )
    n_xdog = create_node(
        "XDoGLines",
        980,
        100,
        "Hand-Inked Contours",
        sigma=1.15,
        k_ratio=1.6,
        tau=0.98,
        epsilon=-0.01,
        phi=20.0,
        wobble=0.0025,
        composite=True,
        opacity=0.62,
        seed=42,
    )
    n_paper = create_node(
        "PaperGrain",
        1220,
        100,
        "Paper Tooth",
        grain_strength=0.14,
        fiber_scale=12,
        ink_bleed=0.15,
        vignette=0.0,
        tint_amount=0.05,
        seed=108,
    )
    s_out = create_node("SubGraphOutput", 1460, 120, "SubGraph Output")

    for n in (s_in, n_kuw, n_quant, n_hatch, n_xdog, n_paper, s_out):
        g.add_node(n)

    g.connect(s_in.id, "color", n_kuw.id, "in")
    g.connect(n_kuw.id, "out", n_quant.id, "in")
    g.connect(n_quant.id, "out", n_hatch.id, "in")
    g.connect(n_ink.id, "out", n_hatch.id, "ink_color")
    g.connect(n_hatch.id, "out", n_xdog.id, "in")
    g.connect(n_ink.id, "out", n_xdog.id, "ink_color")
    g.connect(n_xdog.id, "out", n_paper.id, "in")
    g.connect(n_xdog.id, "mask", n_paper.id, "ink_mask")
    g.connect(n_paper.id, "out", s_out.id, "color")
    g.connect(s_in.id, "mask", s_out.id, "mask")
    g.add_comment(GraphComment(id="cmt_sub_ink", text="Full NPR anime ink pipeline for procedural noise surfaces", x=270, y=20))
    return g


def _build_sub_blood_grime() -> TextureGraph:
    """Reusable dried blood & ichor stain overlay with crisp hand-inked edges."""
    g = TextureGraph(
        id=SUB_BLOOD_ID,
        name="BloodGrimeOverlay",
        width=512,
        height=512,
        folder="_subgraphs",
        is_subgraph=True,
    )
    s_in = create_node("SubGraphInput", 40, 80, "SubGraph Input")
    n_ichor = _pal_node(g, PAL_ACCENTS_ID, "Deep Ichor", 40, 260, "Deep Ichor")
    n_blood = _pal_node(g, PAL_ACCENTS_ID, "Dried Blood", 40, 380, "Dried Blood")
    n_rust = _pal_node(g, PAL_ACCENTS_ID, "Rust Decay", 40, 500, "Rust Decay")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 40, 620, "Gothic Ink")

    n_fbm = create_node("FBMNoise", 260, 260, "Blood Pool Noise", frequency=3, octaves=5, persistence=0.56, seed=913)
    n_warp = create_node("DomainWarp", 480, 260, "Organic Splat Warp", strength=0.09, frequency=4, seed=914)
    n_mask = create_node("Levels", 700, 260, "Cel Splat Mask", in_min=0.58, in_max=0.71, gamma=1.0, contrast=1.55)
    n_ramp = create_node("ColorRamp", 700, 440, "Blood & Rust Tone", mid_pos=0.55)
    n_blend = create_node("Blend", 940, 120, "Composite Blood", mode="Mix", opacity=0.88)
    n_outline = create_node(
        "SobelOutline",
        940,
        320,
        "Splat Ink Edge",
        mode="Luminance",
        pre_blur=0.6,
        strength=2.2,
        threshold=0.18,
        softness=0.12,
        thickness=1,
        composite=False,
        opacity=0.75,
    )
    n_edge_blend = create_node("Blend", 1180, 140, "Ink Stain Border", mode="Mix", opacity=0.65)
    s_out = create_node("SubGraphOutput", 1420, 140, "SubGraph Output")

    for n in (s_in, n_fbm, n_warp, n_mask, n_ramp, n_blend, n_outline, n_edge_blend, s_out):
        g.add_node(n)

    g.connect(n_fbm.id, "out", n_warp.id, "in")
    g.connect(n_warp.id, "out", n_mask.id, "in")
    g.connect(n_warp.id, "out", n_ramp.id, "in")
    g.connect(n_ichor.id, "out", n_ramp.id, "color_low")
    g.connect(n_blood.id, "out", n_ramp.id, "color_mid")
    g.connect(n_rust.id, "out", n_ramp.id, "color_high")

    g.connect(s_in.id, "color", n_blend.id, "a")
    g.connect(n_ramp.id, "out", n_blend.id, "b")
    g.connect(n_mask.id, "out", n_blend.id, "mask")

    g.connect(n_mask.id, "out", n_outline.id, "in")
    g.connect(n_ink.id, "out", n_outline.id, "ink_color")

    g.connect(n_blend.id, "out", n_edge_blend.id, "a")
    g.connect(n_ink.id, "out", n_edge_blend.id, "b")
    g.connect(n_outline.id, "mask", n_edge_blend.id, "mask")

    g.connect(n_edge_blend.id, "out", s_out.id, "color")
    g.connect(s_in.id, "mask", s_out.id, "mask")
    return g


# ---------------------------------------------------------------------------
# FLOORS (5 textures)
# ---------------------------------------------------------------------------

def _build_floor_linoleum_tile() -> TextureGraph:
    g = TextureGraph(id="tex_floor_linoleum", name="HospitalFloorLinoleumTile", width=1024, height=1024, folder="floors")
    n_base = _pal_node(g, PAL_ACCENTS_ID, "Ceramic Ivory", 30, 40, "Tile Base")
    n_light = _pal_node(g, PAL_PRIMARY_ID, "Highlight Trim", 30, 140, "Tile Highlight")
    n_shadow = _pal_node(g, PAL_ACCENTS_ID, "Tile Shadow", 30, 240, "Tile Shadow")
    n_rust = _pal_node(g, PAL_ACCENTS_ID, "Rust Decay", 30, 340, "Grime Tint")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 30, 440, "Gothic Ink")
    n_ink_s = _pal_node(g, PAL_ACCENTS_ID, "Soft Ink", 30, 540, "Soft Ink")

    n_bg = create_node("NoiseLayer", 260, 60, "Linoleum Grain", variance=0.07, seed=101)
    n_grid = create_node(
        "InkedStoneGrid",
        500,
        80,
        "Hospital Floor Tiles (6x6)",
        columns=6,
        rows=6,
        row_shift=0.0,
        mortar_width=3,
        tone_min=0.55,
        tone_max=0.88,
        chip_corners=False,
        seed=101,
    )
    n_grime_n = create_node("FBMNoise", 500, 340, "Damp Water Stains", frequency=3, octaves=5, persistence=0.55, seed=104)
    n_grime_m = create_node("Levels", 740, 340, "Stain Mask", in_min=0.52, in_max=0.78, contrast=1.35)
    n_grime_b = create_node("Blend", 960, 120, "Apply Scuff & Damp", mode="Multiply", opacity=0.38)
    n_fin = create_node("CallSubGraph", 1180, 120, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 1420, 120, "Final Output")

    for n in (n_bg, n_grid, n_grime_n, n_grime_m, n_grime_b, n_fin, n_out):
        g.add_node(n)

    g.connect(n_base.id, "out", n_bg.id, "base_color")
    g.connect(n_bg.id, "out", n_grid.id, "bg")
    g.connect(n_base.id, "out", n_grid.id, "stone_base")
    g.connect(n_light.id, "out", n_grid.id, "stone_light")
    g.connect(n_shadow.id, "out", n_grid.id, "stone_shadow")
    g.connect(n_ink.id, "out", n_grid.id, "ink")
    g.connect(n_ink_s.id, "out", n_grid.id, "ink_soft")

    g.connect(n_grime_n.id, "out", n_grime_m.id, "in")
    g.connect(n_grid.id, "out", n_grime_b.id, "a")
    g.connect(n_rust.id, "out", n_grime_b.id, "b")
    g.connect(n_grime_m.id, "out", n_grime_b.id, "mask")

    g.connect(n_grime_b.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    g.add_comment(GraphComment(id="cmt_fl_lin", text="Primary 1024x1024 seamlessly tileable inpatient/corridor floor", x=480, y=10))
    return g


def _build_floor_bloody_grime() -> TextureGraph:
    g = TextureGraph(id="tex_floor_bloody", name="HospitalFloorBloodyGrime", width=1024, height=1024, folder="floors")
    n_base = _pal_node(g, PAL_ACCENTS_ID, "Ceramic Ivory", 30, 40, "Tile Base")
    n_light = _pal_node(g, PAL_PRIMARY_ID, "Highlight Trim", 30, 140, "Tile Highlight")
    n_shadow = _pal_node(g, PAL_ACCENTS_ID, "Tile Shadow", 30, 240, "Tile Shadow")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 30, 340, "Gothic Ink")
    n_ink_s = _pal_node(g, PAL_ACCENTS_ID, "Soft Ink", 30, 440, "Soft Ink")

    n_bg = create_node("NoiseLayer", 260, 60, "Grimy Tile Noise", variance=0.10, seed=112)
    n_grid = create_node(
        "InkedStoneGrid",
        500,
        80,
        "Corridor Tiles (6x6)",
        columns=6,
        rows=6,
        mortar_width=5,
        tone_min=0.35,
        tone_max=0.72,
        chip_corners=True,
        seed=112,
    )
    n_cracks = create_node("HatchingCracks", 740, 80, "Floor Cracks", ink_color=ACCENT_MAP["Gothic Ink"], hatch_freq=34, hatch_opacity=0.22, cracks=12, seed=115)
    n_blood = create_node("CallSubGraph", 980, 80, "Blood & Ichor Overlay", subgraph_id=SUB_BLOOD_ID)
    n_fin = create_node("CallSubGraph", 1220, 80, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 1460, 80, "Final Output")

    for n in (n_bg, n_grid, n_cracks, n_blood, n_fin, n_out):
        g.add_node(n)

    g.connect(n_base.id, "out", n_bg.id, "base_color")
    g.connect(n_bg.id, "out", n_grid.id, "bg")
    g.connect(n_base.id, "out", n_grid.id, "stone_base")
    g.connect(n_light.id, "out", n_grid.id, "stone_light")
    g.connect(n_shadow.id, "out", n_grid.id, "stone_shadow")
    g.connect(n_ink.id, "out", n_grid.id, "ink")
    g.connect(n_ink_s.id, "out", n_grid.id, "ink_soft")

    g.connect(n_grid.id, "out", n_cracks.id, "in")
    g.connect(n_cracks.id, "out", n_blood.id, "color")
    g.connect(n_blood.id, "color", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


def _build_floor_stairwell_concrete() -> TextureGraph:
    g = TextureGraph(id="tex_floor_stairs", name="HospitalStairwellConcrete", width=512, height=512, folder="floors")
    n_pal = create_node("ThemePalette", 30, 80, "Hospital Palette", palette_id=PAL_PRIMARY_ID, role_blend=1.0)
    n_rust = _pal_node(g, PAL_ACCENTS_ID, "Rust Decay", 30, 320, "Rust Damp")
    n_bg = create_node("NoiseLayer", 270, 60, "Concrete Grain", variance=0.11, seed=121)
    n_steps = create_node(
        "InkedStoneGrid",
        510,
        80,
        "Concrete Stair Treads",
        columns=2,
        rows=8,
        row_shift=0.0,
        mortar_width=5,
        tone_min=0.30,
        tone_max=0.66,
        chip_corners=True,
        seed=121,
    )
    n_damp = create_node("FBMNoise", 510, 320, "Wall-Edge Dampness", frequency=3, octaves=4, seed=124)
    n_blend = create_node("Blend", 760, 100, "Damp Rust Patina", mode="Multiply", opacity=0.35)
    n_crack = create_node("HatchingCracks", 980, 100, "Stair Cracks", ink_color=ACCENT_MAP["Gothic Ink"], hatch_freq=38, hatch_opacity=0.28, cracks=10, seed=125)
    n_fin = create_node("CallSubGraph", 1200, 100, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 1420, 100, "Final Output")

    for n in (n_pal, n_bg, n_steps, n_damp, n_blend, n_crack, n_fin, n_out):
        g.add_node(n)

    g.connect(n_pal.id, "stone_base", n_bg.id, "base_color")
    g.connect(n_bg.id, "out", n_steps.id, "bg")
    g.connect(n_pal.id, "stone_base", n_steps.id, "stone_base")
    g.connect(n_pal.id, "stone_light", n_steps.id, "stone_light")
    g.connect(n_pal.id, "stone_shadow", n_steps.id, "stone_shadow")
    g.connect(n_pal.id, "ink", n_steps.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_steps.id, "ink_soft")

    g.connect(n_steps.id, "out", n_blend.id, "a")
    g.connect(n_rust.id, "out", n_blend.id, "b")
    g.connect(n_damp.id, "out", n_blend.id, "mask")
    g.connect(n_blend.id, "out", n_crack.id, "in")
    g.connect(n_crack.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


def _build_floor_pediatric_chalk() -> TextureGraph:
    g = TextureGraph(id="tex_floor_pediatric", name="HospitalPediatricChalkFloor", width=512, height=512, folder="floors")
    n_base = _pal_node(g, PAL_ACCENTS_ID, "Ceramic Ivory", 30, 40, "Tile Base")
    n_light = _pal_node(g, PAL_PRIMARY_ID, "Highlight Trim", 30, 130, "Tile Light")
    n_shadow = _pal_node(g, PAL_ACCENTS_ID, "Tile Shadow", 30, 220, "Tile Shadow")
    n_sky = _pal_node(g, PAL_ACCENTS_ID, "Pediatric Sky", 30, 320, "Chalk Blue")
    n_sun = _pal_node(g, PAL_ACCENTS_ID, "Pediatric Sun", 30, 410, "Chalk Yellow")
    n_coral = _pal_node(g, PAL_ACCENTS_ID, "Pediatric Coral", 30, 500, "Chalk Coral")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 30, 590, "Gothic Ink")
    n_ink_s = _pal_node(g, PAL_ACCENTS_ID, "Soft Ink", 30, 680, "Soft Ink")

    n_bg = create_node("NoiseLayer", 260, 60, "Base Tile Noise", variance=0.07, seed=131)
    n_grid = create_node(
        "InkedStoneGrid",
        490,
        80,
        "Pediatric Ward Tiles (4x4)",
        columns=4,
        rows=4,
        mortar_width=4,
        tone_min=0.48,
        tone_max=0.84,
        chip_corners=True,
        seed=131,
    )
    n_chalk_n = create_node("FBMNoise", 260, 360, "Chalk Smudge Noise", frequency=4, octaves=4, persistence=0.55, seed=134)
    n_chalk_c = create_node("ColorRamp", 490, 360, "Pastel Chalk Ramp", mid_pos=0.5)
    n_chalk_m = create_node("Levels", 490, 540, "Chalk Patch Mask", in_min=0.55, in_max=0.72, contrast=1.5)
    n_blend = create_node("Blend", 750, 120, "Worn Crayon Scuffs", mode="Mix", opacity=0.45)
    n_fin = create_node("CallSubGraph", 990, 120, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 1230, 120, "Final Output")

    for n in (n_bg, n_grid, n_chalk_n, n_chalk_c, n_chalk_m, n_blend, n_fin, n_out):
        g.add_node(n)

    g.connect(n_base.id, "out", n_bg.id, "base_color")
    g.connect(n_bg.id, "out", n_grid.id, "bg")
    g.connect(n_base.id, "out", n_grid.id, "stone_base")
    g.connect(n_light.id, "out", n_grid.id, "stone_light")
    g.connect(n_shadow.id, "out", n_grid.id, "stone_shadow")
    g.connect(n_ink.id, "out", n_grid.id, "ink")
    g.connect(n_ink_s.id, "out", n_grid.id, "ink_soft")

    g.connect(n_chalk_n.id, "out", n_chalk_c.id, "in")
    g.connect(n_sky.id, "out", n_chalk_c.id, "color_low")
    g.connect(n_sun.id, "out", n_chalk_c.id, "color_mid")
    g.connect(n_coral.id, "out", n_chalk_c.id, "color_high")
    g.connect(n_chalk_n.id, "out", n_chalk_m.id, "in")

    g.connect(n_grid.id, "out", n_blend.id, "a")
    g.connect(n_chalk_c.id, "out", n_blend.id, "b")
    g.connect(n_chalk_m.id, "out", n_blend.id, "mask")
    g.connect(n_blend.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


def _build_floor_occult_sigil() -> TextureGraph:
    """Glowing chalk/blood occult ritual circle on dark hospital tiles (Candle Safe Zone & 3F Stairwell)."""
    g = TextureGraph(id="tex_floor_sigil", name="HospitalOccultSigilFloor", width=512, height=512, folder="floors")
    n_pal = create_node("ThemePalette", 30, 40, "Dark Stone Roles", palette_id=PAL_PRIMARY_ID, role_blend=1.0)
    n_sigil = _pal_node(g, PAL_ACCENTS_ID, "Occult Sigil Rose", 30, 320, "Sigil Glow")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 30, 440, "Dark Backing")

    n_bg = create_node("NoiseLayer", 250, 40, "Floor Noise", variance=0.09, seed=141)
    n_grid = create_node(
        "InkedStoneGrid",
        470,
        40,
        "Cracked Floor Slab",
        columns=4,
        rows=4,
        mortar_width=4,
        tone_min=0.25,
        tone_max=0.52,
        chip_corners=True,
        seed=141,
    )
    # Build glowing occult seal layer on black for additive/screen bloom
    n_black = create_node("ConstantColor", 250, 290, "Black Matte", color=(0, 0, 0))
    n_c1 = create_node("DrawCircle", 470, 290, "Outer Ritual Ring", cx=0.5, cy=0.5, radius=0.40, filled=False, outline_width=5, outline_color=ACCENT_MAP["Occult Sigil Rose"])
    n_c2 = create_node("DrawCircle", 690, 290, "Inner Ritual Ring", cx=0.5, cy=0.5, radius=0.33, filled=False, outline_width=3, outline_color=ACCENT_MAP["Occult Sigil Rose"])
    n_poly1 = create_node("DrawPolygon", 910, 290, "Occult Star Up", cx=0.5, cy=0.5, radius=0.32, sides=3, rotation=-90.0, filled=False, outline_width=4, outline_color=ACCENT_MAP["Occult Sigil Rose"])
    n_poly2 = create_node("DrawPolygon", 1130, 290, "Occult Star Down", cx=0.5, cy=0.5, radius=0.32, sides=3, rotation=90.0, filled=False, outline_width=4, outline_color=ACCENT_MAP["Occult Sigil Rose"])
    n_c3 = create_node("DrawCircle", 1350, 290, "Core Rune Circle", cx=0.5, cy=0.5, radius=0.14, filled=False, outline_width=3, outline_color=ACCENT_MAP["Occult Sigil Rose"])

    n_bloom = create_node("GaussianBlur", 1350, 470, "Ritual Glow Bloom", radius_x=9.0, radius_y=9.0)
    n_add_glow = create_node("Blend", 1580, 320, "Combine Glow & Core", mode="Add", opacity=0.95)
    n_comp = create_node("Blend", 1580, 80, "Project Sigil on Tile", mode="Screen", opacity=0.92)
    n_fin = create_node("CallSubGraph", 1800, 80, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 2020, 80, "Final Output")

    for n in (n_pal, n_bg, n_grid, n_black, n_c1, n_c2, n_poly1, n_poly2, n_c3, n_bloom, n_add_glow, n_comp, n_fin, n_out):
        g.add_node(n)

    g.connect(n_pal.id, "stone_shadow", n_bg.id, "base_color")
    g.connect(n_bg.id, "out", n_grid.id, "bg")
    g.connect(n_pal.id, "stone_shadow", n_grid.id, "stone_base")
    g.connect(n_pal.id, "stone_base", n_grid.id, "stone_light")
    g.connect(n_ink.id, "out", n_grid.id, "stone_shadow")
    g.connect(n_pal.id, "ink", n_grid.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_grid.id, "ink_soft")

    g.connect(n_black.id, "out", n_c1.id, "in")
    g.connect(n_sigil.id, "out", n_c1.id, "outline_color")
    g.connect(n_c1.id, "out", n_c2.id, "in")
    g.connect(n_sigil.id, "out", n_c2.id, "outline_color")
    g.connect(n_c2.id, "out", n_poly1.id, "in")
    g.connect(n_sigil.id, "out", n_poly1.id, "outline_color")
    g.connect(n_poly1.id, "out", n_poly2.id, "in")
    g.connect(n_sigil.id, "out", n_poly2.id, "outline_color")
    g.connect(n_poly2.id, "out", n_c3.id, "in")
    g.connect(n_sigil.id, "out", n_c3.id, "outline_color")

    g.connect(n_c3.id, "out", n_bloom.id, "input")
    g.connect(n_c3.id, "out", n_add_glow.id, "a")
    g.connect(n_bloom.id, "out", n_add_glow.id, "b")

    g.connect(n_grid.id, "out", n_comp.id, "a")
    g.connect(n_add_glow.id, "out", n_comp.id, "b")
    g.connect(n_comp.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


# ---------------------------------------------------------------------------
# WALLS & CEILINGS (6 textures)
# ---------------------------------------------------------------------------

def _build_wall_corridor_tile() -> TextureGraph:
    g = TextureGraph(id="tex_wall_corridor", name="HospitalCorridorWallTile", width=1024, height=1024, folder="walls")
    n_plaster = _pal_node(g, PAL_ACCENTS_ID, "Plaster Sage", 30, 30, "Plaster Base")
    n_pl_sh = _pal_node(g, PAL_ACCENTS_ID, "Plaster Shadow", 30, 120, "Plaster Shadow")
    n_tile = _pal_node(g, PAL_ACCENTS_ID, "Ceramic Ivory", 30, 210, "Ceramic Tile")
    n_t_sh = _pal_node(g, PAL_ACCENTS_ID, "Tile Shadow", 30, 300, "Tile Shadow")
    n_rail = _pal_node(g, PAL_ACCENTS_ID, "Hospital Rail Wood", 30, 390, "Crash Rail")
    n_rust = _pal_node(g, PAL_ACCENTS_ID, "Rust Decay", 30, 480, "Rust & Grime")
    n_blood = _pal_node(g, PAL_ACCENTS_ID, "Dried Blood", 30, 570, "Blood Drip")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 30, 660, "Gothic Ink")
    n_ink_s = _pal_node(g, PAL_ACCENTS_ID, "Soft Ink", 30, 750, "Soft Ink")

    n_bg = create_node("NoiseLayer", 270, 60, "Plaster Grain", variance=0.08, seed=201)
    n_wall = create_node(
        "HospitalTileWall",
        520,
        120,
        "Corridor Tiled Wall",
        style="CorridorTiled",
        tile_cols=10,
        tile_split=0.50,
        rail_height=0.055,
        damage=0.52,
        grime=0.58,
        cross_hatching=True,
        seed=201,
    )
    n_fin = create_node("CallSubGraph", 800, 120, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 1040, 120, "Final Output")

    for n in (n_bg, n_wall, n_fin, n_out):
        g.add_node(n)

    g.connect(n_plaster.id, "out", n_bg.id, "base_color")
    g.connect(n_bg.id, "out", n_wall.id, "bg")
    g.connect(n_plaster.id, "out", n_wall.id, "plaster_base")
    g.connect(n_pl_sh.id, "out", n_wall.id, "plaster_shadow")
    g.connect(n_tile.id, "out", n_wall.id, "tile_base")
    g.connect(n_t_sh.id, "out", n_wall.id, "tile_shadow")
    g.connect(n_rail.id, "out", n_wall.id, "rail_color")
    g.connect(n_rust.id, "out", n_wall.id, "stain_color")
    g.connect(n_blood.id, "out", n_wall.id, "blood_color")
    g.connect(n_ink.id, "out", n_wall.id, "ink")
    g.connect(n_ink_s.id, "out", n_wall.id, "ink_soft")

    g.connect(n_wall.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    g.add_comment(GraphComment(id="cmt_w_cor", text="Hero corridor wall matching top-left 3D concept (tileable horizontally)", x=500, y=20))
    return g


def _build_wall_pediatric_mural() -> TextureGraph:
    g = TextureGraph(id="tex_wall_pediatric", name="HospitalPediatricMuralWall", width=1024, height=1024, folder="walls")
    n_plaster = _pal_node(g, PAL_ACCENTS_ID, "Plaster Sage", 30, 30, "Plaster Base")
    n_pl_sh = _pal_node(g, PAL_ACCENTS_ID, "Plaster Shadow", 30, 120, "Plaster Shadow")
    n_tile = _pal_node(g, PAL_ACCENTS_ID, "Ceramic Ivory", 30, 210, "Outlet Strip")
    n_t_sh = _pal_node(g, PAL_ACCENTS_ID, "Tile Shadow", 30, 300, "Dado Shadow")
    n_rust = _pal_node(g, PAL_ACCENTS_ID, "Rust Decay", 30, 390, "Breach Rust")
    n_blood = _pal_node(g, PAL_ACCENTS_ID, "Dried Blood", 30, 480, "Breach Blood")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 30, 570, "Gothic Ink")
    n_ink_s = _pal_node(g, PAL_ACCENTS_ID, "Soft Ink", 30, 660, "Soft Ink")

    n_wall = create_node(
        "HospitalTileWall",
        380,
        120,
        "Pediatric Mural + Fissures",
        style="PediatricMural",
        damage=0.62,
        grime=0.60,
        cross_hatching=True,
        seed=212,
    )
    n_fin = create_node("CallSubGraph", 680, 120, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 940, 120, "Final Output")

    for n in (n_wall, n_fin, n_out):
        g.add_node(n)

    g.connect(n_plaster.id, "out", n_wall.id, "plaster_base")
    g.connect(n_pl_sh.id, "out", n_wall.id, "plaster_shadow")
    g.connect(n_tile.id, "out", n_wall.id, "tile_base")
    g.connect(n_t_sh.id, "out", n_wall.id, "tile_shadow")
    g.connect(n_rust.id, "out", n_wall.id, "stain_color")
    g.connect(n_blood.id, "out", n_wall.id, "blood_color")
    g.connect(n_ink.id, "out", n_wall.id, "ink")
    g.connect(n_ink_s.id, "out", n_wall.id, "ink_soft")

    g.connect(n_wall.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    g.add_comment(GraphComment(id="cmt_w_ped", text="Pediatric Ward mural ruptured by Cursed Network cable fissures", x=360, y=20))
    return g


def _build_wall_operating_tile() -> TextureGraph:
    g = TextureGraph(id="tex_wall_operating", name="HospitalOperatingWallTile", width=1024, height=1024, folder="walls")
    n_plaster = _pal_node(g, PAL_ACCENTS_ID, "Plaster Sage", 30, 30, "Upper Plaster")
    n_pl_sh = _pal_node(g, PAL_ACCENTS_ID, "Plaster Shadow", 30, 120, "Mold Shadow")
    n_tile = _pal_node(g, PAL_PRIMARY_ID, "Bevel Light", 30, 210, "Clinical Tile")
    n_t_sh = _pal_node(g, PAL_PRIMARY_ID, "Dark Midtone", 30, 300, "Tile Shadow")
    n_rust = _pal_node(g, PAL_ACCENTS_ID, "Rust Decay", 30, 390, "Rust Drips")
    n_blood = _pal_node(g, PAL_ACCENTS_ID, "Dried Blood", 30, 480, "Blood Streaks")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 30, 570, "Gothic Ink")
    n_ink_s = _pal_node(g, PAL_ACCENTS_ID, "Soft Ink", 30, 660, "Soft Ink")

    n_wall = create_node(
        "HospitalTileWall",
        380,
        120,
        "Operating Room Tiled Wall",
        style="OperatingTiled",
        tile_cols=12,
        tile_split=0.76,
        rail_height=0.045,
        damage=0.58,
        grime=0.72,
        cross_hatching=True,
        seed=222,
    )
    n_fin = create_node("CallSubGraph", 680, 120, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 940, 120, "Final Output")

    for n in (n_wall, n_fin, n_out):
        g.add_node(n)

    g.connect(n_plaster.id, "out", n_wall.id, "plaster_base")
    g.connect(n_pl_sh.id, "out", n_wall.id, "plaster_shadow")
    g.connect(n_tile.id, "out", n_wall.id, "tile_base")
    g.connect(n_t_sh.id, "out", n_wall.id, "tile_shadow")
    g.connect(n_rust.id, "out", n_wall.id, "stain_color")
    g.connect(n_blood.id, "out", n_wall.id, "blood_color")
    g.connect(n_ink.id, "out", n_wall.id, "ink")
    g.connect(n_ink_s.id, "out", n_wall.id, "ink_soft")

    g.connect(n_wall.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


def _build_wall_plaster_decay() -> TextureGraph:
    """Peeling sickly sage institutional plaster using basic procedural noise + GothicInkFinish."""
    g = TextureGraph(id="tex_wall_plaster", name="HospitalPlasterDecayWall", width=1024, height=1024, folder="walls")
    n_sh = _pal_node(g, PAL_ACCENTS_ID, "Plaster Shadow", 30, 80, "Exposed Concrete")
    n_mid = _pal_node(g, PAL_ACCENTS_ID, "Plaster Sage", 30, 190, "Painted Plaster")
    n_hi = _pal_node(g, PAL_ACCENTS_ID, "Ceramic Ivory", 30, 300, "Peel Edge Highlight")
    n_rust = _pal_node(g, PAL_ACCENTS_ID, "Rust Decay", 30, 410, "Damp Stain")

    n_fbm = create_node("FBMNoise", 260, 100, "Peeling Plaster Field", frequency=4, octaves=6, persistence=0.54, seed=231)
    n_warp = create_node("DomainWarp", 480, 100, "Organic Flake Warp", strength=0.07, frequency=3, seed=232)
    n_ramp = create_node("ColorRamp", 700, 100, "Plaster Value Ramp", mid_pos=0.45)

    n_stain = create_node("FBMNoise", 480, 320, "Rust/Mold Patches", frequency=3, octaves=4, seed=235)
    n_stain_m = create_node("Levels", 700, 320, "Stain Threshold", in_min=0.56, in_max=0.76, contrast=1.3)
    n_blend = create_node("Blend", 940, 120, "Apply Wall Stains", mode="Multiply", opacity=0.45)

    n_cracks = create_node("HatchingCracks", 1160, 120, "Plaster Cracks", ink_color=ACCENT_MAP["Gothic Ink"], hatch_freq=36, hatch_opacity=0.25, cracks=14, seed=238)
    n_ink_fin = create_node("CallSubGraph", 1380, 120, "Gothic Ink Finish", subgraph_id=SUB_INK_ID)
    n_out = create_node("Output", 1600, 120, "Final Output")

    for n in (n_fbm, n_warp, n_ramp, n_stain, n_stain_m, n_blend, n_cracks, n_ink_fin, n_out):
        g.add_node(n)

    g.connect(n_fbm.id, "out", n_warp.id, "in")
    g.connect(n_warp.id, "out", n_ramp.id, "in")
    g.connect(n_sh.id, "out", n_ramp.id, "color_low")
    g.connect(n_mid.id, "out", n_ramp.id, "color_mid")
    g.connect(n_hi.id, "out", n_ramp.id, "color_high")

    g.connect(n_stain.id, "out", n_stain_m.id, "in")
    g.connect(n_ramp.id, "out", n_blend.id, "a")
    g.connect(n_rust.id, "out", n_blend.id, "b")
    g.connect(n_stain_m.id, "out", n_blend.id, "mask")

    g.connect(n_blend.id, "out", n_cracks.id, "in")
    g.connect(n_cracks.id, "out", n_ink_fin.id, "color")
    g.connect(n_ink_fin.id, "color", n_out.id, "in")
    return g


def _build_ceiling_grid(tex_id: str, name: str, style: str, seed: int) -> TextureGraph:
    g = TextureGraph(id=tex_id, name=name, width=512, height=512, folder="walls")
    n_base = _pal_node(g, PAL_PRIMARY_ID, "Bevel Light", 30, 30, "Acoustic Panel")
    n_sh = _pal_node(g, PAL_PRIMARY_ID, "Dark Midtone", 30, 120, "Panel Shadow")
    n_frame = _pal_node(g, PAL_PRIMARY_ID, "Base Midtone", 30, 210, "T-Bar Frame")
    n_rust = _pal_node(g, PAL_ACCENTS_ID, "Rust Decay", 30, 300, "Water Stain")
    n_cable = _pal_node(g, PAL_PRIMARY_ID, "Deep Shadow", 30, 390, "Cable Color")
    n_spark = _pal_node(g, PAL_ACCENTS_ID, "MRI Arcane Cyan", 30, 480, "Arcane Spark")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 30, 570, "Gothic Ink")
    n_ink_s = _pal_node(g, PAL_ACCENTS_ID, "Soft Ink", 30, 660, "Soft Ink")

    n_ceil = create_node(
        "HospitalCeilingGrid",
        380,
        120,
        name,
        style=style,
        cols=4,
        rows=4,
        breach_ratio=0.30 if style == "CableBreach" else 0.0,
        cable_density=12,
        stain_amount=0.62,
        cross_hatching=True,
        seed=seed,
    )
    n_fin = create_node("CallSubGraph", 680, 120, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 940, 120, "Final Output")

    for n in (n_ceil, n_fin, n_out):
        g.add_node(n)

    g.connect(n_base.id, "out", n_ceil.id, "panel_base")
    g.connect(n_sh.id, "out", n_ceil.id, "panel_shadow")
    g.connect(n_frame.id, "out", n_ceil.id, "frame_color")
    g.connect(n_rust.id, "out", n_ceil.id, "stain_color")
    g.connect(n_cable.id, "out", n_ceil.id, "cable_color")
    g.connect(n_spark.id, "out", n_ceil.id, "spark_color")
    g.connect(n_ink.id, "out", n_ceil.id, "ink")
    g.connect(n_ink_s.id, "out", n_ceil.id, "ink_soft")

    g.connect(n_ceil.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


# ---------------------------------------------------------------------------
# WOODWORK & DOORS (4 textures)
# ---------------------------------------------------------------------------

def _build_wood_nurse_desk() -> TextureGraph:
    g = TextureGraph(id="tex_wood_nurse_desk", name="HospitalNurseDeskWood", width=512, height=512, folder="woodwork")
    n_pal = create_node("ThemePalette", 30, 80, "Hospital Wood Palette", palette_id=PAL_PRIMARY_ID, role_blend=1.0)
    n_bg = create_node("NoiseLayer", 270, 40, "Base Timber Noise", variance=0.08, seed=301)
    n_planks = create_node(
        "StaggeredWoodPlanks",
        510,
        80,
        "Desk & Counter Planks",
        orientation="Horizontal",
        planks=7,
        joints_per_plank=2,
        seam_width=3,
        grain_lines=6,
        nail_heads=False,
        knots_prob=0.25,
        tone_variance=0.35,
        cross_hatching=True,
        seed=301,
    )
    n_fin = create_node("CallSubGraph", 780, 80, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 1040, 80, "Final Output")

    for n in (n_pal, n_bg, n_planks, n_fin, n_out):
        g.add_node(n)

    g.connect(n_pal.id, "wood_base", n_bg.id, "base_color")
    g.connect(n_bg.id, "out", n_planks.id, "bg")
    g.connect(n_pal.id, "wood_base", n_planks.id, "wood_base")
    g.connect(n_pal.id, "wood_light", n_planks.id, "wood_light")
    g.connect(n_pal.id, "wood_dark", n_planks.id, "wood_dark")
    g.connect(n_pal.id, "wood_warm", n_planks.id, "wood_warm")
    g.connect(n_pal.id, "ink", n_planks.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_planks.id, "ink_soft")

    g.connect(n_planks.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


def _build_door(tex_id: str, name: str, folder: str, width: int, height: int, style: str, door_color_name: str, caution_tape: bool, seed: int) -> TextureGraph:
    g = TextureGraph(id=tex_id, name=name, width=width, height=height, folder=folder)
    n_door = _pal_node(g, PAL_ACCENTS_ID, door_color_name, 30, 30, "Door Leaf")
    n_sh = _pal_node(g, PAL_ACCENTS_ID, "Plaster Shadow", 30, 120, "Door Shadow")
    n_frame = _pal_node(g, PAL_ACCENTS_ID, "Steel Frame", 30, 210, "Door Frame")
    n_metal = _pal_node(g, PAL_PRIMARY_ID, "Base Midtone", 30, 300, "Steel Hardware")
    n_glass = _pal_node(g, PAL_ACCENTS_ID, "Glass Slate", 30, 390, "Observation Glass")
    n_rust = _pal_node(g, PAL_ACCENTS_ID, "Rust Decay", 30, 480, "Rust & Grime")
    n_tape = _pal_node(g, PAL_ACCENTS_ID, "Hazard Caution", 30, 570, "Caution Tape")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 30, 660, "Gothic Ink")
    n_ink_s = _pal_node(g, PAL_ACCENTS_ID, "Soft Ink", 30, 750, "Soft Ink")

    n_panel = create_node(
        "HospitalDoorPanel",
        380,
        120,
        name,
        style=style,
        frame_ratio=0.075,
        rust_amount=0.58,
        caution_tape=caution_tape,
        cross_hatching=True,
        seed=seed,
    )
    n_fin = create_node("CallSubGraph", 680, 120, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 940, 120, "Final Output")

    for n in (n_panel, n_fin, n_out):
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

    g.connect(n_panel.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


def _build_storage_crate() -> TextureGraph:
    g = TextureGraph(id="tex_wood_crate", name="HospitalStorageCrate", width=512, height=512, folder="woodwork")
    n_pal = create_node("ThemePalette", 30, 80, "Hospital Palette", palette_id=PAL_PRIMARY_ID, role_blend=1.0)
    n_bg = create_node("NoiseLayer", 270, 40, "Crate Grain", variance=0.08, seed=321)
    n_crate = create_node(
        "MedievalTimberPanel",
        510,
        80,
        "Storage Supply Crate",
        style="CrateZBrace",
        frame_width=44,
        slats=5,
        iron_hardware=True,
        cross_hatching=True,
        seed=321,
    )
    n_fin = create_node("CallSubGraph", 780, 80, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 1040, 80, "Final Output")

    for n in (n_pal, n_bg, n_crate, n_fin, n_out):
        g.add_node(n)

    g.connect(n_pal.id, "wood_base", n_bg.id, "base_color")
    g.connect(n_bg.id, "out", n_crate.id, "bg")
    g.connect(n_pal.id, "wood_base", n_crate.id, "wood_base")
    g.connect(n_pal.id, "wood_light", n_crate.id, "wood_light")
    g.connect(n_pal.id, "wood_dark", n_crate.id, "wood_dark")
    g.connect(n_pal.id, "iron_base", n_crate.id, "iron_base")
    g.connect(n_pal.id, "brass_base", n_crate.id, "brass_base")
    g.connect(n_pal.id, "ink", n_crate.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_crate.id, "ink_soft")

    g.connect(n_crate.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


# ---------------------------------------------------------------------------
# METALWORK & INDUSTRIAL (4 textures)
# ---------------------------------------------------------------------------

def _build_rusted_steel() -> TextureGraph:
    g = TextureGraph(id="tex_metal_rusted_steel", name="HospitalRustedSteel", width=512, height=512, folder="metalwork")
    n_pal = create_node("ThemePalette", 30, 60, "Hospital Iron Palette", palette_id=PAL_PRIMARY_ID, role_blend=1.0)
    n_rust = _pal_node(g, PAL_ACCENTS_ID, "Rust Decay", 30, 340, "Rust Patina")

    n_bg = create_node("NoiseLayer", 260, 40, "Brushed Metal Base", variance=0.09, seed=401)
    n_plates = create_node(
        "InkedStoneGrid",
        490,
        60,
        "Shielded Steel Panels",
        columns=2,
        rows=2,
        mortar_width=4,
        tone_min=0.35,
        tone_max=0.68,
        chip_corners=False,
        seed=401,
    )
    n_iron = create_node(
        "IronReinforcement",
        720,
        60,
        "Bolted Seams & Straps",
        style="BorderFramed",
        columns=2,
        rows=2,
        strap_width=20,
        rivet_spacing=48,
        rivet_radius=4,
        bevel_width=3,
        chip_bevels=True,
        cross_hatching=True,
        seed=401,
    )
    n_rust_n = create_node("FBMNoise", 720, 320, "Rust Corrosion Mask", frequency=4, octaves=5, seed=405)
    n_rust_m = create_node("Levels", 940, 320, "Rust Threshold", in_min=0.54, in_max=0.72, contrast=1.5)
    n_blend = create_node("Blend", 1160, 100, "Apply Rust Streaks", mode="Mix", opacity=0.62)
    n_fin = create_node("CallSubGraph", 1380, 100, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 1600, 100, "Final Output")

    for n in (n_pal, n_bg, n_plates, n_iron, n_rust_n, n_rust_m, n_blend, n_fin, n_out):
        g.add_node(n)

    g.connect(n_pal.id, "iron_base", n_bg.id, "base_color")
    g.connect(n_bg.id, "out", n_plates.id, "bg")
    g.connect(n_pal.id, "iron_base", n_plates.id, "stone_base")
    g.connect(n_pal.id, "iron_light", n_plates.id, "stone_light")
    g.connect(n_pal.id, "iron_dark", n_plates.id, "stone_shadow")
    g.connect(n_pal.id, "ink", n_plates.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_plates.id, "ink_soft")

    g.connect(n_plates.id, "out", n_iron.id, "bg")
    g.connect(n_pal.id, "iron_base", n_iron.id, "iron_base")
    g.connect(n_pal.id, "iron_light", n_iron.id, "iron_light")
    g.connect(n_pal.id, "iron_dark", n_iron.id, "iron_dark")
    g.connect(n_pal.id, "ink", n_iron.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_iron.id, "ink_soft")

    g.connect(n_rust_n.id, "out", n_rust_m.id, "in")
    g.connect(n_iron.id, "out", n_blend.id, "a")
    g.connect(n_rust.id, "out", n_blend.id, "b")
    g.connect(n_rust_m.id, "out", n_blend.id, "mask")
    g.connect(n_blend.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


def _build_cable_cluster() -> TextureGraph:
    g = TextureGraph(id="tex_metal_cables", name="HospitalCableCluster", width=512, height=512, folder="metalwork")
    n_base = _pal_node(g, PAL_PRIMARY_ID, "Dark Midtone", 30, 40, "Backplate")
    n_cable = _pal_node(g, PAL_PRIMARY_ID, "Deep Shadow", 30, 140, "Cable Sheath")
    n_spark = _pal_node(g, PAL_ACCENTS_ID, "MRI Arcane Cyan", 30, 240, "Corrupted Spark")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 30, 340, "Gothic Ink")
    n_ink_s = _pal_node(g, PAL_ACCENTS_ID, "Soft Ink", 30, 440, "Soft Ink")

    n_cables = create_node(
        "HospitalCeilingGrid",
        360,
        120,
        "Cursed Network Cables",
        style="CableTendrils",
        cable_density=14,
        seed=412,
    )
    n_fin = create_node("CallSubGraph", 640, 120, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 900, 120, "Final Output")

    for n in (n_cables, n_fin, n_out):
        g.add_node(n)

    g.connect(n_base.id, "out", n_cables.id, "panel_shadow")
    g.connect(n_cable.id, "out", n_cables.id, "cable_color")
    g.connect(n_spark.id, "out", n_cables.id, "spark_color")
    g.connect(n_ink.id, "out", n_cables.id, "ink")
    g.connect(n_ink_s.id, "out", n_cables.id, "ink_soft")

    g.connect(n_cables.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


def _build_fluorescent_fixture() -> TextureGraph:
    g = TextureGraph(id="tex_metal_fluorescent", name="HospitalFluorescentFixture", width=512, height=512, folder="metalwork")
    n_frame = _pal_node(g, PAL_ACCENTS_ID, "Steel Frame", 30, 40, "Fixture Housing")
    n_mint = _pal_node(g, PAL_ACCENTS_ID, "Fluorescent Mint", 30, 150, "Lit Tube Glow")
    n_dim = _pal_node(g, PAL_ACCENTS_ID, "Plaster Sage", 30, 260, "Flickering Tube")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 30, 370, "Gothic Ink")

    n_bg = create_node("NoiseLayer", 260, 40, "Housing Metal", variance=0.08, seed=420)
    n_bezel = create_node(
        "DrawRectangle",
        480,
        60,
        "Recessed Light Trough",
        cx=0.5,
        cy=0.5,
        rect_w=0.86,
        rect_h=0.44,
        corner_radius=0.02,
        filled=True,
        fill_color=(36, 44, 42),
        outline_width=5,
        outline_color=ACCENT_MAP["Gothic Ink"],
    )
    n_tube1 = create_node(
        "DrawRectangle",
        700,
        60,
        "Active Fluorescent Tube",
        cx=0.5,
        cy=0.40,
        rect_w=0.78,
        rect_h=0.10,
        corner_radius=0.03,
        filled=True,
        fill_color=ACCENT_MAP["Fluorescent Mint"],
        outline_width=3,
        outline_color=ACCENT_MAP["Gothic Ink"],
    )
    n_tube2 = create_node(
        "DrawRectangle",
        920,
        60,
        "Dimmed Flicker Tube",
        cx=0.5,
        cy=0.60,
        rect_w=0.78,
        rect_h=0.10,
        corner_radius=0.03,
        filled=True,
        fill_color=ACCENT_MAP["Plaster Sage"],
        outline_width=3,
        outline_color=ACCENT_MAP["Gothic Ink"],
    )
    n_bloom = create_node("GaussianBlur", 920, 260, "Fluorescent Halo", radius_x=14.0, radius_y=14.0)
    n_glow = create_node("Blend", 1160, 100, "Screen Tube Glow", mode="Screen", opacity=0.65)
    n_dust = create_node("HatchingCracks", 1380, 100, "Grime & Cracked Cover", ink_color=ACCENT_MAP["Gothic Ink"], hatch_freq=34, hatch_opacity=0.22, cracks=6, seed=424)
    n_out = create_node("Output", 1600, 100, "Final Output")

    for n in (n_bg, n_bezel, n_tube1, n_tube2, n_bloom, n_glow, n_dust, n_out):
        g.add_node(n)

    g.connect(n_frame.id, "out", n_bg.id, "base_color")
    g.connect(n_bg.id, "out", n_bezel.id, "in")
    g.connect(n_ink.id, "out", n_bezel.id, "outline_color")
    g.connect(n_bezel.id, "out", n_tube1.id, "in")
    g.connect(n_mint.id, "out", n_tube1.id, "fill_color")
    g.connect(n_ink.id, "out", n_tube1.id, "outline_color")
    g.connect(n_tube1.id, "out", n_tube2.id, "in")
    g.connect(n_dim.id, "out", n_tube2.id, "fill_color")
    g.connect(n_ink.id, "out", n_tube2.id, "outline_color")

    g.connect(n_tube2.id, "out", n_bloom.id, "input")
    g.connect(n_tube2.id, "out", n_glow.id, "a")
    g.connect(n_bloom.id, "out", n_glow.id, "b")
    g.connect(n_glow.id, "out", n_dust.id, "in")
    g.connect(n_dust.id, "out", n_out.id, "in")
    return g


# ---------------------------------------------------------------------------
# PROPS, FABRICS & MEDICAL TECH (5 textures)
# ---------------------------------------------------------------------------

def _build_bed_linen() -> TextureGraph:
    """Seamlessly tileable rumpled pale hospital blanket fabric with soft folds & dried bloodstains."""
    g = TextureGraph(id="tex_prop_bed_linen", name="HospitalBedLinen", width=512, height=512, folder="props")
    n_sh = _pal_node(g, PAL_PRIMARY_ID, "Dark Midtone", 30, 40, "Fold Shadow")
    n_blue = _pal_node(g, PAL_ACCENTS_ID, "Linen Slate Blue", 30, 140, "Blanket Blue")
    n_ivory = _pal_node(g, PAL_ACCENTS_ID, "Ceramic Ivory", 30, 240, "Fold Highlight")

    n_folds = create_node("FBMNoise", 260, 80, "Rumpled Cloth Folds", frequency=4, octaves=5, persistence=0.52, seed=502)
    n_warp = create_node("DomainWarp", 480, 80, "Draped Crease Warp", strength=0.065, frequency=3, seed=503)
    n_ramp = create_node("ColorRamp", 700, 80, "Hospital Blanket Tone", mid_pos=0.48)
    n_relief = create_node("BevelRelief", 700, 280, "Cloth Fold Shading", azimuth=135.0, elevation=36.0, strength=4.2, ambient=0.48)
    n_fold_b = create_node("Blend", 940, 100, "Shade Rumpled Cloth", mode="Multiply", opacity=0.48)
    n_ink_fin = create_node("CallSubGraph", 1160, 100, "Anime Cloth Ink", subgraph_id=SUB_INK_ID)
    n_blood = create_node("CallSubGraph", 1380, 100, "Dried Blood Stain", subgraph_id=SUB_BLOOD_ID)
    n_out = create_node("Output", 1600, 100, "Final Output")

    for n in (n_folds, n_warp, n_ramp, n_relief, n_fold_b, n_ink_fin, n_blood, n_out):
        g.add_node(n)

    g.connect(n_folds.id, "out", n_warp.id, "in")
    g.connect(n_warp.id, "out", n_ramp.id, "in")
    g.connect(n_sh.id, "out", n_ramp.id, "color_low")
    g.connect(n_blue.id, "out", n_ramp.id, "color_mid")
    g.connect(n_ivory.id, "out", n_ramp.id, "color_high")

    g.connect(n_warp.id, "out", n_relief.id, "in")
    g.connect(n_ramp.id, "out", n_fold_b.id, "a")
    g.connect(n_relief.id, "out", n_fold_b.id, "b")
    g.connect(n_fold_b.id, "out", n_ink_fin.id, "color")
    g.connect(n_ink_fin.id, "color", n_blood.id, "color")
    g.connect(n_blood.id, "color", n_out.id, "in")
    return g


def _build_broken_window() -> TextureGraph:
    g = TextureGraph(id="tex_prop_broken_window", name="HospitalBrokenWindow", width=512, height=512, folder="props")
    n_frame = _pal_node(g, PAL_ACCENTS_ID, "Steel Frame", 30, 40, "Rusted Frame")
    n_f_hi = _pal_node(g, PAL_PRIMARY_ID, "Base Midtone", 30, 130, "Frame Highlight")
    n_f_dk = _pal_node(g, PAL_PRIMARY_ID, "Deep Shadow", 30, 220, "Frame Shadow")
    n_glass = _pal_node(g, PAL_ACCENTS_ID, "Glass Slate", 30, 310, "Glass Base")
    n_g_hi = _pal_node(g, PAL_ACCENTS_ID, "MRI Arcane Cyan", 30, 400, "Glass Sheen")
    n_g_sh = _pal_node(g, PAL_PRIMARY_ID, "Deep Shadow", 30, 490, "Glass Void")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 30, 580, "Gothic Ink")

    n_win = create_node(
        "TavernWindowMullion",
        340,
        120,
        "Observation Window Frame",
        style="Grid",
        panes_x=2,
        panes_y=2,
        frame_width=34,
        mullion_width=14,
        sheen_strength=0.60,
        seed=511,
    )
    n_shatter = create_node("HatchingCracks", 620, 120, "Shattered Glass Cracks", ink_color=ACCENT_MAP["Gothic Ink"], hatch_freq=32, hatch_opacity=0.22, cracks=16, seed=512)
    n_fin = create_node("CallSubGraph", 880, 120, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 1140, 120, "Final Output")

    for n in (n_win, n_shatter, n_fin, n_out):
        g.add_node(n)

    g.connect(n_frame.id, "out", n_win.id, "wood_base")
    g.connect(n_f_hi.id, "out", n_win.id, "wood_light")
    g.connect(n_f_dk.id, "out", n_win.id, "wood_dark")
    g.connect(n_glass.id, "out", n_win.id, "glass_base")
    g.connect(n_g_hi.id, "out", n_win.id, "glass_highlight")
    g.connect(n_g_sh.id, "out", n_win.id, "glass_shadow")
    g.connect(n_ink.id, "out", n_win.id, "ink")

    g.connect(n_win.id, "out", n_shatter.id, "in")
    g.connect(n_shatter.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


def _build_monitor(tex_id: str, name: str, style: str, seed: int) -> TextureGraph:
    g = TextureGraph(id=tex_id, name=name, width=512, height=512, folder="props")
    n_bezel = _pal_node(g, PAL_ACCENTS_ID, "Steel Frame", 30, 40, "Monitor Bezel")
    n_bg = _pal_node(g, PAL_PRIMARY_ID, "Deep Shadow", 30, 140, "CRT Background")
    n_cyan = _pal_node(g, PAL_ACCENTS_ID, "MRI Arcane Cyan", 30, 240, "Phosphor Cyan")
    n_mag = _pal_node(g, PAL_ACCENTS_ID, "Glitch Magenta", 30, 340, "Glitch Magenta")
    n_ink = _pal_node(g, PAL_ACCENTS_ID, "Gothic Ink", 30, 440, "Gothic Ink")

    n_mon = create_node(
        "HospitalMonitorScreen",
        360,
        120,
        name,
        style=style,
        bezel_ratio=0.09,
        glitch_intensity=0.72,
        cracks=8,
        scanlines=True,
        seed=seed,
    )
    n_fin = create_node("CallSubGraph", 640, 120, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 900, 120, "Final Output")

    for n in (n_mon, n_fin, n_out):
        g.add_node(n)

    g.connect(n_bezel.id, "out", n_mon.id, "bezel_color")
    g.connect(n_bg.id, "out", n_mon.id, "screen_bg")
    g.connect(n_cyan.id, "out", n_mon.id, "glow_primary")
    g.connect(n_mag.id, "out", n_mon.id, "glow_glitch")
    g.connect(n_ink.id, "out", n_mon.id, "ink")

    g.connect(n_mon.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


def _build_chart_notice_board() -> TextureGraph:
    g = TextureGraph(id="tex_prop_chart_board", name="HospitalChartNoticeBoard", width=512, height=512, folder="props")
    n_pal = create_node("ThemePalette", 30, 40, "Wood Frame Palette", palette_id=PAL_PRIMARY_ID, role_blend=1.0)
    n_back = _pal_node(g, PAL_ACCENTS_ID, "Plaster Shadow", 30, 280, "Corkboard Back")
    n_paper = _pal_node(g, PAL_ACCENTS_ID, "Ceramic Ivory", 30, 380, "Medical Chart Paper")
    n_seal = _pal_node(g, PAL_ACCENTS_ID, "Dried Blood", 30, 480, "Red Stamp / Pin")

    n_board = create_node(
        "TavernNoticeBoard",
        360,
        120,
        "Nurse Station Chart Board",
        frame_width=32,
        paper_count=8,
        seed=540,
    )
    n_fin = create_node("CallSubGraph", 640, 120, "Weather Finish", subgraph_id=SUB_WEATHER_ID)
    n_out = create_node("Output", 900, 120, "Final Output")

    for n in (n_pal, n_board, n_fin, n_out):
        g.add_node(n)

    g.connect(n_pal.id, "wood_base", n_board.id, "wood_base")
    g.connect(n_pal.id, "wood_light", n_board.id, "wood_light")
    g.connect(n_pal.id, "wood_dark", n_board.id, "wood_dark")
    g.connect(n_back.id, "out", n_board.id, "board_back")
    g.connect(n_paper.id, "out", n_board.id, "parchment")
    g.connect(n_seal.id, "out", n_board.id, "wax_seal")
    g.connect(n_pal.id, "ink", n_board.id, "ink")

    g.connect(n_board.id, "out", n_fin.id, "color")
    g.connect(n_fin.id, "color", n_out.id, "in")
    return g


def build_hospital_project() -> Project:
    load_node_modules(include_paid=True)
    palettes = _build_palettes()

    project = Project(
        name="Hospital",
        palettes=palettes,
        active_palette_id=PAL_PRIMARY_ID,
    )

    graphs: List[TextureGraph] = [
        # Reusable Subgraphs
        _build_sub_weather_finish(),
        _build_sub_ink_finish(),
        _build_sub_blood_grime(),
        # Floors
        _build_floor_linoleum_tile(),
        _build_floor_bloody_grime(),
        _build_floor_stairwell_concrete(),
        _build_floor_pediatric_chalk(),
        _build_floor_occult_sigil(),
        # Walls & Ceilings
        _build_wall_corridor_tile(),
        _build_wall_pediatric_mural(),
        _build_wall_operating_tile(),
        _build_wall_plaster_decay(),
        _build_ceiling_grid("tex_wall_ceiling_acoustic", "HospitalCeilingAcousticGrid", "AcousticStained", seed=241),
        _build_ceiling_grid("tex_wall_ceiling_breach", "HospitalCeilingCableBreach", "CableBreach", seed=242),
        # Woodwork & Doors
        _build_wood_nurse_desk(),
        _build_door("tex_door_patient", "HospitalPatientDoor", "woodwork", 512, 1024, "SingleWardDoor", "Plaster Sage", False, seed=310),
        _build_door("tex_door_operating", "HospitalDoubleWardDoor", "woodwork", 1024, 1024, "DoubleOperatingDoor", "Ceramic Ivory", False, seed=311),
        _build_storage_crate(),
        # Metalwork & Industrial
        _build_door("tex_metal_elevator", "HospitalElevatorDoors", "metalwork", 512, 512, "ElevatorCautionDoors", "Steel Frame", True, seed=410),
        _build_rusted_steel(),
        _build_cable_cluster(),
        _build_fluorescent_fixture(),
        # Props, Fabrics & Medical Tech
        _build_bed_linen(),
        _build_broken_window(),
        _build_monitor("tex_prop_monitor_ecg", "HospitalMonitorECG", "VitalECGGlitch", seed=520),
        _build_monitor("tex_prop_monitor_mri", "HospitalMonitorMRI", "MRIDiagnosticScan", seed=521),
        _build_chart_notice_board(),
    ]

    for g in graphs:
        project.add_texture(g)

    project.active_texture_id = "tex_wall_corridor"
    project.selected_folder = "walls"

    top_level_ids = [t.id for t in project.textures if not t.is_subgraph]
    project.add_render_job(
        ProjectRenderJob(
            id="job_hospital_all",
            name="Export All Hospital Textures",
            texture_ids=top_level_ids,
            output_format="PNG",
            start_time=0.0,
            end_time=0.0,
            fps=30,
            enabled=True,
            sub_directory=False,
        )
    )
    return project


def main() -> None:
    proj = build_hospital_project()
    out_path = _REPO_ROOT / "projects" / "Hospital.txproj"
    proj.save_to_file(out_path)
    top_count = sum(1 for t in proj.textures if not t.is_subgraph)
    sub_count = sum(1 for t in proj.textures if t.is_subgraph)
    print(f"[OK] Saved {out_path} ({top_count} top-level textures, {sub_count} subgraphs, {len(proj.palettes)} palettes)")


if __name__ == "__main__":
    main()
