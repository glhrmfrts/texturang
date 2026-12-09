from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from texturang.model import (
    Project,
    ProjectPalette,
    RGB,
    TextureGraph,
)
from texturang.nodes import (
    NodeTypeSpec,
    create_node,
    register_node_type,
)
from texturang.paid_nodes._common import (
    _clamp_byte,
    _mix_rgb,
    _scale_rgb,
    _luminance,
    _saturation,
    _rgb_to_arr,
    _arr_to_mean_rgb,
    compute_theme_palette_roles,
    resolve_theme_palette_roles,
    tileable_value_noise,
    tileable_fbm,
    draw_wobbly_line,
    draw_cross_hatching,
    draw_stone_crack,
    draw_stone_block,
    _draw_iron_rivet,
    catmull_rom,
    get_stomach_contour,
    get_brain_contour,
)
from texturang.paid_nodes.theme_palette import eval_theme_palette, SPEC as THEME_PALETTE_SPEC
from texturang.paid_nodes.noise_layer import eval_noise_layer, SPEC as NOISE_LAYER_SPEC
from texturang.paid_nodes.inked_stone_grid import eval_inked_stone_grid, SPEC as INKED_STONE_GRID_SPEC
from texturang.paid_nodes.inked_radial_stone import eval_inked_radial_stone, SPEC as INKED_RADIAL_STONE_SPEC
from texturang.paid_nodes.gothic_rib_inlay import eval_gothic_rib_inlay, SPEC as GOTHIC_RIB_INLAY_SPEC
from texturang.paid_nodes.timber_plank_grid import eval_timber_plank_grid, SPEC as TIMBER_PLANK_GRID_SPEC
from texturang.paid_nodes.wood_grain_waves import eval_wood_grain_waves, SPEC as WOOD_GRAIN_WAVES_SPEC
from texturang.paid_nodes.plank_end_caps import eval_plank_end_caps, SPEC as PLANK_END_CAPS_SPEC
from texturang.paid_nodes.barrel_staves import eval_barrel_staves, SPEC as BARREL_STAVES_SPEC
from texturang.paid_nodes.barrel_iron_hoops import eval_barrel_iron_hoops, SPEC as BARREL_IRON_HOOPS_SPEC
from texturang.paid_nodes.barrel_chime_rim import eval_barrel_chime_rim, SPEC as BARREL_CHIME_RIM_SPEC
from texturang.paid_nodes.barrel_head_disc import eval_barrel_head_disc, SPEC as BARREL_HEAD_DISC_SPEC
from texturang.paid_nodes.barrel_bunghole import eval_barrel_bunghole, SPEC as BARREL_BUNGHOLE_SPEC
from texturang.paid_nodes.iron_reinforcement import eval_iron_reinforcement, SPEC as IRON_REINFORCEMENT_SPEC
from texturang.paid_nodes.uniform_worn_timber import eval_uniform_worn_timber, SPEC as UNIFORM_WORN_TIMBER_SPEC
from texturang.paid_nodes.uniform_aged_brass import eval_uniform_aged_brass, SPEC as UNIFORM_AGED_BRASS_SPEC
from texturang.paid_nodes.eldritch_flesh_heart import eval_eldritch_flesh_heart, SPEC as ELDRITCH_FLESH_HEART_SPEC
from texturang.paid_nodes.eldritch_stomach import eval_eldritch_stomach, SPEC as ELDRITCH_STOMACH_SPEC
from texturang.paid_nodes.eldritch_brain import eval_eldritch_brain, SPEC as ELDRITCH_BRAIN_SPEC
from texturang.paid_nodes.gothic_ui_plaque import eval_gothic_ui_plaque, SPEC as GOTHIC_UI_PLAQUE_SPEC
from texturang.paid_nodes.gothic_ui_rectangle import eval_gothic_ui_rectangle, SPEC as GOTHIC_UI_RECTANGLE_SPEC
from texturang.paid_nodes.rat_limbs_top_down import eval_rat_limbs_top_down, SPEC as RAT_LIMBS_TOP_DOWN_SPEC
from texturang.paid_nodes.rat_ears_top_down import eval_rat_ears_top_down, SPEC as RAT_EARS_TOP_DOWN_SPEC
from texturang.paid_nodes.rat_top_down import eval_rat_top_down, SPEC as RAT_TOP_DOWN_SPEC
from texturang.paid_nodes.gothic_picture_frame import eval_gothic_picture_frame, SPEC as GOTHIC_PICTURE_FRAME_SPEC
from texturang.paid_nodes.slab_stylized import SPEC as SLAB_STYLIZED_SPEC
from texturang.paid_nodes.staggered_wood_planks import eval_staggered_wood_planks, SPEC as STAGGERED_WOOD_PLANKS_SPEC
from texturang.paid_nodes.half_timber_plaster import eval_half_timber_plaster, SPEC as HALF_TIMBER_PLASTER_SPEC
from texturang.paid_nodes.medieval_timber_panel import eval_medieval_timber_panel, SPEC as MEDIEVAL_TIMBER_PANEL_SPEC
from texturang.paid_nodes.round_timber_tabletop import eval_round_timber_tabletop, SPEC as ROUND_TIMBER_TABLETOP_SPEC
from texturang.paid_nodes.woven_tavern_rug import eval_woven_tavern_rug, SPEC as WOVEN_TAVERN_RUG_SPEC
from texturang.paid_nodes.tavern_window_mullion import eval_tavern_window_mullion, SPEC as TAVERN_WINDOW_MULLION_SPEC
from texturang.paid_nodes.tavern_notice_board import eval_tavern_notice_board, SPEC as TAVERN_NOTICE_BOARD_SPEC
from texturang.paid_nodes.hospital_tile_wall import eval_hospital_tile_wall, SPEC as HOSPITAL_TILE_WALL_SPEC
from texturang.paid_nodes.hospital_ceiling_grid import eval_hospital_ceiling_grid, SPEC as HOSPITAL_CEILING_GRID_SPEC
from texturang.paid_nodes.hospital_door_panel import eval_hospital_door_panel, SPEC as HOSPITAL_DOOR_PANEL_SPEC
from texturang.paid_nodes.hospital_monitor_screen import eval_hospital_monitor_screen, SPEC as HOSPITAL_MONITOR_SCREEN_SPEC

PAID_NODE_SPECS: Tuple[NodeTypeSpec, ...] = (
    THEME_PALETTE_SPEC,
    NOISE_LAYER_SPEC,
    INKED_STONE_GRID_SPEC,
    INKED_RADIAL_STONE_SPEC,
    GOTHIC_RIB_INLAY_SPEC,
    TIMBER_PLANK_GRID_SPEC,
    WOOD_GRAIN_WAVES_SPEC,
    PLANK_END_CAPS_SPEC,
    BARREL_STAVES_SPEC,
    BARREL_IRON_HOOPS_SPEC,
    BARREL_CHIME_RIM_SPEC,
    BARREL_HEAD_DISC_SPEC,
    BARREL_BUNGHOLE_SPEC,
    IRON_REINFORCEMENT_SPEC,
    UNIFORM_WORN_TIMBER_SPEC,
    UNIFORM_AGED_BRASS_SPEC,
    ELDRITCH_FLESH_HEART_SPEC,
    ELDRITCH_STOMACH_SPEC,
    ELDRITCH_BRAIN_SPEC,
    GOTHIC_UI_PLAQUE_SPEC,
    GOTHIC_UI_RECTANGLE_SPEC,
    RAT_LIMBS_TOP_DOWN_SPEC,
    RAT_EARS_TOP_DOWN_SPEC,
    RAT_TOP_DOWN_SPEC,
    GOTHIC_PICTURE_FRAME_SPEC,
    SLAB_STYLIZED_SPEC,
    STAGGERED_WOOD_PLANKS_SPEC,
    HALF_TIMBER_PLASTER_SPEC,
    MEDIEVAL_TIMBER_PANEL_SPEC,
    ROUND_TIMBER_TABLETOP_SPEC,
    WOVEN_TAVERN_RUG_SPEC,
    TAVERN_WINDOW_MULLION_SPEC,
    TAVERN_NOTICE_BOARD_SPEC,
    HOSPITAL_TILE_WALL_SPEC,
    HOSPITAL_CEILING_GRID_SPEC,
    HOSPITAL_DOOR_PANEL_SPEC,
    HOSPITAL_MONITOR_SCREEN_SPEC,
)


def register_paid_nodes() -> None:
    """Dynamically registers all node types available in the paid edition."""
    for spec in PAID_NODE_SPECS:
        register_node_type(spec)


register_paid_nodes()


def build_church_aisle_inlay_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_aisle_inlay",
    name: str = "ChurchAisleInlay",
    folder: str = "church/amber",
) -> TextureGraph:
    """
    Constructs a non-destructive procedural TextureGraph that reproduces
    ChurchAisleInlay (512x1024) from ref/scripts/GenerateChurchTextures.py.
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=1024,
        folder=folder,
    )

    n_pal = create_node(
        "ThemePalette",
        30,
        55,
        "Church Theme Palette",
        palette_id=palette_id,
        role_blend=1.0,
    )
    n_base_noise = create_node(
        "NoiseLayer",
        250,
        20,
        "Base Stone Noise",
        variance=0.10,
        seed=202,
    )
    n_sub_tiles = create_node(
        "InkedStoneGrid",
        470,
        35,
        "Slate Sub-Tiles (8x4)",
        columns=4,
        rows=8,
        mortar_width=4,
        tone_min=0.30,
        tone_max=0.70,
        chip_corners=False,
        seed=202,
    )
    n_ribs = create_node(
        "GothicRibInlay",
        695,
        45,
        "Gothic Arch Ribs",
        cycles=4,
        curb_margin=36,
        curb_width=32,
        rib_width=30,
        arch_reach=0.58,
        arch_span=1.50,
        joint_divisions=9,
        side_curbs=True,
    )
    n_inlay_noise = create_node(
        "NoiseLayer",
        695,
        245,
        "Inlay Grain Noise",
        variance=0.08,
        seed=299,
    )
    n_blend = create_node(
        "Blend",
        920,
        95,
        "Weathering Overlay",
        mode="Mix",
        opacity=0.14,
    )
    n_out = create_node(
        "Output",
        1130,
        95,
        "Final Output",
    )

    for n in (n_pal, n_base_noise, n_sub_tiles, n_ribs, n_inlay_noise, n_blend, n_out):
        g.add_node(n)

    # Wire ThemePalette -> Base Stone Noise
    g.connect(n_pal.id, "stone_base", n_base_noise.id, "base_color")

    # Wire Base Stone Noise & ThemePalette -> Slate Sub-Tiles
    g.connect(n_base_noise.id, "out", n_sub_tiles.id, "bg")
    g.connect(n_pal.id, "stone_base", n_sub_tiles.id, "stone_base")
    g.connect(n_pal.id, "stone_light", n_sub_tiles.id, "stone_light")
    g.connect(n_pal.id, "stone_shadow", n_sub_tiles.id, "stone_shadow")
    g.connect(n_pal.id, "ink", n_sub_tiles.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_sub_tiles.id, "ink_soft")

    # Wire Slate Sub-Tiles & ThemePalette -> Gothic Arch Ribs
    g.connect(n_sub_tiles.id, "out", n_ribs.id, "bg")
    g.connect(n_pal.id, "stone_inlay", n_ribs.id, "stone_inlay")
    g.connect(n_pal.id, "stone_light", n_ribs.id, "stone_light")
    g.connect(n_pal.id, "ink", n_ribs.id, "ink")

    # Wire ThemePalette -> Inlay Grain Noise
    g.connect(n_pal.id, "stone_inlay", n_inlay_noise.id, "base_color")

    # Wire Gothic Arch Ribs + Inlay Grain Noise -> Blend -> Output
    g.connect(n_ribs.id, "out", n_blend.id, "a")
    g.connect(n_inlay_noise.id, "out", n_blend.id, "b")
    g.connect(n_blend.id, "out", n_out.id, "in")

    g.selected_node_id = n_ribs.id
    return g


def build_church_pew_wood_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_pew_wood",
    name: str = "ChurchPewWood",
    folder: str = "church/amber",
) -> TextureGraph:
    """
    Constructs a non-destructive procedural TextureGraph that reproduces
    ChurchPewWood (512x512) from ref/scripts/GenerateChurchTextures.py.
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=512,
        folder=folder,
    )

    n_pal = create_node(
        "ThemePalette",
        20,
        45,
        "Church Theme Palette",
        palette_id=palette_id,
        role_blend=1.0,
    )
    n_base_noise = create_node(
        "NoiseLayer",
        235,
        20,
        "Base Wood Noise",
        variance=0.08,
        seed=1111,
    )
    n_planks = create_node(
        "TimberPlankGrid",
        445,
        30,
        "Bench Planks (4x1)",
        planks=4,
        columns=1,
        alt_shift=0.22,
        mortar_width=5,
        chip_corners=False,
        seed=1111,
    )
    n_grain = create_node(
        "WoodGrainWaves",
        660,
        35,
        "Flowing Wood Grain",
        planks=4,
        lines_per_plank=7,
        amplitude=4.5,
        frequency=0.025,
        line_width=2,
    )
    n_caps = create_node(
        "PlankEndCaps",
        875,
        35,
        "Carved End Brackets",
        planks=4,
        cap_width=34,
        margin_x=4,
        margin_y=6,
        outline_width=4,
    )
    n_overlay_noise = create_node(
        "NoiseLayer",
        875,
        225,
        "Polish Grain Noise",
        variance=0.07,
        seed=1112,
    )
    n_blend = create_node(
        "Blend",
        1090,
        90,
        "Polish Weathering",
        mode="Mix",
        opacity=0.14,
    )
    n_out = create_node(
        "Output",
        1295,
        90,
        "Final Output",
    )

    for n in (
        n_pal,
        n_base_noise,
        n_planks,
        n_grain,
        n_caps,
        n_overlay_noise,
        n_blend,
        n_out,
    ):
        g.add_node(n)

    # Wire ThemePalette -> Base Wood Noise
    g.connect(n_pal.id, "wood_base", n_base_noise.id, "base_color")

    # Wire Base Wood Noise & ThemePalette -> Bench Planks
    g.connect(n_base_noise.id, "out", n_planks.id, "bg")
    g.connect(n_pal.id, "wood_base", n_planks.id, "wood_base")
    g.connect(n_pal.id, "wood_light", n_planks.id, "wood_light")
    g.connect(n_pal.id, "wood_dark", n_planks.id, "wood_dark")
    g.connect(n_pal.id, "ink", n_planks.id, "ink")

    # Wire Bench Planks & ThemePalette -> Flowing Wood Grain
    g.connect(n_planks.id, "out", n_grain.id, "bg")
    g.connect(n_pal.id, "wood_light", n_grain.id, "wood_light")
    g.connect(n_pal.id, "wood_dark", n_grain.id, "wood_dark")

    # Wire Flowing Wood Grain & ThemePalette -> Carved End Brackets
    g.connect(n_grain.id, "out", n_caps.id, "bg")
    g.connect(n_pal.id, "wood_dark", n_caps.id, "wood_dark")
    g.connect(n_pal.id, "ink", n_caps.id, "ink")

    # Wire ThemePalette -> Polish Grain Noise
    g.connect(n_pal.id, "wood_base", n_overlay_noise.id, "base_color")

    # Wire Carved End Brackets + Polish Grain Noise -> Blend -> Output
    g.connect(n_caps.id, "out", n_blend.id, "a")
    g.connect(n_overlay_noise.id, "out", n_blend.id, "b")
    g.connect(n_blend.id, "out", n_out.id, "in")

    g.selected_node_id = n_planks.id
    return g


def build_church_barrel_wood_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_barrel_wood",
    name: str = "ChurchBarrelWood",
    folder: str = "church/amber",
) -> TextureGraph:
    """
    Constructs a non-destructive procedural TextureGraph that reproduces
    ChurchBarrelWood (512x512) from ref/scripts/GenerateChurchTextures.py.
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=512,
        folder=folder,
    )

    n_pal = create_node(
        "ThemePalette",
        25,
        45,
        "Church Theme Palette",
        palette_id=palette_id,
        role_blend=1.0,
    )
    n_base_noise = create_node(
        "NoiseLayer",
        245,
        20,
        "Base Wood Noise",
        variance=0.08,
        seed=1515,
    )
    n_staves = create_node(
        "BarrelStaves",
        460,
        35,
        "Vertical Barrel Staves",
        staves=8,
        grain_lines=5,
        grain_amp=3.2,
        seam_width=3,
        seed=1515,
    )
    n_hoops = create_node(
        "BarrelIronHoops",
        680,
        35,
        "Wrought-Iron Hoops",
        staves=8,
        chime_margin=16,
        chime_height=30,
        quarter_offset=130,
        quarter_height=32,
        rivet_radius=5,
    )
    n_overlay_noise = create_node(
        "NoiseLayer",
        680,
        245,
        "Wood Weathering Noise",
        variance=0.07,
        seed=1516,
    )
    n_blend = create_node(
        "Blend",
        905,
        90,
        "Weathering Overlay",
        mode="Mix",
        opacity=0.14,
    )
    n_out = create_node(
        "Output",
        1115,
        90,
        "Final Output",
    )

    for n in (n_pal, n_base_noise, n_staves, n_hoops, n_overlay_noise, n_blend, n_out):
        g.add_node(n)

    # Wire ThemePalette -> Base Wood Noise
    g.connect(n_pal.id, "wood_base", n_base_noise.id, "base_color")

    # Wire Base Wood Noise & ThemePalette -> Vertical Barrel Staves
    g.connect(n_base_noise.id, "out", n_staves.id, "bg")
    g.connect(n_pal.id, "wood_base", n_staves.id, "wood_base")
    g.connect(n_pal.id, "wood_light", n_staves.id, "wood_light")
    g.connect(n_pal.id, "wood_dark", n_staves.id, "wood_dark")
    g.connect(n_pal.id, "ink", n_staves.id, "ink")

    # Wire Vertical Barrel Staves & ThemePalette -> Wrought-Iron Hoops
    g.connect(n_staves.id, "out", n_hoops.id, "bg")
    g.connect(n_pal.id, "wood_dark", n_hoops.id, "wood_dark")
    g.connect(n_pal.id, "stone_base", n_hoops.id, "stone_base")
    g.connect(n_pal.id, "stone_light", n_hoops.id, "stone_light")
    g.connect(n_pal.id, "stone_shadow", n_hoops.id, "stone_shadow")
    g.connect(n_pal.id, "ink", n_hoops.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_hoops.id, "ink_soft")

    # Wire ThemePalette -> Wood Weathering Noise
    g.connect(n_pal.id, "wood_base", n_overlay_noise.id, "base_color")

    # Wire Wrought-Iron Hoops + Wood Weathering Noise -> Blend -> Output
    g.connect(n_hoops.id, "out", n_blend.id, "a")
    g.connect(n_overlay_noise.id, "out", n_blend.id, "b")
    g.connect(n_blend.id, "out", n_out.id, "in")

    g.selected_node_id = n_hoops.id
    return g


def build_church_barrel_lid_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_barrel_lid",
    name: str = "ChurchBarrelLid",
    folder: str = "church/amber",
) -> TextureGraph:
    """
    Constructs a non-destructive procedural TextureGraph that reproduces
    ChurchBarrelLid (512x512) from ref/scripts/GenerateChurchTextures.py.
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=512,
        folder=folder,
    )

    n_pal = create_node(
        "ThemePalette",
        25,
        45,
        "Church Theme Palette",
        palette_id=palette_id,
        role_blend=1.0,
    )
    n_chime = create_node(
        "BarrelChimeRim",
        245,
        35,
        "Outer Chime Rim",
        r_outer=246,
        r_chime=216,
        notches=16,
    )
    n_head = create_node(
        "BarrelHeadDisc",
        460,
        35,
        "Recessed Head Staves",
        r_inner=208,
        planks=5,
        grain_lines=5,
        seed=1616,
    )
    n_bung = create_node(
        "BarrelBunghole",
        680,
        35,
        "Bunghole & Plug",
        offset_x=-40,
        offset_y=-25,
        bung_radius=22,
        rivet_radius=5,
    )
    n_overlay_noise = create_node(
        "NoiseLayer",
        680,
        245,
        "Lid Weathering Noise",
        variance=0.07,
        seed=1617,
    )
    n_blend = create_node(
        "Blend",
        905,
        90,
        "Weathering Overlay",
        mode="Mix",
        opacity=0.14,
    )
    n_out = create_node(
        "Output",
        1115,
        90,
        "Final Output",
    )

    for n in (n_pal, n_chime, n_head, n_bung, n_overlay_noise, n_blend, n_out):
        g.add_node(n)

    # Wire ThemePalette -> Outer Chime Rim
    g.connect(n_pal.id, "wood_base", n_chime.id, "wood_base")
    g.connect(n_pal.id, "wood_light", n_chime.id, "wood_light")
    g.connect(n_pal.id, "wood_dark", n_chime.id, "wood_dark")
    g.connect(n_pal.id, "ink", n_chime.id, "ink")

    # Wire Outer Chime Rim & ThemePalette -> Recessed Head Staves
    g.connect(n_chime.id, "out", n_head.id, "bg")
    g.connect(n_pal.id, "wood_base", n_head.id, "wood_base")
    g.connect(n_pal.id, "wood_light", n_head.id, "wood_light")
    g.connect(n_pal.id, "wood_dark", n_head.id, "wood_dark")
    g.connect(n_pal.id, "ink", n_head.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_head.id, "ink_soft")

    # Wire Recessed Head Staves & ThemePalette -> Bunghole & Plug
    g.connect(n_head.id, "out", n_bung.id, "bg")
    g.connect(n_pal.id, "wood_light", n_bung.id, "wood_light")
    g.connect(n_pal.id, "wood_dark", n_bung.id, "wood_dark")
    g.connect(n_pal.id, "stone_base", n_bung.id, "stone_base")
    g.connect(n_pal.id, "stone_light", n_bung.id, "stone_light")
    g.connect(n_pal.id, "stone_shadow", n_bung.id, "stone_shadow")
    g.connect(n_pal.id, "ink", n_bung.id, "ink")

    # Wire ThemePalette -> Lid Weathering Noise
    g.connect(n_pal.id, "wood_base", n_overlay_noise.id, "base_color")

    # Wire Bunghole & Plug + Lid Weathering Noise -> Blend -> Output
    g.connect(n_bung.id, "out", n_blend.id, "a")
    g.connect(n_overlay_noise.id, "out", n_blend.id, "b")
    g.connect(n_blend.id, "out", n_out.id, "in")

    g.selected_node_id = n_head.id
    return g


# ---------------------------------------------------------------------------
# IronWornSlate Graph & Project Builders
# ---------------------------------------------------------------------------

def build_iron_worn_slate_graph(
    palette_id: str = "pal_palette_mine_neutral",
    tex_id: str = "tex_iron_worn_slate",
    name: str = "IronWornSlate",
    folder: str = "dungeon/neutral",
    columns: int = 2,
    rows: int = 2,
    style: str = "CrossGrid",
    seed: int = 301,
) -> TextureGraph:
    """
    Constructs a non-destructive procedural TextureGraph that reproduces
    IronWornSlate (512x512) following dark fantasy medieval dungeon crawler theme:
    - Bold dark ink contour lines, hand-inked crease lines, chipped bevels, subtle cross-hatching
    - Moody iron/slate steel
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=512,
        folder=folder,
    )

    n_pal = create_node(
        "ThemePalette",
        20,
        50,
        "Dungeon Theme Palette",
        palette_id=palette_id,
        role_blend=1.0,
    )
    n_base_noise = create_node(
        "NoiseLayer",
        240,
        20,
        "Base Slate Noise",
        variance=0.10,
        seed=seed,
    )
    n_slabs = create_node(
        "InkedStoneGrid",
        460,
        30,
        f"Worn Slate Slabs ({columns}x{rows})",
        columns=columns,
        rows=rows,
        mortar_width=5,
        tone_min=0.35,
        tone_max=0.70,
        chip_corners=True,
        seed=seed,
    )
    n_iron = create_node(
        "IronReinforcement",
        680,
        40,
        "Forged Iron Straps & Rivets",
        style=style,
        columns=columns,
        rows=rows,
        strap_width=28 if columns <= 2 else 22,
        rivet_spacing=52 if columns <= 2 else 44,
        rivet_radius=5 if columns <= 2 else 4,
        bevel_width=4,
        chip_bevels=True,
        cross_hatching=True,
        seed=seed,
    )
    n_patina_noise = create_node(
        "NoiseLayer",
        680,
        240,
        "Surface Patina Noise",
        variance=0.07,
        seed=seed + 4,
    )
    n_blend = create_node(
        "Blend",
        900,
        85,
        "Weathering Overlay",
        mode="Mix",
        opacity=0.12,
    )
    n_out = create_node(
        "Output",
        1110,
        85,
        "Final Output",
    )

    for n in (n_pal, n_base_noise, n_slabs, n_iron, n_patina_noise, n_blend, n_out):
        g.add_node(n)

    # Wire ThemePalette -> Base Slate Noise
    g.connect(n_pal.id, "stone_base", n_base_noise.id, "base_color")

    # Wire Base Slate Noise & ThemePalette -> Worn Slate Slabs
    g.connect(n_base_noise.id, "out", n_slabs.id, "bg")
    g.connect(n_pal.id, "stone_base", n_slabs.id, "stone_base")
    g.connect(n_pal.id, "stone_light", n_slabs.id, "stone_light")
    g.connect(n_pal.id, "stone_shadow", n_slabs.id, "stone_shadow")
    g.connect(n_pal.id, "ink", n_slabs.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_slabs.id, "ink_soft")

    # Wire Worn Slate Slabs & ThemePalette -> Forged Iron Straps & Rivets
    g.connect(n_slabs.id, "out", n_iron.id, "bg")
    g.connect(n_pal.id, "iron_base", n_iron.id, "iron_base")
    g.connect(n_pal.id, "iron_light", n_iron.id, "iron_light")
    g.connect(n_pal.id, "iron_dark", n_iron.id, "iron_dark")
    g.connect(n_pal.id, "ink", n_iron.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_iron.id, "ink_soft")

    # Wire ThemePalette -> Surface Patina Noise
    g.connect(n_pal.id, "stone_shadow", n_patina_noise.id, "base_color")

    # Wire Forged Iron + Surface Patina Noise -> Blend -> Output
    g.connect(n_iron.id, "out", n_blend.id, "a")
    g.connect(n_patina_noise.id, "out", n_blend.id, "b")
    g.connect(n_blend.id, "out", n_out.id, "in")

    g.selected_node_id = n_iron.id
    return g


def build_iron_worn_slate_tiles_graph(
    palette_id: str = "pal_palette_mine_neutral",
    tex_id: str = "tex_iron_worn_slate_tiles",
    name: str = "IronWornSlateTiles",
    folder: str = "dungeon/neutral",
    seed: int = 501,
) -> TextureGraph:
    """
    Constructs a secondary procedural variation: 4x4 worn slate pavers
    with horizontal forged iron reinforcement straps and rivets.
    """
    return build_iron_worn_slate_graph(
        palette_id=palette_id,
        tex_id=tex_id,
        name=name,
        folder=folder,
        columns=4,
        rows=4,
        style="Straps",
        seed=seed,
    )


# ---------------------------------------------------------------------------
# TimberWorn Graph & Project Builders
# ---------------------------------------------------------------------------

def build_timber_worn_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_timber_worn",
    name: str = "TimberWorn",
    folder: str = "dungeon/amber",
    bevel_width: int = 8,
    seed: int = 404,
) -> TextureGraph:
    """
    Constructs a non-destructive procedural TextureGraph that reproduces
    TimberWorn (512x512) following dark fantasy medieval dungeon crawler theme:
    - Material: Uniform (non-grid) well worn warm timber
    - Style: Bold dark ink contour lines, hand-inked crease lines, chipped bevels, subtle cross-hatching
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=512,
        folder=folder,
    )

    n_pal = create_node(
        "ThemePalette",
        20,
        50,
        "Dungeon Theme Palette",
        palette_id=palette_id,
        role_blend=1.0,
    )
    n_base_noise = create_node(
        "NoiseLayer",
        240,
        20,
        "Base Wood Grain Noise",
        variance=0.08,
        seed=seed,
    )
    n_timber = create_node(
        "UniformWornTimber",
        460,
        35,
        "Uniform Worn Timber",
        grain_density=24,
        grain_waviness=8.0,
        knots=2,
        splits=4,
        notches=6,
        bevel_width=bevel_width,
        chip_bevels=True,
        cross_hatching=True,
        wear_polish=0.40,
        seed=seed,
    )
    n_polish_noise = create_node(
        "NoiseLayer",
        690,
        240,
        "Hand Polish Grain Noise",
        variance=0.06,
        seed=seed + 4,
    )
    n_blend = create_node(
        "Blend",
        910,
        85,
        "Weathering Overlay",
        mode="Mix",
        opacity=0.10,
    )
    n_out = create_node(
        "Output",
        1120,
        85,
        "Final Output",
    )

    for n in (n_pal, n_base_noise, n_timber, n_polish_noise, n_blend, n_out):
        g.add_node(n)

    # Wire ThemePalette -> Base Wood Grain Noise
    g.connect(n_pal.id, "wood_base", n_base_noise.id, "base_color")

    # Wire Base Wood Grain Noise & ThemePalette -> Uniform Worn Timber
    g.connect(n_base_noise.id, "out", n_timber.id, "bg")
    g.connect(n_pal.id, "wood_base", n_timber.id, "wood_base")
    g.connect(n_pal.id, "wood_light", n_timber.id, "wood_light")
    g.connect(n_pal.id, "wood_dark", n_timber.id, "wood_dark")
    g.connect(n_pal.id, "wood_warm", n_timber.id, "wood_warm")
    g.connect(n_pal.id, "ink", n_timber.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_timber.id, "ink_soft")

    # Wire ThemePalette -> Hand Polish Grain Noise
    g.connect(n_pal.id, "wood_warm", n_polish_noise.id, "base_color")

    # Wire Uniform Worn Timber + Hand Polish Grain Noise -> Blend -> Output
    g.connect(n_timber.id, "out", n_blend.id, "a")
    g.connect(n_polish_noise.id, "out", n_blend.id, "b")
    g.connect(n_blend.id, "out", n_out.id, "in")

    g.selected_node_id = n_timber.id
    return g


def build_timber_worn_beam_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_timber_worn_beam",
    name: str = "TimberWornBeam",
    folder: str = "dungeon/amber",
    seed: int = 602,
) -> TextureGraph:
    """
    Constructs a seamless continuous uniform timber beam face (bevel_width=0)
    for seamless beam tiling without border frames.
    """
    return build_timber_worn_graph(
        palette_id=palette_id,
        tex_id=tex_id,
        name=name,
        folder=folder,
        bevel_width=0,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# BrassAged Graph & Project Builders
# ---------------------------------------------------------------------------

def build_brass_aged_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_brass_aged",
    name: str = "BrassAged",
    folder: str = "dungeon/amber",
    bevel_width: int = 8,
    filigree: bool = True,
    seed: int = 505,
) -> TextureGraph:
    """
    Constructs a non-destructive procedural TextureGraph that reproduces
    BrassAged (512x512) following dark fantasy medieval dungeon crawler theme:
    - Material: Uniform non-grid aged brass
    - Style: Bold dark ink contour lines, hand-inked crease lines, chipped bevels, subtle cross-hatching
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=512,
        folder=folder,
    )

    n_pal = create_node(
        "ThemePalette",
        20,
        50,
        "Dungeon Theme Palette",
        palette_id=palette_id,
        role_blend=1.0,
    )
    n_base_noise = create_node(
        "NoiseLayer",
        240,
        20,
        "Base Metal Surface Noise",
        variance=0.08,
        seed=seed,
    )
    n_brass = create_node(
        "UniformAgedBrass",
        460,
        35,
        "Uniform Aged Brass",
        hammer_facets=16,
        scratches=8,
        filigree=filigree,
        studs=4 if bevel_width > 0 else 0,
        bevel_width=bevel_width,
        chip_bevels=True,
        cross_hatching=True,
        verdigris_patina=0.25,
        seed=seed,
    )
    n_patina_noise = create_node(
        "NoiseLayer",
        690,
        240,
        "Aged Patina Noise",
        variance=0.06,
        seed=seed + 4,
    )
    n_blend = create_node(
        "Blend",
        910,
        85,
        "Weathering Overlay",
        mode="Mix",
        opacity=0.10,
    )
    n_out = create_node(
        "Output",
        1120,
        85,
        "Final Output",
    )

    for n in (n_pal, n_base_noise, n_brass, n_patina_noise, n_blend, n_out):
        g.add_node(n)

    # Wire ThemePalette -> Base Metal Surface Noise
    g.connect(n_pal.id, "brass_base", n_base_noise.id, "base_color")

    # Wire Base Metal Surface Noise & ThemePalette -> Uniform Aged Brass
    g.connect(n_base_noise.id, "out", n_brass.id, "bg")
    g.connect(n_pal.id, "brass_base", n_brass.id, "brass_base")
    g.connect(n_pal.id, "brass_light", n_brass.id, "brass_light")
    g.connect(n_pal.id, "brass_shadow", n_brass.id, "brass_shadow")
    g.connect(n_pal.id, "brass_spec", n_brass.id, "brass_spec")
    g.connect(n_pal.id, "ink", n_brass.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_brass.id, "ink_soft")

    # Wire ThemePalette -> Aged Patina Noise
    g.connect(n_pal.id, "brass_shadow", n_patina_noise.id, "base_color")

    # Wire Uniform Aged Brass + Aged Patina Noise -> Blend -> Output
    g.connect(n_brass.id, "out", n_blend.id, "a")
    g.connect(n_patina_noise.id, "out", n_blend.id, "b")
    g.connect(n_blend.id, "out", n_out.id, "in")

    g.selected_node_id = n_brass.id
    return g


def build_brass_aged_plain_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_brass_aged_plain",
    name: str = "BrassAgedPlain",
    folder: str = "dungeon/amber",
    seed: int = 705,
) -> TextureGraph:
    """
    Constructs a seamless continuous aged brass plate (bevel_width=0, filigree=False)
    for seamless metal surface tiling.
    """
    return build_brass_aged_graph(
        palette_id=palette_id,
        tex_id=tex_id,
        name=name,
        folder=folder,
        bevel_width=0,
        filigree=False,
        seed=seed,
    )


def build_ui_heart_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_ui_heart",
    name: str = "UI_Heart",
    folder: str = "dungeon/amber",
    style: str = "OccultEyeHeart",
    show_frame: bool = True,
    heart_scale: float = 0.76,
    vein_density: int = 6,
    chipped_bevels: bool = True,
    cross_hatching: bool = True,
    wet_sheen: float = 0.55,
    seed: int = 606,
) -> TextureGraph:
    """
    Constructs a non-destructive procedural TextureGraph that renders
    an Eldritch Flesh Heart UI icon in Anime Hand-Drawn Dark Fantasy style:
    - Eldritch anatomical heart with muscle lobing, aortic arch vessels, sinewy striations
    - Pulsating arterial veins with eldritch energy glow
    - Central occult feature: peering slit eye, pulsing energy fissure, or slumbering fold
    - Wet anime-style specular highlights & hand-inked crease lines
    - Framed within an ornate dark fantasy dungeon slot plaque with chipped bevels, studs, and cross-hatching
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=512,
        folder=folder,
    )

    n_pal = create_node(
        "ThemePalette",
        20,
        50,
        "Dungeon Theme Palette",
        palette_id=palette_id,
        role_blend=1.0,
    )
    n_base_noise = create_node(
        "NoiseLayer",
        240,
        20,
        "Organic Ambient Noise",
        variance=0.06,
        seed=seed,
    )
    n_heart = create_node(
        "EldritchFleshHeart",
        460,
        35,
        "Eldritch Flesh Heart",
        style=style,
        show_frame=show_frame,
        heart_scale=heart_scale,
        vein_density=vein_density,
        chipped_bevels=chipped_bevels,
        cross_hatching=cross_hatching,
        wet_sheen=wet_sheen,
        seed=seed,
    )
    n_patina_noise = create_node(
        "NoiseLayer",
        690,
        240,
        "Flesh Texture Grain",
        variance=0.05,
        seed=seed + 7,
    )
    n_blend = create_node(
        "Blend",
        910,
        85,
        "Flesh Grain Overlay",
        mode="Mix",
        opacity=0.08,
    )
    n_out = create_node(
        "Output",
        1120,
        85,
        "Final Output",
    )

    for n in (n_pal, n_base_noise, n_heart, n_patina_noise, n_blend, n_out):
        g.add_node(n)

    # Wire ThemePalette -> Organic Ambient Noise
    g.connect(n_pal.id, "crevice_deep", n_base_noise.id, "base_color")

    # Wire Organic Ambient Noise & ThemePalette -> EldritchFleshHeart
    g.connect(n_base_noise.id, "out", n_heart.id, "bg")
    g.connect(n_pal.id, "flesh_base", n_heart.id, "flesh_base")
    g.connect(n_pal.id, "flesh_dark", n_heart.id, "flesh_dark")
    g.connect(n_pal.id, "flesh_bright", n_heart.id, "flesh_bright")
    g.connect(n_pal.id, "flesh_highlight", n_heart.id, "flesh_highlight")
    g.connect(n_pal.id, "crevice_deep", n_heart.id, "crevice_deep")
    g.connect(n_pal.id, "vein_color", n_heart.id, "vein_color")
    g.connect(n_pal.id, "eldritch_glow", n_heart.id, "eldritch_glow")
    g.connect(n_pal.id, "ink", n_heart.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_heart.id, "ink_soft")

    # Wire ThemePalette -> Flesh Texture Grain
    g.connect(n_pal.id, "flesh_dark", n_patina_noise.id, "base_color")

    # Wire EldritchFleshHeart + Flesh Texture Grain -> Blend -> Output
    g.connect(n_heart.id, "out", n_blend.id, "a")
    g.connect(n_patina_noise.id, "out", n_blend.id, "b")
    g.connect(n_blend.id, "out", n_out.id, "in")

    g.selected_node_id = n_heart.id
    return g


def build_ui_heart_pure_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_ui_heart_pure",
    name: str = "UI_Heart_Pure",
    folder: str = "dungeon/amber",
    style: str = "EldritchCoreHeart",
    heart_scale: float = 0.85,
    seed: int = 616,
) -> TextureGraph:
    """
    Constructs an unframed Eldritch Flesh Heart icon (show_frame=False)
    for seamless integration into custom HUDs, floating dialogue bubbles, or inventory slots.
    """
    return build_ui_heart_graph(
        palette_id=palette_id,
        tex_id=tex_id,
        name=name,
        folder=folder,
        style=style,
        show_frame=False,
        heart_scale=heart_scale,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Rat Top-Down Graph & Project Builders
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Eldritch Stomach Organ Graph & Project Builders
# ---------------------------------------------------------------------------

def build_ui_stomach_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_ui_stomach",
    name: str = "UI_Stomach",
    folder: str = "dungeon/amber",
    style: str = "OccultEyeStomach",
    show_frame: bool = True,
    stomach_scale: float = 0.78,
    vein_density: int = 6,
    chipped_bevels: bool = True,
    cross_hatching: bool = True,
    wet_sheen: float = 0.55,
    seed: int = 606,
) -> TextureGraph:
    """
    Constructs a non-destructive procedural TextureGraph that renders
    an Eldritch Stomach Organ UI icon in Anime Hand-Drawn Dark Fantasy style:
    - Eldritch anatomical stomach pouch with esophagus sphincter, fundus dome, greater and lesser curvatures, and pyloric duodenum exit
    - Intricate mucosal gastric rugae folds and sinewy muscular striations
    - Branching gastroepiploic veins with eldritch caustic glow
    - Wet anime-style mucosal specular sheen & hand-inked crease lines
    - Framed within an ornate dark fantasy dungeon slot plaque with chipped bevels, studs, and cross-hatching
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=512,
        folder=folder,
    )

    n_pal = create_node(
        "ThemePalette",
        20,
        50,
        "Dungeon Theme Palette",
        palette_id=palette_id,
        role_blend=1.0,
    )
    n_base_noise = create_node(
        "NoiseLayer",
        240,
        20,
        "Organic Ambient Noise",
        variance=0.06,
        seed=seed,
    )
    n_stomach = create_node(
        "EldritchStomach",
        460,
        35,
        "Eldritch Stomach Organ",
        style=style,
        show_frame=show_frame,
        stomach_scale=stomach_scale,
        vein_density=vein_density,
        chipped_bevels=chipped_bevels,
        cross_hatching=cross_hatching,
        wet_sheen=wet_sheen,
        seed=seed,
    )
    n_patina_noise = create_node(
        "NoiseLayer",
        690,
        240,
        "Flesh Texture Grain",
        variance=0.05,
        seed=seed + 7,
    )
    n_blend = create_node(
        "Blend",
        910,
        85,
        "Flesh Grain Overlay",
        mode="Mix",
        opacity=0.08,
    )
    n_out = create_node(
        "Output",
        1120,
        85,
        "Final Output",
    )

    for n in (n_pal, n_base_noise, n_stomach, n_patina_noise, n_blend, n_out):
        g.add_node(n)

    # Wire ThemePalette -> Organic Ambient Noise
    g.connect(n_pal.id, "crevice_deep", n_base_noise.id, "base_color")

    # Wire Organic Ambient Noise & ThemePalette -> EldritchStomach
    g.connect(n_base_noise.id, "out", n_stomach.id, "bg")
    g.connect(n_pal.id, "flesh_base", n_stomach.id, "flesh_base")
    g.connect(n_pal.id, "flesh_dark", n_stomach.id, "flesh_dark")
    g.connect(n_pal.id, "flesh_bright", n_stomach.id, "flesh_bright")
    g.connect(n_pal.id, "flesh_highlight", n_stomach.id, "flesh_highlight")
    g.connect(n_pal.id, "crevice_deep", n_stomach.id, "crevice_deep")
    g.connect(n_pal.id, "vein_color", n_stomach.id, "vein_color")
    g.connect(n_pal.id, "eldritch_glow", n_stomach.id, "eldritch_glow")
    g.connect(n_pal.id, "ink", n_stomach.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_stomach.id, "ink_soft")

    # Wire ThemePalette -> Flesh Texture Grain
    g.connect(n_pal.id, "flesh_dark", n_patina_noise.id, "base_color")

    # Wire EldritchStomach + Flesh Texture Grain -> Blend -> Output
    g.connect(n_stomach.id, "out", n_blend.id, "a")
    g.connect(n_patina_noise.id, "out", n_blend.id, "b")
    g.connect(n_blend.id, "out", n_out.id, "in")

    g.selected_node_id = n_stomach.id
    return g


def build_ui_stomach_pure_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_ui_stomach_pure",
    name: str = "UI_Stomach_Pure",
    folder: str = "dungeon/amber",
    style: str = "AcidCoreStomach",
    stomach_scale: float = 0.86,
    seed: int = 616,
) -> TextureGraph:
    """
    Constructs an unframed Eldritch Stomach Organ icon (show_frame=False)
    for seamless integration into custom HUDs, floating inventory slots, or organ containers.
    """
    return build_ui_stomach_graph(
        palette_id=palette_id,
        tex_id=tex_id,
        name=name,
        folder=folder,
        style=style,
        show_frame=False,
        stomach_scale=stomach_scale,
        seed=seed,
    )


def build_ui_stomach_project(
    name: str = "UI_Stomach Project",
    ref_dir: str | Path = "ref",
) -> Project:
    """
    Builds the complete Texturang Project for the Eldritch Stomach Organ texture description:
    - Imports all project palettes from ref/palette_*.json
    - Generates 8 textures across 4 dungeon themes:
      - dungeon/amber (Occult Eye Stomach & Pure Acid Core Stomach)
      - dungeon/neutral (Caustic Maw Stomach & Pure Visceral Organ)
      - dungeon/magic (Acid Core Stomach & Pure Occult Eye Stomach)
      - dungeon/snow (Caustic Maw Stomach & Pure Visceral Organ)
    """
    ref_p = Path(ref_dir)
    palettes: List[ProjectPalette] = []
    if ref_p.exists():
        for pal_file in sorted(ref_p.glob("palette_*.json")):
            pal_id = f"pal_{pal_file.stem}"
            try:
                p = ProjectPalette.import_from_ref_file(pal_file)
                p.id = pal_id
                palettes.append(p)
            except Exception:
                pass

    if not palettes:
        palettes.append(ProjectPalette(id="pal_palette_amber", name="Amber", colors=[]))

    textures: List[TextureGraph] = [
        # Amber Dungeon Organ
        build_ui_stomach_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_ui_stomach_amber",
            name="UI_Stomach",
            folder="dungeon/amber",
            style="OccultEyeStomach",
            seed=606,
        ),
        build_ui_stomach_pure_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_ui_stomach_pure_amber",
            name="UI_Stomach_Pure",
            folder="dungeon/amber",
            style="AcidCoreStomach",
            seed=616,
        ),
        # Crypt Neutral Organ
        build_ui_stomach_graph(
            palette_id="pal_palette_mine_neutral",
            tex_id="tex_ui_stomach_neutral",
            name="UI_Stomach",
            folder="dungeon/neutral",
            style="CausticMawStomach",
            seed=626,
        ),
        build_ui_stomach_pure_graph(
            palette_id="pal_palette_mine_neutral",
            tex_id="tex_ui_stomach_pure_neutral",
            name="UI_Stomach_Pure",
            folder="dungeon/neutral",
            style="VisceralStomach",
            seed=636,
        ),
        # Eldritch Magic Organ
        build_ui_stomach_graph(
            palette_id="pal_palette_magic",
            tex_id="tex_ui_stomach_magic",
            name="UI_Stomach",
            folder="dungeon/magic",
            style="AcidCoreStomach",
            seed=646,
        ),
        build_ui_stomach_pure_graph(
            palette_id="pal_palette_magic",
            tex_id="tex_ui_stomach_pure_magic",
            name="UI_Stomach_Pure",
            folder="dungeon/magic",
            style="OccultEyeStomach",
            seed=656,
        ),
        # Subterranean Snow Organ
        build_ui_stomach_graph(
            palette_id="pal_palette_snow",
            tex_id="tex_ui_stomach_snow",
            name="UI_Stomach",
            folder="dungeon/snow",
            style="CausticMawStomach",
            seed=666,
        ),
        build_ui_stomach_pure_graph(
            palette_id="pal_palette_snow",
            tex_id="tex_ui_stomach_pure_snow",
            name="UI_Stomach_Pure",
            folder="dungeon/snow",
            style="VisceralStomach",
            seed=676,
        ),
    ]

    proj = Project(
        name=name,
        textures=textures,
        folders=["dungeon", "dungeon/amber", "dungeon/magic", "dungeon/neutral", "dungeon/snow"],
        palettes=palettes,
        active_texture_id=textures[0].id,
        active_palette_id=palettes[0].id if palettes else None,
        selected_folder="dungeon/amber",
    )
    return proj


# ---------------------------------------------------------------------------
# Eldritch Brain Organ Graph & Project Builders
# ---------------------------------------------------------------------------

def build_ui_brain_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_ui_brain",
    name: str = "UI_Brain",
    folder: str = "dungeon/amber",
    style: str = "OccultEyeBrain",
    show_frame: bool = True,
    brain_scale: float = 0.78,
    vein_density: int = 6,
    chipped_bevels: bool = True,
    cross_hatching: bool = True,
    wet_sheen: float = 0.55,
    seed: int = 606,
) -> TextureGraph:
    """
    Constructs a non-destructive procedural TextureGraph that renders
    an Eldritch Brain UI icon in Anime Hand-Drawn Dark Fantasy style:
    - Eldritch anatomical brain with convoluted left and right cerebral hemispheres, longitudinal fissure, cerebellar folia, and brainstem cord
    - Intricate cortical gyri ridges and hand-inked deep sulci creases
    - Branching cerebral veins with eldritch energy glow
    - Wet anime-style specular sheen & hand-inked contour lines
    - Framed within an ornate dark fantasy dungeon slot plaque with chipped bevels, studs, and cross-hatching
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=512,
        folder=folder,
    )

    n_pal = create_node(
        "ThemePalette",
        20,
        50,
        "Dungeon Theme Palette",
        palette_id=palette_id,
        role_blend=1.0,
    )
    n_base_noise = create_node(
        "NoiseLayer",
        240,
        20,
        "Organic Ambient Noise",
        variance=0.06,
        seed=seed,
    )
    n_brain = create_node(
        "EldritchBrain",
        460,
        35,
        "Eldritch Brain",
        style=style,
        show_frame=show_frame,
        brain_scale=brain_scale,
        vein_density=vein_density,
        chipped_bevels=chipped_bevels,
        cross_hatching=cross_hatching,
        wet_sheen=wet_sheen,
        seed=seed,
    )
    n_patina_noise = create_node(
        "NoiseLayer",
        690,
        240,
        "Flesh Texture Grain",
        variance=0.05,
        seed=seed + 7,
    )
    n_blend = create_node(
        "Blend",
        910,
        85,
        "Flesh Grain Overlay",
        mode="Mix",
        opacity=0.08,
    )
    n_out = create_node(
        "Output",
        1120,
        85,
        "Final Output",
    )

    for n in (n_pal, n_base_noise, n_brain, n_patina_noise, n_blend, n_out):
        g.add_node(n)

    # Wire ThemePalette -> Organic Ambient Noise
    g.connect(n_pal.id, "crevice_deep", n_base_noise.id, "base_color")

    # Wire Organic Ambient Noise & ThemePalette -> EldritchBrain
    g.connect(n_base_noise.id, "out", n_brain.id, "bg")
    g.connect(n_pal.id, "flesh_base", n_brain.id, "flesh_base")
    g.connect(n_pal.id, "flesh_dark", n_brain.id, "flesh_dark")
    g.connect(n_pal.id, "flesh_bright", n_brain.id, "flesh_bright")
    g.connect(n_pal.id, "flesh_highlight", n_brain.id, "flesh_highlight")
    g.connect(n_pal.id, "crevice_deep", n_brain.id, "crevice_deep")
    g.connect(n_pal.id, "vein_color", n_brain.id, "vein_color")
    g.connect(n_pal.id, "eldritch_glow", n_brain.id, "eldritch_glow")
    g.connect(n_pal.id, "ink", n_brain.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_brain.id, "ink_soft")

    # Wire ThemePalette -> Flesh Texture Grain
    g.connect(n_pal.id, "flesh_dark", n_patina_noise.id, "base_color")

    # Wire EldritchBrain + Flesh Texture Grain -> Blend -> Output
    g.connect(n_brain.id, "out", n_blend.id, "a")
    g.connect(n_patina_noise.id, "out", n_blend.id, "b")
    g.connect(n_blend.id, "out", n_out.id, "in")

    g.selected_node_id = n_brain.id
    return g


def build_ui_brain_pure_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_ui_brain_pure",
    name: str = "UI_Brain_Pure",
    folder: str = "dungeon/amber",
    style: str = "PsionicCoreBrain",
    brain_scale: float = 0.86,
    seed: int = 616,
) -> TextureGraph:
    """
    Constructs an unframed Eldritch Brain icon (show_frame=False)
    for seamless integration into custom HUDs, floating inventory slots, or organ containers.
    """
    return build_ui_brain_graph(
        palette_id=palette_id,
        tex_id=tex_id,
        name=name,
        folder=folder,
        style=style,
        show_frame=False,
        brain_scale=brain_scale,
        seed=seed,
    )


def build_ui_brain_project(
    name: str = "UI_Brain Project",
    ref_dir: str | Path = "ref",
) -> Project:
    """
    Builds the complete Texturang Project for the Eldritch Brain texture description:
    - Imports all project palettes from ref/palette_*.json
    - Generates 8 textures across 4 dungeon themes:
      - dungeon/amber (Occult Eye Brain & Pure Psionic Core Brain)
      - dungeon/neutral (Synaptic Tentacles Brain & Pure Visceral Brain)
      - dungeon/magic (Psionic Core Brain & Pure Occult Eye Brain)
      - dungeon/snow (Synaptic Tentacles Brain & Pure Visceral Brain)
    """
    ref_p = Path(ref_dir)
    palettes: List[ProjectPalette] = []
    if ref_p.exists():
        for pal_file in sorted(ref_p.glob("palette_*.json")):
            pal_id = f"pal_{pal_file.stem}"
            try:
                p = ProjectPalette.import_from_ref_file(pal_file)
                p.id = pal_id
                palettes.append(p)
            except Exception:
                pass

    if not palettes:
        palettes.append(ProjectPalette(id="pal_palette_amber", name="Amber", colors=[]))

    textures: List[TextureGraph] = [
        # Amber Dungeon Brain
        build_ui_brain_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_ui_brain_amber",
            name="UI_Brain",
            folder="dungeon/amber",
            style="OccultEyeBrain",
            seed=606,
        ),
        build_ui_brain_pure_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_ui_brain_pure_amber",
            name="UI_Brain_Pure",
            folder="dungeon/amber",
            style="PsionicCoreBrain",
            seed=616,
        ),
        # Crypt Neutral Brain
        build_ui_brain_graph(
            palette_id="pal_palette_mine_neutral",
            tex_id="tex_ui_brain_neutral",
            name="UI_Brain",
            folder="dungeon/neutral",
            style="SynapticTentaclesBrain",
            seed=626,
        ),
        build_ui_brain_pure_graph(
            palette_id="pal_palette_mine_neutral",
            tex_id="tex_ui_brain_pure_neutral",
            name="UI_Brain_Pure",
            folder="dungeon/neutral",
            style="VisceralBrain",
            seed=636,
        ),
        # Eldritch Magic Brain
        build_ui_brain_graph(
            palette_id="pal_palette_magic",
            tex_id="tex_ui_brain_magic",
            name="UI_Brain",
            folder="dungeon/magic",
            style="PsionicCoreBrain",
            seed=646,
        ),
        build_ui_brain_pure_graph(
            palette_id="pal_palette_magic",
            tex_id="tex_ui_brain_pure_magic",
            name="UI_Brain_Pure",
            folder="dungeon/magic",
            style="OccultEyeBrain",
            seed=656,
        ),
        # Subterranean Snow Brain
        build_ui_brain_graph(
            palette_id="pal_palette_snow",
            tex_id="tex_ui_brain_snow",
            name="UI_Brain",
            folder="dungeon/snow",
            style="SynapticTentaclesBrain",
            seed=666,
        ),
        build_ui_brain_pure_graph(
            palette_id="pal_palette_snow",
            tex_id="tex_ui_brain_pure_snow",
            name="UI_Brain_Pure",
            folder="dungeon/snow",
            style="VisceralBrain",
            seed=676,
        ),
    ]

    proj = Project(
        name=name,
        textures=textures,
        folders=["dungeon", "dungeon/amber", "dungeon/magic", "dungeon/neutral", "dungeon/snow"],
        palettes=palettes,
        active_texture_id=textures[0].id,
        active_palette_id=palettes[0].id if palettes else None,
        selected_folder="dungeon/amber",
    )
    return proj


def build_rat_top_down_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_rat_top_down",
    name: str = "RatTopDown",
    folder: str = "dungeon/amber",
    style: str = "DungeonScavenger",
    rat_scale: float = 0.88,
    mange_severity: float = 0.35,
    decay_matter: float = 0.40,
    fur_coarseness: float = 0.60,
    cross_hatching: bool = True,
    eye_glow: float = 0.75,
    tail_curve: float = 0.30,
    seed: int = 707,
) -> TextureGraph:
    """
    Constructs a non-destructive procedural TextureGraph for a top-down view of a nasty Rat
    in Anime Hand-Drawn Dark Fantasy, Gothic, Medieval, Dungeon Crawler illustration style:
    - Pure black background for UV mapping
    - Bold dark ink contour lines and hand-inked crease lines
    - Splayed forelegs and hind haunches with sharp scavenger claws
    - Pointed snout with curved bone incisors, rhinarium, whiskers, and glinting beady eyes
    - Rounded leathery ears with pinkish interior and branching auricular folds
    - Hunched dorsal spine with vertebra notches and coarse directional anime fur
    - Long sinuous scaly tail with annular segments
    - Asymmetric mangy necrotic bare skin sores and decaying animal matter grime/crusts
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=512,
        folder=folder,
    )

    n_pal = create_node(
        "ThemePalette",
        20,
        50,
        "Dungeon Theme Palette",
        palette_id=palette_id,
        role_blend=1.0,
    )
    n_limbs = create_node(
        "RatLimbsTopDown",
        270,
        40,
        "Rat Limbs",
        style=style,
        rat_scale=rat_scale,
        seed=seed,
    )
    n_ears = create_node(
        "RatEarsTopDown",
        490,
        40,
        "Pointy Rat Ears",
        style=style,
        rat_scale=rat_scale,
        pointiness=0.85,
        seed=seed,
    )
    n_rat = create_node(
        "RatTopDown",
        710,
        40,
        "Rat Main Body",
        style=style,
        rat_scale=rat_scale,
        mange_severity=mange_severity,
        decay_matter=decay_matter,
        fur_coarseness=fur_coarseness,
        cross_hatching=cross_hatching,
        eye_glow=eye_glow,
        tail_curve=tail_curve,
        seed=seed,
    )
    n_grain_noise = create_node(
        "NoiseLayer",
        710,
        340,
        "Organic Micro Grain",
        variance=0.04,
        seed=seed + 13,
    )
    n_blend = create_node(
        "Blend",
        950,
        120,
        "Fur Micro Grain Overlay",
        mode="Mix",
        opacity=0.06,
    )
    n_out = create_node(
        "Output",
        1170,
        120,
        "Final Output",
    )

    for n in (n_pal, n_limbs, n_ears, n_rat, n_grain_noise, n_blend, n_out):
        g.add_node(n)

    # Wire ThemePalette -> RatLimbsTopDown
    g.connect(n_pal.id, "fur_base", n_limbs.id, "fur_base")
    g.connect(n_pal.id, "fur_dark", n_limbs.id, "fur_dark")
    g.connect(n_pal.id, "fur_light", n_limbs.id, "fur_light")
    g.connect(n_pal.id, "flesh_highlight", n_limbs.id, "flesh_highlight")
    g.connect(n_pal.id, "bone_incisor", n_limbs.id, "bone_incisor")
    g.connect(n_pal.id, "ink", n_limbs.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_limbs.id, "ink_soft")

    # Wire RatLimbsTopDown + ThemePalette -> RatEarsTopDown
    g.connect(n_limbs.id, "out", n_ears.id, "bg")
    g.connect(n_limbs.id, "mask", n_ears.id, "bg_mask")
    g.connect(n_pal.id, "fur_base", n_ears.id, "fur_base")
    g.connect(n_pal.id, "fur_dark", n_ears.id, "fur_dark")
    g.connect(n_pal.id, "fur_light", n_ears.id, "fur_light")
    g.connect(n_pal.id, "flesh_raw", n_ears.id, "flesh_raw")
    g.connect(n_pal.id, "flesh_highlight", n_ears.id, "flesh_highlight")
    g.connect(n_pal.id, "ink", n_ears.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_ears.id, "ink_soft")

    # Wire RatEarsTopDown + ThemePalette -> RatTopDown (Main Body over Limbs & Ears)
    g.connect(n_ears.id, "out", n_rat.id, "bg")
    g.connect(n_ears.id, "mask", n_rat.id, "bg_mask")
    g.connect(n_pal.id, "fur_base", n_rat.id, "fur_base")
    g.connect(n_pal.id, "fur_dark", n_rat.id, "fur_dark")
    g.connect(n_pal.id, "fur_light", n_rat.id, "fur_light")
    g.connect(n_pal.id, "flesh_raw", n_rat.id, "flesh_raw")
    g.connect(n_pal.id, "flesh_highlight", n_rat.id, "flesh_highlight")
    g.connect(n_pal.id, "decay_color", n_rat.id, "decay_color")
    g.connect(n_pal.id, "bone_incisor", n_rat.id, "bone_incisor")
    g.connect(n_pal.id, "eye_color", n_rat.id, "eye_color")
    g.connect(n_pal.id, "ink", n_rat.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_rat.id, "ink_soft")

    # Wire ThemePalette -> NoiseLayer
    g.connect(n_pal.id, "fur_dark", n_grain_noise.id, "base_color")

    # Wire RatTopDown + NoiseLayer (masked by combined Rat mask to preserve pure black background) -> Blend -> Output
    g.connect(n_rat.id, "out", n_blend.id, "a")
    g.connect(n_grain_noise.id, "out", n_blend.id, "b")
    g.connect(n_rat.id, "mask", n_blend.id, "mask")
    g.connect(n_blend.id, "out", n_out.id, "in")

    g.selected_node_id = n_rat.id
    return g


def build_rat_top_down_mange_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_rat_top_down_mange",
    name: str = "RatTopDown_Mange",
    folder: str = "dungeon/amber",
    style: str = "DungeonScavenger",
    rat_scale: float = 0.88,
    mange_severity: float = 0.75,
    decay_matter: float = 0.70,
    fur_coarseness: float = 0.70,
    cross_hatching: bool = True,
    eye_glow: float = 0.90,
    tail_curve: float = -0.35,
    seed: int = 777,
) -> TextureGraph:
    """
    Constructs a diseased, heavy-mange scavenger rat variant with extensive raw necrotic sores,
    crusted decaying matter, and an inverted tail flick.
    """
    return build_rat_top_down_graph(
        palette_id=palette_id,
        tex_id=tex_id,
        name=name,
        folder=folder,
        style=style,
        rat_scale=rat_scale,
        mange_severity=mange_severity,
        decay_matter=decay_matter,
        fur_coarseness=fur_coarseness,
        cross_hatching=cross_hatching,
        eye_glow=eye_glow,
        tail_curve=tail_curve,
        seed=seed,
    )


def build_rat_top_down_project(
    name: str = "RatTopDown",
    ref_dir: str | Path = "ref",
) -> Project:
    """
    Builds the complete Texturang Project for the top-down nasty Rat texture description:
    - Imports all project palettes from ref/palette_*.json
    - Generates 8 textures across 4 dungeon themes:
      - dungeon/amber (Dungeon Scavenger Rat & Mange variant)
      - dungeon/neutral (Crypt Slate Scavenger Rat & Mange variant)
      - dungeon/magic (Eldritch Nether Rat & Mange variant)
      - dungeon/snow (Subterranean Albino Mutant Rat & Mange variant)
    - All textures use pure black background (0, 0, 0) and focus entirely on the Rat UV map.
    """
    ref_p = Path(ref_dir)
    palettes: List[ProjectPalette] = []
    if ref_p.exists():
        for pal_file in sorted(ref_p.glob("palette_*.json")):
            pal_id = f"pal_{pal_file.stem}"
            try:
                p = ProjectPalette.import_from_ref_file(pal_file)
                p.id = pal_id
                palettes.append(p)
            except Exception:
                pass

    if not palettes:
        palettes.append(ProjectPalette(id="pal_palette_amber", name="Amber", colors=[]))

    textures: List[TextureGraph] = [
        # Amber Dungeon Scavenger
        build_rat_top_down_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_rat_amber",
            name="RatTopDown",
            folder="dungeon/amber",
            style="DungeonScavenger",
            seed=707,
        ),
        build_rat_top_down_mange_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_rat_amber_mange",
            name="RatTopDown_Mange",
            folder="dungeon/amber",
            style="DungeonScavenger",
            seed=717,
        ),
        # Crypt Slate Scavenger
        build_rat_top_down_graph(
            palette_id="pal_palette_mine_neutral",
            tex_id="tex_rat_crypt",
            name="RatTopDown",
            folder="dungeon/neutral",
            style="CryptGhoulish",
            seed=808,
        ),
        build_rat_top_down_mange_graph(
            palette_id="pal_palette_mine_neutral",
            tex_id="tex_rat_crypt_mange",
            name="RatTopDown_Mange",
            folder="dungeon/neutral",
            style="CryptGhoulish",
            seed=818,
        ),
        # Eldritch Nether Rat
        build_rat_top_down_graph(
            palette_id="pal_palette_magic",
            tex_id="tex_rat_magic",
            name="RatTopDown",
            folder="dungeon/magic",
            style="CryptGhoulish",
            seed=909,
        ),
        build_rat_top_down_mange_graph(
            palette_id="pal_palette_magic",
            tex_id="tex_rat_magic_mange",
            name="RatTopDown_Mange",
            folder="dungeon/magic",
            style="CryptGhoulish",
            seed=919,
        ),
        # Albino Mutant Rat
        build_rat_top_down_graph(
            palette_id="pal_palette_snow",
            tex_id="tex_rat_albino",
            name="RatTopDown",
            folder="dungeon/snow",
            style="AlbinoMutant",
            seed=1001,
        ),
        build_rat_top_down_mange_graph(
            palette_id="pal_palette_snow",
            tex_id="tex_rat_albino_mange",
            name="RatTopDown_Mange",
            folder="dungeon/snow",
            style="AlbinoMutant",
            seed=1011,
        ),
    ]

    proj = Project(
        name=name,
        textures=textures,
        folders=["dungeon", "dungeon/amber", "dungeon/neutral", "dungeon/magic", "dungeon/snow"],
        palettes=palettes,
        active_texture_id=textures[0].id,
        active_palette_id=palettes[0].id if palettes else None,
        selected_folder="dungeon/amber",
    )
    return proj



def build_picture_frame_color_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_picture_frame_color",
    name: str = "PictureFrame1_Color",
    folder: str = "dungeon/amber",
    style: str = "GothicGildedTimber",
    frame_thickness: float = 0.24,
    outer_rim_ratio: float = 0.14,
    inner_bead_ratio: float = 0.14,
    inner_liner_ratio: float = 0.15,
    carving_freq: int = 16,
    carving_depth: float = 0.72,
    chip_wear: float = 0.45,
    miter_gap: float = 0.65,
    cross_hatching: bool = True,
    seed: int = 808,
) -> TextureGraph:
    """
    Constructs a non-destructive procedural TextureGraph for a Gothic Picture Frame Color texture (512x512)
    by combining existing nodes (ThemePalette, NoiseLayer, BevelRelief, HatchingCracks, Blend, Kuwahara,
    SobelOutline, Output) with the GothicPictureFrame architectural molding generator.
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=512,
        folder=folder,
    )

    n_pal = create_node(
        "ThemePalette",
        25,
        35,
        "Dungeon Theme Palette",
        palette_id=palette_id,
    )

    n_patina = create_node(
        "NoiseLayer",
        250,
        25,
        "Aged Timber Patina Base",
        freq=6,
        octaves=4,
        seed=seed + 11,
        contrast=0.26,
        dark_scale=0.75,
        light_scale=1.18,
        speckle=0.14,
    )

    n_micro_fbm = create_node(
        "FBMNoise",
        250,
        165,
        "Carved Timber Micro-Grain",
        scale=10.0,
        octaves=5,
        persistence=0.52,
        lacunarity=2.0,
        seed=seed + 19,
    )

    n_warp = create_node(
        "DomainWarp",
        475,
        165,
        "Organic Grain Warp",
        strength=10.0,
        scale=4.0,
        octaves=3,
        seed=seed + 29,
    )

    n_frame = create_node(
        "GothicPictureFrame",
        705,
        35,
        "Gothic Picture Frame",
        style=style,
        frame_thickness=frame_thickness,
        outer_notches=carving_freq,
        inner_notches=max(8, carving_freq - 4),
        miter_depth=miter_gap,
        grain_strength=carving_depth,
        chipped_bevels=(chip_wear > 0.1),
        cross_hatching=cross_hatching,
        seed=seed,
    )

    n_bevel = create_node(
        "BevelRelief",
        945,
        15,
        "Molding Relief Lighting",
        strength=1.55,
        light_angle=135.0,
        ambient=0.58,
        smooth=0.8,
    )

    n_hatch = create_node(
        "HatchingCracks",
        1165,
        15,
        "Hand-Inked Crevice Hatching",
        hatch_density=14,
        hatch_strength=0.14 if cross_hatching else 0.0,
        crack_count=4,
        crack_depth=0.20,
        seed=seed + 37,
    )

    n_blend_relief = create_node(
        "Blend",
        1385,
        35,
        "Relief & Hatching Overlay",
        mode="Overlay",
        opacity=0.14,
    )

    n_kuwahara = create_node(
        "Kuwahara",
        1605,
        35,
        "Anime Painterly Brush",
        radius=2,
        sharpness=7.5,
        mix=0.14,
    )

    n_out = create_node(
        "Output",
        1825,
        55,
        "Final Output",
    )

    for n in (
        n_pal,
        n_patina,
        n_micro_fbm,
        n_warp,
        n_frame,
        n_bevel,
        n_hatch,
        n_blend_relief,
        n_kuwahara,
        n_out,
    ):
        g.add_node(n)

    # Wire ThemePalette -> NoiseLayer & FBMNoise -> DomainWarp
    g.connect(n_pal.id, "wood_base", n_patina.id, "base_color")
    g.connect(n_micro_fbm.id, "out", n_warp.id, "in")

    # Wire NoiseLayer + Warped Grain + ThemePalette -> GothicPictureFrame
    g.connect(n_patina.id, "out", n_frame.id, "bg")
    g.connect(n_warp.id, "out", n_frame.id, "grain")
    g.connect(n_pal.id, "wood_base", n_frame.id, "wood_base")
    g.connect(n_pal.id, "wood_dark", n_frame.id, "wood_dark")
    g.connect(n_pal.id, "wood_light", n_frame.id, "wood_light")
    g.connect(n_pal.id, "brass_base", n_frame.id, "brass_base")
    g.connect(n_pal.id, "brass_light", n_frame.id, "brass_light")
    g.connect(n_pal.id, "brass_shadow", n_frame.id, "brass_shadow")
    g.connect(n_pal.id, "brass_spec", n_frame.id, "brass_spec")
    g.connect(n_pal.id, "stone_light", n_frame.id, "stone_light")
    g.connect(n_pal.id, "stone_shadow", n_frame.id, "stone_shadow")
    g.connect(n_pal.id, "stone_inlay", n_frame.id, "stone_inlay")
    g.connect(n_pal.id, "ink", n_frame.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_frame.id, "ink_soft")

    # Wire GothicPictureFrame height -> BevelRelief -> HatchingCracks
    g.connect(n_frame.id, "height", n_bevel.id, "height")
    g.connect(n_bevel.id, "out", n_hatch.id, "in")

    # Wire GothicPictureFrame color + HatchingCracks + Mask -> Blend -> Kuwahara -> Output
    g.connect(n_frame.id, "out", n_blend_relief.id, "a")
    g.connect(n_hatch.id, "out", n_blend_relief.id, "b")
    g.connect(n_frame.id, "mask", n_blend_relief.id, "mask")
    g.connect(n_blend_relief.id, "out", n_kuwahara.id, "in")
    g.connect(n_kuwahara.id, "out", n_out.id, "in")

    g.selected_node_id = n_frame.id
    return g


def build_picture_frame_height_graph(
    palette_id: str = "pal_palette_amber",
    tex_id: str = "tex_picture_frame_height",
    name: str = "PictureFrame1_Height",
    folder: str = "dungeon/amber",
    style: str = "GothicGildedTimber",
    frame_thickness: float = 0.24,
    outer_rim_ratio: float = 0.14,
    inner_bead_ratio: float = 0.14,
    inner_liner_ratio: float = 0.15,
    carving_freq: int = 16,
    carving_depth: float = 0.72,
    chip_wear: float = 0.45,
    miter_gap: float = 0.65,
    cross_hatching: bool = True,
    seed: int = 808,
) -> TextureGraph:
    """
    Constructs a non-destructive procedural TextureGraph for a Gothic Picture Frame Height Map (512x512)
    synchronized with the Color texture, combining GothicPictureFrame with FBMNoise, DomainWarp,
    Blend (masked to the frame silhouette), Levels, and Output.
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=512,
        folder=folder,
    )

    n_pal = create_node(
        "ThemePalette",
        25,
        35,
        "Dungeon Theme Palette",
        palette_id=palette_id,
    )

    n_micro_fbm = create_node(
        "FBMNoise",
        250,
        165,
        "Carved Timber Micro-Grain",
        scale=10.0,
        octaves=5,
        persistence=0.52,
        lacunarity=2.0,
        seed=seed + 19,
    )

    n_warp = create_node(
        "DomainWarp",
        475,
        165,
        "Organic Grain Warp",
        strength=10.0,
        scale=4.0,
        octaves=3,
        seed=seed + 29,
    )

    n_frame = create_node(
        "GothicPictureFrame",
        705,
        35,
        "Gothic Picture Frame",
        style=style,
        frame_thickness=frame_thickness,
        outer_notches=carving_freq,
        inner_notches=max(8, carving_freq - 4),
        miter_depth=miter_gap,
        grain_strength=carving_depth,
        chipped_bevels=(chip_wear > 0.1),
        cross_hatching=cross_hatching,
        seed=seed,
    )

    n_blend_height = create_node(
        "Blend",
        945,
        55,
        "Micro-Surface Height Detail",
        mode="Overlay",
        opacity=0.12,
    )

    n_levels = create_node(
        "Levels",
        1175,
        55,
        "Height Map Range Calibration",
        in_black=0.0,
        in_white=0.98,
        gamma=1.04,
        out_black=0.0,
        out_white=1.0,
    )

    n_out = create_node(
        "Output",
        1405,
        65,
        "Final Output",
    )

    for n in (
        n_pal,
        n_micro_fbm,
        n_warp,
        n_frame,
        n_blend_height,
        n_levels,
        n_out,
    ):
        g.add_node(n)

    # Wire FBMNoise -> DomainWarp -> GothicPictureFrame.grain
    g.connect(n_micro_fbm.id, "out", n_warp.id, "in")
    g.connect(n_warp.id, "out", n_frame.id, "grain")

    # Wire ThemePalette -> GothicPictureFrame
    g.connect(n_pal.id, "wood_base", n_frame.id, "wood_base")
    g.connect(n_pal.id, "wood_dark", n_frame.id, "wood_dark")
    g.connect(n_pal.id, "wood_light", n_frame.id, "wood_light")
    g.connect(n_pal.id, "brass_base", n_frame.id, "brass_base")
    g.connect(n_pal.id, "brass_light", n_frame.id, "brass_light")
    g.connect(n_pal.id, "brass_shadow", n_frame.id, "brass_shadow")
    g.connect(n_pal.id, "brass_spec", n_frame.id, "brass_spec")
    g.connect(n_pal.id, "stone_light", n_frame.id, "stone_light")
    g.connect(n_pal.id, "stone_shadow", n_frame.id, "stone_shadow")
    g.connect(n_pal.id, "stone_inlay", n_frame.id, "stone_inlay")
    g.connect(n_pal.id, "ink", n_frame.id, "ink")
    g.connect(n_pal.id, "ink_soft", n_frame.id, "ink_soft")

    # Wire GothicPictureFrame.height + Warped Micro-Grain (masked by frame silhouette) -> Blend -> Levels -> Output
    g.connect(n_frame.id, "height", n_blend_height.id, "a")
    g.connect(n_warp.id, "out", n_blend_height.id, "b")
    g.connect(n_frame.id, "mask", n_blend_height.id, "mask")
    g.connect(n_blend_height.id, "out", n_levels.id, "in")
    g.connect(n_levels.id, "out", n_out.id, "in")

    g.selected_node_id = n_frame.id
    return g


def build_picture_frame_project(
    name: str = "PictureFrame1",
    ref_dir: str | Path = "ref",
) -> Project:
    """
    Builds the complete Texturang Project for PictureFrame1 (Gothic Picture Frame Height Map and Color):
    - Imports all project palettes from ref/palette_*.json
    - Generates paired Color and Height Map textures across 4 dungeon themes:
      - dungeon/amber (GothicGildedTimber: PictureFrame1_Color & PictureFrame1_Height)
      - dungeon/neutral (CathedralCarvedOak: PictureFrame1_Color & PictureFrame1_Height)
      - dungeon/magic (EldritchReliquary: PictureFrame1_Color & PictureFrame1_Height)
      - dungeon/snow (CryptTarnishedBronze: PictureFrame1_Color & PictureFrame1_Height)
    """
    ref_p = Path(ref_dir)
    palettes: List[ProjectPalette] = []
    if ref_p.exists():
        for pal_file in sorted(ref_p.glob("palette_*.json")):
            pal_id = f"pal_{pal_file.stem}"
            try:
                p = ProjectPalette.import_from_ref_file(pal_file)
                p.id = pal_id
                palettes.append(p)
            except Exception:
                pass

    if not palettes:
        palettes.append(ProjectPalette(id="pal_palette_amber", name="Amber", colors=[]))

    textures: List[TextureGraph] = [
        # Amber: Gothic Gilded & Weathered Sage Timber Frame (Color + Height Map)
        build_picture_frame_color_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_pf_amber_color",
            name="PictureFrame1_Color",
            folder="dungeon/amber",
            style="GothicGildedTimber",
            seed=808,
        ),
        build_picture_frame_height_graph(
            palette_id="pal_palette_amber",
            tex_id="tex_pf_amber_height",
            name="PictureFrame1_Height",
            folder="dungeon/amber",
            style="GothicGildedTimber",
            seed=808,
        ),
        # Neutral: Cathedral Carved Oak & Brass Frame (Color + Height Map)
        build_picture_frame_color_graph(
            palette_id="pal_palette_mine_neutral",
            tex_id="tex_pf_neutral_color",
            name="PictureFrame1_Color",
            folder="dungeon/neutral",
            style="CathedralCarvedOak",
            seed=818,
        ),
        build_picture_frame_height_graph(
            palette_id="pal_palette_mine_neutral",
            tex_id="tex_pf_neutral_height",
            name="PictureFrame1_Height",
            folder="dungeon/neutral",
            style="CathedralCarvedOak",
            seed=818,
        ),
        # Magic: Eldritch Reliquary Frame (Color + Height Map)
        build_picture_frame_color_graph(
            palette_id="pal_palette_magic",
            tex_id="tex_pf_magic_color",
            name="PictureFrame1_Color",
            folder="dungeon/magic",
            style="EldritchReliquary",
            seed=828,
        ),
        build_picture_frame_height_graph(
            palette_id="pal_palette_magic",
            tex_id="tex_pf_magic_height",
            name="PictureFrame1_Height",
            folder="dungeon/magic",
            style="EldritchReliquary",
            seed=828,
        ),
        # Snow: Crypt Tarnished Bronze Frame (Color + Height Map)
        build_picture_frame_color_graph(
            palette_id="pal_palette_snow",
            tex_id="tex_pf_snow_color",
            name="PictureFrame1_Color",
            folder="dungeon/snow",
            style="CryptTarnishedBronze",
            seed=838,
        ),
        build_picture_frame_height_graph(
            palette_id="pal_palette_snow",
            tex_id="tex_pf_snow_height",
            name="PictureFrame1_Height",
            folder="dungeon/snow",
            style="CryptTarnishedBronze",
            seed=838,
        ),
    ]

    proj = Project(
        name=name,
        textures=textures,
        folders=["dungeon", "dungeon/amber", "dungeon/neutral", "dungeon/magic", "dungeon/snow"],
        palettes=palettes,
        active_texture_id=textures[0].id,
        active_palette_id=palettes[0].id if palettes else None,
        selected_folder="dungeon/amber",
    )
    return proj



def build_stylized_rising_smoke_graph(
    tex_id: str = "tex_rising_smoke_amber",
    name: str = "RisingSmoke_TorchPlume",
    folder: str = "dungeon/amber",
    color_low: RGB = (0, 0, 0),
    color_mid: RGB = (96, 78, 68),
    color_high: RGB = (232, 204, 168),
    ink_color: RGB = (18, 14, 22),
    seed: int = 404,
) -> TextureGraph:
    """
    Constructs a non-destructive, timeline-animatable procedural TextureGraph (512x512)
    for Stylized Rising Smoke using Gradient, Time, WorleyNoise, FBMNoise, Blend,
    DomainWarp, Levels, ColorRamp, Quantize, Kuwahara, SobelOutline, and Output.
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=512,
        height=512,
        folder=folder,
    )

    # 1. Plume Column & Vertical Fade Mask
    n_grad_x = create_node(
        "Gradient",
        25,
        20,
        "Plume Center Column",
        mode="Mirror X",
        repeat=1,
        invert=False,
    )
    n_levels_x = create_node(
        "Levels",
        235,
        20,
        "Column Width Taper",
        in_min=0.26,
        in_max=0.92,
        gamma=0.80,
        contrast=1.25,
        invert=False,
    )
    n_grad_y = create_node(
        "Gradient",
        25,
        140,
        "Vertical Rise Fade",
        mode="Linear Y",
        repeat=1,
        invert=False,
    )
    n_levels_y = create_node(
        "Levels",
        235,
        140,
        "Top Dissipation",
        in_min=0.03,
        in_max=0.38,
        gamma=1.60,
        contrast=1.0,
        invert=False,
    )
    n_plume_mask = create_node(
        "Blend",
        450,
        75,
        "Plume Envelope Mask",
        mode="Multiply",
        opacity=1.0,
    )

    # 2. Upward-Scrolling Billows & Wisps
    n_time = create_node(
        "Time",
        25,
        300,
        "Upward Scroll Time",
        mode="Sawtooth",
        period=2.0,
        speed=1.0,
        phase=0.0,
        amplitude=-1.0,
        offset=0.0,
    )
    n_worley = create_node(
        "WorleyNoise",
        245,
        265,
        "Smoke Billow Lobes",
        cells_x=4,
        cells_y=6,
        jitter=0.92,
        mode="F1 (Cells)",
        invert=True,
        seed=seed,
    )
    n_fbm = create_node(
        "FBMNoise",
        245,
        405,
        "Turbulent Smoke Wisps",
        frequency=5,
        octaves=6,
        persistence=0.58,
        ridge=False,
        seed=seed + 17,
    )
    n_noise_mix = create_node(
        "Blend",
        465,
        325,
        "Billows + Wisps Mix",
        mode="Overlay",
        opacity=0.68,
    )

    # 3. Swirling Plume Silhouette
    n_plume_raw = create_node(
        "Blend",
        685,
        180,
        "Masked Smoke Plume",
        mode="Multiply",
        opacity=1.0,
    )
    n_warp = create_node(
        "DomainWarp",
        905,
        180,
        "Swirling Eddies Warp",
        strength=0.22,
        frequency=3,
        seed=seed + 31,
    )
    n_wisp_cutoff = create_node(
        "Levels",
        1125,
        180,
        "Crisp Wisp Cutoff",
        in_min=0.15,
        in_max=0.68,
        gamma=1.15,
        contrast=1.18,
        invert=False,
    )

    # 4. Stylized Cel-Shading, Painterly Brush & Hand-Inked Contours
    n_ramp = create_node(
        "ColorRamp",
        1345,
        180,
        "Smoke Theme Ramp",
        color_low=color_low,
        color_mid=color_mid,
        color_high=color_high,
        mid_pos=0.44,
    )
    n_quantize = create_node(
        "Quantize",
        1565,
        180,
        "Anime Cel Bands",
        mode="Luminance",
        levels=5,
        softness=0.14,
        dither=0.0,
        mix=1.0,
    )
    n_kuwahara = create_node(
        "Kuwahara",
        1785,
        180,
        "Painterly Smoke Brush",
        radius=3,
        sharpness=8.0,
        quantize_levels=0,
        mix=0.65,
    )
    n_sobel = create_node(
        "SobelOutline",
        2005,
        180,
        "Hand-Inked Smoke Contours",
        mode="Luminance",
        pre_blur=0.6,
        strength=2.6,
        threshold=0.13,
        softness=0.10,
        thickness=1,
        invert=False,
        composite=True,
        opacity=0.92,
        ink_color=ink_color,
    )
    n_out = create_node(
        "Output",
        2225,
        180,
        "Final Output",
        enable_alpha=False,
        alpha_color=(0, 0, 0),
        threshold=0.02,
    )

    for n in (
        n_grad_x,
        n_levels_x,
        n_grad_y,
        n_levels_y,
        n_plume_mask,
        n_time,
        n_worley,
        n_fbm,
        n_noise_mix,
        n_plume_raw,
        n_warp,
        n_wisp_cutoff,
        n_ramp,
        n_quantize,
        n_kuwahara,
        n_sobel,
        n_out,
    ):
        g.add_node(n)

    # Wire Plume Column & Vertical Fade
    g.connect(n_grad_x.id, "out", n_levels_x.id, "in")
    g.connect(n_grad_y.id, "out", n_levels_y.id, "in")
    g.connect(n_levels_x.id, "out", n_plume_mask.id, "a")
    g.connect(n_levels_y.id, "out", n_plume_mask.id, "b")

    # Wire Time -> WorleyNoise & FBMNoise -> Blend
    g.connect(n_time.id, "out", n_worley.id, "offset_y")
    g.connect(n_time.id, "out", n_fbm.id, "offset_y")
    g.connect(n_worley.id, "out", n_noise_mix.id, "a")
    g.connect(n_fbm.id, "out", n_noise_mix.id, "b")

    # Wire Plume Mask + Billow Noise -> DomainWarp -> Levels
    g.connect(n_plume_mask.id, "out", n_plume_raw.id, "a")
    g.connect(n_noise_mix.id, "out", n_plume_raw.id, "b")
    g.connect(n_plume_raw.id, "out", n_warp.id, "in")
    g.connect(n_fbm.id, "out", n_warp.id, "warp")
    g.connect(n_warp.id, "out", n_wisp_cutoff.id, "in")

    # Wire Levels -> ColorRamp -> Quantize -> Kuwahara -> SobelOutline -> Output
    g.connect(n_wisp_cutoff.id, "out", n_ramp.id, "in")
    g.connect(n_ramp.id, "out", n_quantize.id, "in")
    g.connect(n_quantize.id, "out", n_kuwahara.id, "in")
    g.connect(n_kuwahara.id, "out", n_sobel.id, "in")
    g.connect(n_sobel.id, "out", n_out.id, "in")

    g.selected_node_id = n_sobel.id
    return g


def build_stylized_rising_smoke_project(
    name: str = "StylizedRisingSmoke",
    ref_dir: str | Path = "ref",
) -> Project:
    """
    Builds a complete Texturang Project for Stylized Rising Smoke across 4 dungeon themes:
    - dungeon/amber: RisingSmoke_TorchPlume (warm amber/charcoal torch smoke)
    - dungeon/neutral: RisingSmoke_AshColumn (cool slate/ash dungeon smoke)
    - dungeon/magic: RisingSmoke_EldritchFumes (arcane violet/magenta rising fumes)
    - dungeon/snow: RisingSmoke_FrostSteam (pale icy subterranean steam)
    """
    ref_p = Path(ref_dir)
    palettes: List[ProjectPalette] = []
    if ref_p.exists():
        for pal_file in sorted(ref_p.glob("palette_*.json")):
            pal_id = f"pal_{pal_file.stem}"
            try:
                p = ProjectPalette.import_from_ref_file(pal_file)
                p.id = pal_id
                palettes.append(p)
            except Exception:
                pass

    if not palettes:
        palettes.append(ProjectPalette(id="pal_palette_amber", name="Amber", colors=[]))

    textures: List[TextureGraph] = [
        build_stylized_rising_smoke_graph(
            tex_id="tex_smoke_amber",
            name="RisingSmoke_TorchPlume",
            folder="dungeon/amber",
            color_low=(0, 0, 0),
            color_mid=(104, 78, 66),
            color_high=(238, 198, 148),
            ink_color=(20, 14, 22),
            seed=404,
        ),
        build_stylized_rising_smoke_graph(
            tex_id="tex_smoke_neutral",
            name="RisingSmoke_AshColumn",
            folder="dungeon/neutral",
            color_low=(0, 0, 0),
            color_mid=(82, 92, 118),
            color_high=(212, 220, 238),
            ink_color=(16, 18, 28),
            seed=414,
        ),
        build_stylized_rising_smoke_graph(
            tex_id="tex_smoke_magic",
            name="RisingSmoke_EldritchFumes",
            folder="dungeon/magic",
            color_low=(0, 0, 0),
            color_mid=(108, 64, 148),
            color_high=(218, 164, 248),
            ink_color=(22, 12, 34),
            seed=424,
        ),
        build_stylized_rising_smoke_graph(
            tex_id="tex_smoke_snow",
            name="RisingSmoke_FrostSteam",
            folder="dungeon/snow",
            color_low=(0, 0, 0),
            color_mid=(96, 128, 158),
            color_high=(230, 244, 255),
            ink_color=(18, 24, 36),
            seed=434,
        ),
    ]

    proj = Project(
        name=name,
        textures=textures,
        folders=["dungeon", "dungeon/amber", "dungeon/neutral", "dungeon/magic", "dungeon/snow"],
        palettes=palettes,
        active_texture_id=textures[0].id,
        active_palette_id=palettes[0].id if palettes else None,
        selected_folder="dungeon/amber",
        fps=30,
    )
    return proj


def build_magic_energy_fill_graph(
    tex_id: str = "tex_magic_energy_fill",
    name: str = "MagicEnergyFill",
    folder: str = "",
    width: int = 256,
    height: int = 256,
    color_low: RGB = (38, 46, 84),
    color_mid: RGB = (98, 112, 156),
    color_high: RGB = (205, 218, 248),
    void_color: RGB = (12, 14, 22),
    ink_color: RGB = (18, 20, 32),
    use_theme_palette: bool = False,
    palette_id: str = "pal_palette_magic",
    seed: int = 715,
    warp_seed: int = 303,
    initial_time: float = 0.5,
) -> TextureGraph:
    """
    Builds a procedural TextureGraph based on the Portal animation background ("BG")
    that gradually fills the screen with stylized magic energy (FBMNoise + DomainWarp +
    ColorRamp + Levels + Kuwahara + SobelOutline) as Time progresses from 0.0 to 1.0.
    """
    g = TextureGraph(
        id=tex_id,
        name=name,
        width=width,
        height=height,
        folder=folder,
    )
    g.time = initial_time

    # 1. Portal BG scrolling FBMNoise + DomainWarp
    n_time_scroll = create_node(
        "Time",
        -520,
        80,
        "Scroll Time",
        mode="Sawtooth",
        period=1.0,
        speed=1.0,
        phase=0.0,
        amplitude=-0.98,
        offset=0.0,
    )
    n_fbm = create_node(
        "FBMNoise",
        -280,
        80,
        "Base Noise",
        frequency=4,
        octaves=5,
        persistence=0.52,
        ridge=False,
        offset_x=0.0,
        offset_y=0.0,
        seed=seed,
    )
    n_warp = create_node(
        "DomainWarp",
        -40,
        80,
        "DomainWarp",
        strength=0.23,
        frequency=4,
        seed=warp_seed,
    )

    # 2. Colorize & Levels (Portal BG setup tuned for full-screen energy contrast)
    n_ramp = create_node(
        "ColorRamp",
        220,
        40,
        "Colorize",
        color_low=color_low,
        color_mid=color_mid,
        color_high=color_high,
        mid_pos=0.45,
    )
    n_levels = create_node(
        "Levels",
        450,
        40,
        "Levels",
        in_min=0.06,
        in_max=0.88,
        gamma=0.80,
        contrast=1.18,
        invert=False,
    )

    # 3. Progressive screen-filling mask driven by Time (t = 0.0 -> 0%, t = 1.0 -> 100%)
    n_time_fill = create_node(
        "Time",
        -40,
        280,
        "Fill Progress",
        mode="Linear",
        period=1.0,
        speed=1.0,
        phase=0.0,
        amplitude=1.45,
        offset=-0.32,
    )
    n_add_fill = create_node(
        "MathAdd",
        220,
        240,
        "Surge Field",
        value_a=0.0,
        value_b=0.0,
        clamp=False,
    )
    n_smooth = create_node(
        "MathSmoothstep",
        450,
        240,
        "Fill Mask",
        edge0=0.68,
        edge1=0.84,
        value=0.5,
    )

    # 4. Composite emerging magic energy over dark void
    n_void = create_node(
        "ConstantColor",
        450,
        -110,
        "Void BG",
        color=void_color,
    )
    n_blend = create_node(
        "Blend",
        700,
        120,
        "Reveal Energy",
        mode="Mix",
        opacity=1.0,
    )

    # 5. Portal stylization: Kuwahara painterly facets + SobelOutline ink contours
    n_kuw = create_node(
        "Kuwahara",
        930,
        120,
        "Kuwahara",
        radius=5,
        sharpness=5.5,
        mix=0.88,
    )
    n_sobel = create_node(
        "SobelOutline",
        1160,
        120,
        "SobelOutline",
        mode="Max RGB",
        pre_blur=0.5,
        strength=2.5,
        threshold=0.11,
        softness=0.15,
        thickness=1,
        ink_color=ink_color,
        bg_color=(255, 255, 255),
        composite=True,
        invert=False,
        opacity=1.0,
    )
    n_out = create_node("Output", 1400, 120, "Final Output")

    for n in (
        n_time_scroll,
        n_fbm,
        n_warp,
        n_ramp,
        n_levels,
        n_time_fill,
        n_add_fill,
        n_smooth,
        n_void,
        n_blend,
        n_kuw,
        n_sobel,
        n_out,
    ):
        g.add_node(n)

    if use_theme_palette:
        n_pal = create_node(
            "ThemePalette",
            -40,
            -90,
            "ThemePalette",
            palette_id=palette_id,
            role_blend=1.0,
        )
        g.add_node(n_pal)
        g.connect(n_pal.id, "shadow", n_ramp.id, "color_low")
        g.connect(n_pal.id, "mid", n_ramp.id, "color_mid")
        g.connect(n_pal.id, "highlight", n_ramp.id, "color_high")

    g.connect(n_time_scroll.id, "out", n_fbm.id, "offset_y")
    g.connect(n_fbm.id, "out", n_warp.id, "in")
    g.connect(n_warp.id, "out", n_ramp.id, "in")
    g.connect(n_ramp.id, "out", n_levels.id, "in")

    g.connect(n_warp.id, "out", n_add_fill.id, "a")
    g.connect(n_time_fill.id, "out", n_add_fill.id, "b")
    g.connect(n_add_fill.id, "out", n_smooth.id, "in")

    g.connect(n_void.id, "out", n_blend.id, "a")
    g.connect(n_levels.id, "out", n_blend.id, "b")
    g.connect(n_smooth.id, "out", n_blend.id, "mask")

    g.connect(n_blend.id, "out", n_kuw.id, "in")
    g.connect(n_kuw.id, "out", n_sobel.id, "in")
    g.connect(n_sobel.id, "out", n_out.id, "in")

    g.selected_node_id = n_sobel.id
    return g


def build_magic_energy_fill_project(
    name: str = "MagicEnergyFill",
    ref_dir: str | Path = "ref",
) -> Project:
    """
    Builds a complete Texturang Project where stylized FBMNoise magic energy
    (based on the background of the Portal animation) gradually fills the screen
    from t = 0.0 to t = 1.0:
    - MagicEnergyFill: Portal BG indigo/slate/periwinkle magic energy gradually filling the screen
    - MagicEnergyFill_Arcane: ThemePalette ('pal_palette_magic') eldritch amethyst/magenta/custard variant
    """
    from texturang.model import ProjectRenderJob

    ref_p = Path(ref_dir)
    palettes: List[ProjectPalette] = []
    if ref_p.exists():
        for pal_file in sorted(ref_p.glob("palette_*.json")):
            pal_id = f"pal_{pal_file.stem}"
            try:
                p = ProjectPalette.import_from_ref_file(pal_file)
                p.id = pal_id
                palettes.append(p)
            except Exception:
                pass

    if not palettes:
        palettes.append(ProjectPalette(id="pal_palette_magic", name="Magic", colors=[]))

    tex_portal_bg = build_magic_energy_fill_graph(
        tex_id="tex_magic_energy_fill",
        name="MagicEnergyFill",
        folder="",
        width=256,
        height=256,
        color_low=(38, 46, 84),
        color_mid=(98, 112, 156),
        color_high=(205, 218, 248),
        void_color=(12, 14, 22),
        ink_color=(18, 20, 32),
        use_theme_palette=False,
        seed=715,
        warp_seed=303,
        initial_time=0.5,
    )
    tex_arcane = build_magic_energy_fill_graph(
        tex_id="tex_magic_energy_fill_arcane",
        name="MagicEnergyFill_Arcane",
        folder="",
        width=256,
        height=256,
        color_low=(57, 32, 97),
        color_mid=(130, 46, 129),
        color_high=(240, 242, 166),
        void_color=(16, 12, 24),
        ink_color=(18, 14, 28),
        use_theme_palette=True,
        palette_id="pal_palette_magic",
        seed=715,
        warp_seed=303,
        initial_time=0.5,
    )

    textures = [tex_portal_bg, tex_arcane]
    render_job = ProjectRenderJob(
        id="job_magic_fill",
        name="Default Render Job",
        texture_ids=[tex_portal_bg.id, tex_arcane.id],
        output_format="PNG",
        start_time=0.0,
        end_time=1.0,
        fps=24,
        enabled=True,
        override_width=512,
        override_height=512,
        output_dir=None,
    )

    proj = Project(
        name=name,
        textures=textures,
        folders=[],
        palettes=palettes,
        render_jobs=[render_job],
        active_texture_id=tex_portal_bg.id,
        active_palette_id="pal_palette_magic",
        selected_folder="",
        fps=30,
    )
    return proj
