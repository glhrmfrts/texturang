# Texturang Node Catalog & Gothic Anime Material Recipes

Use this reference to wire clean, non-destructive graphs using Texturang's built-in Basic and Paid nodes. Always prefer composing existing nodes + reusable Subgraphs before authoring a new Python node.

---

## 1. Essential Style & Palette Backbone Nodes

### `ThemePalette` (paid / Generator)
Derives a full set of harmonious dark-fantasy material color roles from any `ProjectPalette` (selected via `palette_id` and `role_blend`).
- **Params**: `palette_id` (string palette ID), `role_blend` (float `0.0–1.0`, default `1.0`).
- **Outputs**:
  - Stone: `stone_base`, `stone_light`, `stone_shadow`, `stone_inlay`
  - Wood: `wood_base`, `wood_light`, `wood_dark`, `wood_warm`
  - Ink: `ink`, `ink_soft`
  - Metal: `iron_base`, `iron_light`, `iron_dark`, `brass_base`, `brass_light`, `brass_shadow`, `brass_spec`
  - Organic / Eldritch: `flesh_base`, `flesh_dark`, `flesh_bright`, `flesh_highlight`, `crevice_deep`, `vein_color`, `eldritch_glow`, `fur_base`, `fur_dark`, `fur_light`, `flesh_raw`, `decay_color`, `bone_incisor`, `eye_color`

### `PaletteColor` (basic / Generator)
Pulls an exact named swatch from a `ProjectPalette` (great when you need exact custom accent colors like mossy green, stained glass crimson, parchment cream, or arcane cyan that `ThemePalette` does not expose directly).
- **Params**: `palette_id`, `color_name`, `color` (RGB fallback tuple).
- **Outputs**: `out` (color).

### `NoiseLayer` (paid / Generator)
Seamless painterly surface grain tinted around a base color.
- **Inputs**: `base_color` (color), `offset_x`, `offset_y`.
- **Params**: `color` (RGB), `variance` (`0.05–0.14`), `seed`.
- **Outputs**: `out` (color).

### Hand-Drawn Anime NPR Filter Stack (basic / Stylized)
Use these to convert procedural height/noise graphs or custom layered shapes into hand-inked anime style, ideally wrapped inside a reusable **`GothicInkFinish` Subgraph**:
- `Kuwahara`: `in`, `mask` -> `out`, `height`. Params: `radius` (2–4), `sharpness` (8.0–12.0), `mix` (0.7–1.0). Flattens noisy micro-detail into clean painterly brush planes.
- `Quantize`: `in`, `mask` -> `out`, `height`. Params: `mode` (`Luminance`, `RGB Channels`, `Adaptive Colors`, `Project Palette`), `levels` (4–6), `softness` (0.15–0.3), `dither` (0.0–0.1), `palette_id`, `mix` (0.5–1.0).
- `CrossHatch`: `in`, `base`, `ink_color` -> `out`, `mask`. Params: `density` (36–64), `angle` (45.0), `flow_align` (0.35–0.5), `levels` (2–3), `threshold` (0.50–0.65), `line_width` (0.30–0.42), `wobble` (0.20–0.35), `composite` (True), `opacity` (0.45–0.75), `seed`.
- `XDoGLines`: `in`, `base`, `ink_color` -> `out`, `mask`, `lines`. Params: `sigma` (1.0–1.4), `k_ratio` (1.6), `tau` (0.98), `epsilon` (-0.01), `phi` (18–25), `wobble` (0.002–0.004), `composite` (True), `opacity` (0.85–1.0), `seed`.
- `SobelOutline`: `in`, `base`, `ink_color` -> `out`, `mask`. Params: `mode` (`Max RGB` / `Luminance` / `Color Distance`), `pre_blur` (0.5–1.0), `strength` (2.0–3.0), `threshold` (0.12–0.20), `softness` (0.12), `thickness` (1–2), `composite` (True), `opacity` (0.85–1.0).
- `HatchingCracks`: `in` -> `out`. Params: `ink_color`, `hatch_freq` (32–48), `hatch_opacity` (0.25–0.40), `cracks` (6–14), `seed`.
- `PaperGrain`: `in`, `ink_mask`, `paper_color` -> `out`, `grain`. Params: `grain_strength` (0.14–0.24), `fiber_scale` (10–16), `ink_bleed` (0.15–0.25), `vignette` (`0.0` for tileable! `0.10–0.20` for framed props), `tint_amount` (0.05–0.12), `seed`.

---

## 2. Architectural & Prop Stylized Nodes (Paid Catalog)

| Material / Asset | Primary Node(s) | Key Params & Choices |
| :--- | :--- | :--- |
| **Flagstone Floor / Ashlar Wall / Stone Steps** | `InkedStoneGrid` | `columns`, `rows`, `row_shift` (`0.0` for floor slabs, `0.5` for running-bond ashlar walls), `mortar_width` (4–6), `tone_min` (`0.30`), `tone_max` (`0.72`), `chip_corners` (True/False), `seed`. |
| **Radial / Circular Stone Floor (Dungeon hubs, sanctuaries)** | `InkedRadialStone` | `rings` (4–6), `base_segments` (8–12), `center_radius` (0.14), `ring_shift` (0.5), `zoom`, `tile_x`, `tile_y`, `mortar_width` (4–5), `chip_corners` (True), `seed`. |
| **Gothic Aisle / Carved Stone Trim** | `InkedStoneGrid` -> `GothicRibInlay` | `cycles` (4), `curb_margin` (36), `curb_width` (32), `rib_width` (30), `arch_reach` (0.58), `arch_span` (1.5), `joint_divisions` (9), `side_curbs` (True). |
| **Floor / Wall Wood Planks (Staggered)** | `StaggeredWoodPlanks` | `orientation` (`Vertical` / `Horizontal`), `planks` (6–10), `joints_per_plank` (2–3), `seam_width` (3), `grain_lines` (5–7), `nail_heads` (True), `knots_prob` (0.35), `tone_variance` (0.42), `cross_hatching` (True). |
| **Pew / Bench / Heavy Beam Planks** | `TimberPlankGrid` -> `WoodGrainWaves` -> `PlankEndCaps` | `planks` (4–6), `columns` (1–2), `alt_shift` (0.22), `mortar_width` (5). |
| **Uniform Worn Timber (Beams, furniture bases)** | `UniformWornTimber` | `grain_density` (24), `grain_waviness` (8.0), `knots`, `splits`, `notches`, `bevel_width`, `chip_bevels`, `cross_hatching`, `wear_polish`. |
| **Half-Timber & Stained Plaster Walls** | `HalfTimberPlaster` | `style`: `Wainscoted`, `CrossBraced`, `VerticalStuds`, `PlasterOnly`; `bays`, `beam_width`, `wainscot_ratio`, `plaster_cracks`, `stain_amount`, `cross_hatching`. |
| **Crates, Paneled Doors, Cabinets** | `MedievalTimberPanel` | `style`: `CrateZBrace`, `PaneledDoor`, `CabinetFront`; `frame_width`, `slats`, `iron_hardware`, `cross_hatching`. |
| **Barrels (Side & Lid)** | Side: `BarrelStaves` -> `BarrelIronHoops`<br>Lid: `BarrelChimeRim` -> `BarrelHeadDisc` -> `BarrelBunghole` | `staves` (8), `grain_lines` (5), `rivet_radius` (5), `notches` (16), `planks` (5). |
| **Round Tabletops / Stools** | `RoundTimberTabletop` | `radius_ratio` (0.46), `planks` (6), `rim_width` (14), `mug_rings`, `knife_marks`. |
| **Forged Iron Doors, Grates, Straps, Slate** | `InkedStoneGrid` (or `UniformWornTimber`) -> `IronReinforcement` | `style`: `CrossGrid`, `Straps`, `CornerBrackets`, `BorderFramed`; `columns`, `rows`, `strap_width`, `rivet_spacing`, `chip_bevels`, `cross_hatching`. |
| **Aged Brass / Gold Trim / Reliquaries** | `UniformAgedBrass` | `hammer_facets`, `scratches`, `filigree`, `studs`, `verdigris_patina`, `chip_bevels`, `cross_hatching`. |
| **Gothic Frames / Paintings / Altars** | `GothicPictureFrame` | `style`: `GildedMiteredFrame`, `CarvedStoneFrame`, `IronBoundTimberFrame`, `CathedralReliquaryFrame`; `frame_thickness`, `corner_clasps`, `chipped_bevels`. |
| **Gothic Plaques / Signboards / UI Panels** | `GothicUIPlaque` / `GothicUIRectangle` / `TavernNoticeBoard` | `corner_chamfer`, `border_width`, `studs`, `paper_count`, `chipped_bevels`, `cross_hatching`. |
| **Rugs, Carpets, Tapestries** | `WovenTavernRug` | `style`: `HearthStriped`, `GothicBorder`, `SimpleDoormat`; `fringe_sides`: `TopBottom`, `LeftRight`, `None`; `fray_amount`, `wear_amount`, `weave_density`. |
| **Leaded / Mullioned Windows** | `TavernWindowMullion` | `style`: `Grid`, `DiamondLead`; `panes_x`, `panes_y`, `frame_width`, `mullion_width`, `sheen_strength`. |
| **Eldritch / Organic / Corruption** | `EldritchFleshHeart`, `EldritchBrain`, `EldritchStomach`, `RatTopDown` | Various occult/visceral styles; wire `ThemePalette` flesh/vein/glow roles. |

---

## 3. Procedural Composition Recipes (Using Basic Nodes + NPR Stack)

When a surface is NOT directly covered by a specialized paid node (e.g., **mossy cobble, damp dirt/mud, cracked flagstones with puddles, volcanic basalt, rune-carved stone, stained glass rose window, cloth banner, water/sewer grime, chains/grate**), compose basic nodes + stylized filters:

### Recipe A: Hand-Inked Cobblestone / Irregular Flagstone
1. `WorleyNoise` (`cells_x: 7, cells_y: 7, jitter: 0.78, mode: "F2-F1 (Borders)"`) -> `DomainWarp` (`strength: 0.035, frequency: 4`) -> `Levels` (`in_min: 0.04, in_max: 0.28, contrast: 1.4`) = **stone mask / bevel height**.
2. `WorleyNoise` (same seed, `mode: "Cell ID"`) -> `DomainWarp` (same params) -> `ColorRamp` (wired to `ThemePalette`: `stone_shadow`, `stone_base`, `stone_light`) = **per-stone flat color**.
3. `BevelRelief` on stone height (`azimuth: 135, elevation: 42, strength: 4.5, ambient: 0.35`) -> `Blend` (`Multiply`, opacity `0.45`) over per-stone color.
4. `Levels` (inverted border mask for thick mortar) -> `Blend` (`Mix`) with `ThemePalette.ink` so dark mortar cleanly separates every cobble.
5. Pass through `CallSubGraph` (`GothicInkFinish`) -> `Output`.

### Recipe B: Damp Moss / Grime / Bloodstain Overlay on Stone or Wood
1. Start with any base stone/wood node (`InkedStoneGrid`, `StaggeredWoodPlanks`, etc.).
2. Mask: `FBMNoise` (`frequency: 4, octaves: 5, persistence: 0.55`) -> `DomainWarp` (`strength: 0.08`) -> `Levels` (`in_min: 0.52, in_max: 0.68, contrast: 1.6`) -> sharp cel-edged organic puddle/moss silhouette!
3. Fill color: `FBMNoise` (`frequency: 8`) -> `ColorRamp` (moss dark / moss mid / moss highlight from `PaletteColor` nodes) -> `Kuwahara` (`radius: 2`) -> `Quantize` (`levels: 3`).
4. Outline the moss/puddle patch: `SobelOutline` on the mask (`ink_color` = `ThemePalette.ink`, `composite: False`) -> blend ink border around the patch!
5. `Blend` (`Mix`, mask = moss mask, opacity `0.85–0.95`) over base stone -> `Output`.

### Recipe C: Gothic Arch / Banner / Crest / Grate Using Primitives
1. Background via `NoiseLayer` or `InkedStoneGrid` or `WovenTavernRug`.
2. Layer `DrawRectangle`, `DrawCircle`, `DrawPolygon`, `DrawArcPie`, `DrawLine`, `DrawTriangle`, `DrawText` (each supports `filled`, `fill_color`, `outline_width`, `outline_color`, `tile_wrap`).
3. Apply `HatchingCracks` or `CrossHatch` + `PaperGrain` (or `GothicInkFinish` subgraph) to unify crisp vector primitives with hand-drawn ink tooth.

### Recipe D: Reusable `GothicInkFinish` Subgraph (Recommended in Every Project)
Create a Subgraph (`is_subgraph=True`, folder `"_subgraphs"`) that standardizes the project's anime hand-drawn finish:
- `SubGraphInput` (`color`, `mask`)
- -> `Kuwahara` (`radius: 2`, `sharpness: 9.0`, `mix: 0.55`)
- -> `CrossHatch` (`density: 44`, `levels: 2`, `threshold: 0.42`, `line_width: 0.34`, `wobble: 0.25`, `composite: True`, `opacity: 0.45`, `ink_color` from `ThemePalette.ink`)
- -> `XDoGLines` (`sigma: 1.1`, `k_ratio: 1.6`, `tau: 0.98`, `epsilon: -0.01`, `phi: 20.0`, `wobble: 0.0025`, `composite: True`, `opacity: 0.65`, `ink_color` from `ThemePalette.ink`)
- -> `PaperGrain` (`grain_strength: 0.14`, `fiber_scale: 12`, `ink_bleed: 0.12`, `vignette: 0.0`, `tint_amount: 0.05`)
- -> `SubGraphOutput` (`color`, `mask` passed through)

> **Tip**: Keep `XDoGLines` opacity gentle (`0.45–0.70`) when applied on top of paid nodes that already draw crisp ink lines (`InkedStoneGrid`, `StaggeredWoodPlanks`, etc.), or use a lighter `GothicWeatherFinish` subgraph (`NoiseLayer` + subtle `CrossHatch` + `PaperGrain` with `vignette: 0.0`) so lines don't double-thicken.

---

## 4. Port & Connection Gotchas to Avoid

- **Exact port names matter**: Check `NODE_SPECS` before wiring.
  - `Output` expects `in` (and optional `alpha_color`).
  - `SubGraphInput` outputs `color` and `mask` (not `out`).
  - `SubGraphOutput` inputs `color` and `mask` (not `in`).
  - `CallSubGraph` inputs `color`, `mask` and outputs `color`, `mask` (param: `subgraph_id` matching the subgraph's `id`).
  - `Blend` inputs `a`, `b`, `mask` -> output `out`.
  - `ColorRamp` inputs `in`, `color_low`, `color_mid`, `color_high` -> output `out`.
  - `NoiseLayer` input is `base_color` (not `color` or `in`).
  - `Grayscale`, `Luminance`, `FindEdges`, `GaussianBlur`, `SlabStylized` use `rgb` or `input` — verify via `scripts/validate_txproj.py`!
- **Color params**: In JSON `.txproj`, RGB colors are `[r, g, b]` integer lists (0–255); in Python `create_node()`, pass `(r, g, b)` tuples.
- **No cycles**: `TextureGraph.connect()` rejects cycles and overwrites any prior connection to the same `(to_node_id, to_port)`.
