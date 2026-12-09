# Texturang Node Catalog & Retro PSX Material Recipes

This reference documents how to wire Texturang's native Basic & Paid nodes at **64x64 / 128x128 / 128x256** native resolutions to produce gritty, hardware-authentic **PS1 survival-horror / dark RPG** textures.

---

## 1. Core PSX Subgraphs (Include in Every Project under `_subgraphs/`)

### Subgraph A: `PSXClutDither` (Strict 16-Color PS1 CLUT Look)
Locks any procedural texture onto the project's extracted 16-color RGB555 CLUT palette with authentic 4x4 Bayer dithering!
1. `SubGraphInput` (`color`, `mask`)
2. -> `Filter` (`mode: "Sharpen"`, `radius: 1.0`, `amount: 0.45`) — enhances low-res pixel crispness before quantization.
3. -> `Quantize` (`mode: "Project Palette"`, `palette_id: "pal_<env>_clut"`, `levels: 16`, `softness: 0.0`, `dither: 0.52`, `mix: 1.0`) — maps every pixel to the nearest 16-color CLUT swatch with ordered 4x4 Bayer dithering!
4. -> `SubGraphOutput` (`color`, `mask`)

> **When to use**: Ideal for standard floors, concrete, plaster, rust, wood, metal panels, and grime so the entire room shares one tight, unmistakable PS1 VRAM color table.

### Subgraph B: `PSXRGB555Dither` (5-Bit Hardware Depth + Adaptive 24–32 Colors)
Preserves custom accent hues (like pediatric murals, glowing ECG/MRI monitors, caution tape, or occult sigils) while enforcing authentic PS1 15-bit color depth and gritty Bayer dithering:
1. `SubGraphInput` (`color`, `mask`)
2. -> `Filter` (`mode: "Sharpen"`, `radius: 1.0`, `amount: 0.35`)
3. -> `Quantize` (`mode: "RGB Channels"`, `levels: 12`, `softness: 0.0`, `dither: 0.48`, `mix: 1.0`) — steps R/G/B into crunchy retro hardware levels with 4x4 Bayer dithering!
4. -> `Quantize` (`mode: "Adaptive Colors"`, `levels: 24`, `softness: 0.0`, `dither: 0.35`, `mix: 1.0`) — compresses total colors to a strict `<= 24`-color PS1 local CLUT (always keep `mix: 1.0` so intermediate colors are never blended back in).
5. -> `SubGraphOutput` (`color`, `mask`)

### Subgraph C: `PSXGrimeAndAO` (Vertical Wall Dampness & Gritty Pixel Noise)
Adds survival-horror damp stains, ceiling/floor contact AO, and scanned-texture grit before quantization:
1. `SubGraphInput` (`color`, `mask`)
2. Branch 1 (Grit): `FBMNoise` (`frequency: 12`, `octaves: 3`, `persistence: 0.65`) -> `Levels` (`in_min: 0.25, in_max: 0.80, contrast: 1.25`) -> `Blend` (`Multiply`, `opacity: 0.22`) onto caller `color`.
3. Branch 2 (Rust/Grime patches): `FBMNoise` (`frequency: 3`, `octaves: 4`, `persistence: 0.58`) -> `DomainWarp` (`strength: 0.06`) -> `Levels` (`in_min: 0.52, in_max: 0.78`) -> `Blend` (`Multiply`, `opacity: 0.42`, `b` = `PaletteColor` Rust/Mold shadow).
4. -> `SubGraphOutput` (`color`, `mask`)

---

## 2. PSX Material Recipes (Native 64x64 / 128x128 / 128x256)

### Recipe 1: PSX Grimy Floor Tiles / Concrete Slabs (`128x128`, tileable)
- `BrickGrid` (`columns: 4`, `rows: 4`, `row_offset: 0.0`, `mortar: 0.06`, `bevel: 0.14`, `variation: 0.35`) -> `BevelRelief` (`azimuth: 135, elevation: 38, strength: 4.0, ambient: 0.35`)
- Blend `FBMNoise` (`frequency: 6, octaves: 4`) via `Blend(Multiply, 0.35)` to break up clean procedural tiles into scanned-photo concrete grit.
- Map through `ColorRamp` wired to CLUT dark/mid/light stone swatches.
- Optional rust/blood/damp overlay via `FBMNoise` -> `Levels` -> `Blend(Multiply/Mix)`.
- Finish through `CallSubGraph(PSXClutDither)` -> `Output`.

### Recipe 2: PSX Running-Bond Brick / Damp Masonry (`128x128`, tileable)
- `BrickGrid` (`columns: 4`, `rows: 8`, `row_offset: 0.5`, `mortar: 0.08`, `bevel: 0.20`, `variation: 0.45`) -> `DomainWarp` (`strength: 0.015`, `frequency: 6`) for slight crumbling imperfection.
- `BevelRelief` + high-freq `FBMNoise` (`frequency: 14`, `octaves: 3`) multiplied for gritty brick surface pores.
- `ColorRamp` (CLUT brick shadow / mid / dusty highlight) -> `CallSubGraph(PSXGrimeAndAO)` -> `CallSubGraph(PSXClutDither)` -> `Output`.

### Recipe 3: PSX Cobblestone / Broken Cracked Asphalt (`128x128`, tileable)
- `WorleyNoise` (`cells_x: 5, cells_y: 5, jitter: 0.82, mode: "F2-F1 (Borders)"`) -> `Levels` (`in_min: 0.03, in_max: 0.22`) for chunky 1–2 px dark crevices.
- Combine with `WorleyNoise` (`mode: "Cell ID"`, same seed) -> `ColorRamp` + `BevelRelief` -> `CallSubGraph(PSXGrimeAndAO)` -> `CallSubGraph(PSXClutDither)`.

### Recipe 4: PSX Rusted Industrial Metal / Grate / Panel (`128x128` or `64x64`)
- Base plates via `BrickGrid` (`columns: 2, rows: 2, row_offset: 0.0, mortar: 0.05, bevel: 0.18`) or `IronReinforcement` (`strap_width: 24, rivet_spacing: 64, rivet_radius: 6, cross_hatching: False`).
- Rust corrosion patches: `FBMNoise` (`frequency: 4, octaves: 5, ridge: False`) -> `Levels` (`in_min: 0.46, in_max: 0.70, contrast: 1.4`) blending `PaletteColor` Rust Mid / Rust Dark over cold steel.
- Add vertical grime streaks via stretched `FBMNoise` (`TransformScale` `scale_x: 2.5, scale_y: 0.4, edge_mode: "Tile", interpolation: "Nearest"`).
- Finish through `CallSubGraph(PSXClutDither)` -> `Output`.

### Recipe 5: PSX Peeling Wallpaper / Stained Hospital or Mansion Plaster (`128x128` or `128x256`)
- Combine `FBMNoise` (`frequency: 4, octaves: 5`) + `DomainWarp` (`strength: 0.07`) -> `ColorRamp` (exposed concrete shadow / stained plaster / faded highlight).
- Add vertical ceiling/baseboard AO using `Gradient` (`mode: "Vertical"`) shaped via `MathSub`/`MathAbs` or `Levels` multiplied at top and bottom edges so walls look grounded in PS1 rooms!
- Finish through `CallSubGraph(PSXClutDither)` or `PSXRGB555Dither`.

### Recipe 6: PSX Cutout Grate / Chain / Barred Fence (`64x64` or `128x128`, 1-bit alpha)
- Background `ConstantColor((0, 0, 0))` (PS1 chroma-key black).
- Layer `DrawRectangle` / `DrawLine` / `DrawCircle` bars & rivets with crisp `outline_width: 1` or `0` (chunky metallic fill + 1 px top-left specular pixel line).
- Pass through `CallSubGraph(PSXRGB555Dither)` -> `Output(enable_alpha=True, alpha_color=(0, 0, 0), threshold=0.08)`.

### Recipe 7: Repurposing Existing Paid Architectural Nodes for PSX!
Texturang's existing paid architectural nodes (`StaggeredWoodPlanks`, `HalfTimberPlaster`, `MedievalTimberPanel`, `InkedStoneGrid`, `HospitalTileWall`, `HospitalCeilingGrid`, `HospitalDoorPanel`, `HospitalMonitorScreen`, `TavernWindowMullion`, `WovenTavernRug`) scale automatically to `128x128` / `128x256`!
- **Critical PSX tuning when using paid nodes**:
  - Turn **`cross_hatching=False`** (anime cross-hatching turns into messy noise at 64–128px; PSX relies on **Bayer dithering** and **pixel grain** instead!).
  - Reduce grid densities (`tile_cols: 6` instead of `10–12`, `planks: 4–6` instead of `8–10`) so individual tiles/planks have ≥ 12–24 pixels of breathing room!
  - Always add a crunchy `NoiseLayer` (`variance: 0.10–0.15`, `Blend` Multiply/Mix `0.25`) *before* `CallSubGraph(PSXClutDither)` or `CallSubGraph(PSXRGB555Dither)` so the output loses its clean comic-book look and gains authentic gritty 1998 PS1 texture crunch!

---

## 3. PSX Pitfalls to Strictly Avoid

- **Do NOT use `Kuwahara`, `XDoGLines`, `CrossHatch`, or heavy `GaussianBlur`** on PSX textures — those create smooth anime/watercolor brushwork that kills low-res pixel crispness.
- **Do NOT use `PaperGrain`** (paper tooth is for hand-drawn ink illustration; use high-frequency `FBMNoise` / `NoiseLayer` + `Quantize(dither=...)` for PSX grit).
- **Do NOT leave `softness > 0.0` in `Quantize`** — soft quantization re-introduces smooth anti-aliased intermediate colors that violate PS1 CLUT limits.
- **Always use `interpolation: "Nearest"`** in `TransformScale` whenever transforming pixel layers.
- **Never apply `Vignette`** on tileable floors, walls, or ceilings.
