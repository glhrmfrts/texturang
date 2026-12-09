---
name: retro-psx-env-txproj
description: >-
  Craft a complete, non-destructive Texturang (.txproj) procedural texture project
  in a gritty Retro PSX (PlayStation 1) pixelated survival-horror / dark RPG style
  from a top-down environment map and 3D concept images. Use this skill whenever the
  user provides a top-down map, floorplan, or 3D concept art for an environment and
  asks to build a Texturang project or texture pack in a PS1, PSX, low-res retro 3D,
  dithered, or pixelated aesthetic.
---

# Retro PSX Pixelated Environment to Texturang Project

Transform a **top-down environment map** and **3D concept images** into a production-ready, non-destructive Texturang (`.txproj`) project in an authentic **PlayStation 1 (PSX) survival-horror / dark RPG pixelated aesthetic** (native `64x64` / `128x128` / `128x256` texels, 5-bit RGB555 color depth, 16-color CLUT quantization, ordered 4x4 Bayer dithering, and baked crevice AO).

Consult the bundled references as needed:
- PS1 hardware limits, RGB555/CLUT rules, Bayer dithering, and visual QA checklist: [PSX Style Guide](./references/psx_style_guide.md)
- PSX Subgraphs, node recipes, low-res tuning, and pitfalls to avoid: [PSX Node Recipes](./references/psx_node_recipes.md)
- Native resolution budgets, `.txproj` schema, CLUT setup, and custom node guidelines: [Project Schema](./references/txproj_schema.md)

---

## Workflow

### Phase 1: Ingest & Analyze Visual References
1. Inspect every provided **top-down map** and **3D concept image** directly with `read_file`.
2. Draft a concise **PSX Environment Material Manifest** organized into folders (`floors`, `walls`, `woodwork`, `metalwork`, `props`, plus `_subgraphs`):
   - **Texture Name & Folder** (e.g., `floors/WardLinoleumPSX`, `walls/WardCorridorTilePSX`, `metalwork/ElevatorDoorsPSX`)
   - **Native PSX Resolution** (`64x64` small props/decals, `128x128` standard tileable floors/walls/props, `128x256` tall split walls/doors, `256x256` max for complex murals/atlases)
   - **Quantization Mode**: `PSXClutDither` (strict 16-color CLUT lock) vs. `PSXRGB555Dither` (15-bit RGB555 + 24–32 color local CLUT for colorful murals/monitors/emissives)
   - **Tiling / Transparency**: Seamless tileable (`vignette=0.0`), framed prop, or 1-bit chroma-key cutout (`Output(enable_alpha=True, alpha_color=(0,0,0), threshold=0.08)`).
   - **Implementation Strategy**: Prefer existing Basic/Paid nodes (with `cross_hatching=False` and chunky low-res proportions) + reusable PSX Subgraphs; only author a new `paid_node` if a signature surface cannot be cleanly represented.
3. Default output project path to `projects/<EnvironmentName>PSX.txproj` unless the user specifies an exact path.

### Phase 2: Extract & Harmonize the PS1 RGB555 CLUT
1. Run the PSX CLUT extractor across all reference images to generate an RGB555-snapped 16-color palette and Bayer dither preview:
   ```powershell
   python .agents/skills/retro-psx-env-txproj/scripts/extract_psx_clut.py `
     --images <map_image> <concept_3d_1> [<concept_3d_2> ...] `
     --name "<Environment Name> PSX CLUT" `
     --id pal_<env_slug>_clut `
     --colors 16 --accents 4 `
     --out-json <scratch_dir>/psx_clut.json `
     --out-swatch <scratch_dir>/psx_clut_swatch.png
   ```
2. Inspect `<scratch_dir>/psx_clut_swatch.png` with `read_file`. Verify the 4x4 Bayer dither ramp blends smoothly across the environment's murky shadows, architectural midtones, highlights, and key survival-horror accents (rust, dried blood, mold, phosphor cyan, warning yellow).
3. Add a secondary RGB555-snapped `pal_<env_slug>_accents` palette for exact named `PaletteColor` lookups (if the environment has distinct props like murals, CRT monitors, or sigils), plus optional built-in themes from `ref/palette_*.json` for alternate biome remixes.

### Phase 3: Build Reusable PSX Subgraphs & Optional Custom Nodes
1. Create core PSX Subgraphs under `folder="_subgraphs"` (`is_subgraph=True`, with `SubGraphInput` + `SubGraphOutput`):
   - **`PSXClutDither`**: `Filter(Sharpen)` -> `Quantize(mode="Project Palette", palette_id="pal_<env_slug>_clut", softness=0.0, dither=0.52)`.
   - **`PSXRGB555Dither`**: `Filter(Sharpen)` -> `Quantize(mode="RGB Channels", levels=12, softness=0.0, dither=0.48, mix=1.0)` -> `Quantize(mode="Adaptive Colors", levels=24, softness=0.0, dither=0.35, mix=1.0)`.
   - **`PSXGrimeAndAO`**: High-frequency scanned pixel grit + warped rust/damp stain overlay multiplied onto architectural surfaces before dithering.
2. **Avoid anti-PSX filters**: Do **not** use `Kuwahara`, `XDoGLines`, `CrossHatch`, `PaperGrain`, or heavy `GaussianBlur` on PSX graphs. Set `cross_hatching=False` on any paid architectural nodes, lower tile/plank counts so texels stay chunky, and always use `interpolation="Nearest"` on `TransformScale`.
3. Only author a new `paid_node` in `texturang/paid_nodes/` (registered in `texturang/nodes_paid.py` with unit tests at `64x64` and `128x128`) if a signature environment asset genuinely requires custom geometry.

### Phase 4: Construct the `.txproj` Programmatically
1. Build the project using `texturang.model` (`Project`, `TextureGraph`, `ProjectPalette`, `ProjectRenderJob`, `GraphComment`) and `texturang.nodes.create_node`.
2. Enforce PSX craftsmanship on every graph:
   - Native PSX dimensions (`64`, `128`, or `256`).
   - Wire colors through `PaletteColor` / `ThemePalette` referencing the project's RGB555 CLUT palettes.
   - Bake subtle crevice/top-bottom contact AO and gritty `NoiseLayer`/`FBMNoise` pixel grain *before* calling `PSXClutDither` or `PSXRGB555Dither`.
   - Keep node layouts clean left-to-right (`x` step ~220–240 px, `y` lanes ~160–200 px) with clear titles and `GraphComment` annotations.
   - Configure an enabled `ProjectRenderJob` targeting all top-level textures (excluding subgraphs) with `override_width=None, override_height=None` so exported PNGs stay pixel-exact.
3. Save via `project.save_to_file("projects/<EnvironmentName>PSX.txproj")`.

### Phase 5: Validate, Render Nearest-Neighbor Sheet & Visually Critique
1. **Structural & PSX Hardware Audit**:
   ```powershell
   python .agents/skills/retro-psx-env-txproj/scripts/validate_txproj.py `
     --project projects/<EnvironmentName>PSX.txproj
   ```
   Verify **0 errors**, check native resolutions (`<= 256px`), and audit unique color counts per texture (resolve any unexpectedly high color counts that skipped `Quantize`).
2. **Pixel-Exact Export & Nearest-Neighbor Contact Sheet**:
   ```powershell
   python .agents/skills/retro-psx-env-txproj/scripts/render_psx_contact_sheet.py `
     --project projects/<EnvironmentName>PSX.txproj `
     --output-dir exports `
     --sheet-out exports/<EnvironmentName>PSX/<EnvironmentName>PSX_ContactSheet.png
   ```
3. **Visual Self-Inspection**:
   - Inspect the nearest-neighbor contact sheet with `read_file` against the input top-down map and 3D concept images using the QA Checklist in [PSX Style Guide](./references/psx_style_guide.md).
   - Verify crisp Bayer dithering, low-res readability, gritty surface texture, tight color count, and zero blurry or muddy tiles. Iterate on dither strength, grit variance, tile density, or CLUT swatches until every tile passes.
4. If new paid nodes were created, run their unit tests (`python -m unittest discover -s tests -p "test_*.py"`).

### Phase 6: Final Handoff
Provide a concise summary with clickable links to:
- Saved `.txproj` project file
- Nearest-neighbor contact sheet PNG & exported native-res PNG directory
- Summary of extracted RGB555 CLUT, reusable PSX Subgraphs, texture list with resolutions/color counts, and exact CLI commands to open in Texturang (`python main.py --project ...`) or export headlessly (`python main.py --project ... --headless`).
