---
name: gothic-anime-env-txproj
description: >-
  Craft a complete, non-destructive Texturang (.txproj) procedural texture project
  in an anime hand-drawn gothic dark fantasy style from a top-down environment map
  and 3D concept images. Use this skill whenever the user provides a top-down map,
  floorplan, dungeon layout, or 3D concept art for an environment and asks to build
  a Texturang project, texture set, or material pack in a hand-drawn gothic anime
  or dark fantasy aesthetic.
---

# Gothic Anime Environment to Texturang Project

Transform a **top-down environment map** and **3D concept images** into a production-ready, non-destructive Texturang (`.txproj`) project in a cohesive **anime hand-drawn gothic dark fantasy** aesthetic.

Before authoring graphs, consult the bundled references as needed:
- Visual language, ink weights, cel value tiers, and de-lighting rules: [Style Guide](./references/style_guide.md)
- Node catalog, port maps, and procedural recipes: [Node Recipes](./references/node_recipes.md)
- `.txproj` schema, Subgraph invariants, folder layout, and custom node guidelines: [Project Schema](./references/txproj_schema.md)

---

## Workflow

### Phase 1: Ingest & Analyze Visual References
1. Inspect every provided **top-down map** and **3D concept image** directly with `read_file`.
2. Produce a concise **Environment Material Manifest** before writing any code. List every distinct texture needed, grouped by folder (`floors`, `walls`, `woodwork`, `metalwork`, `props`, plus `_subgraphs`):
   - **Texture Name & Folder** (e.g., `floors/CryptRadialStone`, `walls/CryptMossyAshlar`, `metalwork/CryptCellBars`)
   - **Resolution & Tiling** (`512x512` / `1024x1024` / `512x1024`, seamless tileable vs. framed prop vs. alpha cutout)
   - **Visual Notes from References** (course layout, wear/moss/puddles, gothic arch motifs, bevel weight, hardware style — always **de-lit** so dynamic 3D lights do the scene lighting)
   - **Implementation Strategy**: `Existing Nodes`, `Subgraph + Basic NPR Stack`, or `New Paid Node` (only when a signature asset cannot be cleanly expressed with existing nodes).
3. If the target project name, output `.txproj` path, or desire for multi-biome variants (e.g., Amber / Magic / Snow) is ambiguous, confirm briefly with the user or default to `projects/<EnvironmentName>.txproj`.

### Phase 2: Extract & Harmonize Palettes
1. Run the palette extractor across all reference images to anchor the project in the actual colors of the map and 3D concepts:
   ```powershell
   python .agents/skills/gothic-anime-env-txproj/scripts/extract_palette.py `
     --images <map_image> <concept_3d_1> [<concept_3d_2> ...] `
     --name "<Environment Name>" `
     --id pal_<env_slug>_primary `
     --out-json <scratch_dir>/primary_palette.json `
     --out-swatch <scratch_dir>/primary_palette_swatch.png
   ```
2. Inspect the generated swatch PNG with `read_file`. Refine swatch names/values if needed so:
   - `Gothic Ink` is deep tinted charcoal-indigo or dark umber (never pure `#000000`).
   - Midtones sit in usable albedo luminance (25%–75%) with hue-shifted shadows.
   - Signature environmental accents (moss, embers, stained glass, arcane glow, crimson fabric) are captured cleanly as named swatches.
3. Also load relevant built-in biome themes from `ref/palette_*.json` (`ProjectPalette.import_from_ref_file(...)`) into `project.palettes` so the user can effortlessly swap palettes via `ThemePalette` / `PaletteColor` or generate biome variants (e.g., Amber, Magic, Mine Neutral, Snow).

### Phase 3: Build Reusable Subgraphs & Optional Custom Nodes
1. **Reusable Style Subgraphs (`folder="_subgraphs"`, `is_subgraph=True`)**:
   - Create at least one shared finishing subgraph (e.g., `GothicInkFinish` using `Kuwahara` -> `CrossHatch` -> `XDoGLines` -> `PaperGrain` with `vignette=0.0` for tileable surfaces, or a lighter `GothicWeatherFinish` for paid nodes that already draw bold ink outlines).
   - Optionally create shared overlay subgraphs for recurring environment motifs (e.g., `DampMossOverlay`, `StoneCracksOverlay`).
   - Respect all subgraph invariants in [Project Schema](./references/txproj_schema.md).
2. **Existing Nodes First; New Paid Nodes Only When Warranted**:
   - Prefer composing the 115 existing Basic + Paid nodes (see [Node Recipes](./references/node_recipes.md)).
   - Only author a new node in `texturang/paid_nodes/<name>.py` (registered in `texturang/nodes_paid.py` with unit tests in `tests/`) when a signature environment surface or hero prop (e.g., intricate gothic rose window, iron prison bars with chains, custom carved relief) cannot be cleanly achieved through node composition.

### Phase 4: Construct the `.txproj` Programmatically
1. Write a clean Python generator script (either temporary in scratch or in `scripts/` if the user wants a repeatable builder) using `texturang.model` (`Project`, `TextureGraph`, `ProjectPalette`, `ProjectRenderJob`, `GraphComment`) and `texturang.nodes.create_node`.
2. Enforce graph craftsmanship on every texture:
   - Wire colors through `ThemePalette` and/or `PaletteColor` (avoid hardcoded unrelated RGBs) so palette switching works across the whole project.
   - Lay out nodes cleanly left-to-right (`x` step ~220–240 px, vertical lanes ~180–220 px) with descriptive titles and 1–2 `GraphComment` notes on complex graphs.
   - Ensure tileable floors/walls/trims never apply `Vignette` or `PaperGrain(vignette > 0)`.
   - Use `Output(enable_alpha=True, alpha_color=...)` for cutout props/decals (bars, grates, banners, rugs with fringes) when transparency is needed.
   - Add an enabled `ProjectRenderJob` targeting all top-level textures (excluding subgraphs).
3. Save the project via `project.save_to_file("projects/<EnvironmentName>.txproj")`.

### Phase 5: Validate, Render & Visually Critique (Mandatory QA Loop)
1. **Structural & Runtime Validation**:
   ```powershell
   python .agents/skills/gothic-anime-env-txproj/scripts/validate_txproj.py `
     --project projects/<EnvironmentName>.txproj --eval-size 128
   ```
   Fix **all errors** and resolve any unintended warnings (e.g., flat renders, invalid ports, missing palette swatches).
2. **Headless Render & Contact Sheet**:
   ```powershell
   python .agents/skills/gothic-anime-env-txproj/scripts/render_contact_sheet.py `
     --project projects/<EnvironmentName>.txproj `
     --output-dir exports `
     --sheet-out exports/<EnvironmentName>/<EnvironmentName>_ContactSheet.png
   ```
3. **Visual Self-Inspection**:
   - Open `exports/<EnvironmentName>/<EnvironmentName>_ContactSheet.png` with `read_file` and compare it side-by-side against the input top-down map and 3D concept images using the QA Checklist in [Style Guide](./references/style_guide.md).
   - Check ink weight consistency, value hierarchy, hue harmony, seamlessness, and material coverage.
   - If any texture looks flat, overly noisy, misaligned with the anime gothic aesthetic, or off-palette, iterate on its graph parameters/wiring and re-run validation + contact sheet rendering until every tile passes inspection.
4. **If new paid nodes were added**, run their unit tests:
   ```powershell
   python -m unittest discover -s tests -p "test_*.py"
   ```

### Phase 6: Final Handoff
Deliver a concise summary containing:
- Clickable links to the saved `.txproj`, rendered contact sheet PNG, and exported texture directory.
- Summary of palettes (extracted primary + included biome themes), reusable subgraphs, and any newly added paid nodes.
- Exact command to open the project interactively in Texturang (`python main.py --project projects/<EnvironmentName>.txproj`) or re-export headlessly (`python main.py --project projects/<EnvironmentName>.txproj --headless`).
