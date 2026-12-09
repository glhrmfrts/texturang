# Texturang `.txproj` Schema, Builder Conventions & Custom Node Rules

## 1. Programmatic Construction (Preferred Over Hand-Editing Raw JSON)

Always construct `.txproj` files via Python using Texturang's own model and node factory so every node default, port, and serialization invariant is guaranteed:

```python
from pathlib import Path
from texturang.model import (
    GraphComment,
    PaletteColor,
    Project,
    ProjectPalette,
    ProjectRenderJob,
    TextureGraph,
)
from texturang.nodes import create_node, load_node_modules

load_node_modules(include_paid=True)
```

Save with `project.save_to_file("projects/<EnvName>.txproj")`.
Run headless export with:
```powershell
python main.py --project projects/<EnvName>.txproj --headless --output-dir exports
```

---

## 2. Project Organization Conventions

### Folders
Group textures cleanly into logical subfolders so the left-hand Project Tree is immediately navigable:
- `_subgraphs` — Reusable Subgraphs (`is_subgraph=True`), e.g., `GothicInkFinish`, `MossOverlay`, `StoneWeathering`. (Automatically excluded from Render Jobs.)
- `floors` — Floor slabs, cobbles, planks, inlays, rugs, puddles/grime overlays.
- `walls` — Ashlar masonry, half-timber plaster, wainscoting, stone trim, arches.
- `woodwork` — Beams, stairs, doors, shutters, rails, furniture timber.
- `metalwork` — Iron straps, cell bars, grates, chains, brass fittings, locks.
- `props` — Barrels, crates, tables, banners, notice boards, windows, frames, decals/atlases.
- Optional biome variant folders when generating multi-theme projects (e.g., `amber/floors`, `magic/floors`, `snow/floors`).

### Naming & IDs
- Use deterministic, descriptive IDs:
  - Palettes: `pal_<env>_primary`, `pal_<env>_accent`, plus imported `ref/palette_*.json` IDs like `pal_palette_amber`, `pal_palette_magic`, `pal_palette_mine_neutral`, `pal_palette_snow`.
  - Textures: `tex_<folder>_<name>` (e.g., `tex_floor_radial_stone`, `tex_wall_damp_ashlar`).
  - Subgraphs: `sub_<name>` (e.g., `sub_gothic_ink_finish`).
- Use clean PascalCase texture names (these become exported filenames): e.g., `CellarFloorRadial`, `CellarWallMossyAshlar`, `CellarIronGrate`.

### Palettes
- Create a **primary environment palette** (`pal_<env>_primary`) extracted from the user's top-down map and 3D concept images with 5–8 named swatches ordered dark-to-light (plus 1–2 signature accents).
- Optionally include a second specialized accent palette (e.g., `pal_<env>_props` for warm wood/torch/banner/moss accents) AND import relevant `ref/palette_*.json` themes (`ProjectPalette.import_from_ref_file(...)`) so the user can swap themes in `ThemePalette` or `PaletteColor` non-destructively.
- Set `project.active_palette_id` to the primary extracted palette.

### Render Jobs
Always attach at least one enabled `ProjectRenderJob`:
```python
top_level_ids = [t.id for t in project.textures if not t.is_subgraph]
project.add_render_job(
    ProjectRenderJob(
        id="job_export_all",
        name="Export All Environment Textures",
        texture_ids=top_level_ids,
        output_format="PNG",
        start_time=0.0,
        end_time=0.0,
        fps=30,
        enabled=True,
        sub_directory=False,
    )
)
```
Note: Never include subgraph IDs (`is_subgraph=True`) in `texture_ids`.

---

## 3. Clean Node Graph Layout & Comments

Users open `.txproj` files directly in Texturang's interactive node editor. Keep every graph clean and readable:
- **Left-to-right flow**: Place inputs/palettes at `x = 30`, generators at `x = 260`, primary stylized layers at `x = 500`, secondary details/blends at `x = 740–980`, finishing/subgraph at `x = 1200`, and `Output` at `x = 1420`.
- **Vertical lane separation**: Space parallel branches by `180–220 px` in `y` so wires never overlap node headers.
- **Descriptive node titles**: Always pass a human-readable `title` to `create_node(type, x, y, "Title", ...)` (e.g., `"Damp Slate Base"`, `"Moss Mask Noise"`, `"Gothic Ink Finish"`).
- **Graph comments**: Add 1–2 `GraphComment` notes per complex graph explaining material role, tiling behavior, or how to tweak key sliders.

---

## 4. Subgraph Invariants

When creating a reusable Subgraph:
1. Set `is_subgraph=True` on `TextureGraph(...)`.
2. Add **exactly one** `SubGraphInput` and **exactly one** `SubGraphOutput`.
3. **Never** add `Output` or `TilesetOutput` to a subgraph.
4. Connect `SubGraphInput` (`color`, `mask`) through processing nodes into `SubGraphOutput` (`color`, `mask`).
5. In calling graphs, create a `CallSubGraph` node with `subgraph_id=sub.id`, wire into its `color` (and optional `mask`) ports, and read from its `color` (and optional `mask`) outputs.

---

## 5. When & How to Add a New Procedural Node in `texturang/paid_nodes/`

**Rule of thumb**: First attempt to build the texture from existing nodes + Subgraphs. Only create a new paid node when a signature environment element cannot be cleanly or artistically represented by combining existing nodes (for example: a custom gothic stained-glass rose window, iron prison bars with chains/locks, stone stairs with directional tread hatching, or carved cathedral relief).

If a new node is warranted, follow Texturang's exact architecture:
1. Create `texturang/paid_nodes/<snake_name>.py`:
   - Follow `AGENTS.md`: use `numpy`, `scipy`, and `PIL` (`Image`, `ImageDraw`, `ImageFilter`), plus shared hand-drawn helpers in `texturang/paid_nodes/_common.py` (`_mix_rgb`, `_scale_rgb`, `_arr_to_mean_rgb`, `draw_wobbly_line`, `draw_cross_hatching`, `draw_stone_crack`, `draw_stone_block`, `_draw_iron_rivet`, `tileable_fbm`).
   - Scale line widths, bevels, and offsets proportionally to `width / 512.0` and `height / 512.0` so the node looks crisp at `64`, `256`, `512`, and `1024`.
   - Accept color inputs (`bg`, material roles, `ink`, `ink_soft`) via `inputs` with sensible dark-fantasy defaults when unconnected, so it integrates seamlessly with `ThemePalette` and `PaletteColor`.
   - Define `eval_<snake_name>(width, height, params, inputs) -> Dict[str, np.ndarray]` returning `(H, W, 3)` float32 in `[0.0, 1.0]` (and optional `(H, W)` float32 `mask`).
   - Define `SPEC = NodeTypeSpec(type_name="PascalName", category="Stylized", header_color=..., inputs=(...), outputs=(...), params=(...), evaluator=eval_<snake_name>, edition="paid")`.
2. Register the node in `texturang/nodes_paid.py`:
   - Import `eval_<snake_name>, SPEC as <UPPER_NAME>_SPEC` and append `<UPPER_NAME>_SPEC` to `PAID_NODE_SPECS`.
3. Add a unit test in `tests/test_<env>_nodes_and_project.py` verifying:
   - Registration in `NODE_SPECS` with `edition == "paid"`.
   - Clean evaluation across all style choices at `64x64` and `256x256` (shape, dtype `float32`, range `[0, 1]`, non-flat `std > 0.01`).
   - Full `.txproj` load, port/connection validation, and evaluation.
4. Run `python -m unittest discover -s tests -p "test_<env>*.py"` to verify everything passes.
