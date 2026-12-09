# Texturang `.txproj` Schema & PSX Authoring Conventions

## 1. Programmatic Construction

Build every `.txproj` through Texturang's Python API so defaults, ports, and serialization stay 100% valid:

```python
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

Save via `project.save_to_file("projects/<EnvName>PSX.txproj")`.
Export pixel-exact PNGs headlessly via:
```powershell
python main.py --project projects/<EnvName>PSX.txproj --headless --output-dir exports
```

---

## 2. Project Organization & Naming

### Folders
- `_subgraphs` — Reusable PSX subgraphs (`PSXClutDither`, `PSXRGB555Dither`, `PSXGrimeAndAO`). Excluded automatically from Render Jobs.
- `floors` — Tileable `128x128` floors, concrete, rugs, decals.
- `walls` — Tileable `128x128` or `128x256` walls, ceilings, trims, murals.
- `woodwork` — `128x128` / `128x256` planks, doors, crates, desks.
- `metalwork` — `64x64` / `128x128` rusted steel, grates, elevators, pipes, cables, lights.
- `props` — `64x64` / `128x128` monitors, windows, fabrics, signs, icons/atlases.

### Palettes (PS1 CLUT Structure)
1. **Primary 16-Color RGB555 CLUT (`pal_<env>_clut`)**:
   - Extracted via `scripts/extract_psx_clut.py` from the top-down map & 3D concept images, snapped to exact 5-bit RGB555 steps (`0, 8, 16, ..., 248`).
   - Ordered cleanly from darkest shadow to brightest highlight, plus signature survival-horror accents (rust, blood, mold, warning yellow, phosphor cyan, etc.).
   - Referenced directly by `Quantize(mode="Project Palette", palette_id="pal_<env>_clut", dither=0.50)` so all CLUT-locked textures automatically re-palette if the user edits or swaps the CLUT!
2. **Optional Accent / Extended Palette (`pal_<env>_accents`)** for named `PaletteColor` lookups (emissives, pediatric pastels, blood/ichor, caution yellow).
3. **Optional Built-In Biome Themes** imported from `ref/palette_*.json` (`Mine Neutral`, `Amber`, `Magic`, `Snow`) so users can remix entire PSX zones into alternate horror/dungeon biomes non-destructively.

### Resolution Rules
- Set `TextureGraph(width=..., height=...)` to **native PSX dimensions** (`64`, `128`, or `256` — never `512`/`1024` unless the user explicitly asks for high-res upscaled output).
- Set `ProjectRenderJob` `override_width=None, override_height=None` so headless exports write exact pixel-for-pixel `64x64` / `128x128` / `128x256` PNGs ready for Godot/Unity/Blender/Retro3D engines (with `Filter = Nearest` / `Point` in-engine).

---

## 3. Clean Node Graph Layout & Comments

- Left-to-right columns spaced `220–240 px` apart (`x = 30, 260, 500, 740, 980, 1220, 1460`), parallel vertical lanes spaced `160–200 px` apart.
- Give every node a clear PSX role title (`"4x4 Concrete Grid"`, `"Scanned Grit Noise"`, `"PSX 16-Color CLUT"`).
- Add a `GraphComment` noting native texel resolution, tileability, and CLUT/RGB555 mode.

---

## 4. When & How to Add a New PSX Paid Node

Prefer composing existing Basic + Paid nodes + PSX Subgraphs first. Only add a new node in `texturang/paid_nodes/<name>.py` (registered in `texturang/nodes_paid.py` with unit tests in `tests/`) when a signature environment surface cannot be cleanly represented by node composition.

If adding a custom node for a PSX environment:
- Design geometry to read crisply at **`64x64` and `128x128`** (integer pixel lines `max(1, ...)`, no fragile sub-pixel anti-aliasing).
- Avoid fine cross-hatching strokes at low res; rely on value blocks, 1-px highlights/shadows, and pixel grain that pairs cleanly with downstream `Quantize` Bayer dithering.
- Follow `AGENTS.md` (NumPy, SciPy, Pillow) and verify with unit tests at `64x64` and `128x128`.
