# Retro PSX Pixelated Style Guide (Survival-Horror & Dark RPG)

This guide defines the authentic **PlayStation 1 (PSX) pixelated texture aesthetic** — inspired by *Silent Hill*, *Resident Evil*, *Vagrant Story*, *King's Field*, and *Signalis* — when translating top-down maps and 3D concept art into Texturang (`.txproj`) texture projects.

---

## 1. Hardware-Authentic PSX Visual Pillars

1. **True Low-Resolution Texel Grid (Zero Smooth Anti-Aliasing)**
   - Author textures directly at native PS1 resolutions: **`64x64`**, **`128x128`**, **`128x256`**, or **`256x256`**.
   - Every single pixel counts! Structural lines (mortar seams, plank gaps, bolts, panel borders, grates) should sit cleanly at **1–2 px** width at `128x128` (1 px at `64x64`).
   - Always preview and display upscaled textures using **nearest-neighbor (`NEAREST`)** resampling so pixel clusters and dither patterns remain razor-sharp.

2. **5-Bit RGB555 Color Space & 16-Color CLUT Discipline**
   - Original PS1 hardware stored framebuffers and CLUT palettes in **15-bit RGB555** (5 bits per channel = 32 discrete steps per R/G/B channel, `0..248` in steps of 8) and commonly mapped textures to **4-bit CLUTs (16 colors)** or **8-bit CLUTs (32–256 colors)**.
   - Snap extracted palette swatches to RGB555 steps and finish every texture through a hard-edged `Quantize` pass (`softness=0.0`) with **ordered 4x4 Bayer dithering** (`dither=0.35–0.75`).
   - Keep color count tight: **8–16 distinct colors** for standard props/walls/floors (4-bit CLUT feel) and **16–32 colors** for complex murals, monitors, or multi-material hero panels.

3. **Ordered 4x4 Bayer Dithering Over Gritty Gradients**
   - Smooth gradients look un-PSX. Instead of banding harshly or blurring smoothly, use Texturang's native `Quantize` ordered **4x4 Bayer dither matrix** to weave checkerboard/cross-weave pixel transitions across damp stains, rust halos, concrete grime, and baked ambient occlusion gradients!
   - Keep `softness = 0.0` in `Quantize` so every pixel snaps hard to a discrete color step.

4. **Baked Crevice Ambient Occlusion & Photo-Painterly Grit**
   - Because PS1 engines relied on coarse per-vertex Gouraud shading without real-time SSAO or normal maps, great PSX textures **bake subtle contact shadow and grime directly into the albedo**:
     - Darken floor baseboards, ceiling cornices, mortar recesses, door frames, and panel undersides using low-frequency `Gradient` / `FBMNoise` multiplied at 20–45% opacity (always keeping horizontal tiling seamless!).
     - Embrace **crunchy pixel-level surface noise** (`NoiseLayer` variance `0.10–0.18` or high-frequency `FBMNoise` *before* dithering) so surfaces feel like compressed, grimy 1990s scanned concrete, oxidized iron, damp plaster, and stained linoleum — never flat MS-Paint vector fills!

5. **Moody Survival-Horror Value & Hue Discipline**
   - Avoid pure `#ffffff` highlights and oversaturated neon primaries (except tiny 1–2 px LED/monitor/occult emissive dots).
   - Anchor deep shadows in murky charcoal-teal, dried-rust umber, or cold indigo-slate (`#101018`, `#181810`, `#101818` in RGB555).
   - Keep architectural midtones slightly desaturated (15–38% saturation) with higher-contrast grime, rust, mold, and dried blood accents so rooms stay readable even under heavy PS1 distance fog and flashlight cones!

---

## 2. Translating Top-Down Maps & 3D Concept Art to PSX Texels

| Reference Signal | How to Translate for PSX Texturang |
| :--- | :--- |
| **Top-down map** | Extract the **zone-by-zone material inventory**, tile repeat scales (fewer, chunkier tiles per `128x128` sheet — e.g., `4x4` floor tiles = 32px each, never tiny `12x12` unreadable grids!), wear/blood/stain hotspots, and prop cutouts. |
| **3D concept images** | Simplify high-res fine lines into **chunky, readable pixel silhouettes** (e.g., 1–2 px dark mortar, 2 px highlight edge, bold rusted panel seams, simplified iconic shapes on murals/monitors/doors so they read clearly at 128px). |
| **Scene lighting in concepts** | **De-light** strong directional lamps/shadows so vertex lighting in the 3D engine can relight the scene; keep only *material-local* AO (top/bottom wall grime, mortar depth, door frame contact shadows). |
| **Transparency / Cutouts** | PS1 cutout textures (grates, chains, cable fringes, shattered window holes, decals) use hard 1-bit alpha (`Output(enable_alpha=True, alpha_color=(0, 0, 0), threshold=0.05)` — zero soft alpha gradients!). |

---

## 3. Native PSX Resolution Budget

| Asset Category | Native Resolution | Target Color Budget | Notes |
| :--- | :--- | :--- | :--- |
| **Hero Tiling Floors & Walls** | `128x128` | 12–24 colors | Primary building blocks; must tile seamlessly (`vignette = 0.0`). |
| **Tall Split Walls, Doors, Banners** | `128x256` | 16–32 colors | Horizontally tileable for walls; framed for doors/banners. |
| **Horizontal Trims, Steps, Counters** | `256x128` or `128x128` | 12–24 colors | Crisp horizontal alignment. |
| **Props, Crates, Monitors, Fabrics, Grates** | `64x64` or `128x128` | 8–16 colors | 64x64 for small props/decals; 128x128 for hero screens/doors/murals. |
| **Hero Murals / Complex Prop Atlases** | `256x256` (max) | 24–32 colors | Use sparingly (PS1 VRAM 256x256 texture page limit!). |

---

## 4. PSX Visual QA Checklist (Inspect Nearest-Neighbor Contact Sheet)

After rendering with `scripts/render_psx_contact_sheet.py`, inspect the sheet via `read_file` and check:
- [ ] **Authentic pixel crunch**: Every texture reads as crisp, deliberate 64–256px texels with visible Bayer 4x4 dither weaving — no blurry bilinear gradients or smooth anti-aliased vector smears.
- [ ] **CLUT & RGB555 discipline**: Color counts stay tight (typically ≤ 32 unique colors per texture; ≤ 16 for CLUT-locked surfaces), sharing a cohesive gloomy survival-horror palette.
- [ ] **Readability at low res**: Tiles, bricks, door windows, warning stripes, monitor waveforms, and stains remain unmistakable even at `64x64` / `128x128`.
- [ ] **Baked AO & grime depth**: Walls have believable top/bottom damp shading; floors and metals have crunchy pixel wear, rust, and recessed seams.
- [ ] **Seamless tiling**: All tileable floors, walls, ceilings, and trim strips wrap cleanly with zero border artifacts or vignette.
