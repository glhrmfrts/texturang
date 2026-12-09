# Anime Hand-Drawn Gothic Dark Fantasy Style Guide

This guide defines the visual language used when translating top-down maps and 3D concept art into cohesive Texturang texture sets in an **anime hand-drawn gothic dark fantasy** aesthetic (inspired by hand-inked dark fantasy RPG backgrounds, anime dungeon crawlers, and graphic-novel tabletop architecture).

---

## 1. Core Visual Pillars

1. **Deliberate Colored Ink Linework (Never Pure `#000000`)**
   - Structural seams, stone mortar, wood joints, iron straps, and silhouettes use deep tinted ink: midnight indigo-charcoal `#12131e` `(18, 19, 30)`, warm espresso `#1c1412` `(28, 20, 18)`, or deep violet-slate `#1a1626` `(26, 22, 38)`.
   - Use two line weights:
     - **Primary contour / mortar ink** (`ink`): 3–6 px at 512px (scaled proportionally at 1024px) for stone seams, plank gaps, iron strap edges, and architectural borders.
     - **Secondary crease / hatching ink** (`ink_soft`): 1–2 px at lower opacity for wood grain, hairline cracks, beveled notches, and cross-hatching.
   - Slight organic hand-drawn wobble (`wobble` in `XDoGLines` / `CrossHatch`, or wobbly lines in paid nodes) prevents sterile vector/CAD flatness.

2. **Cel-Shaded Value Banding + Painterly Softness**
   - Surfaces read in **3–5 distinct value tiers** rather than noisy photorealistic micro-detail:
     1. Deep ink / mortar / crevice shadow
     2. Cool or rich shadowed bevel / recessed face
     3. Midtone base material (occupies ~60% of visual area)
     4. Warm or crisp top-left highlight bevel / edge catchlight
     5. Sparse specular / gilding / magical accent (brass studs, rune inlay, ember glow)
   - Use `Kuwahara` (radius 2–4) + `Quantize` (mode `Luminance`, levels 4–6, softness 0.12–0.25) when stylizing noisy procedural noise or painted layers so brushwork groups cleanly into anime-style flat planes.

3. **Gothic Dark Fantasy Color Temperature & Hue Shifting**
   - **Never shade by adding pure black or white.** Shift hue as value drops:
     - Warm materials (timber, sandstone, torchlit plaster, parchment, brass) shift toward **deep burgundy-umber or smoky violet** in shadow and **ochre/warm ivory** in highlights.
     - Cool materials (dungeon slate, iron, moonlit ashlar, damp stone) shift toward **midnight indigo/teal** in shadow and **pale periwinkle/silver-mist** in highlights.
   - Keep **base architectural albedo** controlled in saturation (20–45% saturation) so 3D engine lighting, torches, and gameplay characters pop against floors and walls. Reserve high saturation (60–85%) strictly for focal accents: banners, stained glass, wax seals, glowing runes, moss patches, or eldritch corruption.

4. **Cross-Hatching, Bevels & Chipped Wear**
   - **Top-left consistent bevel light** (azimuth ~135°, elevation ~40–45°) gives every stone slab, timber plank, and iron bracket tactile hand-painted relief.
   - **Chipped corners and notched edges** break mathematical perfection on masonry and beams.
   - **Directional cross-hatching** (`CrossHatch` or `HatchingCracks`) clusters exclusively in shadow crevices, mortar corners, and bevel undersides — never uniformly across lit midtones.

5. **Tactile Paper / Parchment Tooth**
   - Finish procedural outputs with subtle surface unification: either a low-opacity `NoiseLayer` (variance `0.06–0.12`, blend `Mix` at `0.10–0.18`) or `PaperGrain` (`grain_strength: 0.14–0.22`, `ink_bleed: 0.15–0.25`, `vignette: 0.0` for tileable textures!).

---

## 2. Translating Input References into UV-Ready Textures

When working from a **top-down map** and **3D concept images**, never copy perspective distortion or baked scene lighting blindly into tileable textures:

| Reference Signal | How to Translate for Texturang |
| :--- | :--- |
| **Top-down map** (e.g., room layout, floor zoning, furniture placement, trim transitions) | Extract **material inventory** (every distinct floor, wall, trim, door, prop, decal), **scale proportions** (e.g., how many planks/slabs per tile), **layout patterns** (radial hub, staggered planks, runner carpet, stone border), and **spatial wear zones** (puddles, moss at wall edges, wear paths). |
| **3D concept images** (eye-level / isometric renders or paintover shots) | Extract **material fidelity & silhouette language** (wall height divisions, wainscoting ratio, stone course height, arch profile, metal hardware style, wood grain character, ink thickness, color mood, gothic trim motifs). |
| **Torchlight / Moonlight / Cast Shadows in concepts** | **De-light** the texture! Capture the *hue harmony* and *ambient mood* in the palette, not hard cast shadows or bright orange lamp pools, so the 3D scene can relight dynamically. (Exception: dedicated emissive or baked hero banners/windows/icons.) |
| **Tileability rules** | Floor, wall, ceiling, and trim strips **must tile seamlessly** (`vignette = 0.0`, periodic noise, toroidal seams). Props, doors, plaques, frames, rugs, and atlases are **bounded / framed** (may use subtle edge darkening or alpha cutout via `Output.enable_alpha`). |

---

## 3. Recommended Resolution & Aspect Conventions

Choose power-of-two resolutions matched to surface texel density:

- **Primary floor slabs & wall ashlar (hero tiling)**: `1024x1024` (or `512x512` for stylized retro/indie budgets; match user preference).
- **Standard tileable floors, planks, plaster, cobble, iron, brass**: `512x512`.
- **Vertical strips (aisle inlays, wall trims, banners, columns)**: `512x1024` or `1024x2048`.
- **Horizontal trims / rugs / steps / beams**: `1024x512` or `512x512`.
- **Props, doors, windows, barrels, crates, tabletops, frames**: `512x512`.
- **Small prop atlases / decal sheets / modular tilesets**: `1024x1024` (optionally with `TilesetOutput` if exporting sliced tiles).

---

## 4. Visual QA Checklist (Inspect Contact Sheet Before Finishing)

After rendering the project contact sheet, inspect every texture with `read_file` and verify:
- [ ] **Style unity**: All textures share consistent ink color, line weight, bevel direction, and cross-hatching density.
- [ ] **Palette coherence**: Materials belong to the same world; no neon/oversaturated outliers unless intentionally emissive/magical.
- [ ] **Readability at game distance**: Stone courses, wood planks, and trim motifs remain legible even at 256px thumbnail scale.
- [ ] **Zero tiling seams**: Tileable textures have no hard border darkening, no vignette, and balanced brightness across opposite edges.
- [ ] **No washed-out or crushed values**: Midtones sit roughly in luminance 25%–75% (not crushed to unreadable black or blown out to flat white).
- [ ] **Reference fidelity**: Every key architectural zone and signature prop visible in the top-down map and 3D concept images has a matching texture in the project.
