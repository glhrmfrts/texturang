---
title: Features
nav_order: 2
description: Explore Texturang's procedural node library, project palettes, subgraphs, timeline animation, and headless rendering.
---

# Features

Texturang is designed as an everyday workhorse for procedural textures and stylized 2D/3D game assets.

## Procedural Node Library

Over **100 built-in nodes** organized by role:

| Category | Highlights |
| :--- | :--- |
| **Generators** | `FBMNoise`, `OpenSimplexNoise`, `WorleyNoise`, `BrickGrid`, `Gradient`, `NoiseLayer`, `ShaderToy` |
| **Stylized** | `InkedStoneGrid`, `InkedRadialStone`, `TimberPlankGrid`, `UniformWornTimber`, `IronReinforcement`, `CrossHatch`, `HatchingCracks`, `SobelOutline`, `XDoGLines`, `PaperGrain`, `Quantize` |
| **Modifiers** | `DomainWarp`, `BevelRelief`, `GaussianBlur`, `Filter`, `Vignette`, `Invert`, `TextureBombing`, `TransformRotate`, `TransformFlip`, `ObjectMatting` |
| **Color & Palettes** | `ThemePalette`, `PaletteColor`, `ColorRamp`, `Blend`, `SampleColor`, `ConstantColor` |
| **Primitives** | `DrawRectangle`, `DrawCircle`, `DrawEllipse`, `DrawLine`, `DrawPolygon`, `DrawArcPie`, `DrawTriangle`, `DrawText` |
| **Math & Subgraphs** | Full scalar math suite (`MathAdd`, `MathMul`, `MathSmoothstep`, trig ops) plus reusable `SubGraphInput` / `SubGraphOutput` / `CallSubGraph` |

## Project Organization & Palettes

- **Multi-texture projects**: Keep an entire environment or prop set inside one `.txproj` file, organized into nested folders with live thumbnail previews.
- **Shared theme palettes**: Define named color palettes once and drive stone, wood, iron, ink, and accent roles across dozens of textures simultaneously via `ThemePalette`.
- **Reusable subgraphs**: Package common node chains as subgraphs and call them across multiple textures in the same project.

## Timeline & Multi-Frame Animation

Use the `Time` node and project FPS settings to animate procedural noise, shader effects, or transitions, then export frame sequences automatically through configured render jobs.

## Headless Batch Rendering

Every `.txproj` can store one or more **Render Jobs** specifying target textures, output format (`PNG`, `JPEG`, `BMP`), optional resolution overrides, and frame ranges—ready to run unattended from the terminal.
