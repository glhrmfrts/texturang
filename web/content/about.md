---
title: About
nav_order: 4
description: The philosophy, technology stack, and open development story behind Texturang.
---

# About Texturang

Texturang is a procedural texture-creation studio inspired by non-destructive node-based workflows (such as Quadspinner Gaea), focused specifically on textures, stylized materials, and repeatable 2D/3D game assets.

## Philosophy

- **Deterministic & Offline**: No cloud dependency, no unpredictable generation—every texture is computed mathematically from explicit seeds and parameters.
- **Hackable by Design**: You have the full Python source code. Add new procedural nodes in `texturang/` using NumPy, SciPy, and Pillow, or customize existing ones to fit your art style.
- **Plain-Text Projects**: Storing graphs as `.txproj` JSON files makes diffing, branching, and collaborating in Git straightforward.

## Technology Stack

- **Algorithms & Image Math**: [NumPy](https://numpy.org/) and [SciPy](https://scipy.org/)
- **Image Manipulation & Export**: [Pillow](https://python-pillow.org/)
- **Interactive UI & Rendering**: [pygame-ce](https://pyga.me/) and [ModernGL](https://moderngl.readthedocs.io/)
- **Background Processing**: Python `multiprocessing`

## Development Note

> The majority of Texturang's number-crunching routines, filters, and generators were built with AI coding assistants under human-directed architecture, UX design, and feature selection—with the goal of empowering artists and developers to generate textures fully procedurally, deterministically, and offline.
