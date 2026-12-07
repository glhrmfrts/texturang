---
title: Home
nav_order: 1
description: Texturang — A procedural, node-based texture creation studio for deterministic, reproducible graphical asset pipelines.
---

# Texturang

**A procedural, node-based texture studio built for deterministic, reproducible asset pipelines.**

Texturang lets you author seamless textures, stylized hand-drawn materials, UI elements, and animated sprite sequences through a non-destructive node graph—entirely offline, version-control friendly, and scriptable from the command line.

---

## Why Texturang?

- **Non-destructive node graphs** — Wire together generators, filters, color palettes, primitives, and stylized hand-inked nodes without ever baking away your source data.
- **Responsive background rendering** — Graph evaluation runs in background Python worker processes so the interface stays smooth while textures rebuild.
- **Version-control friendly `.txproj` files** — Every project is a plain-text JSON file storing multiple textures, folders, palettes, subgraphs, and render jobs.
- **Headless CLI pipeline** — Batch-export entire texture packs or multi-frame animations straight from your build script or CI pipeline.
- **Deterministic & offline** — Powered by NumPy, SciPy, Pillow, and Pygame. Same seed, same graph, identical pixels—every time.

---

## Quick Look

```bash
# Install dependencies
pip install -r requirements.txt

# Launch the Texturang Studio UI
python main.py

# Or render an entire project headlessly from the CLI
python main.py --project projects/Dungeon.txproj --headless
```

Ready to dive in? Read the [Features](features.html) overview or jump straight to [Getting Started](getting-started.html).
