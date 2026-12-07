---
title: Getting Started
nav_order: 3
description: Install Texturang, open the studio interface, and run headless texture exports from the command line.
---

# Getting Started

## Requirements

Texturang runs on Python 3 and uses standard scientific and imaging libraries:

- `numpy >= 2.0.0`
- `scipy >= 1.13.0`
- `Pillow >= 10.0.0`
- `pygame-ce >= 2.5.0`
- `onnxruntime >= 1.18.0`
- `moderngl >= 5.10.0`

## Installation

Clone the repository and install the Python dependencies:

```bash
git clone <repository-url>
cd texturang
pip install -r requirements.txt
```

## Launching the Studio UI

Start the interactive editor:

```bash
python main.py
```

To open a specific project immediately:

```bash
python main.py --project projects/Dungeon.txproj
```

### Workspace Layout

- **Left panel**: Project folder tree and texture list with live thumbnail previews.
- **Center viewport**: Live preview of the active texture, rebuilt asynchronously in the background.
- **Bottom panel**: Interactive node graph editor for wiring nodes and tweaking parameters.

## Headless CLI Rendering

Export all enabled render jobs in a project without opening a window:

```bash
python main.py --project projects/Dungeon.txproj --headless
```

Filter by a specific render job or texture name, and optionally set a custom output folder:

```bash
python main.py \
  --project projects/Dungeon.txproj \
  --headless \
  --render-job "Floor_Radial_Cobble" \
  --output-dir exports/custom
```

## The `.txproj` Format

A Texturang project file (`.txproj`) is a human-readable JSON file containing:

- `palettes`: Named color swatches shared across the project.
- `folders`: Hierarchical organization for your texture library.
- `textures`: Node graphs, parameter values, connections, and canvas sizes.
- `render_jobs`: Export presets for single-frame textures, tilesets, or animations.
