#!/usr/bin/env python3
"""
Validate a Texturang (.txproj) project structurally and (optionally) evaluate
every top-level texture graph to catch bad node types, invalid port names,
cycles, broken subgraph/palette references, or flat/corrupted renders.

Examples:
    python .agents/skills/gothic-anime-env-txproj/scripts/validate_txproj.py ^
        --project projects/MyEnv.txproj --eval-size 128
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

# Ensure Texturang repo root is importable regardless of CWD
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from texturang.model import Project, TextureGraph
from texturang.nodes import evaluate_graph, get_node_spec, load_node_modules


def _has_cycle(graph: TextureGraph) -> bool:
    adj: Dict[str, List[str]] = {nid: [] for nid in graph.nodes}
    in_deg: Dict[str, int] = {nid: 0 for nid in graph.nodes}
    for c in graph.connections:
        if c.from_node_id in adj and c.to_node_id in adj:
            adj[c.from_node_id].append(c.to_node_id)
            in_deg[c.to_node_id] += 1
    queue = [nid for nid, deg in in_deg.items() if deg == 0]
    visited = 0
    while queue:
        curr = queue.pop(0)
        visited += 1
        for nxt in adj[curr]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)
    return visited != len(graph.nodes)


def validate_project(
    project_path: Path,
    eval_size: int = 128,
    skip_eval: bool = False,
) -> int:
    load_node_modules(include_paid=True)

    errors: List[str] = []
    warnings: List[str] = []

    if not project_path.exists():
        print(f"[ERROR] Project file not found: {project_path}", file=sys.stderr)
        return 1

    try:
        project = Project.load_from_file(project_path)
    except Exception as exc:
        print(f"[ERROR] Failed to parse project JSON: {exc}", file=sys.stderr)
        return 1

    if not project.textures:
        errors.append("Project contains zero textures.")

    palette_ids: Set[str] = {p.id for p in project.palettes}
    palette_names: Set[str] = {p.name.lower() for p in project.palettes}
    palette_colors_by_id: Dict[str, Set[str]] = {
        p.id: {c.name for c in p.colors} for p in project.palettes
    }
    subgraph_ids: Set[str] = {t.id for t in project.textures if t.is_subgraph}
    top_level_ids: Set[str] = {t.id for t in project.textures if not t.is_subgraph}

    if not project.palettes:
        warnings.append("Project has no palettes defined.")

    if not project.render_jobs:
        warnings.append("Project has no ProjectRenderJob configured (headless export will fall back to all textures).")
    else:
        for job in project.render_jobs:
            for tid in job.texture_ids:
                if tid in subgraph_ids:
                    errors.append(f"RenderJob '{job.name}' includes subgraph ID '{tid}' (subgraphs are not stand-alone).")
                elif tid not in top_level_ids:
                    errors.append(f"RenderJob '{job.name}' references missing texture ID '{tid}'.")

    seen_tex_ids: Set[str] = set()
    for tex in project.textures:
        label = f"{'Subgraph' if tex.is_subgraph else 'Texture'} '{tex.full_path}' ({tex.id})"
        if tex.id in seen_tex_ids:
            errors.append(f"Duplicate texture/subgraph ID '{tex.id}'.")
        seen_tex_ids.add(tex.id)

        if _has_cycle(tex):
            errors.append(f"{label}: Graph contains a cycle.")

        # Terminal node invariants
        out_nodes = [n for n in tex.nodes.values() if n.node_type in ("Output", "TilesetOutput")]
        sub_in_nodes = [n for n in tex.nodes.values() if n.node_type == "SubGraphInput"]
        sub_out_nodes = [n for n in tex.nodes.values() if n.node_type == "SubGraphOutput"]
        if tex.is_subgraph:
            if len(sub_in_nodes) != 1 or len(sub_out_nodes) != 1:
                errors.append(f"{label}: Subgraph must have exactly 1 SubGraphInput and 1 SubGraphOutput.")
            if out_nodes:
                errors.append(f"{label}: Subgraph cannot contain Output/TilesetOutput.")
        else:
            if len(out_nodes) != 1:
                errors.append(f"{label}: Top-level texture must have exactly 1 Output or TilesetOutput node (found {len(out_nodes)}).")
            if sub_in_nodes or sub_out_nodes:
                errors.append(f"{label}: Top-level texture cannot contain SubGraphInput/SubGraphOutput.")

        # Validate nodes & params
        for node in tex.nodes.values():
            spec = get_node_spec(node.node_type)
            if spec is None:
                errors.append(f"{label}: Unknown node_type '{node.node_type}' (node {node.id}).")
                continue

            if spec.type_name == "CallSubGraph":
                ref_id = str(node.params.get("subgraph_id", ""))
                if not ref_id or ref_id not in subgraph_ids:
                    errors.append(f"{label}: CallSubGraph '{node.title}' references unknown subgraph_id '{ref_id}'.")

            if spec.type_name in ("ThemePalette", "PaletteColor"):
                pid = str(node.params.get("palette_id", ""))
                if pid and pid not in palette_ids and pid.lower() not in palette_names:
                    warnings.append(f"{label}: {spec.type_name} '{node.title}' references palette_id '{pid}' not present in project.palettes.")
                if spec.type_name == "PaletteColor" and pid in palette_colors_by_id:
                    cname = str(node.params.get("color_name", ""))
                    if cname and cname not in palette_colors_by_id[pid]:
                        warnings.append(f"{label}: PaletteColor '{node.title}' references missing color_name '{cname}' in palette '{pid}'.")

        # Validate connections & exact port names
        for conn in tex.connections:
            if conn.from_node_id not in tex.nodes:
                errors.append(f"{label}: Connection from missing node '{conn.from_node_id}'.")
                continue
            if conn.to_node_id not in tex.nodes:
                errors.append(f"{label}: Connection to missing node '{conn.to_node_id}'.")
                continue
            fn = tex.nodes[conn.from_node_id]
            tn = tex.nodes[conn.to_node_id]
            fs = get_node_spec(fn.node_type)
            ts = get_node_spec(tn.node_type)
            if fs is not None:
                valid_out = {p.name for p in fs.outputs}
                if conn.from_port not in valid_out:
                    errors.append(
                        f"{label}: Invalid output port '{conn.from_port}' on {fn.node_type} ('{fn.title}'). Valid: {sorted(valid_out)}"
                    )
            if ts is not None:
                valid_in = {p.name for p in ts.inputs}
                if conn.to_port not in valid_in:
                    errors.append(
                        f"{label}: Invalid input port '{conn.to_port}' on {tn.node_type} ('{tn.title}'). Valid: {sorted(valid_in)}"
                    )

    # Evaluate every top-level texture graph
    evaluated_count = 0
    if not skip_eval and not errors:
        palettes_raw = [p.to_dict() for p in project.palettes]
        subgraphs_raw = [s.to_dict() for s in project.textures if s.is_subgraph]
        for tex in project.textures:
            if tex.is_subgraph:
                continue
            try:
                gdict = tex.to_dict()
                gdict["palettes"] = palettes_raw
                gdict["subgraphs"] = subgraphs_raw
                eff_w = eval_size if eval_size > 0 else None
                eff_h = eval_size if eval_size > 0 else None
                rgb_bytes, w, h, _, _ = evaluate_graph(
                    gdict,
                    preview_size=32,
                    override_width=eff_w,
                    override_height=eff_h,
                )
                ch = 4 if len(rgb_bytes) == w * h * 4 else 3
                arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(h, w, ch).astype(np.float32) / 255.0
                rgb = arr[:, :, :3]
                std = float(rgb.std())
                mean = float(rgb.mean())
                if std < 0.005:
                    warnings.append(
                        f"Texture '{tex.full_path}' rendered nearly flat (mean={mean:.3f}, std={std:.4f}). Check node wiring!"
                    )
                evaluated_count += 1
            except Exception as exc:
                errors.append(f"Evaluation failed for '{tex.full_path}': {exc}")

    print("=" * 60)
    print(f"Validation Report: {project.name} ({project_path})")
    print(
        f"Top-level textures: {len(top_level_ids)} | Subgraphs: {len(subgraph_ids)} | "
        f"Palettes: {len(project.palettes)} | RenderJobs: {len(project.render_jobs)}"
    )
    if not skip_eval:
        print(f"Evaluated textures: {evaluated_count}/{len(top_level_ids)} (eval_size={eval_size or 'native'})")
    print("=" * 60)

    for w in warnings:
        print(f"  [WARN]  {w}")
    for e in errors:
        print(f"  [ERROR] {e}")

    if errors:
        print(f"\nFAILED with {len(errors)} error(s) and {len(warnings)} warning(s).")
        return 1

    print(f"\nPASSED with 0 errors and {len(warnings)} warning(s).")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a Texturang .txproj file.")
    parser.add_argument("--project", required=True, help="Path to the .txproj file.")
    parser.add_argument(
        "--eval-size",
        type=int,
        default=128,
        help="Square resolution for quick graph evaluation (0 = native resolution, default: 128).",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Only perform structural/schema validation without evaluating graphs.",
    )
    args = parser.parse_args()
    sys.exit(validate_project(Path(args.project), eval_size=args.eval_size, skip_eval=args.skip_eval))


if __name__ == "__main__":
    main()
