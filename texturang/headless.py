from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from PIL import Image

from texturang.model import (
    Project,
    ProjectRenderJob,
    TextureGraph,
    collect_referenced_asset_ids,
)
from texturang.nodes import evaluate_graph, load_node_modules
from texturang.basic_nodes.tileset_output import export_tileset_node


def resolve_render_jobs(
    project: Project,
    render_job_name_or_id: Optional[str] = None,
) -> List[ProjectRenderJob]:
    """
    Resolves the list of ProjectRenderJob to execute for headless rendering.
    - If `render_job_name_or_id` is provided:
        - Matches an existing job in `project.render_jobs` by id or name.
        - Or matches a texture in `project.textures` by id or name, creating a temporary job.
    - If `render_job_name_or_id` is None:
        - If `project.render_jobs` contains enabled jobs, returns them.
        - If `project.render_jobs` has jobs but none are enabled, returns all of them.
        - If `project.render_jobs` is empty, creates a default 'all_textures' job.
    """
    if render_job_name_or_id:
        query = render_job_name_or_id.strip().lower()

        # 1. Match existing render job by ID or Name
        for j in project.render_jobs:
            if j.id.lower() == query or j.name.strip().lower() == query:
                return [j]

        # 2. Match a specific top-level texture by ID or Name (subgraphs cannot run stand-alone)
        for tex in project.textures:
            if getattr(tex, "is_subgraph", False):
                continue
            if tex.id.lower() == query or tex.name.strip().lower() == query:
                dyn_job = ProjectRenderJob(
                    name=f"Render {tex.name}",
                    texture_ids=[tex.id],
                    output_format="PNG",
                    start_time=0.0,
                    end_time=0.0,
                    fps=project.fps,
                    enabled=True,
                )
                return [dyn_job]

        return []

    # If no specific render job was requested:
    if project.render_jobs:
        enabled = [j for j in project.render_jobs if j.enabled]
        return enabled if enabled else list(project.render_jobs)

    # Default job: render all top-level textures in the project (excluding subgraphs)
    default_job = ProjectRenderJob(
        name="All Textures (PNG)",
        texture_ids=[t.id for t in project.textures if not getattr(t, "is_subgraph", False)],
        output_format="PNG",
        start_time=0.0,
        end_time=0.0,
        fps=project.fps,
        enabled=True,
    )
    return [default_job]


def render_project_headless(
    project: Project,
    render_job_name_or_id: Optional[str] = None,
    jobs_to_run: Optional[List[ProjectRenderJob]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    override_width: Optional[int] = None,
    override_height: Optional[int] = None,
    verbose: bool = True,
) -> int:
    """
    Renders textures or animations for a Project without opening a GUI window.

    Args:
        project: The Project instance to render.
        render_job_name_or_id: Optional job id, job name, texture id, or texture name to filter.
        jobs_to_run: Optional explicit list of ProjectRenderJob to execute.
        output_dir: Optional custom base output directory (defaults to 'exports/').
        override_width: Optional width override in pixels.
        override_height: Optional height override in pixels.
        verbose: Whether to print console progress and timing.

    Returns:
        The total number of frames successfully exported.
    """
    load_node_modules()

    if not project or not project.textures:
        if verbose:
            print("[Texturang Headless] No textures available in the project to render.")
        return 0

    if jobs_to_run is None:
        jobs_to_run = resolve_render_jobs(project, render_job_name_or_id)

    if not jobs_to_run:
        if verbose:
            print(
                f"[Texturang Headless Error] Could not find any render job or texture matching '{render_job_name_or_id}'."
            )
        return 0

    start_wall = time.time()
    total_frames_saved = 0
    errors: List[str] = []

    if verbose:
        print(f"[Texturang Headless] Project: '{project.name}'")
        print(
            f"[Texturang Headless] Textures: {len(project.textures)} | Palettes: {len(project.palettes)} | Jobs to execute: {len(jobs_to_run)}"
        )

    for job_idx, job in enumerate(jobs_to_run, 1):
        targets = job.get_target_textures(project)
        if not targets:
            if verbose:
                print(
                    f"\n[Job {job_idx}/{len(jobs_to_run)}] '{job.name}': No textures selected to render."
                )
            continue

        times = job.get_frame_times()
        is_seq = job.num_frames > 1
        fmt_upper = job.output_format.upper()
        pillow_fmt = "JPEG" if fmt_upper in ("JPEG", "JPG") else fmt_upper

        res_info = f", resolution: {job.override_width}x{job.override_height}" if (job.override_width or job.override_height) else ""
        if verbose:
            print(
                f"\n[Job {job_idx}/{len(jobs_to_run)}] '{job.name}' ({len(targets)} texture(s), {len(times)} frame(s) each, format: {job.output_format}{res_info})"
            )

        for tex_idx, tex in enumerate(targets, 1):
            for f_idx, t in enumerate(times):
                try:
                    gdict = tex.to_dict()
                    gdict["time"] = t
                    gdict["fps"] = job.fps
                    gdict["palettes"] = [p.to_dict() for p in project.palettes]
                    sub_dicts = [s.to_dict() for s in project.textures if getattr(s, "is_subgraph", False)]
                    gdict["subgraphs"] = sub_dicts
                    if project.assets:
                        ref_ids = collect_referenced_asset_ids([gdict] + sub_dicts)
                        if ref_ids:
                            gdict["assets"] = [a.to_dict() for a in project.assets if a.id in ref_ids]

                    eff_w = override_width if override_width is not None else job.override_width
                    eff_h = override_height if override_height is not None else job.override_height

                    rgb_bytes, w, h, _, _ = evaluate_graph(
                        gdict,
                        override_width=eff_w,
                        override_height=eff_h,
                    )
                    mode = "RGBA" if len(rgb_bytes) == w * h * 4 else "RGB"
                    img = Image.frombytes(mode, (w, h), rgb_bytes)

                    frame_arg = f_idx if is_seq else None
                    out_path = job.compute_output_path(
                        project.name, tex, frame_arg, base_dir=output_dir
                    )
                    out_path.parent.mkdir(parents=True, exist_ok=True)

                    out_node = tex.get_output_node()
                    if out_node and out_node.node_type == "TilesetOutput":
                        saved_paths = export_tileset_node(
                            img,
                            out_path,
                            out_node.params,
                            texture_name=tex.name,
                            format_name=pillow_fmt,
                        )
                        total_frames_saved += len(saved_paths)
                        if verbose:
                            folder_prefix = f"{tex.folder}/" if tex.folder else ""
                            time_str = f" @ t={t:.2f}s" if is_seq else ""
                            print(
                                f"  -> [{tex_idx}/{len(targets)}] {folder_prefix}{tex.name}{time_str} ({w}x{h}) -> {len(saved_paths)} tiles/files at {out_path.parent}"
                            )
                    else:
                        if pillow_fmt in ("JPEG", "BMP") and img.mode in ("RGBA", "LA"):
                            img = img.convert("RGB")

                        img.save(out_path, format=pillow_fmt)
                        total_frames_saved += 1

                        if verbose:
                            folder_prefix = f"{tex.folder}/" if tex.folder else ""
                            time_str = f" @ t={t:.2f}s" if is_seq else ""
                            print(
                                f"  -> [{tex_idx}/{len(targets)}] {folder_prefix}{tex.name}{time_str} ({w}x{h}) -> {out_path}"
                            )
                except Exception as e:
                    err_msg = f"{tex.name} (frame {f_idx}): {e}"
                    errors.append(err_msg)
                    if verbose:
                        print(f"  [ERROR] {err_msg}")

    elapsed = time.time() - start_wall
    if verbose:
        print("\n" + "=" * 60)
        if errors:
            print(
                f"[Texturang Headless] Finished with errors. Saved {total_frames_saved} frame(s) with {len(errors)} error(s) in {elapsed:.2f}s."
            )
        else:
            print(
                f"[Texturang Headless] Successfully rendered {total_frames_saved} frame(s) in {elapsed:.2f}s."
            )
        print("=" * 60)

    return total_frames_saved
