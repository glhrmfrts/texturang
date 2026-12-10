from __future__ import annotations

import copy
import hashlib
import io
import math
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import pygame
from PIL import Image, ImageDraw, ImageFont

Image.init()
PILLOW_SAVE_FORMATS = sorted(set(Image.SAVE.keys()))
COMMON_PILLOW_FORMATS = ["PNG", "JPEG", "WEBP", "BMP", "TIFF", "TGA", "GIF"]

from texturang.model import (
    ASSET_KINDS,
    Connection,
    GraphComment,
    Node,
    PaletteColor,
    ParamDef,
    PortDef,
    Project,
    ProjectAsset,
    ProjectPalette,
    ProjectRenderJob,
    RGB,
    TextureGraph,
    TreeEntry,
    collect_referenced_asset_ids,
    hex_to_rgb,
    infer_asset_kind,
    is_asset_url,
    make_asset_url,
    parse_asset_url,
    rgb_to_hex,
)
from texturang.nodes import (
    NODE_SPECS,
    create_node,
    create_starter_project,
    evaluate_graph,
    load_starter_project,
    resolve_palette_color_params,
)
from texturang.basic_nodes.tileset_output import export_tileset_node, get_tile_dimensions
from texturang.paths import default_exports_dir, default_projects_dir, resource_path
from texturang.ui_framework import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_RED,
    BG_CANVAS,
    BG_DARK,
    BG_NODE,
    BG_NODE_SELECTED,
    BG_PANEL,
    BG_PANEL_HEADER,
    BORDER_DARK,
    BORDER_HIGHLIGHT,
    BORDER_SUBTLE,
    COMMENT_COLOR_SWATCHES,
    FOLDER_GOLD,
    MSG_COLORS,
    PORT_COLORS,
    PRESET_SWATCHES,
    TEXT_ACCENT,
    TEXT_MAIN,
    TEXT_MUTED,
    UIFramework,
    draw_bezier,
    draw_checkbox,
    draw_folder_icon,
)
from texturang.worker import BackgroundRebuildManager, RenderResult

RESOLUTIONS: Tuple[int, ...] = (128, 256, 512, 1024, 2048)


class TexturangApp(UIFramework):
    """Main Pygame UI and application controller for Texturang."""

    NODE_W = 154
    NODE_HEADER_H = 26
    PORT_ROW_H = 20
    NODE_THUMB_SIZE = 56
    TREE_THUMB_SIZE = 42

    def __init__(
        self,
        project: Optional[Project] = None,
        headless: bool = False,
        render_job: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.render_job = render_job
        self.output_dir = output_dir

        self.init_ui_framework(
            win_w=1280,
            win_h=720,
            caption="Texturang — Procedural Node-Based Texture Studio",
            headless=headless,
            icon_path=resource_path("SelfLogo.png"),
        )

        # Layout dimensions
        self.toolbar_h = 44
        self.left_panel_w = 290
        self.right_panel_w = 310
        self.graph_panel_h = 340
        self.timeline_h = 34
        self.dragging_splitter = False

        # State
        self.project: Project = project or load_starter_project()
        self.worker = BackgroundRebuildManager(num_workers=2)

        # Cached Pygame surfaces
        self.texture_surfaces: Dict[str, pygame.Surface] = {}
        self.texture_raw: Dict[str, Tuple[bytes, int, int]] = {}
        self.texture_thumbs: Dict[str, pygame.Surface] = {}
        self.node_thumbs: Dict[Tuple[str, str], pygame.Surface] = {}

        # Directory Tree UI State
        self.collapsed_folders: Set[str] = set()
        self.tree_focus_kind: str = "texture"  # "root", "folder", or "texture"
        self.tex_list_scroll: int = 0
        # Drag-and-drop inside Directory Tree: (kind, id_or_path, display_name, start_pos)
        self.tree_drag_candidate: Optional[Tuple[str, str, str, Tuple[int, int]]] = None
        self.tree_dragging: Optional[Tuple[str, str, str]] = None
        self.tree_folder_drop_targets: List[Tuple[pygame.Rect, str]] = []

        # Center Viewport camera
        self.preview_zoom: float = 1.0
        self.preview_pan: List[float] = [0.0, 0.0]
        self.preview_dragging: bool = False
        self.tile_2x2: bool = False
        self.preview_selected_node: bool = False
        self.checker_surf = self._create_checkerboard(320, 320, 16)

        # Interactive Canvas node painting state
        self.canvas_brush_mode: str = "paint"  # "paint" or "erase"
        self.painting_canvas_stroke: Optional[Tuple[str, Dict[str, Any]]] = None
        self._canvas_stroke_pre_snapshot: Optional[Dict[str, Any]] = None

        # Bottom Node Graph camera & interaction
        self.graph_pan: List[float] = [20.0, 20.0]
        self.graph_zoom: float = 1.0
        self.graph_panning: bool = False
        self.dragging_node_id: Optional[str] = None
        self.drag_node_offset: Tuple[float, float] = (0.0, 0.0)
        self.dragging_comment_id: Optional[str] = None
        self.drag_comment_offset: Tuple[float, float] = (0.0, 0.0)

        # Wire connection dragging: (from_node_id, from_port)
        self.connecting_wire: Optional[Tuple[str, str]] = None
        self.mouse_pos: Tuple[int, int] = (0, 0)

        # Inspector slider dragging: (node_id, param_def, rect, channel_idx_or_None)
        self.active_slider: Optional[Tuple[str, ParamDef, pygame.Rect, Optional[int]]] = None
        self.inspector_scroll: int = 0
        self.inspector_max_scroll: int = 0
        self._last_inspected_node_id: Optional[str] = None

        # Context menu for adding nodes: (screen_x, screen_y, graph_x, graph_y)
        self.add_node_menu: Optional[Tuple[int, int, float, float]] = None

        # Context menu for right-clicking a graph in the project tree: (screen_x, screen_y, texture_id)
        self.tree_context_menu: Optional[Tuple[int, int, str]] = None

        # Context menu for right-clicking a node in the node graph: (screen_x, screen_y, texture_id, node_id)
        self.node_context_menu: Optional[Tuple[int, int, str, str]] = None

        # Node clipboard for copy/pasting nodes between graphs: dict with node_type, title, x, y, params
        self.node_clipboard: Optional[Dict[str, Any]] = None

        # Top toolbar File sub-menu state
        self.file_menu_open: bool = False
        self.file_btn_rect: pygame.Rect = pygame.Rect(144, 8, 58, 28)

        # Palettes Modal Window state
        self.palettes_modal_open: bool = False
        self.palette_list_scroll: int = 0
        self.palette_color_scroll: int = 0
        self.selected_palette_color_idx: int = 0
        self.active_palette_rgb_slider: Optional[Tuple[int, pygame.Rect]] = None

        # Assets Modal Window & Asset Picker Dialog state
        self.assets_modal_open: bool = False
        self.assets_filter_kind: str = "all"  # "all", "image", "font", "text", "binary"
        self.assets_list_scroll: int = 0
        self.assets_list_max_scroll: int = 0
        self.asset_thumb_surfaces: Dict[Tuple[str, str], pygame.Surface] = {}
        self.asset_preview_surfaces: Dict[Tuple[str, str], Tuple[Optional[pygame.Surface], str]] = {}
        self.asset_picker_state: Optional[Dict[str, Any]] = None
        self._last_asset_picker_click: Optional[Tuple[str, float]] = None

        # Confirmation / Warning Dialog state
        self.confirm_dialog_state: Optional[Dict[str, Any]] = None

        # Custom Size Modal Window state
        self.custom_size_modal_open: bool = False
        self.custom_size_w_str: str = "512"
        self.custom_size_h_str: str = "512"
        self.custom_size_active_field: str = "width"  # "width" or "height"

        # Render Jobs Modal Window state
        self.render_jobs_modal_open: bool = False
        self.selected_render_job_id: Optional[str] = None
        self.render_jobs_scroll: int = 0
        self.render_jobs_tex_scroll: int = 0
        self.render_jobs_collapsed_folders: Set[str] = set()
        self.render_jobs_status: str = ""
        self.render_job_edit_field: Optional[str] = None  # "name", "start_time", "end_time", "fps"
        self.render_job_edit_str: str = ""
        self.render_jobs_format_idx: int = 0

        # Render Progress Dialog state
        self.render_progress_dialog_open: bool = False
        self.render_progress_running: bool = False
        self.render_progress_total: int = 0
        self.render_progress_done: int = 0
        self.render_progress_current_desc: str = ""
        self.render_progress_errors: List[str] = []
        self.render_progress_cancel_requested: bool = False
        self.render_progress_start_time: float = 0.0
        self.render_progress_elapsed: float = 0.0
        self.render_progress_thread: Optional[threading.Thread] = None

        # Lower-Left Node Library state
        self.node_lib_search_query: str = ""
        self.node_lib_search_focused: bool = False
        self.node_lib_scroll: int = 0
        self.node_lib_max_scroll: int = 0
        self.node_lib_collapsed_cats: Set[str] = set()
        self.node_lib_search_rect: pygame.Rect = pygame.Rect(0, 0, 0, 0)
        self._spawn_cascade_offset: int = 0

        # Lower-Right Recent Nodes state
        self.recent_nodes_panel_w: int = self.right_panel_w
        self.recent_node_types: List[str] = []
        self.recent_nodes_scroll: int = 0
        self.recent_nodes_max_scroll: int = 0

        # Time Strip (timeline) state
        self.timeline_zoom_s: float = 10.0  # Visible window length in seconds (1..30)
        self.timeline_scroll_s: float = 0.0  # Visible window start in seconds
        self.timeline_dragging: bool = False
        self.timeline_ruler_rect: pygame.Rect = pygame.Rect(0, 0, 0, 0)

        # Toolbar FPS text input state
        self.fps_input_focused: bool = False
        self.fps_input_str: str = str(self.project.fps)
        self.fps_input_rect: pygame.Rect = pygame.Rect(0, 0, 0, 0)
        self.worker.fps = self.project.fps

        # Inline text editing:
        # ("texture_name" | "folder_name" | "project_name" | "node_title" | "palette_name" | "palette_color_name" | "palette_color_hex" | "node_param_float", target_id, current_str)
        self.text_edit: Optional[Tuple[str, str, str]] = None
        self.float_param_select_all: bool = False
        self.active_float_param_input_rect: Optional[pygame.Rect] = None
        self.active_path_param_input_rect: Optional[pygame.Rect] = None
        self.ui_float_param_targets: List[Tuple[str, ParamDef, pygame.Rect, pygame.Rect]] = []
        self._last_float_label_click: Optional[Tuple[str, float, Tuple[int, int]]] = None

        # Inline Node Graph comment creation / editing:
        # {"comment_id": Optional[str], "gx": float, "gy": float, "text": str, "color": RGB}
        self.comment_edit: Optional[Dict[str, Any]] = None
        self.last_comment_color: RGB = COMMENT_COLOR_SWATCHES[0]

        # Whole-Project Snapshot Undo / Redo History
        self.max_undo_steps: int = 100
        self.undo_stack: List[Tuple[Dict[str, Any], str]] = []
        self.redo_stack: List[Tuple[Dict[str, Any], str]] = []
        self._pending_drag_snapshot: Optional[Tuple[Dict[str, Any], str]] = None
        self._max_revision_by_tex: Dict[str, int] = {
            t.id: t.revision for t in self.project.textures
        }

        # Status toast message: (text, expire_time)
        self.status_message: Tuple[str, str, float] = (
            "info",
            "Welcome to Texturang! Drag textures onto folders in the tree to organize.",
            time.time() + 6.0,
        )

        # External file watcher state: (tex_id, node_id, resolved_path) -> (mtime_ns, size, sha1)
        self._watched_file_states: Dict[Tuple[str, str, str], Tuple[int, int, bytes]] = {}

        # Trigger initial background builds for all textures in the project
        for tex in self.project.textures:
            self._request_texture_rebuild(tex, fast_preview_first=False)
        self.poll_watched_files(trigger_rebuild=False)
        self._sync_recent_nodes_from_project()

    def _get_project_subgraphs(self) -> List[TextureGraph]:
        return [t for t in self.project.textures if getattr(t, "is_subgraph", False)]

    def _request_texture_rebuild(
        self, tex: TextureGraph, fast_preview_first: bool = False
    ) -> None:
        self.worker.request_rebuild(
            tex,
            fast_preview_first=fast_preview_first,
            palettes=self.project.palettes,
            subgraphs=self._get_project_subgraphs(),
            assets=self.project.assets,
        )

    def _has_blocking_popup_menu(self) -> bool:
        return (
            self.add_node_menu is not None
            or self.node_context_menu is not None
            or self.tree_context_menu is not None
        )

    # -----------------------------------------------------------------------
    # Whole-Project Snapshot Undo / Redo
    # -----------------------------------------------------------------------

    def capture_project_snapshot(self) -> Dict[str, Any]:
        """Captures a deep, self-contained dictionary snapshot of the entire Project."""
        return copy.deepcopy(self.project.to_dict())

    @staticmethod
    def _strip_revisions(proj_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Returns a copy of a project dict with transient revision counters removed for comparison."""
        cleaned = copy.deepcopy(proj_dict)
        for td in cleaned.get("textures", []):
            td.pop("revision", None)
            td.pop("selected_node_id", None)
            td.pop("time", None)
        cleaned.pop("active_texture_id", None)
        cleaned.pop("active_palette_id", None)
        cleaned.pop("active_asset_id", None)
        cleaned.pop("selected_folder", None)
        return cleaned

    def _snapshots_differ(self, snap_a: Dict[str, Any], snap_b: Dict[str, Any]) -> bool:
        return self._strip_revisions(snap_a) != self._strip_revisions(snap_b)

    def push_undo_snapshot(
        self, label: str, snapshot: Optional[Dict[str, Any]] = None
    ) -> None:
        """Pushes a whole-project snapshot onto the undo stack and clears redo history."""
        snap = snapshot if snapshot is not None else self.capture_project_snapshot()
        if self.undo_stack and not self._snapshots_differ(self.undo_stack[-1][0], snap):
            return
        self.undo_stack.append((snap, label))
        if len(self.undo_stack) > self.max_undo_steps:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    @staticmethod
    def _texture_eval_signature(tex_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Extracts the fields of a serialized TextureGraph that affect pixel evaluation."""
        nodes_sig = []
        for nd in sorted(tex_dict.get("nodes", []), key=lambda x: x["id"]):
            nodes_sig.append(
                {
                    "id": nd["id"],
                    "node_type": nd["node_type"],
                    "params": nd.get("params", {}),
                }
            )
        return {
            "width": tex_dict.get("width", 512),
            "height": tex_dict.get("height", 512),
            "time": tex_dict.get("time", 0.0),
            "nodes": nodes_sig,
            "connections": tex_dict.get("connections", []),
        }

    def _restore_project_snapshot(self, snap: Dict[str, Any]) -> None:
        """Restores self.project from a whole-project snapshot and rebuilds modified textures."""
        old_sigs: Dict[str, Dict[str, Any]] = {
            t.id: self._texture_eval_signature(t.to_dict()) for t in self.project.textures
        }
        old_assets: Dict[str, str] = {a.id: a.content_b64 for a in self.project.assets}
        cur_file = self.project.file_path
        # Timeline positions are view state: keep them across undo/redo
        cur_times: Dict[str, float] = {t.id: t.time for t in self.project.textures}
        self.project = Project.from_dict(copy.deepcopy(snap), file_path=cur_file)
        for t in self.project.textures:
            if t.id in cur_times:
                t.time = cur_times[t.id]
        self._sync_fps_from_project()
        self.sync_palette_color_nodes(trigger_rebuild=False)

        new_assets: Dict[str, str] = {a.id: a.content_b64 for a in self.project.assets}
        assets_changed = old_assets != new_assets
        if assets_changed:
            self.asset_thumb_surfaces.clear()
            self.asset_preview_surfaces.clear()

        for tex in self.project.textures:
            new_sig = self._texture_eval_signature(tex.to_dict())
            uses_assets = bool(collect_referenced_asset_ids([tex.to_dict()]))
            needs_rebuild = (
                tex.id not in old_sigs
                or old_sigs[tex.id] != new_sig
                or tex.id not in self.texture_surfaces
                or (assets_changed and uses_assets)
            )
            if needs_rebuild:
                next_rev = max(tex.revision, self._max_revision_by_tex.get(tex.id, 1)) + 1
                tex.revision = next_rev
                self._max_revision_by_tex[tex.id] = next_rev
                self._request_texture_rebuild(tex, fast_preview_first=False)

    def action_undo(self) -> None:
        if self.text_edit is not None:
            self.commit_text_edit(apply_changes=True)
        if self.comment_edit is not None:
            self.commit_comment_edit(apply_changes=True)
        if not self.undo_stack:
            self.set_toast("Nothing to undo.")
            return
        snap, label = self.undo_stack.pop()
        self.redo_stack.append((self.capture_project_snapshot(), label))
        self._restore_project_snapshot(snap)
        self.set_toast(f"Undo: {label} ({len(self.undo_stack)} left)")

    def action_redo(self) -> None:
        if self.text_edit is not None:
            self.commit_text_edit(apply_changes=True)
        if self.comment_edit is not None:
            self.commit_comment_edit(apply_changes=True)
        if not self.redo_stack:
            self.set_toast("Nothing to redo.")
            return
        snap, label = self.redo_stack.pop()
        self.undo_stack.append((self.capture_project_snapshot(), label))
        self._restore_project_snapshot(snap)
        self.set_toast(f"Redo: {label} ({len(self.redo_stack)} left)")

    # -----------------------------------------------------------------------
    # Layout Rectangles
    # -----------------------------------------------------------------------

    @property
    def is_typing_text(self) -> bool:
        """Returns True whenever the user is actively typing in any text input field."""
        return (
            self.text_edit is not None
            or self.comment_edit is not None
            or self.node_lib_search_focused
            or self.custom_size_modal_open
            or self.fps_input_focused
            or (self.render_jobs_modal_open and self.render_job_edit_field is not None)
        )

    @property
    def rect_toolbar(self) -> pygame.Rect:
        return pygame.Rect(0, 0, self.win_w, self.toolbar_h)

    @property
    def top_area_h(self) -> int:
        """Height of the upper panels (tree / viewport / inspector) above the time strip."""
        return max(60, self.win_h - self.toolbar_h - self.timeline_h - self.graph_panel_h)

    @property
    def rect_left_panel(self) -> pygame.Rect:
        return pygame.Rect(0, self.toolbar_h, self.left_panel_w, self.top_area_h)

    @property
    def rect_center_view(self) -> pygame.Rect:
        w = max(100, self.win_w - self.left_panel_w - self.right_panel_w)
        return pygame.Rect(self.left_panel_w, self.toolbar_h, w, self.top_area_h)

    @property
    def rect_right_panel(self) -> pygame.Rect:
        return pygame.Rect(
            self.win_w - self.right_panel_w, self.toolbar_h, self.right_panel_w, self.top_area_h
        )

    @property
    def rect_timeline(self) -> pygame.Rect:
        """Thin full-width time strip between the main texture view and the node graph."""
        return pygame.Rect(0, self.win_h - self.graph_panel_h - self.timeline_h, self.win_w, self.timeline_h)

    @property
    def rect_node_library(self) -> pygame.Rect:
        return pygame.Rect(0, self.win_h - self.graph_panel_h, self.left_panel_w, self.graph_panel_h)

    @property
    def rect_recent_nodes(self) -> pygame.Rect:
        return pygame.Rect(
            self.win_w - self.recent_nodes_panel_w,
            self.win_h - self.graph_panel_h,
            self.recent_nodes_panel_w,
            self.graph_panel_h,
        )

    @property
    def rect_graph_panel(self) -> pygame.Rect:
        w = max(100, self.win_w - self.left_panel_w - self.recent_nodes_panel_w)
        return pygame.Rect(self.left_panel_w, self.win_h - self.graph_panel_h, w, self.graph_panel_h)

    @property
    def rect_splitter(self) -> pygame.Rect:
        # Sits on the top edge of the time strip (time strip + graph resize together)
        return pygame.Rect(0, self.win_h - self.graph_panel_h - self.timeline_h - 4, self.win_w, 7)

    # -----------------------------------------------------------------------
    # Graph Coordinate Transforms & Node Geometry
    # -----------------------------------------------------------------------

    def graph_to_screen(self, gx: float, gy: float) -> Tuple[float, float]:
        r = self.rect_graph_panel
        sx = r.x + self.graph_pan[0] + gx * self.graph_zoom
        sy = r.y + 28 + self.graph_pan[1] + gy * self.graph_zoom
        return sx, sy

    def screen_to_graph(self, sx: float, sy: float) -> Tuple[float, float]:
        r = self.rect_graph_panel
        gx = (sx - r.x - self.graph_pan[0]) / self.graph_zoom
        gy = (sy - (r.y + 28) - self.graph_pan[1]) / self.graph_zoom
        return gx, gy

    def get_node_dimensions(self, node: Node) -> Tuple[float, float]:
        spec = NODE_SPECS[node.node_type]
        num_ports = max(len(spec.inputs), len(spec.outputs), 1)
        h = self.NODE_HEADER_H + num_ports * self.PORT_ROW_H + self.NODE_THUMB_SIZE + 16
        return float(self.NODE_W), float(h)

    def get_node_screen_rect(self, node: Node) -> pygame.Rect:
        nw, nh = self.get_node_dimensions(node)
        sx, sy = self.graph_to_screen(node.x, node.y)
        return pygame.Rect(
            int(sx),
            int(sy),
            int(nw * self.graph_zoom),
            int(nh * self.graph_zoom),
        )

    def get_port_screen_pos(self, node: Node, port_name: str, is_output: bool) -> Tuple[int, int]:
        spec = NODE_SPECS[node.node_type]
        ports = spec.outputs if is_output else spec.inputs
        idx = next((i for i, p in enumerate(ports) if p.name == port_name), 0)
        nw, _ = self.get_node_dimensions(node)
        gx = node.x + (nw if is_output else 0.0)
        gy = node.y + self.NODE_HEADER_H + 12 + idx * self.PORT_ROW_H
        sx, sy = self.graph_to_screen(gx, gy)
        return int(sx), int(sy)

    # -----------------------------------------------------------------------
    # Background Worker Synchronization
    # -----------------------------------------------------------------------

    def process_worker_results(self) -> None:
        for res in self.worker.poll_results():
            if res.error or not res.rgb_bytes:
                if res.error:
                    self.set_toast_error(f"Build error: {res.error}", 5.0)
                continue

            mode = "RGBA" if len(res.rgb_bytes) == res.width * res.height * 4 else "RGB"
            surf = pygame.image.frombuffer(res.rgb_bytes, (res.width, res.height), mode).copy()
            self.texture_surfaces[res.texture_id] = surf
            if not res.is_fast_preview:
                self.texture_raw[res.texture_id] = (res.rgb_bytes, res.width, res.height)

            # Create thumbnail for Left Panel directory tree
            thumb = pygame.transform.smoothscale(
                surf, (self.TREE_THUMB_SIZE, self.TREE_THUMB_SIZE)
            )
            self.texture_thumbs[res.texture_id] = thumb

            # Store per-node thumbnails
            psize = res.preview_size
            for nid, nbytes in res.node_previews.items():
                mode_n = "RGBA" if len(nbytes) == psize * psize * 4 else "RGB"
                nsurf = pygame.image.frombuffer(nbytes, (psize, psize), mode_n).copy()
                self.node_thumbs[(res.texture_id, nid)] = nsurf

    def trigger_active_rebuild(self, fast_preview_first: bool = True) -> None:
        tex = self.project.active_texture
        if tex is not None:
            next_rev = max(tex.revision, self._max_revision_by_tex.get(tex.id, 1)) + 1
            tex.revision = next_rev
            self._max_revision_by_tex[tex.id] = next_rev
            self._request_texture_rebuild(tex, fast_preview_first=fast_preview_first)
            if getattr(tex, "is_subgraph", False):
                for other_tex in self.project.textures:
                    if other_tex.id == tex.id:
                        continue
                    if any(nd.node_type == "CallSubGraph" for nd in other_tex.nodes.values()):
                        orev = max(other_tex.revision, self._max_revision_by_tex.get(other_tex.id, 1)) + 1
                        other_tex.revision = orev
                        self._max_revision_by_tex[other_tex.id] = orev
                        self._request_texture_rebuild(other_tex, fast_preview_first=fast_preview_first)

    def sync_palette_color_nodes(
        self, trigger_rebuild: bool = True, fast_preview_first: bool = True
    ) -> None:
        """
        Synchronizes all PaletteColor nodes across all textures in the project with
        the current project palettes, triggering background rebuilds for any texture
        whose resolved palette color changed.
        """
        if not self.project.palettes:
            return
        for tex in self.project.textures:
            changed = False
            for node in tex.nodes.values():
                if node.node_type == "PaletteColor":
                    resolved = resolve_palette_color_params(node.params, self.project.palettes)
                    if tuple(node.params.get("color", ())) != resolved:
                        node.params["color"] = resolved
                        changed = True
                elif node.node_type == "ThemePalette":
                    changed = True
            if changed and trigger_rebuild:
                next_rev = max(tex.revision, self._max_revision_by_tex.get(tex.id, 1)) + 1
                tex.revision = next_rev
                self._max_revision_by_tex[tex.id] = next_rev
                self._request_texture_rebuild(tex, fast_preview_first=fast_preview_first)

    @staticmethod
    def _compute_file_watch_signature(path_str: str) -> Optional[Tuple[int, int, bytes]]:
        if not path_str:
            return None
        try:
            p = Path(path_str)
            if not p.is_file():
                return None
            st = p.stat()
            digest = b""
            if st.st_size <= 2 * 1024 * 1024:
                digest = hashlib.sha1(p.read_bytes()).digest()
            return (int(st.st_mtime_ns), int(st.st_size), digest)
        except OSError:
            return None

    def poll_watched_files(self, trigger_rebuild: bool = True) -> List[str]:
        """
        Polls external files referenced by nodes (such as ShaderToy GLSL files)
        for changes on disk and automatically triggers background rebuilds of
        affected texture graphs.
        """
        rebuilt_tex_ids: List[str] = []
        active_keys: Set[Tuple[str, str, str]] = set()
        subgraph_changed = False

        for tex in self.project.textures:
            tex_changed = False
            for node in tex.nodes.values():
                if node.node_type not in ("ShaderToy", "Shadertoy", "GLSLShader", "Shader"):
                    continue
                path_str = ""
                for k in ("path", "shader_path", "file_path", "glsl_path", "shader_file", "file"):
                    v = node.params.get(k)
                    if v is not None and str(v).strip():
                        path_str = str(v).strip()
                        break
                if not path_str or is_asset_url(path_str):
                    continue
                try:
                    norm_path = str(Path(path_str).resolve())
                except OSError:
                    norm_path = path_str

                key = (tex.id, node.id, norm_path)
                active_keys.add(key)
                sig = self._compute_file_watch_signature(path_str)
                if sig is None:
                    continue
                prev_sig = self._watched_file_states.get(key)
                if prev_sig is None:
                    self._watched_file_states[key] = sig
                elif prev_sig != sig:
                    self._watched_file_states[key] = sig
                    tex_changed = True

            if tex_changed and trigger_rebuild:
                next_rev = max(tex.revision, self._max_revision_by_tex.get(tex.id, 1)) + 1
                tex.revision = next_rev
                self._max_revision_by_tex[tex.id] = next_rev
                self._request_texture_rebuild(tex, fast_preview_first=False)
                rebuilt_tex_ids.append(tex.id)
                if getattr(tex, "is_subgraph", False):
                    subgraph_changed = True

        if subgraph_changed and trigger_rebuild:
            for other_tex in self.project.textures:
                if other_tex.id in rebuilt_tex_ids:
                    continue
                if any(nd.node_type == "CallSubGraph" for nd in other_tex.nodes.values()):
                    orev = max(other_tex.revision, self._max_revision_by_tex.get(other_tex.id, 1)) + 1
                    other_tex.revision = orev
                    self._max_revision_by_tex[other_tex.id] = orev
                    self._request_texture_rebuild(other_tex, fast_preview_first=False)
                    rebuilt_tex_ids.append(other_tex.id)

        stale_keys = [k for k in self._watched_file_states if k not in active_keys]
        for k in stale_keys:
            self._watched_file_states.pop(k, None)

        if rebuilt_tex_ids and trigger_rebuild:
            self.set_toast("Detected GLSL shader change — rebuilding texture.")

        return rebuilt_tex_ids

    check_watched_files = poll_watched_files

    # -----------------------------------------------------------------------
    # Project, Directory Tree & Export Actions
    # -----------------------------------------------------------------------

    def _expand_folder_and_ancestors(self, folder_path: str) -> None:
        if not folder_path:
            return
        parts = folder_path.split("/")
        for i in range(1, len(parts) + 1):
            sub = "/".join(parts[:i])
            self.collapsed_folders.discard(sub)

    def action_new_project(self) -> None:
        self.project = create_starter_project()
        self._sync_fps_from_project()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.collapsed_folders.clear()
        self.texture_surfaces.clear()
        self.texture_thumbs.clear()
        self.node_thumbs.clear()
        self.asset_thumb_surfaces.clear()
        self.asset_preview_surfaces.clear()
        self.assets_modal_open = False
        self.asset_picker_state = None
        self.confirm_dialog_state = None
        for tex in self.project.textures:
            self._max_revision_by_tex[tex.id] = tex.revision
            self._request_texture_rebuild(tex, fast_preview_first=False)
        self._sync_recent_nodes_from_project()
        self.set_toast("Created new starter project.")

    def exit_text_edit_state(self, apply_changes: bool = True) -> None:
        """Exits any active text-editing state across all UI components and panels."""
        if self.text_edit is not None:
            kind, tid, cur_s = self.text_edit
            if kind == "node_param_path":
                # For path parameters, discard incomplete typed text so the file browser result
                # (or previous valid path) takes precedence.
                self.commit_text_edit(apply_changes=False)
            else:
                self.commit_text_edit(apply_changes=apply_changes)
        self.text_edit = None
        self.float_param_select_all = False
        self.active_float_param_input_rect = None
        self.active_path_param_input_rect = None

        if self.render_job_edit_field is not None:
            if self.render_job_edit_field == "output_dir":
                self.render_job_edit_field = None
                self.render_job_edit_str = ""
            else:
                self._commit_render_job_field_edit()
            self.render_job_edit_field = None
            self.render_job_edit_str = ""

        if self.comment_edit is not None:
            self.commit_comment_edit(apply_changes=apply_changes)
        self.comment_edit = None

        if self.node_lib_search_focused:
            self.node_lib_search_focused = False

        if self.fps_input_focused:
            if apply_changes:
                self.apply_fps_input()
            self.fps_input_focused = False

        if self.custom_size_modal_open:
            if apply_changes:
                self.apply_custom_size()

    def _run_native_file_dialog(self, mode: str, **kwargs: Any) -> Optional[str]:
        """Opens a native OS file/folder dialog via tkinter.filedialog."""
        self.exit_text_edit_state()
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            result: Optional[str] = None
            try:
                if mode == "save":
                    result = filedialog.asksaveasfilename(parent=root, **kwargs)
                elif mode == "open":
                    result = filedialog.askopenfilename(parent=root, **kwargs)
                elif mode == "dir":
                    result = filedialog.askdirectory(parent=root, **kwargs)
            finally:
                root.destroy()
            pygame.event.clear()
            self.exit_text_edit_state()
            return result if result else None
        except Exception as exc:
            self.set_toast(f"Native dialog unavailable ({exc}), using default path.")
            return None

    def action_save_project(self, save_as: bool = False) -> None:
        self.exit_text_edit_state()

        if not save_as and self.project.file_path:
            try:
                path = Path(self.project.file_path)
                self.project.save_to_file(path)
                self.set_toast(f"Project saved to {path}")
                return
            except Exception as exc:
                self.set_toast(f"Error saving project: {exc}")
                return

        out_dir = default_projects_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        default_name = (
            Path(self.project.file_path).name
            if self.project.file_path
            else f"{''.join(c if c.isalnum() or c in '_-' else '_' for c in self.project.name)}.txproj"
        )
        chosen = self._run_native_file_dialog(
            "save",
            title="Save Texturang Project",
            initialdir=str(Path(self.project.file_path).parent if self.project.file_path else out_dir.resolve()),
            initialfile=default_name,
            defaultextension=".txproj",
            filetypes=[("Texturang Project", "*.txproj"), ("JSON Files", "*.json"), ("All Files", "*.*")],
        )
        if not chosen:
            return
        path = Path(chosen)
        try:
            self.project.save_to_file(path)
            self.set_toast(f"Project saved to {path}")
        except Exception as exc:
            self.set_toast(f"Error saving project: {exc}")

    def action_save_project_as(self) -> None:
        self.action_save_project(save_as=True)

    def action_load_project(self) -> None:
        self.exit_text_edit_state()
        out_dir = default_projects_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        chosen = self._run_native_file_dialog(
            "open",
            title="Open Texturang Project",
            initialdir=str(out_dir.resolve()),
            filetypes=[("Texturang Project", "*.txproj"), ("JSON Files", "*.json"), ("All Files", "*.*")],
        )
        if not chosen:
            return
        path = Path(chosen)
        if not path.is_file():
            self.set_toast(f"File not found: {path}")
            return
        try:
            self.project = Project.load_from_file(path)
            self._sync_fps_from_project()
            self.undo_stack.clear()
            self.redo_stack.clear()
            self.collapsed_folders.clear()
            self.texture_surfaces.clear()
            self.texture_thumbs.clear()
            self.node_thumbs.clear()
            self.asset_thumb_surfaces.clear()
            self.asset_preview_surfaces.clear()
            self.assets_modal_open = False
            self.asset_picker_state = None
            for tex in self.project.textures:
                self._max_revision_by_tex[tex.id] = tex.revision
                self._request_texture_rebuild(tex, fast_preview_first=False)
            self._sync_recent_nodes_from_project()
            self.set_toast(f"Loaded project from {path}")
        except Exception as exc:
            self.set_toast(f"Failed to load project: {exc}")

    def _finalize_import_project(self, other_project: Project, path: Path) -> None:
        assets_before = len(self.project.assets)
        self.push_undo_snapshot(f"Import {other_project.name}")
        imported = self.project.import_project(other_project)
        assets_added = len(self.project.assets) - assets_before
        for tex in imported:
            self._max_revision_by_tex[tex.id] = tex.revision
            self._request_texture_rebuild(tex, fast_preview_first=False)
        if any(getattr(t, "is_subgraph", False) for t in imported) and self.project.active_texture:
            self._request_texture_rebuild(self.project.active_texture, fast_preview_first=False)
        self._sync_recent_nodes_from_project()
        if imported and assets_added > 0:
            self.set_toast(
                f"Imported {len(imported)} texture graph(s) and {assets_added} asset(s) from {path}"
            )
        elif imported:
            self.set_toast(f"Imported {len(imported)} texture graph(s) from {path}")
        elif assets_added > 0:
            self.set_toast(f"Imported {assets_added} asset(s) from {path}")
        else:
            self.set_toast(f"No new assets to import from {path.name} (already present).")

    def action_import_project(self) -> None:
        self.exit_text_edit_state()
        out_dir = default_projects_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        chosen = self._run_native_file_dialog(
            "open",
            title="Import Texturang Project",
            initialdir=str(out_dir.resolve()),
            filetypes=[("Texturang Project", "*.txproj"), ("JSON Files", "*.json"), ("All Files", "*.*")],
        )
        if not chosen:
            return
        path = Path(chosen)
        if not path.is_file():
            self.set_toast(f"File not found: {path}")
            return
        try:
            other_project = Project.load_from_file(path)
            if not other_project.textures:
                if other_project.assets:
                    n_assets = len(other_project.assets)
                    self.open_confirm_dialog(
                        title="WARNING — ASSET-ONLY PROJECT",
                        message_lines=[
                            f"'{path.name}' contains no texture graphs.",
                            f"It only has {n_assets} embedded asset{'s' if n_assets != 1 else ''}.",
                            "Do you want to import the asset-only project?",
                        ],
                        on_yes=lambda op=other_project, p=path: self._finalize_import_project(op, p),
                        accent=ACCENT_AMBER,
                        yes_label="Yes",
                        no_label="No",
                    )
                else:
                    self.set_toast(f"No texture graphs or assets found in {path.name}")
                return
            self._finalize_import_project(other_project, path)
        except Exception as exc:
            self.set_toast(f"Failed to import project: {exc}")

    def action_export_png(self, export_all: bool = False) -> None:
        self.exit_text_edit_state()
        base_dir = default_exports_dir()
        base_dir.mkdir(parents=True, exist_ok=True)
        if export_all:
            chosen_dir = self._run_native_file_dialog(
                "dir",
                title="Select Folder to Export Project Textures Tree",
                initialdir=str(base_dir.resolve()),
            )
            if not chosen_dir:
                return
            export_root = Path(chosen_dir)
            count = 0
            for tex in self.project.textures:
                raw = self.texture_raw.get(tex.id)
                if raw:
                    rgb_bytes, w, h = raw
                    mode = "RGBA" if len(rgb_bytes) == w * h * 4 else "RGB"
                    img = Image.frombytes(mode, (w, h), rgb_bytes)
                    safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in tex.name)
                    target_dir = export_root / tex.folder if tex.folder else export_root
                    target_dir.mkdir(parents=True, exist_ok=True)
                    out_node = tex.get_output_node()
                    if out_node and out_node.node_type == "TilesetOutput":
                        export_tileset_node(img, target_dir / f"{safe_name}.png", out_node.params, texture_name=tex.name, format_name="PNG")
                    else:
                        img.save(target_dir / f"{safe_name}.png")
                    count += 1
            self.set_toast(f"Exported {count} textures to {export_root}")
        else:
            tex = self.project.active_texture
            if not tex:
                return
            raw = self.texture_raw.get(tex.id)
            if not raw:
                self.set_toast("Texture is still building, please wait a moment.")
                return
            rgb_bytes, w, h = raw
            safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in tex.name)
            default_dir = base_dir / tex.folder if tex.folder else base_dir
            default_dir.mkdir(parents=True, exist_ok=True)
            chosen_file = self._run_native_file_dialog(
                "save",
                title=f"Export Texture '{tex.name}' as PNG",
                initialdir=str(default_dir.resolve()),
                initialfile=f"{safe_name}.png",
                defaultextension=".png",
                filetypes=[("PNG Image", "*.png"), ("All Files", "*.*")],
            )
            if not chosen_file:
                return
            out_path = Path(chosen_file)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            mode = "RGBA" if len(rgb_bytes) == w * h * 4 else "RGB"
            img = Image.frombytes(mode, (w, h), rgb_bytes)
            out_node = tex.get_output_node()
            if out_node and out_node.node_type == "TilesetOutput":
                saved = export_tileset_node(img, out_path, out_node.params, texture_name=tex.name, format_name="PNG")
                if len(saved) > 1:
                    self.set_toast(f"Exported {len(saved)} tiles to {out_path.parent}")
                else:
                    self.set_toast(f"Exported {saved[0]}")
            else:
                img.save(out_path)
                self.set_toast(f"Exported {out_path} ({w}x{h} PNG)")

    def action_add_new_texture(self) -> None:
        self.push_undo_snapshot("Add Texture")
        idx = len(self.project.textures) + 1
        target_folder = self.project.selected_folder
        g = TextureGraph(
            id=f"tex_{int(time.time() * 1000) % 100000}",
            name=f"New Texture {idx}",
            width=512,
            height=512,
            folder=target_folder,
        )
        n_fbm = create_node("FBMNoise", 80, 75, "Base Noise", frequency=4, octaves=5, seed=random.randint(1, 999))
        n_ramp = create_node("ColorRamp", 310, 75, "Colorize")
        n_out = create_node("Output", 540, 75, "Final Output")
        g.add_node(n_fbm)
        g.add_node(n_ramp)
        g.add_node(n_out)
        g.connect(n_fbm.id, "out", n_ramp.id, "in")
        g.connect(n_ramp.id, "out", n_out.id, "in")
        g.selected_node_id = n_fbm.id
        self.project.add_texture(g)
        self._max_revision_by_tex[g.id] = g.revision
        self._expand_folder_and_ancestors(target_folder)
        self.tree_focus_kind = "texture"
        self._request_texture_rebuild(g, fast_preview_first=False)
        loc = f"/{target_folder}" if target_folder else "Project Root"
        self.set_toast(f"Added '{g.name}' in {loc}")

    def action_add_new_subgraph(self) -> TextureGraph:
        self.push_undo_snapshot("Add Subgraph")
        sub_idx = sum(1 for t in self.project.textures if getattr(t, "is_subgraph", False)) + 1
        target_folder = self.project.selected_folder
        g = TextureGraph(
            id=f"sub_{int(time.time() * 1000) % 100000}_{random.randint(10, 99)}",
            name=f"Subgraph {sub_idx}",
            width=512,
            height=512,
            folder=target_folder,
            is_subgraph=True,
        )
        n_in = create_node("SubGraphInput", 90, 80, "SubGraph Input")
        n_out = create_node("SubGraphOutput", 460, 80, "SubGraph Output")
        g.add_node(n_in)
        g.add_node(n_out)
        g.connect(n_in.id, "color", n_out.id, "color")
        g.connect(n_in.id, "mask", n_out.id, "mask")
        g.selected_node_id = n_in.id
        self.project.add_texture(g)
        self._max_revision_by_tex[g.id] = g.revision
        self._expand_folder_and_ancestors(target_folder)
        self.tree_focus_kind = "texture"
        self._request_texture_rebuild(g, fast_preview_first=False)
        loc = f"/{target_folder}" if target_folder else "Project Root"
        self.set_toast(f"Added subgraph '{g.name}' in {loc}")
        return g

    def action_add_new_folder(self) -> None:
        self.push_undo_snapshot("Add Folder")
        parent = self.project.selected_folder
        new_folder = self.project.add_folder(parent, "new_folder")
        self._expand_folder_and_ancestors(new_folder)
        self.tree_focus_kind = "folder"
        leaf_name = new_folder.split("/")[-1]
        self.text_edit = ("folder_name", new_folder, leaf_name)
        self.set_toast(f"Created folder '/{new_folder}'")

    def action_clone_texture(self, tex_id: Optional[str] = None) -> Optional[TextureGraph]:
        tex = (
            next((t for t in self.project.textures if t.id == tex_id), None)
            if tex_id is not None
            else self.project.active_texture
        )
        if not tex:
            return None
        self.push_undo_snapshot(f"Duplicate {tex.name}")
        cloned = tex.clone()
        self.project.add_texture(cloned)
        self._max_revision_by_tex[cloned.id] = cloned.revision
        self._expand_folder_and_ancestors(cloned.folder)
        self.tree_focus_kind = "texture"
        self._request_texture_rebuild(cloned, fast_preview_first=False)
        self.set_toast(f"Duplicated '{tex.name}' -> '{cloned.name}'")
        return cloned

    def action_make_subgraph_from_texture(
        self, tex_id: Optional[str] = None
    ) -> Optional[TextureGraph]:
        tex = (
            next((t for t in self.project.textures if t.id == tex_id), None)
            if tex_id is not None
            else self.project.active_texture
        )
        if not tex or getattr(tex, "is_subgraph", False):
            return None
        self.push_undo_snapshot(f"Make Sub-Graph From {tex.name}")
        sub = tex.clone_as_subgraph()
        self.project.add_texture(sub)
        self._max_revision_by_tex[sub.id] = sub.revision
        self._expand_folder_and_ancestors(sub.folder)
        self.tree_focus_kind = "texture"
        self._request_texture_rebuild(sub, fast_preview_first=False)
        self.set_toast(f"Created sub-graph '{sub.name}' from '{tex.name}'")
        return sub

    def action_delete_texture_by_id(self, tex_id: str) -> bool:
        tex = next((t for t in self.project.textures if t.id == tex_id), None)
        if not tex:
            return False
        if len(self.project.textures) <= 1:
            self.set_toast("Cannot delete the last texture in the project.")
            return False
        name = tex.name
        snap = self.capture_project_snapshot()
        if self.project.remove_texture(tex.id):
            self.push_undo_snapshot(f"Delete {name}", snap)
            if self.project.active_texture:
                self.project.selected_folder = self.project.active_texture.folder
            self.set_toast(f"Deleted '{name}'.")
            return True
        return False

    def action_delete_selected_tree_item(self) -> None:
        if self.tree_focus_kind == "root":
            self.set_toast("Cannot delete Project Root.")
            return

        if self.tree_focus_kind == "folder" and self.project.selected_folder:
            folder_to_del = self.project.selected_folder
            snap = self.capture_project_snapshot()
            if self.project.delete_folder(folder_to_del):
                self.push_undo_snapshot(f"Delete Folder {folder_to_del}", snap)
                self.collapsed_folders.discard(folder_to_del)
                self.tree_focus_kind = "folder" if self.project.selected_folder else "root"
                self.set_toast(f"Deleted folder '/{folder_to_del}' (textures moved to parent).")
            return

        if self.tree_focus_kind == "texture":
            tex = self.project.active_texture
            if not tex:
                return
            self.action_delete_texture_by_id(tex.id)

    @property
    def rect_palettes_modal(self) -> pygame.Rect:
        mw, mh = 780, 540
        return pygame.Rect((self.win_w - mw) // 2, (self.win_h - mh) // 2, mw, mh)

    @property
    def rect_assets_modal(self) -> pygame.Rect:
        mw = min(880, max(760, self.win_w - 60))
        mh = min(580, max(480, self.win_h - 60))
        return pygame.Rect((self.win_w - mw) // 2, (self.win_h - mh) // 2, mw, mh)

    @property
    def rect_asset_picker_modal(self) -> pygame.Rect:
        mw = min(660, max(540, self.win_w - 120))
        mh = min(500, max(400, self.win_h - 100))
        return pygame.Rect((self.win_w - mw) // 2, (self.win_h - mh) // 2, mw, mh)

    @property
    def rect_custom_size_modal(self) -> pygame.Rect:
        mw, mh = 420, 275
        return pygame.Rect((self.win_w - mw) // 2, (self.win_h - mh) // 2, mw, mh)

    @property
    def rect_render_jobs_modal(self) -> pygame.Rect:
        mw = min(940, max(780, self.win_w - 40))
        mh = min(700, max(560, self.win_h - 40))
        return pygame.Rect((self.win_w - mw) // 2, (self.win_h - mh) // 2, mw, mh)

    @property
    def rect_render_progress_dialog(self) -> pygame.Rect:
        dw, dh = 520, 220
        return pygame.Rect((self.win_w - dw) // 2, (self.win_h - dh) // 2, dw, dh)

    @property
    def rect_confirm_dialog(self) -> pygame.Rect:
        dw, dh = 480, 210
        return pygame.Rect((self.win_w - dw) // 2, (self.win_h - dh) // 2, dw, dh)

    def open_confirm_dialog(
        self,
        title: str,
        message_lines: List[str],
        on_yes: Callable[[], None],
        on_no: Optional[Callable[[], None]] = None,
        *,
        accent: RGB = ACCENT_AMBER,
        yes_label: str = "Yes",
        no_label: str = "No",
    ) -> None:
        self.confirm_dialog_state = {
            "title": str(title),
            "message_lines": list(message_lines),
            "on_yes": on_yes,
            "on_no": on_no,
            "accent": accent,
            "yes_label": str(yes_label),
            "no_label": str(no_label),
        }

    def close_confirm_dialog(self, confirmed: bool = False) -> None:
        state = self.confirm_dialog_state
        self.confirm_dialog_state = None
        if not state:
            return
        cb = state.get("on_yes") if confirmed else state.get("on_no")
        if callable(cb):
            cb()

    def action_open_assets_modal(self) -> None:
        self.assets_modal_open = not self.assets_modal_open
        if self.assets_modal_open:
            self.palettes_modal_open = False
            self.render_jobs_modal_open = False
            self.custom_size_modal_open = False
            self.asset_picker_state = None
            self.file_menu_open = False
            if self.project.assets and not any(
                a.id == self.project.active_asset_id for a in self.project.assets
            ):
                self.project.active_asset_id = self.project.assets[0].id

    def action_open_palettes_modal(self) -> None:
        self.palettes_modal_open = not self.palettes_modal_open
        if self.palettes_modal_open:
            self.assets_modal_open = False
            self.render_jobs_modal_open = False
            self.custom_size_modal_open = False
            self.asset_picker_state = None
            self.file_menu_open = False

    def _rebuild_textures_using_asset(self, asset_id: str) -> None:
        for tex in self.project.get_textures_referencing_asset(asset_id):
            next_rev = max(tex.revision, self._max_revision_by_tex.get(tex.id, 1)) + 1
            tex.revision = next_rev
            self._max_revision_by_tex[tex.id] = next_rev
            self._request_texture_rebuild(tex, fast_preview_first=False)

    def _invalidate_asset_caches(self, asset_id: str) -> None:
        for k in [key for key in self.asset_thumb_surfaces if key[0] == asset_id]:
            self.asset_thumb_surfaces.pop(k, None)
        for k in [key for key in self.asset_preview_surfaces if key[0] == asset_id]:
            self.asset_preview_surfaces.pop(k, None)

    @staticmethod
    def _format_byte_size(num_bytes: int) -> str:
        val = max(0, int(num_bytes))
        if val < 1024:
            return f"{val} B"
        if val < 1024 * 1024:
            return f"{val / 1024.0:.1f} KB"
        return f"{val / (1024.0 * 1024.0):.2f} MB"

    @staticmethod
    def _asset_filetypes_for_kind(kind_hint: Optional[str] = None) -> List[Tuple[str, str]]:
        if kind_hint == "image":
            return [
                ("Image Files", "*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tga;*.tif;*.tiff;*.gif"),
                ("All Files", "*.*"),
            ]
        if kind_hint == "font":
            return [
                ("Font Files", "*.ttf;*.otf;*.ttc;*.fon"),
                ("All Files", "*.*"),
            ]
        if kind_hint == "text":
            return [
                ("Text & Shader Files", "*.glsl;*.frag;*.vert;*.fs;*.vs;*.shader;*.txt;*.json;*.md"),
                ("All Files", "*.*"),
            ]
        if kind_hint == "binary":
            return [
                ("ONNX & Binary Files", "*.onnx;*.bin;*.dat"),
                ("All Files", "*.*"),
            ]
        return [
            (
                "All Supported Assets",
                "*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tga;*.tif;*.tiff;*.gif;*.ttf;*.otf;*.ttc;*.fon;*.glsl;*.frag;*.vert;*.fs;*.vs;*.shader;*.txt;*.json;*.onnx;*.bin",
            ),
            ("Images", "*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tga;*.tif;*.tiff;*.gif"),
            ("Fonts", "*.ttf;*.otf;*.ttc;*.fon"),
            ("Text / Shaders", "*.glsl;*.frag;*.vert;*.fs;*.vs;*.shader;*.txt;*.json;*.md"),
            ("Binary / ONNX", "*.onnx;*.bin;*.dat"),
            ("All Files", "*.*"),
        ]

    def action_import_asset(
        self,
        path: Optional[Union[str, Path]] = None,
        kind_hint: Optional[str] = None,
    ) -> Optional[ProjectAsset]:
        if path is None:
            chosen = self._run_native_file_dialog(
                "open",
                title="Import Project Asset",
                filetypes=self._asset_filetypes_for_kind(kind_hint),
            )
            if not chosen:
                return None
            p = Path(chosen)
        else:
            p = Path(path)
        if not p.is_file():
            self.set_toast_error(f"Asset file not found: {p}")
            return None
        try:
            snap = self.capture_project_snapshot()
            asset = ProjectAsset.from_file(p, kind=kind_hint if kind_hint in ASSET_KINDS else None)
            self.project.add_asset(asset)
            self.push_undo_snapshot(f"Import Asset {asset.name}", snap)
            if self.assets_filter_kind != "all" and self.assets_filter_kind != asset.kind:
                self.assets_filter_kind = "all"
            self.set_toast(
                f"Imported {asset.kind} asset '{asset.name}' ({self._format_byte_size(asset.size_bytes)})"
            )
            return asset
        except Exception as exc:
            self.set_toast_error(f"Failed to import asset: {exc}")
            return None

    def action_replace_asset(
        self,
        asset_id: Optional[str] = None,
        path: Optional[Union[str, Path]] = None,
    ) -> bool:
        target = (
            self.project.get_asset(asset_id)
            if asset_id
            else self.project.active_asset
        )
        if target is None:
            return False
        if path is None:
            chosen = self._run_native_file_dialog(
                "open",
                title=f"Replace Asset '{target.name}'",
                filetypes=self._asset_filetypes_for_kind(target.kind),
            )
            if not chosen:
                return False
            p = Path(chosen)
        else:
            p = Path(path)
        if not p.is_file():
            self.set_toast_error(f"File not found: {p}")
            return False
        try:
            raw = p.read_bytes()
            snap = self.capture_project_snapshot()
            target.set_bytes(raw)
            target.filename = p.name
            target.mime_type = ProjectAsset.from_bytes(raw, p.name, kind=target.kind).mime_type
            self.push_undo_snapshot(f"Replace Asset {target.name}", snap)
            self._invalidate_asset_caches(target.id)
            self._rebuild_textures_using_asset(target.id)
            self.set_toast(
                f"Replaced asset '{target.name}' ({self._format_byte_size(target.size_bytes)})"
            )
            return True
        except Exception as exc:
            self.set_toast_error(f"Failed to replace asset: {exc}")
            return False

    def action_export_asset(
        self,
        asset_id: Optional[str] = None,
        path: Optional[Union[str, Path]] = None,
    ) -> bool:
        target = (
            self.project.get_asset(asset_id)
            if asset_id
            else self.project.active_asset
        )
        if target is None:
            return False
        if path is None:
            default_name = target.filename or target.name
            chosen = self._run_native_file_dialog(
                "save",
                title=f"Export Asset '{target.name}'",
                initialfile=default_name,
                filetypes=[("All Files", "*.*")],
            )
            if not chosen:
                return False
            p = Path(chosen)
        else:
            p = Path(path)
        try:
            target.export_to_file(p)
            self.set_toast(f"Exported asset '{target.name}' to {p}")
            return True
        except Exception as exc:
            self.set_toast_error(f"Failed to export asset: {exc}")
            return False

    def action_delete_asset(self, asset_id: Optional[str] = None) -> bool:
        target = (
            self.project.get_asset(asset_id)
            if asset_id
            else self.project.active_asset
        )
        if target is None:
            return False
        tid = target.id
        tname = target.name
        affected = self.project.get_textures_referencing_asset(tid)
        snap = self.capture_project_snapshot()
        if not self.project.remove_asset(tid):
            return False
        self.push_undo_snapshot(f"Delete Asset {tname}", snap)
        self._invalidate_asset_caches(tid)
        for tex in affected:
            next_rev = max(tex.revision, self._max_revision_by_tex.get(tex.id, 1)) + 1
            tex.revision = next_rev
            self._max_revision_by_tex[tex.id] = next_rev
            self._request_texture_rebuild(tex, fast_preview_first=False)
        self.set_toast(f"Deleted asset '{tname}'.")
        return True

    def action_set_asset_kind(self, asset_id: str, new_kind: str) -> bool:
        target = self.project.get_asset(asset_id)
        if target is None or new_kind not in ASSET_KINDS or target.kind == new_kind:
            return False
        snap = self.capture_project_snapshot()
        target.kind = new_kind
        self.push_undo_snapshot(f"Set Asset Type ({new_kind})", snap)
        self._invalidate_asset_caches(target.id)
        return True

    def action_open_asset_picker(
        self,
        node: Node,
        param_name: str,
        param_label: str,
        expected_kind: str,
        dialog_title: str,
        dialog_types: List[Tuple[str, str]],
    ) -> None:
        self.exit_text_edit_state()
        self.palettes_modal_open = False
        self.assets_modal_open = False
        self.render_jobs_modal_open = False
        self.custom_size_modal_open = False
        self.file_menu_open = False

        cur_val = str(node.params.get(param_name, "") or "")
        preselected = parse_asset_url(cur_val)
        if preselected and self.project.get_asset(preselected) is None:
            preselected = None
        if preselected is None:
            matching = self.project.get_assets_by_kind(expected_kind)
            if matching:
                preselected = matching[0].id
            elif self.project.assets:
                preselected = self.project.assets[0].id

        self.asset_picker_state = {
            "node_id": node.id,
            "param_name": param_name,
            "param_label": param_label,
            "expected_kind": expected_kind,
            "show_all_kinds": False,
            "selected_asset_id": preselected,
            "dialog_title": dialog_title,
            "dialog_types": dialog_types,
            "scroll": 0,
            "max_scroll": 0,
        }
        self._last_asset_picker_click = None

    def _get_asset_picker_target_node(self) -> Optional[Node]:
        state = self.asset_picker_state
        tex = self.project.active_texture
        if not state or tex is None:
            return None
        return tex.nodes.get(str(state.get("node_id", "")))

    def action_apply_asset_picker_selection(self, asset_id: Optional[str] = None) -> bool:
        state = self.asset_picker_state
        if not state:
            return False
        chosen_id = asset_id or state.get("selected_asset_id")
        if not chosen_id:
            self.set_toast_error("Select an embedded asset first.")
            return False
        asset = self.project.get_asset(str(chosen_id))
        if asset is None:
            self.set_toast_error("Selected asset no longer exists.")
            return False
        nd = self._get_asset_picker_target_node()
        if nd is None:
            self.asset_picker_state = None
            return False
        pname = str(state["param_name"])
        plbl = str(state["param_label"])
        url = make_asset_url(asset.id)
        self.push_undo_snapshot(f"Set {plbl}")
        nd.params[pname] = url
        self.asset_picker_state = None
        self.poll_watched_files(trigger_rebuild=False)
        self.trigger_active_rebuild(fast_preview_first=False)
        self.set_toast(f"Assigned asset '{asset.name}' ({url})")
        return True

    def action_apply_asset_picker_external_file(self) -> Optional[str]:
        state = self.asset_picker_state
        if not state:
            return None
        nd = self._get_asset_picker_target_node()
        pname = str(state["param_name"])
        plbl = str(state["param_label"])
        dialog_title = str(state["dialog_title"])
        dialog_types = list(state["dialog_types"])
        self.asset_picker_state = None
        chosen = self._run_native_file_dialog(
            "open",
            title=dialog_title,
            filetypes=dialog_types,
        )
        if chosen and nd is not None:
            self.push_undo_snapshot(f"Set {plbl}")
            nd.params[pname] = chosen
            self.poll_watched_files(trigger_rebuild=False)
            self.trigger_active_rebuild(fast_preview_first=False)
            return chosen
        return None

    def _get_asset_thumb_surface(
        self, asset: ProjectAsset, size: int = 34
    ) -> Optional[pygame.Surface]:
        if asset.kind != "image" or not asset.content_b64:
            return None
        digest = hashlib.sha1(asset.content_b64.encode("ascii", errors="ignore")).hexdigest()[:16]
        key = (asset.id, f"{digest}:{size}")
        cached = self.asset_thumb_surfaces.get(key)
        if cached is not None:
            return cached
        try:
            raw_bytes = asset.get_bytes()
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                rgba = img.convert("RGBA")
                rgba.thumbnail((size, size), Image.Resampling.BILINEAR)
                surf = pygame.image.frombytes(rgba.tobytes(), rgba.size, "RGBA")
                if len(self.asset_thumb_surfaces) > 128:
                    self.asset_thumb_surfaces.clear()
                self.asset_thumb_surfaces[key] = surf
                return surf
        except Exception:
            return None

    def _get_asset_preview_surface(
        self, asset: ProjectAsset, max_w: int, max_h: int
    ) -> Tuple[Optional[pygame.Surface], str]:
        if not asset.content_b64:
            return None, "Empty asset"
        digest = hashlib.sha1(asset.content_b64.encode("ascii", errors="ignore")).hexdigest()[:16]
        key = (asset.id, f"{digest}:{asset.kind}:{max_w}x{max_h}")
        cached = self.asset_preview_surfaces.get(key)
        if cached is not None:
            return cached

        surf: Optional[pygame.Surface] = None
        info = ""
        if asset.kind == "image":
            try:
                raw_bytes = asset.get_bytes()
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    img.load()
                    orig_w, orig_h = img.size
                    orig_mode = img.mode
                    rgba = img.convert("RGBA")
                    scale = min(max_w / max(1, orig_w), max_h / max(1, orig_h), 1.0)
                    nw = max(1, int(round(orig_w * scale)))
                    nh = max(1, int(round(orig_h * scale)))
                    resized = rgba.resize((nw, nh), Image.Resampling.BILINEAR)
                    surf = pygame.image.frombytes(resized.tobytes(), (nw, nh), "RGBA")
                    info = f"{orig_w} × {orig_h} px  •  {orig_mode}"
            except Exception as exc:
                info = f"Invalid image ({exc})"
        elif asset.kind == "font":
            try:
                raw_bytes = asset.get_bytes()
                pw = max(160, max_w)
                ph = max(90, max_h)
                canvas = Image.new("RGBA", (pw, ph), (18, 21, 30, 255))
                draw = ImageDraw.Draw(canvas)
                f_lg = ImageFont.truetype(io.BytesIO(raw_bytes), size=30)
                f_md = ImageFont.truetype(io.BytesIO(raw_bytes), size=18)
                f_sm = ImageFont.truetype(io.BytesIO(raw_bytes), size=14)
                draw.text((12, 10), "AaBbCcDdEe 0123456789", font=f_lg, fill=(235, 240, 250, 255))
                draw.text((12, 52), "The quick brown fox jumps over the lazy dog.", font=f_md, fill=(180, 200, 232, 255))
                draw.text((12, 82), "TEXTURANG PROCEDURAL STUDIO  !@#$%&*()", font=f_sm, fill=(135, 155, 185, 255))
                surf = pygame.image.frombytes(canvas.tobytes(), (pw, ph), "RGBA")
                font_name = " ".join(x for x in f_lg.getname() if x)
                info = font_name or "TrueType / OpenType Font"
            except Exception as exc:
                info = f"Font preview unavailable ({exc})"

        if len(self.asset_preview_surfaces) > 64:
            self.asset_preview_surfaces.clear()
        self.asset_preview_surfaces[key] = (surf, info)
        return surf, info

    def action_open_render_jobs_modal(self) -> None:
        self.render_jobs_modal_open = not self.render_jobs_modal_open
        if self.render_jobs_modal_open:
            self.palettes_modal_open = False
            self.assets_modal_open = False
            self.custom_size_modal_open = False
            self.asset_picker_state = None
            self.render_job_edit_field = None
            sub_ids = {t.id for t in self.project.textures if getattr(t, "is_subgraph", False)}
            for j in self.project.render_jobs:
                j.texture_ids = [tid for tid in j.texture_ids if tid not in sub_ids]
            if not self.project.render_jobs:
                all_tex_ids = [
                    t.id for t in self.project.textures if not getattr(t, "is_subgraph", False)
                ]
                init_job = ProjectRenderJob(
                    name="Default Render Job",
                    texture_ids=all_tex_ids,
                    output_format="PNG",
                    start_time=0.0,
                    end_time=0.0,
                    fps=self.project.fps,
                    enabled=True,
                )
                self.project.add_render_job(init_job)
                self.selected_render_job_id = init_job.id
            elif not any(j.id == self.selected_render_job_id for j in self.project.render_jobs):
                self.selected_render_job_id = self.project.render_jobs[0].id

    def action_add_render_job(self) -> ProjectRenderJob:
        all_tex_ids = [
            t.id for t in self.project.textures if not getattr(t, "is_subgraph", False)
        ]
        idx = len(self.project.render_jobs) + 1
        job = ProjectRenderJob(
            name=f"Render Job {idx}",
            texture_ids=all_tex_ids,
            output_format="PNG",
            start_time=0.0,
            end_time=0.0,
            fps=self.project.fps,
            enabled=True,
        )
        self.project.add_render_job(job)
        self.selected_render_job_id = job.id
        self.set_toast(f"Added '{job.name}'")
        return job

    def action_duplicate_render_job(self, job_id: str) -> Optional[ProjectRenderJob]:
        job = self.project.get_render_job(job_id)
        if not job:
            return None
        data = job.to_dict()
        data["id"] = uuid.uuid4().hex[:8]
        data["name"] = f"{job.name} (Copy)"
        dup = ProjectRenderJob.from_dict(data)
        self.project.add_render_job(dup)
        self.selected_render_job_id = dup.id
        self.set_toast(f"Duplicated to '{dup.name}'")
        return dup

    def action_remove_render_job(self, job_id: str) -> bool:
        if not self.project.remove_render_job(job_id):
            return False
        if self.selected_render_job_id == job_id:
            self.selected_render_job_id = (
                self.project.render_jobs[0].id if self.project.render_jobs else None
            )
        self.set_toast("Removed render job.")
        return True

    def _commit_render_job_field_edit(self) -> None:
        if not self.render_job_edit_field or not self.selected_render_job_id:
            self.render_job_edit_field = None
            return
        job = self.project.get_render_job(self.selected_render_job_id)
        if not job:
            self.render_job_edit_field = None
            return
        cleaned = self.render_job_edit_str.strip()
        if self.render_job_edit_field == "name":
            if cleaned:
                job.name = cleaned
        elif self.render_job_edit_field == "start_time":
            try:
                job.start_time = max(0.0, float(cleaned))
            except ValueError:
                pass
        elif self.render_job_edit_field == "end_time":
            try:
                job.end_time = max(0.0, float(cleaned))
            except ValueError:
                pass
        elif self.render_job_edit_field == "fps":
            try:
                job.fps = max(1, min(240, int(cleaned)))
            except ValueError:
                pass
        elif self.render_job_edit_field == "override_width":
            try:
                v = int(cleaned)
                job.override_width = max(1, min(8192, v)) if v > 0 else None
            except ValueError:
                if not cleaned or cleaned.lower() in ("none", "auto", "0"):
                    job.override_width = None
        elif self.render_job_edit_field == "override_height":
            try:
                v = int(cleaned)
                job.override_height = max(1, min(8192, v)) if v > 0 else None
            except ValueError:
                if not cleaned or cleaned.lower() in ("none", "auto", "0"):
                    job.override_height = None
        elif self.render_job_edit_field == "output_dir":
            if cleaned:
                job.output_dir = cleaned
            else:
                job.output_dir = None
        self.render_job_edit_field = None

    def action_run_all_enabled_render_jobs(self) -> int:
        enabled_jobs = [j for j in self.project.render_jobs if j.enabled]
        return self.action_run_render_jobs(enabled_jobs)

    def action_run_render_jobs(
        self, jobs_to_run: List[ProjectRenderJob], background: bool = True
    ) -> int:
        if not jobs_to_run:
            self.set_toast("No render jobs to run.")
            return 0

        if self.render_progress_running:
            self.render_progress_dialog_open = True
            self.set_toast("A render job is already running in background.")
            return 0

        total_frames = 0
        for job in jobs_to_run:
            targets = job.get_target_textures(self.project)
            valid_targets = [t for t in targets if not getattr(t, "is_subgraph", False)]
            total_frames += len(valid_targets) * job.num_frames

        if total_frames == 0:
            self.set_toast("Selected job(s) contain no valid textures to render.")
            return 0

        self.render_progress_dialog_open = True
        self.render_progress_running = True
        self.render_progress_total = total_frames
        self.render_progress_done = 0
        self.render_progress_current_desc = "Starting render..."
        self.render_progress_errors = []
        self.render_progress_cancel_requested = False
        self.render_progress_start_time = time.time()
        self.render_progress_elapsed = 0.0

        def _execute_jobs() -> int:
            start_wall = time.time()
            total_frames_saved = 0
            errors = []

            # Snapshot project data for thread safety
            proj_name = self.project.name
            base_output_dir = self.output_dir
            palettes_data = [p.to_dict() for p in self.project.palettes]
            subgraphs_data = [s.to_dict() for s in self._get_project_subgraphs()]
            assets_by_id = {a.id: a.to_dict() for a in self.project.assets}

            for job in jobs_to_run:
                if self.render_progress_cancel_requested:
                    break
                targets = job.get_target_textures(self.project)
                if not targets:
                    continue

                times = job.get_frame_times()
                is_seq = job.num_frames > 1
                fmt_upper = job.output_format.upper()
                pillow_fmt = "JPEG" if fmt_upper in ("JPEG", "JPG") else fmt_upper

                for tex in targets:
                    if self.render_progress_cancel_requested:
                        break
                    if getattr(tex, "is_subgraph", False):
                        continue

                    for f_idx, t in enumerate(times):
                        if self.render_progress_cancel_requested:
                            break

                        time_str = f" @ t={t:.2f}s" if is_seq else ""
                        self.render_progress_current_desc = f"{tex.name}{time_str} ({job.name})"

                        try:
                            gdict = tex.to_dict()
                            gdict["time"] = t
                            gdict["fps"] = job.fps
                            gdict["palettes"] = palettes_data
                            gdict["subgraphs"] = subgraphs_data
                            if assets_by_id:
                                ref_ids = collect_referenced_asset_ids([gdict] + subgraphs_data)
                                if ref_ids:
                                    gdict["assets"] = [
                                        assets_by_id[aid] for aid in ref_ids if aid in assets_by_id
                                    ]

                            eff_w = job.override_width
                            eff_h = job.override_height
                            rgb_bytes, w, h, _, _ = evaluate_graph(
                                gdict,
                                override_width=eff_w,
                                override_height=eff_h,
                            )
                            mode = "RGBA" if len(rgb_bytes) == w * h * 4 else "RGB"
                            img = Image.frombytes(mode, (w, h), rgb_bytes)

                            frame_arg = f_idx if is_seq else None
                            out_path = job.compute_output_path(
                                proj_name, tex, frame_arg, base_dir=base_output_dir
                            )
                            out_path.parent.mkdir(parents=True, exist_ok=True)

                            out_node = tex.get_output_node()
                            if out_node and out_node.node_type == "TilesetOutput":
                                saved = export_tileset_node(
                                    img,
                                    out_path,
                                    out_node.params,
                                    texture_name=tex.name,
                                    format_name=pillow_fmt,
                                )
                                total_frames_saved += len(saved)
                            else:
                                if pillow_fmt in ("JPEG", "BMP") and img.mode in ("RGBA", "LA"):
                                    img = img.convert("RGB")
                                img.save(out_path, format=pillow_fmt)
                                total_frames_saved += 1
                        except Exception as e:
                            errors.append(f"{tex.name} (frame {f_idx}): {e}")

                        self.render_progress_done += 1
                        self.render_progress_elapsed = time.time() - start_wall

            elapsed = time.time() - start_wall
            self.render_progress_elapsed = elapsed
            self.render_progress_errors = errors
            self.render_progress_running = False

            if self.render_progress_cancel_requested:
                self.render_jobs_status = f"Cancelled after {self.render_progress_done} frame(s)."
                self.set_toast(f"Render cancelled ({self.render_progress_done}/{total_frames} frames).")
            elif errors:
                self.render_jobs_status = f"Saved {total_frames_saved} frame(s) with {len(errors)} error(s)."
                self.set_toast(f"Render completed with errors: {errors[0]}")
            else:
                self.render_jobs_status = (
                    f"Successfully exported {total_frames_saved} frame(s) in {elapsed:.2f}s."
                )
                self.set_toast(f"Rendered {total_frames_saved} frame(s) in {elapsed:.2f}s to exports/")
            return total_frames_saved

        if background:
            self.render_progress_thread = threading.Thread(target=_execute_jobs, daemon=True)
            self.render_progress_thread.start()
            return total_frames
        else:
            return _execute_jobs()

    def open_custom_size_modal(self) -> None:
        tex = self.project.active_texture
        self.custom_size_w_str = str(tex.width if tex else 512)
        self.custom_size_h_str = str(tex.height if tex else 512)
        self.custom_size_active_field = "width"
        self.palettes_modal_open = False
        self.custom_size_modal_open = True

    def apply_custom_size(self) -> bool:
        tex = self.project.active_texture
        if not tex:
            self.custom_size_modal_open = False
            return False
        try:
            new_w = int(self.custom_size_w_str.strip() or "0")
            new_h = int(self.custom_size_h_str.strip() or "0")
        except ValueError:
            self.set_toast("Width and Height must be valid integers (16 to 4096).")
            return False

        if new_w < 16 or new_h < 16 or new_w > 4096 or new_h > 4096:
            self.set_toast("Custom size must be between 16×16 and 4096×4096.")
            return False

        if tex.width != new_w or tex.height != new_h:
            self.push_undo_snapshot(f"Resolution {new_w}x{new_h}")
            tex.width = new_w
            tex.height = new_h
            self.trigger_active_rebuild(fast_preview_first=True)
            self.set_toast(f"Set texture resolution to {new_w}×{new_h}")
        self.custom_size_modal_open = False
        return True

    def action_add_palette(self) -> None:
        self.push_undo_snapshot("Add Palette")
        idx = len(self.project.palettes) + 1
        pal = ProjectPalette(
            id=f"pal_{int(time.time() * 1000) % 100000}",
            name=f"Palette {idx}",
            colors=[
                PaletteColor("Shadow", (34, 36, 48)),
                PaletteColor("Midtone", (96, 108, 148)),
                PaletteColor("Highlight", (210, 220, 240)),
            ],
        )
        self.project.add_palette(pal)
        self.selected_palette_color_idx = 0
        self.text_edit = ("palette_name", pal.id, pal.name)
        self.set_toast(f"Created palette '{pal.name}'")

    def action_duplicate_palette(self) -> None:
        pal = self.project.active_palette
        if not pal:
            return
        self.push_undo_snapshot(f"Duplicate Palette {pal.name}")
        cloned = pal.clone()
        self.project.add_palette(cloned)
        self.selected_palette_color_idx = 0
        self.set_toast(f"Duplicated palette '{pal.name}' -> '{cloned.name}'")

    def action_delete_palette(self) -> None:
        pal = self.project.active_palette
        if not pal:
            return
        name = pal.name
        snap = self.capture_project_snapshot()
        if self.project.remove_palette(pal.id):
            self.push_undo_snapshot(f"Delete Palette {name}", snap)
            self.selected_palette_color_idx = 0
            self.set_toast(f"Deleted palette '{name}'.")

    def action_import_palette_json(self, path_override: Optional[str | Path] = None) -> Optional[ProjectPalette]:
        self.exit_text_edit_state()
        ref_dir = Path("ref")
        init_dir = ref_dir if ref_dir.is_dir() else Path(".")
        chosen = (
            str(path_override)
            if path_override is not None
            else self._run_native_file_dialog(
                "open",
                title="Import Palette JSON (ref/palette_*.json format)",
                initialdir=str(init_dir.resolve()),
                filetypes=[("Palette JSON", "*.json"), ("All Files", "*.*")],
            )
        )
        if not chosen:
            return None
        path = Path(chosen)
        if not path.is_file():
            self.set_toast(f"File not found: {path}")
            return None
        try:
            imported = ProjectPalette.import_from_ref_file(path)
            self.push_undo_snapshot(f"Import Palette {imported.name}")
            self.project.add_palette(imported)
            self.selected_palette_color_idx = 0
            self.set_toast(f"Imported palette '{imported.name}' ({len(imported.colors)} colors) from {path.name}")
            return imported
        except Exception as exc:
            self.set_toast(f"Failed to import palette JSON: {exc}")
            return None

    def action_export_palette_json(self, path_override: Optional[str | Path] = None) -> Optional[Path]:
        self.exit_text_edit_state()
        pal = self.project.active_palette
        if not pal:
            self.set_toast("No active palette to export.")
            return None
        ref_dir = Path("ref")
        init_dir = ref_dir if ref_dir.is_dir() else Path("palettes")
        init_dir.mkdir(parents=True, exist_ok=True)
        slug = "".join(c.lower() if c.isalnum() else "_" for c in pal.name).strip("_") or "custom"
        while "__" in slug:
            slug = slug.replace("__", "_")
        default_file = slug if slug.startswith("palette_") else f"palette_{slug}.json"
        if not default_file.endswith(".json"):
            default_file += ".json"

        chosen = (
            str(path_override)
            if path_override is not None
            else self._run_native_file_dialog(
                "save",
                title=f"Export Palette '{pal.name}' as JSON",
                initialdir=str(init_dir.resolve()),
                initialfile=default_file,
                defaultextension=".json",
                filetypes=[("Palette JSON", "*.json"), ("All Files", "*.*")],
            )
        )
        if not chosen:
            return None
        out_path = Path(chosen)
        try:
            pal.export_to_ref_file(out_path)
            self.set_toast(f"Exported palette '{pal.name}' to {out_path}")
            return out_path
        except Exception as exc:
            self.set_toast(f"Failed to export palette JSON: {exc}")
            return None

    def action_add_palette_color(self) -> None:
        pal = self.project.active_palette
        if not pal:
            return
        self.push_undo_snapshot("Add Palette Color")
        idx = len(pal.colors) + 1
        # Seed with a pleasant distinct color or a variation of the last color
        base_col = pal.colors[-1].color if pal.colors else (120, 150, 200)
        new_col = (
            min(255, max(0, base_col[0] + random.randint(-25, 35))),
            min(255, max(0, base_col[1] + random.randint(-25, 35))),
            min(255, max(0, base_col[2] + random.randint(-25, 35))),
        )
        pal.colors.append(PaletteColor(name=f"Color {idx}", color=new_col))
        self.selected_palette_color_idx = len(pal.colors) - 1
        self.text_edit = ("palette_color_name", f"{pal.id}:{self.selected_palette_color_idx}", f"Color {idx}")

    def action_remove_palette_color(self, idx: int) -> None:
        pal = self.project.active_palette
        if not pal or not (0 <= idx < len(pal.colors)):
            return
        cname = pal.colors[idx].name
        self.push_undo_snapshot(f"Delete Color {cname}")
        pal.colors.pop(idx)
        if pal.colors:
            self.selected_palette_color_idx = max(0, min(self.selected_palette_color_idx, len(pal.colors) - 1))
        else:
            self.selected_palette_color_idx = 0

    def action_move_palette_color(self, idx: int, delta: int) -> None:
        pal = self.project.active_palette
        if not pal:
            return
        new_idx = idx + delta
        if not (0 <= idx < len(pal.colors) and 0 <= new_idx < len(pal.colors)):
            return
        self.push_undo_snapshot("Reorder Palette Color")
        pal.colors[idx], pal.colors[new_idx] = pal.colors[new_idx], pal.colors[idx]
        self.selected_palette_color_idx = new_idx

    def action_trigger_delete(self) -> None:
        """
        Canonized Delete shortcut:
        - If Palettes Modal is open -> delete selected color (if mouse over right pane) or active palette
        - Folder selected -> delete the folder
        - Texture selected + mouse over node graph area -> delete the selected node
        - Texture selected -> delete the texture
        """
        if self.is_typing_text:
            return
        if self.assets_modal_open:
            self.action_delete_asset()
            return
        if self.palettes_modal_open:
            mrect = self.rect_palettes_modal
            pal = self.project.active_palette
            if pal and self.mouse_pos[0] > mrect.x + 280:
                if 0 <= self.selected_palette_color_idx < len(pal.colors):
                    self.action_remove_palette_color(self.selected_palette_color_idx)
            else:
                self.action_delete_palette()
            return

        if self.tree_focus_kind == "texture" and self.project.active_texture is not None:
            tex = self.project.active_texture
            if self.rect_graph_panel.collidepoint(self.mouse_pos):
                if tex.selected_node_id and tex.selected_node_id in tex.nodes:
                    self.action_delete_node(tex.selected_node_id, tex)
                else:
                    self.set_toast("Select a node in the graph to delete it.")
                return
            self.action_delete_selected_tree_item()
        elif self.tree_focus_kind == "folder" and self.project.selected_folder:
            self.action_delete_selected_tree_item()
        elif self.tree_focus_kind == "root":
            self.set_toast("Cannot delete Project Root.")

    def action_delete_node(self, node_id: str, tex: Optional[TextureGraph] = None) -> bool:
        """Deletes the node from the texture graph."""
        if tex is None:
            tex = self.project.active_texture
        if tex is None or node_id not in tex.nodes:
            return False
        node = tex.nodes[node_id]
        if node.node_type in ("Output", "TilesetOutput", "SubGraphInput", "SubGraphOutput"):
            if node.node_type in ("Output", "TilesetOutput"):
                out_count = sum(1 for n in tex.nodes.values() if n.node_type in ("Output", "TilesetOutput"))
                if out_count <= 1:
                    self.set_toast(f"Cannot delete the {node.node_type} node.")
                    return False
            else:
                same_count = sum(1 for n in tex.nodes.values() if n.node_type == node.node_type)
                if same_count <= 1:
                    self.set_toast(f"Cannot delete the {node.node_type} node.")
                    return False

        snap = self.capture_project_snapshot()
        title_to_del = node.title
        if tex.remove_node(node_id):
            self.push_undo_snapshot(f"Delete {title_to_del}", snap)
            self.trigger_active_rebuild(fast_preview_first=False)
            self.set_toast(f"Deleted node '{title_to_del}'.")
            return True
        else:
            self.set_toast(f"Cannot delete the {node.node_type} node.")
            return False

    def action_duplicate_node(self, node_id: str, tex: Optional[TextureGraph] = None) -> Optional[Node]:
        """Duplicates the node in the same graph."""
        if tex is None:
            tex = self.project.active_texture
        if tex is None or node_id not in tex.nodes:
            return None
        node = tex.nodes[node_id]
        if node.node_type in ("Output", "TilesetOutput", "SubGraphInput", "SubGraphOutput"):
            self.set_toast(f"Cannot duplicate the {node.node_type} node.")
            return None

        self.push_undo_snapshot(f"Duplicate {node.title}")
        cloned_n = create_node(
            node.node_type,
            node.x + 30.0,
            node.y + 30.0,
            f"{node.title} Copy",
            **copy.deepcopy(node.params),
        )
        try:
            tex.add_node(cloned_n)
        except ValueError as e:
            self.set_toast(str(e))
            return None

        tex.selected_node_id = cloned_n.id
        self.record_recent_node_type(node.node_type)
        self.tree_focus_kind = "texture"
        self.trigger_active_rebuild(fast_preview_first=False)
        self.set_toast(f"Duplicated node '{node.title}' -> '{cloned_n.title}'.")
        return cloned_n

    def action_copy_node(self, node_id: str, tex: Optional[TextureGraph] = None) -> bool:
        """Copies the node to the clipboard to allow pasting in other graphs."""
        if tex is None:
            tex = self.project.active_texture
        if tex is None or node_id not in tex.nodes:
            return False
        node = tex.nodes[node_id]
        self.node_clipboard = {
            "node_type": node.node_type,
            "title": node.title,
            "x": float(node.x),
            "y": float(node.y),
            "params": copy.deepcopy(node.params),
        }
        self.set_toast(f"Copied '{node.title}' to clipboard.")
        return True

    def action_paste_node(
        self,
        tex: Optional[TextureGraph] = None,
        target_gx: Optional[float] = None,
        target_gy: Optional[float] = None,
    ) -> Optional[Node]:
        """Pastes the copied node into the target graph."""
        if self.node_clipboard is None:
            self.set_toast("Clipboard is empty.")
            return None

        if tex is None:
            tex = self.project.active_texture
        if tex is None:
            return None

        nt = self.node_clipboard["node_type"]
        if nt in ("Output", "TilesetOutput"):
            if getattr(tex, "is_subgraph", False):
                self.set_toast_error(f"Cannot add {nt} to a subgraph.")
                return None
            if any(n.node_type in ("Output", "TilesetOutput") for n in tex.nodes.values()):
                self.set_toast_error(f"Graph already has an Output node.")
                return None
        elif nt in ("SubGraphInput", "SubGraphOutput"):
            if not getattr(tex, "is_subgraph", False):
                self.set_toast_error(f"Cannot add {nt} to a top-level texture graph.")
                return None
            if any(n.node_type == nt for n in tex.nodes.values()):
                self.set_toast_error(f"Subgraph already has a {nt} node.")
                return None

        # Determine target graph coordinates (gx, gy)
        if target_gx is not None and target_gy is not None:
            gx, gy = target_gx, target_gy
        elif self.rect_graph_panel.collidepoint(self.mouse_pos):
            gx, gy = self.screen_to_graph(*self.mouse_pos)
        else:
            orig_x = float(self.node_clipboard.get("x", 0.0))
            orig_y = float(self.node_clipboard.get("y", 0.0))
            gx, gy = orig_x + 30.0, orig_y + 30.0

        orig_title = self.node_clipboard.get("title", nt)
        if any(n.title == orig_title for n in tex.nodes.values()):
            title = f"{orig_title} Copy"
        else:
            title = orig_title

        self.push_undo_snapshot(f"Paste {title}")
        try:
            new_node = create_node(
                nt,
                gx,
                gy,
                title,
                **copy.deepcopy(self.node_clipboard.get("params", {})),
            )
            tex.add_node(new_node)
        except ValueError as e:
            self.set_toast_error(str(e))
            return None

        tex.selected_node_id = new_node.id
        self.record_recent_node_type(nt)
        self.tree_focus_kind = "texture"
        self.trigger_active_rebuild(fast_preview_first=False)
        self.set_toast(f"Pasted node '{title}'.")

        # Offset clipboard coordinates so repeated pastes cascade
        self.node_clipboard["x"] = gx
        self.node_clipboard["y"] = gy
        return new_node

    def action_trigger_rename(self) -> None:
        """
        Canonized F2 rename shortcut:
        - If Palettes Modal is open -> rename selected color (if mouse over right pane) or active palette
        - Root selected -> rename the project
        - Folder selected -> rename the folder
        - Texture selected + mouse over node graph area -> rename the selected node
        - Texture selected -> rename the texture
        """
        if self.is_typing_text:
            return
        if self.assets_modal_open:
            asset = self.project.active_asset
            if asset is not None:
                self.text_edit = ("asset_name", asset.id, asset.name)
            return
        if self.palettes_modal_open:
            pal = self.project.active_palette
            if not pal:
                return
            mrect = self.rect_palettes_modal
            if self.mouse_pos[0] > mrect.x + 280 and 0 <= self.selected_palette_color_idx < len(pal.colors):
                c = pal.colors[self.selected_palette_color_idx]
                self.text_edit = ("palette_color_name", f"{pal.id}:{self.selected_palette_color_idx}", c.name)
            else:
                self.text_edit = ("palette_name", pal.id, pal.name)
            return

        if self.tree_focus_kind == "texture" and self.project.active_texture is not None:
            tex = self.project.active_texture
            if self.rect_graph_panel.collidepoint(self.mouse_pos):
                if tex.selected_node_id and tex.selected_node_id in tex.nodes:
                    node = tex.nodes[tex.selected_node_id]
                    self.text_edit = ("node_title", node.id, node.title)
                else:
                    self.set_toast("Select a node in the graph to rename it with F2.")
                return
            self.text_edit = ("texture_name", tex.id, tex.name)
        elif self.tree_focus_kind == "root":
            self.text_edit = ("project_name", "root", self.project.name)
        elif self.tree_focus_kind == "folder" and self.project.selected_folder:
            folder_path = self.project.selected_folder
            leaf_name = folder_path.split("/")[-1]
            self.text_edit = ("folder_name", folder_path, leaf_name)

    def commit_text_edit(self, apply_changes: bool = True) -> None:
        if self.text_edit is None:
            return
        kind, tid, cur_s = self.text_edit
        cleaned = cur_s.strip()
        if kind == "node_param_float":
            self.float_param_select_all = False
            self.active_float_param_input_rect = None
            if apply_changes and cleaned:
                cleaned_num = cleaned.replace(",", ".")
                parts = tid.split(":", 1)
                if len(parts) == 2 and self.project.active_texture:
                    nid, pname = parts
                    nd = self.project.active_texture.nodes.get(nid)
                    if nd and nd.node_type in NODE_SPECS:
                        spec = NODE_SPECS[nd.node_type]
                        pdef = next((p for p in spec.params if p.name == pname), None)
                        if pdef:
                            try:
                                val_num = float(cleaned_num)
                                if pdef.param_type == "int":
                                    val_num = int(round(val_num))
                                    val_num = max(int(pdef.min_val), min(int(pdef.max_val), val_num))
                                else:
                                    val_num = max(pdef.min_val, min(pdef.max_val, val_num))
                                cur_val = nd.params.get(pname, pdef.default)
                                if (pdef.param_type == "int" and cur_val != val_num) or (
                                    pdef.param_type != "int"
                                    and abs(float(cur_val) - float(val_num)) > 1e-6
                                ):
                                    snap = self.capture_project_snapshot()
                                    self.push_undo_snapshot(f"Set {pdef.label}", snap)
                                    nd.params[pname] = val_num
                                    if pname == "enable_alpha":
                                        nd.params["Alpha"] = val_num
                                    elif pname == "alpha_color":
                                        nd.params["AlphaColor"] = val_num
                                    elif pname == "threshold":
                                        nd.params["Threshold"] = val_num
                                    elif pname == "Alpha":
                                        nd.params["enable_alpha"] = val_num
                                    elif pname == "AlphaColor":
                                        nd.params["alpha_color"] = val_num
                                    elif pname == "Threshold":
                                        nd.params["threshold"] = val_num
                                    self.trigger_active_rebuild(fast_preview_first=False)
                            except ValueError:
                                self.set_toast(f"Invalid number: '{cleaned}'")
            self.text_edit = None
            self.float_param_select_all = False
            self.active_float_param_input_rect = None
            self.active_path_param_input_rect = None
            return
        if apply_changes and kind == "node_param_text":
            parts = tid.split(":", 1)
            if len(parts) == 2 and self.project.active_texture:
                nid, pname = parts
                nd = self.project.active_texture.nodes.get(nid)
                if nd and nd.params.get(pname) != cur_s:
                    snap = self.capture_project_snapshot()
                    self.push_undo_snapshot("Edit Text Parameter", snap)
                    nd.params[pname] = cur_s
                    self.trigger_active_rebuild(fast_preview_first=False)
            self.text_edit = None
            self.active_path_param_input_rect = None
            return
        if apply_changes and cleaned:
            snap = self.capture_project_snapshot()
            if kind == "texture_name":
                for t in self.project.textures:
                    if t.id == tid and t.name != cleaned:
                        self.push_undo_snapshot("Rename Texture", snap)
                        t.name = cleaned
            elif kind == "folder_name":
                old_leaf = tid.split("/")[-1]
                if cleaned != old_leaf:
                    self.push_undo_snapshot("Rename Folder", snap)
                    was_collapsed = tid in self.collapsed_folders
                    new_path = self.project.rename_folder(tid, cleaned)
                    if new_path and was_collapsed:
                        self.collapsed_folders.discard(tid)
                        self.collapsed_folders.add(new_path)
            elif kind == "project_name":
                if self.project.name != cleaned:
                    self.push_undo_snapshot("Rename Project", snap)
                    self.project.name = cleaned
            elif kind == "node_title" and self.project.active_texture:
                nd = self.project.active_texture.nodes.get(tid)
                if nd and nd.title != cleaned:
                    self.push_undo_snapshot("Rename Node", snap)
                    nd.title = cleaned
            elif kind == "palette_name":
                for p in self.project.palettes:
                    if p.id == tid and p.name != cleaned:
                        self.push_undo_snapshot("Rename Palette", snap)
                        p.name = cleaned
            elif kind == "asset_name":
                asset = self.project.get_asset(tid)
                if asset is not None and asset.name != cleaned:
                    self.push_undo_snapshot("Rename Asset", snap)
                    asset.name = cleaned
            elif kind in ("palette_color_name", "palette_color_hex"):
                parts = tid.split(":", 1)
                if len(parts) == 2:
                    pid, idx_str = parts
                    cidx = int(idx_str) if idx_str.isdigit() else -1
                    for p in self.project.palettes:
                        if p.id == pid and 0 <= cidx < len(p.colors):
                            if kind == "palette_color_name":
                                old_cname = p.colors[cidx].name
                                if old_cname != cleaned:
                                    self.push_undo_snapshot("Rename Palette Color", snap)
                                    p.colors[cidx].name = cleaned
                                    for tex in self.project.textures:
                                        for nd in tex.nodes.values():
                                            if (
                                                nd.node_type == "PaletteColor"
                                                and nd.params.get("palette_id") == p.id
                                                and nd.params.get("color_name") == old_cname
                                            ):
                                                nd.params["color_name"] = cleaned
                            else:
                                try:
                                    new_rgb = hex_to_rgb(cleaned)
                                    if p.colors[cidx].color != new_rgb:
                                        self.push_undo_snapshot("Set Color Hex", snap)
                                        p.colors[cidx].color = new_rgb
                                        self.sync_palette_color_nodes(fast_preview_first=False)
                                except ValueError:
                                    self.set_toast(f"Invalid hex color: '{cleaned}' (use 6 hex digits, e.g. ffa737)")
            elif kind == "node_param_path":
                parts = tid.split(":", 1)
                if len(parts) == 2 and self.project.active_texture:
                    nid, pname = parts
                    nd = self.project.active_texture.nodes.get(nid)
                    if nd and nd.params.get(pname) != cleaned:
                        self.push_undo_snapshot("Set File Path", snap)
                        nd.params[pname] = cleaned
                        self.poll_watched_files(trigger_rebuild=False)
                        self.trigger_active_rebuild(fast_preview_first=False)
        self.text_edit = None
        self.float_param_select_all = False
        self.active_float_param_input_rect = None
        self.active_path_param_input_rect = None

    def start_new_comment_at_screen_pos(self, sx: int, sy: int) -> None:
        if self.text_edit is not None:
            self.commit_text_edit(apply_changes=True)
        if self.comment_edit is not None:
            self.commit_comment_edit(apply_changes=True)
        self.add_node_menu = None
        gx, gy = self.screen_to_graph(sx, sy)
        self.comment_edit = {
            "comment_id": None,
            "gx": gx,
            "gy": gy,
            "text": "",
            "color": self.last_comment_color,
        }

    def start_edit_comment(self, comment: GraphComment) -> None:
        if self.text_edit is not None:
            self.commit_text_edit(apply_changes=True)
        if self.comment_edit is not None:
            self.commit_comment_edit(apply_changes=True)
        self.add_node_menu = None
        self.comment_edit = {
            "comment_id": comment.id,
            "gx": comment.x,
            "gy": comment.y,
            "text": comment.text,
            "color": comment.color,
        }

    def commit_comment_edit(self, apply_changes: bool = True) -> Optional[GraphComment]:
        if self.comment_edit is None:
            return None
        cid = self.comment_edit.get("comment_id")
        gx = float(self.comment_edit.get("gx", 0.0))
        gy = float(self.comment_edit.get("gy", 0.0))
        cleaned = str(self.comment_edit.get("text", "")).strip()
        raw_col = self.comment_edit.get("color", self.last_comment_color)
        col: RGB = (int(raw_col[0]), int(raw_col[1]), int(raw_col[2]))
        self.comment_edit = None

        if not apply_changes or self.project.active_texture is None:
            return None

        tex = self.project.active_texture
        self.last_comment_color = col
        if cid is None:
            if cleaned:
                snap = self.capture_project_snapshot()
                new_cmt = GraphComment(
                    id=f"cmt_{uuid.uuid4().hex[:8]}",
                    text=cleaned,
                    x=gx,
                    y=gy,
                    color=col,
                )
                tex.add_comment(new_cmt)
                self.push_undo_snapshot("Add Comment", snap)
                return new_cmt
        else:
            cmt = tex.comments.get(str(cid))
            if cmt is not None:
                if cleaned:
                    if cmt.text != cleaned or cmt.color != col:
                        snap = self.capture_project_snapshot()
                        cmt.text = cleaned
                        cmt.color = col
                        self.push_undo_snapshot("Edit Comment", snap)
                    return cmt
                else:
                    snap = self.capture_project_snapshot()
                    if tex.remove_comment(cmt.id):
                        self.push_undo_snapshot("Delete Comment", snap)
        return None

    def get_comment_screen_rect(self, comment: GraphComment) -> pygame.Rect:
        sx, sy = self.graph_to_screen(comment.x, comment.y)
        font = self.font_bold if self.graph_zoom >= 0.75 else self.font_sm
        tw, th = font.size(comment.text or " ")
        pad_x = max(8, int(10 * self.graph_zoom))
        pad_y = max(5, int(6 * self.graph_zoom))
        drag_pad = max(3, int(4 * self.graph_zoom))
        bar_w = max(8, int(10 * self.graph_zoom))
        handle_zone_w = drag_pad * 2 + bar_w
        w = max(58, handle_zone_w + pad_x * 2 + tw)
        h = max(24, pad_y * 2 + th)
        return pygame.Rect(int(sx), int(sy), w, h)

    def get_comment_drag_bar_rect(self, comment: GraphComment) -> pygame.Rect:
        """Returns the screen rect of the small padded drag bar on the left inside the comment frame."""
        crect = self.get_comment_screen_rect(comment)
        drag_pad = max(3, int(4 * self.graph_zoom))
        bar_w = max(8, int(10 * self.graph_zoom))
        return pygame.Rect(
            crect.x + drag_pad,
            crect.y + drag_pad,
            bar_w,
            max(6, crect.h - drag_pad * 2),
        )

    def find_comment_at(
        self, tex: TextureGraph, pos: Tuple[int, int]
    ) -> Optional[GraphComment]:
        for cmt in reversed(list(tex.comments.values())):
            if self.get_comment_screen_rect(cmt).collidepoint(pos):
                return cmt
        return None

    def get_comment_editor_layout(
        self,
    ) -> Optional[
        Tuple[
            pygame.Rect,
            pygame.Rect,
            List[Tuple[pygame.Rect, RGB]],
            Optional[pygame.Rect],
        ]
    ]:
        if self.comment_edit is None:
            return None
        gx = float(self.comment_edit.get("gx", 0.0))
        gy = float(self.comment_edit.get("gy", 0.0))
        cur_txt = str(self.comment_edit.get("text", ""))
        sx, sy = self.graph_to_screen(gx, gy)
        r = self.rect_graph_panel

        tw, _ = self.font_bold.size(cur_txt + "|")
        card_w = max(240, min(420, tw + 40))
        card_h = 64
        cx = max(r.x + 8, min(int(sx), r.right - card_w - 8))
        cy = max(r.y + 34, min(int(sy), r.bottom - card_h - 8))

        card_rect = pygame.Rect(cx, cy, card_w, card_h)
        input_rect = pygame.Rect(cx + 8, cy + 8, card_w - 16, 24)

        swatch_rects: List[Tuple[pygame.Rect, RGB]] = []
        sw_x = cx + 8
        sw_y = cy + 38
        for sw_col in COMMENT_COLOR_SWATCHES:
            sw_r = pygame.Rect(sw_x, sw_y, 18, 18)
            swatch_rects.append((sw_r, sw_col))
            sw_x += 23

        del_rect: Optional[pygame.Rect] = None
        if self.comment_edit.get("comment_id") is not None:
            del_rect = pygame.Rect(card_rect.right - 46, sw_y, 38, 18)

        return card_rect, input_rect, swatch_rects, del_rect

    def frame_all_nodes(self) -> None:
        tex = self.project.active_texture
        if not tex or (not tex.nodes and not tex.comments):
            return
        xs = [n.x for n in tex.nodes.values()] + [c.x for c in tex.comments.values()]
        ys = [n.y for n in tex.nodes.values()] + [c.y for c in tex.comments.values()]
        min_x, max_x = min(xs), max(xs) + self.NODE_W
        min_y, max_y = min(ys), max(ys) + 140
        r = self.rect_graph_panel
        avail_w = r.w - 60
        avail_h = r.h - 60
        span_w = max(200.0, max_x - min_x)
        span_h = max(150.0, max_y - min_y)
        self.graph_zoom = max(0.45, min(1.25, min(avail_w / span_w, avail_h / span_h)))
        self.graph_pan[0] = (r.w - span_w * self.graph_zoom) * 0.5 - min_x * self.graph_zoom
        self.graph_pan[1] = (r.h - 28 - span_h * self.graph_zoom) * 0.5 - min_y * self.graph_zoom

    # -----------------------------------------------------------------------
    # Rendering Sections
    # -----------------------------------------------------------------------

    def render_toolbar(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        r = self.rect_toolbar
        pygame.draw.rect(self.screen, BG_PANEL_HEADER, r)
        pygame.draw.line(self.screen, BORDER_DARK, (0, r.bottom - 1), (r.right, r.bottom - 1))

        # App Logo badge
        logo_rect = pygame.Rect(12, 8, 122, 28)
        pygame.draw.rect(self.screen, (42, 54, 84), logo_rect, border_radius=6)
        pygame.draw.rect(self.screen, ACCENT_BLUE, logo_rect, width=1, border_radius=6)
        title_surf = self.font_bold.render("TEXTURANG", True, TEXT_ACCENT)
        self.screen.blit(title_surf, (logo_rect.x + 16, logo_rect.y + 4))

        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        x = 144

        def add_tb_btn(
            w: int,
            text: str,
            cb: Callable[[], None],
            is_active: bool = False,
            accent: Optional[RGB] = None,
        ) -> None:
            nonlocal x
            brect = pygame.Rect(x, 8, w, 28)
            self.draw_button(brect, text, active=is_active, accent=accent)
            buttons.append((brect, cb))
            x += w + 5

        self.file_btn_rect = pygame.Rect(x, 8, 54, 28)
        add_tb_btn(
            54,
            "File",
            self.toggle_file_menu,
            is_active=self.file_menu_open,
        )
        add_tb_btn(
            82,
            "Render Jobs",
            self.action_open_render_jobs_modal,
            is_active=self.render_jobs_modal_open,
            accent=(56, 128, 168),
        )
        add_tb_btn(
            64,
            "Palettes",
            self.action_open_palettes_modal,
            is_active=self.palettes_modal_open,
            accent=(168, 102, 48),
        )
        add_tb_btn(
            58,
            "Assets",
            self.action_open_assets_modal,
            is_active=self.assets_modal_open,
            accent=(48, 138, 132),
        )

        x += 4
        add_tb_btn(
            50,
            "↶ Undo",
            self.action_undo,
            is_active=bool(self.undo_stack),
            accent=(52, 76, 118),
        )
        add_tb_btn(
            50,
            "↷ Redo",
            self.action_redo,
            is_active=bool(self.redo_stack),
            accent=(52, 76, 118),
        )

        x += 4
        tex = self.project.active_texture
        cur_w = tex.width if tex else 512
        cur_h = tex.height if tex else 512
        res_lbl = self.font_sm.render("Size:", True, TEXT_MUTED)
        self.screen.blit(res_lbl, (x, 14))
        x += 30
        for res_val in (256, 512, 1024):
            def make_res_cb(rv: int) -> Callable[[], None]:
                def _cb() -> None:
                    if self.project.active_texture and (
                        self.project.active_texture.width != rv
                        or self.project.active_texture.height != rv
                    ):
                        self.push_undo_snapshot(f"Resolution {rv}x{rv}")
                        self.project.active_texture.width = rv
                        self.project.active_texture.height = rv
                        self.trigger_active_rebuild(fast_preview_first=True)
                        self.set_toast(f"Set texture resolution to {rv}x{rv}")
                return _cb

            add_tb_btn(
                40,
                str(res_val),
                make_res_cb(res_val),
                is_active=(cur_w == res_val and cur_h == res_val),
            )

        is_custom_res = (cur_w != cur_h) or (cur_w not in (256, 512, 1024))
        add_tb_btn(
            78,
            "Custom Size",
            self.open_custom_size_modal,
            is_active=(self.custom_size_modal_open or is_custom_res),
            accent=(52, 112, 148),
        )

        # FPS text input
        x += 4
        fps_lbl = self.font_sm.render("FPS:", True, TEXT_MUTED)
        self.screen.blit(fps_lbl, (x, 14))
        x += fps_lbl.get_width() + 4
        fps_rect = pygame.Rect(x, 8, 40, 28)
        self.fps_input_rect = fps_rect
        pygame.draw.rect(self.screen, BG_DARK, fps_rect, border_radius=4)
        pygame.draw.rect(
            self.screen,
            ACCENT_BLUE if self.fps_input_focused else BORDER_SUBTLE,
            fps_rect,
            width=2 if self.fps_input_focused else 1,
            border_radius=4,
        )
        fps_disp = self.fps_input_str + ("|" if self.fps_input_focused else "")
        fps_txt = self.font_bold.render(
            fps_disp, True, TEXT_ACCENT if self.fps_input_focused else TEXT_MAIN
        )
        self.screen.blit(
            fps_txt,
            (fps_rect.x + (fps_rect.w - fps_txt.get_width()) // 2, fps_rect.y + (fps_rect.h - fps_txt.get_height()) // 2),
        )
        x += fps_rect.w + 4

        x += 4
        add_tb_btn(
            60,
            "Tile 2x2",
            lambda: setattr(self, "tile_2x2", not self.tile_2x2),
            is_active=self.tile_2x2,
        )
        add_tb_btn(
            88,
            "Pin Selected" if self.preview_selected_node else "View: Output",
            lambda: setattr(self, "preview_selected_node", not self.preview_selected_node),
            is_active=self.preview_selected_node,
            accent=(138, 72, 164),
        )
        add_tb_btn(
            80,
            "+ Add Node",
            lambda: self.open_add_node_menu(self.win_w // 2 - 90, self.win_h - self.graph_panel_h + 40),
            accent=(56, 118, 178),
        )

        # Worker status indicator on the right
        status_w = min(190, max(130, self.win_w - x - 16))
        status_rect = pygame.Rect(self.win_w - status_w - 10, 8, status_w, 28)
        pygame.draw.rect(self.screen, BG_DARK, status_rect, border_radius=14)
        if self.worker.is_busy:
            pygame.draw.rect(self.screen, ACCENT_AMBER, status_rect, width=1, border_radius=14)
            pulse = int((math.sin(time.time() * 10.0) * 0.5 + 0.5) * 155) + 100
            pygame.draw.circle(self.screen, (255, pulse, 40), (status_rect.x + 16, status_rect.centery), 5)
            st_txt = self.font_sm.render("Building in background...", True, ACCENT_AMBER)
        else:
            pygame.draw.rect(self.screen, ACCENT_GREEN, status_rect, width=1, border_radius=14)
            pygame.draw.circle(self.screen, ACCENT_GREEN, (status_rect.x + 16, status_rect.centery), 5)
            ms = int(round(self.worker.last_elapsed_ms))
            st_txt = self.font_sm.render(f"Ready  •  {ms} ms", True, TEXT_MAIN)
        self.screen.blit(st_txt, (status_rect.x + 28, status_rect.y + 6))

        return buttons

    def render_left_texture_tree(
        self,
    ) -> Tuple[
        List[Tuple[pygame.Rect, Callable[[], None]]],
        List[Tuple[pygame.Rect, str, str, str]],
    ]:
        """
        Renders the Left Panel as a hierarchical directory tree of folders and
        textures with thumbnails.
        Returns (clickable_buttons, draggable_tree_rows).
        """
        r = self.rect_left_panel
        pygame.draw.rect(self.screen, BG_PANEL, r)
        pygame.draw.line(self.screen, BORDER_DARK, (r.right - 1, r.top), (r.right - 1, r.bottom))

        # Panel Header + Action Toolbar
        hdr = pygame.Rect(r.x, r.y, r.w - 1, 32)
        pygame.draw.rect(self.screen, BG_PANEL_HEADER, hdr)
        title = self.font_bold.render("Graphs", True, TEXT_MAIN)
        self.screen.blit(title, (r.x + 10, r.y + 6))

        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        draggable_rows: List[Tuple[pygame.Rect, str, str, str]] = []
        self.tree_folder_drop_targets = []

        btn_add_tex = pygame.Rect(r.right - 208, r.y + 4, 38, 24)
        btn_add_sub = pygame.Rect(r.right - 166, r.y + 4, 40, 24)
        btn_add_dir = pygame.Rect(r.right - 122, r.y + 4, 40, 24)
        btn_dup = pygame.Rect(r.right - 78, r.y + 4, 38, 24)
        btn_del = pygame.Rect(r.right - 36, r.y + 4, 30, 24)

        self.draw_button(btn_add_tex, "+Tex", accent=(44, 128, 92))
        self.draw_button(btn_add_sub, "+Sub", accent=(48, 124, 152))
        self.draw_button(btn_add_dir, "+Dir", accent=(168, 118, 42))
        self.draw_button(btn_dup, "Copy")
        self.draw_button(btn_del, "Del")

        buttons.append((btn_add_tex, self.action_add_new_texture))
        buttons.append((btn_add_sub, self.action_add_new_subgraph))
        buttons.append((btn_add_dir, self.action_add_new_folder))
        buttons.append((btn_dup, self.action_clone_texture))
        buttons.append((btn_del, self.action_delete_selected_tree_item))

        # Active Folder Path Bar directly below header
        path_bar = pygame.Rect(r.x, r.y + 32, r.w - 1, 22)
        pygame.draw.rect(self.screen, (21, 24, 32), path_bar)
        pygame.draw.line(self.screen, BORDER_DARK, (path_bar.left, path_bar.bottom - 1), (path_bar.right, path_bar.bottom - 1))
        cur_dir_display = f"/{self.project.selected_folder}" if self.project.selected_folder else "/ (Root)"
        dir_lbl = self.font_sm.render(f"Target Dir: {cur_dir_display}", True, TEXT_MUTED)
        self.screen.blit(dir_lbl, (path_bar.x + 10, path_bar.y + 2))

        # Tree Scrollable Viewport
        list_area = pygame.Rect(r.x, r.y + 54, r.w - 1, r.h - 54)
        old_clip = self.screen.get_clip()
        self.screen.set_clip(list_area)

        entries = self.project.build_tree_entries(self.collapsed_folders)
        y = list_area.y + 6 - self.tex_list_scroll
        indent_w = 16

        for entry in entries:
            indent_x = r.x + 8 + entry.depth * indent_w

            # Draw subtle vertical hierarchy guide lines for nested depths
            for d in range(1, entry.depth + 1):
                gx = r.x + 8 + (d - 1) * indent_w + 7
                row_h_est = 28 if entry.kind in ("root", "folder") else 54
                pygame.draw.line(
                    self.screen,
                    (44, 50, 66),
                    (gx, y),
                    (gx, y + row_h_est),
                    1,
                )
                if d == entry.depth:
                    mid_y = y + row_h_est // 2
                    pygame.draw.line(
                        self.screen,
                        (44, 50, 66),
                        (gx, mid_y),
                        (gx + 8, mid_y),
                        1,
                    )

            if entry.kind == "root":
                row_h = 28
                row_rect = pygame.Rect(r.x + 6, y, r.w - 14, row_h)
                is_sel = self.project.selected_folder == "" and self.tree_focus_kind == "root"
                hovered = row_rect.collidepoint(self.mouse_pos) and list_area.collidepoint(self.mouse_pos)
                is_drop_target = self.tree_dragging is not None and hovered

                bg_col = (44, 52, 72) if is_sel else ((36, 40, 54) if hovered else (28, 31, 42))
                pygame.draw.rect(self.screen, bg_col, row_rect, border_radius=5)
                if is_drop_target:
                    pygame.draw.rect(self.screen, ACCENT_GREEN, row_rect, width=2, border_radius=5)
                elif is_sel:
                    pygame.draw.rect(self.screen, ACCENT_BLUE, row_rect, width=1, border_radius=5)

                draw_folder_icon(self.screen, indent_x + 4, y + 7, is_open=True, color=TEXT_ACCENT)

                if self.text_edit and self.text_edit[0] == "project_name":
                    erect = pygame.Rect(indent_x + 26, y + 3, row_rect.w - 34, 22)
                    pygame.draw.rect(self.screen, BG_DARK, erect, border_radius=3)
                    pygame.draw.rect(self.screen, ACCENT_BLUE, erect, width=1, border_radius=3)
                    ptxt = self.font_bold.render(self.text_edit[2] + "|", True, TEXT_ACCENT)
                    self.screen.blit(ptxt, (erect.x + 4, erect.y + 2))
                else:
                    ptxt = self.font_bold.render(f"{entry.name[:22]}", True, TEXT_MAIN)
                    self.screen.blit(ptxt, (indent_x + 26, y + 4))
                    if is_sel:
                        f2_surf = self.font_sm.render("[F2]", True, TEXT_MUTED)
                        self.screen.blit(f2_surf, (row_rect.right - f2_surf.get_width() - 6, y + 6))

                def _select_root() -> None:
                    self.project.selected_folder = ""
                    self.tree_focus_kind = "root"

                clip_root = row_rect.clip(list_area)
                if clip_root.w > 0 and clip_root.h > 0:
                    buttons.append((clip_root, _select_root))
                    self.tree_folder_drop_targets.append((clip_root, ""))
                y += row_h + 4

            elif entry.kind == "folder":
                row_h = 28
                row_rect = pygame.Rect(indent_x, y, r.right - 8 - indent_x, row_h)
                is_sel = (
                    self.project.selected_folder == entry.path
                    and self.tree_focus_kind == "folder"
                )
                hovered = row_rect.collidepoint(self.mouse_pos) and list_area.collidepoint(self.mouse_pos)
                is_drop_target = (
                    self.tree_dragging is not None
                    and hovered
                    and not (self.tree_dragging[0] == "folder" and self.tree_dragging[1] == entry.path)
                )

                bg_col = (46, 52, 70) if is_sel else ((35, 39, 52) if hovered else (29, 33, 44))
                pygame.draw.rect(self.screen, bg_col, row_rect, border_radius=5)
                if is_drop_target:
                    pygame.draw.rect(self.screen, ACCENT_GREEN, row_rect, width=2, border_radius=5)
                elif is_sel:
                    pygame.draw.rect(self.screen, FOLDER_GOLD, row_rect, width=1, border_radius=5)

                # Expand/Collapse chevron
                chev_rect = pygame.Rect(row_rect.x + 2, y + 4, 18, 20)
                chev_str = "▾" if entry.is_expanded else "▸"
                chev_surf = self.font_sm.render(chev_str, True, TEXT_MAIN)
                self.screen.blit(chev_surf, (chev_rect.x + 5, chev_rect.y + 1))

                # Folder Icon
                draw_folder_icon(self.screen, row_rect.x + 20, y + 7, is_open=entry.is_expanded, color=FOLDER_GOLD)

                if self.text_edit and self.text_edit[0] == "folder_name" and self.text_edit[1] == entry.path:
                    erect = pygame.Rect(row_rect.x + 40, y + 3, row_rect.w - 46, 22)
                    pygame.draw.rect(self.screen, BG_DARK, erect, border_radius=3)
                    pygame.draw.rect(self.screen, ACCENT_BLUE, erect, width=1, border_radius=3)
                    ftxt = self.font_bold.render(self.text_edit[2] + "|", True, TEXT_ACCENT)
                    self.screen.blit(ftxt, (erect.x + 4, erect.y + 2))
                else:
                    ftxt = self.font_bold.render(entry.name[:18], True, TEXT_MAIN if is_sel else (210, 216, 232))
                    self.screen.blit(ftxt, (row_rect.x + 42, y + 4))

                    cnt_surf = self.font_sm.render(f"({entry.tex_count})", True, TEXT_MUTED)
                    self.screen.blit(cnt_surf, (row_rect.x + 46 + ftxt.get_width(), y + 6))
                    if is_sel:
                        f2_surf = self.font_sm.render("[F2]", True, TEXT_MUTED)
                        self.screen.blit(f2_surf, (row_rect.right - f2_surf.get_width() - 6, y + 6))

                def make_chev_cb(fpath: str) -> Callable[[], None]:
                    def _cb() -> None:
                        if fpath in self.collapsed_folders:
                            self.collapsed_folders.remove(fpath)
                        else:
                            self.collapsed_folders.add(fpath)
                    return _cb

                def make_folder_sel_cb(fpath: str) -> Callable[[], None]:
                    def _cb() -> None:
                        if self.project.selected_folder == fpath and self.tree_focus_kind == "folder":
                            # Second click toggles expand/collapse
                            if fpath in self.collapsed_folders:
                                self.collapsed_folders.remove(fpath)
                            else:
                                self.collapsed_folders.add(fpath)
                        else:
                            self.project.selected_folder = fpath
                            self.tree_focus_kind = "folder"
                    return _cb

                clip_chev = chev_rect.clip(list_area)
                if clip_chev.w > 0 and clip_chev.h > 0:
                    buttons.append((clip_chev, make_chev_cb(entry.path)))
                sel_f_rect = pygame.Rect(row_rect.x + 20, row_rect.y, row_rect.w - 22, row_rect.h)
                clip_sel_f = sel_f_rect.clip(list_area)
                if clip_sel_f.w > 0 and clip_sel_f.h > 0:
                    buttons.append((clip_sel_f, make_folder_sel_cb(entry.path)))
                    draggable_rows.append((clip_sel_f, "folder", entry.path, entry.name))
                clip_f_row = row_rect.clip(list_area)
                if clip_f_row.w > 0 and clip_f_row.h > 0:
                    self.tree_folder_drop_targets.append((clip_f_row, entry.path))
                y += row_h + 4

            elif entry.kind == "texture" and entry.texture is not None:
                tex = entry.texture
                row_h = 54
                row_rect = pygame.Rect(indent_x, y, r.right - 8 - indent_x, row_h)
                is_active = tex.id == (self.project.active_texture.id if self.project.active_texture else None)
                is_tree_sel = is_active and self.tree_focus_kind == "texture"
                hovered = row_rect.collidepoint(self.mouse_pos) and list_area.collidepoint(self.mouse_pos)

                bg_col = (46, 56, 80) if is_active else ((36, 40, 54) if hovered else (30, 34, 45))
                pygame.draw.rect(self.screen, bg_col, row_rect, border_radius=6)
                border_col = ACCENT_BLUE if is_active else (BORDER_HIGHLIGHT if hovered else BORDER_SUBTLE)
                pygame.draw.rect(
                    self.screen,
                    border_col,
                    row_rect,
                    width=2 if is_tree_sel else 1,
                    border_radius=6,
                )

                # Small Thumbnail Preview (42x42)
                tsize = self.TREE_THUMB_SIZE
                thumb_rect = pygame.Rect(row_rect.x + 6, row_rect.y + 6, tsize, tsize)
                pygame.draw.rect(self.screen, BG_DARK, thumb_rect)
                thumb_surf = self.texture_thumbs.get(tex.id)
                if thumb_surf is not None:
                    if thumb_surf.get_flags() & pygame.SRCALPHA:
                        chk_thumb = pygame.transform.scale(self.checker_surf, (tsize, tsize))
                        self.screen.blit(chk_thumb, thumb_rect.topleft)
                    self.screen.blit(thumb_surf, thumb_rect.topleft)
                pygame.draw.rect(self.screen, BORDER_SUBTLE, thumb_rect, width=1)

                # Texture Name or inline rename
                text_x = thumb_rect.right + 8
                if self.text_edit and self.text_edit[0] == "texture_name" and self.text_edit[1] == tex.id:
                    erect = pygame.Rect(text_x, row_rect.y + 6, row_rect.right - text_x - 8, 22)
                    pygame.draw.rect(self.screen, BG_DARK, erect, border_radius=3)
                    pygame.draw.rect(self.screen, ACCENT_BLUE, erect, width=1, border_radius=3)
                    ntxt = self.font_bold.render(self.text_edit[2] + "|", True, TEXT_ACCENT)
                    self.screen.blit(ntxt, (erect.x + 4, erect.y + 2))
                else:
                    max_chars = max(8, (row_rect.right - text_x - (32 if is_tree_sel else 10)) // 7)
                    ntxt = self.font_bold.render(
                        tex.name[:max_chars], True, TEXT_MAIN if is_active else TEXT_MUTED
                    )
                    self.screen.blit(ntxt, (text_x, row_rect.y + 7))
                    if is_tree_sel:
                        f2_surf = self.font_sm.render("[F2]", True, TEXT_MUTED)
                        self.screen.blit(f2_surf, (row_rect.right - f2_surf.get_width() - 6, row_rect.y + 8))

                # Subtitle metadata
                sub_prefix = "SUB • " if getattr(tex, "is_subgraph", False) else ""
                sub_str = f"{sub_prefix}{tex.width}×{tex.height} • {len(tex.nodes)}n"
                if tex.id in self.worker.pending_revisions:
                    sub_str += " ⟳"
                stxt = self.font_sm.render(
                    sub_str,
                    True,
                    ACCENT_AMBER
                    if tex.id in self.worker.pending_revisions
                    else ((96, 198, 224) if getattr(tex, "is_subgraph", False) else TEXT_MUTED),
                )
                self.screen.blit(stxt, (text_x, row_rect.y + 29))

                def make_tex_sel_cb(t: TextureGraph) -> Callable[[], None]:
                    def _cb() -> None:
                        self.project.active_texture_id = t.id
                        self.project.selected_folder = t.folder
                        self.tree_focus_kind = "texture"
                    return _cb

                clip_tex_row = row_rect.clip(list_area)
                if clip_tex_row.w > 0 and clip_tex_row.h > 0:
                    buttons.append((clip_tex_row, make_tex_sel_cb(tex)))
                    draggable_rows.append((clip_tex_row, "texture", tex.id, tex.name))
                y += row_h + 5

        self.screen.set_clip(old_clip)
        return buttons, draggable_rows

    def get_selected_canvas_node(self) -> Optional[Node]:
        tex = self.project.active_texture
        if tex is None or not tex.selected_node_id:
            return None
        node = tex.nodes.get(tex.selected_node_id)
        if node is not None and node.node_type == "Canvas":
            return node
        return None

    def get_center_canvas_rect(self) -> Optional[pygame.Rect]:
        tex = self.project.active_texture
        if tex is None:
            return None
        r = self.rect_center_view
        pad = 54
        base_size = min(r.w - pad * 2, r.h - pad * 2)
        draw_size = max(32, int(base_size * self.preview_zoom))
        max_dim = max(1, max(tex.width, tex.height))
        draw_w = max(16, int(round(draw_size * (tex.width / max_dim))))
        draw_h = max(16, int(round(draw_size * (tex.height / max_dim))))
        cx = int(r.centerx + self.preview_pan[0])
        cy = int(r.centery + self.preview_pan[1])
        return pygame.Rect(cx - draw_w // 2, cy - draw_h // 2, draw_w, draw_h)

    def screen_to_canvas_uv(
        self, sx: int, sy: int, clamp: bool = False
    ) -> Optional[Tuple[float, float]]:
        canvas_rect = self.get_center_canvas_rect()
        if canvas_rect is None or canvas_rect.w <= 0 or canvas_rect.h <= 0:
            return None
        if self.tile_2x2:
            half_w = max(8, canvas_rect.w // 2)
            half_h = max(8, canvas_rect.h // 2)
            u = ((sx - canvas_rect.x) / float(half_w)) % 1.0
            v = ((sy - canvas_rect.y) / float(half_h)) % 1.0
            return (u, v)
        u = (sx - canvas_rect.x) / float(canvas_rect.w)
        v = (sy - canvas_rect.y) / float(canvas_rect.h)
        if clamp:
            u = max(0.0, min(1.0, u))
            v = max(0.0, min(1.0, v))
        return (u, v)

    def _resolve_canvas_preview_rgb(self, tex: TextureGraph, node: Node) -> RGB:
        """Resolves a best-effort RGB color for live Canvas brush preview."""
        for conn in tex.connections:
            if conn.to_node_id == node.id and conn.to_port.lower() == "color":
                src = tex.nodes.get(conn.from_node_id)
                if src is not None:
                    if src.node_type == "PaletteColor":
                        return resolve_palette_color_params(src.params, self.project.palettes)
                    raw_src = src.params.get("color")
                    if isinstance(raw_src, (list, tuple)) and len(raw_src) == 3:
                        return (int(raw_src[0]), int(raw_src[1]), int(raw_src[2]))
        raw = node.params.get("color", (235, 240, 250))
        if isinstance(raw, (list, tuple)) and len(raw) == 3:
            return (int(raw[0]), int(raw[1]), int(raw[2]))
        return (235, 240, 250)

    def _begin_canvas_stroke(self, screen_pos: Tuple[int, int]) -> bool:
        """Starts a new non-destructive brush stroke on the selected Canvas node."""
        node = self.get_selected_canvas_node()
        canvas_rect = self.get_center_canvas_rect()
        if node is None or canvas_rect is None:
            return False
        if not canvas_rect.collidepoint(screen_pos):
            return False
        uv = self.screen_to_canvas_uv(screen_pos[0], screen_pos[1], clamp=True)
        if uv is None:
            return False

        self._canvas_stroke_pre_snapshot = self.capture_project_snapshot()
        brush_size = max(0.005, min(0.50, float(node.params.get("brush_size", 0.05))))
        mode = "erase" if self.canvas_brush_mode == "erase" else "paint"
        stroke: Dict[str, Any] = {
            "points": [[round(uv[0], 5), round(uv[1], 5)]],
            "size": round(brush_size, 5),
            "mode": mode,
        }
        strokes = node.params.get("strokes")
        if not isinstance(strokes, list):
            strokes = list(strokes) if strokes else []
            node.params["strokes"] = strokes
        strokes.append(stroke)
        self.painting_canvas_stroke = (node.id, stroke)
        return True

    def _extend_canvas_stroke(self, screen_pos: Tuple[int, int]) -> None:
        """Appends a new point to the active Canvas brush stroke."""
        if self.painting_canvas_stroke is None:
            return
        _nid, stroke = self.painting_canvas_stroke
        uv = self.screen_to_canvas_uv(screen_pos[0], screen_pos[1], clamp=False)
        if uv is None:
            return
        pts: List[List[float]] = stroke["points"]
        if pts:
            du = uv[0] - pts[-1][0]
            dv = uv[1] - pts[-1][1]
            # Avoid cluttering with identical sub-pixel points
            if du * du + dv * dv < 1e-6:
                return
        pts.append([round(uv[0], 5), round(uv[1], 5)])

    def _finish_canvas_stroke(self) -> None:
        """Commits the active Canvas stroke, records undo history, and triggers graph rebuild."""
        if self.painting_canvas_stroke is None:
            return
        _nid, stroke = self.painting_canvas_stroke
        self.painting_canvas_stroke = None
        pre_snap = self._canvas_stroke_pre_snapshot
        self._canvas_stroke_pre_snapshot = None

        if pre_snap is not None and self._snapshots_differ(pre_snap, self.project.to_dict()):
            label = "Erase Canvas" if stroke.get("mode") == "erase" else "Paint Canvas"
            self.push_undo_snapshot(label, pre_snap)

        if self.project.active_texture is not None:
            self.trigger_active_rebuild(fast_preview_first=False)

    def action_canvas_undo_stroke(self, node: Optional[Node] = None) -> bool:
        """Removes the last brush stroke from the selected Canvas node."""
        target = node or self.get_selected_canvas_node()
        if target is None:
            return False
        strokes = target.params.get("strokes")
        if not isinstance(strokes, list) or not strokes:
            return False
        self.push_undo_snapshot("Undo Canvas Stroke")
        strokes.pop()
        self.trigger_active_rebuild(fast_preview_first=False)
        self.set_toast(f"Removed last stroke ({len(strokes)} remaining).")
        return True

    def action_canvas_clear(self, node: Optional[Node] = None) -> bool:
        """Clears all stored brush strokes on the selected Canvas node."""
        target = node or self.get_selected_canvas_node()
        if target is None:
            return False
        strokes = target.params.get("strokes")
        if not isinstance(strokes, list) or not strokes:
            return False
        self.push_undo_snapshot("Clear Canvas")
        target.params["strokes"] = []
        self.trigger_active_rebuild(fast_preview_first=False)
        self.set_toast("Cleared all canvas strokes.")
        return True

    def render_center_viewport(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        r = self.rect_center_view
        pygame.draw.rect(self.screen, BG_DARK, r)
        old_clip = self.screen.get_clip()
        self.screen.set_clip(r)

        tex = self.project.active_texture
        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []

        if tex is not None:
            disp_surf = self.texture_surfaces.get(tex.id)
            breadcrumb = tex.full_path.replace("/", " / ")
            cur_out_nd = tex.get_output_node() if tex else None
            if getattr(tex, "is_subgraph", False):
                out_lbl = "Subgraph Output"
            elif cur_out_nd and cur_out_nd.node_type == "TilesetOutput":
                out_lbl = "Tileset Output"
            else:
                out_lbl = "Final Output"
            view_label = f"{breadcrumb} ({out_lbl})"
            if self.preview_selected_node and tex.selected_node_id:
                node = tex.nodes.get(tex.selected_node_id)
                nthumb = self.node_thumbs.get((tex.id, tex.selected_node_id))
                if node and nthumb and node.node_type not in ("Output", "TilesetOutput", "SubGraphOutput"):
                    disp_surf = pygame.transform.smoothscale(nthumb, (tex.width, tex.height))
                    view_label = f"{breadcrumb} — Node: {node.title}"

            canvas_rect = self.get_center_canvas_rect()
            assert canvas_rect is not None
            draw_w, draw_h = canvas_rect.w, canvas_rect.h

            shadow_rect = canvas_rect.inflate(12, 12).move(0, 4)
            pygame.draw.rect(self.screen, (10, 11, 15), shadow_rect, border_radius=4)

            if disp_surf is not None:
                if disp_surf.get_flags() & pygame.SRCALPHA:
                    chk = pygame.transform.scale(self.checker_surf, (draw_w, draw_h))
                    self.screen.blit(chk, canvas_rect.topleft)

                if self.tile_2x2:
                    half_w = max(8, draw_w // 2)
                    half_h = max(8, draw_h // 2)
                    tile_surf = pygame.transform.smoothscale(disp_surf, (half_w, half_h))
                    self.screen.blit(tile_surf, (canvas_rect.x, canvas_rect.y))
                    self.screen.blit(tile_surf, (canvas_rect.x + half_w, canvas_rect.y))
                    self.screen.blit(tile_surf, (canvas_rect.x, canvas_rect.y + half_h))
                    self.screen.blit(tile_surf, (canvas_rect.x + half_w, canvas_rect.y + half_h))
                    pygame.draw.line(
                        self.screen,
                        (60, 70, 95),
                        (canvas_rect.centerx, canvas_rect.top),
                        (canvas_rect.centerx, canvas_rect.bottom),
                        1,
                    )
                    pygame.draw.line(
                        self.screen,
                        (60, 70, 95),
                        (canvas_rect.left, canvas_rect.centery),
                        (canvas_rect.right, canvas_rect.centery),
                        1,
                    )
                else:
                    scaled = pygame.transform.smoothscale(disp_surf, (draw_w, draw_h))
                    self.screen.blit(scaled, canvas_rect.topleft)

                # Slightly dim the texture when background worker is busy rebuilding
                if self.worker.is_busy:
                    dim_overlay = pygame.Surface((draw_w, draw_h), pygame.SRCALPHA)
                    dim_overlay.fill((0, 0, 0, 85))
                    self.screen.blit(dim_overlay, canvas_rect.topleft)
            else:
                chk = pygame.transform.scale(self.checker_surf, (draw_w, draw_h))
                self.screen.blit(chk, canvas_rect.topleft)
                wait_txt = self.font_md.render("Generating texture in background...", True, TEXT_MAIN)
                self.screen.blit(
                    wait_txt,
                    (canvas_rect.centerx - wait_txt.get_width() // 2, canvas_rect.centery - 10),
                )

            # Draw preview grid lines above the main image when a TilesetOutput node is selected
            sel_node = tex.nodes.get(tex.selected_node_id) if tex.selected_node_id else None
            if sel_node and sel_node.node_type == "TilesetOutput":
                tw, th, cols, rows = get_tile_dimensions(tex.width, tex.height, sel_node.params)
                grid_surf = pygame.Surface((draw_w, draw_h), pygame.SRCALPHA)
                scale_x = draw_w / float(tex.width)
                scale_y = draw_h / float(tex.height)

                # Vertical divider lines
                for c in range(1, cols):
                    gx = int(round(c * tw * scale_x))
                    if 0 < gx < draw_w:
                        pygame.draw.line(grid_surf, (15, 20, 30, 160), (gx - 1, 0), (gx - 1, draw_h), 1)
                        pygame.draw.line(grid_surf, (80, 200, 255, 220), (gx, 0), (gx, draw_h), 1)

                # Horizontal divider lines
                for r_idx in range(1, rows):
                    gy = int(round(r_idx * th * scale_y))
                    if 0 < gy < draw_h:
                        pygame.draw.line(grid_surf, (15, 20, 30, 160), (0, gy - 1), (draw_w, gy - 1), 1)
                        pygame.draw.line(grid_surf, (80, 200, 255, 220), (0, gy), (draw_w, gy), 1)

                # Outer boundary dividers if tiles don't cover full canvas width/height
                max_gx = int(round(cols * tw * scale_x))
                if 0 < max_gx < draw_w:
                    pygame.draw.line(grid_surf, (255, 140, 60, 200), (max_gx, 0), (max_gx, draw_h), 1)
                max_gy = int(round(rows * th * scale_y))
                if 0 < max_gy < draw_h:
                    pygame.draw.line(grid_surf, (255, 140, 60, 200), (0, max_gy), (draw_w, max_gy), 1)

                # Tile coordinate badges (e.g. 0,0) when cells are sufficiently large
                if tw * scale_x >= 44 and th * scale_y >= 28:
                    for r_idx in range(rows):
                        for c in range(cols):
                            lx = int(round(c * tw * scale_x)) + 4
                            ly = int(round(r_idx * th * scale_y)) + 3
                            tag_txt = self.font_sm.render(f"{c},{r_idx}", True, (215, 238, 255))
                            tag_bg = pygame.Rect(lx, ly, tag_txt.get_width() + 6, tag_txt.get_height() + 2)
                            pygame.draw.rect(grid_surf, (20, 26, 38, 190), tag_bg, border_radius=3)
                            grid_surf.blit(tag_txt, (lx + 3, ly + 1))

                self.screen.blit(grid_surf, canvas_rect.topleft)

            # Live brush stroke overlay when painting on a selected Canvas node
            if sel_node and sel_node.node_type == "Canvas":
                if (
                    self.painting_canvas_stroke is not None
                    and self.painting_canvas_stroke[0] == sel_node.id
                ):
                    active_stroke = self.painting_canvas_stroke[1]
                    pts_uv = active_stroke.get("points", [])
                    if pts_uv:
                        stroke_surf = pygame.Surface((draw_w, draw_h), pygame.SRCALPHA)
                        is_erase = active_stroke.get("mode") == "erase"
                        if is_erase:
                            draw_col = (240, 88, 88, 175)
                        else:
                            pr, pg, pb = self._resolve_canvas_preview_rgb(tex, sel_node)
                            draw_col = (pr, pg, pb, 230)
                        s_size = float(active_stroke.get("size", sel_node.params.get("brush_size", 0.05)))
                        tile_scale = 0.5 if self.tile_2x2 else 1.0
                        sub_w = draw_w * tile_scale
                        sub_h = draw_h * tile_scale
                        rad = max(1, int(round(s_size * 0.5 * min(sub_w, sub_h))))
                        diam = max(1, rad * 2)

                        tile_origins = (
                            [(0.0, 0.0), (sub_w, 0.0), (0.0, sub_h), (sub_w, sub_h)]
                            if self.tile_2x2
                            else [(0.0, 0.0)]
                        )
                        wrap_enabled = bool(sel_node.params.get("tile_wrap", False))
                        wrap_offsets = (
                            [
                                (ox * sub_w, oy * sub_h)
                                for oy in (-1, 0, 1)
                                for ox in (-1, 0, 1)
                            ]
                            if wrap_enabled
                            else [(0.0, 0.0)]
                        )
                        for tx_o, ty_o in tile_origins:
                            for wx_o, wy_o in wrap_offsets:
                                pts_px = [
                                    (
                                        int(round(p[0] * sub_w + tx_o + wx_o)),
                                        int(round(p[1] * sub_h + ty_o + wy_o)),
                                    )
                                    for p in pts_uv
                                ]
                                if len(pts_px) >= 2:
                                    pygame.draw.lines(stroke_surf, draw_col, False, pts_px, diam)
                                for px, py in pts_px:
                                    pygame.draw.circle(stroke_surf, draw_col, (px, py), rad)
                        self.screen.blit(stroke_surf, canvas_rect.topleft)

            border_col = (48, 208, 184) if (sel_node and sel_node.node_type == "Canvas") else BORDER_SUBTLE
            pygame.draw.rect(
                self.screen,
                border_col,
                canvas_rect,
                width=2 if (sel_node and sel_node.node_type == "Canvas") else 1,
            )

            # Top-left Viewport HUD pill with full directory path
            hud_str = f"{view_label}  •  {tex.width}×{tex.height}px  •  Zoom {int(self.preview_zoom * 100)}%"
            if sel_node and sel_node.node_type == "TilesetOutput":
                tw, th, cols, rows = get_tile_dimensions(tex.width, tex.height, sel_node.params)
                hud_str += f"  •  Tiles: {cols}×{rows} ({tw}×{th}px)"
            elif sel_node and sel_node.node_type == "Canvas":
                b_pct = float(sel_node.params.get("brush_size", 0.05)) * 100.0
                tool_lbl = "ERASE" if self.canvas_brush_mode == "erase" else "BRUSH"
                hud_str += f"  •  {tool_lbl} {b_pct:.1f}%"
            if self.tile_2x2:
                hud_str += "  •  2×2 Tiled"
            hud_txt = self.font_sm.render(hud_str, True, TEXT_MAIN)
            hud_rect = pygame.Rect(r.x + 12, r.y + 10, hud_txt.get_width() + 20, 24)
            pygame.draw.rect(self.screen, (24, 27, 36), hud_rect, border_radius=12)
            pygame.draw.rect(self.screen, border_col if (sel_node and sel_node.node_type == "Canvas") else BORDER_SUBTLE, hud_rect, width=1, border_radius=12)
            self.screen.blit(hud_txt, (hud_rect.x + 10, hud_rect.y + 3))

            btn_reset = pygame.Rect(r.right - 88, r.y + 10, 76, 24)
            self.draw_button(btn_reset, "Reset View")

            def _reset_view() -> None:
                self.preview_zoom = 1.0
                self.preview_pan = [0.0, 0.0]

            buttons.append((btn_reset, _reset_view))

            # Quick Canvas tool buttons in top-right of viewport when Canvas is selected
            if sel_node and sel_node.node_type == "Canvas":
                btn_clear_vp = pygame.Rect(btn_reset.x - 58, r.y + 10, 52, 24)
                btn_erase_vp = pygame.Rect(btn_clear_vp.x - 58, r.y + 10, 52, 24)
                btn_brush_vp = pygame.Rect(btn_erase_vp.x - 58, r.y + 10, 52, 24)
                self.draw_button(
                    btn_brush_vp,
                    "Brush",
                    active=(self.canvas_brush_mode != "erase"),
                    accent=(42, 168, 148),
                )
                self.draw_button(
                    btn_erase_vp,
                    "Erase",
                    active=(self.canvas_brush_mode == "erase"),
                    accent=(196, 78, 78),
                )
                self.draw_button(btn_clear_vp, "Clear", accent=ACCENT_RED)
                buttons.append((btn_brush_vp, lambda: setattr(self, "canvas_brush_mode", "paint")))
                buttons.append((btn_erase_vp, lambda: setattr(self, "canvas_brush_mode", "erase")))
                buttons.append((btn_clear_vp, lambda nd=sel_node: self.action_canvas_clear(nd)))

                # Circular brush cursor preview when hovering inside the viewport
                if (
                    not self._has_blocking_popup_menu()
                    and not self.palettes_modal_open
                    and not self.render_jobs_modal_open
                    and not self.custom_size_modal_open
                    and canvas_rect.collidepoint(self.mouse_pos)
                    and not any(brect.collidepoint(self.mouse_pos) for brect, _ in buttons)
                ):
                    b_size = float(sel_node.params.get("brush_size", 0.05))
                    tile_scale = 0.5 if self.tile_2x2 else 1.0
                    cursor_r = max(2, int(round(b_size * 0.5 * min(draw_w * tile_scale, draw_h * tile_scale))))
                    mx, my = self.mouse_pos
                    ring_col = (255, 110, 110) if self.canvas_brush_mode == "erase" else (72, 235, 208)
                    pygame.draw.circle(self.screen, (12, 14, 18), (mx, my), cursor_r + 1, width=2)
                    pygame.draw.circle(self.screen, ring_col, (mx, my), cursor_r, width=1)
                    pygame.draw.circle(self.screen, ring_col, (mx, my), 1)

        # Status Toast at bottom of Center Viewport
        self.draw_toast(r)

        self.screen.set_clip(old_clip)
        return buttons

    def render_right_inspector(
        self,
    ) -> Tuple[
        List[Tuple[pygame.Rect, Callable[[], None]]],
        List[Tuple[str, ParamDef, pygame.Rect, Optional[int]]],
    ]:
        r = self.rect_right_panel
        pygame.draw.rect(self.screen, BG_PANEL, r)
        pygame.draw.line(self.screen, BORDER_DARK, (r.left, r.top), (r.left, r.bottom))

        old_clip = self.screen.get_clip()
        self.screen.set_clip(r)

        hdr = pygame.Rect(r.x + 1, r.y, r.w - 1, 32)
        pygame.draw.rect(self.screen, BG_PANEL_HEADER, hdr)
        title = self.font_bold.render("NODE INSPECTOR", True, TEXT_MAIN)
        self.screen.blit(title, (r.x + 12, r.y + 6))

        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        sliders: List[Tuple[str, ParamDef, pygame.Rect, Optional[int]]] = []
        float_param_targets: List[Tuple[str, ParamDef, pygame.Rect, pygame.Rect]] = []
        if not (self.text_edit and self.text_edit[0] == "node_param_float"):
            self.active_float_param_input_rect = None

        tex = self.project.active_texture
        if not tex or not tex.selected_node_id or tex.selected_node_id not in tex.nodes:
            empty_txt = self.font_sm.render("Select a node in the graph below.", True, TEXT_MUTED)
            self.screen.blit(empty_txt, (r.x + 16, r.y + 48))
            self.screen.set_clip(old_clip)
            return buttons, sliders

        node = tex.nodes[tex.selected_node_id]
        if self._last_inspected_node_id != node.id:
            self._last_inspected_node_id = node.id
            self.inspector_scroll = 0
        spec = NODE_SPECS[node.node_type]

        body_rect = pygame.Rect(r.x + 1, r.y + 32, r.w - 1, max(10, r.h - 32))
        self.screen.set_clip(body_rect)

        y = body_rect.y + 10 - self.inspector_scroll
        card_rect = pygame.Rect(r.x + 12, y, r.w - 24, 48)
        pygame.draw.rect(self.screen, (34, 38, 52), card_rect, border_radius=6)
        pygame.draw.rect(self.screen, spec.header_color, (card_rect.x, card_rect.y, 6, card_rect.h), border_radius=3)

        if self.text_edit and self.text_edit[0] == "node_title" and self.text_edit[1] == node.id:
            erect = pygame.Rect(card_rect.x + 14, card_rect.y + 6, card_rect.w - 24, 22)
            pygame.draw.rect(self.screen, BG_DARK, erect, border_radius=3)
            pygame.draw.rect(self.screen, ACCENT_BLUE, erect, width=1, border_radius=3)
            nt = self.font_bold.render(self.text_edit[2] + "|", True, TEXT_ACCENT)
            self.screen.blit(nt, (erect.x + 4, erect.y + 2))
        else:
            nt = self.font_bold.render(node.title, True, TEXT_MAIN)
            self.screen.blit(nt, (card_rect.x + 14, card_rect.y + 6))
            f2_lbl = self.font_sm.render("[F2]", True, TEXT_MUTED)
            self.screen.blit(f2_lbl, (card_rect.right - f2_lbl.get_width() - 10, card_rect.y + 8))

        sub = self.font_sm.render(f"{spec.category}  •  {spec.type_name}", True, TEXT_MUTED)
        self.screen.blit(sub, (card_rect.x + 14, card_rect.y + 26))
        y += 58

        for pdef in spec.params:
            val = node.params.get(pdef.name, pdef.default)

            if pdef.param_type in ("float", "int"):
                target_key = f"{node.id}:{pdef.name}"
                is_editing = (
                    self.text_edit is not None
                    and self.text_edit[0] == "node_param_float"
                    and self.text_edit[1] == target_key
                )

                lbl = self.font_sm.render(pdef.label, True, TEXT_MAIN)
                self.screen.blit(lbl, (r.x + 14, y))
                lbl_rect = pygame.Rect(r.x + 10, y - 3, lbl.get_width() + 8, 22)

                if is_editing:
                    cur_text = self.text_edit[2]
                    disp_text = cur_text + "|"
                    txt_w, _ = self.font_sm.size(disp_text)
                    input_w = max(70, min(140, max(txt_w + 14, 76)))
                    max_avail_w = max(50, r.right - 14 - (r.x + 14 + lbl.get_width() + 10))
                    input_w = min(input_w, max_avail_w)
                    input_rect = pygame.Rect(r.right - 14 - input_w, y - 2, input_w, 20)
                    self.active_float_param_input_rect = input_rect

                    # Draw text input box
                    self.draw_text_input(
                        input_rect,
                        cur_text,
                        caret=True,
                        selected_all=self.float_param_select_all,
                    )

                    val_rect = input_rect
                else:
                    if pdef.param_type == "int":
                        val_str = f"{int(val)}"
                    else:
                        f_val = float(val)
                        if round(f_val, 2) == f_val:
                            val_str = f"{f_val:.2f}"
                        elif round(f_val, 3) == f_val:
                            val_str = f"{f_val:.3f}"
                        elif round(f_val, 4) == f_val:
                            val_str = f"{f_val:.4f}"
                        else:
                            val_str = f"{f_val:.4g}"
                    v_surf = self.font_sm.render(val_str, True, TEXT_ACCENT)
                    v_pos = (r.right - 14 - v_surf.get_width(), y)
                    self.screen.blit(v_surf, v_pos)
                    val_rect = pygame.Rect(v_pos[0] - 6, y - 3, v_surf.get_width() + 12, 22)

                float_param_targets.append((node.id, pdef, lbl_rect, val_rect))
                y += 18

                bar_rect = pygame.Rect(r.x + 14, y, r.w - 28, 14)
                ratio = (float(val) - pdef.min_val) / max(1e-6, pdef.max_val - pdef.min_val)
                self.draw_slider(bar_rect, ratio)
                sliders.append((node.id, pdef, bar_rect, None))
                y += 22

            elif pdef.param_type == "bool":
                chk_rect = pygame.Rect(r.x + 14, y, r.w - 28, 24)
                is_on = bool(val)
                self.draw_button(
                    chk_rect,
                    f"{pdef.label}:  {'ON' if is_on else 'OFF'}",
                    active=is_on,
                )

                def make_bool_cb(nd: Node, pname: str, plbl: str, cur: bool) -> Callable[[], None]:
                    def _cb() -> None:
                        self.push_undo_snapshot(f"Toggle {plbl}")
                        nd.params[pname] = not cur
                        if pname == "enable_alpha":
                            nd.params["Alpha"] = not cur
                        elif pname == "Alpha":
                            nd.params["enable_alpha"] = not cur
                        self.trigger_active_rebuild(fast_preview_first=True)
                    return _cb

                buttons.append((chk_rect, make_bool_cb(node, pdef.name, pdef.label, is_on)))
                y += 30

            elif pdef.param_type == "choice":
                lbl = self.font_sm.render(pdef.label, True, TEXT_MUTED)
                self.screen.blit(lbl, (r.x + 14, y))
                y += 18
                btn_prev = pygame.Rect(r.x + 14, y, 28, 24)
                btn_next = pygame.Rect(r.right - 42, y, 28, 24)
                mid_rect = pygame.Rect(r.x + 46, y, r.w - 92, 24)
                pygame.draw.rect(self.screen, BG_DARK, mid_rect, border_radius=4)
                pygame.draw.rect(self.screen, BORDER_SUBTLE, mid_rect, width=1, border_radius=4)

                c_txt = self.font_sm.render(str(val), True, TEXT_MAIN)
                self.screen.blit(
                    c_txt,
                    (mid_rect.x + (mid_rect.w - c_txt.get_width()) // 2, mid_rect.y + 4),
                )
                self.draw_button(btn_prev, "<")
                self.draw_button(btn_next, ">")

                def make_choice_cb(nd: Node, pd: ParamDef, delta: int) -> Callable[[], None]:
                    def _cb() -> None:
                        self.push_undo_snapshot(f"Change {pd.label}")
                        cur_v = str(nd.params.get(pd.name, pd.default))
                        idx = pd.choices.index(cur_v) if cur_v in pd.choices else 0
                        nd.params[pd.name] = pd.choices[(idx + delta) % len(pd.choices)]
                        self.trigger_active_rebuild(fast_preview_first=True)
                    return _cb

                buttons.append((btn_prev, make_choice_cb(node, pdef, -1)))
                buttons.append((btn_next, make_choice_cb(node, pdef, 1)))
                y += 30

            elif pdef.param_type in ("string", "text", "str"):
                lbl = self.font_sm.render(pdef.label, True, TEXT_MAIN)
                self.screen.blit(lbl, (r.x + 14, y))
                y += 18

                box_rect = pygame.Rect(r.x + 14, y, r.w - 28, 24)
                target_key = f"{node.id}:{pdef.name}"
                is_editing_str = (
                    self.text_edit is not None
                    and self.text_edit[0] == "node_param_text"
                    and self.text_edit[1] == target_key
                )
                pygame.draw.rect(
                    self.screen,
                    (14, 18, 24) if is_editing_str else BG_DARK,
                    box_rect,
                    border_radius=4,
                )
                pygame.draw.rect(
                    self.screen,
                    BORDER_HIGHLIGHT if is_editing_str else BORDER_SUBTLE,
                    box_rect,
                    width=1,
                    border_radius=4,
                )

                cur_str = str(val if val is not None else "")
                disp_str = (self.text_edit[2] + "|") if is_editing_str else (cur_str or "(Empty text)")
                s_surf = self.font_sm.render(
                    disp_str[:34],
                    True,
                    TEXT_ACCENT if (is_editing_str or cur_str) else TEXT_MUTED,
                )
                self.screen.blit(s_surf, (box_rect.x + 6, box_rect.y + 4))

                def make_str_click_cb(nd: Node, pname: str, cur_v: str) -> Callable[[], None]:
                    def _cb() -> None:
                        self.text_edit = ("node_param_text", f"{nd.id}:{pname}", cur_v)

                    return _cb

                buttons.append((box_rect, make_str_click_cb(node, pdef.name, cur_str)))
                y += 30

            elif pdef.param_type in ("file_path", "image_file", "onnx_file", "glsl_file", "font_file"):
                lbl = self.font_sm.render(pdef.label, True, TEXT_MAIN)
                self.screen.blit(lbl, (r.x + 14, y))
                y += 18

                btn_browse_w = 68
                box_w = r.w - 28 - btn_browse_w - 6
                box_rect = pygame.Rect(r.x + 14, y, box_w, 24)
                btn_browse = pygame.Rect(box_rect.right + 6, y, btn_browse_w, 24)

                target_key = f"{node.id}:{pdef.name}"
                is_editing_path = (
                    self.text_edit is not None
                    and self.text_edit[0] == "node_param_path"
                    and self.text_edit[1] == target_key
                )
                if is_editing_path:
                    self.active_path_param_input_rect = box_rect
                pygame.draw.rect(
                    self.screen,
                    (14, 18, 24) if is_editing_path else BG_DARK,
                    box_rect,
                    border_radius=4,
                )
                pygame.draw.rect(
                    self.screen,
                    BORDER_HIGHLIGHT if is_editing_path else BORDER_SUBTLE,
                    box_rect,
                    width=1,
                    border_radius=4,
                )

                is_onnx_param = (
                    pdef.param_type == "onnx_file"
                    or "onnx" in pdef.name.lower()
                    or "onnx" in pdef.label.lower()
                    or "model" in pdef.name.lower()
                )
                is_glsl_param = (
                    pdef.param_type == "glsl_file"
                    or node.node_type in ("ShaderToy", "Shadertoy", "GLSLShader", "Shader")
                    or "glsl" in pdef.name.lower()
                    or "glsl" in pdef.label.lower()
                    or "shader" in pdef.name.lower()
                    or "shader" in pdef.label.lower()
                )
                is_font_param = (
                    pdef.param_type == "font_file"
                    or "font" in pdef.name.lower()
                    or "font" in pdef.label.lower()
                )
                cur_path = str(val or "")
                is_asset_ref = is_asset_url(cur_path)
                resolved_asset = self.project.get_asset(cur_path) if is_asset_ref else None
                if is_editing_path:
                    disp_txt = self.text_edit[2] + "|"
                    disp_col = TEXT_ACCENT
                elif is_asset_ref:
                    if resolved_asset is not None:
                        disp_txt = f"[Asset] {resolved_asset.name}"
                        disp_col = (110, 212, 188)
                    else:
                        disp_txt = "[Missing Asset]"
                        disp_col = ACCENT_RED
                elif cur_path:
                    disp_txt = Path(cur_path).name or cur_path
                    disp_col = TEXT_ACCENT
                elif is_onnx_param:
                    disp_txt = "(No model selected)"
                    disp_col = TEXT_MUTED
                elif is_glsl_param:
                    disp_txt = "(No shader selected)"
                    disp_col = TEXT_MUTED
                elif is_font_param:
                    disp_txt = "(System font preset)"
                    disp_col = TEXT_MUTED
                else:
                    disp_txt = "(No image selected)"
                    disp_col = TEXT_MUTED

                p_surf = self.font_sm.render(
                    disp_txt[:26],
                    True,
                    disp_col,
                )
                self.screen.blit(p_surf, (box_rect.x + 6, box_rect.y + 4))

                self.draw_button(btn_browse, "Browse...", accent=(56, 128, 168))

                def make_browse_cb(
                    nd: Node,
                    pname: str,
                    plbl: str,
                    onnx_mode: bool = False,
                    glsl_mode: bool = False,
                    font_mode: bool = False,
                ) -> Callable[[], None]:
                    def _browse_param_cb() -> None:
                        if onnx_mode:
                            expected_kind = "binary"
                            dialog_title = f"Select ONNX Model for {plbl}"
                            dialog_types = [
                                ("ONNX Model Files", "*.onnx"),
                                ("All Files", "*.*"),
                            ]
                        elif glsl_mode:
                            expected_kind = "text"
                            dialog_title = f"Select GLSL Shader for {plbl}"
                            dialog_types = [
                                ("GLSL Shader Files", "*.glsl;*.frag;*.fs;*.shader;*.txt"),
                                ("All Files", "*.*"),
                            ]
                        elif font_mode:
                            expected_kind = "font"
                            dialog_title = f"Select Font File for {plbl}"
                            dialog_types = [
                                ("Font Files", "*.ttf;*.otf;*.ttc;*.fon"),
                                ("All Files", "*.*"),
                            ]
                        else:
                            expected_kind = "image"
                            dialog_title = f"Select Image for {plbl}"
                            dialog_types = [
                                (
                                    "Image Files",
                                    "*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tga;*.tif;*.tiff;*.gif",
                                ),
                                ("All Files", "*.*"),
                            ]
                        self.action_open_asset_picker(
                            nd,
                            pname,
                            plbl,
                            expected_kind=expected_kind,
                            dialog_title=dialog_title,
                            dialog_types=dialog_types,
                        )

                    return _browse_param_cb

                def make_path_click_cb(nd: Node, pname: str, cur_v: str) -> Callable[[], None]:
                    def _path_click_cb() -> None:
                        self.text_edit = ("node_param_path", f"{nd.id}:{pname}", cur_v)

                    return _path_click_cb

                buttons.append((box_rect, make_path_click_cb(node, pdef.name, cur_path)))
                buttons.append(
                    (
                        btn_browse,
                        make_browse_cb(
                            node, pdef.name, pdef.label, is_onnx_param, is_glsl_param, is_font_param
                        ),
                    )
                )
                y += 30

            elif pdef.param_type == "color":
                col: RGB = tuple(val)  # type: ignore
                lbl = self.font_sm.render(pdef.label, True, TEXT_MAIN)
                self.screen.blit(lbl, (r.x + 14, y))
                swatch = pygame.Rect(r.right - 58, y, 44, 16)
                pygame.draw.rect(self.screen, col, swatch, border_radius=3)
                pygame.draw.rect(self.screen, BORDER_SUBTLE, swatch, width=1, border_radius=3)
                y += 20

                ch_names = ("R", "G", "B")
                ch_cols = ((220, 75, 75), (75, 195, 105), (75, 140, 235))
                for ch_i in range(3):
                    clbl = self.font_sm.render(ch_names[ch_i], True, ch_cols[ch_i])
                    self.screen.blit(clbl, (r.x + 16, y - 2))
                    cbar = pygame.Rect(r.x + 32, y + 2, r.w - 78, 10)
                    pygame.draw.rect(self.screen, BG_DARK, cbar, border_radius=5)
                    fw = int(cbar.w * (col[ch_i] / 255.0))
                    if fw > 0:
                        pygame.draw.rect(
                            self.screen,
                            ch_cols[ch_i],
                            (cbar.x, cbar.y, fw, cbar.h),
                            border_radius=5,
                        )
                    vtxt = self.font_sm.render(str(col[ch_i]), True, TEXT_MUTED)
                    self.screen.blit(vtxt, (r.right - 40, y - 2))
                    sliders.append((node.id, pdef, cbar, ch_i))
                    y += 15

                sx = r.x + 14
                for sw_col in PRESET_SWATCHES:
                    srect = pygame.Rect(sx, y + 2, 18, 14)
                    pygame.draw.rect(self.screen, sw_col, srect, border_radius=2)
                    pygame.draw.rect(self.screen, BORDER_DARK, srect, width=1, border_radius=2)

                    def make_swatch_cb(nd: Node, pname: str, plbl: str, scol: RGB) -> Callable[[], None]:
                        def _cb() -> None:
                            if tuple(nd.params.get(pname, ())) != scol:
                                self.push_undo_snapshot(f"Set {plbl}")
                                nd.params[pname] = scol
                                if pname == "alpha_color":
                                    nd.params["AlphaColor"] = scol
                                elif pname == "AlphaColor":
                                    nd.params["alpha_color"] = scol
                                self.trigger_active_rebuild(fast_preview_first=True)
                        return _cb

                    buttons.append((srect, make_swatch_cb(node, pdef.name, pdef.label, sw_col)))
                    sx += 23
                y += 20

                act_pal = self.project.active_palette
                if act_pal and act_pal.colors:
                    psx = r.x + 14
                    for pcol_item in act_pal.colors[:12]:
                        psrect = pygame.Rect(psx, y, 18, 14)
                        pygame.draw.rect(self.screen, pcol_item.color, psrect, border_radius=2)
                        pygame.draw.rect(self.screen, FOLDER_GOLD, psrect, width=1, border_radius=2)
                        buttons.append((psrect, make_swatch_cb(node, pdef.name, pdef.label, pcol_item.color)))
                        psx += 23
                    y += 20
                else:
                    y += 4

            elif pdef.param_type == "subgraph_ref":
                subgraphs = [
                    s
                    for s in self.project.textures
                    if getattr(s, "is_subgraph", False) and s.id != tex.id
                ]
                lbl = self.font_sm.render(f"{pdef.label}:", True, TEXT_MUTED)
                self.screen.blit(lbl, (r.x + 14, y))
                y += 18

                if not subgraphs:
                    no_s = self.font_sm.render("No subgraphs in project (+Sub to create).", True, TEXT_MUTED)
                    self.screen.blit(no_s, (r.x + 14, y))
                    y += 24
                else:
                    cur_sid = str(node.params.get(pdef.name, ""))
                    sub_idx = next(
                        (
                            i
                            for i, s in enumerate(subgraphs)
                            if s.id == cur_sid or s.name == cur_sid
                        ),
                        -1,
                    )
                    sel_sub = subgraphs[sub_idx] if sub_idx >= 0 else None

                    btn_prev_s = pygame.Rect(r.x + 14, y, 28, 24)
                    btn_next_s = pygame.Rect(r.right - 42, y, 28, 24)
                    mid_s = pygame.Rect(r.x + 46, y, r.w - 92, 24)
                    pygame.draw.rect(self.screen, BG_DARK, mid_s, border_radius=4)
                    pygame.draw.rect(self.screen, BORDER_SUBTLE, mid_s, width=1, border_radius=4)

                    s_disp = sel_sub.name[:20] if sel_sub is not None else "(Select Subgraph)"
                    s_txt = self.font_bold.render(
                        s_disp, True, TEXT_MAIN if sel_sub is not None else TEXT_MUTED
                    )
                    self.screen.blit(
                        s_txt,
                        (mid_s.x + (mid_s.w - s_txt.get_width()) // 2, mid_s.y + 3),
                    )
                    self.draw_button(btn_prev_s, "<")
                    self.draw_button(btn_next_s, ">")

                    def make_sub_cycle_cb(
                        nd: Node, pname: str, cur_i: int, delta: int
                    ) -> Callable[[], None]:
                        def _cb() -> None:
                            avail = [
                                s
                                for s in self.project.textures
                                if getattr(s, "is_subgraph", False) and s.id != tex.id
                            ]
                            if not avail:
                                return
                            self.push_undo_snapshot("Select Subgraph")
                            base_i = cur_i if cur_i >= 0 else (0 if delta < 0 else -1)
                            new_s = avail[(base_i + delta) % len(avail)]
                            nd.params[pname] = new_s.id
                            nd.params["subgraph"] = new_s.id
                            self.trigger_active_rebuild(fast_preview_first=False)

                        return _cb

                    buttons.append((btn_prev_s, make_sub_cycle_cb(node, pdef.name, sub_idx, -1)))
                    buttons.append((btn_next_s, make_sub_cycle_cb(node, pdef.name, sub_idx, 1)))
                    y += 30

                    for s_entry in subgraphs[:10]:
                        is_picked = sel_sub is not None and s_entry.id == sel_sub.id
                        row_r = pygame.Rect(r.x + 14, y, r.w - 28, 24)
                        bg_r = (46, 56, 82) if is_picked else (28, 32, 44)
                        pygame.draw.rect(self.screen, bg_r, row_r, border_radius=4)
                        pygame.draw.rect(
                            self.screen,
                            (96, 198, 224) if is_picked else BORDER_SUBTLE,
                            row_r,
                            width=1,
                            border_radius=4,
                        )
                        sn_surf = self.font_sm.render(
                            s_entry.name[:22],
                            True,
                            TEXT_MAIN if is_picked else TEXT_MUTED,
                        )
                        self.screen.blit(sn_surf, (row_r.x + 8, row_r.y + 4))

                        def make_pick_sub_cb(
                            nd: Node, pname: str, sid: str, sname: str
                        ) -> Callable[[], None]:
                            def _cb() -> None:
                                if nd.params.get(pname) != sid:
                                    self.push_undo_snapshot(f"Select {sname}")
                                    nd.params[pname] = sid
                                    nd.params["subgraph"] = sid
                                    self.trigger_active_rebuild(fast_preview_first=False)

                            return _cb

                        buttons.append(
                            (
                                row_r,
                                make_pick_sub_cb(node, pdef.name, s_entry.id, s_entry.name),
                            )
                        )
                        y += 27
                    y += 4

            elif pdef.param_type == "palette_ref":
                pals = self.project.palettes
                lbl = self.font_sm.render("Palette:", True, TEXT_MUTED)
                self.screen.blit(lbl, (r.x + 14, y))
                y += 18

                if not pals:
                    no_p = self.font_sm.render("No palettes in project.", True, TEXT_MUTED)
                    self.screen.blit(no_p, (r.x + 14, y))
                    y += 24
                else:
                    cur_pid = str(node.params.get("palette_id", ""))
                    pal_idx = next(
                        (i for i, p in enumerate(pals) if p.id == cur_pid or p.name == cur_pid),
                        0,
                    )
                    sel_pal = pals[pal_idx]

                    btn_prev_p = pygame.Rect(r.x + 14, y, 28, 24)
                    btn_next_p = pygame.Rect(r.right - 42, y, 28, 24)
                    mid_p = pygame.Rect(r.x + 46, y, r.w - 92, 24)
                    pygame.draw.rect(self.screen, BG_DARK, mid_p, border_radius=4)
                    pygame.draw.rect(self.screen, BORDER_SUBTLE, mid_p, width=1, border_radius=4)

                    p_txt = self.font_bold.render(sel_pal.name[:20], True, TEXT_MAIN)
                    self.screen.blit(
                        p_txt,
                        (mid_p.x + (mid_p.w - p_txt.get_width()) // 2, mid_p.y + 3),
                    )
                    self.draw_button(btn_prev_p, "<")
                    self.draw_button(btn_next_p, ">")

                    def make_pal_cycle_cb(nd: Node, delta: int) -> Callable[[], None]:
                        def _cb() -> None:
                            if not self.project.palettes:
                                return
                            self.push_undo_snapshot("Change Node Palette")
                            new_p = self.project.palettes[(pal_idx + delta) % len(self.project.palettes)]
                            nd.params["palette_id"] = new_p.id
                            if new_p.colors and "color_name" in nd.params:
                                cur_cn = str(nd.params.get("color_name", ""))
                                matched = next((c for c in new_p.colors if c.name == cur_cn), new_p.colors[0])
                                nd.params["color_name"] = matched.name
                                nd.params["color"] = matched.color
                            self.trigger_active_rebuild(fast_preview_first=True)
                        return _cb

                    buttons.append((btn_prev_p, make_pal_cycle_cb(node, -1)))
                    buttons.append((btn_next_p, make_pal_cycle_cb(node, 1)))
                    y += 30

            elif pdef.param_type == "palette_color_ref":
                pals = self.project.palettes
                cur_pid = str(node.params.get("palette_id", ""))
                sel_pal = (
                    next((p for p in pals if p.id == cur_pid or p.name == cur_pid), pals[0])
                    if pals
                    else None
                )
                lbl = self.font_sm.render("Palette Color:", True, TEXT_MUTED)
                self.screen.blit(lbl, (r.x + 14, y))
                y += 18

                if sel_pal is None or not sel_pal.colors:
                    no_c = self.font_sm.render("Selected palette has no colors.", True, TEXT_MUTED)
                    self.screen.blit(no_c, (r.x + 14, y))
                    y += 24
                else:
                    cur_cname = str(node.params.get("color_name", ""))
                    c_idx = next(
                        (i for i, c in enumerate(sel_pal.colors) if c.name == cur_cname),
                        0,
                    )
                    sel_c = sel_pal.colors[c_idx]

                    # Prev/Next color selector bar
                    btn_prev_c = pygame.Rect(r.x + 14, y, 28, 24)
                    btn_next_c = pygame.Rect(r.right - 42, y, 28, 24)
                    mid_c = pygame.Rect(r.x + 46, y, r.w - 92, 24)
                    pygame.draw.rect(self.screen, BG_DARK, mid_c, border_radius=4)
                    pygame.draw.rect(self.screen, BORDER_SUBTLE, mid_c, width=1, border_radius=4)

                    c_txt = self.font_bold.render(sel_c.name[:18], True, TEXT_ACCENT)
                    self.screen.blit(
                        c_txt,
                        (mid_c.x + (mid_c.w - c_txt.get_width()) // 2, mid_c.y + 3),
                    )
                    self.draw_button(btn_prev_c, "<")
                    self.draw_button(btn_next_c, ">")

                    def make_col_cycle_cb(nd: Node, pal_obj: ProjectPalette, delta: int) -> Callable[[], None]:
                        def _cb() -> None:
                            if not pal_obj.colors:
                                return
                            self.push_undo_snapshot("Change Palette Color")
                            nxt_c = pal_obj.colors[(c_idx + delta) % len(pal_obj.colors)]
                            nd.params["palette_id"] = pal_obj.id
                            nd.params["color_name"] = nxt_c.name
                            nd.params["color"] = nxt_c.color
                            self.trigger_active_rebuild(fast_preview_first=True)
                        return _cb

                    buttons.append((btn_prev_c, make_col_cycle_cb(node, sel_pal, -1)))
                    buttons.append((btn_next_c, make_col_cycle_cb(node, sel_pal, 1)))
                    y += 30

                    # Clickable list of all colors in this palette
                    for pcol_entry in sel_pal.colors[:10]:
                        is_picked = pcol_entry.name == sel_c.name
                        row_r = pygame.Rect(r.x + 14, y, r.w - 28, 24)
                        bg_r = (46, 56, 82) if is_picked else (28, 32, 44)
                        pygame.draw.rect(self.screen, bg_r, row_r, border_radius=4)
                        pygame.draw.rect(
                            self.screen,
                            FOLDER_GOLD if is_picked else BORDER_SUBTLE,
                            row_r,
                            width=1,
                            border_radius=4,
                        )
                        sw_box = pygame.Rect(row_r.x + 4, row_r.y + 3, 24, 18)
                        pygame.draw.rect(self.screen, pcol_entry.color, sw_box, border_radius=3)
                        pygame.draw.rect(self.screen, BORDER_DARK, sw_box, width=1, border_radius=3)

                        cn_surf = self.font_sm.render(
                            pcol_entry.name[:18], True, TEXT_MAIN if is_picked else TEXT_MUTED
                        )
                        self.screen.blit(cn_surf, (sw_box.right + 8, row_r.y + 4))
                        hx_surf = self.font_sm.render(f"#{pcol_entry.hex_value}", True, TEXT_ACCENT)
                        self.screen.blit(hx_surf, (row_r.right - hx_surf.get_width() - 6, row_r.y + 4))

                        def make_pick_pcol_cb(
                            nd: Node, pid: str, cname: str, crgb: RGB
                        ) -> Callable[[], None]:
                            def _cb() -> None:
                                if (
                                    nd.params.get("palette_id") != pid
                                    or nd.params.get("color_name") != cname
                                    or tuple(nd.params.get("color", ())) != crgb
                                ):
                                    self.push_undo_snapshot(f"Pick {cname}")
                                    nd.params["palette_id"] = pid
                                    nd.params["color_name"] = cname
                                    nd.params["color"] = crgb
                                    self.trigger_active_rebuild(fast_preview_first=True)
                            return _cb

                        buttons.append(
                            (
                                row_r,
                                make_pick_pcol_cb(node, sel_pal.id, pcol_entry.name, pcol_entry.color),
                            )
                        )
                        y += 27
                    y += 4

            elif pdef.param_type == "palette_resolved_rgb":
                resolved_rgb = resolve_palette_color_params(node.params, self.project.palettes)
                node.params["color"] = resolved_rgb
                hex_str = rgb_to_hex(resolved_rgb)
                out_box = pygame.Rect(r.x + 14, y, r.w - 28, 30)
                pygame.draw.rect(self.screen, (24, 28, 38), out_box, border_radius=5)
                pygame.draw.rect(self.screen, BORDER_SUBTLE, out_box, width=1, border_radius=5)
                sw = pygame.Rect(out_box.x + 5, out_box.y + 4, 38, 22)
                pygame.draw.rect(self.screen, resolved_rgb, sw, border_radius=3)
                pygame.draw.rect(self.screen, BORDER_HIGHLIGHT, sw, width=1, border_radius=3)
                info_s = self.font_sm.render(
                    f"Output: #{hex_str}  ({resolved_rgb[0]}, {resolved_rgb[1]}, {resolved_rgb[2]})",
                    True,
                    TEXT_MAIN,
                )
                self.screen.blit(info_s, (sw.right + 8, out_box.y + 7))
                y += 36

                btn_open_pals = pygame.Rect(r.x + 14, y, r.w - 28, 24)
                self.draw_button(btn_open_pals, "Open Palettes Manager...", accent=(168, 102, 48))
                buttons.append((btn_open_pals, lambda: setattr(self, "palettes_modal_open", True)))
                y += 30

            elif pdef.param_type == "strokes":
                strokes_list = val if isinstance(val, list) else (list(val) if val else [])
                lbl = self.font_sm.render(f"Paint Tool  •  {len(strokes_list)} stroke(s)", True, TEXT_MAIN)
                self.screen.blit(lbl, (r.x + 14, y))
                y += 20

                half_w = (r.w - 34) // 2
                btn_paint = pygame.Rect(r.x + 14, y, half_w, 24)
                btn_erase = pygame.Rect(btn_paint.right + 6, y, half_w, 24)
                self.draw_button(
                    btn_paint,
                    "Brush",
                    active=(self.canvas_brush_mode != "erase"),
                    accent=(42, 168, 148),
                )
                self.draw_button(
                    btn_erase,
                    "Erase",
                    active=(self.canvas_brush_mode == "erase"),
                    accent=(196, 78, 78),
                )
                buttons.append((btn_paint, lambda: setattr(self, "canvas_brush_mode", "paint")))
                buttons.append((btn_erase, lambda: setattr(self, "canvas_brush_mode", "erase")))
                y += 30

                btn_undo_s = pygame.Rect(r.x + 14, y, half_w, 24)
                btn_clear_s = pygame.Rect(btn_undo_s.right + 6, y, half_w, 24)
                self.draw_button(btn_undo_s, "Undo Stroke")
                self.draw_button(btn_clear_s, "Clear Canvas", accent=ACCENT_RED)
                buttons.append((btn_undo_s, lambda nd=node: self.action_canvas_undo_stroke(nd)))
                buttons.append((btn_clear_s, lambda nd=node: self.action_canvas_clear(nd)))
                y += 30

                hint = self.font_sm.render("LMB: Paint • RMB: Pan • [/]: Size", True, TEXT_MUTED)
                self.screen.blit(hint, (r.x + 14, y))
                y += 20

        if node.node_type == "ThemePalette":
            from texturang.nodes_paid import resolve_theme_palette_roles

            roles = resolve_theme_palette_roles(node.params, self.project.palettes)
            lbl_r = self.font_sm.render("Derived Church Material Roles:", True, TEXT_MUTED)
            self.screen.blit(lbl_r, (r.x + 14, y))
            y += 18
            role_items = [
                ("Stone Base", roles["stone_base"]),
                ("Stone Light", roles["stone_light"]),
                ("Stone Shadow", roles["stone_shadow"]),
                ("Stone Inlay", roles["stone_inlay"]),
                ("Wood Base", roles["wood_base"]),
                ("Wood Light", roles["wood_light"]),
                ("Wood Dark", roles["wood_dark"]),
                ("Ink Outline", roles["ink"]),
                ("Ink Soft", roles["ink_soft"]),
            ]
            for rname, rcol in role_items:
                row_r = pygame.Rect(r.x + 14, y, r.w - 28, 20)
                pygame.draw.rect(self.screen, (26, 30, 40), row_r, border_radius=4)
                pygame.draw.rect(self.screen, BORDER_SUBTLE, row_r, width=1, border_radius=4)
                sw_r = pygame.Rect(row_r.x + 4, row_r.y + 2, 22, 16)
                pygame.draw.rect(self.screen, rcol, sw_r, border_radius=3)
                pygame.draw.rect(self.screen, BORDER_DARK, sw_r, width=1, border_radius=3)
                rn_s = self.font_sm.render(rname, True, TEXT_MAIN)
                self.screen.blit(rn_s, (sw_r.right + 8, row_r.y + 2))
                hx_s = self.font_sm.render(f"#{rgb_to_hex(rcol)}", True, TEXT_ACCENT)
                self.screen.blit(hx_s, (row_r.right - hx_s.get_width() - 6, row_r.y + 2))
                y += 22
            y += 4
            btn_open_pals = pygame.Rect(r.x + 14, y, r.w - 28, 24)
            self.draw_button(btn_open_pals, "Open Palettes Manager...", accent=(168, 102, 48))
            buttons.append((btn_open_pals, lambda: setattr(self, "palettes_modal_open", True)))
            y += 28

        y += 6
        if "seed" in node.params:
            btn_seed = pygame.Rect(r.x + 14, y, r.w - 28, 26)
            self.draw_button(btn_seed, "🎲 Randomize Seed", accent=(56, 118, 178))

            def _rand_seed() -> None:
                self.push_undo_snapshot("Randomize Seed")
                node.params["seed"] = random.randint(1, 9999)
                self.trigger_active_rebuild(fast_preview_first=True)

            buttons.append((btn_seed, _rand_seed))
            y += 32

        if node.node_type not in ("Output", "TilesetOutput", "SubGraphInput", "SubGraphOutput"):
            btn_dup_n = pygame.Rect(r.x + 14, y, (r.w - 34) // 2, 26)
            btn_del_n = pygame.Rect(btn_dup_n.right + 6, y, (r.w - 34) // 2, 26)
            self.draw_button(btn_dup_n, "Duplicate Node")
            self.draw_button(btn_del_n, "Delete Node", accent=ACCENT_RED)

            def _dup_node() -> None:
                self.action_duplicate_node(node.id, tex)

            def _del_node() -> None:
                self.action_delete_node(node.id, tex)

            buttons.append((btn_dup_n, _dup_node))
            buttons.append((btn_del_n, _del_node))
            y += 34

        content_h = (y + self.inspector_scroll) - body_rect.y + 8
        self.inspector_max_scroll = max(0, content_h - body_rect.h)
        self.inspector_scroll = max(0, min(self.inspector_scroll, self.inspector_max_scroll))

        self.screen.set_clip(old_clip)
        clipped_buttons = [
            (brect.clip(body_rect), cb)
            for brect, cb in buttons
            if brect.clip(body_rect).w > 0 and brect.clip(body_rect).h > 0
        ]
        clipped_sliders = [
            (nid, pd, srect.clip(body_rect), ch)
            for nid, pd, srect, ch in sliders
            if srect.clip(body_rect).w > 0 and srect.clip(body_rect).h > 0
        ]
        self.ui_float_param_targets = [
            (nid, pd, lr.clip(body_rect), vr.clip(body_rect))
            for nid, pd, lr, vr in float_param_targets
            if lr.clip(body_rect).w > 0 or vr.clip(body_rect).w > 0
        ]
        if self.active_float_param_input_rect and (
            self.active_float_param_input_rect.clip(body_rect).w <= 0
            or self.active_float_param_input_rect.clip(body_rect).h <= 0
        ):
            self.active_float_param_input_rect = None
        return clipped_buttons, clipped_sliders

    # -----------------------------------------------------------------------
    # Time Strip (Timeline) & FPS
    # -----------------------------------------------------------------------

    TIMELINE_MIN_ZOOM_S = 1.0
    TIMELINE_MAX_ZOOM_S = 30.0
    TIMELINE_INFO_W = 290  # Left info block width (aligned with the Node Library)
    TIMELINE_ZOOM_W = 118  # Right zoom-controls block width

    def _sync_fps_from_project(self) -> None:
        """Propagates the project FPS to the background worker and the toolbar input."""
        self.worker.fps = self.project.fps
        if not self.fps_input_focused:
            self.fps_input_str = str(self.project.fps)

    def snap_time(self, t: float) -> float:
        """Snaps a time (seconds) to the 1 / FPS frame grid, clamped to t >= 0."""
        fps = max(1, int(self.project.fps))
        return max(0, int(round(float(t) * fps))) / float(fps)

    def set_timeline_time(self, t: float, fast_preview_first: bool = True) -> None:
        """Sets the active texture graph's time (frame-snapped) and triggers a rebuild."""
        tex = self.project.active_texture
        if tex is None:
            return
        new_t = self.snap_time(t)
        if abs(new_t - tex.time) < 1e-9:
            return
        tex.time = new_t
        self.trigger_active_rebuild(fast_preview_first=fast_preview_first)

    def step_timeline_frames(self, delta_frames: int) -> None:
        tex = self.project.active_texture
        if tex is None:
            return
        self.set_timeline_time(tex.time + delta_frames / float(self.project.fps))
        self._ensure_time_visible(self.project.active_texture.time)

    def _ensure_time_visible(self, t: float) -> None:
        if t < self.timeline_scroll_s:
            self.timeline_scroll_s = t
        elif t > self.timeline_scroll_s + self.timeline_zoom_s:
            self.timeline_scroll_s = t - self.timeline_zoom_s
        self.timeline_scroll_s = max(0.0, self.timeline_scroll_s)

    def zoom_timeline(self, factor: float, anchor_x: Optional[int] = None) -> None:
        """Zooms the visible time window (1s .. 30s), keeping the time under anchor_x fixed."""
        rr = self.timeline_ruler_rect
        old_zoom = self.timeline_zoom_s
        new_zoom = max(self.TIMELINE_MIN_ZOOM_S, min(self.TIMELINE_MAX_ZOOM_S, old_zoom * factor))
        if abs(new_zoom - old_zoom) < 1e-9:
            return
        if anchor_x is not None and rr.w > 0:
            ratio = max(0.0, min(1.0, (anchor_x - rr.x) / float(rr.w)))
        else:
            ratio = 0.5
        anchor_t = self.timeline_scroll_s + ratio * old_zoom
        self.timeline_zoom_s = new_zoom
        self.timeline_scroll_s = max(0.0, anchor_t - ratio * new_zoom)

    def scroll_timeline(self, delta_s: float) -> None:
        self.timeline_scroll_s = max(0.0, self.timeline_scroll_s + delta_s)

    def timeline_x_to_time(self, x: float) -> float:
        rr = self.timeline_ruler_rect
        if rr.w <= 0:
            return 0.0
        return self.timeline_scroll_s + (x - rr.x) / float(rr.w) * self.timeline_zoom_s

    def time_to_timeline_x(self, t: float) -> float:
        rr = self.timeline_ruler_rect
        return rr.x + (t - self.timeline_scroll_s) / self.timeline_zoom_s * rr.w

    def update_timeline_drag(self, mouse_x: int) -> None:
        """Sets time from mouse x, auto-scrolling the window when dragging past the edges."""
        rr = self.timeline_ruler_rect
        if rr.w <= 0:
            return
        px_per_s = rr.w / self.timeline_zoom_s
        if mouse_x > rr.right:
            self.scroll_timeline((mouse_x - rr.right) / px_per_s * 0.25)
        elif mouse_x < rr.x and self.timeline_scroll_s > 0.0:
            self.scroll_timeline(-(rr.x - mouse_x) / px_per_s * 0.25)
        clamped_x = max(rr.x, min(rr.right, mouse_x))
        self.set_timeline_time(self.timeline_x_to_time(clamped_x))

    def apply_fps_input(self) -> None:
        """Commits the toolbar FPS text input (clamped to 1..240)."""
        self.fps_input_focused = False
        try:
            new_fps = int(self.fps_input_str.strip())
        except ValueError:
            self.fps_input_str = str(self.project.fps)
            self.set_toast("Invalid FPS value.")
            return
        new_fps = max(1, min(240, new_fps))
        self.fps_input_str = str(new_fps)
        if new_fps == self.project.fps:
            return
        self.push_undo_snapshot(f"Set FPS {new_fps}")
        self.project.fps = new_fps
        self.worker.fps = new_fps
        # Re-snap every texture's time to the new frame grid and rebuild the active one
        for t in self.project.textures:
            t.time = self.snap_time(t.time)
        self.trigger_active_rebuild(fast_preview_first=True)
        self.set_toast(f"Timeline set to {new_fps} FPS")

    @staticmethod
    def _format_timecode(t: float, fps: int) -> str:
        frame = int(round(t * fps))
        secs = frame // fps
        sub = frame % fps
        return f"{secs // 60:02d}:{secs % 60:02d}:{sub:02d}"

    def render_timeline(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        """Renders the thin, zoomable time strip between the texture view and the node graph."""
        r = self.rect_timeline
        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        pygame.draw.rect(self.screen, (22, 25, 33), r)
        pygame.draw.line(self.screen, BORDER_DARK, (r.left, r.top), (r.right, r.top), 1)

        old_clip = self.screen.get_clip()
        self.screen.set_clip(r)

        tex = self.project.active_texture
        fps = max(1, int(self.project.fps))
        cur_t = tex.time if tex else 0.0

        # 1. Left info block: label, timecode, transport buttons
        info = pygame.Rect(r.x, r.y, min(self.TIMELINE_INFO_W, self.left_panel_w), r.h)
        pygame.draw.rect(self.screen, BG_PANEL_HEADER, info)
        pygame.draw.line(self.screen, BORDER_DARK, (info.right - 1, r.top), (info.right - 1, r.bottom))
        lbl = self.font_bold.render("TIME", True, TEXT_MUTED)
        self.screen.blit(lbl, (info.x + 10, r.centery - lbl.get_height() // 2))

        tc = self.font_bold.render(f"{cur_t:6.3f}s", True, TEXT_ACCENT)
        self.screen.blit(tc, (info.x + 50, r.y + 2))
        fr = self.font_sm.render(
            f"F {int(round(cur_t * fps))}  •  {self._format_timecode(cur_t, fps)}", True, TEXT_MUTED
        )
        self.screen.blit(fr, (info.x + 50, r.y + 17))

        bx = info.right - 4 - 3 * 30
        for text, cb in (
            ("|◀", lambda: (self.set_timeline_time(0.0), setattr(self, "timeline_scroll_s", 0.0))),
            ("◀", lambda: self.step_timeline_frames(-1)),
            ("▶", lambda: self.step_timeline_frames(1)),
        ):
            brect = pygame.Rect(bx, r.y + 6, 27, r.h - 12)
            self.draw_button(brect, text)
            buttons.append((brect, cb))
            bx += 30

        # 2. Right zoom block
        zoom = pygame.Rect(r.right - self.TIMELINE_ZOOM_W, r.y, self.TIMELINE_ZOOM_W, r.h)
        pygame.draw.rect(self.screen, BG_PANEL_HEADER, zoom)
        pygame.draw.line(self.screen, BORDER_DARK, (zoom.x, r.top), (zoom.x, r.bottom))
        btn_out = pygame.Rect(zoom.x + 6, r.y + 6, 24, r.h - 12)
        btn_in = pygame.Rect(zoom.right - 30, r.y + 6, 24, r.h - 12)
        self.draw_button(btn_out, "−")
        self.draw_button(btn_in, "+")
        z_txt = self.font_sm.render(f"{self.timeline_zoom_s:.1f}s".replace(".0s", "s"), True, TEXT_MAIN)
        self.screen.blit(z_txt, (zoom.centerx - z_txt.get_width() // 2, r.centery - z_txt.get_height() // 2))
        buttons.append((btn_out, lambda: self.zoom_timeline(1.5)))
        buttons.append((btn_in, lambda: self.zoom_timeline(1.0 / 1.5)))

        # 3. Ruler
        rr = pygame.Rect(info.right + 8, r.y + 1, max(40, zoom.x - info.right - 16), r.h - 1)
        self.timeline_ruler_rect = rr
        self.screen.set_clip(pygame.Rect(info.right, r.y, zoom.x - info.right, r.h))
        pygame.draw.rect(self.screen, (26, 29, 39), pygame.Rect(info.right, r.y + 1, zoom.x - info.right, r.h - 1))

        px_per_s = rr.w / self.timeline_zoom_s
        px_per_frame = px_per_s / fps
        major = 10.0
        for cand in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
            if cand * px_per_s >= 64:
                major = cand
                break
        t0 = self.timeline_scroll_s
        t1 = t0 + self.timeline_zoom_s

        # Frame (minor) ticks at 1/FPS granularity when there is room, else major/5
        minor = (1.0 / fps) if px_per_frame >= 5 else (major / 5.0 if major / 5.0 * px_per_s >= 7 else 0.0)
        if minor > 0:
            k = int(math.floor(t0 / minor))
            while True:
                tt = k * minor
                if tt > t1:
                    break
                x = int(self.time_to_timeline_x(tt))
                pygame.draw.line(self.screen, (52, 58, 76), (x, r.bottom - 6), (x, r.bottom - 1))
                k += 1

        k = int(math.floor(t0 / major))
        while True:
            tt = k * major
            if tt > t1 + major:
                break
            if tt >= 0:
                x = int(self.time_to_timeline_x(tt))
                pygame.draw.line(self.screen, (92, 102, 132), (x, r.bottom - 13), (x, r.bottom - 1))
                lbl_t = self.font_sm.render(f"{tt:g}s", True, TEXT_MUTED)
                self.screen.blit(lbl_t, (x + 3, r.y + 2))
            k += 1

        # Playhead cursor
        cx = int(self.time_to_timeline_x(cur_t))
        if rr.x - 8 <= cx <= rr.right + 8:
            if px_per_frame >= 3:
                fw = max(2, int(px_per_frame))
                pygame.draw.rect(self.screen, (54, 74, 118), pygame.Rect(cx, r.y + 1, fw, r.h - 1))
            pygame.draw.line(self.screen, ACCENT_BLUE, (cx, r.y + 1), (cx, r.bottom), 2)
            pygame.draw.polygon(
                self.screen, TEXT_ACCENT, [(cx - 6, r.y + 1), (cx + 6, r.y + 1), (cx, r.y + 9)]
            )

        self.screen.set_clip(old_clip)
        return buttons

    def record_recent_node_type(self, nt: str) -> None:
        """Records a node type as recently used, moving it to the top of the recent list."""
        if not nt or nt not in NODE_SPECS or nt in ("Output", "TilesetOutput", "SubGraphInput", "SubGraphOutput"):
            return
        if nt in self.recent_node_types:
            self.recent_node_types.remove(nt)
        self.recent_node_types.insert(0, nt)
        if len(self.recent_node_types) > 25:
            self.recent_node_types = self.recent_node_types[:25]

    def _sync_recent_nodes_from_project(self) -> None:
        """Populates recent_node_types from node types present in the project textures."""
        found: List[str] = []
        seen = set()
        for tex in self.project.textures:
            for nd in tex.nodes.values():
                if (
                    nd.node_type in NODE_SPECS
                    and nd.node_type not in ("Output", "TilesetOutput", "SubGraphInput", "SubGraphOutput")
                    and nd.node_type not in seen
                ):
                    found.append(nd.node_type)
                    seen.add(nd.node_type)
        default_starters = ["FBMNoise", "ColorRamp", "Blend", "InkedStoneGrid", "Levels", "DrawRectangle"]
        for d in default_starters:
            if d not in seen and d in NODE_SPECS:
                found.append(d)
                seen.add(d)
        for nt in reversed(found):
            self.record_recent_node_type(nt)

    def spawn_node_by_type(
        self,
        nt: str,
        gx: Optional[float] = None,
        gy: Optional[float] = None,
    ) -> Optional[Node]:
        """Spawns a node of type `nt` into the active texture graph (or selects Output)."""
        tex = self.project.active_texture
        if not tex or nt not in NODE_SPECS:
            return None

        if nt in ("SubGraphInput", "SubGraphOutput"):
            self.set_toast(f"Cannot add {nt} to a graph.")
            return None

        if nt in ("Output", "TilesetOutput"):
            if getattr(tex, "is_subgraph", False):
                self.set_toast(f"Cannot add {nt} to a subgraph.")
                return None
            cur_out = tex.get_output_node()
            if cur_out and cur_out.node_type == nt:
                tex.selected_node_id = cur_out.id
                self.ensure_node_visible(cur_out)
                self.tree_focus_kind = "texture"
                self.set_toast(f"Selected {cur_out.title} node.")
                return cur_out

            # The other output type is present or no output node exists yet.
            # Adding one automatically removes the other!
            self.record_recent_node_type(nt)
            if gx is None or gy is None:
                if cur_out is not None:
                    gx, gy = cur_out.x, cur_out.y
                else:
                    r = self.rect_graph_panel
                    cx, cy = self.screen_to_graph(r.centerx, r.centery)
                    step = (self._spawn_cascade_offset % 6) * 24 - 48
                    self._spawn_cascade_offset += 1
                    gx = cx - self.NODE_W * 0.5 + step
                    gy = cy - 60.0 + step

            spec = NODE_SPECS[nt]
            action_desc = f"Switch to {spec.type_name}" if cur_out else f"Add {spec.type_name}"
            self.push_undo_snapshot(action_desc)
            new_n = create_node(nt, gx, gy)
            tex.add_node(new_n)
            self.tree_focus_kind = "texture"
            self.trigger_active_rebuild(fast_preview_first=False)
            self.set_toast(f"Added {spec.type_name} ({spec.category})")
            return new_n

        self.record_recent_node_type(nt)

        if gx is None or gy is None:
            r = self.rect_graph_panel
            cx, cy = self.screen_to_graph(r.centerx, r.centery)
            step = (self._spawn_cascade_offset % 6) * 24 - 48
            self._spawn_cascade_offset += 1
            gx = cx - self.NODE_W * 0.5 + step
            gy = cy - 60.0 + step

        spec = NODE_SPECS[nt]
        self.push_undo_snapshot(f"Add {spec.type_name}")
        init_kwargs: Dict[str, Any] = {}
        if nt == "PaletteColor" and self.project.active_palette:
            act_p = self.project.active_palette
            init_kwargs["palette_id"] = act_p.id
            if act_p.colors:
                init_kwargs["color_name"] = act_p.colors[0].name
                init_kwargs["color"] = act_p.colors[0].color
        elif nt in ("ThemePalette", "Quantize") and self.project.active_palette:
            init_kwargs["palette_id"] = self.project.active_palette.id
        elif nt == "CallSubGraph":
            avail_subs = [
                s
                for s in self.project.textures
                if getattr(s, "is_subgraph", False) and s.id != tex.id
            ]
            if avail_subs:
                init_kwargs["subgraph_id"] = avail_subs[0].id

        new_n = create_node(nt, gx, gy, **init_kwargs)
        tex.add_node(new_n)
        self.tree_focus_kind = "texture"
        self.trigger_active_rebuild(fast_preview_first=False)
        self.set_toast(f"Added {spec.type_name} ({spec.category})")
        return new_n

    def get_filtered_node_library_groups(self) -> List[Tuple[str, List[Tuple[str, Any]]]]:
        """Returns available node types grouped by category and filtered by `node_lib_search_query`."""
        q = self.node_lib_search_query.strip().lower()
        cat_order = ["Generator", "Primitive", "Modifier", "Math", "Color", "Stylized", "Subgraph", "Output"]
        groups_map: Dict[str, List[Tuple[str, Any]]] = {}

        tex = self.project.active_texture
        is_sub = bool(tex and getattr(tex, "is_subgraph", False))
        for ntype, spec in NODE_SPECS.items():
            if ntype in ("SubGraphInput", "SubGraphOutput"):
                continue
            if is_sub and ntype in ("Output", "TilesetOutput"):
                continue
            if q:
                haystack = f"{ntype} {spec.type_name} {spec.category} {spec.edition}".lower()
                if q not in haystack:
                    continue
            groups_map.setdefault(spec.category, []).append((ntype, spec))

        ordered_cats = [c for c in cat_order if c in groups_map]
        for c in sorted(groups_map.keys()):
            if c not in ordered_cats:
                ordered_cats.append(c)

        return [(cat, groups_map[cat]) for cat in ordered_cats]

    def render_node_library(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        """Renders the lower-left scrollable Node Library with search bar and category groups."""
        r = self.rect_node_library
        pygame.draw.rect(self.screen, BG_PANEL, r)
        pygame.draw.line(self.screen, BORDER_DARK, (r.left, r.top), (r.right, r.top), 2)
        pygame.draw.line(self.screen, BORDER_DARK, (r.right - 1, r.top), (r.right - 1, r.bottom), 1)

        old_clip = self.screen.get_clip()
        self.screen.set_clip(r)

        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []

        # 1. Header bar
        hdr = pygame.Rect(r.x, r.y + 2, r.w - 1, 26)
        pygame.draw.rect(self.screen, BG_PANEL_HEADER, hdr)
        pygame.draw.line(self.screen, BORDER_DARK, (hdr.left, hdr.bottom - 1), (hdr.right, hdr.bottom - 1))

        groups = self.get_filtered_node_library_groups()
        total_matching = sum(len(items) for _, items in groups)
        is_sub = bool(self.project.active_texture and getattr(self.project.active_texture, "is_subgraph", False))
        total_all = sum(
            1
            for k in NODE_SPECS
            if k not in ("SubGraphInput", "SubGraphOutput")
            and not (is_sub and k in ("Output", "TilesetOutput"))
        )
        count_str = f"{total_matching}/{total_all}" if self.node_lib_search_query.strip() else f"{total_all}"

        title_surf = self.font_bold.render(f"NODE LIBRARY ({count_str})", True, TEXT_MAIN)
        self.screen.blit(title_surf, (r.x + 10, r.y + 5))

        # Collapse / Expand All toggle button in header
        all_cats = [cat for cat, _ in groups]
        any_open = any(cat not in self.node_lib_collapsed_cats for cat in all_cats)
        btn_toggle_cats = pygame.Rect(r.right - 72, r.y + 4, 62, 20)
        self.draw_button(btn_toggle_cats, "Collapse" if any_open else "Expand")

        def _toggle_all_cats() -> None:
            if any_open:
                for c in all_cats:
                    self.node_lib_collapsed_cats.add(c)
            else:
                self.node_lib_collapsed_cats.clear()

        buttons.append((btn_toggle_cats, _toggle_all_cats))

        # 2. Search bar above the list
        search_bar_area = pygame.Rect(r.x, hdr.bottom, r.w - 1, 34)
        pygame.draw.rect(self.screen, (26, 29, 39), search_bar_area)
        pygame.draw.line(
            self.screen,
            BORDER_DARK,
            (search_bar_area.left, search_bar_area.bottom - 1),
            (search_bar_area.right, search_bar_area.bottom - 1),
        )

        sbox = pygame.Rect(r.x + 8, search_bar_area.y + 5, r.w - 17, 24)
        self.node_lib_search_rect = sbox
        pygame.draw.rect(self.screen, BG_DARK, sbox, border_radius=5)
        pygame.draw.rect(
            self.screen,
            ACCENT_BLUE if self.node_lib_search_focused else BORDER_SUBTLE,
            sbox,
            width=2 if self.node_lib_search_focused else 1,
            border_radius=5,
        )

        # Magnifying glass icon drawn procedurally
        mg_cx, mg_cy = sbox.x + 12, sbox.centery - 1
        pygame.draw.circle(self.screen, TEXT_MUTED, (mg_cx, mg_cy), 4, width=1)
        pygame.draw.line(self.screen, TEXT_MUTED, (mg_cx + 3, mg_cy + 3), (mg_cx + 6, mg_cy + 6), 2)

        q_str = self.node_lib_search_query
        if self.node_lib_search_focused:
            disp_q = (q_str + "|") if len(q_str) <= 24 else ("…" + q_str[-23:] + "|")
            q_surf = self.font_sm.render(disp_q, True, TEXT_ACCENT)
        elif q_str:
            disp_q = q_str if len(q_str) <= 25 else ("…" + q_str[-24:])
            q_surf = self.font_sm.render(disp_q, True, TEXT_MAIN)
        else:
            q_surf = self.font_sm.render("Search nodes or categories...", True, TEXT_MUTED)
        self.screen.blit(q_surf, (sbox.x + 24, sbox.y + 4))

        def _focus_search() -> None:
            if self.text_edit is not None:
                self.commit_text_edit(apply_changes=True)
            self.node_lib_search_focused = True

        if q_str:
            clear_rect = pygame.Rect(sbox.right - 22, sbox.y + 3, 18, 18)
            hovered_clr = clear_rect.collidepoint(self.mouse_pos)
            pygame.draw.rect(
                self.screen,
                (64, 72, 98) if hovered_clr else (40, 45, 62),
                clear_rect,
                border_radius=4,
            )
            x_lbl = self.font_sm.render("×", True, TEXT_MAIN)
            self.screen.blit(
                x_lbl,
                (clear_rect.centerx - x_lbl.get_width() // 2, clear_rect.centery - x_lbl.get_height() // 2 - 1),
            )

            def _clear_search() -> None:
                self.node_lib_search_query = ""
                self.node_lib_scroll = 0

            buttons.append((clear_rect, _clear_search))
            sbox_click = pygame.Rect(sbox.x, sbox.y, sbox.w - 24, sbox.h)
            buttons.append((sbox_click, _focus_search))
        else:
            buttons.append((sbox, _focus_search))

        # 3. Scrollable Categorized Node List
        list_rect = pygame.Rect(r.x, search_bar_area.bottom, r.w - 1, r.bottom - search_bar_area.bottom)
        self.screen.set_clip(list_rect)

        cat_hdr_h = 24
        node_row_h = 26
        searching = bool(self.node_lib_search_query.strip())

        # Compute total content height for scroll clamping
        content_h = 8
        for cat, items in groups:
            content_h += cat_hdr_h + 2
            is_collapsed = (cat in self.node_lib_collapsed_cats) and not searching
            if not is_collapsed:
                content_h += len(items) * node_row_h + 4
        content_h += 8

        self.node_lib_max_scroll = max(0, content_h - list_rect.h)
        self.node_lib_scroll = max(0, min(self.node_lib_scroll, self.node_lib_max_scroll))

        cat_accent_colors: Dict[str, RGB] = {
            "Generator": (68, 132, 198),
            "Primitive": (48, 152, 168),
            "Modifier": (152, 102, 198),
            "Color": (198, 128, 68),
            "Stylized": (176, 86, 134),
            "Output": (64, 168, 108),
        }

        y = list_rect.y + 6 - self.node_lib_scroll
        content_w = list_rect.w - (14 if self.node_lib_max_scroll > 0 else 8)

        if not groups:
            empty_s = self.font_sm.render("No matching nodes found.", True, TEXT_MUTED)
            self.screen.blit(empty_s, (list_rect.x + 14, list_rect.y + 18))

        for cat, items in groups:
            is_collapsed = (cat in self.node_lib_collapsed_cats) and not searching
            crect = pygame.Rect(list_rect.x + 6, y, content_w - 4, cat_hdr_h - 2)

            if crect.bottom >= list_rect.top and crect.top <= list_rect.bottom:
                hov_cat = crect.collidepoint(self.mouse_pos) and list_rect.collidepoint(self.mouse_pos)
                pygame.draw.rect(
                    self.screen,
                    (40, 46, 64) if hov_cat else (31, 35, 48),
                    crect,
                    border_radius=4,
                )
                c_acc = cat_accent_colors.get(cat, ACCENT_BLUE)
                pygame.draw.rect(
                    self.screen,
                    c_acc,
                    (crect.x, crect.y, 4, crect.h),
                    border_top_left_radius=4,
                    border_bottom_left_radius=4,
                )
                arrow = "▶" if is_collapsed else "▼"
                clbl = self.font_bold.render(f"{arrow}  {cat}", True, TEXT_MAIN)
                self.screen.blit(clbl, (crect.x + 10, crect.y + 2))

                cnt_badge = self.font_sm.render(f"{len(items)}", True, TEXT_MUTED)
                self.screen.blit(cnt_badge, (crect.right - cnt_badge.get_width() - 8, crect.y + 3))

                def make_cat_toggle_cb(cat_name: str) -> Callable[[], None]:
                    def _cb() -> None:
                        if cat_name in self.node_lib_collapsed_cats:
                            self.node_lib_collapsed_cats.remove(cat_name)
                        else:
                            self.node_lib_collapsed_cats.add(cat_name)
                    return _cb

                clip_crect = crect.clip(list_rect)
                if clip_crect.h > 0:
                    buttons.append((clip_crect, make_cat_toggle_cb(cat)))

            y += cat_hdr_h + 2

            if not is_collapsed:
                for ntype, spec in items:
                    nrect = pygame.Rect(list_rect.x + 12, y, content_w - 10, node_row_h - 2)
                    if nrect.bottom >= list_rect.top and nrect.top <= list_rect.bottom:
                        hov_n = nrect.collidepoint(self.mouse_pos) and list_rect.collidepoint(self.mouse_pos)
                        pygame.draw.rect(
                            self.screen,
                            (48, 56, 78) if hov_n else (25, 28, 38),
                            nrect,
                            border_radius=4,
                        )
                        pygame.draw.rect(
                            self.screen,
                            BORDER_HIGHLIGHT if hov_n else BORDER_SUBTLE,
                            nrect,
                            width=1,
                            border_radius=4,
                        )

                        # Node header color indicator bar + dot
                        pygame.draw.rect(
                            self.screen,
                            spec.header_color,
                            (nrect.x, nrect.y, 5, nrect.h),
                            border_top_left_radius=4,
                            border_bottom_left_radius=4,
                        )
                        pygame.draw.circle(self.screen, spec.header_color, (nrect.x + 13, nrect.centery), 4)

                        max_chars = 18 if spec.edition == "paid" else 22
                        disp_name = (
                            spec.type_name
                            if len(spec.type_name) <= max_chars
                            else spec.type_name[: max_chars - 1] + "…"
                        )
                        nlbl = self.font_sm.render(
                            disp_name,
                            True,
                            TEXT_ACCENT if hov_n else TEXT_MAIN,
                        )
                        self.screen.blit(nlbl, (nrect.x + 22, nrect.y + 4))

                        if hov_n:
                            tex = self.project.active_texture
                            cur_out = tex.get_output_node() if tex else None
                            if ntype in ("Output", "TilesetOutput") and cur_out and cur_out.node_type == ntype:
                                act_lbl = "Select"
                            else:
                                act_lbl = "+ Add"
                            add_s = self.font_sm.render(act_lbl, True, TEXT_ACCENT)
                            self.screen.blit(add_s, (nrect.right - add_s.get_width() - 6, nrect.y + 4))
                        elif getattr(spec, "edition", "basic") == "paid":
                            pro_rect = pygame.Rect(nrect.right - 34, nrect.y + 4, 28, 16)
                            pygame.draw.rect(self.screen, (62, 48, 28), pro_rect, border_radius=3)
                            pygame.draw.rect(self.screen, FOLDER_GOLD, pro_rect, width=1, border_radius=3)
                            pro_s = self.font_sm.render("PRO", True, FOLDER_GOLD)
                            self.screen.blit(
                                pro_s,
                                (pro_rect.centerx - pro_s.get_width() // 2, pro_rect.y),
                            )

                        def make_lib_spawn_cb(node_key: str) -> Callable[[], None]:
                            def _cb() -> None:
                                self.spawn_node_by_type(node_key)
                            return _cb

                        clip_nrect = nrect.clip(list_rect)
                        if clip_nrect.h > 0:
                            buttons.append((clip_nrect, make_lib_spawn_cb(ntype)))

                    y += node_row_h
                y += 4

        # 4. Vertical scrollbar when content overflows
        self.draw_vertical_scrollbar(
            r.right - 7,
            list_rect.y + 3,
            list_rect.h - 6,
            self.node_lib_scroll,
            self.node_lib_max_scroll,
            list_rect.h,
            content_h,
        )

        self.screen.set_clip(old_clip)
        return buttons

    def render_bottom_node_graph(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        r = self.rect_graph_panel
        pygame.draw.rect(self.screen, BG_CANVAS, r)
        pygame.draw.line(self.screen, BORDER_DARK, (r.left, r.top), (r.right, r.top), 2)

        old_clip = self.screen.get_clip()
        self.screen.set_clip(r)

        grid_step = max(16, int(32 * self.graph_zoom))
        ox = int(self.graph_pan[0]) % grid_step
        oy = int(self.graph_pan[1] + 28) % grid_step
        for gx in range(r.left + ox, r.right, grid_step):
            pygame.draw.line(self.screen, (27, 30, 40), (gx, r.top + 28), (gx, r.bottom))
        for gy in range(r.top + 28 + oy, r.bottom, grid_step):
            pygame.draw.line(self.screen, (27, 30, 40), (r.left, gy), (r.right, gy))

        tex = self.project.active_texture
        if tex is not None:
            for conn in tex.connections:
                fn = tex.nodes.get(conn.from_node_id)
                tn = tex.nodes.get(conn.to_node_id)
                if not fn or not tn:
                    continue
                p0 = self.get_port_screen_pos(fn, conn.from_port, is_output=True)
                p3 = self.get_port_screen_pos(tn, conn.to_port, is_output=False)

                spec_f = NODE_SPECS[fn.node_type]
                port_def = next((p for p in spec_f.outputs if p.name == conn.from_port), None)
                wire_col = PORT_COLORS.get(port_def.port_type if port_def else "height", ACCENT_BLUE)
                is_hi = tex.selected_node_id in (fn.id, tn.id)
                draw_bezier(self.screen, p0, p3, (18, 20, 26), width=5)
                draw_bezier(
                    self.screen,
                    p0,
                    p3,
                    wire_col if is_hi else (int(wire_col[0] * 0.75), int(wire_col[1] * 0.75), int(wire_col[2] * 0.75)),
                    width=3 if is_hi else 2,
                )

            if self.connecting_wire is not None:
                fn_id, f_port = self.connecting_wire
                fn = tex.nodes.get(fn_id)
                if fn:
                    p0 = self.get_port_screen_pos(fn, f_port, is_output=True)
                    draw_bezier(self.screen, p0, self.mouse_pos, TEXT_ACCENT, width=3)

            for node in tex.nodes.values():
                self._render_single_node(tex, node)

            for cmt in tex.comments.values():
                if self.comment_edit is not None and self.comment_edit.get("comment_id") == cmt.id:
                    continue
                self._render_single_comment(cmt)

            if self.comment_edit is not None:
                self._render_comment_editor()

        ghdr = pygame.Rect(r.x, r.y, r.w, 28)
        pygame.draw.rect(self.screen, BG_PANEL_HEADER, ghdr)
        pygame.draw.line(self.screen, BORDER_DARK, (ghdr.left, ghdr.bottom - 1), (ghdr.right, ghdr.bottom - 1))

        path_label = tex.full_path.replace("/", " / ") if tex else ""
        g_title = self.font_bold.render(f"NODE GRAPH  —  {path_label}", True, TEXT_MAIN)
        self.screen.blit(g_title, (r.x + 12, r.y + 4))

        hint = self.font_sm.render(
            "Right-Click Node: Menu   •   Right-Click Canvas: Comment   •   [A]: Add Node   •   [Ctrl+V]: Paste   •   [F2]: Rename   •   [Del]: Delete   •   [F]: Frame All",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(hint, (r.x + 360, r.y + 6))

        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        btn_frame = pygame.Rect(r.right - 92, r.y + 3, 80, 22)
        self.draw_button(btn_frame, "Frame All")
        buttons.append((btn_frame, self.frame_all_nodes))

        self.screen.set_clip(old_clip)
        return buttons

    def _render_single_comment(self, cmt: GraphComment) -> None:
        crect = self.get_comment_screen_rect(cmt)
        bar_rect = self.get_comment_drag_bar_rect(cmt)
        is_dragging = self.dragging_comment_id == cmt.id
        hovered = (crect.collidepoint(self.mouse_pos) and self.comment_edit is None) or is_dragging
        bar_hovered = (
            bar_rect.inflate(4, 4).collidepoint(self.mouse_pos) and self.comment_edit is None
        ) or is_dragging
        col = cmt.color

        # Drop shadow
        pygame.draw.rect(
            self.screen,
            (10, 12, 16),
            crect.inflate(4, 4).move(0, 2),
            border_radius=6,
        )

        # Tinted background
        bg_col = (
            min(255, int(22 + col[0] * (0.28 if hovered else 0.20))),
            min(255, int(25 + col[1] * (0.28 if hovered else 0.20))),
            min(255, int(34 + col[2] * (0.28 if hovered else 0.20))),
        )
        pygame.draw.rect(self.screen, bg_col, crect, border_radius=5)

        # Left small padded drag bar inside the comment frame
        bar_col = (
            (min(255, col[0] + 40), min(255, col[1] + 40), min(255, col[2] + 40))
            if bar_hovered
            else col
        )
        bar_radius = max(2, int(3 * self.graph_zoom))
        pygame.draw.rect(
            self.screen,
            bar_col,
            bar_rect,
            border_radius=bar_radius,
        )
        # Subtle grip dots inside the drag bar
        if bar_rect.h >= 12 and bar_rect.w >= 6:
            dot_col = (18, 22, 30)
            cx = bar_rect.centerx
            cy = bar_rect.centery
            step_y = max(3, int(4 * self.graph_zoom))
            for dy in (-step_y, 0, step_y):
                if bar_rect.top + 2 <= cy + dy <= bar_rect.bottom - 2:
                    pygame.draw.circle(self.screen, dot_col, (cx, cy + dy), 1)

        border_col = (
            (min(255, col[0] + 45), min(255, col[1] + 45), min(255, col[2] + 45))
            if hovered
            else col
        )
        pygame.draw.rect(
            self.screen,
            border_col,
            crect,
            width=2 if hovered else 1,
            border_radius=5,
        )

        font = self.font_bold if self.graph_zoom >= 0.75 else self.font_sm
        txt_col = (
            min(255, int(195 + col[0] * 0.24)),
            min(255, int(200 + col[1] * 0.24)),
            min(255, int(210 + col[2] * 0.24)),
        )
        t_surf = font.render(cmt.text, True, txt_col)
        pad_x = max(8, int(10 * self.graph_zoom))
        self.screen.blit(
            t_surf,
            (bar_rect.right + pad_x, crect.y + (crect.h - t_surf.get_height()) // 2),
        )

    def _render_comment_editor(self) -> None:
        layout = self.get_comment_editor_layout()
        if layout is None or self.comment_edit is None:
            return
        card_rect, input_rect, swatch_rects, del_rect = layout
        cur_txt = str(self.comment_edit.get("text", ""))
        raw_col = self.comment_edit.get("color", self.last_comment_color)
        col: RGB = (int(raw_col[0]), int(raw_col[1]), int(raw_col[2]))

        # Drop shadow & container card
        pygame.draw.rect(
            self.screen,
            (8, 10, 14),
            card_rect.inflate(8, 8).move(0, 3),
            border_radius=7,
        )
        pygame.draw.rect(self.screen, (28, 32, 44), card_rect, border_radius=6)
        pygame.draw.rect(self.screen, col, card_rect, width=2, border_radius=6)

        # Text input box
        pygame.draw.rect(self.screen, BG_DARK, input_rect, border_radius=4)
        pygame.draw.rect(self.screen, col, input_rect, width=1, border_radius=4)

        disp_str = (cur_txt + "|") if cur_txt else "| (Type comment, Enter to save, Esc to cancel)"
        txt_color = TEXT_MAIN if cur_txt else TEXT_MUTED
        t_surf = (self.font_bold if cur_txt else self.font_sm).render(disp_str, True, txt_color)
        self.screen.blit(
            t_surf,
            (input_rect.x + 6, input_rect.y + (input_rect.h - t_surf.get_height()) // 2),
        )

        # Color picker swatches
        for sw_rect, sw_col in swatch_rects:
            is_sel = sw_col == col
            pygame.draw.rect(self.screen, sw_col, sw_rect, border_radius=4)
            pygame.draw.rect(
                self.screen,
                (255, 255, 255) if is_sel else BORDER_DARK,
                sw_rect,
                width=2 if is_sel else 1,
                border_radius=4,
            )

        if del_rect is not None:
            self.draw_button(del_rect, "Del", accent=ACCENT_RED)

    def _render_single_node(self, tex: TextureGraph, node: Node) -> None:
        spec = NODE_SPECS[node.node_type]
        nrect = self.get_node_screen_rect(node)
        is_sel = tex.selected_node_id == node.id

        pygame.draw.rect(
            self.screen,
            (12, 13, 18),
            nrect.inflate(6, 6).move(0, 3),
            border_radius=7,
        )

        pygame.draw.rect(
            self.screen,
            BG_NODE_SELECTED if is_sel else BG_NODE,
            nrect,
            border_radius=6,
        )

        hdr_h = max(16, int(self.NODE_HEADER_H * self.graph_zoom))
        hdr_rect = pygame.Rect(nrect.x, nrect.y, nrect.w, hdr_h)
        pygame.draw.rect(
            self.screen,
            spec.header_color,
            hdr_rect,
            border_top_left_radius=6,
            border_top_right_radius=6,
        )

        pygame.draw.rect(
            self.screen,
            BORDER_HIGHLIGHT if is_sel else BORDER_SUBTLE,
            nrect,
            width=2 if is_sel else 1,
            border_radius=6,
        )

        if self.text_edit and self.text_edit[0] == "node_title" and self.text_edit[1] == node.id:
            erect = pygame.Rect(hdr_rect.x + 4, hdr_rect.y + 2, max(24, hdr_rect.w - 8), max(14, hdr_h - 4))
            pygame.draw.rect(self.screen, BG_DARK, erect, border_radius=3)
            pygame.draw.rect(self.screen, ACCENT_BLUE, erect, width=1, border_radius=3)
            t_surf = self.font_bold.render(self.text_edit[2] + "|", True, TEXT_ACCENT)
            self.screen.blit(t_surf, (erect.x + 4, erect.y + max(0, (erect.h - t_surf.get_height()) // 2)))
        elif self.graph_zoom >= 0.55:
            t_surf = self.font_bold.render(node.title[:16], True, TEXT_MAIN)
            self.screen.blit(t_surf, (hdr_rect.x + 8, hdr_rect.y + max(1, (hdr_h - t_surf.get_height()) // 2)))

        thumb = self.node_thumbs.get((tex.id, node.id))
        tsize = int(self.NODE_THUMB_SIZE * self.graph_zoom)
        if tsize >= 20:
            t_rect = pygame.Rect(
                nrect.centerx - tsize // 2,
                nrect.bottom - tsize - int(8 * self.graph_zoom),
                tsize,
                tsize,
            )
            pygame.draw.rect(self.screen, BG_DARK, t_rect)
            if thumb is not None:
                scaled_t = pygame.transform.smoothscale(thumb, (tsize, tsize))
                self.screen.blit(scaled_t, t_rect.topleft)
            elif node.node_type == "PaletteColor":
                c_val = resolve_palette_color_params(node.params, self.project.palettes)
                pygame.draw.rect(self.screen, c_val, t_rect)
            pygame.draw.rect(self.screen, BORDER_SUBTLE, t_rect, width=1)

            if node.node_type == "PaletteColor" and self.graph_zoom >= 0.65:
                cname_str = str(node.params.get("color_name", ""))[:16]
                if cname_str:
                    clbl = self.font_sm.render(cname_str, True, TEXT_ACCENT)
                    self.screen.blit(
                        clbl,
                        (nrect.centerx - clbl.get_width() // 2, t_rect.top - clbl.get_height() - 2),
                    )
            elif node.node_type == "ConstantValue" and self.graph_zoom >= 0.65:
                v_str = f"{float(node.params.get('value', 0.5)):.2f}"
                vlbl = self.font_sm.render(v_str, True, TEXT_ACCENT)
                self.screen.blit(
                    vlbl,
                    (nrect.centerx - vlbl.get_width() // 2, t_rect.top - vlbl.get_height() - 2),
                )
            elif node.node_type == "Time" and self.graph_zoom >= 0.65:
                vlbl = self.font_sm.render(f"t={tex.time:.2f}s", True, TEXT_ACCENT)
                self.screen.blit(
                    vlbl,
                    (nrect.centerx - vlbl.get_width() // 2, t_rect.top - vlbl.get_height() - 2),
                )
            elif node.node_type == "CallSubGraph" and self.graph_zoom >= 0.65:
                sid = str(node.params.get("subgraph_id", ""))
                s_obj = next(
                    (
                        s
                        for s in self.project.textures
                        if getattr(s, "is_subgraph", False) and (s.id == sid or s.name == sid)
                    ),
                    None,
                )
                sname_str = (s_obj.name if s_obj is not None else "(None)")[:16]
                slbl = self.font_sm.render(sname_str, True, TEXT_ACCENT if s_obj else TEXT_MUTED)
                self.screen.blit(
                    slbl,
                    (nrect.centerx - slbl.get_width() // 2, t_rect.top - slbl.get_height() - 2),
                )

        port_r = max(4, int(5 * self.graph_zoom))
        for p in spec.inputs:
            px, py = self.get_port_screen_pos(node, p.name, is_output=False)
            pcol = PORT_COLORS.get(p.port_type, ACCENT_BLUE)
            pygame.draw.circle(self.screen, BG_DARK, (px, py), port_r + 2)
            pygame.draw.circle(self.screen, pcol, (px, py), port_r)
            if self.graph_zoom >= 0.65:
                plbl = self.font_sm.render(p.label, True, TEXT_MUTED)
                self.screen.blit(plbl, (px + port_r + 4, py - plbl.get_height() // 2))

        for p in spec.outputs:
            px, py = self.get_port_screen_pos(node, p.name, is_output=True)
            pcol = PORT_COLORS.get(p.port_type, ACCENT_BLUE)
            pygame.draw.circle(self.screen, BG_DARK, (px, py), port_r + 2)
            pygame.draw.circle(self.screen, pcol, (px, py), port_r)
            if self.graph_zoom >= 0.65:
                plbl = self.font_sm.render(p.label, True, TEXT_MUTED)
                self.screen.blit(plbl, (px - port_r - 4 - plbl.get_width(), py - plbl.get_height() // 2))

    def render_recent_nodes_panel(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        """Renders the lower-right panel listing most recently used node types for quick addition."""
        r = self.rect_recent_nodes
        pygame.draw.rect(self.screen, BG_PANEL, r)
        pygame.draw.line(self.screen, BORDER_DARK, (r.left, r.top), (r.right, r.top), 2)
        pygame.draw.line(self.screen, BORDER_DARK, (r.left, r.top), (r.left, r.bottom), 1)

        old_clip = self.screen.get_clip()
        self.screen.set_clip(r)

        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []

        # 1. Header bar
        hdr = pygame.Rect(r.x, r.y + 2, r.w - 1, 26)
        pygame.draw.rect(self.screen, BG_PANEL_HEADER, hdr)
        pygame.draw.line(self.screen, BORDER_DARK, (hdr.left, hdr.bottom - 1), (hdr.right, hdr.bottom - 1))

        count_str = f"{len(self.recent_node_types)}"
        title_surf = self.font_bold.render(f"RECENT NODES ({count_str})", True, TEXT_MAIN)
        self.screen.blit(title_surf, (r.x + 10, r.y + 5))

        # Clear button in header
        if self.recent_node_types:
            btn_clear = pygame.Rect(r.right - 56, r.y + 4, 48, 20)
            self.draw_button(btn_clear, "Clear")

            def _clear_recent() -> None:
                self.recent_node_types.clear()
                self.recent_nodes_scroll = 0

            buttons.append((btn_clear, _clear_recent))

        # 2. List of recent node types
        list_rect = pygame.Rect(r.x, hdr.bottom + 2, r.w - 1, r.h - (hdr.bottom - r.y) - 4)
        node_row_h = 28
        content_h = len(self.recent_node_types) * node_row_h + 12
        self.recent_nodes_max_scroll = max(0, content_h - list_rect.h)
        self.recent_nodes_scroll = max(0, min(self.recent_nodes_scroll, self.recent_nodes_max_scroll))

        y = list_rect.y + 6 - self.recent_nodes_scroll
        content_w = list_rect.w - (14 if self.recent_nodes_max_scroll > 0 else 8)

        if not self.recent_node_types:
            empty_s = self.font_sm.render("No recently used nodes.", True, TEXT_MUTED)
            hint_s = self.font_sm.render("Nodes you add or select will appear here.", True, TEXT_MUTED)
            self.screen.blit(empty_s, (list_rect.x + 14, list_rect.y + 16))
            self.screen.blit(hint_s, (list_rect.x + 14, list_rect.y + 34))

            btn_defaults = pygame.Rect(list_rect.x + 14, list_rect.y + 58, 140, 24)
            self.draw_button(btn_defaults, "Load Suggestions")

            def _load_defaults() -> None:
                self._sync_recent_nodes_from_project()

            buttons.append((btn_defaults, _load_defaults))
        else:
            for ntype in self.recent_node_types:
                spec = NODE_SPECS.get(ntype)
                if not spec:
                    continue
                nrect = pygame.Rect(list_rect.x + 6, y, content_w - 4, node_row_h - 2)
                if nrect.bottom >= list_rect.top and nrect.top <= list_rect.bottom:
                    hov_n = nrect.collidepoint(self.mouse_pos) and list_rect.collidepoint(self.mouse_pos)
                    pygame.draw.rect(
                        self.screen,
                        (48, 56, 78) if hov_n else (25, 28, 38),
                        nrect,
                        border_radius=4,
                    )
                    pygame.draw.rect(
                        self.screen,
                        BORDER_HIGHLIGHT if hov_n else BORDER_SUBTLE,
                        nrect,
                        width=1,
                        border_radius=4,
                    )

                    # Node header color indicator bar + dot
                    pygame.draw.rect(
                        self.screen,
                        spec.header_color,
                        (nrect.x, nrect.y, 5, nrect.h),
                        border_top_left_radius=4,
                        border_bottom_left_radius=4,
                    )
                    pygame.draw.circle(self.screen, spec.header_color, (nrect.x + 13, nrect.centery), 4)

                    disp_name = (
                        spec.type_name
                        if len(spec.type_name) <= 18
                        else spec.type_name[:17] + "…"
                    )
                    nlbl = self.font_sm.render(
                        disp_name,
                        True,
                        TEXT_ACCENT if hov_n else TEXT_MAIN,
                    )
                    self.screen.blit(nlbl, (nrect.x + 22, nrect.y + 4))

                    if hov_n:
                        add_s = self.font_sm.render("+ Add", True, TEXT_ACCENT)
                        self.screen.blit(add_s, (nrect.right - add_s.get_width() - 8, nrect.y + 4))
                    else:
                        is_pro = getattr(spec, "edition", "basic") == "paid"
                        right_offset = 8
                        if is_pro:
                            pro_rect = pygame.Rect(nrect.right - 34, nrect.y + 4, 28, 16)
                            pygame.draw.rect(self.screen, (62, 48, 28), pro_rect, border_radius=3)
                            pygame.draw.rect(self.screen, FOLDER_GOLD, pro_rect, width=1, border_radius=3)
                            pro_s = self.font_sm.render("PRO", True, FOLDER_GOLD)
                            self.screen.blit(
                                pro_s,
                                (pro_rect.centerx - pro_s.get_width() // 2, pro_rect.y),
                            )
                            right_offset = 38

                        cat_s = self.font_sm.render(spec.category, True, TEXT_MUTED)
                        self.screen.blit(cat_s, (nrect.right - right_offset - cat_s.get_width(), nrect.y + 4))

                    def make_spawn_cb(node_key: str) -> Callable[[], None]:
                        def _cb() -> None:
                            self.spawn_node_by_type(node_key)
                        return _cb

                    clip_nrect = nrect.clip(list_rect)
                    if clip_nrect.h > 0:
                        buttons.append((clip_nrect, make_spawn_cb(ntype)))

                y += node_row_h

        # 3. Vertical scrollbar when content overflows
        self.draw_vertical_scrollbar(
            r.right - 7,
            list_rect.y + 3,
            list_rect.h - 6,
            self.recent_nodes_scroll,
            self.recent_nodes_max_scroll,
            list_rect.h,
            content_h,
        )

        self.screen.set_clip(old_clip)
        return buttons

    # -----------------------------------------------------------------------
    # Add Node Context Menu & Tree Drag Badge
    # -----------------------------------------------------------------------

    def toggle_file_menu(self) -> None:
        self.file_menu_open = not self.file_menu_open
        if self.file_menu_open:
            self.add_node_menu = None
            self.tree_context_menu = None
            self.node_context_menu = None

    def render_file_menu(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        if not self.file_menu_open:
            return []

        items: List[Tuple[str, Callable[[], None], Optional[RGB]]] = [
            ("New Project", lambda: self.action_new_project(), None),
            ("Load Project", lambda: self.action_load_project(), None),
            ("Import Project", lambda: self.action_import_project(), None),
            ("Save Project", lambda: self.action_save_project(), None),
            ("Save Project As...", lambda: self.action_save_project_as(), None),
            ("Export PNG", lambda: self.action_export_png(False), (44, 128, 92)),
        ]

        menu_w = 160
        row_h = 30
        pad = 6
        menu_h = pad * 2 + len(items) * row_h - 4
        mx = self.file_btn_rect.x
        my = self.toolbar_h + 2
        mrect = pygame.Rect(mx, my, menu_w, menu_h)

        # Drop shadow & menu card
        self.draw_popup_card(mrect)

        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        y = mrect.y + pad
        for label, action_cb, accent in items:
            irect = pygame.Rect(mrect.x + pad, y, menu_w - pad * 2, row_h - 4)
            self.draw_button(irect, label, accent=accent)

            def make_file_cb(cb: Callable[[], None]) -> Callable[[], None]:
                def _cb() -> None:
                    self.file_menu_open = False
                    cb()

                return _cb

            buttons.append((irect, make_file_cb(action_cb)))
            y += row_h

        return buttons

    def open_add_node_menu(self, sx: int, sy: int) -> None:
        self.file_menu_open = False
        self.tree_context_menu = None
        self.node_context_menu = None
        r = self.rect_graph_panel
        if r.collidepoint(sx, sy):
            gx, gy = self.screen_to_graph(sx, sy)
        else:
            gx, gy = self.screen_to_graph(r.centerx, r.centery)
        menu_w, menu_h = 210, 340
        mx = min(sx, self.win_w - menu_w - 10)
        my = min(sy, self.win_h - menu_h - 10)
        self.add_node_menu = (mx, my, gx, gy)

    def render_add_node_menu(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        if self.add_node_menu is None:
            return []
        mx, my, gx, gy = self.add_node_menu
        is_sub = bool(self.project.active_texture and getattr(self.project.active_texture, "is_subgraph", False))
        menu_items = [
            k
            for k in NODE_SPECS.keys()
            if k not in ("SubGraphInput", "SubGraphOutput")
            and not (is_sub and k in ("Output", "TilesetOutput"))
        ]
        menu_w = 215
        row_h = 25
        menu_h = 30 + len(menu_items) * row_h + 8
        mrect = pygame.Rect(mx, my, menu_w, menu_h)

        pygame.draw.rect(self.screen, (28, 32, 44), mrect, border_radius=6)
        pygame.draw.rect(self.screen, BORDER_HIGHLIGHT, mrect, width=1, border_radius=6)

        hdr = self.font_bold.render("Add Procedural Node", True, TEXT_ACCENT)
        self.screen.blit(hdr, (mrect.x + 10, mrect.y + 6))

        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        y = mrect.y + 30
        for ntype in menu_items:
            spec = NODE_SPECS[ntype]
            irect = pygame.Rect(mrect.x + 6, y, menu_w - 12, row_h - 2)
            hovered = irect.collidepoint(self.mouse_pos)
            if hovered:
                pygame.draw.rect(self.screen, (52, 60, 84), irect, border_radius=4)
            pygame.draw.circle(self.screen, spec.header_color, (irect.x + 10, irect.centery), 4)
            lbl = self.font_sm.render(f"{spec.type_name}", True, TEXT_MAIN)
            cat = self.font_sm.render(spec.category, True, TEXT_MUTED)
            self.screen.blit(lbl, (irect.x + 20, irect.y + 3))
            self.screen.blit(cat, (irect.right - cat.get_width() - 6, irect.y + 3))

            def make_spawn_cb(nt: str) -> Callable[[], None]:
                def _cb() -> None:
                    self.spawn_node_by_type(nt, gx, gy)
                    self.add_node_menu = None
                return _cb

            buttons.append((irect, make_spawn_cb(ntype)))
            y += row_h

        return buttons

    def open_tree_context_menu(self, sx: int, sy: int, tex_id: str) -> None:
        tex = next((t for t in self.project.textures if t.id == tex_id), None)
        if tex is None:
            self.tree_context_menu = None
            return
        self.add_node_menu = None
        self.node_context_menu = None
        self.file_menu_open = False
        menu_w = 210
        num_items = 2 if getattr(tex, "is_subgraph", False) else 3
        menu_h = 12 + num_items * 28
        mx = max(6, min(sx, self.win_w - menu_w - 8))
        my = max(6, min(sy, self.win_h - menu_h - 8))
        self.tree_context_menu = (mx, my, tex.id)

    def render_tree_context_menu(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        if self.tree_context_menu is None:
            return []
        mx, my, tex_id = self.tree_context_menu
        tex = next((t for t in self.project.textures if t.id == tex_id), None)
        if tex is None:
            self.tree_context_menu = None
            return []

        items: List[Tuple[str, RGB, RGB, Callable[[], None]]] = []
        if not getattr(tex, "is_subgraph", False):
            items.append(
                (
                    "Make Sub-Graph From This",
                    ACCENT_GREEN,
                    (28, 62, 46),
                    lambda tid=tex.id: self.action_make_subgraph_from_texture(tid),
                )
            )
        items.append(
            (
                "Copy",
                TEXT_MAIN,
                (48, 56, 78),
                lambda tid=tex.id: self.action_clone_texture(tid),
            )
        )
        items.append(
            (
                "Delete",
                ACCENT_RED,
                (68, 32, 38),
                lambda tid=tex.id: self.action_delete_texture_by_id(tid),
            )
        )

        return self.draw_context_menu(
            (mx, my),
            items,
            menu_w=210,
            row_h=28,
            on_select=lambda: setattr(self, "tree_context_menu", None),
        )

    def open_node_context_menu(self, sx: int, sy: int, tex_id: str, node_id: str) -> None:
        tex = next((t for t in self.project.textures if t.id == tex_id), None)
        if tex is None or node_id not in tex.nodes:
            self.node_context_menu = None
            return
        self.add_node_menu = None
        self.tree_context_menu = None
        self.file_menu_open = False
        menu_w = 160
        row_h = 28
        menu_h = 10 + 3 * row_h
        mx = max(6, min(sx, self.win_w - menu_w - 8))
        my = max(6, min(sy, self.win_h - menu_h - 8))
        self.node_context_menu = (mx, my, tex.id, node_id)

    def render_node_context_menu(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        if self.node_context_menu is None:
            return []
        mx, my, tex_id, node_id = self.node_context_menu
        tex = next((t for t in self.project.textures if t.id == tex_id), None)
        if tex is None or node_id not in tex.nodes:
            self.node_context_menu = None
            return []
        node = tex.nodes[node_id]

        items: List[Tuple[str, RGB, RGB, Callable[[], None]]] = [
            (
                "Duplicate",
                TEXT_MAIN,
                (48, 56, 78),
                lambda nid=node_id, tid=tex.id: self.action_duplicate_node(
                    nid, next((t for t in self.project.textures if t.id == tid), None)
                ),
            ),
            (
                "Copy",
                TEXT_MAIN,
                (48, 56, 78),
                lambda nid=node_id, tid=tex.id: self.action_copy_node(
                    nid, next((t for t in self.project.textures if t.id == tid), None)
                ),
            ),
            (
                "Delete",
                ACCENT_RED,
                (68, 32, 38),
                lambda nid=node_id, tid=tex.id: self.action_delete_node(
                    nid, next((t for t in self.project.textures if t.id == tid), None)
                ),
            ),
        ]

        return self.draw_context_menu(
            (mx, my),
            items,
            menu_w=160,
            row_h=28,
            on_select=lambda: setattr(self, "node_context_menu", None),
        )

    def render_tree_drag_overlay(self) -> None:
        if self.tree_dragging is None:
            return
        _, _, name = self.tree_dragging
        target_str = ""
        for frect, fpath in self.tree_folder_drop_targets:
            if frect.collidepoint(self.mouse_pos):
                target_str = f"  →  /{fpath}" if fpath else "  →  / (Root)"
                break
        badge_txt = self.font_sm.render(f"Move '{name}'{target_str}", True, TEXT_MAIN)
        brect = pygame.Rect(
            self.mouse_pos[0] + 14,
            self.mouse_pos[1] + 10,
            badge_txt.get_width() + 18,
            24,
        )
        pygame.draw.rect(self.screen, (32, 42, 64), brect, border_radius=6)
        pygame.draw.rect(self.screen, ACCENT_GREEN if target_str else ACCENT_BLUE, brect, width=1, border_radius=6)
        self.screen.blit(badge_txt, (brect.x + 9, brect.y + 3))

    def render_palettes_modal(
        self,
    ) -> Tuple[List[Tuple[pygame.Rect, Callable[[], None]]], List[Tuple[int, pygame.Rect]]]:
        """
        Renders the Project Palettes Modal Window.
        Returns (modal_buttons, modal_rgb_sliders).
        """
        if not self.palettes_modal_open:
            return [], []

        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        rgb_sliders: List[Tuple[int, pygame.Rect]] = []

        mrect = self.rect_palettes_modal
        hdr_rect = self.draw_modal_window(
            mrect,
            f"PROJECT PALETTES  ({len(self.project.palettes)})",
            header_h=40,
            border_color=BORDER_HIGHLIGHT,
            border_radius=8,
            backdrop_alpha=190,
            backdrop_color=(8, 10, 15),
            soft_shadow=False,
            title_offset=(16, 9),
        )

        sub_hint = self.font_sm.render(
            "Stored in Project  •  Compatible with ref/palette_*.json  •  [F2] Rename  •  [Del] Delete",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(sub_hint, (hdr_rect.x + 235, hdr_rect.y + 13))

        btn_close = pygame.Rect(hdr_rect.right - 84, hdr_rect.y + 7, 72, 26)
        self.draw_button(btn_close, "Close [Esc]", accent=ACCENT_RED)
        buttons.append((btn_close, lambda: setattr(self, "palettes_modal_open", False)))

        # Left Column: Palettes List + Import/Export
        left_w = 280
        left_rect = pygame.Rect(mrect.x + 12, mrect.y + 50, left_w, mrect.h - 62)
        pygame.draw.rect(self.screen, (21, 24, 33), left_rect, border_radius=6)
        pygame.draw.rect(self.screen, BORDER_SUBTLE, left_rect, width=1, border_radius=6)

        # Left Column Top Action Bar
        btn_new_p = pygame.Rect(left_rect.x + 8, left_rect.y + 8, 82, 26)
        btn_dup_p = pygame.Rect(btn_new_p.right + 6, left_rect.y + 8, 82, 26)
        btn_del_p = pygame.Rect(btn_dup_p.right + 6, left_rect.y + 8, 82, 26)
        self.draw_button(btn_new_p, "+ Palette", accent=(44, 128, 92))
        self.draw_button(btn_dup_p, "Duplicate")
        self.draw_button(btn_del_p, "Delete", accent=ACCENT_RED)
        buttons.append((btn_new_p, self.action_add_palette))
        buttons.append((btn_dup_p, self.action_duplicate_palette))
        buttons.append((btn_del_p, self.action_delete_palette))

        # Left Column Bottom Import / Export Bar
        btn_imp = pygame.Rect(left_rect.x + 8, left_rect.bottom - 36, 126, 28)
        btn_exp = pygame.Rect(btn_imp.right + 8, left_rect.bottom - 36, 130, 28)
        self.draw_button(btn_imp, "Import JSON...", accent=(56, 118, 178))
        self.draw_button(btn_exp, "Export JSON...", accent=(168, 102, 48))
        buttons.append((btn_imp, lambda: self.action_import_palette_json()))
        buttons.append((btn_exp, lambda: self.action_export_palette_json()))

        # Scrollable Palettes List Area
        pal_list_area = pygame.Rect(left_rect.x + 4, left_rect.y + 40, left_rect.w - 8, left_rect.h - 84)
        old_clip = self.screen.get_clip()
        self.screen.set_clip(pal_list_area)

        act_pal = self.project.active_palette
        py = pal_list_area.y + 4 - self.palette_list_scroll
        for pal in self.project.palettes:
            prow = pygame.Rect(pal_list_area.x + 4, py, pal_list_area.w - 8, 48)
            is_sel = act_pal is not None and pal.id == act_pal.id
            hovered = prow.collidepoint(self.mouse_pos) and pal_list_area.collidepoint(self.mouse_pos)

            bg_c = (46, 56, 82) if is_sel else ((34, 39, 54) if hovered else (27, 31, 42))
            pygame.draw.rect(self.screen, bg_c, prow, border_radius=5)
            pygame.draw.rect(
                self.screen,
                ACCENT_BLUE if is_sel else (BORDER_HIGHLIGHT if hovered else BORDER_SUBTLE),
                prow,
                width=2 if is_sel else 1,
                border_radius=5,
            )

            if self.text_edit and self.text_edit[0] == "palette_name" and self.text_edit[1] == pal.id:
                erect = pygame.Rect(prow.x + 8, prow.y + 4, prow.w - 16, 20)
                pygame.draw.rect(self.screen, BG_DARK, erect, border_radius=3)
                pygame.draw.rect(self.screen, ACCENT_BLUE, erect, width=1, border_radius=3)
                ptxt = self.font_bold.render(self.text_edit[2] + "|", True, TEXT_ACCENT)
                self.screen.blit(ptxt, (erect.x + 4, erect.y + 1))
            else:
                ptxt = self.font_bold.render(pal.name[:22], True, TEXT_MAIN if is_sel else TEXT_MUTED)
                self.screen.blit(ptxt, (prow.x + 8, prow.y + 4))
                cnt_t = self.font_sm.render(f"{len(pal.colors)}c", True, TEXT_MUTED)
                self.screen.blit(cnt_t, (prow.right - cnt_t.get_width() - 8, prow.y + 6))

            # Mini color strip preview
            strip_rect = pygame.Rect(prow.x + 8, prow.y + 27, prow.w - 16, 14)
            pygame.draw.rect(self.screen, BG_DARK, strip_rect, border_radius=3)
            if pal.colors:
                n_cols = len(pal.colors)
                for ci, pcol in enumerate(pal.colors):
                    x0 = strip_rect.x + int((ci * strip_rect.w) / n_cols)
                    x1 = strip_rect.x + int(((ci + 1) * strip_rect.w) / n_cols)
                    pygame.draw.rect(
                        self.screen,
                        pcol.color,
                        (x0, strip_rect.y, max(1, x1 - x0), strip_rect.h),
                    )
            pygame.draw.rect(self.screen, BORDER_DARK, strip_rect, width=1, border_radius=3)

            def make_sel_pal_cb(pid: str) -> Callable[[], None]:
                def _cb() -> None:
                    self.project.active_palette_id = pid
                    self.selected_palette_color_idx = 0
                return _cb

            if pal_list_area.colliderect(prow):
                buttons.append((prow, make_sel_pal_cb(pal.id)))
            py += 54

        self.screen.set_clip(old_clip)

        # Right Column: Selected Palette Colors & Color Editor
        right_rect = pygame.Rect(
            left_rect.right + 12,
            mrect.y + 50,
            mrect.w - left_w - 36,
            mrect.h - 62,
        )
        pygame.draw.rect(self.screen, (21, 24, 33), right_rect, border_radius=6)
        pygame.draw.rect(self.screen, BORDER_SUBTLE, right_rect, width=1, border_radius=6)

        if act_pal is None:
            empty_s = self.font_md.render("No palette selected. Click '+ Palette' or 'Import JSON...'.", True, TEXT_MUTED)
            self.screen.blit(empty_s, (right_rect.x + 24, right_rect.y + 40))
            return buttons, rgb_sliders

        # Palette Title & Actions bar inside Right Column
        phdr = pygame.Rect(right_rect.x + 10, right_rect.y + 8, right_rect.w - 20, 34)
        pygame.draw.rect(self.screen, (30, 35, 48), phdr, border_radius=5)
        lbl_p = self.font_bold.render(f"Palette: {act_pal.name}", True, TEXT_MAIN)
        self.screen.blit(lbl_p, (phdr.x + 10, phdr.y + 7))

        btn_ren_pal = pygame.Rect(phdr.right - 196, phdr.y + 4, 88, 26)
        btn_add_col = pygame.Rect(phdr.right - 102, phdr.y + 4, 96, 26)
        self.draw_button(btn_ren_pal, "Rename [F2]")
        self.draw_button(btn_add_col, "+ Add Color", accent=(44, 128, 92))
        buttons.append(
            (btn_ren_pal, lambda: setattr(self, "text_edit", ("palette_name", act_pal.id, act_pal.name)))
        )
        buttons.append((btn_add_col, self.action_add_palette_color))

        # Colors Scrollable List
        col_list_area = pygame.Rect(right_rect.x + 10, right_rect.y + 48, right_rect.w - 20, right_rect.h - 192)
        pygame.draw.rect(self.screen, (17, 19, 26), col_list_area, border_radius=5)
        pygame.draw.rect(self.screen, BORDER_DARK, col_list_area, width=1, border_radius=5)

        self.screen.set_clip(col_list_area)
        cy = col_list_area.y + 6 - self.palette_color_scroll

        if not act_pal.colors:
            no_c = self.font_sm.render("This palette has no colors yet. Click '+ Add Color'.", True, TEXT_MUTED)
            self.screen.blit(no_c, (col_list_area.x + 14, col_list_area.y + 16))

        for cidx, pcol in enumerate(act_pal.colors):
            crow = pygame.Rect(col_list_area.x + 6, cy, col_list_area.w - 12, 36)
            is_csel = cidx == self.selected_palette_color_idx
            chov = crow.collidepoint(self.mouse_pos) and col_list_area.collidepoint(self.mouse_pos)

            cbg = (44, 52, 74) if is_csel else ((31, 35, 48) if chov else (25, 28, 38))
            pygame.draw.rect(self.screen, cbg, crow, border_radius=5)
            pygame.draw.rect(
                self.screen,
                FOLDER_GOLD if is_csel else BORDER_SUBTLE,
                crow,
                width=1,
                border_radius=5,
            )

            # Swatch
            sw_r = pygame.Rect(crow.x + 6, crow.y + 5, 36, 26)
            pygame.draw.rect(self.screen, pcol.color, sw_r, border_radius=4)
            pygame.draw.rect(self.screen, BORDER_HIGHLIGHT if is_csel else BORDER_DARK, sw_r, width=1, border_radius=4)

            # Color Name (or inline edit)
            target_key = f"{act_pal.id}:{cidx}"
            name_rect = pygame.Rect(sw_r.right + 10, crow.y + 6, 175, 24)
            if self.text_edit and self.text_edit[0] == "palette_color_name" and self.text_edit[1] == target_key:
                pygame.draw.rect(self.screen, BG_DARK, name_rect, border_radius=3)
                pygame.draw.rect(self.screen, ACCENT_BLUE, name_rect, width=1, border_radius=3)
                ntxt = self.font_bold.render(self.text_edit[2] + "|", True, TEXT_ACCENT)
                self.screen.blit(ntxt, (name_rect.x + 4, name_rect.y + 2))
            else:
                ntxt = self.font_bold.render(pcol.name[:22], True, TEXT_MAIN)
                self.screen.blit(ntxt, (name_rect.x + 2, name_rect.y + 2))

            # Color Hex badge (or inline edit)
            hex_rect = pygame.Rect(name_rect.right + 8, crow.y + 6, 86, 24)
            if self.text_edit and self.text_edit[0] == "palette_color_hex" and self.text_edit[1] == target_key:
                pygame.draw.rect(self.screen, BG_DARK, hex_rect, border_radius=4)
                pygame.draw.rect(self.screen, ACCENT_BLUE, hex_rect, width=1, border_radius=4)
                htxt = self.font_sm.render("#" + self.text_edit[2] + "|", True, TEXT_ACCENT)
                self.screen.blit(htxt, (hex_rect.x + 6, hex_rect.y + 4))
            else:
                pygame.draw.rect(self.screen, BG_DARK, hex_rect, border_radius=4)
                pygame.draw.rect(self.screen, BORDER_SUBTLE, hex_rect, width=1, border_radius=4)
                htxt = self.font_sm.render(f"#{pcol.hex_value}", True, TEXT_ACCENT)
                self.screen.blit(htxt, (hex_rect.x + 12, hex_rect.y + 4))

            # Action buttons on row: Up, Down, Delete
            btn_up = pygame.Rect(crow.right - 84, crow.y + 6, 24, 24)
            btn_dn = pygame.Rect(crow.right - 56, crow.y + 6, 24, 24)
            btn_rm = pygame.Rect(crow.right - 28, crow.y + 6, 24, 24)
            self.draw_button(btn_up, "↑")
            self.draw_button(btn_dn, "↓")
            self.draw_button(btn_rm, "×", accent=ACCENT_RED)

            if col_list_area.colliderect(crow):
                def make_row_callbacks(
                    ci: int, pid: str, cur_name: str, cur_hex: str
                ) -> Tuple[
                    Callable[[], None],
                    Callable[[], None],
                    Callable[[], None],
                    Callable[[], None],
                    Callable[[], None],
                ]:
                    def _sel_or_rename() -> None:
                        if self.selected_palette_color_idx == ci:
                            self.text_edit = ("palette_color_name", f"{pid}:{ci}", cur_name)
                        else:
                            self.selected_palette_color_idx = ci

                    def _edit_hex() -> None:
                        self.selected_palette_color_idx = ci
                        self.text_edit = ("palette_color_hex", f"{pid}:{ci}", cur_hex)

                    def _up() -> None:
                        self.action_move_palette_color(ci, -1)

                    def _dn() -> None:
                        self.action_move_palette_color(ci, 1)

                    def _rm() -> None:
                        self.action_remove_palette_color(ci)

                    return _sel_or_rename, _edit_hex, _up, _dn, _rm

                cb_sel, cb_hex, cb_up, cb_dn, cb_rm = make_row_callbacks(
                    cidx, act_pal.id, pcol.name, pcol.hex_value
                )
                buttons.append((btn_up, cb_up))
                buttons.append((btn_dn, cb_dn))
                buttons.append((btn_rm, cb_rm))
                buttons.append((hex_rect, cb_hex))
                sel_row_rect = pygame.Rect(crow.x, crow.y, hex_rect.left - crow.x, crow.h)
                buttons.append((sel_row_rect, cb_sel))

            cy += 40

        self.screen.set_clip(old_clip)

        # Bottom Color Editor Card inside Right Column
        ed_rect = pygame.Rect(
            right_rect.x + 10,
            col_list_area.bottom + 8,
            right_rect.w - 20,
            right_rect.bottom - col_list_area.bottom - 16,
        )
        pygame.draw.rect(self.screen, (28, 32, 44), ed_rect, border_radius=6)
        pygame.draw.rect(self.screen, BORDER_SUBTLE, ed_rect, width=1, border_radius=6)

        if 0 <= self.selected_palette_color_idx < len(act_pal.colors):
            scol_idx = self.selected_palette_color_idx
            scol = act_pal.colors[scol_idx]

            # Big Swatch on left of editor card
            big_sw = pygame.Rect(ed_rect.x + 12, ed_rect.y + 12, 68, ed_rect.h - 24)
            pygame.draw.rect(self.screen, scol.color, big_sw, border_radius=6)
            pygame.draw.rect(self.screen, BORDER_HIGHLIGHT, big_sw, width=1, border_radius=6)

            # Title + Rename Color + Edit Hex buttons
            info_x = big_sw.right + 14
            ctitle = self.font_bold.render(
                f"{scol.name}   (#{scol.hex_value})", True, TEXT_MAIN
            )
            self.screen.blit(ctitle, (info_x, ed_rect.y + 10))

            btn_cname = pygame.Rect(ed_rect.right - 188, ed_rect.y + 8, 92, 22)
            btn_chex = pygame.Rect(ed_rect.right - 90, ed_rect.y + 8, 78, 22)
            self.draw_button(btn_cname, "Rename Color")
            self.draw_button(btn_chex, "Edit Hex")
            buttons.append(
                (
                    btn_cname,
                    lambda: setattr(
                        self,
                        "text_edit",
                        ("palette_color_name", f"{act_pal.id}:{scol_idx}", scol.name),
                    ),
                )
            )
            buttons.append(
                (
                    btn_chex,
                    lambda: setattr(
                        self,
                        "text_edit",
                        ("palette_color_hex", f"{act_pal.id}:{scol_idx}", scol.hex_value),
                    ),
                )
            )

            # RGB Sliders
            ch_names = ("R", "G", "B")
            ch_cols = ((220, 75, 75), (75, 195, 105), (75, 140, 235))
            sy = ed_rect.y + 38
            for ch_i in range(3):
                clbl = self.font_bold.render(ch_names[ch_i], True, ch_cols[ch_i])
                self.screen.blit(clbl, (info_x, sy - 3))
                sbar = pygame.Rect(info_x + 22, sy + 2, ed_rect.w - (info_x - ed_rect.x) - 70, 12)
                self.draw_slider(
                    sbar,
                    scol.color[ch_i] / 255.0,
                    fill_color=ch_cols[ch_i],
                    border_radius=6,
                )
                v_surf = self.font_sm.render(str(scol.color[ch_i]), True, TEXT_MAIN)
                self.screen.blit(v_surf, (sbar.right + 10, sy - 2))
                rgb_sliders.append((ch_i, sbar))
                sy += 24

        return buttons, rgb_sliders

    def update_palette_rgb_slider_from_mouse(
        self, channel: int, rect: pygame.Rect, mx: int
    ) -> None:
        pal = self.project.active_palette
        if not pal or not (0 <= self.selected_palette_color_idx < len(pal.colors)):
            return
        pcol = pal.colors[self.selected_palette_color_idx]
        ratio = max(0.0, min(1.0, (mx - rect.x) / max(1.0, float(rect.w))))
        new_c = int(round(ratio * 255.0))
        rgb_list = list(pcol.color)
        if rgb_list[channel] != new_c:
            rgb_list[channel] = new_c
            pcol.color = (rgb_list[0], rgb_list[1], rgb_list[2])
            self.sync_palette_color_nodes(fast_preview_first=True)

    # -----------------------------------------------------------------------
    # Project Assets Modal Window & Asset Picker Dialog
    # -----------------------------------------------------------------------

    @staticmethod
    def _asset_kind_style(kind: str) -> Tuple[str, RGB]:
        norm = str(kind or "binary").lower()
        if norm == "image":
            return "IMG", (52, 136, 180)
        if norm == "font":
            return "FNT", (156, 96, 218)
        if norm == "text":
            return "TXT", (46, 164, 114)
        return "BIN", (186, 122, 52)

    def _draw_asset_icon(self, rect: pygame.Rect, asset: ProjectAsset) -> None:
        pygame.draw.rect(self.screen, BG_DARK, rect, border_radius=4)
        thumb = self._get_asset_thumb_surface(asset, size=max(16, min(rect.w, rect.h) - 4))
        if thumb is not None:
            tw, th = thumb.get_size()
            self.screen.blit(
                thumb,
                (rect.x + (rect.w - tw) // 2, rect.y + (rect.h - th) // 2),
            )
            pygame.draw.rect(self.screen, BORDER_SUBTLE, rect, width=1, border_radius=4)
        else:
            tag, col = self._asset_kind_style(asset.kind)
            bg_col = (max(18, col[0] // 3), max(20, col[1] // 3), max(28, col[2] // 3))
            pygame.draw.rect(self.screen, bg_col, rect, border_radius=4)
            pygame.draw.rect(self.screen, col, rect, width=1, border_radius=4)
            t_surf = self.font_bold.render(tag, True, col)
            self.screen.blit(
                t_surf,
                (rect.x + (rect.w - t_surf.get_width()) // 2, rect.y + (rect.h - t_surf.get_height()) // 2),
            )

    def render_assets_modal(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        """Renders the Project Assets Modal Window (images, fonts, text, binary)."""
        if not self.assets_modal_open:
            return []

        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        mrect = self.rect_assets_modal
        hdr_rect = self.draw_modal_window(
            mrect,
            f"PROJECT ASSETS  ({len(self.project.assets)})",
            header_h=40,
            border_color=BORDER_HIGHLIGHT,
            border_radius=8,
            backdrop_alpha=190,
            backdrop_color=(8, 10, 15),
            soft_shadow=False,
            title_offset=(16, 9),
        )

        sub_hint = self.font_sm.render(
            "Embedded in .txproj (Base64)  •  UUID References  •  [F2] Rename  •  [Del] Delete",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(sub_hint, (hdr_rect.x + 220, hdr_rect.y + 13))

        btn_close = pygame.Rect(hdr_rect.right - 84, hdr_rect.y + 7, 72, 26)
        self.draw_button(btn_close, "Close [Esc]", accent=ACCENT_RED)
        buttons.append((btn_close, lambda: setattr(self, "assets_modal_open", False)))

        # Left Column: Asset Import/Delete + Kind Filters + Scrollable Asset List
        left_w = 340
        left_rect = pygame.Rect(mrect.x + 12, mrect.y + 50, left_w, mrect.h - 62)
        pygame.draw.rect(self.screen, (21, 24, 33), left_rect, border_radius=6)
        pygame.draw.rect(self.screen, BORDER_SUBTLE, left_rect, width=1, border_radius=6)

        btn_imp_w = left_rect.w - 102
        btn_imp = pygame.Rect(left_rect.x + 8, left_rect.y + 8, btn_imp_w, 26)
        btn_del = pygame.Rect(btn_imp.right + 6, left_rect.y + 8, 80, 26)
        self.draw_button(btn_imp, "+ Import Asset...", accent=(44, 128, 92))
        self.draw_button(btn_del, "Delete", accent=ACCENT_RED)

        def _import_asset_cb() -> None:
            kh = self.assets_filter_kind if self.assets_filter_kind in ASSET_KINDS else None
            self.action_import_asset(kind_hint=kh)

        buttons.append((btn_imp, _import_asset_cb))
        buttons.append((btn_del, lambda: self.action_delete_asset()))

        # Category Filter Tabs
        filter_defs = (
            ("all", "All"),
            ("image", "Images"),
            ("font", "Fonts"),
            ("text", "Text"),
            ("binary", "Binary"),
        )
        tab_gap = 4
        tab_w = (left_rect.w - 16 - tab_gap * (len(filter_defs) - 1)) // len(filter_defs)
        tx = left_rect.x + 8
        for fkey, flbl in filter_defs:
            trect = pygame.Rect(tx, left_rect.y + 40, tab_w, 22)
            is_act_tab = self.assets_filter_kind == fkey
            self.draw_button(trect, flbl, active=is_act_tab, accent=(48, 138, 132))

            def make_tab_cb(fk: str) -> Callable[[], None]:
                def _cb() -> None:
                    self.assets_filter_kind = fk
                    self.assets_list_scroll = 0
                return _cb

            buttons.append((trect, make_tab_cb(fkey)))
            tx += tab_w + tab_gap

        filtered_assets = self.project.get_assets_by_kind(self.assets_filter_kind)
        list_area = pygame.Rect(
            left_rect.x + 4, left_rect.y + 68, left_rect.w - 8, left_rect.h - 74
        )
        row_h = 52
        total_content_h = len(filtered_assets) * row_h + 8
        self.assets_list_max_scroll = max(0, total_content_h - list_area.h)
        self.assets_list_scroll = max(0, min(self.assets_list_max_scroll, self.assets_list_scroll))

        old_clip = self.screen.get_clip()
        self.screen.set_clip(list_area)

        act_asset = self.project.active_asset
        ay = list_area.y + 4 - self.assets_list_scroll
        if not filtered_assets:
            empty_msg = (
                "No assets imported yet."
                if self.assets_filter_kind == "all"
                else f"No {self.assets_filter_kind} assets."
            )
            es = self.font_sm.render(empty_msg, True, TEXT_MUTED)
            self.screen.blit(es, (list_area.x + 12, list_area.y + 14))
        else:
            for asset in filtered_assets:
                arow = pygame.Rect(list_area.x + 4, ay, list_area.w - 12, 46)
                is_sel = act_asset is not None and asset.id == act_asset.id
                hovered = arow.collidepoint(self.mouse_pos) and list_area.collidepoint(self.mouse_pos)
                bg_c = (42, 54, 76) if is_sel else ((34, 39, 54) if hovered else (27, 31, 42))
                pygame.draw.rect(self.screen, bg_c, arow, border_radius=5)
                pygame.draw.rect(
                    self.screen,
                    ACCENT_BLUE if is_sel else (BORDER_HIGHLIGHT if hovered else BORDER_SUBTLE),
                    arow,
                    width=2 if is_sel else 1,
                    border_radius=5,
                )

                icon_rect = pygame.Rect(arow.x + 5, arow.y + 5, 36, 36)
                self._draw_asset_icon(icon_rect, asset)

                text_x = icon_rect.right + 8
                text_w = arow.right - text_x - 8
                if (
                    self.text_edit is not None
                    and self.text_edit[0] == "asset_name"
                    and self.text_edit[1] == asset.id
                ):
                    erect = pygame.Rect(text_x, arow.y + 4, text_w, 20)
                    self.draw_text_input(erect, self.text_edit[2], font=self.font_bold)
                else:
                    disp_name = asset.name[:28] + ("..." if len(asset.name) > 28 else "")
                    ntxt = self.font_bold.render(
                        disp_name, True, TEXT_MAIN if is_sel else (210, 215, 228)
                    )
                    self.screen.blit(ntxt, (text_x, arow.y + 5))

                uses = self.project.get_asset_usage_count(asset.id)
                meta_str = f"{asset.kind.upper()}  •  {self._format_byte_size(asset.size_bytes)}"
                mtxt = self.font_sm.render(meta_str, True, TEXT_MUTED)
                self.screen.blit(mtxt, (text_x, arow.y + 25))

                if uses > 0:
                    utxt = self.font_sm.render(f"{uses} use{'s' if uses != 1 else ''}", True, (110, 212, 188))
                    self.screen.blit(utxt, (arow.right - utxt.get_width() - 8, arow.y + 25))

                def make_sel_asset_cb(aid: str) -> Callable[[], None]:
                    def _cb() -> None:
                        self.project.active_asset_id = aid
                    return _cb

                if list_area.colliderect(arow):
                    buttons.append((arow, make_sel_asset_cb(asset.id)))
                ay += row_h

        self.screen.set_clip(old_clip)
        self.draw_vertical_scrollbar(
            list_area.right - 5,
            list_area.y + 2,
            list_area.h - 4,
            self.assets_list_scroll,
            self.assets_list_max_scroll,
            list_area.h,
            total_content_h,
        )

        # Right Column: Selected Asset Details, Metadata & Live Preview
        right_rect = pygame.Rect(
            left_rect.right + 12,
            mrect.y + 50,
            mrect.w - left_w - 36,
            mrect.h - 62,
        )
        pygame.draw.rect(self.screen, (21, 24, 33), right_rect, border_radius=6)
        pygame.draw.rect(self.screen, BORDER_SUBTLE, right_rect, width=1, border_radius=6)

        if act_asset is None:
            msg1 = self.font_md.render(
                "No asset selected.",
                True,
                TEXT_MAIN,
            )
            msg2 = self.font_sm.render(
                "Click '+ Import Asset...' to embed images, fonts, text, or binary files.",
                True,
                TEXT_MUTED,
            )
            msg3 = self.font_sm.render(
                "Assets are saved as base64 inside .txproj and referenced by asset://<uuid>.",
                True,
                TEXT_MUTED,
            )
            self.screen.blit(msg1, (right_rect.x + 22, right_rect.y + 34))
            self.screen.blit(msg2, (right_rect.x + 22, right_rect.y + 62))
            self.screen.blit(msg3, (right_rect.x + 22, right_rect.y + 84))
            return buttons

        # Header Bar for Selected Asset
        ahdr = pygame.Rect(right_rect.x + 10, right_rect.y + 8, right_rect.w - 20, 34)
        pygame.draw.rect(self.screen, (30, 35, 48), ahdr, border_radius=5)
        disp_title = act_asset.name[:24] + ("..." if len(act_asset.name) > 24 else "")
        lbl_a = self.font_bold.render(disp_title, True, TEXT_MAIN)
        self.screen.blit(lbl_a, (ahdr.x + 10, ahdr.y + 8))

        btn_exp = pygame.Rect(ahdr.right - 76, ahdr.y + 4, 70, 26)
        btn_rep = pygame.Rect(btn_exp.left - 84, ahdr.y + 4, 78, 26)
        btn_ren = pygame.Rect(btn_rep.left - 90, ahdr.y + 4, 84, 26)
        self.draw_button(btn_ren, "Rename [F2]")
        self.draw_button(btn_rep, "Replace...", accent=(56, 118, 178))
        self.draw_button(btn_exp, "Export...", accent=(168, 102, 48))
        buttons.append(
            (btn_ren, lambda aid=act_asset.id, aname=act_asset.name: setattr(self, "text_edit", ("asset_name", aid, aname)))
        )
        buttons.append((btn_rep, lambda aid=act_asset.id: self.action_replace_asset(aid)))
        buttons.append((btn_exp, lambda aid=act_asset.id: self.action_export_asset(aid)))

        # Metadata Card
        meta_rect = pygame.Rect(right_rect.x + 10, ahdr.bottom + 8, right_rect.w - 20, 118)
        pygame.draw.rect(self.screen, (17, 19, 26), meta_rect, border_radius=5)
        pygame.draw.rect(self.screen, BORDER_DARK, meta_rect, width=1, border_radius=5)

        uses = self.project.get_asset_usage_count(act_asset.id)
        my = meta_rect.y + 8
        for k_lbl, v_txt, v_col in (
            ("UUID:", act_asset.id, TEXT_ACCENT),
            ("URL:", act_asset.asset_url, (110, 212, 188)),
            (
                "Info:",
                f"{act_asset.filename[:28]}  •  {self._format_byte_size(act_asset.size_bytes)}  •  Used by {uses} node{'s' if uses != 1 else ''}",
                TEXT_MAIN,
            ),
        ):
            kl = self.font_sm.render(k_lbl, True, TEXT_MUTED)
            vl = self.font_sm.render(v_txt, True, v_col)
            self.screen.blit(kl, (meta_rect.x + 10, my))
            self.screen.blit(vl, (meta_rect.x + 56, my))
            my += 21

        # Kind selector buttons inside metadata card
        kl_type = self.font_sm.render("Type:", True, TEXT_MUTED)
        self.screen.blit(kl_type, (meta_rect.x + 10, my + 4))
        kx = meta_rect.x + 56
        for kopt in ASSET_KINDS:
            _, kcol = self._asset_kind_style(kopt)
            krect = pygame.Rect(kx, my + 1, 64, 22)
            self.draw_button(krect, kopt.title(), active=(act_asset.kind == kopt), accent=kcol)

            def make_kind_cb(aid: str, nk: str) -> Callable[[], None]:
                def _cb() -> None:
                    self.action_set_asset_kind(aid, nk)
                return _cb

            buttons.append((krect, make_kind_cb(act_asset.id, kopt)))
            kx += 70

        # Preview Card
        prev_rect = pygame.Rect(
            right_rect.x + 10,
            meta_rect.bottom + 8,
            right_rect.w - 20,
            right_rect.bottom - meta_rect.bottom - 18,
        )
        pygame.draw.rect(self.screen, (17, 19, 26), prev_rect, border_radius=5)
        pygame.draw.rect(self.screen, BORDER_DARK, prev_rect, width=1, border_radius=5)

        prev_hdr = self.font_sm.render("PREVIEW", True, TEXT_MUTED)
        self.screen.blit(prev_hdr, (prev_rect.x + 10, prev_rect.y + 6))

        body_rect = pygame.Rect(prev_rect.x + 10, prev_rect.y + 26, prev_rect.w - 20, prev_rect.h - 36)
        if act_asset.kind in ("image", "font"):
            psurf, pinfo = self._get_asset_preview_surface(act_asset, body_rect.w, body_rect.h)
            if pinfo:
                pi_s = self.font_sm.render(pinfo[:48], True, TEXT_MUTED)
                self.screen.blit(pi_s, (prev_rect.right - pi_s.get_width() - 10, prev_rect.y + 6))
            if psurf is not None:
                pw, ph = psurf.get_size()
                px = body_rect.x + (body_rect.w - pw) // 2
                py = body_rect.y + (body_rect.h - ph) // 2
                if act_asset.kind == "image":
                    cb_rect = pygame.Rect(px, py, pw, ph)
                    pclip = self.screen.get_clip()
                    self.screen.set_clip(cb_rect)
                    for cy in range(cb_rect.y, cb_rect.bottom, self.checker_surf.get_height()):
                        for cx in range(cb_rect.x, cb_rect.right, self.checker_surf.get_width()):
                            self.screen.blit(self.checker_surf, (cx, cy))
                    self.screen.set_clip(pclip)
                self.screen.blit(psurf, (px, py))
                pygame.draw.rect(self.screen, BORDER_SUBTLE, (px, py, pw, ph), width=1)
            else:
                no_p = self.font_sm.render(pinfo or "Preview unavailable.", True, TEXT_MUTED)
                self.screen.blit(no_p, (body_rect.x + 8, body_rect.y + 8))
        elif act_asset.kind == "text":
            txt_content = act_asset.get_text()
            lines = txt_content.splitlines()
            info_s = self.font_sm.render(f"{len(lines)} line(s)  •  UTF-8", True, TEXT_MUTED)
            self.screen.blit(info_s, (prev_rect.right - info_s.get_width() - 10, prev_rect.y + 6))
            pygame.draw.rect(self.screen, (13, 15, 22), body_rect, border_radius=4)
            pclip = self.screen.get_clip()
            self.screen.set_clip(body_rect.inflate(-6, -4))
            ly = body_rect.y + 6
            max_lines = max(1, (body_rect.h - 12) // 16)
            for ln in lines[:max_lines]:
                ls = self.font_sm.render(ln[:74], True, (192, 226, 206))
                self.screen.blit(ls, (body_rect.x + 8, ly))
                ly += 16
            if len(lines) > max_lines:
                more_s = self.font_sm.render(f"... ({len(lines) - max_lines} more lines)", True, TEXT_MUTED)
                self.screen.blit(more_s, (body_rect.x + 8, ly))
            self.screen.set_clip(pclip)
        else:
            raw_b = act_asset.get_bytes()
            info_s = self.font_sm.render(
                f"{act_asset.mime_type}  •  Base64: {self._format_byte_size(len(act_asset.content_b64))}",
                True,
                TEXT_MUTED,
            )
            self.screen.blit(info_s, (prev_rect.right - info_s.get_width() - 10, prev_rect.y + 6))
            pygame.draw.rect(self.screen, (13, 15, 22), body_rect, border_radius=4)
            ly = body_rect.y + 8
            hdr_b = self.font_sm.render("Binary Hex Preview (first 96 bytes):", True, TEXT_MUTED)
            self.screen.blit(hdr_b, (body_rect.x + 10, ly))
            ly += 20
            sample = raw_b[:96]
            for off in range(0, len(sample), 16):
                chunk = sample[off : off + 16]
                hex_part = " ".join(f"{b:02x}" for b in chunk)
                row_s = self.font_sm.render(f"{off:04x}:  {hex_part}", True, (226, 186, 130))
                self.screen.blit(row_s, (body_rect.x + 10, ly))
                ly += 17

        return buttons

    def render_asset_picker_modal(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        """
        Renders the 'Browse...' dialog for file-dependent node parameters, allowing the user
        to select an embedded project asset (saved as 'asset://<uuid>') or click
        'Use external file' (saved as a regular file path).
        """
        state = self.asset_picker_state
        if state is None:
            return []

        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        mrect = self.rect_asset_picker_modal
        plbl = str(state.get("param_label", "File"))
        expected_kind = str(state.get("expected_kind", "image"))
        show_all = bool(state.get("show_all_kinds", False))
        selected_id = state.get("selected_asset_id")

        hdr_rect = self.draw_modal_window(
            mrect,
            f"SELECT ASSET — {plbl}",
            header_h=40,
            border_color=ACCENT_BLUE,
            border_radius=8,
            backdrop_alpha=190,
            backdrop_color=(8, 10, 15),
            soft_shadow=False,
            title_offset=(16, 9),
        )

        btn_close = pygame.Rect(hdr_rect.right - 84, hdr_rect.y + 7, 72, 26)
        self.draw_button(btn_close, "Close [Esc]", accent=ACCENT_RED)
        buttons.append((btn_close, lambda: setattr(self, "asset_picker_state", None)))

        # Top Filter & Quick Import Bar
        matching_assets = self.project.get_assets_by_kind(expected_kind)
        all_assets = list(self.project.assets)
        visible_assets = all_assets if show_all else matching_assets

        bar_y = mrect.y + 50
        kind_plural = {
            "image": "Images",
            "font": "Fonts",
            "text": "Text",
            "binary": "Binary",
        }.get(expected_kind, expected_kind.title())

        btn_match = pygame.Rect(mrect.x + 14, bar_y, 134, 26)
        btn_all = pygame.Rect(btn_match.right + 6, bar_y, 118, 26)
        btn_import = pygame.Rect(mrect.right - 166, bar_y, 152, 26)

        self.draw_button(
            btn_match,
            f"{kind_plural} ({len(matching_assets)})",
            active=(not show_all),
            accent=(48, 138, 132),
        )
        self.draw_button(
            btn_all,
            f"All Assets ({len(all_assets)})",
            active=show_all,
            accent=(48, 138, 132),
        )
        self.draw_button(btn_import, "+ Import New Asset...", accent=(44, 128, 92))

        def _show_matching() -> None:
            if self.asset_picker_state is not None:
                self.asset_picker_state["show_all_kinds"] = False
                self.asset_picker_state["scroll"] = 0

        def _show_all() -> None:
            if self.asset_picker_state is not None:
                self.asset_picker_state["show_all_kinds"] = True
                self.asset_picker_state["scroll"] = 0

        def _import_in_picker() -> None:
            imported = self.action_import_asset(kind_hint=expected_kind)
            if imported is not None and self.asset_picker_state is not None:
                self.asset_picker_state["selected_asset_id"] = imported.id
                if imported.kind != expected_kind:
                    self.asset_picker_state["show_all_kinds"] = True

        buttons.append((btn_match, _show_matching))
        buttons.append((btn_all, _show_all))
        buttons.append((btn_import, _import_in_picker))

        # Scrollable Embedded Assets List
        list_area = pygame.Rect(mrect.x + 14, bar_y + 34, mrect.w - 28, mrect.h - 144)
        pygame.draw.rect(self.screen, (17, 19, 26), list_area, border_radius=6)
        pygame.draw.rect(self.screen, BORDER_SUBTLE, list_area, width=1, border_radius=6)

        row_h = 52
        total_h = len(visible_assets) * row_h + 10
        max_scroll = max(0, total_h - list_area.h)
        state["max_scroll"] = max_scroll
        scroll = max(0, min(max_scroll, int(state.get("scroll", 0))))
        state["scroll"] = scroll

        old_clip = self.screen.get_clip()
        self.screen.set_clip(list_area)

        if not visible_assets:
            empty_1 = self.font_md.render(
                f"No embedded {kind_plural.lower()} in this project yet.",
                True,
                TEXT_MAIN,
            )
            empty_2 = self.font_sm.render(
                "Click '+ Import New Asset...' to embed one, or click 'Use external file' below.",
                True,
                TEXT_MUTED,
            )
            self.screen.blit(empty_1, (list_area.x + 18, list_area.y + 24))
            self.screen.blit(empty_2, (list_area.x + 18, list_area.y + 50))
        else:
            ry = list_area.y + 6 - scroll
            for asset in visible_assets:
                arow = pygame.Rect(list_area.x + 6, ry, list_area.w - 16, 46)
                is_sel = selected_id == asset.id
                hovered = arow.collidepoint(self.mouse_pos) and list_area.collidepoint(self.mouse_pos)
                bg_c = (42, 56, 80) if is_sel else ((32, 37, 50) if hovered else (25, 29, 40))
                pygame.draw.rect(self.screen, bg_c, arow, border_radius=5)
                pygame.draw.rect(
                    self.screen,
                    ACCENT_BLUE if is_sel else (BORDER_HIGHLIGHT if hovered else BORDER_SUBTLE),
                    arow,
                    width=2 if is_sel else 1,
                    border_radius=5,
                )

                icon_rect = pygame.Rect(arow.x + 5, arow.y + 5, 36, 36)
                self._draw_asset_icon(icon_rect, asset)

                tx = icon_rect.right + 10
                name_s = self.font_bold.render(
                    asset.name[:42] + ("..." if len(asset.name) > 42 else ""),
                    True,
                    TEXT_MAIN,
                )
                self.screen.blit(name_s, (tx, arow.y + 5))

                sub_s = self.font_sm.render(
                    f"{asset.kind.upper()}  •  {self._format_byte_size(asset.size_bytes)}  •  asset://{asset.id[:12]}...",
                    True,
                    TEXT_MUTED,
                )
                self.screen.blit(sub_s, (tx, arow.y + 25))

                btn_pick_row = pygame.Rect(arow.right - 66, arow.y + 10, 58, 26)
                if is_sel or hovered:
                    self.draw_button(btn_pick_row, "Select", active=is_sel, accent=(44, 128, 92))

                if list_area.colliderect(arow):
                    def make_picker_row_cbs(aid: str) -> Tuple[Callable[[], None], Callable[[], None]]:
                        def _select_asset_row() -> None:
                            now = time.time()
                            if (
                                self._last_asset_picker_click is not None
                                and self._last_asset_picker_click[0] == aid
                                and (now - self._last_asset_picker_click[1]) <= 0.4
                            ):
                                self._last_asset_picker_click = None
                                self.action_apply_asset_picker_selection(aid)
                                return
                            self._last_asset_picker_click = (aid, now)
                            if self.asset_picker_state is not None:
                                self.asset_picker_state["selected_asset_id"] = aid

                        def _apply_asset_row() -> None:
                            self.action_apply_asset_picker_selection(aid)

                        return _select_asset_row, _apply_asset_row

                    cb_row, cb_apply = make_picker_row_cbs(asset.id)
                    if is_sel or hovered:
                        buttons.append((btn_pick_row, cb_apply))
                        sel_part = pygame.Rect(arow.x, arow.y, btn_pick_row.left - arow.x - 4, arow.h)
                        buttons.append((sel_part, cb_row))
                    else:
                        buttons.append((arow, cb_row))

                ry += row_h

        self.screen.set_clip(old_clip)
        self.draw_vertical_scrollbar(
            list_area.right - 5,
            list_area.y + 2,
            list_area.h - 4,
            scroll,
            max_scroll,
            list_area.h,
            total_h,
        )

        # Footer Bar: 'Use external file' (left) + 'Cancel' & 'Use Selected Asset' (right)
        foot_y = mrect.bottom - 44
        btn_ext = pygame.Rect(mrect.x + 14, foot_y, 152, 30)
        btn_use = pygame.Rect(mrect.right - 160, foot_y, 146, 30)
        btn_cancel = pygame.Rect(btn_use.left - 84, foot_y, 76, 30)

        self.draw_button(btn_ext, "Use external file", accent=(168, 102, 48))
        self.draw_button(btn_cancel, "Cancel")
        has_valid_sel = bool(selected_id and self.project.get_asset(str(selected_id)) is not None)
        self.draw_button(
            btn_use,
            "Use Selected Asset",
            active=has_valid_sel,
            accent=(44, 128, 92),
        )

        def _use_external_file_cb() -> None:
            self.action_apply_asset_picker_external_file()

        def _use_selected_asset_cb() -> None:
            self.action_apply_asset_picker_selection()

        def _cancel_asset_picker_cb() -> None:
            self.asset_picker_state = None

        buttons.append((btn_ext, _use_external_file_cb))
        buttons.append((btn_cancel, _cancel_asset_picker_cb))
        buttons.append((btn_use, _use_selected_asset_cb))

        return buttons

    def render_confirm_dialog(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        """Renders a modal warning / confirmation dialog with Yes and No actions."""
        state = self.confirm_dialog_state
        if state is None:
            return []

        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        drect = self.rect_confirm_dialog
        accent: RGB = state.get("accent", ACCENT_AMBER)
        title = str(state.get("title", "CONFIRM"))
        lines = list(state.get("message_lines", []))
        yes_label = str(state.get("yes_label", "Yes"))
        no_label = str(state.get("no_label", "No"))

        self.draw_modal_window(
            drect,
            title,
            header_h=40,
            border_color=accent,
            border_radius=10,
            backdrop_alpha=185,
            backdrop_color=(8, 9, 14),
            soft_shadow=True,
            title_offset=(18, 9),
        )

        # Warning icon badge
        badge_cx = drect.x + 34
        badge_cy = drect.y + 84
        pygame.draw.circle(self.screen, (52, 40, 20), (badge_cx, badge_cy), 18)
        pygame.draw.circle(self.screen, accent, (badge_cx, badge_cy), 18, width=2)
        excl = self.font_title.render("!", True, accent)
        self.screen.blit(excl, (badge_cx - excl.get_width() // 2, badge_cy - excl.get_height() // 2))

        # Message text lines
        ty = drect.y + 58
        for idx, line in enumerate(lines):
            if line:
                col = TEXT_MAIN if idx == 0 else TEXT_MUTED
                font = self.font_bold if idx == 0 else self.font_sm
                lsurf = font.render(line[:64], True, col)
                self.screen.blit(lsurf, (drect.x + 64, ty))
            ty += 22

        # Footer buttons: No / Yes
        btn_y = drect.bottom - 44
        btn_yes = pygame.Rect(drect.right - 104, btn_y, 88, 30)
        btn_no = pygame.Rect(btn_yes.left - 96, btn_y, 88, 30)

        self.draw_button(btn_no, no_label)
        self.draw_button(btn_yes, yes_label, active=True, accent=(44, 128, 92))

        def _confirm_yes_cb() -> None:
            self.close_confirm_dialog(confirmed=True)

        def _confirm_no_cb() -> None:
            self.close_confirm_dialog(confirmed=False)

        buttons.append((btn_no, _confirm_no_cb))
        buttons.append((btn_yes, _confirm_yes_cb))
        return buttons

    # -----------------------------------------------------------------------
    # Custom Size Modal Window
    # -----------------------------------------------------------------------

    def render_custom_size_modal(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        if not self.custom_size_modal_open:
            return buttons

        mrect = self.rect_custom_size_modal
        hdr_rect = self.draw_modal_window(
            mrect,
            "CUSTOM TEXTURE SIZE",
            header_h=42,
            border_color=ACCENT_BLUE,
            border_radius=10,
            backdrop_alpha=175,
            backdrop_color=(8, 9, 12),
            title_offset=(18, 11),
            header_divider_color=BORDER_SUBTLE,
        )

        close_btn = pygame.Rect(mrect.right - 92, mrect.y + 8, 78, 26)
        self.draw_button(close_btn, "Close [Esc]")
        buttons.append((close_btn, lambda: setattr(self, "custom_size_modal_open", False)))

        sub_s = self.font_sm.render(
            "Enter custom width & height in pixels (16 - 4096)   [Tab to switch field]",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(sub_s, (mrect.x + 18, hdr_rect.bottom + 12))

        def adjust_dim(field: str, factor: float) -> None:
            raw = self.custom_size_w_str if field == "width" else self.custom_size_h_str
            try:
                v = int(raw) if raw.strip() else 512
            except ValueError:
                v = 512
            nv = max(16, min(4096, int(round(v * factor))))
            if field == "width":
                self.custom_size_w_str = str(nv)
            else:
                self.custom_size_h_str = str(nv)

        def swap_wh() -> None:
            self.custom_size_w_str, self.custom_size_h_str = (
                self.custom_size_h_str,
                self.custom_size_w_str,
            )

        # Width Row
        wy = hdr_rect.bottom + 42
        w_lbl = self.font_bold.render("Width (px):", True, TEXT_MAIN)
        self.screen.blit(w_lbl, (mrect.x + 20, wy + 7))

        w_box = pygame.Rect(mrect.x + 120, wy, 145, 32)
        w_active = self.custom_size_active_field == "width"
        pygame.draw.rect(
            self.screen, (14, 18, 24) if w_active else BG_DARK, w_box, border_radius=5
        )
        pygame.draw.rect(
            self.screen,
            ACCENT_BLUE if w_active else BORDER_SUBTLE,
            w_box,
            width=2 if w_active else 1,
            border_radius=5,
        )
        w_disp = f"{self.custom_size_w_str}|" if w_active else self.custom_size_w_str
        w_txt = self.font_bold.render(w_disp, True, TEXT_MAIN)
        self.screen.blit(w_txt, (w_box.x + 10, w_box.y + 7))
        buttons.append((w_box, lambda: setattr(self, "custom_size_active_field", "width")))

        btn_w_half = pygame.Rect(w_box.right + 10, wy + 2, 38, 28)
        btn_w_dbl = pygame.Rect(btn_w_half.right + 6, wy + 2, 38, 28)
        self.draw_button(btn_w_half, "/2")
        self.draw_button(btn_w_dbl, "x2")
        buttons.append((btn_w_half, lambda: adjust_dim("width", 0.5)))
        buttons.append((btn_w_dbl, lambda: adjust_dim("width", 2.0)))

        # Height Row
        hy = wy + 46
        h_lbl = self.font_bold.render("Height (px):", True, TEXT_MAIN)
        self.screen.blit(h_lbl, (mrect.x + 20, hy + 7))

        h_box = pygame.Rect(mrect.x + 120, hy, 145, 32)
        h_active = self.custom_size_active_field == "height"
        pygame.draw.rect(
            self.screen, (14, 18, 24) if h_active else BG_DARK, h_box, border_radius=5
        )
        pygame.draw.rect(
            self.screen,
            ACCENT_BLUE if h_active else BORDER_SUBTLE,
            h_box,
            width=2 if h_active else 1,
            border_radius=5,
        )
        h_disp = f"{self.custom_size_h_str}|" if h_active else self.custom_size_h_str
        h_txt = self.font_bold.render(h_disp, True, TEXT_MAIN)
        self.screen.blit(h_txt, (h_box.x + 10, h_box.y + 7))
        buttons.append((h_box, lambda: setattr(self, "custom_size_active_field", "height")))

        btn_h_half = pygame.Rect(h_box.right + 10, hy + 2, 38, 28)
        btn_h_dbl = pygame.Rect(btn_h_half.right + 6, hy + 2, 38, 28)
        self.draw_button(btn_h_half, "/2")
        self.draw_button(btn_h_dbl, "x2")
        buttons.append((btn_h_half, lambda: adjust_dim("height", 0.5)))
        buttons.append((btn_h_dbl, lambda: adjust_dim("height", 2.0)))

        # Swap button on the right
        btn_swap = pygame.Rect(btn_w_dbl.right + 10, wy + 22, 44, 34)
        self.draw_button(btn_swap, "W<>H")
        buttons.append((btn_swap, swap_wh))

        # Bottom action buttons
        by = mrect.bottom - 46
        pygame.draw.line(self.screen, BORDER_SUBTLE, (mrect.x + 14, by - 10), (mrect.right - 14, by - 10))

        btn_cancel = pygame.Rect(mrect.right - 220, by, 86, 30)
        btn_apply = pygame.Rect(mrect.right - 126, by, 110, 30)
        self.draw_button(btn_cancel, "Cancel")
        self.draw_button(btn_apply, "Apply [Enter]", active=True)
        buttons.append((btn_cancel, lambda: setattr(self, "custom_size_modal_open", False)))
        buttons.append((btn_apply, self.apply_custom_size))

        return buttons

    def render_render_jobs_modal(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        if not self.render_jobs_modal_open:
            return buttons

        mrect = self.rect_render_jobs_modal
        hdr_rect = self.draw_modal_window(
            mrect,
            header_h=42,
            border_color=(56, 128, 168),
            border_radius=10,
            backdrop_alpha=190,
            backdrop_color=(8, 10, 15),
        )

        # Title
        title_s = self.font_title.render(
            f"PROJECT RENDER JOBS  ({len(self.project.render_jobs)} jobs)", True, TEXT_MAIN
        )
        self.screen.blit(title_s, (hdr_rect.x + 16, hdr_rect.y + 11))

        sub_hint = self.font_sm.render(
            "Batch & timeline exports  •  Pillow formats  •  Single still or frame sequence",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(sub_hint, (hdr_rect.x + 280, hdr_rect.y + 14))

        close_btn = pygame.Rect(hdr_rect.right - 92, hdr_rect.y + 8, 78, 26)
        self.draw_button(close_btn, "Close [Esc]", accent=ACCENT_RED)
        buttons.append((close_btn, lambda: setattr(self, "render_jobs_modal_open", False)))

        # Layout columns
        content_y = hdr_rect.bottom + 8
        content_h = mrect.bottom - content_y - 12
        left_w = 280
        left_rect = pygame.Rect(mrect.x + 12, content_y, left_w, content_h)
        right_rect = pygame.Rect(
            left_rect.right + 10, content_y, mrect.right - left_rect.right - 22, content_h
        )

        # --- LEFT COLUMN: Jobs List ---
        pygame.draw.rect(self.screen, (21, 24, 33), left_rect, border_radius=6)
        pygame.draw.rect(self.screen, BORDER_SUBTLE, left_rect, width=1, border_radius=6)

        # Action toolbar for jobs
        tb_rect = pygame.Rect(left_rect.x + 6, left_rect.y + 6, left_rect.w - 12, 28)
        btn_add = pygame.Rect(tb_rect.x, tb_rect.y, 76, 26)
        self.draw_button(btn_add, "+ Add Job", accent=(56, 128, 168))
        buttons.append((btn_add, self.action_add_render_job))

        btn_dup = pygame.Rect(btn_add.right + 5, tb_rect.y, 84, 26)
        self.draw_button(btn_dup, "Duplicate")
        if self.selected_render_job_id:
            buttons.append(
                (
                    btn_dup,
                    lambda: self.action_duplicate_render_job(self.selected_render_job_id or ""),
                )
            )

        btn_del = pygame.Rect(btn_dup.right + 5, tb_rect.y, 72, 26)
        self.draw_button(btn_del, "Delete", accent=ACCENT_RED)
        if self.selected_render_job_id:
            buttons.append(
                (
                    btn_del,
                    lambda: self.action_remove_render_job(self.selected_render_job_id or ""),
                )
            )

        # Jobs List area
        list_y = tb_rect.bottom + 8
        list_clip = pygame.Rect(
            left_rect.x + 6, list_y, left_rect.w - 12, left_rect.bottom - list_y - 6
        )
        old_clip = self.screen.get_clip()
        self.screen.set_clip(list_clip)

        card_h = 56
        item_y = list_clip.y - self.render_jobs_scroll

        for job in self.project.render_jobs:
            is_sel = job.id == self.selected_render_job_id
            card_rect = pygame.Rect(list_clip.x, item_y, list_clip.w, card_h)

            if card_rect.bottom >= list_clip.top and card_rect.top <= list_clip.bottom:
                # Background
                bg_col = (
                    (40, 52, 70)
                    if is_sel
                    else (
                        (28, 32, 44)
                        if card_rect.collidepoint(self.mouse_pos)
                        else (24, 27, 36)
                    )
                )
                pygame.draw.rect(self.screen, bg_col, card_rect, border_radius=5)
                if is_sel:
                    pygame.draw.rect(
                        self.screen, (56, 128, 168), card_rect, width=1, border_radius=5
                    )

                # Enable toggle button
                en_btn = pygame.Rect(card_rect.x + 6, card_rect.y + 14, 38, 26)
                if job.enabled:
                    self.draw_button(en_btn, "ON", True, accent=(44, 128, 92))
                else:
                    self.draw_button(en_btn, "OFF", True, accent=(136, 64, 76))

                def _make_toggle(j=job):
                    return lambda: setattr(j, "enabled", not j.enabled)

                buttons.append((en_btn, _make_toggle(job)))

                # Text / Info
                tx = en_btn.right + 8
                name_s = self.font_bold.render(
                    job.name[:20], True, TEXT_MAIN if is_sel else (200, 205, 215)
                )
                self.screen.blit(name_s, (tx, card_rect.y + 8))

                # Subtitle info
                targets = job.get_target_textures(self.project)
                n_t = len(targets)
                tex_lbl = "1 texture" if n_t == 1 else f"{n_t} textures"
                info_text = f"{tex_lbl} • {job.output_format} • {job.num_frames}f"
                info_s = self.font_sm.render(
                    info_text, True, TEXT_ACCENT if is_sel else TEXT_MUTED
                )
                self.screen.blit(info_s, (tx, card_rect.y + 30))

                # Click on item to select
                def _make_sel(jid=job.id):
                    def _sel():
                        self.selected_render_job_id = jid
                        self.render_job_edit_field = None

                    return _sel

                buttons.append((card_rect, _make_sel(job.id)))

            item_y += card_h + 4

        self.screen.set_clip(old_clip)

        # --- RIGHT COLUMN: Job Properties & Actions ---
        pygame.draw.rect(self.screen, (21, 24, 33), right_rect, border_radius=6)
        pygame.draw.rect(self.screen, BORDER_SUBTLE, right_rect, width=1, border_radius=6)

        selected_job = self.project.get_render_job(self.selected_render_job_id or "")

        if not selected_job:
            hint = self.font_md.render(
                "No Render Job selected. Click '+ Add Job' to create one.", True, TEXT_MUTED
            )
            self.screen.blit(hint, (right_rect.x + 30, right_rect.y + 50))
            return buttons

        rx = right_rect.x + 18
        rw = right_rect.w - 36
        ry = right_rect.y + 14

        # Section Header: Job Name
        lbl_name = self.font_bold.render("Job Name:", True, TEXT_MAIN)
        self.screen.blit(lbl_name, (rx, ry + 5))

        name_box = pygame.Rect(rx + 80, ry, rw - 80, 28)
        is_editing_name = self.render_job_edit_field == "name"
        pygame.draw.rect(
            self.screen, (14, 18, 24) if is_editing_name else BG_DARK, name_box, border_radius=4
        )
        pygame.draw.rect(
            self.screen,
            BORDER_HIGHLIGHT if is_editing_name else BORDER_SUBTLE,
            name_box,
            width=1,
            border_radius=4,
        )

        name_display = (self.render_job_edit_str + "|") if is_editing_name else selected_job.name
        name_surf = self.font_md.render(
            name_display, True, TEXT_ACCENT if is_editing_name else TEXT_MAIN
        )
        self.screen.blit(name_surf, (name_box.x + 8, name_box.y + 5))

        def _start_edit_name():
            self.render_job_edit_field = "name"
            self.render_job_edit_str = selected_job.name

        buttons.append((name_box, _start_edit_name))

        # Row 2: Included Textures with Folder-Aware Hierarchical Selection
        ry += 34
        lbl_inc = self.font_bold.render("Included Textures:", True, TEXT_MAIN)
        self.screen.blit(lbl_inc, (rx, ry + 4))

        renderable_textures = [
            t for t in self.project.textures if not getattr(t, "is_subgraph", False)
        ]
        targets = selected_job.get_target_textures(self.project)
        badge_text = f"({len(targets)}/{len(renderable_textures)} selected)"
        badge_surf = self.font_sm.render(
            badge_text,
            True,
            (160, 235, 180)
            if len(targets) == len(renderable_textures) and targets
            else (TEXT_ACCENT if targets else ACCENT_AMBER),
        )
        self.screen.blit(badge_surf, (rx + lbl_inc.get_width() + 8, ry + 6))

        # Batch Selection Buttons: Select All, Deselect All
        btn_sel_all = pygame.Rect(rx + rw - 176, ry, 80, 24)
        self.draw_button(btn_sel_all, "Select All", accent=ACCENT_BLUE)

        def _do_sel_all():
            selected_job.texture_ids = [
                t.id for t in self.project.textures if not getattr(t, "is_subgraph", False)
            ]

        buttons.append((btn_sel_all, _do_sel_all))

        btn_desel_all = pygame.Rect(btn_sel_all.right + 6, ry, 90, 24)
        self.draw_button(btn_desel_all, "Deselect All")

        def _do_desel_all():
            selected_job.texture_ids = []

        buttons.append((btn_desel_all, _do_desel_all))

        # Hierarchical Tree Box
        ry += 28
        tree_box_h = 162
        tree_box = pygame.Rect(rx, ry, rw, tree_box_h)
        pygame.draw.rect(self.screen, (16, 19, 27), tree_box, border_radius=5)
        pygame.draw.rect(self.screen, BORDER_SUBTLE, tree_box, width=1, border_radius=5)

        tree_clip = tree_box.inflate(-4, -4)
        old_clip_modal = self.screen.get_clip()
        self.screen.set_clip(tree_clip)

        entries = self.project.build_tree_entries(self.render_jobs_collapsed_folders)
        tree_row_h = 24
        ty = tree_clip.y + 4 - self.render_jobs_tex_scroll

        for entry in entries:
            row_rect = pygame.Rect(tree_clip.x + 2, ty, tree_clip.w - 4, tree_row_h)
            indent_x = tree_clip.x + 6 + entry.depth * 16

            if row_rect.bottom >= tree_clip.top and row_rect.top <= tree_clip.bottom:
                is_sub_entry = (
                    entry.kind == "texture"
                    and entry.texture is not None
                    and getattr(entry.texture, "is_subgraph", False)
                )
                hovered = (
                    not is_sub_entry
                    and row_rect.collidepoint(self.mouse_pos)
                    and tree_clip.collidepoint(self.mouse_pos)
                )
                if hovered:
                    pygame.draw.rect(self.screen, (28, 33, 46), row_rect, border_radius=3)

                if entry.kind in ("root", "folder"):
                    # Chevron
                    chev_rect = pygame.Rect(indent_x, ty + 3, 16, 18)
                    chev_str = "▾" if entry.is_expanded else "▸"
                    chev_surf = self.font_sm.render(chev_str, True, TEXT_MAIN)
                    self.screen.blit(chev_surf, (chev_rect.x + 4, chev_rect.y + 1))

                    def _make_chev_toggle(fpath=entry.path):
                        def _tog():
                            if fpath in self.render_jobs_collapsed_folders:
                                self.render_jobs_collapsed_folders.remove(fpath)
                            else:
                                self.render_jobs_collapsed_folders.add(fpath)
                        return _tog

                    c_chev = chev_rect.clip(tree_clip)
                    if c_chev.w > 0 and c_chev.h > 0:
                        buttons.append((c_chev, _make_chev_toggle(entry.path)))

                    # Folder Checkbox
                    f_state, f_sel, f_tot = self.project.get_folder_selection_state(
                        entry.path, selected_job.texture_ids, recursive=True
                    )
                    cb_rect = pygame.Rect(indent_x + 18, ty + 4, 16, 16)
                    draw_checkbox(
                        self.screen,
                        cb_rect,
                        f_state,
                        color=ACCENT_GREEN if f_state == "checked" else ACCENT_AMBER,
                    )

                    def _make_folder_toggle(fpath=entry.path):
                        def _tog():
                            self.project.toggle_folder_selection(selected_job, fpath, recursive=True)
                        return _tog

                    c_cb = cb_rect.clip(tree_clip)
                    if c_cb.w > 0 and c_cb.h > 0:
                        buttons.append((c_cb, _make_folder_toggle(entry.path)))

                    # Folder Icon & Title
                    draw_folder_icon(
                        self.screen,
                        indent_x + 38,
                        ty + 6,
                        is_open=entry.is_expanded,
                        color=TEXT_ACCENT if entry.kind == "root" else FOLDER_GOLD,
                    )
                    folder_label = (entry.name[:22] if entry.kind == "root" else entry.name[:20])
                    f_name_surf = self.font_bold.render(
                        folder_label, True, TEXT_MAIN if entry.kind == "root" else (220, 226, 240)
                    )
                    self.screen.blit(f_name_surf, (indent_x + 58, ty + 3))

                    # Count badge (X/Y)
                    cnt_color = (160, 235, 180) if f_sel == f_tot and f_tot > 0 else (TEXT_ACCENT if f_sel > 0 else TEXT_MUTED)
                    f_cnt_surf = self.font_sm.render(f"({f_sel}/{f_tot})", True, cnt_color)
                    self.screen.blit(f_cnt_surf, (indent_x + 62 + f_name_surf.get_width(), ty + 5))

                    # Label click toggles expand/collapse
                    f_label_rect = pygame.Rect(indent_x + 38, ty, row_rect.right - (indent_x + 38), tree_row_h)
                    c_lbl = f_label_rect.clip(tree_clip)
                    if c_lbl.w > 0 and c_lbl.h > 0:
                        buttons.append((c_lbl, _make_chev_toggle(entry.path)))

                elif entry.kind == "texture" and entry.texture is not None:
                    tex = entry.texture
                    is_sub = getattr(tex, "is_subgraph", False)

                    cb_rect = pygame.Rect(indent_x + 18, ty + 4, 16, 16)
                    thumb_rect = pygame.Rect(indent_x + 38, ty + 4, 16, 16)

                    if is_sub:
                        # Disabled / non-interactive indicator for subgraphs
                        pygame.draw.rect(self.screen, (20, 23, 31), cb_rect, border_radius=3)
                        pygame.draw.rect(self.screen, (46, 52, 68), cb_rect, width=1, border_radius=3)
                        pygame.draw.line(
                            self.screen,
                            (74, 82, 102),
                            (cb_rect.x + 4, cb_rect.centery),
                            (cb_rect.right - 4, cb_rect.centery),
                            2,
                        )

                        # Dimmed thumbnail preview
                        thumb_surf = self.texture_thumbs.get(tex.id)
                        if thumb_surf is not None:
                            mini_thumb = pygame.transform.scale(thumb_surf, (16, 16))
                            self.screen.blit(mini_thumb, thumb_rect)
                            dim_s = pygame.Surface((16, 16), pygame.SRCALPHA)
                            dim_s.fill((12, 14, 20, 140))
                            self.screen.blit(dim_s, thumb_rect.topleft)
                        else:
                            pygame.draw.rect(self.screen, BG_DARK, thumb_rect, border_radius=2)
                            pygame.draw.rect(self.screen, (46, 52, 68), thumb_rect, width=1, border_radius=2)

                        # Muted subgraph name
                        t_name_surf = self.font_sm.render(
                            tex.name[:22], True, (105, 112, 130)
                        )
                        self.screen.blit(t_name_surf, (indent_x + 58, ty + 4))

                        # Non-renderable Subgraph badge on the right
                        sub_badge_txt = "Subgraph (Not stand-alone)"
                        sub_info_surf = self.font_sm.render(sub_badge_txt, True, (96, 152, 176))
                        self.screen.blit(
                            sub_info_surf,
                            (row_rect.right - sub_info_surf.get_width() - 8, ty + 4),
                        )
                    else:
                        is_checked = tex.id in selected_job.texture_ids

                        # Checkbox
                        draw_checkbox(
                            self.screen,
                            cb_rect,
                            "checked" if is_checked else "unchecked",
                            color=ACCENT_BLUE,
                        )

                        # Thumbnail preview
                        thumb_surf = self.texture_thumbs.get(tex.id)
                        if thumb_surf is not None:
                            mini_thumb = pygame.transform.scale(thumb_surf, (16, 16))
                            self.screen.blit(mini_thumb, thumb_rect)
                        else:
                            pygame.draw.rect(self.screen, BG_DARK, thumb_rect, border_radius=2)
                            pygame.draw.rect(self.screen, BORDER_SUBTLE, thumb_rect, width=1, border_radius=2)

                        # Texture Name
                        t_name_surf = self.font_bold.render(
                            tex.name[:24], True, TEXT_MAIN if is_checked else TEXT_MUTED
                        )
                        self.screen.blit(t_name_surf, (indent_x + 58, ty + 3))

                        # Texture Dimensions
                        t_info_surf = self.font_sm.render(f"{tex.width}×{tex.height}", True, TEXT_MUTED)
                        self.screen.blit(
                            t_info_surf, (row_rect.right - t_info_surf.get_width() - 8, ty + 5)
                        )

                        # Toggle texture on click
                        def _make_tex_toggle(tid=tex.id):
                            def _tog():
                                selected_job.toggle_texture(tid)
                            return _tog

                        c_tex = row_rect.clip(tree_clip)
                        if c_tex.w > 0 and c_tex.h > 0:
                            buttons.append((c_tex, _make_tex_toggle(tex.id)))

            ty += tree_row_h + 2

        total_tree_h = len(entries) * (tree_row_h + 2) + 6
        max_tree_scroll = max(0, total_tree_h - tree_clip.h)
        self.render_jobs_tex_scroll = max(0, min(self.render_jobs_tex_scroll, max_tree_scroll))

        self.screen.set_clip(old_clip_modal)

        if max_tree_scroll > 0:
            sb_track = pygame.Rect(tree_box.right - 8, tree_box.y + 4, 5, tree_box.h - 8)
            pygame.draw.rect(self.screen, (24, 28, 38), sb_track, border_radius=2)
            thumb_ratio = max(0.15, tree_clip.h / max(1, total_tree_h))
            thumb_h = int(sb_track.h * thumb_ratio)
            scroll_pct = self.render_jobs_tex_scroll / max(1, max_tree_scroll)
            thumb_y = sb_track.y + int((sb_track.h - thumb_h) * scroll_pct)
            sb_thumb = pygame.Rect(sb_track.x, thumb_y, sb_track.w, thumb_h)
            pygame.draw.rect(self.screen, (70, 80, 105), sb_thumb, border_radius=2)

        ry += tree_box_h + 10

        # Row 4: Output Format (Pillow)
        ry += 6
        lbl_fmt = self.font_bold.render("Format (Pillow):", True, TEXT_MAIN)
        self.screen.blit(lbl_fmt, (rx, ry + 4))

        fmt_x = rx + 120
        for pfmt in COMMON_PILLOW_FORMATS:
            is_active_fmt = selected_job.output_format.upper() == pfmt
            fbtn = pygame.Rect(fmt_x, ry, 48, 24)
            self.draw_button(
                fbtn,
                pfmt,
                active=is_active_fmt,
                accent=(44, 128, 92) if is_active_fmt else None,
            )

            def _make_set_fmt(fmt=pfmt):
                return lambda: setattr(selected_job, "output_format", fmt)

            buttons.append((fbtn, _make_set_fmt(pfmt)))
            fmt_x += 52

        # Format cycler for any other Pillow format
        btn_prev_pfmt = pygame.Rect(fmt_x + 6, ry, 26, 24)
        self.draw_button(btn_prev_pfmt, "◀")

        def _prev_pfmt():
            idx = (
                PILLOW_SAVE_FORMATS.index(selected_job.output_format.upper())
                if selected_job.output_format.upper() in PILLOW_SAVE_FORMATS
                else 0
            )
            selected_job.output_format = PILLOW_SAVE_FORMATS[
                (idx - 1) % len(PILLOW_SAVE_FORMATS)
            ]

        buttons.append((btn_prev_pfmt, _prev_pfmt))

        btn_next_pfmt = pygame.Rect(btn_prev_pfmt.right + 4, ry, 26, 24)
        self.draw_button(btn_next_pfmt, "▶")

        def _next_pfmt():
            idx = (
                PILLOW_SAVE_FORMATS.index(selected_job.output_format.upper())
                if selected_job.output_format.upper() in PILLOW_SAVE_FORMATS
                else 0
            )
            selected_job.output_format = PILLOW_SAVE_FORMATS[
                (idx + 1) % len(PILLOW_SAVE_FORMATS)
            ]

        buttons.append((btn_next_pfmt, _next_pfmt))

        # Row 5: Timeline (Start, End, FPS)
        ry += 38
        # Start Time
        lbl_st = self.font_bold.render("Start (s):", True, TEXT_MAIN)
        self.screen.blit(lbl_st, (rx, ry + 4))
        st_box = pygame.Rect(rx + 68, ry, 60, 24)
        is_ed_st = self.render_job_edit_field == "start_time"
        pygame.draw.rect(
            self.screen, (14, 18, 24) if is_ed_st else BG_DARK, st_box, border_radius=4
        )
        pygame.draw.rect(
            self.screen,
            BORDER_HIGHLIGHT if is_ed_st else BORDER_SUBTLE,
            st_box,
            width=1,
            border_radius=4,
        )
        st_text = (self.render_job_edit_str + "|") if is_ed_st else f"{selected_job.start_time:.2f}"
        st_surf = self.font_md.render(st_text, True, TEXT_ACCENT if is_ed_st else TEXT_MAIN)
        self.screen.blit(st_surf, (st_box.x + 6, st_box.y + 3))

        def _start_edit_st():
            self.render_job_edit_field = "start_time"
            self.render_job_edit_str = f"{selected_job.start_time:.2f}"

        buttons.append((st_box, _start_edit_st))

        st_minus = pygame.Rect(st_box.right + 4, ry, 30, 24)
        self.draw_button(st_minus, "-.5")
        buttons.append(
            (
                st_minus,
                lambda: setattr(
                    selected_job, "start_time", max(0.0, round(selected_job.start_time - 0.5, 3))
                ),
            )
        )
        st_plus = pygame.Rect(st_minus.right + 2, ry, 30, 24)
        self.draw_button(st_plus, "+.5")
        buttons.append(
            (
                st_plus,
                lambda: setattr(
                    selected_job, "start_time", round(selected_job.start_time + 0.5, 3)
                ),
            )
        )

        # End Time
        lbl_et = self.font_bold.render("End (s):", True, TEXT_MAIN)
        self.screen.blit(lbl_et, (st_plus.right + 12, ry + 4))
        et_box = pygame.Rect(st_plus.right + 72, ry, 60, 24)
        is_ed_et = self.render_job_edit_field == "end_time"
        pygame.draw.rect(
            self.screen, (14, 18, 24) if is_ed_et else BG_DARK, et_box, border_radius=4
        )
        pygame.draw.rect(
            self.screen,
            BORDER_HIGHLIGHT if is_ed_et else BORDER_SUBTLE,
            et_box,
            width=1,
            border_radius=4,
        )
        et_text = (self.render_job_edit_str + "|") if is_ed_et else f"{selected_job.end_time:.2f}"
        et_surf = self.font_md.render(et_text, True, TEXT_ACCENT if is_ed_et else TEXT_MAIN)
        self.screen.blit(et_surf, (et_box.x + 6, et_box.y + 3))

        def _start_edit_et():
            self.render_job_edit_field = "end_time"
            self.render_job_edit_str = f"{selected_job.end_time:.2f}"

        buttons.append((et_box, _start_edit_et))

        et_minus = pygame.Rect(et_box.right + 4, ry, 30, 24)
        self.draw_button(et_minus, "-.5")
        buttons.append(
            (
                et_minus,
                lambda: setattr(
                    selected_job, "end_time", max(0.0, round(selected_job.end_time - 0.5, 3))
                ),
            )
        )
        et_plus = pygame.Rect(et_minus.right + 2, ry, 30, 24)
        self.draw_button(et_plus, "+.5")
        buttons.append(
            (
                et_plus,
                lambda: setattr(selected_job, "end_time", round(selected_job.end_time + 0.5, 3)),
            )
        )

        btn_still = pygame.Rect(et_plus.right + 4, ry, 40, 24)
        self.draw_button(btn_still, "Still")
        buttons.append(
            (btn_still, lambda: setattr(selected_job, "end_time", selected_job.start_time))
        )

        # FPS
        lbl_fps = self.font_bold.render("FPS:", True, TEXT_MAIN)
        self.screen.blit(lbl_fps, (btn_still.right + 12, ry + 4))
        fps_box = pygame.Rect(btn_still.right + 50, ry, 40, 24)
        is_ed_fps = self.render_job_edit_field == "fps"
        pygame.draw.rect(
            self.screen, (14, 18, 24) if is_ed_fps else BG_DARK, fps_box, border_radius=4
        )
        pygame.draw.rect(
            self.screen,
            BORDER_HIGHLIGHT if is_ed_fps else BORDER_SUBTLE,
            fps_box,
            width=1,
            border_radius=4,
        )
        fps_text = (self.render_job_edit_str + "|") if is_ed_fps else str(selected_job.fps)
        fps_surf = self.font_md.render(fps_text, True, TEXT_ACCENT if is_ed_fps else TEXT_MAIN)
        self.screen.blit(fps_surf, (fps_box.x + 6, fps_box.y + 3))

        def _start_edit_fps():
            self.render_job_edit_field = "fps"
            self.render_job_edit_str = str(selected_job.fps)

        buttons.append((fps_box, _start_edit_fps))

        # Row 6: Resolution Override (Width x Height)
        ry += 36
        lbl_res = self.font_bold.render("Override Res:", True, TEXT_MAIN)
        self.screen.blit(lbl_res, (rx, ry + 4))

        # Width Input Box
        w_box = pygame.Rect(rx + 110, ry, 60, 24)
        is_ed_w = self.render_job_edit_field == "override_width"
        pygame.draw.rect(
            self.screen, (14, 18, 24) if is_ed_w else BG_DARK, w_box, border_radius=4
        )
        pygame.draw.rect(
            self.screen,
            BORDER_HIGHLIGHT if is_ed_w else BORDER_SUBTLE,
            w_box,
            width=1,
            border_radius=4,
        )
        w_text = (self.render_job_edit_str + "|") if is_ed_w else (str(selected_job.override_width) if selected_job.override_width else "Native")
        w_surf = self.font_md.render(w_text, True, TEXT_ACCENT if is_ed_w else ((255, 215, 115) if selected_job.override_width else TEXT_MUTED))
        self.screen.blit(w_surf, (w_box.x + 6, w_box.y + 3))

        def _start_edit_w():
            self.render_job_edit_field = "override_width"
            self.render_job_edit_str = str(selected_job.override_width) if selected_job.override_width else ""

        buttons.append((w_box, _start_edit_w))

        # 'x' label
        lbl_x = self.font_bold.render("×", True, TEXT_MUTED)
        self.screen.blit(lbl_x, (w_box.right + 6, ry + 3))

        # Height Input Box
        h_box = pygame.Rect(w_box.right + 20, ry, 60, 24)
        is_ed_h = self.render_job_edit_field == "override_height"
        pygame.draw.rect(
            self.screen, (14, 18, 24) if is_ed_h else BG_DARK, h_box, border_radius=4
        )
        pygame.draw.rect(
            self.screen,
            BORDER_HIGHLIGHT if is_ed_h else BORDER_SUBTLE,
            h_box,
            width=1,
            border_radius=4,
        )
        h_text = (self.render_job_edit_str + "|") if is_ed_h else (str(selected_job.override_height) if selected_job.override_height else "Native")
        h_surf = self.font_md.render(h_text, True, TEXT_ACCENT if is_ed_h else ((255, 215, 115) if selected_job.override_height else TEXT_MUTED))
        self.screen.blit(h_surf, (h_box.x + 6, h_box.y + 3))

        def _start_edit_h():
            self.render_job_edit_field = "override_height"
            self.render_job_edit_str = str(selected_job.override_height) if selected_job.override_height else ""

        buttons.append((h_box, _start_edit_h))

        # Quick preset buttons: Native (reset), 512, 1024, 2048
        preset_x = h_box.right + 12
        presets = [
            ("Native", None, None),
            ("512", 512, 512),
            ("1024", 1024, 1024),
            ("2048", 2048, 2048),
        ]
        for pname, pw, ph in presets:
            pbtn = pygame.Rect(preset_x, ry, 50 if pname == "Native" else 42, 24)
            is_active = (selected_job.override_width == pw and selected_job.override_height == ph)
            self.draw_button(pbtn, pname, active=is_active)
            def _apply_preset(w=pw, h=ph):
                selected_job.override_width = w
                selected_job.override_height = h
                self.render_job_edit_field = None
            buttons.append((pbtn, _apply_preset))
            preset_x = pbtn.right + 4

        # Row 7: Override output dir
        ry += 36
        lbl_outdir = self.font_bold.render("Output Dir:", True, TEXT_MAIN)
        self.screen.blit(lbl_outdir, (rx, ry + 4))

        outdir_width = 290
        outdir_box = pygame.Rect(rx + 110, ry, outdir_width, 24)
        is_ed_outdir = self.render_job_edit_field == 'output_dir'

        pygame.draw.rect(
            self.screen, (14, 18, 24) if is_ed_outdir else BG_DARK, outdir_box, border_radius=4
        )
        pygame.draw.rect(
            self.screen,
            BORDER_HIGHLIGHT if is_ed_outdir else BORDER_SUBTLE,
            outdir_box,
            width=1,
            border_radius=4,
        )
        outdir_text = (self.render_job_edit_str + "|") if is_ed_outdir else (str(selected_job.output_dir) if selected_job.output_dir else "Default")
        outdir_surf = self.font_md.render(outdir_text, True, TEXT_ACCENT if is_ed_outdir else ((255, 215, 115) if selected_job.output_dir else TEXT_MUTED))
        self.screen.blit(outdir_surf, (outdir_box.x + 6, outdir_box.y + 3))

        def _start_edit_outdir():
            self.render_job_edit_field = "output_dir"
            self.render_job_edit_str = str(selected_job.output_dir) if selected_job.output_dir else ""

        buttons.append((outdir_box, _start_edit_outdir))

        outdir_dialog_box = pygame.Rect(rx + 110 + outdir_width + 10, ry, 80, 24)
        self.draw_button(outdir_dialog_box, "Browse...")

        def _browse_outdir():
            self.exit_text_edit_state()
            default_out = default_exports_dir()
            default_out.mkdir(parents=True, exist_ok=True)
            chosen = self._run_native_file_dialog(
                "dir",
                title="Render Job Output Directory",
                initialdir=str(default_out.resolve()),
            )
            if chosen:
                self.push_undo_snapshot("Set Render Job Output Dir")
                selected_job.output_dir = chosen

        buttons.append((outdir_dialog_box, _browse_outdir))

        # Row 7b: Sub-directory with Render Job's name option
        ry += 32
        cb_sub_rect = pygame.Rect(rx + 110, ry, 18, 18)
        is_sub = bool(selected_job.sub_directory)
        draw_checkbox(
            self.screen,
            cb_sub_rect,
            "checked" if is_sub else "unchecked",
            color=ACCENT_BLUE,
        )

        lbl_sub = self.font_md.render(
            "Sub-directory with Render Job's Name",
            True,
            TEXT_MAIN if is_sub else TEXT_MUTED,
        )
        self.screen.blit(lbl_sub, (cb_sub_rect.right + 8, ry + 1))

        sub_click_rect = pygame.Rect(
            rx + 110, ry, cb_sub_rect.w + 8 + lbl_sub.get_width() + 10, 20
        )

        def _toggle_subdir():
            self.render_job_edit_field = None
            self.push_undo_snapshot("Toggle Render Job Sub-directory")
            selected_job.sub_directory = not selected_job.sub_directory

        buttons.append((sub_click_rect, _toggle_subdir))

        # Row 8: Calculated Frame Count & Resolution Banner
        ry += 30
        frames_banner = pygame.Rect(rx, ry, rw, 40)
        pygame.draw.rect(self.screen, (28, 38, 52), frames_banner, border_radius=6)
        pygame.draw.rect(self.screen, (56, 128, 168), frames_banner, width=1, border_radius=6)

        n_frames = selected_job.num_frames
        res_info = f"  •  Size: {selected_job.override_width}x{selected_job.override_height} (Override)" if (selected_job.override_width or selected_job.override_height) else "  •  Size: Native Texture Resolution"
        if n_frames == 1:
            res_str = f"Resulting Frames: 1 FRAME (Still Image)  •  Time: {selected_job.start_time:.3f}s{res_info}"
        else:
            duration = max(0.0, selected_job.end_time - selected_job.start_time)
            res_str = f"Resulting Frames: {n_frames} FRAMES SEQUENCE  •  {duration:.2f}s duration @ {selected_job.fps} FPS{res_info}"
        res_surf = self.font_bold.render(
            res_str, True, (255, 215, 115) if n_frames > 1 else (160, 235, 180)
        )
        self.screen.blit(res_surf, (frames_banner.x + 12, frames_banner.y + 11))

        # Row 9: Output Filesystem Path (as required by prompt)
        ry += 48
        path_box = pygame.Rect(rx, ry, rw, 64)
        pygame.draw.rect(self.screen, (16, 18, 24), path_box, border_radius=6)
        pygame.draw.rect(self.screen, BORDER_SUBTLE, path_box, width=1, border_radius=6)

        lbl_path_title = self.font_bold.render("Output Filesystem Path Preview:", True, TEXT_MUTED)
        self.screen.blit(lbl_path_title, (path_box.x + 12, path_box.y + 8))

        # Sample target texture
        targets = selected_job.get_target_textures(self.project)
        sample_tex = targets[0] if targets else None

        if sample_tex:
            frame_num = 0 if selected_job.num_frames > 1 else None
            computed_path = selected_job.compute_output_path(
                self.project.name, sample_tex, frame_num
            )
            path_str = str(computed_path).replace("\\", "/")
            if len(targets) > 1:
                path_str += f"  (+{len(targets) - 1} more)"
        else:
            path_str = "(No textures selected for this job)"

        path_surf = self.font_bold.render(path_str, True, TEXT_ACCENT if targets else TEXT_MUTED)
        self.screen.blit(path_surf, (path_box.x + 12, path_box.y + 26))

        sub_pat = "{Job}/" if selected_job.sub_directory else ""
        fmt_hint = self.font_sm.render(
            f"Pattern: exports/{{Project}}/{sub_pat}{{Folder}}/{{Texture}}.ext (1 frame) or .../{{Texture}}/{{Texture}}_{{Frame}}.ext (Sequence)",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(fmt_hint, (path_box.x + 12, path_box.y + 44))

        # Row 10: Execution Buttons & Status
        ry += 72
        num_targets = len(targets)
        btn_run_sel = pygame.Rect(rx, ry, 210, 32)
        if self.render_progress_running:
            self.draw_button(
                btn_run_sel,
                f"⏳ Rendering ({self.render_progress_done}/{self.render_progress_total})",
                active=True,
                accent=(56, 128, 168),
            )
            def _show_prog() -> None:
                self.render_progress_dialog_open = True
            buttons.append((btn_run_sel, _show_prog))
        else:
            self.draw_button(
                btn_run_sel,
                f"▶ Run Selected Job ({num_targets} tex)",
                active=bool(num_targets),
                accent=(56, 128, 168),
            )
            buttons.append((btn_run_sel, lambda: self.action_run_render_jobs([selected_job])))

        enabled_jobs = [j for j in self.project.render_jobs if j.enabled]
        btn_run_all = pygame.Rect(btn_run_sel.right + 12, ry, 230, 32)
        if self.render_progress_running:
            self.draw_button(
                btn_run_all,
                "View Progress Dialog...",
                active=True,
                accent=(44, 128, 92),
            )
            def _show_prog_all() -> None:
                self.render_progress_dialog_open = True
            buttons.append((btn_run_all, _show_prog_all))
        else:
            self.draw_button(
                btn_run_all,
                f"▶▶ Run All Enabled ({len(enabled_jobs)})",
                active=bool(enabled_jobs),
                accent=(44, 128, 92),
            )
            buttons.append((btn_run_all, self.action_run_all_enabled_render_jobs))

        if self.render_jobs_status:
            stat_surf = self.font_sm.render(self.render_jobs_status, True, (160, 235, 180))
            self.screen.blit(stat_surf, (rx, ry + 38))

        return buttons

    # -----------------------------------------------------------------------
    # Background Render Progress Dialog
    # -----------------------------------------------------------------------

    def render_progress_dialog(self) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        if not self.render_progress_dialog_open:
            return buttons

        drect = self.rect_render_progress_dialog
        border_col = BORDER_HIGHLIGHT if self.render_progress_running else (
            (210, 80, 80) if self.render_progress_cancel_requested else (60, 175, 105)
        )
        hdr_rect = self.draw_modal_window(
            drect,
            header_h=40,
            border_color=border_col,
            border_radius=10,
            backdrop_alpha=175,
            backdrop_color=(8, 9, 12),
        )

        # Status dot & title
        dot_col = (80, 200, 255) if self.render_progress_running else (
            (220, 80, 80) if self.render_progress_cancel_requested else (60, 205, 115)
        )
        pygame.draw.circle(self.screen, dot_col, (hdr_rect.x + 18, hdr_rect.centery), 5)

        title_text = "Rendering in Background..." if self.render_progress_running else (
            "Render Cancelled" if self.render_progress_cancel_requested else "Render Completed"
        )
        hdr_surf = self.font_bold.render(title_text, True, TEXT_MAIN)
        self.screen.blit(hdr_surf, (hdr_rect.x + 32, hdr_rect.centery - hdr_surf.get_height() // 2))

        # Progress counter text: "Rendered frames: X / Y (Z%)"
        done = self.render_progress_done
        total = max(1, self.render_progress_total)
        ratio = min(1.0, max(0.0, done / total))
        pct = int(round(ratio * 100))

        counter_str = f"Rendered frames: {done} / {self.render_progress_total}  ({pct}%)"
        counter_surf = self.font_bold.render(counter_str, True, TEXT_ACCENT if self.render_progress_running else TEXT_MAIN)
        self.screen.blit(counter_surf, (drect.x + 24, drect.y + 54))

        # Progress bar
        bar_rect = pygame.Rect(drect.x + 24, drect.y + 86, drect.w - 48, 22)
        fill_col = (56, 140, 220) if self.render_progress_running else (
            (210, 80, 80) if self.render_progress_cancel_requested else (52, 175, 102)
        )
        self.draw_progress_bar(bar_rect, ratio, fill_color=fill_col)

        # Detail text / current item / errors
        detail_y = drect.y + 118
        if self.render_progress_running:
            cur_text = f"Current: {self.render_progress_current_desc}"
            if len(cur_text) > 52:
                cur_text = cur_text[:50] + "…"
            d_surf = self.font_sm.render(cur_text, True, TEXT_MUTED)
            self.screen.blit(d_surf, (drect.x + 24, detail_y))

            elapsed = time.time() - self.render_progress_start_time if self.render_progress_start_time > 0 else 0.0
            el_surf = self.font_sm.render(f"Elapsed: {elapsed:.1f}s", True, TEXT_MUTED)
            self.screen.blit(el_surf, (drect.right - 24 - el_surf.get_width(), detail_y))
        else:
            if self.render_progress_errors:
                err_text = f"Errors ({len(self.render_progress_errors)}): {self.render_progress_errors[0]}"
                if len(err_text) > 55:
                    err_text = err_text[:53] + "…"
                d_surf = self.font_sm.render(err_text, True, (240, 110, 110))
            elif self.render_progress_cancel_requested:
                d_surf = self.font_sm.render("Render was stopped before all frames completed.", True, (240, 140, 100))
            else:
                d_surf = self.font_sm.render(
                    f"All {self.render_progress_done} frame(s) saved in {self.render_progress_elapsed:.2f}s to exports/",
                    True,
                    (150, 235, 170),
                )
            self.screen.blit(d_surf, (drect.x + 24, detail_y))

        # Bottom buttons
        btn_y = drect.bottom - 46
        if self.render_progress_running:
            btn_cancel = pygame.Rect(drect.right - 120, btn_y, 96, 30)
            cancel_lbl = "Cancelling..." if self.render_progress_cancel_requested else "Cancel"
            self.draw_button(btn_cancel, cancel_lbl, accent=ACCENT_RED)

            def _cancel() -> None:
                self.render_progress_cancel_requested = True

            buttons.append((btn_cancel, _cancel))

            btn_hide = pygame.Rect(btn_cancel.left - 116, btn_y, 104, 30)
            self.draw_button(btn_hide, "Hide Dialog")

            def _hide() -> None:
                self.render_progress_dialog_open = False

            buttons.append((btn_hide, _hide))
        else:
            btn_close = pygame.Rect(drect.right - 110, btn_y, 86, 30)
            self.draw_button(btn_close, "Close", accent=(56, 128, 168))

            def _close() -> None:
                self.render_progress_dialog_open = False

            buttons.append((btn_close, _close))

        return buttons

    # -----------------------------------------------------------------------
    # Slider Value Helper & Port Hit Testing
    # -----------------------------------------------------------------------

    def update_slider_from_mouse(
        self,
        node_id: str,
        pdef: ParamDef,
        rect: pygame.Rect,
        channel: Optional[int],
        mx: int,
    ) -> None:
        tex = self.project.active_texture
        if not tex or node_id not in tex.nodes:
            return
        node = tex.nodes[node_id]
        ratio = max(0.0, min(1.0, (mx - rect.x) / max(1.0, float(rect.w))))

        if channel is not None:
            col = list(node.params.get(pdef.name, pdef.default))
            new_c = int(round(ratio * 255.0))
            if col[channel] != new_c:
                col[channel] = new_c
                new_col_tuple = (col[0], col[1], col[2])
                node.params[pdef.name] = new_col_tuple
                if pdef.name == "alpha_color":
                    node.params["AlphaColor"] = new_col_tuple
                elif pdef.name == "AlphaColor":
                    node.params["alpha_color"] = new_col_tuple
                self.trigger_active_rebuild(fast_preview_first=True)
        elif pdef.param_type == "int":
            new_v = int(round(pdef.min_val + ratio * (pdef.max_val - pdef.min_val)))
            if node.params.get(pdef.name) != new_v:
                node.params[pdef.name] = new_v
                self.trigger_active_rebuild(fast_preview_first=True)
        else:
            raw_v = pdef.min_val + ratio * (pdef.max_val - pdef.min_val)
            new_v = round(raw_v / pdef.step) * pdef.step
            new_v = max(pdef.min_val, min(pdef.max_val, new_v))
            if abs(float(node.params.get(pdef.name, 0.0)) - new_v) > 1e-5:
                node.params[pdef.name] = new_v
                if pdef.name == "enable_alpha":
                    node.params["Alpha"] = new_v
                elif pdef.name == "alpha_color":
                    node.params["AlphaColor"] = new_v
                elif pdef.name == "threshold":
                    node.params["Threshold"] = new_v
                self.trigger_active_rebuild(fast_preview_first=True)

    def find_port_at(
        self, tex: TextureGraph, pos: Tuple[int, int]
    ) -> Optional[Tuple[Node, PortDef, bool]]:
        hit_r = max(10, int(11 * self.graph_zoom))
        for node in reversed(list(tex.nodes.values())):
            spec = NODE_SPECS[node.node_type]
            for p in spec.outputs:
                px, py = self.get_port_screen_pos(node, p.name, is_output=True)
                if math.hypot(pos[0] - px, pos[1] - py) <= hit_r:
                    return (node, p, True)
            for p in spec.inputs:
                px, py = self.get_port_screen_pos(node, p.name, is_output=False)
                if math.hypot(pos[0] - px, pos[1] - py) <= hit_r:
                    return (node, p, False)
        return None

    # -----------------------------------------------------------------------
    # Main Event & Render Loop
    # -----------------------------------------------------------------------

    def run(self, max_frames: Optional[int] = None) -> None:
        if self.headless:
            from texturang.headless import render_project_headless
            render_project_headless(
                self.project,
                render_job_name_or_id=self.render_job,
                output_dir=self.output_dir,
            )
            self.worker.shutdown()
            pygame.quit()
            return

        running = True
        frame_count = 0

        ui_buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        ui_sliders: List[Tuple[str, ParamDef, pygame.Rect, Optional[int]]] = []
        file_menu_buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        menu_buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        tree_ctx_buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        node_ctx_buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        modal_buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        modal_rgb_sliders: List[Tuple[int, pygame.Rect]] = []
        assets_modal_buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        asset_picker_buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        custom_size_buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        render_jobs_buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        progress_dialog_buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        confirm_dialog_buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        timeline_buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        draggable_tree_rows: List[Tuple[pygame.Rect, str, str, str]] = []

        # Populate initial button rects so frame-0 events can dispatch immediately
        tree_btns, draggable_tree_rows = self.render_left_texture_tree()
        ui_buttons.extend(tree_btns)
        ui_buttons.extend(self.render_center_viewport())
        insp_btns, ui_sliders = self.render_right_inspector()
        ui_buttons.extend(insp_btns)
        ui_buttons.extend(self.render_node_library())
        ui_buttons.extend(self.render_bottom_node_graph())
        ui_buttons.extend(self.render_recent_nodes_panel())
        ui_buttons.extend(self.render_timeline())
        ui_buttons.extend(self.render_toolbar())
        file_menu_buttons = self.render_file_menu()
        menu_buttons = self.render_add_node_menu()
        tree_ctx_buttons = self.render_tree_context_menu()
        node_ctx_buttons = self.render_node_context_menu()
        modal_buttons, modal_rgb_sliders = self.render_palettes_modal()
        assets_modal_buttons = self.render_assets_modal()
        asset_picker_buttons = self.render_asset_picker_modal()
        custom_size_buttons = self.render_custom_size_modal()
        render_jobs_buttons = self.render_render_jobs_modal()
        progress_dialog_buttons = self.render_progress_dialog()
        confirm_dialog_buttons = self.render_confirm_dialog()

        while running:
            self.mouse_pos = pygame.mouse.get_pos()
            self.process_worker_results()
            self.poll_watched_files()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.VIDEORESIZE:
                    self.win_w = max(960, event.w)
                    self.win_h = max(640, event.h)
                    self.screen = pygame.display.set_mode(
                        (self.win_w, self.win_h), pygame.RESIZABLE | pygame.DOUBLEBUF
                    )

                elif event.type == pygame.KEYDOWN:
                    if self.confirm_dialog_state is not None:
                        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                            self.close_confirm_dialog(confirmed=True)
                        elif event.key == pygame.K_ESCAPE:
                            self.close_confirm_dialog(confirmed=False)
                        continue

                    ctrl_held = bool(
                        event.mod & (pygame.KMOD_CTRL | getattr(pygame, "KMOD_GUI", 0) | getattr(pygame, "KMOD_META", 0))
                    )
                    shift_held = bool(event.mod & pygame.KMOD_SHIFT)
                    if ctrl_held and event.key == pygame.K_s:
                        if shift_held:
                            self.action_save_project(save_as=True)
                        else:
                            self.action_save_project(save_as=False)
                        continue

                    if self.is_typing_text:
                        has_cmd_mod = bool(
                            event.mod & (pygame.KMOD_CTRL | pygame.KMOD_ALT | pygame.KMOD_META)
                        )
                        if self.text_edit is not None:
                            kind, tid, cur_s = self.text_edit
                            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                                self.commit_text_edit(apply_changes=True)
                            elif event.key == pygame.K_ESCAPE:
                                self.commit_text_edit(apply_changes=False)
                            elif event.key == pygame.K_BACKSPACE:
                                if kind == "node_param_float" and self.float_param_select_all:
                                    self.text_edit = (kind, tid, "")
                                    self.float_param_select_all = False
                                else:
                                    self.text_edit = (kind, tid, cur_s[:-1])
                            elif event.key == pygame.K_DELETE:
                                if kind == "node_param_float" and self.float_param_select_all:
                                    self.text_edit = (kind, tid, "")
                                    self.float_param_select_all = False
                            elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                                self.float_param_select_all = False
                            elif ctrl_held and event.key == pygame.K_a:
                                if kind == "node_param_float":
                                    self.float_param_select_all = True
                            elif (
                                not has_cmd_mod
                                and event.unicode
                                and event.unicode.isprintable()
                                and len(cur_s)
                                < (
                                    128
                                    if kind in ("node_param_path", "node_param_text")
                                    else (64 if kind == "asset_name" else 28)
                                )
                            ):
                                if kind == "node_param_float":
                                    if event.unicode in "0123456789.-+eE,":
                                        if self.float_param_select_all:
                                            self.text_edit = (kind, tid, event.unicode)
                                            self.float_param_select_all = False
                                        else:
                                            self.text_edit = (kind, tid, cur_s + event.unicode)
                                else:
                                    self.text_edit = (kind, tid, cur_s + event.unicode)
                        elif self.comment_edit is not None:
                            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                                self.commit_comment_edit(apply_changes=True)
                            elif event.key == pygame.K_ESCAPE:
                                self.commit_comment_edit(apply_changes=False)
                            elif event.key == pygame.K_BACKSPACE:
                                cur_txt = str(self.comment_edit.get("text", ""))
                                self.comment_edit["text"] = cur_txt[:-1]
                            elif (
                                not has_cmd_mod
                                and event.unicode
                                and event.unicode.isprintable()
                                and len(str(self.comment_edit.get("text", ""))) < 120
                            ):
                                self.comment_edit["text"] = (
                                    str(self.comment_edit.get("text", "")) + event.unicode
                                )
                        elif self.custom_size_modal_open:
                            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                                self.apply_custom_size()
                            elif event.key == pygame.K_ESCAPE:
                                self.custom_size_modal_open = False
                            elif event.key == pygame.K_TAB:
                                self.custom_size_active_field = (
                                    "height"
                                    if self.custom_size_active_field == "width"
                                    else "width"
                                )
                            elif event.key == pygame.K_BACKSPACE:
                                if self.custom_size_active_field == "width":
                                    self.custom_size_w_str = self.custom_size_w_str[:-1]
                                else:
                                    self.custom_size_h_str = self.custom_size_h_str[:-1]
                            elif (
                                not has_cmd_mod
                                and event.unicode
                                and event.unicode.isdigit()
                            ):
                                if self.custom_size_active_field == "width":
                                    if len(self.custom_size_w_str) < 4:
                                        self.custom_size_w_str += event.unicode
                                else:
                                    if len(self.custom_size_h_str) < 4:
                                        self.custom_size_h_str += event.unicode
                        elif self.node_lib_search_focused:
                            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                                self.node_lib_search_focused = False
                            elif event.key == pygame.K_ESCAPE:
                                if self.node_lib_search_query:
                                    self.node_lib_search_query = ""
                                    self.node_lib_scroll = 0
                                else:
                                    self.node_lib_search_focused = False
                            elif event.key == pygame.K_BACKSPACE:
                                self.node_lib_search_query = self.node_lib_search_query[:-1]
                                self.node_lib_scroll = 0
                            elif (
                                not has_cmd_mod
                                and event.unicode
                                and event.unicode.isprintable()
                                and len(self.node_lib_search_query) < 32
                            ):
                                self.node_lib_search_query += event.unicode
                                self.node_lib_scroll = 0
                        elif self.fps_input_focused:
                            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                                self.apply_fps_input()
                            elif event.key == pygame.K_ESCAPE:
                                self.fps_input_focused = False
                                self.fps_input_str = str(self.project.fps)
                            elif event.key == pygame.K_BACKSPACE:
                                self.fps_input_str = self.fps_input_str[:-1]
                            elif (
                                not has_cmd_mod
                                and event.unicode
                                and event.unicode.isdigit()
                                and len(self.fps_input_str) < 4
                            ):
                                self.fps_input_str += event.unicode
                        elif self.render_jobs_modal_open and self.render_job_edit_field is not None:
                            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                                self._commit_render_job_field_edit()
                            elif event.key == pygame.K_TAB:
                                cur_f = self.render_job_edit_field
                                self._commit_render_job_field_edit()
                                job = self.project.get_render_job(self.selected_render_job_id or "")
                                if job:
                                    if cur_f == "override_width":
                                        self.render_job_edit_field = "override_height"
                                        self.render_job_edit_str = (
                                            str(job.override_height) if job.override_height else ""
                                        )
                                    elif cur_f == "override_height":
                                        self.render_job_edit_field = "override_width"
                                        self.render_job_edit_str = (
                                            str(job.override_width) if job.override_width else ""
                                        )
                            elif event.key == pygame.K_ESCAPE:
                                self.render_job_edit_field = None
                            elif event.key == pygame.K_BACKSPACE:
                                self.render_job_edit_str = self.render_job_edit_str[:-1]
                            elif (
                                not has_cmd_mod
                                and event.unicode
                                and event.unicode.isprintable()
                                and len(self.render_job_edit_str) < 32
                            ):
                                self.render_job_edit_str += event.unicode
                        # Never respond to any application keyboard shortcuts while typing in any text input
                        continue

                    if ctrl_held and event.key == pygame.K_z:
                        if shift_held:
                            self.action_redo()
                        else:
                            self.action_undo()
                        continue
                    elif ctrl_held and event.key == pygame.K_y:
                        self.action_redo()
                        continue
                    elif ctrl_held and event.key == pygame.K_v:
                        self.action_paste_node()
                        continue
                    elif ctrl_held and event.key == pygame.K_c:
                        if self.rect_graph_panel.collidepoint(self.mouse_pos) or self.tree_focus_kind == "texture":
                            tex = self.project.active_texture
                            if tex and tex.selected_node_id:
                                self.action_copy_node(tex.selected_node_id, tex)
                        continue

                    if event.key == pygame.K_F2:
                        self.action_trigger_rename()
                    elif event.key == pygame.K_F9:
                        self.action_export_png(False)
                    elif event.key == pygame.K_F10:
                        self.action_run_all_enabled_render_jobs()
                    elif event.key == pygame.K_DELETE:
                        self.action_trigger_delete()
                    elif event.key == pygame.K_BACKSPACE:
                        if (
                            self.palettes_modal_open
                            or self.assets_modal_open
                            or self.rect_graph_panel.collidepoint(self.mouse_pos)
                        ):
                            self.action_trigger_delete()
                    elif (
                        event.key == pygame.K_f
                        and not self.palettes_modal_open
                        and not self.assets_modal_open
                        and self.asset_picker_state is None
                        and not self.render_jobs_modal_open
                    ):
                        self.frame_all_nodes()
                    elif (
                        event.key in (pygame.K_a, pygame.K_TAB)
                        and not self.palettes_modal_open
                        and not self.assets_modal_open
                        and self.asset_picker_state is None
                        and not self.render_jobs_modal_open
                    ):
                        self.open_add_node_menu(self.mouse_pos[0], self.mouse_pos[1])
                    elif (
                        event.key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET, pygame.K_e)
                        and not self.palettes_modal_open
                        and not self.assets_modal_open
                        and self.asset_picker_state is None
                        and not self.render_jobs_modal_open
                        and not self.custom_size_modal_open
                        and self.get_selected_canvas_node() is not None
                    ):
                        c_node = self.get_selected_canvas_node()
                        assert c_node is not None
                        if event.key == pygame.K_e:
                            self.canvas_brush_mode = (
                                "paint" if self.canvas_brush_mode == "erase" else "erase"
                            )
                            self.set_toast(
                                f"Canvas tool: {'Erase' if self.canvas_brush_mode == 'erase' else 'Brush'}"
                            )
                        else:
                            cur_bs = float(c_node.params.get("brush_size", 0.05))
                            step = 0.01 if cur_bs >= 0.04 else 0.005
                            delta = -step if event.key == pygame.K_LEFTBRACKET else step
                            new_bs = round(max(0.005, min(0.50, cur_bs + delta)), 4)
                            if new_bs != cur_bs:
                                c_node.params["brush_size"] = new_bs
                                self.set_toast(f"Brush Size: {new_bs * 100.0:.1f}%")
                    elif event.key == pygame.K_ESCAPE:
                        if self.render_progress_dialog_open:
                            if not self.render_progress_running:
                                self.render_progress_dialog_open = False
                            else:
                                self.render_progress_cancel_requested = True
                            continue
                        if self.asset_picker_state is not None:
                            self.asset_picker_state = None
                            continue
                        if self.assets_modal_open:
                            self.assets_modal_open = False
                        if self.palettes_modal_open:
                            self.palettes_modal_open = False
                            self.active_palette_rgb_slider = None
                        if self.render_jobs_modal_open:
                            self.render_jobs_modal_open = False
                            self.render_job_edit_field = None
                        self.add_node_menu = None
                        self.tree_context_menu = None
                        self.node_context_menu = None
                        self.file_menu_open = False
                        self.connecting_wire = None
                        self.tree_dragging = None
                        self.tree_drag_candidate = None
                        self._pending_drag_snapshot = None

                elif event.type == pygame.MOUSEWHEEL:
                    if self.confirm_dialog_state is not None:
                        continue
                    if self.asset_picker_state is not None:
                        mrect = self.rect_asset_picker_modal
                        if mrect.collidepoint(self.mouse_pos):
                            cur_sc = int(self.asset_picker_state.get("scroll", 0))
                            max_sc = int(self.asset_picker_state.get("max_scroll", 0))
                            self.asset_picker_state["scroll"] = max(0, min(max_sc, cur_sc - event.y * 26))
                        continue
                    if self.assets_modal_open:
                        mrect = self.rect_assets_modal
                        if mrect.collidepoint(self.mouse_pos):
                            self.assets_list_scroll = max(
                                0, min(self.assets_list_max_scroll, self.assets_list_scroll - event.y * 26)
                            )
                        continue
                    if self.render_jobs_modal_open:
                        mrect = self.rect_render_jobs_modal
                        if mrect.collidepoint(self.mouse_pos):
                            if self.mouse_pos[0] < mrect.x + 295:
                                self.render_jobs_scroll = max(0, self.render_jobs_scroll - event.y * 24)
                            else:
                                self.render_jobs_tex_scroll = max(0, self.render_jobs_tex_scroll - event.y * 24)
                        continue
                    if self.palettes_modal_open:
                        mrect = self.rect_palettes_modal
                        if mrect.collidepoint(self.mouse_pos):
                            if self.mouse_pos[0] < mrect.x + 292:
                                self.palette_list_scroll = max(0, self.palette_list_scroll - event.y * 24)
                            else:
                                self.palette_color_scroll = max(0, self.palette_color_scroll - event.y * 24)
                        continue
                    if self.rect_center_view.collidepoint(self.mouse_pos):
                        factor = 1.12 if event.y > 0 else (1.0 / 1.12)
                        self.preview_zoom = max(0.15, min(8.0, self.preview_zoom * factor))
                    elif self.rect_graph_panel.collidepoint(self.mouse_pos):
                        old_gx, old_gy = self.screen_to_graph(*self.mouse_pos)
                        factor = 1.12 if event.y > 0 else (1.0 / 1.12)
                        self.graph_zoom = max(0.4, min(2.0, self.graph_zoom * factor))
                        new_sx, new_sy = self.graph_to_screen(old_gx, old_gy)
                        self.graph_pan[0] += self.mouse_pos[0] - new_sx
                        self.graph_pan[1] += self.mouse_pos[1] - new_sy
                    elif self.rect_right_panel.collidepoint(self.mouse_pos):
                        self.inspector_scroll = max(
                            0,
                            min(self.inspector_max_scroll, self.inspector_scroll - event.y * 28),
                        )
                    elif self.rect_node_library.collidepoint(self.mouse_pos):
                        self.node_lib_scroll = max(
                            0,
                            min(self.node_lib_max_scroll, self.node_lib_scroll - event.y * 26),
                        )
                    elif self.rect_recent_nodes.collidepoint(self.mouse_pos):
                        self.recent_nodes_scroll = max(
                            0,
                            min(self.recent_nodes_max_scroll, self.recent_nodes_scroll - event.y * 26),
                        )
                    elif self.rect_timeline.collidepoint(self.mouse_pos):
                        # Mouse wheel zooms timeline between 1s and 30s centered at mouse position
                        if event.y > 0:
                            self.zoom_timeline(1.0 / 1.15, anchor_x=self.mouse_pos[0])
                        elif event.y < 0:
                            self.zoom_timeline(1.15, anchor_x=self.mouse_pos[0])
                    elif self.rect_left_panel.collidepoint(self.mouse_pos):
                        self.tex_list_scroll = max(0, self.tex_list_scroll - event.y * 24)

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if self.text_edit is not None:
                        if self.text_edit[0] == "node_param_float":
                            if self.active_float_param_input_rect and self.active_float_param_input_rect.collidepoint(event.pos):
                                self.float_param_select_all = False
                                continue
                            else:
                                self.commit_text_edit(apply_changes=False)
                        elif self.text_edit[0] == "node_param_path":
                            if self.active_path_param_input_rect and self.active_path_param_input_rect.collidepoint(event.pos):
                                continue
                            else:
                                self.commit_text_edit(apply_changes=False)
                        else:
                            self.commit_text_edit(apply_changes=True)
                    if self.comment_edit is not None:
                        layout = self.get_comment_editor_layout()
                        if layout is not None:
                            card_rect, input_rect, swatch_rects, del_rect = layout
                            if card_rect.collidepoint(event.pos):
                                if event.button == 1:
                                    for sw_rect, sw_col in swatch_rects:
                                        if sw_rect.collidepoint(event.pos):
                                            self.comment_edit["color"] = sw_col
                                            self.last_comment_color = sw_col
                                            break
                                    else:
                                        if del_rect is not None and del_rect.collidepoint(event.pos):
                                            cid = self.comment_edit.get("comment_id")
                                            self.comment_edit = None
                                            if cid and self.project.active_texture:
                                                snap = self.capture_project_snapshot()
                                                if self.project.active_texture.remove_comment(str(cid)):
                                                    self.push_undo_snapshot("Delete Comment", snap)
                                continue
                        self.commit_comment_edit(apply_changes=True)
                    if self.node_lib_search_focused and not self.node_lib_search_rect.collidepoint(event.pos):
                        self.node_lib_search_focused = False
                    if self.fps_input_focused and not self.fps_input_rect.collidepoint(event.pos):
                        self.apply_fps_input()

                    # 0f. Check Confirmation / Warning Dialog when open
                    if self.confirm_dialog_state is not None:
                        if event.button == 1:
                            for brect, cb in confirm_dialog_buttons:
                                if brect.collidepoint(event.pos):
                                    cb()
                                    break
                        continue

                    # 0e. Check Render Progress Dialog when open
                    if self.render_progress_dialog_open:
                        drect = self.rect_render_progress_dialog
                        if event.button == 1:
                            hit_btn = False
                            for brect, cb in progress_dialog_buttons:
                                if brect.collidepoint(event.pos):
                                    cb()
                                    hit_btn = True
                                    break
                            if hit_btn:
                                continue
                            if not drect.collidepoint(event.pos):
                                if not self.render_progress_running:
                                    self.render_progress_dialog_open = False
                                continue
                            continue
                        else:
                            continue

                    # 0d. Check Asset Picker Dialog when open
                    if self.asset_picker_state is not None:
                        mrect = self.rect_asset_picker_modal
                        if event.button == 1:
                            hit_ap_btn = False
                            for brect, cb in asset_picker_buttons:
                                if brect.collidepoint(event.pos):
                                    cb()
                                    hit_ap_btn = True
                                    break
                            if hit_ap_btn:
                                continue
                            if not mrect.collidepoint(event.pos):
                                self.asset_picker_state = None
                                continue
                            continue
                        else:
                            continue

                    # 0b. Check Assets Modal Window when open
                    if self.assets_modal_open:
                        mrect = self.rect_assets_modal
                        if event.button == 1:
                            hit_am_btn = False
                            for brect, cb in assets_modal_buttons:
                                if brect.collidepoint(event.pos):
                                    cb()
                                    hit_am_btn = True
                                    break
                            if hit_am_btn:
                                continue
                            if not mrect.collidepoint(event.pos) and not self.rect_toolbar.collidepoint(event.pos):
                                self.assets_modal_open = False
                                continue
                            if mrect.collidepoint(event.pos):
                                continue
                        else:
                            continue

                    # 0c. Check Render Jobs Modal Window when open
                    if self.render_jobs_modal_open:
                        mrect = self.rect_render_jobs_modal
                        if event.button == 1:
                            hit_rj_btn = False
                            for brect, cb in render_jobs_buttons:
                                if brect.collidepoint(event.pos):
                                    cb()
                                    hit_rj_btn = True
                                    break
                            if hit_rj_btn:
                                continue
                            if not mrect.collidepoint(event.pos) and not self.rect_toolbar.collidepoint(event.pos):
                                self.render_jobs_modal_open = False
                                if self.render_job_edit_field is not None:
                                    self._commit_render_job_field_edit()
                                continue
                            if mrect.collidepoint(event.pos):
                                if self.render_job_edit_field is not None:
                                    self._commit_render_job_field_edit()
                                continue
                        else:
                            continue

                    # 0a. Check Custom Size Modal Window when open
                    if self.custom_size_modal_open:
                        mrect = self.rect_custom_size_modal
                        if event.button == 1:
                            hit_cs_btn = False
                            for brect, cb in custom_size_buttons:
                                if brect.collidepoint(event.pos):
                                    cb()
                                    hit_cs_btn = True
                                    break
                            if hit_cs_btn:
                                continue
                            if not mrect.collidepoint(event.pos) and not self.rect_toolbar.collidepoint(event.pos):
                                self.custom_size_modal_open = False
                                continue
                            if mrect.collidepoint(event.pos):
                                continue
                        else:
                            continue

                    # 0. Check Palettes Modal Window when open
                    if self.palettes_modal_open:
                        mrect = self.rect_palettes_modal
                        if event.button == 1:
                            hit_m_slider = False
                            for ch_i, srect in modal_rgb_sliders:
                                if srect.inflate(8, 8).collidepoint(event.pos):
                                    self._pending_drag_snapshot = (
                                        self.capture_project_snapshot(),
                                        "Adjust Palette Color",
                                    )
                                    self.active_palette_rgb_slider = (ch_i, srect)
                                    self.update_palette_rgb_slider_from_mouse(ch_i, srect, event.pos[0])
                                    hit_m_slider = True
                                    break
                            if hit_m_slider:
                                continue

                            hit_m_btn = False
                            for brect, cb in modal_buttons:
                                if brect.collidepoint(event.pos):
                                    cb()
                                    hit_m_btn = True
                                    break
                            if hit_m_btn:
                                continue

                            if not mrect.collidepoint(event.pos) and not self.rect_toolbar.collidepoint(event.pos):
                                self.palettes_modal_open = False
                                continue
                            if mrect.collidepoint(event.pos):
                                continue
                        else:
                            continue

                    # 1. Check File menu, Tree Context Menu, Node Context Menu, or Add Node popup menu first
                    if self.file_menu_open:
                        clicked_file_menu = False
                        if event.button == 1:
                            for brect, cb in file_menu_buttons:
                                if brect.collidepoint(event.pos):
                                    cb()
                                    clicked_file_menu = True
                                    break
                        if not clicked_file_menu:
                            self.file_menu_open = False
                            if event.button == 3 and self.rect_graph_panel.collidepoint(event.pos):
                                tex = self.project.active_texture
                                if tex is not None:
                                    for node in reversed(list(tex.nodes.values())):
                                        if self.get_node_screen_rect(node).collidepoint(event.pos):
                                            tex.selected_node_id = node.id
                                            self.tree_focus_kind = "texture"
                                            self.open_node_context_menu(
                                                event.pos[0], event.pos[1], tex.id, node.id
                                            )
                                            break
                        continue

                    if self.tree_context_menu is not None:
                        clicked_ctx = False
                        if event.button == 1:
                            for brect, cb in tree_ctx_buttons:
                                if brect.collidepoint(event.pos):
                                    cb()
                                    clicked_ctx = True
                                    break
                        if not clicked_ctx:
                            self.tree_context_menu = None
                            if event.button == 3 and self.rect_graph_panel.collidepoint(event.pos):
                                tex = self.project.active_texture
                                if tex is not None:
                                    for node in reversed(list(tex.nodes.values())):
                                        if self.get_node_screen_rect(node).collidepoint(event.pos):
                                            tex.selected_node_id = node.id
                                            self.tree_focus_kind = "texture"
                                            self.open_node_context_menu(
                                                event.pos[0], event.pos[1], tex.id, node.id
                                            )
                                            break
                            elif event.button == 3 and self.rect_left_panel.collidepoint(event.pos):
                                for drect, dkind, did, _ in draggable_tree_rows:
                                    if dkind == "texture" and drect.collidepoint(event.pos):
                                        tex_hit = next(
                                            (t for t in self.project.textures if t.id == did), None
                                        )
                                        if tex_hit is not None:
                                            self.project.active_texture_id = tex_hit.id
                                            self.project.selected_folder = tex_hit.folder
                                            self.tree_focus_kind = "texture"
                                            self.open_tree_context_menu(
                                                event.pos[0], event.pos[1], tex_hit.id
                                            )
                                        break
                        continue

                    if self.node_context_menu is not None:
                        clicked_node_ctx = False
                        if event.button == 1:
                            for brect, cb in node_ctx_buttons:
                                if brect.collidepoint(event.pos):
                                    cb()
                                    clicked_node_ctx = True
                                    break
                        if not clicked_node_ctx:
                            self.node_context_menu = None
                            if event.button == 3 and self.rect_graph_panel.collidepoint(event.pos):
                                tex = self.project.active_texture
                                if tex is not None:
                                    for node in reversed(list(tex.nodes.values())):
                                        if self.get_node_screen_rect(node).collidepoint(event.pos):
                                            tex.selected_node_id = node.id
                                            self.tree_focus_kind = "texture"
                                            self.open_node_context_menu(
                                                event.pos[0], event.pos[1], tex.id, node.id
                                            )
                                            break
                        continue

                    if self.add_node_menu is not None:
                        clicked_menu = False
                        for brect, cb in menu_buttons:
                            if brect.collidepoint(event.pos):
                                cb()
                                clicked_menu = True
                                break
                        if not clicked_menu:
                            self.add_node_menu = None
                            if event.button == 3 and self.rect_graph_panel.collidepoint(event.pos):
                                tex = self.project.active_texture
                                if tex is not None:
                                    for node in reversed(list(tex.nodes.values())):
                                        if self.get_node_screen_rect(node).collidepoint(event.pos):
                                            tex.selected_node_id = node.id
                                            self.tree_focus_kind = "texture"
                                            self.open_node_context_menu(
                                                event.pos[0], event.pos[1], tex.id, node.id
                                            )
                                            break
                        continue

                    # 1b. Direct hit-test for Node Library Search Input Box
                    if event.button == 1 and self.node_lib_search_rect.collidepoint(event.pos):
                        if self.node_lib_search_query:
                            clr_r = pygame.Rect(
                                self.node_lib_search_rect.right - 22,
                                self.node_lib_search_rect.y + 3,
                                18,
                                18,
                            )
                            if clr_r.collidepoint(event.pos):
                                self.node_lib_search_query = ""
                                self.node_lib_scroll = 0
                        self.node_lib_search_focused = True
                        continue

                    # 1c. Direct hit-test for Toolbar FPS Input Box
                    if event.button == 1 and self.fps_input_rect.collidepoint(event.pos):
                        self.fps_input_focused = True
                        continue

                    # 1d. Time Strip (timeline) interaction
                    if self.rect_timeline.collidepoint(event.pos) and event.button in (1, 2):
                        hit_tl_btn = False
                        for brect, cb in timeline_buttons:
                            if brect.collidepoint(event.pos):
                                cb()
                                hit_tl_btn = True
                                break
                        if not hit_tl_btn and self.timeline_ruler_rect.collidepoint(event.pos):
                            self.timeline_dragging = True
                            self.update_timeline_drag(event.pos[0])
                        continue

                    # 2. Check panel splitter
                    if event.button == 1 and self.rect_splitter.collidepoint(event.pos):
                        self.dragging_splitter = True
                        continue

                    # 2b. Check Inspector Float Parameter Labels (Double-click to edit directly)
                    if event.button == 1 and self.rect_right_panel.collidepoint(event.pos):
                        hit_float_target = None
                        for nid, pdef, lrect, vrect in self.ui_float_param_targets:
                            if (lrect.w > 0 and lrect.collidepoint(event.pos)) or (
                                vrect.w > 0 and vrect.collidepoint(event.pos)
                            ):
                                hit_float_target = (nid, pdef)
                                break

                        if hit_float_target is not None:
                            nid, pdef = hit_float_target
                            target_key = f"{nid}:{pdef.name}"
                            now = time.time()
                            is_double = getattr(event, "clicks", 1) >= 2
                            if not is_double and self._last_float_label_click is not None:
                                last_key, last_time, last_pos = self._last_float_label_click
                                if last_key == target_key and (now - last_time <= 0.45):
                                    dx = event.pos[0] - last_pos[0]
                                    dy = event.pos[1] - last_pos[1]
                                    if dx * dx + dy * dy <= 64:
                                        is_double = True

                            if is_double:
                                self._last_float_label_click = None
                                tex = self.project.active_texture
                                if tex and nid in tex.nodes:
                                    nd = tex.nodes[nid]
                                    val = nd.params.get(pdef.name, pdef.default)
                                    if pdef.param_type == "int":
                                        init_str = str(int(val))
                                    else:
                                        f_val = float(val)
                                        if round(f_val, 2) == f_val:
                                            init_str = f"{f_val:.2f}"
                                        else:
                                            init_str = f"{f_val:g}"
                                    self.text_edit = ("node_param_float", target_key, init_str)
                                    self.float_param_select_all = True
                                    txt_w, _ = self.font_sm.size(init_str + "|")
                                    input_w = max(70, min(140, max(txt_w + 14, 76)))
                                    r = self.rect_right_panel
                                    max_avail_w = max(50, r.right - 14 - (lrect.right + 2))
                                    input_w = min(input_w, max_avail_w)
                                    self.active_float_param_input_rect = pygame.Rect(
                                        r.right - 14 - input_w, lrect.y + 1, input_w, 20
                                    )
                                continue
                            else:
                                self._last_float_label_click = (target_key, now, event.pos)
                                continue
                        else:
                            self._last_float_label_click = None

                    # 3. Check Inspector Sliders
                    if event.button == 1:
                        hit_slider = False
                        for nid, pdef, srect, ch in ui_sliders:
                            if srect.inflate(8, 8).collidepoint(event.pos):
                                self._pending_drag_snapshot = (
                                    self.capture_project_snapshot(),
                                    f"Adjust {pdef.label}",
                                )
                                self.active_slider = (nid, pdef, srect, ch)
                                self.update_slider_from_mouse(nid, pdef, srect, ch, event.pos[0])
                                hit_slider = True
                                break
                        if hit_slider:
                            continue

                    # 4. Record potential drag candidate or Right-Click Context Menu in Left Panel Directory Tree
                    if self.rect_left_panel.collidepoint(event.pos):
                        if event.button == 3:
                            for drect, dkind, did, _ in draggable_tree_rows:
                                if dkind == "texture" and drect.collidepoint(event.pos):
                                    tex_hit = next(
                                        (t for t in self.project.textures if t.id == did), None
                                    )
                                    if tex_hit is not None:
                                        self.project.active_texture_id = tex_hit.id
                                        self.project.selected_folder = tex_hit.folder
                                        self.tree_focus_kind = "texture"
                                        self.open_tree_context_menu(
                                            event.pos[0], event.pos[1], tex_hit.id
                                        )
                                    break
                            continue
                        elif event.button == 1:
                            for drect, dkind, did, dname in draggable_tree_rows:
                                if drect.collidepoint(event.pos):
                                    self.tree_drag_candidate = (dkind, did, dname, event.pos)
                                    break

                    # 5. Check UI Buttons
                    if event.button == 1:
                        hit_btn = False
                        for brect, cb in ui_buttons:
                            if brect.collidepoint(event.pos):
                                cb()
                                hit_btn = True
                                break
                        if hit_btn:
                            continue

                    # 6. Center Viewport Paint (when Canvas node selected) or Pan
                    if self.rect_center_view.collidepoint(event.pos) and event.button in (1, 2, 3):
                        if event.button == 1 and self.get_selected_canvas_node() is not None:
                            if self._begin_canvas_stroke(event.pos):
                                continue
                        self.preview_dragging = True
                        continue

                    # 7. Bottom Node Graph Interactions
                    if self.rect_graph_panel.collidepoint(event.pos):
                        tex = self.project.active_texture
                        if event.button == 3:
                            if tex is not None:
                                clicked_node = None
                                for node in reversed(list(tex.nodes.values())):
                                    if self.get_node_screen_rect(node).collidepoint(event.pos):
                                        clicked_node = node
                                        break
                                if clicked_node is not None:
                                    tex.selected_node_id = clicked_node.id
                                    self.tree_focus_kind = "texture"
                                    self.open_node_context_menu(
                                        event.pos[0], event.pos[1], tex.id, clicked_node.id
                                    )
                                    continue
                            self.start_new_comment_at_screen_pos(event.pos[0], event.pos[1])
                            continue
                        elif event.button == 2:
                            self.graph_panning = True
                            continue
                        elif event.button == 1 and tex is not None:
                            port_hit = self.find_port_at(tex, event.pos)
                            if port_hit is not None:
                                hnode, hport, is_out = port_hit
                                if is_out:
                                    self._pending_drag_snapshot = (
                                        self.capture_project_snapshot(),
                                        "Connect Wire",
                                    )
                                    self.connecting_wire = (hnode.id, hport.name)
                                else:
                                    pre_snap = self.capture_project_snapshot()
                                    removed = tex.disconnect_input(hnode.id, hport.name)
                                    if removed is not None:
                                        self._pending_drag_snapshot = (pre_snap, "Rewire Connection")
                                        self.connecting_wire = (removed.from_node_id, removed.from_port)
                                        self.trigger_active_rebuild(fast_preview_first=False)
                                continue

                            clicked_cmt = self.find_comment_at(tex, event.pos)
                            if clicked_cmt is not None:
                                drag_bar_rect = self.get_comment_drag_bar_rect(clicked_cmt)
                                if drag_bar_rect.inflate(6, 6).collidepoint(event.pos) or (
                                    event.pos[0] <= drag_bar_rect.right + 2
                                ):
                                    self._pending_drag_snapshot = (
                                        self.capture_project_snapshot(),
                                        "Move Comment",
                                    )
                                    gx, gy = self.screen_to_graph(*event.pos)
                                    self.dragging_comment_id = clicked_cmt.id
                                    self.drag_comment_offset = (gx - clicked_cmt.x, gy - clicked_cmt.y)
                                else:
                                    self.start_edit_comment(clicked_cmt)
                                continue

                            clicked_node: Optional[Node] = None
                            for node in reversed(list(tex.nodes.values())):
                                if self.get_node_screen_rect(node).collidepoint(event.pos):
                                    clicked_node = node
                                    break
                            if clicked_node is not None:
                                tex.selected_node_id = clicked_node.id
                                self.record_recent_node_type(clicked_node.node_type)
                                self.tree_focus_kind = "texture"
                                self._pending_drag_snapshot = (
                                    self.capture_project_snapshot(),
                                    f"Move {clicked_node.title}",
                                )
                                gx, gy = self.screen_to_graph(*event.pos)
                                self.dragging_node_id = clicked_node.id
                                self.drag_node_offset = (gx - clicked_node.x, gy - clicked_node.y)
                            else:
                                self.graph_panning = True

                elif event.type == pygame.MOUSEMOTION:
                    if self.active_palette_rgb_slider is not None:
                        ch_i, srect = self.active_palette_rgb_slider
                        self.update_palette_rgb_slider_from_mouse(ch_i, srect, event.pos[0])
                        continue

                    if self.tree_drag_candidate is not None and self.tree_dragging is None:
                        dkind, did, dname, spos = self.tree_drag_candidate
                        if math.hypot(event.pos[0] - spos[0], event.pos[1] - spos[1]) > 7:
                            self.tree_dragging = (dkind, did, dname)

                    if self.timeline_dragging:
                        self.update_timeline_drag(event.pos[0])
                    elif self.painting_canvas_stroke is not None:
                        self._extend_canvas_stroke(event.pos)
                    elif self.dragging_splitter:
                        self.graph_panel_h = max(200, min(self.win_h - 240, self.win_h - event.pos[1] - self.timeline_h))
                    elif self.active_slider is not None:
                        nid, pdef, srect, ch = self.active_slider
                        self.update_slider_from_mouse(nid, pdef, srect, ch, event.pos[0])
                    elif self.preview_dragging:
                        self.preview_pan[0] += event.rel[0]
                        self.preview_pan[1] += event.rel[1]
                    elif self.graph_panning:
                        self.graph_pan[0] += event.rel[0]
                        self.graph_pan[1] += event.rel[1]
                    elif self.dragging_comment_id is not None and self.project.active_texture:
                        cmt = self.project.active_texture.comments.get(self.dragging_comment_id)
                        if cmt:
                            gx, gy = self.screen_to_graph(*event.pos)
                            cmt.x = gx - self.drag_comment_offset[0]
                            cmt.y = gy - self.drag_comment_offset[1]
                    elif self.dragging_node_id is not None and self.project.active_texture:
                        nd = self.project.active_texture.nodes.get(self.dragging_node_id)
                        if nd:
                            gx, gy = self.screen_to_graph(*event.pos)
                            nd.x = gx - self.drag_node_offset[0]
                            nd.y = gy - self.drag_node_offset[1]

                elif event.type == pygame.MOUSEBUTTONUP:
                    if self.active_palette_rgb_slider is not None:
                        self.sync_palette_color_nodes(fast_preview_first=False)
                        self.active_palette_rgb_slider = None
                    if self.tree_dragging is not None:
                        dkind, did, dname = self.tree_dragging
                        for frect, target_folder in self.tree_folder_drop_targets:
                            if frect.collidepoint(event.pos):
                                snap = self.capture_project_snapshot()
                                if dkind == "texture":
                                    if self.project.move_texture_to_folder(did, target_folder):
                                        if self._snapshots_differ(snap, self.project.to_dict()):
                                            self.push_undo_snapshot(f"Move {dname}", snap)
                                        self._expand_folder_and_ancestors(target_folder)
                                        loc = f"/{target_folder}" if target_folder else "Project Root"
                                        self.set_toast(f"Moved '{dname}' to {loc}")
                                elif dkind == "folder":
                                    new_p = self.project.move_folder(did, target_folder)
                                    if new_p is not None and new_p != did:
                                        self.push_undo_snapshot(f"Move Folder {dname}", snap)
                                        self._expand_folder_and_ancestors(new_p)
                                        self.set_toast(f"Moved folder '{dname}' -> /{new_p}")
                                break
                    self.tree_dragging = None
                    self.tree_drag_candidate = None

                    if self.connecting_wire is not None and self.project.active_texture:
                        tex = self.project.active_texture
                        from_id, from_port = self.connecting_wire
                        port_hit = self.find_port_at(tex, event.pos)
                        if port_hit is not None:
                            tnode, tport, is_out = port_hit
                            if not is_out:
                                if tex.connect(from_id, from_port, tnode.id, tport.name):
                                    self.trigger_active_rebuild(fast_preview_first=False)
                                else:
                                    self.set_toast("Cannot connect (cycle or invalid target).")
                        self.connecting_wire = None

                    if self.painting_canvas_stroke is not None:
                        self._finish_canvas_stroke()

                    if self.active_slider is not None:
                        if self.project.active_texture:
                            self.trigger_active_rebuild(fast_preview_first=False)
                        self.active_slider = None

                    if self._pending_drag_snapshot is not None:
                        pre_snap, drag_label = self._pending_drag_snapshot
                        if self._snapshots_differ(pre_snap, self.project.to_dict()):
                            self.push_undo_snapshot(drag_label, pre_snap)
                        self._pending_drag_snapshot = None

                    if self.timeline_dragging:
                        self.timeline_dragging = False
                        self.trigger_active_rebuild(fast_preview_first=False)

                    self.dragging_splitter = False
                    self.preview_dragging = False
                    self.graph_panning = False
                    self.dragging_node_id = None
                    self.dragging_comment_id = None

            # Continuous arrow-key navigation when the mouse is over the node graph area
            if (
                not self.is_typing_text
                and not self.palettes_modal_open
                and not self.assets_modal_open
                and self.asset_picker_state is None
                and self.confirm_dialog_state is None
                and not self.render_jobs_modal_open
                and self.rect_graph_panel.collidepoint(self.mouse_pos)
            ):
                keys = pygame.key.get_pressed()
                pan_speed = 18.0 if (keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]) else 9.0
                if keys[pygame.K_LEFT]:
                    self.graph_pan[0] += pan_speed
                if keys[pygame.K_RIGHT]:
                    self.graph_pan[0] -= pan_speed
                if keys[pygame.K_UP]:
                    self.graph_pan[1] += pan_speed
                if keys[pygame.K_DOWN]:
                    self.graph_pan[1] -= pan_speed

            # Render all panels
            self.screen.fill(BG_DARK)
            ui_buttons = []
            tree_btns, draggable_tree_rows = self.render_left_texture_tree()
            ui_buttons.extend(tree_btns)
            ui_buttons.extend(self.render_center_viewport())
            insp_btns, ui_sliders = self.render_right_inspector()
            ui_buttons.extend(insp_btns)
            ui_buttons.extend(self.render_node_library())
            ui_buttons.extend(self.render_bottom_node_graph())
            ui_buttons.extend(self.render_recent_nodes_panel())
            timeline_buttons = self.render_timeline()
            ui_buttons.extend(timeline_buttons)
            ui_buttons.extend(self.render_toolbar())
            file_menu_buttons = self.render_file_menu()
            menu_buttons = self.render_add_node_menu()
            tree_ctx_buttons = self.render_tree_context_menu()
            node_ctx_buttons = self.render_node_context_menu()
            self.render_tree_drag_overlay()
            modal_buttons, modal_rgb_sliders = self.render_palettes_modal()
            assets_modal_buttons = self.render_assets_modal()
            asset_picker_buttons = self.render_asset_picker_modal()
            custom_size_buttons = self.render_custom_size_modal()
            render_jobs_buttons = self.render_render_jobs_modal()
            progress_dialog_buttons = self.render_progress_dialog()
            confirm_dialog_buttons = self.render_confirm_dialog()

            pygame.display.flip()
            self.clock.tick(60)

            frame_count += 1
            if max_frames is not None and frame_count >= max_frames:
                running = False

        self.worker.shutdown()
        pygame.quit()
