from __future__ import annotations

import base64
import copy
import json
import mimetypes
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from texturang.paths import default_exports_dir

RGB = Tuple[int, int, int]

ASSET_URL_PREFIX = "asset://"
ASSET_KINDS: Tuple[str, ...] = ("image", "font", "text", "binary")

_IMAGE_EXTENSIONS: Set[str] = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tga",
    ".tif",
    ".tiff",
    ".gif",
    ".ico",
    ".dds",
}
_FONT_EXTENSIONS: Set[str] = {
    ".ttf",
    ".otf",
    ".ttc",
    ".fon",
    ".woff",
    ".woff2",
}
_TEXT_EXTENSIONS: Set[str] = {
    ".glsl",
    ".frag",
    ".vert",
    ".fs",
    ".vs",
    ".shader",
    ".hlsl",
    ".wgsl",
    ".txt",
    ".json",
    ".xml",
    ".yaml",
    ".yml",
    ".md",
    ".csv",
    ".ini",
    ".cfg",
    ".py",
    ".svg",
}


def is_asset_url(value: Any) -> bool:
    """Returns True if value is a string starting with the 'asset://' scheme."""
    return isinstance(value, str) and value.strip().lower().startswith(ASSET_URL_PREFIX)


def parse_asset_url(value: Any) -> Optional[str]:
    """Extracts the asset UUID from an 'asset://<uuid>' URL, or returns None."""
    if not is_asset_url(value):
        return None
    stripped = str(value).strip()
    asset_id = stripped[len(ASSET_URL_PREFIX):].strip().strip("/")
    return asset_id or None


def make_asset_url(asset_id: str) -> str:
    """Formats an asset UUID into an 'asset://<uuid>' URL."""
    clean_id = str(asset_id).strip()
    if clean_id.lower().startswith(ASSET_URL_PREFIX):
        return clean_id
    return f"{ASSET_URL_PREFIX}{clean_id}"


def infer_asset_kind(filename: str) -> str:
    """Infers the asset category ('image', 'font', 'text', or 'binary') from filename."""
    ext = Path(filename or "").suffix.lower()
    if ext in _IMAGE_EXTENSIONS:
        return "image"
    if ext in _FONT_EXTENSIONS:
        return "font"
    if ext in _TEXT_EXTENSIONS:
        return "text"
    return "binary"


def infer_mime_type(filename: str, kind: str = "") -> str:
    """Infers a MIME type string for the asset filename and kind."""
    guessed, _ = mimetypes.guess_type(filename or "")
    if guessed:
        return guessed
    ext = Path(filename or "").suffix.lower()
    if ext == ".ttf":
        return "font/ttf"
    if ext == ".otf":
        return "font/otf"
    if ext == ".ttc":
        return "font/collection"
    if ext in (".glsl", ".frag", ".vert", ".fs", ".vs", ".shader"):
        return "text/plain"
    if ext == ".onnx":
        return "application/octet-stream"
    if kind == "image":
        return "image/png"
    if kind == "font":
        return "font/ttf"
    if kind == "text":
        return "text/plain"
    return "application/octet-stream"


def rgb_to_hex(rgb: RGB) -> str:
    """Converts an (R, G, B) tuple to a 6-character lowercase hex string without '#'."""
    r = max(0, min(255, int(rgb[0])))
    g = max(0, min(255, int(rgb[1])))
    b = max(0, min(255, int(rgb[2])))
    return f"{r:02x}{g:02x}{b:02x}"


def hex_to_rgb(hex_str: str) -> RGB:
    """Parses a 6-character (or 3-character) hex string (with or without '#') into (R, G, B)."""
    h = hex_str.strip().lstrip("#")
    if len(h) == 3 and all(c in "0123456789abcdefABCDEF" for c in h):
        h = "".join(c * 2 for c in h)
    if len(h) != 6 or not all(c in "0123456789abcdefABCDEF" for c in h):
        raise ValueError(f"Invalid hex color string: '{hex_str}'")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


@dataclass
class PaletteColor:
    name: str
    color: RGB = (128, 128, 128)

    @property
    def hex_value(self) -> str:
        return rgb_to_hex(self.color)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "color": rgb_to_hex(self.color),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PaletteColor:
        name = str(data.get("name", "Color"))
        raw_col = data.get("color", "808080")
        if isinstance(raw_col, str):
            try:
                rgb = hex_to_rgb(raw_col)
            except ValueError:
                rgb = (128, 128, 128)
        elif isinstance(raw_col, (list, tuple)) and len(raw_col) == 3:
            rgb = (
                max(0, min(255, int(raw_col[0]))),
                max(0, min(255, int(raw_col[1]))),
                max(0, min(255, int(raw_col[2]))),
            )
        else:
            rgb = (128, 128, 128)
        return cls(name=name, color=rgb)


@dataclass
class ProjectPalette:
    id: str
    name: str
    colors: List[PaletteColor] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "colors": [c.to_dict() for c in self.colors],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProjectPalette:
        pid = str(data.get("id", f"pal_{uuid.uuid4().hex[:8]}"))
        name = str(data.get("name", "Untitled Palette"))
        raw_colors = data.get("colors", [])
        colors: List[PaletteColor] = []
        if isinstance(raw_colors, list):
            for item in raw_colors:
                if isinstance(item, dict):
                    colors.append(PaletteColor.from_dict(item))
        elif isinstance(raw_colors, dict):
            for cname, chex in raw_colors.items():
                try:
                    rgb = hex_to_rgb(str(chex))
                except ValueError:
                    rgb = (128, 128, 128)
                colors.append(PaletteColor(name=str(cname), color=rgb))
        return cls(id=pid, name=name, colors=colors)

    def to_ref_json_dict(self) -> Dict[str, str]:
        """
        Converts this palette to the 'ref/palette_*.json' format:
        {"Color Name": "rrggbb", ...}
        """
        out: Dict[str, str] = {}
        for idx, c in enumerate(self.colors):
            key = c.name.strip() or f"Color {idx + 1}"
            # Disambiguate duplicate color names if any exist
            if key in out:
                suffix = 2
                while f"{key} {suffix}" in out:
                    suffix += 1
                key = f"{key} {suffix}"
            out[key] = c.hex_value
        return out

    def export_to_ref_file(self, path: str | Path) -> None:
        """Writes the palette to disk in the exact format of 'ref/palette_*.json'."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_ref_json_dict(), ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    @classmethod
    def from_ref_json_dict(
        cls,
        raw: Dict[str, Any],
        palette_name: str = "Imported Palette",
        palette_id: Optional[str] = None,
    ) -> ProjectPalette:
        """
        Creates a ProjectPalette from a 'ref/palette_*.json' dictionary
        mapping color names to 6-char hex values.
        """
        pid = palette_id or f"pal_{uuid.uuid4().hex[:8]}"
        if "colors" in raw and isinstance(raw.get("colors"), (list, dict)):
            return cls.from_dict(
                {
                    "id": pid,
                    "name": str(raw.get("name", palette_name)),
                    "colors": raw["colors"],
                }
            )
        colors: List[PaletteColor] = []
        for cname, chex in raw.items():
            rgb = hex_to_rgb(str(chex))
            colors.append(PaletteColor(name=str(cname), color=rgb))
        return cls(id=pid, name=palette_name, colors=colors)

    @classmethod
    def import_from_ref_file(cls, path: str | Path) -> ProjectPalette:
        """Loads a palette from a 'ref/palette_*.json' file."""
        p = Path(path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Palette JSON must be an object mapping color names to hex values.")
        stem = p.stem
        if stem.lower().startswith("palette_"):
            stem = stem[len("palette_"):]
        derived_name = stem.replace("_", " ").replace("-", " ").strip().title() or "Imported Palette"
        return cls.from_ref_json_dict(raw, palette_name=derived_name)

    def clone(self, new_name: Optional[str] = None) -> ProjectPalette:
        return ProjectPalette(
            id=f"pal_{uuid.uuid4().hex[:8]}",
            name=new_name or f"{self.name} Copy",
            colors=[PaletteColor(name=c.name, color=c.color) for c in self.colors],
        )


def normalize_folder_path(path: str) -> str:
    """Normalizes a relative folder path using forward slashes without leading/trailing slashes."""
    if not path:
        return ""
    cleaned = path.replace("\\", "/").strip("/")
    parts = [p.strip() for p in cleaned.split("/") if p.strip() and p.strip() != "."]
    return "/".join(parts)


@dataclass(frozen=True)
class PortDef:
    name: str
    label: str
    port_type: str = "height"  # "height" (float [0,1]) or "color" (RGB float [0,1])


@dataclass(frozen=True)
class ParamDef:
    name: str
    label: str
    param_type: str  # "float", "int", "color", "choice", "bool"
    default: Any
    min_val: float = 0.0
    max_val: float = 1.0
    step: float = 0.01
    choices: Tuple[str, ...] = ()


@dataclass
class BrushStroke:
    """A resolution-independent brush stroke stored on a Canvas node."""

    points: List[Tuple[float, float]] = field(default_factory=list)
    size: float = 0.05  # Normalized brush diameter relative to min(width, height)
    mode: str = "paint"  # "paint" or "erase"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "points": [[round(float(p[0]), 5), round(float(p[1]), 5)] for p in self.points],
            "size": round(max(0.001, float(self.size)), 5),
            "mode": "erase" if str(self.mode).lower() == "erase" else "paint",
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BrushStroke:
        raw_pts = data.get("points", [])
        pts: List[Tuple[float, float]] = []
        if isinstance(raw_pts, (list, tuple)):
            for pt in raw_pts:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    pts.append((float(pt[0]), float(pt[1])))
        size = max(0.001, float(data.get("size", 0.05)))
        mode = "erase" if str(data.get("mode", "paint")).lower() == "erase" else "paint"
        return cls(points=pts, size=size, mode=mode)


@dataclass
class Node:
    id: str
    node_type: str
    title: str
    x: float
    y: float
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "node_type": self.node_type,
            "title": self.title,
            "x": self.x,
            "y": self.y,
            "params": copy.deepcopy(self.params),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Node:
        params = copy.deepcopy(dict(data.get("params", {})))
        for k, v in list(params.items()):
            if (
                isinstance(v, list)
                and len(v) == 3
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
            ):
                params[k] = (int(v[0]), int(v[1]), int(v[2]))
        return cls(
            id=str(data["id"]),
            node_type=str(data["node_type"]),
            title=str(data.get("title", data["node_type"])),
            x=float(data.get("x", 0.0)),
            y=float(data.get("y", 0.0)),
            params=params,
        )


@dataclass
class Connection:
    from_node_id: str
    from_port: str
    to_node_id: str
    to_port: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "from_node_id": self.from_node_id,
            "from_port": self.from_port,
            "to_node_id": self.to_node_id,
            "to_port": self.to_port,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, str]) -> Connection:
        return cls(
            from_node_id=str(data["from_node_id"]),
            from_port=str(data["from_port"]),
            to_node_id=str(data["to_node_id"]),
            to_port=str(data["to_port"]),
        )


@dataclass
class GraphComment:
    id: str
    text: str
    x: float
    y: float
    color: RGB = (72, 136, 232)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "x": self.x,
            "y": self.y,
            "color": list(self.color),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> GraphComment:
        raw_col = data.get("color", (72, 136, 232))
        if isinstance(raw_col, str):
            try:
                col = hex_to_rgb(raw_col)
            except ValueError:
                col = (72, 136, 232)
        elif isinstance(raw_col, (list, tuple)) and len(raw_col) == 3:
            col = (
                max(0, min(255, int(raw_col[0]))),
                max(0, min(255, int(raw_col[1]))),
                max(0, min(255, int(raw_col[2]))),
            )
        else:
            col = (72, 136, 232)
        return cls(
            id=str(data.get("id", f"cmt_{uuid.uuid4().hex[:8]}")),
            text=str(data.get("text", "")),
            x=float(data.get("x", 0.0)),
            y=float(data.get("y", 0.0)),
            color=col,
        )


@dataclass
class TextureGraph:
    id: str
    name: str
    width: int = 512
    height: int = 512
    folder: str = ""
    nodes: Dict[str, Node] = field(default_factory=dict)
    connections: List[Connection] = field(default_factory=list)
    comments: Dict[str, GraphComment] = field(default_factory=dict)
    selected_node_id: Optional[str] = None
    revision: int = 1
    time: float = 0.0  # Current timeline position in seconds
    is_subgraph: bool = False

    def __post_init__(self) -> None:
        self.folder = normalize_folder_path(self.folder)
        self.time = max(0.0, float(self.time))
        if any(n.node_type in ("SubGraphInput", "SubGraphOutput") for n in self.nodes.values()):
            self.is_subgraph = True

    @property
    def full_path(self) -> str:
        return f"{self.folder}/{self.name}" if self.folder else self.name

    def mark_dirty(self) -> None:
        self.revision += 1

    def add_comment(self, comment: GraphComment) -> GraphComment:
        self.comments[comment.id] = comment
        return comment

    def remove_comment(self, comment_id: str) -> bool:
        if comment_id in self.comments:
            del self.comments[comment_id]
            return True
        return False

    def add_node(self, node: Node) -> Node:
        if node.node_type in ("SubGraphInput", "SubGraphOutput"):
            if not self.is_subgraph and any(n.node_type in ("Output", "TilesetOutput") for n in self.nodes.values()):
                raise ValueError(f"Cannot add {node.node_type} to a top-level texture graph.")
            if any(n.node_type == node.node_type for n in self.nodes.values()):
                raise ValueError(f"Subgraph already has a {node.node_type} node.")
            self.is_subgraph = True
        elif node.node_type == "Output":
            if self.is_subgraph:
                raise ValueError("Cannot add an Output node to a subgraph.")
            other_nodes = [n for n in list(self.nodes.values()) if n.node_type == "TilesetOutput"]
            if other_nodes:
                for old in other_nodes:
                    for conn in self.connections:
                        if conn.to_node_id == old.id:
                            conn.to_node_id = node.id
                    for k in ("enable_alpha", "alpha_color", "threshold"):
                        if k in old.params and k in node.params:
                            node.params[k] = old.params[k]
                    del self.nodes[old.id]
            elif any(n.node_type == "Output" for n in self.nodes.values()):
                raise ValueError("Graph already has an Output node.")
        elif node.node_type == "TilesetOutput":
            if self.is_subgraph:
                raise ValueError("Cannot add a TilesetOutput node to a subgraph.")
            other_nodes = [n for n in list(self.nodes.values()) if n.node_type == "Output"]
            if other_nodes:
                for old in other_nodes:
                    for conn in self.connections:
                        if conn.to_node_id == old.id:
                            conn.to_node_id = node.id
                    for k in ("enable_alpha", "alpha_color", "threshold"):
                        if k in old.params and k in node.params:
                            node.params[k] = old.params[k]
                    del self.nodes[old.id]
            elif any(n.node_type == "TilesetOutput" for n in self.nodes.values()):
                raise ValueError("Graph already has a TilesetOutput node.")

        self.nodes[node.id] = node
        self.selected_node_id = node.id
        self.mark_dirty()
        return node

    def remove_node(self, node_id: str) -> bool:
        node = self.nodes.get(node_id)
        if node is None:
            return False
        if node.node_type in ("Output", "TilesetOutput", "SubGraphInput", "SubGraphOutput"):
            if node.node_type in ("Output", "TilesetOutput"):
                out_nodes = [n for n in self.nodes.values() if n.node_type in ("Output", "TilesetOutput")]
                if len(out_nodes) <= 1:
                    return False
            else:
                same_type_nodes = [n for n in self.nodes.values() if n.node_type == node.node_type]
                if len(same_type_nodes) <= 1:
                    return False

        del self.nodes[node_id]
        self.connections = [
            c
            for c in self.connections
            if c.from_node_id != node_id and c.to_node_id != node_id
        ]
        if self.selected_node_id == node_id:
            self.selected_node_id = next(iter(self.nodes.keys()), None)
        self.mark_dirty()
        return True

    def would_create_cycle(self, from_node_id: str, to_node_id: str) -> bool:
        if from_node_id == to_node_id:
            return True
        visited = set()
        stack = [to_node_id]
        while stack:
            curr = stack.pop()
            if curr == from_node_id:
                return True
            if curr in visited:
                continue
            visited.add(curr)
            for c in self.connections:
                if c.from_node_id == curr:
                    stack.append(c.to_node_id)
        return False

    def connect(
        self, from_node_id: str, from_port: str, to_node_id: str, to_port: str
    ) -> bool:
        if from_node_id not in self.nodes or to_node_id not in self.nodes:
            return False
        if self.would_create_cycle(from_node_id, to_node_id):
            return False
        self.connections = [
            c
            for c in self.connections
            if not (c.to_node_id == to_node_id and c.to_port == to_port)
        ]
        self.connections.append(
            Connection(
                from_node_id=from_node_id,
                from_port=from_port,
                to_node_id=to_node_id,
                to_port=to_port,
            )
        )
        self.mark_dirty()
        return True

    def disconnect_input(self, to_node_id: str, to_port: str) -> Optional[Connection]:
        removed: Optional[Connection] = None
        kept: List[Connection] = []
        for c in self.connections:
            if c.to_node_id == to_node_id and c.to_port == to_port and removed is None:
                removed = c
            else:
                kept.append(c)
        if removed is not None:
            self.connections = kept
            self.mark_dirty()
        return removed

    def get_output_node(self) -> Optional[Node]:
        for node in self.nodes.values():
            if node.node_type in ("Output", "TilesetOutput"):
                return node
        for node in self.nodes.values():
            if node.node_type == "SubGraphOutput":
                return node
        return next(iter(self.nodes.values()), None)

    def get_subgraph_input_node(self) -> Optional[Node]:
        for node in self.nodes.values():
            if node.node_type == "SubGraphInput":
                return node
        return None

    def get_subgraph_output_node(self) -> Optional[Node]:
        for node in self.nodes.values():
            if node.node_type == "SubGraphOutput":
                return node
        return None

    def topological_order(self) -> List[str]:
        in_degree: Dict[str, int] = {nid: 0 for nid in self.nodes}
        adj: Dict[str, List[str]] = {nid: [] for nid in self.nodes}
        for c in self.connections:
            if c.from_node_id in self.nodes and c.to_node_id in self.nodes:
                adj[c.from_node_id].append(c.to_node_id)
                in_degree[c.to_node_id] += 1

        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        order: List[str] = []
        while queue:
            curr = queue.pop(0)
            order.append(curr)
            for nxt in adj[curr]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        for nid in self.nodes:
            if nid not in order:
                order.append(nid)
        return order

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "folder": self.folder,
            "is_subgraph": self.is_subgraph,
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "connections": [c.to_dict() for c in self.connections],
            "comments": [cm.to_dict() for cm in self.comments.values()],
            "selected_node_id": self.selected_node_id,
            "revision": self.revision,
            "time": self.time,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TextureGraph:
        nodes_list = [Node.from_dict(nd) for nd in data.get("nodes", [])]
        nodes_map = {n.id: n for n in nodes_list}
        conns = [Connection.from_dict(cd) for cd in data.get("connections", [])]
        comments_list = [GraphComment.from_dict(cmd) for cmd in data.get("comments", [])]
        comments_map = {cm.id: cm for cm in comments_list}
        is_sub = bool(data.get("is_subgraph", False)) or any(
            n.node_type in ("SubGraphInput", "SubGraphOutput") for n in nodes_list
        )
        return cls(
            id=str(data.get("id", uuid.uuid4().hex[:8])),
            name=str(data.get("name", "Untitled Texture")),
            width=int(data.get("width", 512)),
            height=int(data.get("height", 512)),
            folder=normalize_folder_path(str(data.get("folder", ""))),
            nodes=nodes_map,
            connections=conns,
            comments=comments_map,
            selected_node_id=data.get("selected_node_id"),
            revision=int(data.get("revision", 1)),
            time=float(data.get("time", 0.0)),
            is_subgraph=is_sub,
        )

    def clone(self, new_name: Optional[str] = None) -> TextureGraph:
        data = self.to_dict()
        data["id"] = uuid.uuid4().hex[:8]
        data["name"] = new_name or f"{self.name} Copy"
        data["revision"] = 1
        return TextureGraph.from_dict(data)

    def clone_as_subgraph(self, new_name: Optional[str] = None) -> TextureGraph:
        """
        Duplicates this graph as a Subgraph by removing the 'Output' node
        and inserting 'SubGraphInput' and 'SubGraphOutput' nodes (rewiring any
        connection that targeted Output's 'in' port to SubGraphOutput's 'color' port).
        """
        data = self.to_dict()
        data["id"] = f"sub_{uuid.uuid4().hex[:8]}"
        data["name"] = new_name or f"{self.name} Subgraph"
        data["is_subgraph"] = True
        data["revision"] = 1

        raw_nodes: List[Dict[str, Any]] = list(data.get("nodes", []))
        out_nodes = [nd for nd in raw_nodes if nd.get("node_type") in ("Output", "TilesetOutput")]
        out_ids = {str(nd["id"]) for nd in out_nodes}
        kept_nodes = [
            nd
            for nd in raw_nodes
            if nd.get("node_type") not in ("Output", "TilesetOutput", "SubGraphInput", "SubGraphOutput")
        ]

        if kept_nodes:
            min_x = min(float(nd.get("x", 80.0)) for nd in kept_nodes)
            max_x = max(float(nd.get("x", 300.0)) for nd in kept_nodes)
            first_y = float(kept_nodes[0].get("y", 80.0))
        else:
            min_x = 280.0
            max_x = 280.0
            first_y = 80.0

        in_x = min_x - 210.0
        in_y = first_y
        if out_nodes:
            out_x = float(out_nodes[0].get("x", max_x + 210.0))
            out_y = float(out_nodes[0].get("y", first_y))
        else:
            out_x = max_x + 210.0
            out_y = first_y

        sub_in_id = f"subin_{uuid.uuid4().hex[:6]}"
        sub_out_id = f"subout_{uuid.uuid4().hex[:6]}"

        sub_in_dict: Dict[str, Any] = {
            "id": sub_in_id,
            "node_type": "SubGraphInput",
            "title": "SubGraph Input",
            "x": in_x,
            "y": in_y,
            "params": {"template_path": ""},
        }
        sub_out_dict: Dict[str, Any] = {
            "id": sub_out_id,
            "node_type": "SubGraphOutput",
            "title": "SubGraph Output",
            "x": out_x,
            "y": out_y,
            "params": {},
        }

        new_conns: List[Dict[str, str]] = []
        connected_to_sub_out_color = False
        for cd in data.get("connections", []):
            f_id = str(cd.get("from_node_id", ""))
            t_id = str(cd.get("to_node_id", ""))
            f_port = str(cd.get("from_port", ""))
            t_port = str(cd.get("to_port", ""))
            if f_id in out_ids:
                continue
            if t_id in out_ids:
                if t_port == "in" and not connected_to_sub_out_color:
                    new_conns.append(
                        {
                            "from_node_id": f_id,
                            "from_port": f_port,
                            "to_node_id": sub_out_id,
                            "to_port": "color",
                        }
                    )
                    connected_to_sub_out_color = True
                continue
            new_conns.append(dict(cd))

        if not kept_nodes and not connected_to_sub_out_color:
            new_conns.append(
                {
                    "from_node_id": sub_in_id,
                    "from_port": "color",
                    "to_node_id": sub_out_id,
                    "to_port": "color",
                }
            )
            new_conns.append(
                {
                    "from_node_id": sub_in_id,
                    "from_port": "mask",
                    "to_node_id": sub_out_id,
                    "to_port": "mask",
                }
            )

        data["nodes"] = [sub_in_dict] + kept_nodes + [sub_out_dict]
        data["connections"] = new_conns
        data["selected_node_id"] = sub_in_id
        return TextureGraph.from_dict(data)


@dataclass
class TreeEntry:
    kind: str  # "root", "folder", or "texture"
    path: str  # folder path for "folder"/"root", or texture.id for "texture"
    name: str
    depth: int
    is_expanded: bool = True
    tex_count: int = 0
    texture: Optional[TextureGraph] = None


@dataclass
class ProjectRenderJob:
    """
    Project Render Job specification for exporting textures/animations to disk.
    Each job specifies which textures to include (with folder-aware hierarchical selection).
    """
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    name: str = "Render Job"
    texture_ids: List[str] = field(default_factory=list)
    output_format: str = "PNG"
    start_time: float = 0.0
    end_time: float = 0.0
    fps: int = 30
    enabled: bool = True
    override_width: Optional[int] = None
    override_height: Optional[int] = None
    output_dir: Optional[str] = None
    sub_directory: bool = False

    def __init__(
        self,
        id: Optional[str] = None,
        name: str = "Render Job",
        texture_ids: Optional[List[str]] = None,
        output_format: str = "PNG",
        start_time: float = 0.0,
        end_time: float = 0.0,
        fps: int = 30,
        enabled: bool = True,
        override_width: Optional[int] = None,
        override_height: Optional[int] = None,
        output_dir: Optional[str] = None,
        sub_directory: bool = False,
        subdir: Optional[bool] = None,
        sub_dir: Optional[bool] = None,
        use_sub_dir: Optional[bool] = None,
        use_subdir: Optional[bool] = None,
        use_sub_directory: Optional[bool] = None,
        **kwargs: Any,
    ):
        self.id = str(id) if id is not None else uuid.uuid4().hex[:8]
        self.name = str(name)
        if texture_ids is not None:
            self.texture_ids = list(texture_ids)
        elif "texture_id" in kwargs and kwargs["texture_id"]:
            self.texture_ids = [str(kwargs["texture_id"])]
        else:
            self.texture_ids = []
        self.output_format = str(output_format).upper()
        self.start_time = float(start_time)
        self.end_time = float(end_time)
        self.fps = max(1, int(fps))
        self.enabled = bool(enabled)
        self.override_width = int(override_width) if override_width is not None and int(override_width) > 0 else None
        self.override_height = int(override_height) if override_height is not None and int(override_height) > 0 else None
        self.output_dir = str(output_dir) if output_dir is not None else None

        sub_flag = sub_directory
        for alias in (subdir, sub_dir, use_sub_dir, use_subdir, use_sub_directory):
            if alias is not None:
                sub_flag = bool(alias)
                break
        self.sub_directory = bool(sub_flag)

        for k, v in kwargs.items():
            setattr(self, k, v)

    @property
    def subdir(self) -> bool:
        return self.sub_directory

    @subdir.setter
    def subdir(self, val: bool) -> None:
        self.sub_directory = bool(val)

    @property
    def sub_dir(self) -> bool:
        return self.sub_directory

    @sub_dir.setter
    def sub_dir(self, val: bool) -> None:
        self.sub_directory = bool(val)

    @property
    def use_subdir(self) -> bool:
        return self.sub_directory

    @use_subdir.setter
    def use_subdir(self, val: bool) -> None:
        self.sub_directory = bool(val)

    @property
    def use_sub_dir(self) -> bool:
        return self.sub_directory

    @use_sub_dir.setter
    def use_sub_dir(self, val: bool) -> None:
        self.sub_directory = bool(val)

    @property
    def use_sub_directory(self) -> bool:
        return self.sub_directory

    @use_sub_directory.setter
    def use_sub_directory(self, val: bool) -> None:
        self.sub_directory = bool(val)

    @property
    def job_type(self) -> str:
        """Legacy property for backward compatibility."""
        return "custom"

    @property
    def texture_id(self) -> Optional[str]:
        """Legacy property for backward compatibility."""
        return self.texture_ids[0] if self.texture_ids else None

    @texture_id.setter
    def texture_id(self, val: Optional[str]) -> None:
        if val:
            if val not in self.texture_ids:
                self.texture_ids.append(val)
        else:
            self.texture_ids.clear()

    def get_target_textures(self, project: Project) -> List[TextureGraph]:
        """Returns the list of top-level TextureGraphs in the project included in this render job (excludes subgraphs)."""
        if not project or not project.textures:
            return []
        if self.texture_ids:
            tex_map = {
                t.id: t
                for t in project.textures
                if not getattr(t, "is_subgraph", False)
            }
            return [tex_map[tid] for tid in self.texture_ids if tid in tex_map]
        return []

    def is_texture_included(self, texture_id: str) -> bool:
        return texture_id in self.texture_ids

    def set_texture_included(self, texture_id: str, included: bool) -> None:
        if included:
            if texture_id not in self.texture_ids:
                self.texture_ids.append(texture_id)
        else:
            if texture_id in self.texture_ids:
                self.texture_ids.remove(texture_id)

    def toggle_texture(self, texture_id: str) -> bool:
        if texture_id in self.texture_ids:
            self.texture_ids.remove(texture_id)
            return False
        else:
            self.texture_ids.append(texture_id)
            return True

    @property
    def num_frames(self) -> int:
        if self.end_time <= self.start_time:
            return 1
        return max(1, int(round((self.end_time - self.start_time) * self.fps)) + 1)

    def get_frame_times(self) -> List[float]:
        n = self.num_frames
        if n == 1:
            return [max(0.0, float(self.start_time))]
        step = 1.0 / max(1, self.fps)
        return [round(max(0.0, float(self.start_time)) + i * step, 6) for i in range(n)]

    def compute_output_path(
        self,
        project_name: str,
        texture: TextureGraph,
        frame_number: Optional[int] = None,
        base_dir: Optional[str | Path] = None,
    ) -> Path:
        """
        Computes the target output filesystem path according to Texturang rules:
        - If number of frames is 1:
            exports/{Project Name}/{Texture Folder Path}/{Texture Name}.{Format}
        - If number of frames > 1:
            exports/{Project Name}/{Texture Folder Path}/{Texture Name}/{Texture Name}_{FrameNumber}.{Format}
        - If sub_directory is True:
            exports/{Project Name}/{Render Job Name}/{Texture Folder Path}/{Texture Name}.{Format}
        """
        base_dir = base_dir if base_dir else self.output_dir
        base = Path(base_dir) if base_dir else default_exports_dir()
        proj_dir = (project_name or "").strip() or "Untitled Project"
        ext_map = {"JPEG": "jpg", "JPEG2000": "jp2", "TIFF": "tif", "WEBP": "webp"}
        fmt_upper = self.output_format.upper()
        ext = ext_map.get(fmt_upper, self.output_format.lower())

        folder_part = texture.folder.strip("/").strip() if texture.folder else ""
        tex_name = texture.name.strip() or "Untitled"

        parts: List[Any] = [base, proj_dir]
        if self.sub_directory:
            job_dir = self.name.strip() or "Render Job"
            parts.extend([p for p in re.split(r"[\\/]", job_dir) if p])

        if folder_part:
            parts.extend([p for p in folder_part.split("/") if p])

        if self.num_frames == 1 or frame_number is None:
            parts.append(f"{tex_name}.{ext}")
            return Path(*parts)
        else:
            parts.append(tex_name)
            parts.append(f"{tex_name}_{frame_number}.{ext}")
            return Path(*parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "texture_ids": list(self.texture_ids),
            "output_format": self.output_format,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "fps": self.fps,
            "enabled": self.enabled,
            "override_width": self.override_width,
            "override_height": self.override_height,
            "output_dir": self.output_dir,
            "sub_directory": self.sub_directory,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProjectRenderJob:
        ow = data.get("override_width")
        oh = data.get("override_height")
        raw_ids = data.get("texture_ids")
        if raw_ids is not None:
            texture_ids = [str(x) for x in raw_ids]
        else:
            texture_ids = []
            if data.get("texture_id"):
                texture_ids.append(str(data["texture_id"]))

        sub_directory = bool(
            data.get("sub_directory")
            or data.get("subdir")
            or data.get("sub_dir")
            or data.get("use_sub_directory")
            or data.get("use_sub_dir")
            or data.get("use_subdir")
            or False
        )

        job = cls(
            id=str(data.get("id", uuid.uuid4().hex[:8])),
            name=str(data.get("name", "Render Job")),
            texture_ids=texture_ids,
            output_format=str(data.get("output_format", "PNG")).upper(),
            start_time=float(data.get("start_time", 0.0)),
            end_time=float(data.get("end_time", 0.0)),
            fps=max(1, int(data.get("fps", 30))),
            enabled=bool(data.get("enabled", True)),
            override_width=int(ow) if ow is not None and int(ow) > 0 else None,
            override_height=int(oh) if oh is not None and int(oh) > 0 else None,
            output_dir=data.get("output_dir", None),
            sub_directory=sub_directory,
        )
        if raw_ids is None and data.get("job_type") == "all_textures":
            setattr(job, "_legacy_all_textures", True)
        return job


RenderJobDef = ProjectRenderJob
RenderJob = ProjectRenderJob


@dataclass
class ProjectAsset:
    """
    An asset (image, font, text, or binary) embedded inside a .txproj project file
    as a base64 content string and referenced throughout the project by its UUID
    via 'asset://<uuid>' URLs.
    """

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = "Untitled Asset"
    kind: str = "binary"  # "image", "font", "text", "binary"
    content_b64: str = ""
    filename: str = ""
    mime_type: str = ""
    size_bytes: int = 0

    def __post_init__(self) -> None:
        self.id = str(self.id).strip() or str(uuid.uuid4())
        self.name = str(self.name).strip() or "Untitled Asset"
        norm_kind = str(self.kind or "").strip().lower()
        if norm_kind not in ASSET_KINDS:
            norm_kind = infer_asset_kind(self.filename or self.name)
        self.kind = norm_kind
        self.filename = str(self.filename or "").strip() or self.name
        self.content_b64 = str(self.content_b64 or "").strip()
        if not self.mime_type:
            self.mime_type = infer_mime_type(self.filename, self.kind)
        if self.size_bytes <= 0 and self.content_b64:
            self.size_bytes = len(self.get_bytes())

    @property
    def asset_url(self) -> str:
        return make_asset_url(self.id)

    def get_bytes(self) -> bytes:
        if not self.content_b64:
            return b""
        try:
            return base64.b64decode(self.content_b64)
        except Exception:
            return b""

    def set_bytes(self, raw: bytes) -> None:
        data = bytes(raw)
        self.content_b64 = base64.b64encode(data).decode("ascii")
        self.size_bytes = len(data)

    def get_text(self, encoding: str = "utf-8") -> str:
        return self.get_bytes().decode(encoding, errors="replace")

    def export_to_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.get_bytes())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "filename": self.filename,
            "mime_type": self.mime_type,
            "size_bytes": self.size_bytes,
            "content": self.content_b64,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProjectAsset:
        aid = str(data.get("id") or data.get("uuid") or uuid.uuid4())
        filename = str(data.get("filename", ""))
        name = str(data.get("name") or filename or "Untitled Asset")
        raw_b64 = data.get("content")
        if raw_b64 is None:
            raw_b64 = data.get("content_b64")
        if raw_b64 is None:
            raw_b64 = data.get("data", "")
        kind = str(data.get("kind") or data.get("type") or infer_asset_kind(filename or name))
        mime_type = str(data.get("mime_type") or "")
        size_bytes = int(data.get("size_bytes", 0) or 0)
        return cls(
            id=aid,
            name=name,
            kind=kind,
            content_b64=str(raw_b64 or ""),
            filename=filename or name,
            mime_type=mime_type,
            size_bytes=size_bytes,
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        name: Optional[str] = None,
        kind: Optional[str] = None,
        asset_id: Optional[str] = None,
    ) -> ProjectAsset:
        p = Path(path)
        raw = p.read_bytes()
        resolved_filename = p.name
        resolved_kind = (
            str(kind).strip().lower()
            if kind and str(kind).strip().lower() in ASSET_KINDS
            else infer_asset_kind(resolved_filename)
        )
        return cls(
            id=asset_id or str(uuid.uuid4()),
            name=(name or resolved_filename or "Untitled Asset"),
            kind=resolved_kind,
            content_b64=base64.b64encode(raw).decode("ascii"),
            filename=resolved_filename,
            mime_type=infer_mime_type(resolved_filename, resolved_kind),
            size_bytes=len(raw),
        )

    @classmethod
    def from_bytes(
        cls,
        raw: bytes,
        name: str,
        *,
        kind: Optional[str] = None,
        filename: Optional[str] = None,
        asset_id: Optional[str] = None,
    ) -> ProjectAsset:
        fname = filename or name
        resolved_kind = (
            str(kind).strip().lower()
            if kind and str(kind).strip().lower() in ASSET_KINDS
            else infer_asset_kind(fname)
        )
        data = bytes(raw)
        return cls(
            id=asset_id or str(uuid.uuid4()),
            name=name,
            kind=resolved_kind,
            content_b64=base64.b64encode(data).decode("ascii"),
            filename=fname,
            mime_type=infer_mime_type(fname, resolved_kind),
            size_bytes=len(data),
        )

    def clone(self, new_name: Optional[str] = None) -> ProjectAsset:
        return ProjectAsset(
            id=str(uuid.uuid4()),
            name=new_name or f"{self.name} Copy",
            kind=self.kind,
            content_b64=self.content_b64,
            filename=self.filename,
            mime_type=self.mime_type,
            size_bytes=self.size_bytes,
        )


def collect_referenced_asset_ids(
    graphs: List[Dict[str, Any]],
) -> Set[str]:
    """Scans serialized TextureGraph dicts for any 'asset://<uuid>' node parameter values."""
    referenced: Set[str] = set()
    for gd in graphs:
        if not isinstance(gd, dict):
            continue
        for nd in gd.get("nodes", []):
            if not isinstance(nd, dict):
                continue
            params = nd.get("params", {})
            if not isinstance(params, dict):
                continue
            for val in params.values():
                aid = parse_asset_url(val)
                if aid:
                    referenced.add(aid)
    return referenced


@dataclass
class Project:
    name: str = "Untitled Project"
    textures: List[TextureGraph] = field(default_factory=list)
    folders: List[str] = field(default_factory=list)
    palettes: List[ProjectPalette] = field(default_factory=list)
    assets: List[ProjectAsset] = field(default_factory=list)
    render_jobs: List[ProjectRenderJob] = field(default_factory=list)
    active_texture_id: Optional[str] = None
    active_palette_id: Optional[str] = None
    active_asset_id: Optional[str] = None
    selected_folder: str = ""
    file_path: Optional[str] = None
    fps: int = 30  # Timeline frames per second

    def __post_init__(self) -> None:
        self.fps = max(1, min(240, int(self.fps)))
        self._sync_folders()
        if self.palettes and not any(p.id == self.active_palette_id for p in self.palettes):
            self.active_palette_id = self.palettes[0].id
        if self.assets and not any(a.id == self.active_asset_id for a in self.assets):
            self.active_asset_id = self.assets[0].id

    @property
    def active_asset(self) -> Optional[ProjectAsset]:
        if not self.assets:
            return None
        for a in self.assets:
            if a.id == self.active_asset_id:
                return a
        self.active_asset_id = self.assets[0].id
        return self.assets[0]

    def add_asset(self, asset: ProjectAsset) -> ProjectAsset:
        existing_ids = {a.id for a in self.assets}
        if asset.id in existing_ids:
            asset.id = str(uuid.uuid4())
        self.assets.append(asset)
        self.active_asset_id = asset.id
        return asset

    def remove_asset(self, asset_id: str) -> bool:
        target_id = parse_asset_url(asset_id) or str(asset_id)
        idx = next((i for i, a in enumerate(self.assets) if a.id == target_id), -1)
        if idx < 0:
            return False
        self.assets.pop(idx)
        if self.active_asset_id == target_id:
            if self.assets:
                new_idx = min(idx, len(self.assets) - 1)
                self.active_asset_id = self.assets[new_idx].id
            else:
                self.active_asset_id = None
        return True

    def get_asset(self, asset_id_or_url: str) -> Optional[ProjectAsset]:
        if not asset_id_or_url:
            return None
        target_id = parse_asset_url(asset_id_or_url) or str(asset_id_or_url).strip()
        for a in self.assets:
            if a.id == target_id:
                return a
        return None

    def get_assets_by_kind(self, kind: Optional[str] = None) -> List[ProjectAsset]:
        if not kind or kind == "all":
            return list(self.assets)
        norm = str(kind).strip().lower()
        return [a for a in self.assets if a.kind == norm]

    def import_asset_from_file(
        self,
        path: str | Path,
        *,
        name: Optional[str] = None,
        kind: Optional[str] = None,
    ) -> ProjectAsset:
        asset = ProjectAsset.from_file(path, name=name, kind=kind)
        return self.add_asset(asset)

    def get_asset_usage_count(self, asset_id: str) -> int:
        target_id = parse_asset_url(asset_id) or str(asset_id)
        count = 0
        for tex in self.textures:
            for node in tex.nodes.values():
                for val in node.params.values():
                    if parse_asset_url(val) == target_id:
                        count += 1
        return count

    def get_textures_referencing_asset(self, asset_id: str) -> List[TextureGraph]:
        target_id = parse_asset_url(asset_id) or str(asset_id)
        direct: List[TextureGraph] = []
        direct_sub_ids: Set[str] = set()
        for tex in self.textures:
            used = False
            for node in tex.nodes.values():
                for val in node.params.values():
                    if parse_asset_url(val) == target_id:
                        used = True
                        break
                if used:
                    break
            if used:
                direct.append(tex)
                if getattr(tex, "is_subgraph", False):
                    direct_sub_ids.add(tex.id)
        if not direct_sub_ids:
            return direct
        result = list(direct)
        seen = {t.id for t in result}
        for tex in self.textures:
            if tex.id in seen:
                continue
            if any(nd.node_type == "CallSubGraph" for nd in tex.nodes.values()):
                result.append(tex)
                seen.add(tex.id)
        return result

    @property
    def active_palette(self) -> Optional[ProjectPalette]:
        if not self.palettes:
            return None
        for p in self.palettes:
            if p.id == self.active_palette_id:
                return p
        self.active_palette_id = self.palettes[0].id
        return self.palettes[0]

    def add_palette(self, palette: ProjectPalette) -> ProjectPalette:
        self.palettes.append(palette)
        self.active_palette_id = palette.id
        return palette

    def remove_palette(self, palette_id: str) -> bool:
        idx = next((i for i, p in enumerate(self.palettes) if p.id == palette_id), -1)
        if idx < 0:
            return False
        self.palettes.pop(idx)
        if self.active_palette_id == palette_id:
            if self.palettes:
                new_idx = min(idx, len(self.palettes) - 1)
                self.active_palette_id = self.palettes[new_idx].id
            else:
                self.active_palette_id = None
        return True

    def _sync_folders(self) -> None:
        """Ensures all ancestor folders from self.folders and texture.folder are present."""
        all_set: Set[str] = set()
        for f in self.folders:
            nf = normalize_folder_path(f)
            if nf:
                parts = nf.split("/")
                for i in range(1, len(parts) + 1):
                    all_set.add("/".join(parts[:i]))
        for t in self.textures:
            nf = normalize_folder_path(t.folder)
            t.folder = nf
            if nf:
                parts = nf.split("/")
                for i in range(1, len(parts) + 1):
                    all_set.add("/".join(parts[:i]))
        self.folders = sorted(all_set)

    @property
    def active_texture(self) -> Optional[TextureGraph]:
        if not self.textures:
            return None
        for t in self.textures:
            if t.id == self.active_texture_id:
                return t
        self.active_texture_id = self.textures[0].id
        return self.textures[0]

    def ensure_folder(self, folder_path: str) -> str:
        norm = normalize_folder_path(folder_path)
        if norm and norm not in self.folders:
            self.folders.append(norm)
            self._sync_folders()
        return norm

    def add_folder(self, parent_folder: str, folder_name: str) -> str:
        clean_name = folder_name.replace("/", "_").replace("\\", "_").strip() or "New Folder"
        parent = normalize_folder_path(parent_folder)
        base_path = f"{parent}/{clean_name}" if parent else clean_name
        candidate = base_path
        idx = 2
        while candidate in self.folders:
            candidate = f"{base_path}_{idx}"
            idx += 1
        self.ensure_folder(candidate)
        self.selected_folder = candidate
        return candidate

    def rename_folder(self, old_path: str, new_leaf_name: str) -> Optional[str]:
        old_norm = normalize_folder_path(old_path)
        if not old_norm or old_norm not in self.folders:
            return None
        clean_leaf = new_leaf_name.replace("/", "_").replace("\\", "_").strip()
        if not clean_leaf:
            return None
        parts = old_norm.split("/")
        parts[-1] = clean_leaf
        new_norm = "/".join(parts)
        if new_norm == old_norm:
            return old_norm

        prefix = old_norm + "/"
        new_folders: List[str] = []
        for f in self.folders:
            if f == old_norm:
                new_folders.append(new_norm)
            elif f.startswith(prefix):
                new_folders.append(new_norm + "/" + f[len(prefix):])
            else:
                new_folders.append(f)
        self.folders = new_folders

        for t in self.textures:
            if t.folder == old_norm:
                t.folder = new_norm
            elif t.folder.startswith(prefix):
                t.folder = new_norm + "/" + t.folder[len(prefix):]

        if self.selected_folder == old_norm:
            self.selected_folder = new_norm
        elif self.selected_folder.startswith(prefix):
            self.selected_folder = new_norm + "/" + self.selected_folder[len(prefix):]

        self._sync_folders()
        return new_norm

    def move_folder(self, src_folder: str, target_parent_folder: str) -> Optional[str]:
        src = normalize_folder_path(src_folder)
        dst_parent = normalize_folder_path(target_parent_folder)
        if not src or src == dst_parent or dst_parent.startswith(src + "/"):
            return None
        leaf = src.split("/")[-1]
        new_path = f"{dst_parent}/{leaf}" if dst_parent else leaf
        if new_path == src:
            return src

        prefix = src + "/"
        self.folders = [
            new_path if f == src else (new_path + "/" + f[len(prefix):] if f.startswith(prefix) else f)
            for f in self.folders
        ]
        for t in self.textures:
            if t.folder == src:
                t.folder = new_path
            elif t.folder.startswith(prefix):
                t.folder = new_path + "/" + t.folder[len(prefix):]

        self.selected_folder = new_path
        self._sync_folders()
        return new_path

    def delete_folder(self, folder_path: str) -> bool:
        target = normalize_folder_path(folder_path)
        if not target or target not in self.folders:
            return False
        parent = "/".join(target.split("/")[:-1])
        prefix = target + "/"

        # Move any textures inside this folder (or its subfolders) to the parent folder
        for t in self.textures:
            if t.folder == target or t.folder.startswith(prefix):
                t.folder = parent

        self.folders = [
            f for f in self.folders if f != target and not f.startswith(prefix)
        ]
        if self.selected_folder == target or self.selected_folder.startswith(prefix):
            self.selected_folder = parent
        self._sync_folders()
        return True

    def move_texture_to_folder(self, tex_id: str, target_folder: str) -> bool:
        norm = normalize_folder_path(target_folder)
        for t in self.textures:
            if t.id == tex_id:
                t.folder = norm
                if norm:
                    self.ensure_folder(norm)
                self.selected_folder = norm
                return True
        return False

    def add_texture(self, tex: TextureGraph) -> TextureGraph:
        tex.folder = normalize_folder_path(tex.folder)
        self.textures.append(tex)
        self.active_texture_id = tex.id
        self.selected_folder = tex.folder
        self._sync_folders()
        return tex

    def import_project(self, other: Project) -> List[TextureGraph]:
        """
        Imports all texture graphs (and folder structure + embedded assets) from another Project,
        concatenating them onto this Project's textures list.
        """
        for folder in other.folders:
            self.ensure_folder(folder)

        # Merge embedded assets, remapping colliding UUIDs with different content
        existing_assets: Dict[str, ProjectAsset] = {a.id: a for a in self.assets}
        asset_id_remap: Dict[str, str] = {}
        for asset in other.assets:
            cloned_asset = ProjectAsset.from_dict(asset.to_dict())
            existing = existing_assets.get(cloned_asset.id)
            if existing is not None:
                if existing.content_b64 == cloned_asset.content_b64:
                    continue
                new_aid = str(uuid.uuid4())
                while new_aid in existing_assets:
                    new_aid = str(uuid.uuid4())
                asset_id_remap[asset.id] = new_aid
                cloned_asset.id = new_aid
            existing_assets[cloned_asset.id] = cloned_asset
            self.assets.append(cloned_asset)
            if not self.active_asset_id:
                self.active_asset_id = cloned_asset.id

        existing_ids: Set[str] = {t.id for t in self.textures}
        id_remap: Dict[str, str] = {}
        imported: List[TextureGraph] = []

        for tex in other.textures:
            cloned = TextureGraph.from_dict(tex.to_dict())
            if cloned.id in existing_ids:
                prefix = "sub" if getattr(cloned, "is_subgraph", False) else "tex"
                new_id = f"{prefix}_{uuid.uuid4().hex[:8]}"
                while new_id in existing_ids:
                    new_id = f"{prefix}_{uuid.uuid4().hex[:8]}"
                id_remap[tex.id] = new_id
                cloned.id = new_id
            existing_ids.add(cloned.id)
            imported.append(cloned)

        if id_remap or asset_id_remap:
            for cloned in imported:
                for node in cloned.nodes.values():
                    if id_remap and node.node_type == "CallSubGraph":
                        for key in ("subgraph_id", "subgraph"):
                            ref_val = str(node.params.get(key, ""))
                            if ref_val in id_remap:
                                node.params[key] = id_remap[ref_val]
                    if asset_id_remap:
                        for pkey, pval in list(node.params.items()):
                            aid = parse_asset_url(pval)
                            if aid and aid in asset_id_remap:
                                node.params[pkey] = make_asset_url(asset_id_remap[aid])

        self.textures.extend(imported)
        if not self.active_texture_id and self.textures:
            self.active_texture_id = self.textures[0].id
        self._sync_folders()
        return imported

    def remove_texture(self, tex_id: str) -> bool:
        if len(self.textures) <= 1:
            return False
        idx = next((i for i, t in enumerate(self.textures) if t.id == tex_id), -1)
        if idx < 0:
            return False
        self.textures.pop(idx)
        if self.active_texture_id == tex_id:
            new_idx = min(idx, len(self.textures) - 1)
            self.active_texture_id = self.textures[new_idx].id
            self.selected_folder = self.textures[new_idx].folder
        # Remove from any render jobs
        for job in self.render_jobs:
            if tex_id in job.texture_ids:
                job.texture_ids.remove(tex_id)
        return True

    def get_textures_in_folder(
        self, folder_path: str, recursive: bool = True
    ) -> List[TextureGraph]:
        """Returns textures located in folder_path (and subfolders if recursive=True)."""
        norm = normalize_folder_path(folder_path)
        if not norm:
            if recursive:
                return list(self.textures)
            return [t for t in self.textures if not t.folder]
        prefix = norm + "/"
        if recursive:
            return [t for t in self.textures if t.folder == norm or t.folder.startswith(prefix)]
        return [t for t in self.textures if t.folder == norm]

    def get_folder_selection_state(
        self, folder_path: str, selected_ids: Union[Set[str], List[str]], recursive: bool = True
    ) -> Tuple[str, int, int]:
        """
        Returns (state, selected_count, total_count) for a folder given selected texture IDs.
        Only counts top-level renderable graphs (excludes subgraphs).
        state is 'checked' | 'partial' | 'unchecked'.
        """
        texs = [
            t
            for t in self.get_textures_in_folder(folder_path, recursive=recursive)
            if not getattr(t, "is_subgraph", False)
        ]
        total = len(texs)
        if total == 0:
            return ("unchecked", 0, 0)
        sel_set = set(selected_ids)
        sel_count = sum(1 for t in texs if t.id in sel_set)
        if sel_count == total:
            return ("checked", sel_count, total)
        elif sel_count > 0:
            return ("partial", sel_count, total)
        else:
            return ("unchecked", 0, total)

    def toggle_folder_selection(
        self, job: ProjectRenderJob, folder_path: str, recursive: bool = True
    ) -> None:
        """Toggles hierarchical selection of all top-level textures within folder_path for the given job."""
        texs = [
            t
            for t in self.get_textures_in_folder(folder_path, recursive=recursive)
            if not getattr(t, "is_subgraph", False)
        ]
        if not texs:
            return
        state, sel_count, total = self.get_folder_selection_state(
            folder_path, job.texture_ids, recursive=recursive
        )
        if state == "checked":
            # Deselect all in this folder
            to_remove = {t.id for t in texs}
            job.texture_ids = [tid for tid in job.texture_ids if tid not in to_remove]
        else:
            # Select all top-level graphs in this folder
            for t in texs:
                if t.id not in job.texture_ids:
                    job.texture_ids.append(t.id)

    def add_render_job(self, job: ProjectRenderJob) -> ProjectRenderJob:
        self.render_jobs.append(job)
        return job

    def remove_render_job(self, job_id: str) -> bool:
        idx = next((i for i, j in enumerate(self.render_jobs) if j.id == job_id), -1)
        if idx < 0:
            return False
        self.render_jobs.pop(idx)
        return True

    def get_render_job(self, job_id: str) -> Optional[ProjectRenderJob]:
        for j in self.render_jobs:
            if j.id == job_id:
                return j
        return None

    def build_tree_entries(self, collapsed_folders: Set[str]) -> List[TreeEntry]:
        """Builds a hierarchical directory tree list of folders and textures."""
        self._sync_folders()
        entries: List[TreeEntry] = [
            TreeEntry(
                kind="root",
                path="",
                name=self.name,
                depth=0,
                is_expanded=True,
                tex_count=len(self.textures),
            )
        ]

        # Index direct child folders by parent path
        child_folders: Dict[str, List[str]] = {"": []}
        for f in self.folders:
            child_folders.setdefault(f, [])
            parent = "/".join(f.split("/")[:-1])
            child_folders.setdefault(parent, []).append(f)

        # Index textures by exact folder path
        tex_by_folder: Dict[str, List[TextureGraph]] = {"": []}
        for t in self.textures:
            tex_by_folder.setdefault(t.folder, []).append(t)

        # Count recursive textures per folder
        def count_recursive(folder_path: str) -> int:
            prefix = folder_path + "/" if folder_path else ""
            return sum(
                1
                for t in self.textures
                if t.folder == folder_path or ( folder_path and t.folder.startswith(prefix) )
            )

        def visit_folder(parent_path: str, depth: int) -> None:
            # 1. Subfolders first (alphabetical)
            for sub in sorted(child_folders.get(parent_path, [])):
                leaf = sub.split("/")[-1]
                is_exp = sub not in collapsed_folders
                entries.append(
                    TreeEntry(
                        kind="folder",
                        path=sub,
                        name=leaf,
                        depth=depth,
                        is_expanded=is_exp,
                        tex_count=count_recursive(sub),
                    )
                )
                if is_exp:
                    visit_folder(sub, depth + 1)

            # 2. Textures in this folder
            for tex in tex_by_folder.get(parent_path, []):
                entries.append(
                    TreeEntry(
                        kind="texture",
                        path=tex.id,
                        name=tex.name,
                        depth=depth,
                        texture=tex,
                    )
                )

        visit_folder("", 1)
        return entries

    def to_dict(self) -> Dict[str, Any]:
        self._sync_folders()
        return {
            "name": self.name,
            "active_texture_id": self.active_texture_id,
            "active_palette_id": self.active_palette_id,
            "active_asset_id": self.active_asset_id,
            "selected_folder": self.selected_folder,
            "fps": self.fps,
            "folders": list(self.folders),
            "palettes": [p.to_dict() for p in self.palettes],
            "assets": [a.to_dict() for a in self.assets],
            "render_jobs": [j.to_dict() for j in self.render_jobs],
            "textures": [t.to_dict() for t in self.textures],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], file_path: Optional[str] = None) -> Project:
        textures = [TextureGraph.from_dict(td) for td in data.get("textures", [])]
        folders = [normalize_folder_path(str(f)) for f in data.get("folders", []) if str(f).strip()]
        palettes = [ProjectPalette.from_dict(pd) for pd in data.get("palettes", [])]
        raw_assets = data.get("assets", [])
        assets: List[ProjectAsset] = []
        if isinstance(raw_assets, list):
            for ad in raw_assets:
                if isinstance(ad, dict):
                    assets.append(ProjectAsset.from_dict(ad))
        elif isinstance(raw_assets, dict):
            for aid, ad in raw_assets.items():
                if isinstance(ad, dict):
                    ad_copy = dict(ad)
                    ad_copy.setdefault("id", str(aid))
                    assets.append(ProjectAsset.from_dict(ad_copy))
        render_jobs = [ProjectRenderJob.from_dict(jd) for jd in data.get("render_jobs", [])]
        sub_ids = {t.id for t in textures if getattr(t, "is_subgraph", False)}
        for j in render_jobs:
            if getattr(j, "_legacy_all_textures", False):
                j.texture_ids = [t.id for t in textures if not getattr(t, "is_subgraph", False)]
            else:
                j.texture_ids = [tid for tid in j.texture_ids if tid not in sub_ids]
        active_id = data.get("active_texture_id")
        if not active_id and textures:
            active_id = textures[0].id
        active_pal_id = data.get("active_palette_id")
        if not active_pal_id and palettes:
            active_pal_id = palettes[0].id
        active_asset_id = data.get("active_asset_id")
        if not active_asset_id and assets:
            active_asset_id = assets[0].id
        sel_folder = normalize_folder_path(str(data.get("selected_folder", "")))
        return cls(
            name=str(data.get("name", "Loaded Project")),
            textures=textures,
            folders=folders,
            palettes=palettes,
            assets=assets,
            render_jobs=render_jobs,
            active_texture_id=active_id,
            active_palette_id=active_pal_id,
            active_asset_id=active_asset_id,
            selected_folder=sel_folder,
            file_path=file_path,
            fps=int(data.get("fps", 30)),
        )

    def save_to_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.file_path = str(p)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_from_file(cls, path: str | Path) -> Project:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data, file_path=str(p))
