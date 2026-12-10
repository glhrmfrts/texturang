from __future__ import annotations

import datetime
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import moderngl
import numpy as np

from texturang.basic_nodes._common import resolve_asset
from texturang.model import ParamDef, PortDef, is_asset_url
from texturang.nodes import NodeTypeSpec, ensure_color, ensure_height

_MGL_CTX: Optional[moderngl.Context] = None
_MGL_CTX_PID: Optional[int] = None
_MGL_QUAD_VBO: Optional[moderngl.Buffer] = None
_MGL_PROGRAM_CACHE: Dict[Tuple[int, str], moderngl.Program] = {}

_DEFAULT_SHADERTOY_GLSL = """
void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    vec2 uv = fragCoord / max(iResolution.xy, vec2(1.0));
    vec3 col = 0.5 + 0.5 * cos(iTime + uv.xyx + vec3(0.0, 2.0, 4.0));
    fragColor = vec4(col, 1.0);
}
"""

_VERTEX_SHADER = """
#version 330 core
in vec2 in_vert;
void main() {
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

_FRAGMENT_HEADER = """#version 330 core
uniform vec3      iResolution;
uniform float     iTime;
uniform float     iTimeDelta;
uniform float     iFrameRate;
uniform int       iFrame;
uniform float     iChannelTime[4];
uniform vec3      iChannelResolution[4];
uniform vec4      iMouse;
uniform sampler2D iChannel0;
uniform sampler2D iChannel1;
uniform sampler2D iChannel2;
uniform sampler2D iChannel3;
uniform vec4      iDate;
uniform float     iSampleRate;
#define iGlobalTime iTime
"""

_FRAGMENT_FOOTER_MAINIMAGE = """
out vec4 _texturang_fragColor;
void main() {
    vec4 fragColor = vec4(0.0, 0.0, 0.0, 1.0);
    mainImage(fragColor, gl_FragCoord.xy);
    _texturang_fragColor = fragColor;
}
"""


def _get_mgl_context() -> Tuple[moderngl.Context, moderngl.Buffer]:
    """Returns a process-local standalone ModernGL context and fullscreen quad VBO."""
    global _MGL_CTX, _MGL_CTX_PID, _MGL_QUAD_VBO
    pid = os.getpid()
    if _MGL_CTX is None or _MGL_CTX_PID != pid:
        _MGL_PROGRAM_CACHE.clear()
        _MGL_CTX = moderngl.create_standalone_context()
        _MGL_CTX_PID = pid
        quad_vertices = np.array(
            [
                -1.0, -1.0,
                 1.0, -1.0,
                -1.0,  1.0,
                -1.0,  1.0,
                 1.0, -1.0,
                 1.0,  1.0,
            ],
            dtype=np.float32,
        )
        _MGL_QUAD_VBO = _MGL_CTX.buffer(quad_vertices.tobytes())
    assert _MGL_CTX is not None and _MGL_QUAD_VBO is not None
    return _MGL_CTX, _MGL_QUAD_VBO


def _build_fragment_shader(user_glsl: str) -> str:
    """Wraps a ShaderToy GLSL snippet in a complete OpenGL 330 core fragment shader."""
    cleaned_lines = []
    for line in user_glsl.splitlines():
        if line.lstrip().startswith("#version"):
            continue
        cleaned_lines.append(line)
    body = "\n".join(cleaned_lines)
    if "mainImage" in body:
        return f"{_FRAGMENT_HEADER}\n#line 1\n{body}\n{_FRAGMENT_FOOTER_MAINIMAGE}"
    return f"{_FRAGMENT_HEADER}\n#line 1\n{body}\n"


def _get_compiled_program(ctx: moderngl.Context, frag_src: str) -> moderngl.Program:
    key = (id(ctx), frag_src)
    prog = _MGL_PROGRAM_CACHE.get(key)
    if prog is not None:
        return prog
    if len(_MGL_PROGRAM_CACHE) >= 32:
        oldest_key = next(iter(_MGL_PROGRAM_CACHE))
        old_prog = _MGL_PROGRAM_CACHE.pop(oldest_key, None)
        if old_prog is not None:
            try:
                old_prog.release()
            except Exception:
                pass
    prog = ctx.program(vertex_shader=_VERTEX_SHADER, fragment_shader=frag_src)
    _MGL_PROGRAM_CACHE[key] = prog
    return prog


def _set_uniform_safe(prog: moderngl.Program, name: str, value: Any) -> None:
    if name in prog:
        try:
            prog[name].value = value
        except Exception:
            pass


def resolve_shadertoy_path(params: Dict[str, Any]) -> str:
    """Extracts the configured GLSL file path from node params."""
    for key in ("path", "shader_path", "file_path", "glsl_path", "shader_file", "file"):
        val = params.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _load_shader_source(params: Dict[str, Any]) -> Optional[str]:
    """Loads GLSL source from inline code or a file path in params."""
    for code_key in ("shader_code", "code", "glsl"):
        inline = params.get(code_key)
        if isinstance(inline, str) and inline.strip():
            return inline

    path_str = resolve_shadertoy_path(params)
    if not path_str:
        return _DEFAULT_SHADERTOY_GLSL

    if "mainImage" in path_str and ("\n" in path_str or "{" in path_str):
        return path_str

    if is_asset_url(path_str):
        asset = resolve_asset(path_str, params.get("_assets"))
        if asset is None:
            return None
        content = asset.get_text()
        return content if content.strip() else None

    p = Path(path_str)
    if not p.is_file():
        return None

    try:
        content = p.read_text(encoding="utf-8", errors="replace")
        return content if content.strip() else None
    except Exception:
        return None


def _fallback_output(width: int, height: int) -> Dict[str, np.ndarray]:
    grid = ((np.arange(height)[:, None] // 32) + (np.arange(width)[None, :] // 32)) % 2
    ph = (0.18 + 0.08 * grid).astype(np.float32)
    out = np.stack([ph * 1.1, ph * 0.85, ph * 1.2], axis=-1).astype(np.float32)
    alpha = np.ones((height, width), dtype=np.float32)
    h_arr = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]).astype(np.float32)
    return {"out": out, "alpha": alpha, "height": h_arr}


def eval_shadertoy(
    width: int, height: int, params: Dict[str, Any], inputs: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Evaluates a ShaderToy GLSL shader into a texture using a standalone ModernGL context.
    Forwards the graph's time (`_time`) to the `iTime` uniform.
    """
    width = max(1, int(width))
    height = max(1, int(height))

    shader_src = _load_shader_source(params)
    if shader_src is None:
        return _fallback_output(width, height)

    # Resolve graph time for iTime uniform
    if "_time" in params and params["_time"] is not None:
        raw_time = float(params["_time"])
    elif "iTime" in params and params["iTime"] is not None:
        raw_time = float(params["iTime"])
    elif "time" in params and params["time"] is not None:
        raw_time = float(params["time"])
    else:
        raw_time = 0.0

    speed = float(params.get("speed", 1.0))
    time_offset = float(params.get("time_offset", 0.0))
    i_time = raw_time * speed + time_offset

    fps = max(1.0, float(params.get("_fps", 30.0)))
    flip_y = bool(params.get("flip_y", True))

    fbo = None
    color_tex = None
    vao = None
    channel_textures = []

    try:
        ctx, quad_vbo = _get_mgl_context()
        frag_src = _build_fragment_shader(shader_src)
        prog = _get_compiled_program(ctx, frag_src)

        color_tex = ctx.texture((width, height), 4, dtype="f4")
        fbo = ctx.framebuffer(color_attachments=[color_tex])
        fbo.use()
        ctx.viewport = (0, 0, width, height)
        fbo.clear(0.0, 0.0, 0.0, 1.0)

        # Bind iChannel0..iChannel3
        chan_res = []
        for idx in range(4):
            ch_name = f"iChannel{idx}"
            ch_arr = inputs.get(ch_name)
            if ch_arr is None and ch_name.lower() in inputs:
                ch_arr = inputs.get(ch_name.lower())
            if ch_arr is not None:
                rgb = ensure_color(ch_arr, width, height)
                if flip_y:
                    rgb = rgb[::-1, :, :]
                rgba = np.ones((height, width, 4), dtype=np.float32)
                rgba[:, :, :3] = np.clip(rgb, 0.0, 1.0)
                ctex = ctx.texture((width, height), 4, data=np.ascontiguousarray(rgba).tobytes(), dtype="f4")
                ctex.repeat_x = True
                ctex.repeat_y = True
                ctex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                ctex.use(location=idx)
                channel_textures.append(ctex)
                chan_res.append((float(width), float(height), 1.0))
            else:
                zero_rgba = np.zeros((1, 1, 4), dtype=np.float32)
                ctex = ctx.texture((1, 1), 4, data=zero_rgba.tobytes(), dtype="f4")
                ctex.use(location=idx)
                channel_textures.append(ctex)
                chan_res.append((1.0, 1.0, 1.0))
            _set_uniform_safe(prog, ch_name, idx)

        now = datetime.datetime.now()
        seconds_since_midnight = (
            now.hour * 3600.0 + now.minute * 60.0 + now.second + now.microsecond / 1e6
        )

        _set_uniform_safe(prog, "iResolution", (float(width), float(height), 1.0))
        _set_uniform_safe(prog, "iTime", float(i_time))
        _set_uniform_safe(prog, "iTimeDelta", float(1.0 / fps))
        _set_uniform_safe(prog, "iFrameRate", float(fps))
        _set_uniform_safe(prog, "iFrame", int(round(i_time * fps)))
        _set_uniform_safe(prog, "iMouse", (0.0, 0.0, 0.0, 0.0))
        _set_uniform_safe(prog, "iSampleRate", 44100.0)
        _set_uniform_safe(
            prog,
            "iDate",
            (float(now.year), float(now.month - 1), float(now.day), float(seconds_since_midnight)),
        )
        _set_uniform_safe(prog, "iChannelResolution", chan_res)
        _set_uniform_safe(prog, "iChannelTime", [float(i_time)] * 4)

        vao = ctx.vertex_array(prog, [(quad_vbo, "2f", "in_vert")])
        vao.render(moderngl.TRIANGLES)

        raw_bytes = fbo.read(components=4, dtype="f4")
        rgba_out = np.frombuffer(raw_bytes, dtype=np.float32).reshape((height, width, 4)).copy()
        if flip_y:
            rgba_out = rgba_out[::-1, :, :]

        rgba_out = np.nan_to_num(rgba_out, nan=0.0, posinf=1.0, neginf=0.0)
        out = np.clip(rgba_out[:, :, :3], 0.0, 1.0).astype(np.float32)
        alpha = np.clip(rgba_out[:, :, 3], 0.0, 1.0).astype(np.float32)
        h_arr = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]).astype(
            np.float32
        )
        return {
            "out": out,
            "alpha": alpha,
            "height": h_arr,
        }
    except Exception:
        return _fallback_output(width, height)
    finally:
        if vao is not None:
            try:
                vao.release()
            except Exception:
                pass
        if fbo is not None:
            try:
                fbo.release()
            except Exception:
                pass
        if color_tex is not None:
            try:
                color_tex.release()
            except Exception:
                pass
        for ctex in channel_textures:
            try:
                ctex.release()
            except Exception:
                pass


SPEC: NodeTypeSpec = NodeTypeSpec(
    type_name="ShaderToy",
    category="Generator",
    header_color=(56, 118, 178),
    inputs=(
        PortDef("iChannel0", "iChannel0", "color"),
        PortDef("iChannel1", "iChannel1", "color"),
        PortDef("iChannel2", "iChannel2", "color"),
        PortDef("iChannel3", "iChannel3", "color"),
    ),
    outputs=(
        PortDef("out", "Color", "color"),
        PortDef("alpha", "Alpha", "height"),
        PortDef("height", "Height", "height"),
    ),
    params=(
        ParamDef("path", "GLSL File", "file_path", ""),
        ParamDef("speed", "Speed", "float", 1.0, -4.0, 4.0, 0.05),
        ParamDef("time_offset", "Time Offset", "float", 0.0, -30.0, 30.0, 0.05),
        ParamDef("flip_y", "Flip Y", "bool", True),
    ),
    evaluator=eval_shadertoy,
    edition="basic",
)
