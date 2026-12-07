from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import pygame

from texturang.model import RGB

# ---------------------------------------------------------------------------
# Theme Colors & UI Constants
# ---------------------------------------------------------------------------

BG_DARK: RGB = (18, 20, 26)
BG_PANEL: RGB = (26, 29, 38)
BG_PANEL_HEADER: RGB = (34, 38, 50)
BG_CANVAS: RGB = (22, 24, 32)
BG_NODE: RGB = (38, 42, 56)
BG_NODE_SELECTED: RGB = (48, 54, 72)
BORDER_DARK: RGB = (12, 14, 18)
BORDER_SUBTLE: RGB = (52, 58, 76)
BORDER_HIGHLIGHT: RGB = (96, 165, 250)
TEXT_MAIN: RGB = (232, 236, 245)
TEXT_MUTED: RGB = (148, 156, 178)
TEXT_ACCENT: RGB = (110, 184, 255)
ACCENT_BLUE: RGB = (59, 130, 246)
ACCENT_GREEN: RGB = (46, 184, 114)
ACCENT_AMBER: RGB = (245, 158, 11)
ACCENT_RED: RGB = (220, 68, 74)
FOLDER_GOLD: RGB = (232, 178, 76)

MSG_COLORS: Dict[str, RGB] = {
    "success": ACCENT_GREEN,
    "info": ACCENT_BLUE,
    "warn": ACCENT_AMBER,
    "error": ACCENT_RED,
}

PORT_COLORS: Dict[str, RGB] = {
    "height": (88, 196, 220),
    "color": (232, 168, 76),
    "points": (180, 180, 180),
}

PRESET_SWATCHES: Tuple[RGB, ...] = (
    (18, 20, 32),
    (52, 58, 92),
    (98, 112, 156),
    (176, 188, 224),
    (235, 240, 250),
    (62, 34, 28),
    (128, 78, 62),
    (196, 154, 118),
    (108, 44, 64),
    (184, 62, 92),
    (42, 118, 88),
    (204, 164, 92),
)

COMMENT_COLOR_SWATCHES: Tuple[RGB, ...] = (
    (72, 136, 232),   # Blue
    (56, 178, 108),   # Green
    (224, 162, 52),   # Amber
    (220, 82, 82),    # Coral Red
    (156, 96, 218),   # Purple
    (52, 182, 196),   # Teal
    (216, 96, 158),   # Pink
    (140, 148, 168),  # Slate
)


# ---------------------------------------------------------------------------
# Standalone Vector / Primitive Drawing Helpers
# ---------------------------------------------------------------------------


def draw_bezier(
    surface: pygame.Surface,
    p0: Tuple[float, float],
    p3: Tuple[float, float],
    color: RGB,
    width: int = 3,
) -> None:
    """Draws a horizontal-tangent cubic Bezier curve between p0 and p3."""
    dist = max(40.0, abs(p3[0] - p0[0]) * 0.5)
    p1 = (p0[0] + dist, p0[1])
    p2 = (p3[0] - dist, p3[1])
    steps = 24
    pts: List[Tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        x = (
            u * u * u * p0[0]
            + 3 * u * u * t * p1[0]
            + 3 * u * t * t * p2[0]
            + t * t * t * p3[0]
        )
        y = (
            u * u * u * p0[1]
            + 3 * u * u * t * p1[1]
            + 3 * u * t * t * p2[1]
            + t * t * t * p3[1]
        )
        pts.append((x, y))
    pygame.draw.lines(surface, color, False, pts, width)


def draw_folder_icon(
    surface: pygame.Surface,
    x: int,
    y: int,
    is_open: bool = True,
    color: RGB = FOLDER_GOLD,
) -> None:
    """Draws a crisp 16x13 vector folder icon at (x, y)."""
    # Folder back tab
    pygame.draw.rect(
        surface,
        color,
        (x, y, 7, 3),
        border_top_left_radius=2,
        border_top_right_radius=2,
    )
    # Folder body
    body_col = color if is_open else (int(color[0] * 0.8), int(color[1] * 0.8), int(color[2] * 0.8))
    pygame.draw.rect(surface, body_col, (x, y + 2, 16, 11), border_radius=2)
    if is_open:
        flap_col = (min(255, color[0] + 22), min(255, color[1] + 22), min(255, color[2] + 22))
        pygame.draw.rect(surface, flap_col, (x + 1, y + 5, 14, 7), border_radius=1)


def draw_checkbox(
    surface: pygame.Surface,
    rect: pygame.Rect,
    state: str,  # "checked" | "partial" | "unchecked"
    color: RGB = ACCENT_BLUE,
) -> None:
    """Draws a themed checkbox with checked, partial (indeterminate), or unchecked state."""
    pygame.draw.rect(surface, (14, 18, 26), rect, border_radius=3)
    border_c = color if state in ("checked", "partial") else BORDER_SUBTLE
    pygame.draw.rect(surface, border_c, rect, width=1, border_radius=3)
    if state == "checked":
        inner = rect.inflate(-4, -4)
        pygame.draw.rect(surface, color, inner, border_radius=2)
        cx, cy = rect.x, rect.y
        pts = [
            (cx + 3, cy + rect.h // 2),
            (cx + rect.w // 2 - 1, cy + rect.h - 4),
            (cx + rect.w - 4, cy + 3),
        ]
        pygame.draw.lines(surface, (255, 255, 255), False, pts, 2)
    elif state == "partial":
        dash_rect = pygame.Rect(rect.x + 3, rect.y + rect.h // 2 - 1, rect.w - 6, 3)
        pygame.draw.rect(surface, ACCENT_AMBER, dash_rect, border_radius=1)


# ---------------------------------------------------------------------------
# LRU-Cached Font Wrapper
# ---------------------------------------------------------------------------


def _normalize_color_key(color: Any) -> Any:
    """Converts a Pygame color value into a hashable cache key."""
    if color is None or isinstance(color, (tuple, str, int)):
        return color
    if isinstance(color, pygame.Color):
        return (color.r, color.g, color.b, color.a)
    if isinstance(color, list):
        return tuple(color)
    return color


class CachedFont:
    """
    Drop-in wrapper around ``pygame.font.Font`` that caches ``render()``
    surfaces in a C-backed ``functools.lru_cache``.
    """

    def __init__(self, font: pygame.font.Font, maxsize: int = 512) -> None:
        self._font = font
        self._maxsize = maxsize
        raw_render = font.render

        @lru_cache(maxsize=maxsize)
        def _cached_render(
            text: str,
            antialias: bool,
            color_key: Any,
            bgcolor_key: Any,
        ) -> pygame.Surface:
            if bgcolor_key is None:
                return raw_render(text, antialias, color_key)
            return raw_render(text, antialias, color_key, bgcolor_key)

        self._cached_render = _cached_render

    def render(
        self,
        text: Optional[str],
        antialias: bool,
        color: Any,
        bgcolor: Any = None,
    ) -> pygame.Surface:
        text_key = "" if text is None else text
        color_key = _normalize_color_key(color)
        bgcolor_key = _normalize_color_key(bgcolor)
        return self._cached_render(text_key, bool(antialias), color_key, bgcolor_key)

    def cache_info(self) -> Any:
        return self._cached_render.cache_info()

    def cache_clear(self) -> None:
        self._cached_render.cache_clear()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._font, name)


FontLike = Union[CachedFont, pygame.font.Font]


# ---------------------------------------------------------------------------
# Reusable Pygame UI Framework Base Class
# ---------------------------------------------------------------------------


class UIFramework:
    """Base class providing reusable Pygame window setup, widgets, and drawing helpers."""

    screen: pygame.Surface
    clock: pygame.time.Clock
    win_w: int
    win_h: int
    headless: bool
    font_sm: CachedFont
    font_md: CachedFont
    font_bold: CachedFont
    font_title: CachedFont
    mouse_pos: Tuple[int, int]
    status_message: Tuple[str, str, float]

    def init_ui_framework(
        self,
        win_w: int = 1280,
        win_h: int = 720,
        caption: str = "",
        headless: bool = False,
        font_cache_size: int = 512,
        icon_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Initializes Pygame display, clock, standard fonts, and shared UI state."""
        self.headless = headless
        if self.headless:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        elif sys.platform == "win32":
            try:
                import ctypes

                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                    "corujatsu.texturang"
                )
            except Exception:
                pass

        pygame.init()
        self.win_w = win_w
        self.win_h = win_h

        if self.headless:
            self.screen = pygame.display.set_mode((1, 1), pygame.NOFRAME)
        else:
            if caption:
                pygame.display.set_caption(caption)
            if icon_path:
                icon_file = Path(icon_path)
                if icon_file.is_file():
                    try:
                        pygame.display.set_icon(pygame.image.load(str(icon_file)))
                    except Exception:
                        pass
            self.screen = pygame.display.set_mode(
                (self.win_w, self.win_h), pygame.RESIZABLE | pygame.DOUBLEBUF
            )
        self.clock = pygame.time.Clock()

        # Standard font hierarchy (LRU-cached render surfaces)
        self.font_sm = CachedFont(pygame.font.SysFont("segoeui,arial", 12), maxsize=font_cache_size)
        self.font_md = CachedFont(pygame.font.SysFont("segoeui,arial", 14), maxsize=font_cache_size)
        self.font_bold = CachedFont(
            pygame.font.SysFont("segoeui,arial", 14, bold=True), maxsize=font_cache_size
        )
        self.font_title = CachedFont(
            pygame.font.SysFont("segoeui,arial", 16, bold=True), maxsize=font_cache_size
        )

        self.mouse_pos = (0, 0)
        self.status_message = ("info", "", 0.0)

    def clear_font_cache(self) -> None:
        """Clears cached rendered text surfaces for all framework fonts."""
        for f in (self.font_sm, self.font_md, self.font_bold, self.font_title):
            if isinstance(f, CachedFont):
                f.cache_clear()

    def font_cache_info(self) -> Dict[str, Any]:
        """Returns LRU cache statistics for each framework font."""
        return {
            name: getattr(self, name).cache_info()
            for name in ("font_sm", "font_md", "font_bold", "font_title")
            if isinstance(getattr(self, name, None), CachedFont)
        }

    def _has_blocking_popup_menu(self) -> bool:
        """Override in subclasses to suppress hover states when a popup menu is open."""
        return False

    # -----------------------------------------------------------------------
    # Surface & Utility Helpers
    # -----------------------------------------------------------------------

    def _create_checkerboard(self, w: int, h: int, cell: int) -> pygame.Surface:
        """Creates a dark transparency checkerboard surface."""
        surf = pygame.Surface((w, h))
        c1 = (30, 33, 42)
        c2 = (38, 42, 54)
        for y in range(0, h, cell):
            for x in range(0, w, cell):
                col = c1 if ((x // cell + y // cell) % 2 == 0) else c2
                pygame.draw.rect(surf, col, (x, y, cell, cell))
        return surf

    create_checkerboard = _create_checkerboard

    # -----------------------------------------------------------------------
    # Toast Notifications
    # -----------------------------------------------------------------------

    def set_toast(self, msg: str, duration: float = 4.0) -> None:
        self.status_message = ("info", msg, time.time() + duration)

    def set_toast_error(self, msg: str, duration: float = 4.0) -> None:
        self.status_message = ("error", msg, time.time() + duration)

    def draw_toast(self, container_rect: pygame.Rect) -> None:
        """Draws the active status toast pill centered near the bottom of container_rect."""
        msg_kind, msg, exp = self.status_message
        if time.time() < exp and msg:
            t_surf = self.font_sm.render(msg, True, TEXT_MAIN)
            t_rect = pygame.Rect(
                container_rect.centerx - (t_surf.get_width() + 24) // 2,
                container_rect.bottom - 34,
                t_surf.get_width() + 24,
                24,
            )
            pygame.draw.rect(self.screen, (32, 42, 64), t_rect, border_radius=12)
            pygame.draw.rect(
                self.screen, MSG_COLORS.get(msg_kind, ACCENT_BLUE), t_rect, width=1, border_radius=12
            )
            self.screen.blit(t_surf, (t_rect.x + 12, t_rect.y + 3))

    # -----------------------------------------------------------------------
    # Primitive Drawing Method Wrappers
    # -----------------------------------------------------------------------

    def draw_bezier(
        self,
        p0: Tuple[float, float],
        p3: Tuple[float, float],
        color: RGB,
        width: int = 3,
        surface: Optional[pygame.Surface] = None,
    ) -> None:
        draw_bezier(surface or self.screen, p0, p3, color, width=width)

    def draw_folder_icon(
        self,
        x: int,
        y: int,
        is_open: bool = True,
        color: RGB = FOLDER_GOLD,
        surface: Optional[pygame.Surface] = None,
    ) -> None:
        draw_folder_icon(surface or self.screen, x, y, is_open=is_open, color=color)

    def draw_checkbox(
        self,
        rect: pygame.Rect,
        state: str,
        color: RGB = ACCENT_BLUE,
        surface: Optional[pygame.Surface] = None,
    ) -> None:
        draw_checkbox(surface or self.screen, rect, state, color=color)

    # -----------------------------------------------------------------------
    # Reusable Widgets
    # -----------------------------------------------------------------------

    def draw_button(
        self,
        rect: pygame.Rect,
        label: str,
        active: bool = False,
        accent: Optional[RGB] = None,
        *,
        font: Optional[FontLike] = None,
        border_radius: int = 5,
    ) -> bool:
        """Draws a themed hoverable button with centered text. Returns True if hovered."""
        hovered = rect.collidepoint(self.mouse_pos) and not self._has_blocking_popup_menu()
        if active:
            bg = accent or ACCENT_BLUE
        elif hovered:
            bg = (58, 65, 86)
        else:
            bg = (42, 47, 62)

        pygame.draw.rect(self.screen, bg, rect, border_radius=border_radius)
        border_col = BORDER_HIGHLIGHT if (active or hovered) else BORDER_SUBTLE
        pygame.draw.rect(self.screen, border_col, rect, width=1, border_radius=border_radius)

        f = font or self.font_sm
        txt = f.render(label, True, TEXT_MAIN)
        self.screen.blit(
            txt,
            (
                rect.x + (rect.w - txt.get_width()) // 2,
                rect.y + (rect.h - txt.get_height()) // 2,
            ),
        )
        return hovered

    def draw_slider(
        self,
        bar_rect: pygame.Rect,
        ratio: float,
        *,
        fill_color: RGB = ACCENT_BLUE,
        bg_color: RGB = BG_DARK,
        border_color: RGB = BORDER_SUBTLE,
        knob_color: RGB = TEXT_MAIN,
        knob_radius: int = 6,
        border_radius: int = 7,
    ) -> None:
        """Draws a horizontal slider track with rounded fill bar and circular knob."""
        clamped = max(0.0, min(1.0, ratio))
        pygame.draw.rect(self.screen, bg_color, bar_rect, border_radius=border_radius)
        pygame.draw.rect(self.screen, border_color, bar_rect, width=1, border_radius=border_radius)

        fill_w = int(bar_rect.w * clamped)
        if fill_w > 0:
            fill_rect = pygame.Rect(bar_rect.x, bar_rect.y, fill_w, bar_rect.h)
            pygame.draw.rect(self.screen, fill_color, fill_rect, border_radius=border_radius)

        knob_x = bar_rect.x + fill_w
        pygame.draw.circle(self.screen, knob_color, (knob_x, bar_rect.centery), knob_radius)

    def draw_progress_bar(
        self,
        bar_rect: pygame.Rect,
        ratio: float,
        *,
        fill_color: RGB = ACCENT_BLUE,
        bg_color: RGB = (20, 23, 32),
        border_color: RGB = BORDER_DARK,
        border_radius: int = 6,
    ) -> None:
        """Draws a horizontal progress bar."""
        clamped = max(0.0, min(1.0, ratio))
        pygame.draw.rect(self.screen, bg_color, bar_rect, border_radius=border_radius)
        pygame.draw.rect(self.screen, border_color, bar_rect, width=1, border_radius=border_radius)
        fill_w = int(bar_rect.w * clamped)
        if fill_w > 0:
            fill_rect = pygame.Rect(bar_rect.x, bar_rect.y, fill_w, bar_rect.h)
            pygame.draw.rect(self.screen, fill_color, fill_rect, border_radius=border_radius)

    def draw_text_input(
        self,
        rect: pygame.Rect,
        text: str,
        *,
        caret: bool = True,
        selected_all: bool = False,
        font: Optional[FontLike] = None,
        bg_color: RGB = (14, 18, 24),
        border_color: RGB = ACCENT_BLUE,
        text_color: Optional[RGB] = None,
        select_color: RGB = (38, 79, 120),
        border_radius: int = 4,
        padding_x: int = 5,
        padding_y: int = 2,
    ) -> None:
        """Draws a clipped single-line text input box with optional select-all highlight."""
        f = font or self.font_sm
        pygame.draw.rect(self.screen, bg_color, rect, border_radius=border_radius)
        if selected_all and text:
            sel_w = min(rect.w - 8, f.size(text)[0] + 4)
            sel_rect = pygame.Rect(rect.x + 4, rect.y + 2, sel_w, rect.h - 4)
            pygame.draw.rect(self.screen, select_color, sel_rect, border_radius=2)
        pygame.draw.rect(self.screen, border_color, rect, width=1, border_radius=border_radius)

        disp_text = f"{text}|" if caret else text
        resolved_text_col = text_color or (TEXT_MAIN if selected_all else TEXT_ACCENT)
        t_surf = f.render(disp_text, True, resolved_text_col)
        prev_clip = self.screen.get_clip()
        self.screen.set_clip(rect.inflate(-4, -2))
        self.screen.blit(t_surf, (rect.x + padding_x, rect.y + padding_y))
        self.screen.set_clip(prev_clip)

    def draw_vertical_scrollbar(
        self,
        track_x: int,
        track_y: int,
        track_h: int,
        scroll: int,
        max_scroll: int,
        viewport_h: int,
        content_h: int,
        *,
        track_w: int = 4,
        track_color: RGB = (20, 22, 30),
        thumb_color: RGB = (88, 98, 128),
        min_thumb_h: int = 24,
    ) -> None:
        """Draws a thin vertical scrollbar when content overflows the viewport."""
        if max_scroll <= 0 or viewport_h <= 20 or content_h <= 0:
            return
        sb_track = pygame.Rect(track_x, track_y, track_w, track_h)
        pygame.draw.rect(self.screen, track_color, sb_track, border_radius=2)
        thumb_h = max(min_thumb_h, int(sb_track.h * (viewport_h / float(content_h))))
        scroll_ratio = scroll / float(max_scroll)
        thumb_y = sb_track.y + int((sb_track.h - thumb_h) * scroll_ratio)
        sb_thumb = pygame.Rect(sb_track.x, thumb_y, sb_track.w, thumb_h)
        pygame.draw.rect(self.screen, thumb_color, sb_thumb, border_radius=2)

    # -----------------------------------------------------------------------
    # Containers, Menus & Modals
    # -----------------------------------------------------------------------

    def draw_panel_header(
        self,
        rect: pygame.Rect,
        title: str,
        *,
        font: Optional[FontLike] = None,
        bg_color: RGB = BG_PANEL_HEADER,
        border_color: RGB = BORDER_DARK,
        text_color: RGB = TEXT_MAIN,
        text_offset: Tuple[int, int] = (12, 6),
        draw_bottom_border: bool = True,
        border_top_radius: int = 0,
    ) -> None:
        """Draws a standard panel header bar with title text and optional bottom divider."""
        if border_top_radius > 0:
            pygame.draw.rect(
                self.screen,
                bg_color,
                rect,
                border_top_left_radius=border_top_radius,
                border_top_right_radius=border_top_radius,
            )
        else:
            pygame.draw.rect(self.screen, bg_color, rect)
        if draw_bottom_border:
            pygame.draw.line(
                self.screen,
                border_color,
                (rect.left, rect.bottom - 1),
                (rect.right, rect.bottom - 1),
            )
        if title:
            f = font or self.font_bold
            t_surf = f.render(title, True, text_color)
            self.screen.blit(t_surf, (rect.x + text_offset[0], rect.y + text_offset[1]))

    def draw_popup_card(
        self,
        rect: pygame.Rect,
        *,
        bg_color: RGB = (28, 32, 44),
        border_color: RGB = BORDER_HIGHLIGHT,
        shadow_color: RGB = (8, 10, 14),
        border_radius: int = 6,
    ) -> None:
        """Draws a shadowed popup/dropdown card."""
        pygame.draw.rect(
            self.screen,
            shadow_color,
            rect.inflate(6, 6).move(0, 3),
            border_radius=border_radius + 1,
        )
        pygame.draw.rect(self.screen, bg_color, rect, border_radius=border_radius)
        pygame.draw.rect(self.screen, border_color, rect, width=1, border_radius=border_radius)

    def draw_context_menu(
        self,
        pos: Tuple[int, int],
        items: Sequence[Tuple[str, RGB, RGB, Callable[[], None]]],
        *,
        menu_w: int = 180,
        row_h: int = 28,
        on_select: Optional[Callable[[], None]] = None,
    ) -> List[Tuple[pygame.Rect, Callable[[], None]]]:
        """
        Draws a floating context menu with colored bullet items and hover highlight.
        Each item is (label, text_color, hover_bg_color, action_callback).
        Returns the list of clickable (rect, wrapped_callback) pairs.
        """
        mx, my = pos
        menu_h = 10 + len(items) * row_h
        mrect = pygame.Rect(mx, my, menu_w, menu_h)
        self.draw_popup_card(mrect)

        buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        y = mrect.y + 5
        for label, text_col, hover_bg, action_cb in items:
            irect = pygame.Rect(mrect.x + 5, y, menu_w - 10, row_h - 2)
            if irect.collidepoint(self.mouse_pos):
                pygame.draw.rect(self.screen, hover_bg, irect, border_radius=4)
            pygame.draw.circle(self.screen, text_col, (irect.x + 10, irect.centery), 3)
            lbl_surf = self.font_bold.render(label, True, text_col)
            self.screen.blit(
                lbl_surf,
                (irect.x + 20, irect.y + (irect.h - lbl_surf.get_height()) // 2),
            )

            def _make_cb(cb: Callable[[], None]) -> Callable[[], None]:
                def _wrapped() -> None:
                    if on_select is not None:
                        on_select()
                    cb()

                return _wrapped

            buttons.append((irect, _make_cb(action_cb)))
            y += row_h

        return buttons

    def draw_modal_backdrop(
        self,
        alpha: int = 175,
        color: RGB = (8, 9, 12),
    ) -> None:
        """Draws a full-window translucent dark backdrop behind a modal dialog."""
        overlay = pygame.Surface((self.win_w, self.win_h), pygame.SRCALPHA)
        overlay.fill((color[0], color[1], color[2], alpha))
        self.screen.blit(overlay, (0, 0))

    def draw_modal_window(
        self,
        rect: pygame.Rect,
        title: str = "",
        *,
        header_h: int = 40,
        border_color: RGB = BORDER_HIGHLIGHT,
        border_radius: int = 10,
        backdrop_alpha: int = 175,
        backdrop_color: RGB = (8, 9, 12),
        soft_shadow: bool = True,
        title_offset: Tuple[int, int] = (18, 10),
        header_divider_color: RGB = BORDER_DARK,
    ) -> pygame.Rect:
        """
        Draws a complete modal chrome: dimmed backdrop, drop shadow, panel body,
        rounded header bar, optional title, and border. Returns the header Rect.
        """
        self.draw_modal_backdrop(alpha=backdrop_alpha, color=backdrop_color)

        if soft_shadow:
            sh_surf = pygame.Surface((rect.w + 16, rect.h + 16), pygame.SRCALPHA)
            pygame.draw.rect(sh_surf, (0, 0, 0, 160), sh_surf.get_rect(), border_radius=border_radius + 2)
            self.screen.blit(sh_surf, (rect.x - 8, rect.y - 4))
        else:
            pygame.draw.rect(
                self.screen,
                (6, 7, 10),
                rect.inflate(16, 16).move(0, 6),
                border_radius=border_radius + 2,
            )

        pygame.draw.rect(self.screen, BG_PANEL, rect, border_radius=border_radius)
        hdr_rect = pygame.Rect(rect.x, rect.y, rect.w, header_h)
        self.draw_panel_header(
            hdr_rect,
            title,
            font=self.font_title,
            border_color=header_divider_color,
            text_offset=title_offset,
            border_top_radius=border_radius,
        )
        pygame.draw.rect(self.screen, border_color, rect, width=1, border_radius=border_radius)
        return hdr_rect
