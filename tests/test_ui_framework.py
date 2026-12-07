import os
import unittest
import pygame

from texturang.ui import TexturangApp
from texturang.ui_framework import (
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_RED,
    TEXT_MAIN,
    CachedFont,
    UIFramework,
    draw_bezier,
    draw_checkbox,
    draw_folder_icon,
)


class _DummyApp(UIFramework):
    def __init__(self) -> None:
        self.init_ui_framework(win_w=640, win_h=480, caption="Dummy", headless=True)
        # Use a real off-screen surface so drawing calls cover full dimensions
        self.screen = pygame.Surface((640, 480))


class TestUIFramework(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()

    def tearDown(self) -> None:
        pygame.quit()

    def test_texturang_app_inherits_from_ui_framework(self) -> None:
        self.assertTrue(issubclass(TexturangApp, UIFramework))

    def test_primitives_and_widgets_render(self) -> None:
        ui = _DummyApp()

        # Primitives
        draw_bezier(ui.screen, (10.0, 20.0), (200.0, 120.0), ACCENT_BLUE, width=2)
        ui.draw_bezier((10.0, 20.0), (200.0, 120.0), ACCENT_GREEN, width=3)
        draw_folder_icon(ui.screen, 10, 10, is_open=True)
        ui.draw_folder_icon(30, 10, is_open=False)
        for state in ("checked", "partial", "unchecked"):
            draw_checkbox(ui.screen, pygame.Rect(10, 40, 16, 16), state)
            ui.draw_checkbox(pygame.Rect(30, 40, 16, 16), state)

        # Checkerboard
        cb = ui.create_checkerboard(64, 64, 8)
        self.assertEqual(cb.get_size(), (64, 64))

        # Button & hover detection
        btn_rect = pygame.Rect(20, 80, 100, 26)
        ui.mouse_pos = (0, 0)
        self.assertFalse(ui.draw_button(btn_rect, "Click"))
        ui.mouse_pos = (50, 90)
        self.assertTrue(ui.draw_button(btn_rect, "Click", active=True))

        # Slider, progress bar, text input, scrollbar
        ui.draw_slider(pygame.Rect(20, 120, 180, 14), 0.5)
        ui.draw_progress_bar(pygame.Rect(20, 150, 180, 20), 0.75, fill_color=ACCENT_GREEN)
        ui.draw_text_input(pygame.Rect(20, 180, 120, 22), "42.5", selected_all=True)
        ui.draw_vertical_scrollbar(620, 10, 200, 50, 100, 200, 300)

        # Panel header, popup card, context menu, modal window
        ui.draw_panel_header(pygame.Rect(0, 0, 200, 30), "HEADER")
        ui.draw_popup_card(pygame.Rect(100, 100, 140, 80))

        triggered = []
        closed = []
        ctx_btns = ui.draw_context_menu(
            (120, 120),
            [
                ("Copy", TEXT_MAIN, (48, 56, 78), lambda: triggered.append("copy")),
                ("Delete", ACCENT_RED, (68, 32, 38), lambda: triggered.append("delete")),
            ],
            on_select=lambda: closed.append(True),
        )
        self.assertEqual(len(ctx_btns), 2)
        ctx_btns[0][1]()
        self.assertEqual(triggered, ["copy"])
        self.assertEqual(closed, [True])

        hdr = ui.draw_modal_window(pygame.Rect(80, 60, 480, 360), "TEST MODAL")
        self.assertEqual(hdr.w, 480)

        # Toast
        ui.set_toast("Saved!")
        ui.draw_toast(pygame.Rect(0, 0, 640, 480))
        ui.set_toast_error("Failed!")
        self.assertEqual(ui.status_message[0], "error")

    def test_cached_font_lru_behavior(self) -> None:
        raw = pygame.font.SysFont("segoeui,arial", 12)
        font = CachedFont(raw, maxsize=2)

        # Hit & miss behavior
        s1 = font.render("Hello", True, (255, 255, 255))
        s2 = font.render("Hello", True, (255, 255, 255))
        self.assertIs(s1, s2)
        self.assertEqual(font.cache_info().hits, 1)
        self.assertEqual(font.cache_info().misses, 1)

        # Different color or bgcolor -> cache miss
        s3 = font.render("Hello", True, (200, 200, 200))
        self.assertIsNot(s1, s3)
        self.assertEqual(font.cache_info().misses, 2)

        # Unhashable color types (pygame.Color, list) work and normalize cleanly
        s4 = font.render("World", True, pygame.Color(10, 20, 30, 255))
        s5 = font.render("World", True, [10, 20, 30, 255])
        self.assertIs(s4, s5)

        # maxsize=2 enforces LRU eviction (s1 was evicted when "World" was inserted)
        self.assertEqual(font.cache_info().currsize, 2)
        s1_again = font.render("Hello", True, (255, 255, 255))
        self.assertIsNot(s1, s1_again)

        # Delegated pygame.font.Font methods still work
        w, h = font.size("Hello")
        self.assertGreater(w, 0)
        self.assertGreater(h, 0)
        self.assertGreater(font.get_height(), 0)

        # Framework-level cache info & clear
        ui = _DummyApp()
        ui.draw_button(pygame.Rect(0, 0, 80, 24), "Save")
        ui.draw_button(pygame.Rect(0, 0, 80, 24), "Save")
        info = ui.font_cache_info()
        self.assertGreaterEqual(info["font_sm"].hits, 1)
        ui.clear_font_cache()
        self.assertEqual(ui.font_cache_info()["font_sm"].currsize, 0)


if __name__ == "__main__":
    unittest.main()
