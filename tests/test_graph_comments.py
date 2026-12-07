import os
import unittest
import pygame

from texturang.model import GraphComment, Project, TextureGraph
from texturang.ui import COMMENT_COLOR_SWATCHES, TexturangApp


class TestGraphComments(unittest.TestCase):
    def setUp(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()

    def tearDown(self):
        pygame.quit()

    def test_comment_serialization_roundtrip(self):
        """GraphComment serializes and deserializes via TextureGraph.to_dict / from_dict."""
        tex = TextureGraph(id="t1", name="CommentedTex")
        cmt = GraphComment(id="cmt_1", text="Base Height Layer", x=120.5, y=85.0, color=(56, 178, 108))
        tex.add_comment(cmt)

        data = tex.to_dict()
        self.assertIn("comments", data)
        self.assertEqual(len(data["comments"]), 1)
        self.assertEqual(data["comments"][0]["text"], "Base Height Layer")
        self.assertEqual(data["comments"][0]["color"], [56, 178, 108])

        restored = TextureGraph.from_dict(data)
        self.assertIn("cmt_1", restored.comments)
        self.assertEqual(restored.comments["cmt_1"].text, "Base Height Layer")
        self.assertEqual(restored.comments["cmt_1"].x, 120.5)
        self.assertEqual(restored.comments["cmt_1"].y, 85.0)
        self.assertEqual(restored.comments["cmt_1"].color, (56, 178, 108))

    def test_right_click_opens_comment_editor_and_escape_cancels(self):
        """Right-clicking in the Node Graph opens a comment input instead of add_node_menu; Escape cancels."""
        tex = TextureGraph(id="t1", name="Tex1")
        proj = Project(name="CommentProj", textures=[tex])
        app = TexturangApp(proj)

        graph_rect = app.rect_graph_panel
        click_pos = (graph_rect.x + 150, graph_rect.y + 100)

        # Post right-click followed by typing and Escape
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=click_pos))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=3, pos=click_pos))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_h, mod=0, unicode="H"))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_i, mod=0, unicode="i"))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0, unicode=""))

        app.run(max_frames=1)
        self.assertIsNone(app.add_node_menu)
        self.assertIsNone(app.comment_edit)
        self.assertEqual(len(tex.comments), 0)

    def test_right_click_enter_commits_comment(self):
        """Right-clicking, typing text, and pressing Enter commits the comment to the Node Graph."""
        tex = TextureGraph(id="t1", name="Tex1")
        proj = Project(name="CommentProj", textures=[tex])
        app = TexturangApp(proj)

        graph_rect = app.rect_graph_panel
        click_pos = (graph_rect.x + 180, graph_rect.y + 120)
        expected_gx, expected_gy = app.screen_to_graph(*click_pos)

        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=click_pos))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=3, pos=click_pos))
        for ch in "My Note":
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=ord(ch.lower()), mod=0, unicode=ch))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"))

        app.run(max_frames=1)
        self.assertIsNone(app.comment_edit)
        self.assertEqual(len(tex.comments), 1)
        cmt = next(iter(tex.comments.values()))
        self.assertEqual(cmt.text, "My Note")
        self.assertAlmostEqual(cmt.x, expected_gx, places=3)
        self.assertAlmostEqual(cmt.y, expected_gy, places=3)

    def test_left_click_existing_comment_edits_text_and_color(self):
        """Left-clicking an existing comment opens it for editing and allows choosing a new color."""
        tex = TextureGraph(id="t1", name="Tex1")
        cmt = GraphComment(
            id="cmt_existing",
            text="Old Text",
            x=100.0,
            y=60.0,
            color=COMMENT_COLOR_SWATCHES[0],
        )
        tex.add_comment(cmt)
        proj = Project(name="CommentProj", textures=[tex])
        app = TexturangApp(proj)

        crect = app.get_comment_screen_rect(cmt)
        click_pos = crect.center

        # 1. Left-click existing comment to start editing
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=click_pos))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=click_pos))
        app.run(max_frames=1)

        self.assertIsNotNone(app.comment_edit)
        self.assertEqual(app.comment_edit["comment_id"], "cmt_existing")
        self.assertEqual(app.comment_edit["text"], "Old Text")

        # 2. Re-initialize display after app.run() and test color selection + text edit + Enter commit
        pygame.init()
        app2 = TexturangApp(proj)
        app2.start_edit_comment(cmt)
        layout = app2.get_comment_editor_layout()
        self.assertIsNotNone(layout)
        _, _, swatch_rects, _ = layout
        target_swatch_rect, target_color = swatch_rects[2]

        # Click the 3rd color swatch, append '!' to the comment text, and press Enter
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=target_swatch_rect.center))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=target_swatch_rect.center))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_EXCLAIM, mod=0, unicode="!"))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"))

        app2.run(max_frames=1)
        self.assertIsNone(app2.comment_edit)
        self.assertEqual(cmt.text, "Old Text!")
        self.assertEqual(cmt.color, target_color)

    def test_left_padded_drag_bar_moves_comment(self):
        """Dragging the comment's left padded bar moves the comment without opening the text editor."""
        tex = TextureGraph(id="t1", name="Tex1")
        cmt = GraphComment(
            id="cmt_drag",
            text="Draggable Note",
            x=80.0,
            y=50.0,
            color=COMMENT_COLOR_SWATCHES[1],
        )
        tex.add_comment(cmt)
        proj = Project(name="DragProj", textures=[tex])
        app = TexturangApp(proj)

        bar_rect = app.get_comment_drag_bar_rect(cmt)
        crect = app.get_comment_screen_rect(cmt)
        # Verify the drag bar is padded inside the left of the comment frame
        self.assertGreater(bar_rect.left, crect.left)
        self.assertGreater(bar_rect.top, crect.top)
        self.assertLess(bar_rect.bottom, crect.bottom)

        start_pos = bar_rect.center
        end_pos = (start_pos[0] + 60, start_pos[1] + 40)

        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=start_pos))
        pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=end_pos, rel=(60, 40), buttons=(1, 0, 0)))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=end_pos))

        app.run(max_frames=1)
        self.assertIsNone(app.comment_edit)
        self.assertAlmostEqual(cmt.x, 80.0 + 60.0 / app.graph_zoom, places=3)
        self.assertAlmostEqual(cmt.y, 50.0 + 40.0 / app.graph_zoom, places=3)
        self.assertEqual(len(app.undo_stack), 1)
        self.assertEqual(app.undo_stack[-1][1], "Move Comment")


if __name__ == "__main__":
    unittest.main()
