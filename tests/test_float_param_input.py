import os
import unittest
import pygame

from texturang.model import Node, Project, TextureGraph
from texturang.nodes import create_node
from texturang.ui import TexturangApp


class TestFloatParamInput(unittest.TestCase):
    def setUp(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()

    def tearDown(self):
        try:
            if hasattr(self, "app") and self.app.worker.is_alive():
                self.app.worker.shutdown()
        except Exception:
            pass
        pygame.quit()

    def _create_app(self):
        node = create_node("OpenSimplexNoise", 100, 100)
        node.params["scale"] = 0.01
        tex = TextureGraph(id="t1", name="Tex1", nodes={node.id: node}, selected_node_id=node.id)
        proj = Project(name="TestProj", textures=[tex], active_texture_id="t1")
        self.app = TexturangApp(proj)
        self.app.render_right_inspector()
        return self.app, node

    def test_double_click_slider_label_switches_to_text_input(self):
        """Double-clicking the float parameter slider label opens the text input."""
        app, node = self._create_app()

        target = next((item for item in app.ui_float_param_targets if item[1].name == "scale"), None)
        self.assertIsNotNone(target, "Float param targets should contain scale")
        nid, pdef, lbl_rect, val_rect = target

        click_pos = (lbl_rect.centerx, lbl_rect.centery)
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=click_pos, clicks=2))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=click_pos))
        app.run(max_frames=1)

        self.assertIsNotNone(app.text_edit)
        self.assertEqual(app.text_edit[0], "node_param_float")
        self.assertEqual(app.text_edit[1], f"{node.id}:scale")
        self.assertEqual(app.text_edit[2], "0.01")
        self.assertTrue(app.float_param_select_all)
        self.assertIsNotNone(app.active_float_param_input_rect)

    def test_double_click_value_label_switches_to_text_input(self):
        """Double-clicking the float parameter value label opens the text input."""
        app, node = self._create_app()

        target = next((item for item in app.ui_float_param_targets if item[1].name == "scale"), None)
        self.assertIsNotNone(target)
        nid, pdef, lbl_rect, val_rect = target

        click_pos = (val_rect.centerx, val_rect.centery)
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=click_pos, clicks=1))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=click_pos))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=click_pos, clicks=2))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=click_pos))
        app.run(max_frames=1)

        self.assertIsNotNone(app.text_edit)
        self.assertEqual(app.text_edit[0], "node_param_float")
        self.assertEqual(app.text_edit[1], f"{node.id}:scale")
        self.assertEqual(app.text_edit[2], "0.01")

    def test_enter_commits_change_and_updates_node_param(self):
        """Typing a new number and pressing Enter commits the change to the node parameter."""
        app, node = self._create_app()
        self.assertEqual(node.params["scale"], 0.01)

        target = next((item for item in app.ui_float_param_targets if item[1].name == "scale"), None)
        lbl_rect = target[2]
        click_pos = (lbl_rect.centerx, lbl_rect.centery)

        # Open text input with double-click
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=click_pos, clicks=2))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=click_pos))
        # Type '0.05'
        for char in "0.05":
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.key.key_code(char), unicode=char, mod=0))
        # Press Enter
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, unicode="", mod=0))

        app.run(max_frames=1)

        self.assertIsNone(app.text_edit)
        self.assertAlmostEqual(node.params["scale"], 0.05, places=5)
        self.assertTrue(len(app.undo_stack) > 0)
        self.assertEqual(app.undo_stack[-1][1], "Set Noise Scale")

    def test_escape_cancels_edit(self):
        """Pressing Escape cancels the edit and preserves original parameter value."""
        app, node = self._create_app()
        self.assertEqual(node.params["scale"], 0.01)

        target = next((item for item in app.ui_float_param_targets if item[1].name == "scale"), None)
        lbl_rect = target[2]
        click_pos = (lbl_rect.centerx, lbl_rect.centery)

        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=click_pos, clicks=2))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=click_pos))
        for char in "0.08":
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.key.key_code(char), unicode=char, mod=0))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, unicode="", mod=0))

        app.run(max_frames=1)

        self.assertIsNone(app.text_edit)
        self.assertEqual(node.params["scale"], 0.01)

    def test_click_outside_cancels_edit(self):
        """Clicking outside the float input rect cancels the edit without committing."""
        app, node = self._create_app()
        self.assertEqual(node.params["scale"], 0.01)

        target = next((item for item in app.ui_float_param_targets if item[1].name == "scale"), None)
        lbl_rect = target[2]
        click_pos = (lbl_rect.centerx, lbl_rect.centery)

        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=click_pos, clicks=2))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=click_pos))
        for char in "0.07":
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.key.key_code(char), unicode=char, mod=0))
        # Click outside (e.g. at (50, 50))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(50, 50), clicks=1))

        app.run(max_frames=1)

        self.assertIsNone(app.text_edit)
        self.assertEqual(node.params["scale"], 0.01)

    def test_click_inside_input_retains_focus(self):
        """Clicking inside the active text input box does not cancel the edit."""
        app, node = self._create_app()

        target = next((item for item in app.ui_float_param_targets if item[1].name == "scale"), None)
        lbl_rect = target[2]
        click_pos = (lbl_rect.centerx, lbl_rect.centery)

        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=click_pos, clicks=2))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=click_pos))
        # Click inside the input rect which was set by render_right_inspector during the frame
        # We know input rect is around (1330, 139) to (1460, 161)
        inside_pos = (1400, 145)
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=inside_pos, clicks=1))

        app.run(max_frames=1)

        self.assertIsNotNone(app.text_edit)
        self.assertEqual(app.text_edit[0], "node_param_float")
        self.assertFalse(app.float_param_select_all)

    def test_clamping_to_min_max_bounds(self):
        """Values exceeding min_val or max_val are clamped to valid range."""
        app, node = self._create_app()

        # Scale range is min 0.001, max 0.10
        app.text_edit = ("node_param_float", f"{node.id}:scale", "0.999")
        app.commit_text_edit(apply_changes=True)
        self.assertAlmostEqual(node.params["scale"], 0.10, places=5)

        app.text_edit = ("node_param_float", f"{node.id}:scale", "-5.0")
        app.commit_text_edit(apply_changes=True)
        self.assertAlmostEqual(node.params["scale"], 0.001, places=5)

    def test_comma_decimal_separator(self):
        """Typing a number with comma as decimal separator is accepted and parsed."""
        app, node = self._create_app()

        app.text_edit = ("node_param_float", f"{node.id}:scale", "0,035")
        app.commit_text_edit(apply_changes=True)
        self.assertAlmostEqual(node.params["scale"], 0.035, places=5)

    def test_invalid_string_toast_and_no_change(self):
        """Invalid non-numeric input displays a toast and leaves the parameter unchanged."""
        app, node = self._create_app()
        orig_val = node.params["scale"]

        app.text_edit = ("node_param_float", f"{node.id}:scale", "not_a_number")
        app.commit_text_edit(apply_changes=True)
        self.assertEqual(node.params["scale"], orig_val)
        self.assertIsNone(app.text_edit)
        self.assertIn("Invalid number", app.status_message[1] if app.status_message else "")

    def test_undo_redo(self):
        """Committing a float parameter edit can be undone and redone via undo stack."""
        app, node = self._create_app()
        self.assertEqual(node.params["scale"], 0.01)

        app.text_edit = ("node_param_float", f"{node.id}:scale", "0.04")
        app.commit_text_edit(apply_changes=True)
        self.assertAlmostEqual(node.params["scale"], 0.04, places=5)

        app.action_undo()
        restored_node = app.project.active_texture.nodes[node.id]
        self.assertAlmostEqual(restored_node.params["scale"], 0.01, places=5)

        app.action_redo()
        redone_node = app.project.active_texture.nodes[node.id]
        self.assertAlmostEqual(redone_node.params["scale"], 0.04, places=5)

    def test_int_param_double_click_and_commit(self):
        """Int parameters with sliders also support double-click and committing integer values."""
        app, node = self._create_app()
        self.assertEqual(node.params.get("octaves", 1), 1)

        target = next((item for item in app.ui_float_param_targets if item[1].name == "octaves"), None)
        self.assertIsNotNone(target)
        lbl_rect = target[2]
        click_pos = (lbl_rect.centerx, lbl_rect.centery)

        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=click_pos, clicks=2))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=click_pos))
        # Type '5'
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_5, unicode="5", mod=0))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, unicode="", mod=0))

        app.run(max_frames=1)

        self.assertIsNone(app.text_edit)
        self.assertEqual(node.params["octaves"], 5)

    def test_backspace_when_all_selected_clears_text(self):
        """Pressing backspace when text is all-selected clears the text input."""
        app, node = self._create_app()

        target = next((item for item in app.ui_float_param_targets if item[1].name == "scale"), None)
        lbl_rect = target[2]
        click_pos = (lbl_rect.centerx, lbl_rect.centery)

        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=click_pos, clicks=2))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=click_pos))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE, unicode="", mod=0))
        # Now type '0.03'
        for char in "0.03":
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.key.key_code(char), unicode=char, mod=0))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, unicode="", mod=0))

        app.run(max_frames=1)

        self.assertIsNone(app.text_edit)
        self.assertAlmostEqual(node.params["scale"], 0.03, places=5)


if __name__ == "__main__":
    unittest.main()
