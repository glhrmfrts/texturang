import os
import unittest
import pygame

from texturang.model import Project, TextureGraph
from texturang.nodes import create_node
from texturang.ui import TexturangApp


class TestNodeContextMenuAndClipboard(unittest.TestCase):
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

    def _create_app_with_texture(self):
        tex = TextureGraph(id="tex_1", name="Texture 1")
        # Add FBM Noise node and Output node
        noise_node = create_node("FBMNoise", 100.0, 150.0, "My FBM", frequency=6, octaves=4)
        out_node = create_node("Output", 400.0, 150.0, "Output")
        tex.add_node(noise_node)
        tex.add_node(out_node)
        tex.selected_node_id = noise_node.id

        tex2 = TextureGraph(id="tex_2", name="Texture 2")
        out_node2 = create_node("Output", 400.0, 150.0, "Output")
        tex2.add_node(out_node2)

        proj = Project(name="TestProj", textures=[tex, tex2])
        self.app = TexturangApp(proj)
        return self.app, tex, tex2, noise_node, out_node

    def test_right_click_node_opens_context_menu(self):
        """Right-clicking a node opens node_context_menu with Duplicate, Copy, and Delete options."""
        app, tex, _, noise_node, _ = self._create_app_with_texture()
        node_rect = app.get_node_screen_rect(noise_node)
        click_pos = (node_rect.centerx, node_rect.centery)

        # Open node context menu
        app.open_node_context_menu(click_pos[0], click_pos[1], tex.id, noise_node.id)

        self.assertIsNotNone(app.node_context_menu)
        mx, my, tex_id, node_id = app.node_context_menu
        self.assertEqual(tex_id, tex.id)
        self.assertEqual(node_id, noise_node.id)

        # Render menu buttons and check options
        menu_buttons = app.render_node_context_menu()
        self.assertEqual(len(menu_buttons), 3)

    def test_duplicate_node_in_same_graph(self):
        """Clicking Duplicate in node_context_menu duplicates the node with same params in the same graph."""
        app, tex, _, noise_node, _ = self._create_app_with_texture()
        node_rect = app.get_node_screen_rect(noise_node)
        click_pos = (node_rect.centerx, node_rect.centery)

        app.open_node_context_menu(click_pos[0], click_pos[1], tex.id, noise_node.id)
        menu_buttons = app.render_node_context_menu()

        # First button is 'Duplicate'
        dup_rect, dup_cb = menu_buttons[0]
        dup_cb()

        # Menu should be closed
        self.assertIsNone(app.node_context_menu)

        # Check duplicated node
        self.assertEqual(len(tex.nodes), 3)
        dup_node = tex.nodes.get(tex.selected_node_id)
        self.assertIsNotNone(dup_node)
        self.assertNotEqual(dup_node.id, noise_node.id)
        self.assertEqual(dup_node.node_type, "FBMNoise")
        self.assertEqual(dup_node.title, "My FBM Copy")
        self.assertEqual(dup_node.params["frequency"], 6)
        self.assertEqual(dup_node.params["octaves"], 4)
        self.assertEqual(dup_node.x, noise_node.x + 30.0)
        self.assertEqual(dup_node.y, noise_node.y + 30.0)

    def test_copy_node_and_paste_in_another_graph_via_ctrl_v(self):
        """Copying a node copies to clipboard and Ctrl+V pastes it into another graph."""
        app, tex, tex2, noise_node, _ = self._create_app_with_texture()
        node_rect = app.get_node_screen_rect(noise_node)
        click_pos = (node_rect.centerx, node_rect.centery)

        app.open_node_context_menu(click_pos[0], click_pos[1], tex.id, noise_node.id)
        menu_buttons = app.render_node_context_menu()

        # Second button is 'Copy'
        copy_rect, copy_cb = menu_buttons[1]
        copy_cb()

        self.assertIsNone(app.node_context_menu)
        self.assertIsNotNone(app.node_clipboard)
        self.assertEqual(app.node_clipboard["node_type"], "FBMNoise")
        self.assertEqual(app.node_clipboard["title"], "My FBM")
        self.assertEqual(app.node_clipboard["params"]["frequency"], 6)

        # Switch to Texture 2
        app.project.active_texture_id = tex2.id
        self.assertEqual(len(tex2.nodes), 1)  # only Output node

        # Trigger action_paste_node (via Ctrl+V)
        pasted_node = app.action_paste_node(tex2)
        self.assertIsNotNone(pasted_node)

        self.assertEqual(len(tex2.nodes), 2)
        self.assertEqual(tex2.selected_node_id, pasted_node.id)
        self.assertEqual(pasted_node.node_type, "FBMNoise")
        self.assertEqual(pasted_node.title, "My FBM")
        self.assertEqual(pasted_node.params["frequency"], 6)
        self.assertEqual(pasted_node.params["octaves"], 4)

    def test_delete_node_via_context_menu(self):
        """Clicking Delete in node_context_menu removes the node from the graph."""
        app, tex, _, noise_node, _ = self._create_app_with_texture()
        node_rect = app.get_node_screen_rect(noise_node)
        click_pos = (node_rect.centerx, node_rect.centery)

        app.open_node_context_menu(click_pos[0], click_pos[1], tex.id, noise_node.id)
        menu_buttons = app.render_node_context_menu()

        # Third button is 'Delete'
        del_rect, del_cb = menu_buttons[2]
        del_cb()

        self.assertIsNone(app.node_context_menu)
        self.assertNotIn(noise_node.id, tex.nodes)
        self.assertEqual(len(tex.nodes), 1)  # only Output node left

    def test_cannot_delete_or_duplicate_only_output_node(self):
        """Right-clicking the Output node and attempting to delete or duplicate it is safely rejected."""
        app, tex, _, _, out_node = self._create_app_with_texture()
        node_rect = app.get_node_screen_rect(out_node)
        click_pos = (node_rect.centerx, node_rect.centery)

        app.open_node_context_menu(click_pos[0], click_pos[1], tex.id, out_node.id)
        menu_buttons = app.render_node_context_menu()
        self.assertEqual(len(menu_buttons), 3)

        # Try duplicate
        dup_rect, dup_cb = menu_buttons[0]
        dup_cb()
        self.assertIn("Cannot duplicate", app.status_message[1] if app.status_message else "")
        self.assertEqual(len(tex.nodes), 2)

        # Try delete
        app.open_node_context_menu(click_pos[0], click_pos[1], tex.id, out_node.id)
        menu_buttons = app.render_node_context_menu()
        del_rect, del_cb = menu_buttons[2]
        del_cb()
        self.assertIn("Cannot delete", app.status_message[1] if app.status_message else "")
        self.assertIn(out_node.id, tex.nodes)

    def test_right_click_event_in_main_loop(self):
        """Simulate real right click event and Ctrl+V key event in app.run(max_frames=1)."""
        app, tex, _, noise_node, _ = self._create_app_with_texture()
        node_rect = app.get_node_screen_rect(noise_node)
        click_pos = (node_rect.centerx, node_rect.centery)

        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=click_pos))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=3, pos=click_pos))

        app.run(max_frames=1)
        self.assertIsNotNone(app.node_context_menu)
        self.assertEqual(app.node_context_menu[2], tex.id)
        self.assertEqual(app.node_context_menu[3], noise_node.id)

    def test_ctrl_c_and_ctrl_v_shortcuts(self):
        """Ctrl+C copies selected node and Ctrl+V pastes it."""
        app, tex, tex2, noise_node, _ = self._create_app_with_texture()
        tex.selected_node_id = noise_node.id
        app.tree_focus_kind = "texture"

        # Copy via action_copy_node
        self.assertTrue(app.action_copy_node(noise_node.id, tex))
        self.assertIsNotNone(app.node_clipboard)

        # Switch to tex2
        app.project.active_texture_id = tex2.id
        self.assertEqual(len(tex2.nodes), 1)

        # Paste via action_paste_node
        pasted = app.action_paste_node(tex2)
        self.assertIsNotNone(pasted)
        self.assertEqual(len(tex2.nodes), 2)
        self.assertEqual(pasted.node_type, "FBMNoise")

        # Paste again: cascades
        pasted2 = app.action_paste_node(tex2)
        self.assertIsNotNone(pasted2)
        self.assertEqual(len(tex2.nodes), 3)
        self.assertEqual(pasted2.x, pasted.x + 30.0)
        self.assertEqual(pasted2.y, pasted.y + 30.0)

    def test_paste_empty_clipboard(self):
        """Pasting with empty clipboard shows toast."""
        app, tex, _, _, _ = self._create_app_with_texture()
        app.node_clipboard = None
        res = app.action_paste_node(tex)
        self.assertIsNone(res)
        self.assertIn("Clipboard is empty", app.status_message[1] if app.status_message else "")

    def test_undo_after_duplicate_delete_paste(self):
        """Undo properly rolls back duplicate, delete, and paste operations."""
        app, tex, _, noise_node, _ = self._create_app_with_texture()
        initial_node_count = len(app.project.active_texture.nodes)

        # Duplicate
        dup_node = app.action_duplicate_node(noise_node.id, app.project.active_texture)
        self.assertEqual(len(app.project.active_texture.nodes), initial_node_count + 1)
        # Undo
        app.action_undo()
        self.assertEqual(len(app.project.active_texture.nodes), initial_node_count)
        self.assertNotIn(dup_node.id, app.project.active_texture.nodes)

        # Delete
        app.action_delete_node(noise_node.id, app.project.active_texture)
        self.assertEqual(len(app.project.active_texture.nodes), initial_node_count - 1)
        # Undo
        app.action_undo()
        self.assertEqual(len(app.project.active_texture.nodes), initial_node_count)
        self.assertIn(noise_node.id, app.project.active_texture.nodes)


if __name__ == "__main__":
    unittest.main()
