import os
import unittest
from unittest.mock import patch
import pygame

from texturang.model import Project, TextureGraph, Node
from texturang.nodes import NODE_SPECS
from texturang.ui import TexturangApp


class TestRecentNodes(unittest.TestCase):
    def setUp(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()

    def tearDown(self):
        pygame.quit()

    def test_record_recent_node_type(self):
        proj = Project(name="TestProj", textures=[TextureGraph(id="t1", name="Tex1", nodes={})])
        app = TexturangApp(proj)

        app.recent_node_types = []
        app.record_recent_node_type("FBMNoise")
        self.assertEqual(app.recent_node_types, ["FBMNoise"])

        app.record_recent_node_type("ColorRamp")
        self.assertEqual(app.recent_node_types, ["ColorRamp", "FBMNoise"])

        # Re-recording an existing node type moves it to the front
        app.record_recent_node_type("FBMNoise")
        self.assertEqual(app.recent_node_types, ["FBMNoise", "ColorRamp"])

        # Output and invalid node types are ignored
        app.record_recent_node_type("Output")
        app.record_recent_node_type("NonExistentNode")
        self.assertEqual(app.recent_node_types, ["FBMNoise", "ColorRamp"])

    def test_rect_recent_nodes_layout(self):
        proj = Project(name="TestProj", textures=[TextureGraph(id="t1", name="Tex1", nodes={})])
        app = TexturangApp(proj)
        app.win_w = 1200
        app.win_h = 800

        r_recent = app.rect_recent_nodes
        r_graph = app.rect_graph_panel
        r_lib = app.rect_node_library

        # Node library on left
        self.assertEqual(r_lib.left, 0)
        self.assertEqual(r_lib.width, app.left_panel_w)

        # Graph panel in the middle
        self.assertEqual(r_graph.left, app.left_panel_w)
        self.assertEqual(r_graph.right, r_recent.left)

        # Recent nodes on the right
        self.assertEqual(r_recent.right, app.win_w)
        self.assertEqual(r_recent.width, app.recent_nodes_panel_w)

        # Bottoms and heights match
        self.assertEqual(r_lib.bottom, r_graph.bottom)
        self.assertEqual(r_graph.bottom, r_recent.bottom)
        self.assertEqual(r_lib.height, r_recent.height)

    def test_spawn_node_records_to_recent(self):
        proj = Project(name="TestProj", textures=[TextureGraph(id="t1", name="Tex1", nodes={})])
        app = TexturangApp(proj)
        app.recent_node_types = []

        spawned = app.spawn_node_by_type("WorleyNoise")
        self.assertIsNotNone(spawned)
        self.assertIn("WorleyNoise", app.recent_node_types)
        self.assertEqual(app.recent_node_types[0], "WorleyNoise")

    def test_render_recent_nodes_buttons(self):
        proj = Project(name="TestProj", textures=[TextureGraph(id="t1", name="Tex1", nodes={})])
        app = TexturangApp(proj)
        app.recent_node_types = ["FBMNoise", "ColorRamp"]

        buttons = app.render_recent_nodes_panel()
        # Find row buttons (excluding header Clear button)
        row_buttons = [cb for rect, cb in buttons if rect.height > 20]
        self.assertTrue(len(row_buttons) >= 2)

        initial_node_count = len(app.project.active_texture.nodes)
        row_buttons[0]()
        self.assertGreater(len(app.project.active_texture.nodes), initial_node_count)

    def test_clear_button_in_recent_nodes(self):
        proj = Project(name="TestProj", textures=[TextureGraph(id="t1", name="Tex1", nodes={})])
        app = TexturangApp(proj)
        app.recent_node_types = ["FBMNoise", "Levels"]

        buttons = app.render_recent_nodes_panel()
        clear_btn = next((cb for rect, cb in buttons if rect.width == 48 and rect.height == 20), None)
        self.assertIsNotNone(clear_btn)
        clear_btn()
        self.assertEqual(app.recent_node_types, [])


if __name__ == "__main__":
    unittest.main()
