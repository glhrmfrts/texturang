import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pygame
from PIL import Image

from texturang.model import Connection, Project, ProjectRenderJob, TextureGraph
from texturang.nodes import (
    NODE_SPECS,
    create_node,
    evaluate_graph,
    get_node_spec,
    load_node_modules,
)
from texturang.basic_nodes.tileset_output import (
    eval_tileset_output,
    export_tileset_node,
    generate_tsx,
    get_tile_dimensions,
    slice_into_tiles,
)
from texturang.ui import TexturangApp


class TestTilesetOutput(unittest.TestCase):
    def setUp(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()
        load_node_modules()
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()
        pygame.quit()

    def test_node_spec_and_library_presence(self):
        """TilesetOutput is registered in NODE_SPECS under 'Output' category."""
        self.assertIn("TilesetOutput", NODE_SPECS)
        spec = get_node_spec("TilesetOutput")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.category, "Output")
        self.assertEqual(spec.type_name, "TilesetOutput")

        input_names = [p.name for p in spec.inputs]
        self.assertIn("in", input_names)
        self.assertIn("alpha_color", input_names)
        self.assertEqual(len(spec.outputs), 0)

        param_names = [p.name for p in spec.params]
        self.assertIn("tile_width", param_names)
        self.assertIn("tile_height", param_names)
        self.assertIn("output_mode", param_names)
        self.assertIn("enable_alpha", param_names)
        self.assertIn("alpha_color", param_names)
        self.assertIn("threshold", param_names)

        # Check output_mode choices
        mode_param = next(p for p in spec.params if p.name == "output_mode")
        self.assertIn("Multiple Images", mode_param.choices)
        self.assertIn("Tiled .tsx", mode_param.choices)

    def test_top_level_only_constraint(self):
        """TilesetOutput can only be added to top-level graphs, not subgraphs."""
        top_tex = TextureGraph(id="top1", name="TopTexture", width=512, height=512)
        n_tileset = create_node("TilesetOutput", 200, 100)
        # Top-level allows adding TilesetOutput
        top_tex.add_node(n_tileset)
        self.assertEqual(top_tex.get_output_node().node_type, "TilesetOutput")

        # Subgraph disallows adding TilesetOutput
        sub_tex = TextureGraph(id="sub1", name="SubGraph", width=512, height=512, is_subgraph=True)
        sub_in = create_node("SubGraphInput", 50, 100)
        sub_out = create_node("SubGraphOutput", 400, 100)
        sub_tex.add_node(sub_in)
        sub_tex.add_node(sub_out)

        with self.assertRaises(ValueError):
            sub_tex.add_node(create_node("TilesetOutput", 200, 100))

        with self.assertRaises(ValueError):
            sub_tex.add_node(create_node("Output", 200, 100))

    def test_mutual_exclusion_and_rewiring(self):
        """When Output or TilesetOutput is added, the other is automatically removed and connections rewired."""
        g = TextureGraph(id="g1", name="TestTexture", width=512, height=512)
        n_const = create_node("ConstantColor", 50, 50, color=(100, 150, 200))
        n_out = create_node("Output", 400, 50)
        g.add_node(n_const)
        g.add_node(n_out)
        g.connections.append(Connection(n_const.id, "color", n_out.id, "in"))

        self.assertEqual(len([n for n in g.nodes.values() if n.node_type == "Output"]), 1)
        self.assertEqual(len([n for n in g.nodes.values() if n.node_type == "TilesetOutput"]), 0)
        self.assertEqual(g.connections[0].to_node_id, n_out.id)

        # Now add TilesetOutput -> Output must be automatically removed!
        n_tileset = create_node("TilesetOutput", 400, 50)
        g.add_node(n_tileset)

        self.assertEqual(len([n for n in g.nodes.values() if n.node_type == "Output"]), 0)
        self.assertEqual(len([n for n in g.nodes.values() if n.node_type == "TilesetOutput"]), 1)
        self.assertEqual(g.get_output_node().id, n_tileset.id)
        # Connection should have rewired to the new TilesetOutput node
        self.assertEqual(g.connections[0].to_node_id, n_tileset.id)
        self.assertEqual(g.connections[0].to_port, "in")

        # Now add Output back -> TilesetOutput must be automatically removed!
        n_out2 = create_node("Output", 400, 50)
        g.add_node(n_out2)

        self.assertEqual(len([n for n in g.nodes.values() if n.node_type == "Output"]), 1)
        self.assertEqual(len([n for n in g.nodes.values() if n.node_type == "TilesetOutput"]), 0)
        self.assertEqual(g.get_output_node().id, n_out2.id)
        self.assertEqual(g.connections[0].to_node_id, n_out2.id)

    def test_cannot_delete_last_output_node(self):
        """TextureGraph.remove_node prevents deleting the only output node."""
        g = TextureGraph(id="g1", name="TestTexture", width=512, height=512)
        n_tileset = create_node("TilesetOutput", 200, 50)
        g.add_node(n_tileset)
        # Cannot delete the only output node
        self.assertFalse(g.remove_node(n_tileset.id))
        self.assertIn(n_tileset.id, g.nodes)

    def test_default_parameters_nine_slice(self):
        """Default parameters arrange tiles for a nine-slice image (3x3 grid = 9 tiles)."""
        node = create_node("TilesetOutput", 0, 0)
        tw, th, cols, rows = get_tile_dimensions(512, 512, node.params)
        self.assertEqual(cols, 3)
        self.assertEqual(rows, 3)
        self.assertEqual(cols * rows, 9)

        # On other dimensions, default parameters also arrange tiles for nine-slice
        tw_300, th_300, cols_300, rows_300 = get_tile_dimensions(300, 300, node.params)
        self.assertEqual(cols_300, 3)
        self.assertEqual(rows_300, 3)

    def test_custom_tile_dimensions(self):
        """Custom tile width and height parameters divide correctly."""
        node = create_node("TilesetOutput", 0, 0, tile_width=64, tile_height=32)
        tw, th, cols, rows = get_tile_dimensions(512, 256, node.params)
        self.assertEqual(tw, 64)
        self.assertEqual(th, 32)
        self.assertEqual(cols, 512 // 64)  # 8
        self.assertEqual(rows, 256 // 32)  # 8

    def test_alpha_color_setup(self):
        """TilesetOutput supports the exact same AlphaColor setup as regular Output."""
        # Create an input surface that is blue with a green square
        arr = np.zeros((64, 64, 3), dtype=np.float32)
        arr[:, :] = [0.0, 0.0, 1.0]  # Blue
        arr[10:30, 10:30] = [0.0, 1.0, 0.0]  # Green key color

        inputs = {"in": arr}
        params = {
            "enable_alpha": True,
            "alpha_color": (0, 255, 0),
            "threshold": 0.01,
            "tile_width": 21,
            "tile_height": 21,
        }

        res = eval_tileset_output(64, 64, params, inputs)
        out = res["out"]
        self.assertEqual(out.shape, (64, 64, 4))
        # Inside green square: alpha should be 0.0
        self.assertAlmostEqual(float(out[20, 20, 3]), 0.0, places=2)
        # Outside green square: alpha should be 1.0
        self.assertAlmostEqual(float(out[5, 5, 3]), 1.0, places=2)

        # Tile slices should also have alpha
        self.assertIn("tile_0_0", res)
        self.assertEqual(res["tile_0_0"].shape[-1], 4)

    def test_export_multiple_images_appends_tile_x_y(self):
        """When output_mode is Multiple Images, exported files have tile_{X}_{Y} appended."""
        img = Image.new("RGBA", (512, 512), (120, 150, 180, 255))
        base_path = Path(self.temp_dir.name) / "MySprite.png"
        params = {
            "output_mode": "Multiple Images",
            "tile_width": 170,
            "tile_height": 170,
        }

        saved_files = export_tileset_node(img, base_path, params, texture_name="MySprite")
        self.assertEqual(len(saved_files), 9)

        # Verify filename pattern MySprite_tile_{X}_{Y}.png
        for y in range(3):
            for x in range(3):
                expected_name = f"MySprite_tile_{x}_{y}.png"
                expected_path = Path(self.temp_dir.name) / expected_name
                self.assertIn(expected_path, saved_files)
                self.assertTrue(expected_path.exists())
                with Image.open(expected_path) as tile_img:
                    self.assertEqual(tile_img.size, (170, 170))

    def test_export_tiled_tsx(self):
        """When output_mode is Tiled .tsx, outputs image and valid Tiled .tsx XML file."""
        img = Image.new("RGB", (512, 512), (80, 100, 120))
        base_path = Path(self.temp_dir.name) / "WorldTiles.png"
        params = {
            "output_mode": "Tiled .tsx",
            "tile_width": 170,
            "tile_height": 170,
        }

        saved_files = export_tileset_node(img, base_path, params, texture_name="WorldTiles")
        self.assertEqual(len(saved_files), 2)

        img_file = Path(self.temp_dir.name) / "WorldTiles.png"
        tsx_file = Path(self.temp_dir.name) / "WorldTiles.tsx"
        self.assertIn(img_file, saved_files)
        self.assertIn(tsx_file, saved_files)
        self.assertTrue(img_file.exists())
        self.assertTrue(tsx_file.exists())

        # Validate TSX content
        tree = ET.parse(str(tsx_file))
        root = tree.getroot()
        self.assertEqual(root.tag, "tileset")
        self.assertEqual(root.attrib.get("name"), "WorldTiles")
        self.assertEqual(root.attrib.get("tilewidth"), "170")
        self.assertEqual(root.attrib.get("tileheight"), "170")
        self.assertEqual(root.attrib.get("columns"), "3")
        self.assertEqual(root.attrib.get("tilecount"), "9")

        img_elem = root.find("image")
        self.assertIsNotNone(img_elem)
        self.assertEqual(img_elem.attrib.get("source"), "WorldTiles.png")
        self.assertEqual(img_elem.attrib.get("width"), "512")
        self.assertEqual(img_elem.attrib.get("height"), "512")

    def test_ui_node_library_and_switching(self):
        """In UI, both Output and TilesetOutput appear in node library for top-level graphs and swap cleanly."""
        proj = Project(name="TestProj")
        top_tex = TextureGraph(id="top1", name="Albedo", width=512, height=512)
        n_out = create_node("Output", 400, 80)
        top_tex.add_node(n_out)
        proj.textures.append(top_tex)
        proj.active_texture_id = top_tex.id

        with patch("pygame.display.set_mode", return_value=pygame.Surface((1280, 720))):
            app = TexturangApp(project=proj)

            # 1. In top-level graph, check node library groups
            groups = app.get_filtered_node_library_groups()
            output_group = next((items for cat, items in groups if cat == "Output"), None)
            self.assertIsNotNone(output_group)
            output_type_names = [spec.type_name for ntype, spec in output_group]
            self.assertIn("Output", output_type_names)
            self.assertIn("TilesetOutput", output_type_names)

            # 2. Spawning TilesetOutput replaces Output
            new_tileset = app.spawn_node_by_type("TilesetOutput")
            self.assertIsNotNone(new_tileset)
            self.assertEqual(new_tileset.node_type, "TilesetOutput")
            self.assertEqual(top_tex.get_output_node().node_type, "TilesetOutput")
            self.assertEqual(len([n for n in top_tex.nodes.values() if n.node_type == "Output"]), 0)

            # 3. Spawning Output replaces TilesetOutput
            new_output = app.spawn_node_by_type("Output")
            self.assertIsNotNone(new_output)
            self.assertEqual(new_output.node_type, "Output")
            self.assertEqual(top_tex.get_output_node().node_type, "Output")
            self.assertEqual(len([n for n in top_tex.nodes.values() if n.node_type == "TilesetOutput"]), 0)

            # 4. In subgraph, neither Output nor TilesetOutput should be present in library or spawnable
            sub_tex = TextureGraph(id="sub1", name="MySub", width=512, height=512, is_subgraph=True)
            proj.textures.append(sub_tex)
            proj.active_texture_id = sub_tex.id

            sub_groups = app.get_filtered_node_library_groups()
            sub_output_group = next((items for cat, items in sub_groups if cat == "Output"), None)
            self.assertIsNone(sub_output_group)

            self.assertIsNone(app.spawn_node_by_type("TilesetOutput"))
            self.assertIsNone(app.spawn_node_by_type("Output"))

    def test_viewport_preview_grid_when_tileset_selected(self):
        """Center viewport draws preview grid lines when TilesetOutput is selected."""
        proj = Project(name="TestProj")
        top_tex = TextureGraph(id="top1", name="Tilemap", width=512, height=512)
        n_col = create_node("ConstantColor", 50, 50, color=(100, 100, 100))
        n_tileset = create_node("TilesetOutput", 350, 50, tile_width=170, tile_height=170)
        top_tex.add_node(n_col)
        top_tex.add_node(n_tileset)
        top_tex.connections.append(Connection(n_col.id, "color", n_tileset.id, "in"))
        top_tex.selected_node_id = n_tileset.id
        proj.textures.append(top_tex)
        proj.active_texture_id = top_tex.id

        screen_surf = pygame.Surface((1280, 720))
        with patch("pygame.display.set_mode", return_value=screen_surf):
            app = TexturangApp(project=proj)
            # Create a dummy texture surface
            app.texture_surfaces[top_tex.id] = pygame.Surface((512, 512))
            app.texture_surfaces[top_tex.id].fill((50, 50, 50))

            # When TilesetOutput is selected, render_center_viewport draws grid lines
            with patch.object(pygame.draw, "line", wraps=pygame.draw.line) as mock_draw_line:
                buttons = app.render_center_viewport()
                self.assertTrue(mock_draw_line.called)
                # Verify multiple grid lines were drawn (horizontal and vertical dividers)
                self.assertGreaterEqual(mock_draw_line.call_count, 4)

            # When a non-TilesetOutput node is selected, grid lines are not drawn
            top_tex.selected_node_id = n_col.id
            with patch.object(pygame.draw, "line", wraps=pygame.draw.line) as mock_draw_line:
                buttons = app.render_center_viewport()
                # Only potential border lines, no tileset divider lines
                grid_calls = [
                    call for call in mock_draw_line.call_args_list
                    if call[0][1] == (80, 200, 255, 220)
                ]
                self.assertEqual(len(grid_calls), 0)

    def test_headless_render_job_with_tileset_output(self):
        """Headless render jobs properly handle textures that use TilesetOutput."""
        from texturang.headless import render_project_headless

        t = TextureGraph(id="tex_tile", name="DungeonFloor", width=512, height=512)
        n_col = create_node("ConstantColor", 50, 50, color=(140, 120, 100))
        n_tile_out = create_node("TilesetOutput", 350, 50, output_mode="Multiple Images", tile_width=170, tile_height=170)
        t.add_node(n_col)
        t.add_node(n_tile_out)
        t.connections.append(Connection(n_col.id, "color", n_tile_out.id, "in"))

        job = ProjectRenderJob(
            name="Tiles Job",
            texture_ids=["tex_tile"],
            output_format="PNG",
            output_dir=self.temp_dir.name,
        )
        proj = Project(name="GameAssets", textures=[t], render_jobs=[job])

        total_saved = render_project_headless(proj, output_dir=self.temp_dir.name, verbose=False)
        self.assertEqual(total_saved, 9)

        # Check that tiles exist
        target_dir = Path(self.temp_dir.name) / "GameAssets"
        for y in range(3):
            for x in range(3):
                tile_p = target_dir / f"DungeonFloor_tile_{x}_{y}.png"
                self.assertTrue(tile_p.exists(), f"Missing tile {tile_p}")


if __name__ == "__main__":
    unittest.main()
