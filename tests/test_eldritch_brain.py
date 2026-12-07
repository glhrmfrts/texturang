import unittest
import numpy as np

from texturang.model import Project, TextureGraph
from texturang.nodes import NODE_SPECS, evaluate_graph, get_node_spec
from texturang.nodes_paid import (
    build_ui_brain_graph,
    build_ui_brain_pure_graph,
    build_ui_brain_project,
    eval_eldritch_brain,
)


class TestEldritchBrain(unittest.TestCase):
    def test_node_spec_registered(self):
        """EldritchBrain is registered in NODE_SPECS with correct category and ports."""
        self.assertIn("EldritchBrain", NODE_SPECS)
        spec = get_node_spec("EldritchBrain")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.category, "Stylized")
        input_names = [p.name for p in spec.inputs]
        self.assertIn("bg", input_names)
        self.assertIn("flesh_base", input_names)
        self.assertIn("eldritch_glow", input_names)
        self.assertIn("ink", input_names)
        output_names = [p.name for p in spec.outputs]
        self.assertIn("out", output_names)
        self.assertIn("mask", output_names)

    def test_eval_all_styles(self):
        """All 4 styles of EldritchBrain evaluate to valid RGB images and masks."""
        styles = ["OccultEyeBrain", "PsionicCoreBrain", "SynapticTentaclesBrain", "VisceralBrain"]
        for style in styles:
            res = eval_eldritch_brain(
                128,
                128,
                {
                    "style": style,
                    "show_frame": True,
                    "brain_scale": 0.78,
                    "vein_density": 4,
                    "chipped_bevels": True,
                    "cross_hatching": True,
                    "wet_sheen": 0.55,
                    "seed": 606,
                },
                {},
            )
            self.assertEqual(res["out"].shape, (128, 128, 3))
            self.assertEqual(res["mask"].shape, (128, 128))
            self.assertGreater(float(res["out"].mean()), 0.05)
            self.assertGreater(float(res["mask"].mean()), 0.05)

    def test_unframed_pure_eval(self):
        """Unframed EldritchBrain (show_frame=False) evaluates successfully."""
        res = eval_eldritch_brain(
            128,
            128,
            {
                "style": "PsionicCoreBrain",
                "show_frame": False,
                "brain_scale": 0.86,
                "seed": 616,
            },
            {},
        )
        self.assertEqual(res["out"].shape, (128, 128, 3))
        self.assertEqual(res["mask"].shape, (128, 128))

    def test_build_ui_brain_graph_evaluates(self):
        """Graph built by build_ui_brain_graph evaluates properly end-to-end."""
        g = build_ui_brain_graph(
            palette_id="pal_palette_amber",
            tex_id="test_ui_brain",
            name="TestUIBrain",
            folder="dungeon/amber",
            style="OccultEyeBrain",
            seed=606,
        )
        # Scale to 64x64 for rapid test evaluation
        g.width = 64
        g.height = 64
        rgb_bytes, w, h, previews, _ = evaluate_graph(g.to_dict())
        self.assertEqual((w, h), (64, 64))
        self.assertEqual(len(rgb_bytes), 64 * 64 * 3)
        self.assertGreater(len(previews), 0)

    def test_build_ui_brain_project_structure(self):
        """build_ui_brain_project constructs a Project with 8 textures across 4 dungeon themes."""
        proj = build_ui_brain_project()
        self.assertEqual(proj.name, "UI_Brain Project")
        self.assertEqual(len(proj.textures), 8)
        expected_folders = {"dungeon/amber", "dungeon/neutral", "dungeon/magic", "dungeon/snow"}
        actual_folders = {t.folder for t in proj.textures}
        self.assertTrue(expected_folders.issubset(actual_folders))

        # Check serialization round-trip
        proj_dict = proj.to_dict()
        loaded = Project.from_dict(proj_dict)
        self.assertEqual(loaded.name, proj.name)
        self.assertEqual(len(loaded.textures), 8)


if __name__ == "__main__":
    unittest.main()
