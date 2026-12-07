from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from texturang.model import Project
from texturang.nodes import evaluate_graph, get_node_spec, load_node_modules
from texturang.nodes_paid import (
    build_picture_frame_color_graph,
    build_picture_frame_height_graph,
    build_picture_frame_project,
)


class TestGothicPictureFrame(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_node_modules(include_paid=True)

    def test_node_registered_and_alias_resolved(self) -> None:
        spec = get_node_spec("GothicPictureFrame")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.type_name, "GothicPictureFrame")
        alias_spec = get_node_spec("PictureFrame")
        self.assertIsNotNone(alias_spec)
        self.assertEqual(alias_spec.type_name, "GothicPictureFrame")

    def test_color_and_height_graphs_evaluate_cleanly(self) -> None:
        proj = build_picture_frame_project()
        self.assertEqual(len(proj.textures), 8)
        pal_dicts = [p.to_dict() for p in proj.palettes]

        # Evaluate 128x128 versions of Amber Color and Height graphs
        g_color = build_picture_frame_color_graph(seed=808)
        gd_color = g_color.to_dict()
        gd_color["palettes"] = pal_dicts
        rgb_bytes, w, h, _, _ = evaluate_graph(gd_color, preview_size=32, override_width=128, override_height=128)
        out_color = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3)).astype(np.float32) / 255.0
        self.assertEqual(out_color.shape, (128, 128, 3))
        self.assertTrue(np.isfinite(out_color).all())
        self.assertGreater(float(out_color.std()), 0.08)

        g_height = build_picture_frame_height_graph(seed=808)
        gd_height = g_height.to_dict()
        gd_height["palettes"] = pal_dicts
        h_bytes, hw, hh, _, _ = evaluate_graph(gd_height, preview_size=32, override_width=128, override_height=128)
        out_height = np.frombuffer(h_bytes, dtype=np.uint8).reshape((hh, hw, 3)).astype(np.float32) / 255.0
        self.assertEqual(out_height.shape, (128, 128, 3))
        self.assertTrue(np.isfinite(out_height).all())

        # Verify height map is grayscale (R == G == B) and recessed in the center aperture
        np.testing.assert_allclose(out_height[:, :, 0], out_height[:, :, 1], atol=1e-4)
        np.testing.assert_allclose(out_height[:, :, 1], out_height[:, :, 2], atol=1e-4)
        center_h = float(out_height[60:68, 60:68, 0].mean())
        border_h = float(out_height[4:18, 50:78, 0].mean())
        self.assertLess(center_h, 0.05)
        self.assertGreater(border_h, 0.35)

    def test_all_four_styles_and_project_roundtrip(self) -> None:
        proj = build_picture_frame_project()
        pal_dicts = [p.to_dict() for p in proj.palettes]
        for style in (
            "GothicGildedTimber",
            "CathedralCarvedOak",
            "EldritchReliquary",
            "CryptTarnishedBronze",
        ):
            g = build_picture_frame_color_graph(style=style, seed=101)
            gd = g.to_dict()
            gd["palettes"] = pal_dicts
            rgb_bytes, w, h, _, _ = evaluate_graph(gd, preview_size=32, override_width=96, override_height=96)
            arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3)).astype(np.float32) / 255.0
            self.assertEqual(arr.shape, (96, 96, 3))
            self.assertGreater(float(arr.std()), 0.05)

        with tempfile.TemporaryDirectory() as tmp:
            p_file = Path(tmp) / "PictureFrame1.txproj"
            proj.save_to_file(p_file)
            loaded = Project.load_from_file(p_file)
            self.assertEqual(loaded.name, "PictureFrame1")
            self.assertEqual(len(loaded.textures), 8)


if __name__ == "__main__":
    unittest.main()
