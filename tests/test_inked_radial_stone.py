import unittest
import numpy as np

from texturang.model import TextureGraph
from texturang.nodes import NODE_SPECS, create_node, evaluate_graph, get_node_spec, load_node_modules
from texturang.nodes_paid import eval_inked_radial_stone


class TestInkedRadialStone(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_node_modules()

    def test_node_spec_registered_and_params(self):
        """InkedRadialStone is registered with all expected zoom/tile and radial parameters."""
        self.assertIn("InkedRadialStone", NODE_SPECS)
        spec = get_node_spec("InkedRadialStone")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.category, "Stylized")

        input_names = [p.name for p in spec.inputs]
        self.assertEqual(
            input_names,
            ["bg", "stone_base", "stone_light", "stone_shadow", "ink", "ink_soft"],
        )

        param_names = [p.name for p in spec.params]
        for expected in (
            "rings",
            "base_segments",
            "center_radius",
            "ring_shift",
            "zoom",
            "tile_x",
            "tile_y",
            "mortar_width",
            "tone_min",
            "tone_max",
            "chip_corners",
            "seed",
        ):
            self.assertIn(expected, param_names)

    def test_create_node_defaults_and_overrides(self):
        """create_node initializes defaults and accepts zoom/tile overrides."""
        n1 = create_node("InkedRadialStone", 0, 0)
        self.assertEqual(n1.params.get("zoom"), 1.0)
        self.assertEqual(n1.params.get("tile_x"), 0.0)
        self.assertEqual(n1.params.get("tile_y"), 0.0)

        n2 = create_node("InkedRadialStone", 0, 0, zoom=2.0, tile_x=-0.5, tile_y=0.5)
        self.assertEqual(n2.params.get("zoom"), 2.0)
        self.assertEqual(n2.params.get("tile_x"), -0.5)
        self.assertEqual(n2.params.get("tile_y"), 0.5)

    def test_eval_direct_and_determinism(self):
        """Direct evaluation returns valid float32 RGB arrays and is deterministic."""
        w, h = 128, 128
        params = {"rings": 4, "base_segments": 8, "zoom": 1.0, "seed": 305}
        res1 = eval_inked_radial_stone(w, h, params, {})
        res2 = eval_inked_radial_stone(w, h, params, {})

        self.assertIn("out", res1)
        out1 = res1["out"]
        self.assertEqual(out1.shape, (h, w, 3))
        self.assertTrue(np.all(out1 >= 0.0) and np.all(out1 <= 1.0))
        self.assertFalse(np.isnan(out1).any())
        np.testing.assert_array_equal(out1, res2["out"])

        # Zooming in produces a visually different image
        res_zoomed = eval_inked_radial_stone(w, h, {**params, "zoom": 2.0}, {})
        self.assertFalse(np.array_equal(out1, res_zoomed["out"]))

    def test_multitile_seam_continuity(self):
        """Adjacent zoomed tiles align seamlessly across shared vertical and horizontal borders."""
        w, h = 256, 256
        base = {
            "rings": 4,
            "base_segments": 8,
            "center_radius": 0.14,
            "ring_shift": 0.5,
            "zoom": 2.0,
            "mortar_width": 4,
            "seed": 305,
        }
        tl = eval_inked_radial_stone(w, h, {**base, "tile_x": -0.5, "tile_y": -0.5}, {})["out"]
        tr = eval_inked_radial_stone(w, h, {**base, "tile_x": 0.5, "tile_y": -0.5}, {})["out"]
        bl = eval_inked_radial_stone(w, h, {**base, "tile_x": -0.5, "tile_y": 0.5}, {})["out"]

        # Rightmost column of top-left tile vs leftmost column of top-right tile
        vert_diff = float(np.mean(np.abs(tl[:, -1, :] - tr[:, 0, :])))
        # Bottom row of top-left tile vs top row of bottom-left tile
        horiz_diff = float(np.mean(np.abs(tl[-1, :, :] - bl[0, :, :])))

        self.assertLess(vert_diff, 0.05, f"Vertical multi-tile seam mismatch too high: {vert_diff}")
        self.assertLess(horiz_diff, 0.05, f"Horizontal multi-tile seam mismatch too high: {horiz_diff}")

    def test_in_texture_graph(self):
        """InkedRadialStone evaluates cleanly inside a TextureGraph pipeline."""
        g = TextureGraph(id="test_radial_graph", name="Test Radial", width=128, height=128)
        n_rad = create_node("InkedRadialStone", 0, 0, rings=4, zoom=2.0, tile_x=0.5, tile_y=-0.5, seed=77)
        n_out = create_node("Output", 240, 0)
        g.add_node(n_rad)
        g.add_node(n_out)
        g.connect(n_rad.id, "out", n_out.id, "in")

        rgb_bytes, w, h, previews, _ = evaluate_graph(g.to_dict())
        self.assertEqual((w, h), (128, 128))
        self.assertEqual(len(rgb_bytes), 128 * 128 * 3)
        self.assertIn(n_rad.id, previews)


if __name__ == "__main__":
    unittest.main()
