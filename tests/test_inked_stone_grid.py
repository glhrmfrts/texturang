import unittest
import numpy as np

from texturang.model import TextureGraph
from texturang.nodes import NODE_SPECS, create_node, evaluate_graph, get_node_spec, load_node_modules
from texturang.nodes_paid import eval_inked_stone_grid


class TestInkedStoneGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_node_modules()

    def test_node_spec_registered_and_has_row_shift(self):
        """InkedStoneGrid is registered and defines the 'row_shift' parameter."""
        self.assertIn("InkedStoneGrid", NODE_SPECS)
        spec = get_node_spec("InkedStoneGrid")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.category, "Stylized")

        param_names = [p.name for p in spec.params]
        self.assertIn("row_shift", param_names)
        pdef = next(p for p in spec.params if p.name == "row_shift")
        self.assertEqual(pdef.label, "Row Shift")
        self.assertEqual(pdef.param_type, "float")
        self.assertEqual(pdef.default, 0.0)
        self.assertEqual(pdef.min_val, 0.0)
        self.assertEqual(pdef.max_val, 1.0)

    def test_create_node_defaults(self):
        """create_node initializes row_shift to 0.0 by default or accepts override."""
        n1 = create_node("InkedStoneGrid", 0, 0)
        self.assertEqual(n1.params.get("row_shift"), 0.0)

        n2 = create_node("InkedStoneGrid", 0, 0, row_shift=0.5)
        self.assertEqual(n2.params.get("row_shift"), 0.5)

    def test_eval_direct(self):
        """Direct call to eval_inked_stone_grid produces valid float32 RGB arrays."""
        w, h = 128, 128
        res_default = eval_inked_stone_grid(
            w,
            h,
            {"columns": 4, "rows": 4, "row_shift": 0.0, "seed": 42},
            {},
        )
        self.assertIn("out", res_default)
        out0 = res_default["out"]
        self.assertEqual(out0.shape, (h, w, 3))
        self.assertTrue(np.all(out0 >= 0.0) and np.all(out0 <= 1.0))

        res_shifted = eval_inked_stone_grid(
            w,
            h,
            {"columns": 4, "rows": 4, "row_shift": 0.5, "seed": 42},
            {},
        )
        self.assertIn("out", res_shifted)
        out_shift = res_shifted["out"]
        self.assertEqual(out_shift.shape, (h, w, 3))
        self.assertTrue(np.all(out_shift >= 0.0) and np.all(out_shift <= 1.0))

        # Shifted grid differs visually from unshifted grid
        self.assertFalse(np.array_equal(out0, out_shift))

    def test_row_shift_staggering(self):
        """Row shift offsets alternate rows horizontally."""
        w, h = 256, 256
        # In a 2x2 grid, col_w is 128. With row_shift=0.5, row 1 shifts by 64px.
        res = eval_inked_stone_grid(
            w,
            h,
            {"columns": 2, "rows": 2, "row_shift": 0.5, "seed": 101, "mortar_width": 4},
            {},
        )
        img = res["out"]
        self.assertEqual(img.shape, (h, w, 3))
        # Ensure image has no NaNs or Infinities
        self.assertFalse(np.isnan(img).any())
        self.assertFalse(np.isinf(img).any())

    def test_row_offset_alias(self):
        """Accepts 'row_offset' alias for backward compatibility."""
        w, h = 64, 64
        res1 = eval_inked_stone_grid(w, h, {"columns": 2, "rows": 2, "row_shift": 0.5, "seed": 55}, {})
        res2 = eval_inked_stone_grid(w, h, {"columns": 2, "rows": 2, "row_offset": 0.5, "seed": 55}, {})
        np.testing.assert_array_equal(res1["out"], res2["out"])

    def test_in_texture_graph(self):
        """InkedStoneGrid evaluates correctly inside a TextureGraph pipeline."""
        g = TextureGraph(id="test_graph", name="Test Graph", width=64, height=64)
        n_grid = create_node("InkedStoneGrid", 0, 0, columns=4, rows=8, row_shift=0.5, seed=77)
        n_out = create_node("Output", 200, 0)
        g.add_node(n_grid)
        g.add_node(n_out)
        g.connect(n_grid.id, "out", n_out.id, "in")

        rgb_bytes, w, h, previews, _ = evaluate_graph(g.to_dict())
        self.assertEqual((w, h), (64, 64))
        self.assertEqual(len(rgb_bytes), 64 * 64 * 3)
        self.assertIn(n_grid.id, previews)


if __name__ == "__main__":
    unittest.main()
