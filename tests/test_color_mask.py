import unittest
import numpy as np

from texturang.model import TextureGraph
from texturang.nodes import NODE_SPECS, create_node, evaluate_graph, get_node_spec
from texturang.nodes_basic import eval_color_mask


class TestColorMaskNode(unittest.TestCase):
    def setUp(self):
        self.w = 16
        self.h = 16
        # 4 distinct quadrants:
        # Top-Left: Pure Red (255, 0, 0)
        # Top-Right: Slightly orange-red (235, 30, 10)
        # Bottom-Left: Pure Green (0, 255, 0)
        # Bottom-Right: Pure Blue (0, 0, 255)
        self.img = np.zeros((self.h, self.w, 3), dtype=np.float32)
        self.img[:8, :8] = (1.0, 0.0, 0.0)
        self.img[:8, 8:] = (235.0 / 255.0, 30.0 / 255.0, 10.0 / 255.0)
        self.img[8:, :8] = (0.0, 1.0, 0.0)
        self.img[8:, 8:] = (0.0, 0.0, 1.0)

    def test_color_mask_registered_and_aliases(self):
        self.assertIn("ColorMask", NODE_SPECS)
        spec = get_node_spec("ColorMask")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.category, "Color")

        for alias in ("ColorKey", "SelectByColor", "ColorSelection", "ChromaKey"):
            self.assertEqual(get_node_spec(alias).type_name, "ColorMask")

        in_names = {p.name for p in spec.inputs}
        out_names = {p.name for p in spec.outputs}
        param_names = {p.name for p in spec.params}
        self.assertEqual(in_names, {"in", "target_color", "threshold"})
        self.assertIn("out", out_names)
        self.assertEqual(param_names, {"target_color", "threshold", "softness", "metric", "invert"})

        # Alias param mapping in create_node
        node = create_node("ColorMask", 0, 0, color=(255, 0, 0), tolerance=0.2, feather=0.05)
        self.assertEqual(node.params["target_color"], (255, 0, 0))
        self.assertAlmostEqual(node.params["threshold"], 0.2)
        self.assertAlmostEqual(node.params["softness"], 0.05)

    def test_exact_and_threshold_selection(self):
        # Threshold 0.0 selects only exact Red (top-left)
        res_exact = eval_color_mask(
            self.w, self.h, {"target_color": (255, 0, 0), "threshold": 0.0}, {"in": self.img}
        )["out"]
        self.assertEqual(res_exact.shape, (self.h, self.w))
        self.assertEqual(res_exact.dtype, np.float32)
        np.testing.assert_allclose(res_exact[:8, :8], 1.0)
        np.testing.assert_allclose(res_exact[:8, 8:], 0.0)
        np.testing.assert_allclose(res_exact[8:, :], 0.0)

        # Threshold 0.15 selects both Pure Red and Orange-Red (~0.085 Euclidean distance), excluding Green and Blue
        res_sim = eval_color_mask(
            self.w, self.h, {"target_color": (255, 0, 0), "threshold": 0.15}, {"in": self.img}
        )["out"]
        np.testing.assert_allclose(res_sim[:8, :8], 1.0)
        np.testing.assert_allclose(res_sim[:8, 8:], 1.0)
        np.testing.assert_allclose(res_sim[8:, :8], 0.0)
        np.testing.assert_allclose(res_sim[8:, 8:], 0.0)

    def test_softness_and_invert(self):
        # Orange-red Euclidean distance from pure red is ~0.085
        # With threshold=0.05 and softness=0.10, pure red -> 1.0, orange-red -> strictly between (0, 1), green/blue -> 0.0
        res_soft = eval_color_mask(
            self.w,
            self.h,
            {"target_color": (255, 0, 0), "threshold": 0.05, "softness": 0.10},
            {"in": self.img},
        )["out"]
        np.testing.assert_allclose(res_soft[:8, :8], 1.0)
        tr_val = float(res_soft[0, 10])
        self.assertGreater(tr_val, 0.05)
        self.assertLess(tr_val, 0.95)
        np.testing.assert_allclose(res_soft[8:, :], 0.0)

        # Invert flips the mask
        res_inv = eval_color_mask(
            self.w,
            self.h,
            {"target_color": (255, 0, 0), "threshold": 0.05, "softness": 0.10, "invert": True},
            {"in": self.img},
        )["out"]
        np.testing.assert_allclose(res_inv, 1.0 - res_soft, atol=1e-6)

    def test_metrics_and_color_formats(self):
        # All metrics should select exact green with threshold=0.0 and exclude other quadrants
        for metric in ("Euclidean", "Max Channel", "Perceptual", "Manhattan"):
            res = eval_color_mask(
                self.w,
                self.h,
                {"target_color": (0, 255, 0), "threshold": 0.0, "metric": metric},
                {"in": self.img},
            )["out"]
            np.testing.assert_allclose(res[8:, :8], 1.0, err_msg=f"Failed metric={metric}")
            np.testing.assert_allclose(res[:8, :], 0.0, err_msg=f"Failed metric={metric}")
            np.testing.assert_allclose(res[8:, 8:], 0.0, err_msg=f"Failed metric={metric}")

        # Float [0, 1] tuple and hex string formats
        res_float = eval_color_mask(
            self.w, self.h, {"target_color": (0.0, 0.0, 1.0), "threshold": 0.0}, {"in": self.img}
        )["out"]
        res_hex = eval_color_mask(
            self.w, self.h, {"target_color": "#0000ff", "threshold": 0.0}, {"in": self.img}
        )["out"]
        np.testing.assert_allclose(res_float[8:, 8:], 1.0)
        np.testing.assert_allclose(res_float[:8, :], 0.0)
        np.testing.assert_allclose(res_hex, res_float)

    def test_input_ports_and_edge_cases(self):
        # Missing input returns zero mask
        res_empty = eval_color_mask(self.w, self.h, {"target_color": (0, 0, 0)}, {})["out"]
        self.assertEqual(res_empty.shape, (self.h, self.w))
        np.testing.assert_allclose(res_empty, 0.0)

        # target_color input port overrides parameter
        blue_tex = np.zeros((self.h, self.w, 3), dtype=np.float32)
        blue_tex[:, :, 2] = 1.0
        res_port = eval_color_mask(
            self.w,
            self.h,
            {"target_color": (255, 0, 0), "threshold": 0.0},
            {"in": self.img, "target_color": blue_tex},
        )["out"]
        np.testing.assert_allclose(res_port[8:, 8:], 1.0)
        np.testing.assert_allclose(res_port[:8, :], 0.0)

        # threshold input port overrides parameter (per-pixel varying threshold)
        thresh_field = np.zeros((self.h, self.w), dtype=np.float32)
        thresh_field[:8, 8:] = 0.2  # Only allow orange-red quadrant to have threshold 0.2
        res_tport = eval_color_mask(
            self.w,
            self.h,
            {"target_color": (255, 0, 0), "threshold": 0.0},
            {"in": self.img, "threshold": thresh_field},
        )["out"]
        np.testing.assert_allclose(res_tport[:8, :8], 1.0)
        np.testing.assert_allclose(res_tport[:8, 8:], 1.0)
        np.testing.assert_allclose(res_tport[8:, :], 0.0)

        # 2D grayscale input
        gray = np.zeros((self.h, self.w), dtype=np.float32)
        gray[:, 8:] = 1.0
        res_gray = eval_color_mask(
            self.w, self.h, {"target_color": (255, 255, 255), "threshold": 0.05}, {"in": gray}
        )["out"]
        np.testing.assert_allclose(res_gray[:, 8:], 1.0)
        np.testing.assert_allclose(res_gray[:, :8], 0.0)

    def test_color_mask_in_graph_without_target_port_collision(self):
        """
        ColorMask evaluates properly in TextureGraph both with parameter target_color
        (ensuring unconnected target_color does not alias to 'in') and with wired target_color.
        """
        # Case 1: Only 'in' connected; target_color comes from param (red) on a blue image -> black output
        g1 = TextureGraph(id="g_cm1", name="ColorMaskParamTest", width=16, height=16)
        n_blue = g1.add_node(create_node("ConstantColor", 0, 0, color=(0, 0, 255)))
        n_mask = g1.add_node(create_node("ColorMask", 200, 0, target_color=(255, 0, 0), threshold=0.1))
        n_out = g1.add_node(create_node("Output", 400, 0))
        g1.connect(n_blue.id, "out", n_mask.id, "in")
        g1.connect(n_mask.id, "out", n_out.id, "in")

        raw1, w1, h1, previews1, _ = evaluate_graph(g1.to_dict())
        self.assertEqual((w1, h1), (16, 16))
        self.assertIn(n_mask.id, previews1)
        arr1 = np.frombuffer(raw1, dtype=np.uint8)
        self.assertEqual(int(arr1.max()), 0)

        # Case 2: SampleColor feeds target_color of ColorMask on a drawn circle -> selects circle
        g2 = TextureGraph(id="g_cm2", name="ColorMaskSampleTest", width=32, height=32)
        n_circle = g2.add_node(
            create_node(
                "DrawCircle",
                0,
                0,
                cx=0.5,
                cy=0.5,
                radius=0.3,
                fill_color=(220, 40, 40),
                outline_width=0,
            )
        )
        n_sample = g2.add_node(create_node("SampleColor", 180, 120, sample_x=0.5, sample_y=0.5))
        n_cm = g2.add_node(create_node("ColorMask", 360, 0, threshold=0.1))
        n_out2 = g2.add_node(create_node("Output", 540, 0))

        g2.connect(n_circle.id, "out", n_cm.id, "in")
        g2.connect(n_circle.id, "out", n_sample.id, "in")
        g2.connect(n_sample.id, "out", n_cm.id, "target_color")
        g2.connect(n_cm.id, "out", n_out2.id, "in")

        raw2, w2, h2, previews2, _ = evaluate_graph(g2.to_dict())
        self.assertEqual((w2, h2), (32, 32))
        self.assertIn(n_cm.id, previews2)
        img2 = np.frombuffer(raw2, dtype=np.uint8).reshape(32, 32, 3)
        # Center pixel inside red circle should be selected (white = 255)
        self.assertEqual(int(img2[16, 16, 0]), 255)
        # Corner pixel outside circle (black background) should not be selected (0)
        self.assertEqual(int(img2[0, 0, 0]), 0)

        # Serialization round-trip
        g2_rt = TextureGraph.from_dict(g2.to_dict())
        raw2_rt, _, _, _, _ = evaluate_graph(g2_rt.to_dict())
        self.assertEqual(raw2_rt, raw2)


if __name__ == "__main__":
    unittest.main()
