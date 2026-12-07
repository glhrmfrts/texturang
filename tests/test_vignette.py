from __future__ import annotations

import unittest
import numpy as np

from texturang.basic_nodes.vignette import eval_vignette, SPEC as VIGNETTE_SPEC
from texturang.model import Connection, TextureGraph
from texturang.nodes import (
    create_node,
    evaluate_graph,
    get_node_spec,
    load_node_modules,
)


class TestVignetteNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_node_modules(include_paid=False)

    def test_node_registration_and_aliases(self) -> None:
        spec = get_node_spec("Vignette")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.type_name, "Vignette")
        self.assertEqual(spec.category, "Modifier")
        self.assertEqual(spec.header_color, (158, 106, 52))

        # Check aliases
        for alias in ("Vignetting", "VignetteNode"):
            alias_spec = get_node_spec(alias)
            self.assertIsNotNone(alias_spec, f"Alias {alias} not found")
            self.assertEqual(alias_spec.type_name, "Vignette")

    def test_node_ports_and_params(self) -> None:
        spec = VIGNETTE_SPEC
        in_names = [p.name for p in spec.inputs]
        out_names = [p.name for p in spec.outputs]
        param_names = [p.name for p in spec.params]

        self.assertIn("in", in_names)
        self.assertIn("mask", in_names)
        self.assertIn("out", out_names)
        self.assertIn("mask", out_names)

        expected_params = [
            "radius",
            "softness",
            "intensity",
            "shape",
            "color",
            "center_x",
            "center_y",
            "invert",
        ]
        for p in expected_params:
            self.assertIn(p, param_names)

    def test_create_node_with_aliases(self) -> None:
        node = create_node(
            "Vignetting",
            100,
            200,
            size=0.6,
            feather=0.3,
            amount=0.8,
            mode="Circle",
            tint=(255, 128, 0),
            centerX=0.4,
            centerY=0.6,
            inverted=True,
        )
        self.assertEqual(node.node_type, "Vignette")
        self.assertAlmostEqual(node.params["radius"], 0.6)
        self.assertAlmostEqual(node.params["softness"], 0.3)
        self.assertAlmostEqual(node.params["intensity"], 0.8)
        self.assertEqual(node.params["shape"], "Circle")
        self.assertEqual(node.params["color"], (255, 128, 0))
        self.assertAlmostEqual(node.params["center_x"], 0.4)
        self.assertAlmostEqual(node.params["center_y"], 0.6)
        self.assertTrue(node.params["invert"])

    def test_default_standalone_eval(self) -> None:
        res = eval_vignette(64, 64, {}, {})
        out = res["out"]
        mask = res["mask"]

        self.assertEqual(out.shape, (64, 64, 3))
        self.assertEqual(mask.shape, (64, 64))

        # Center should be pristine white (1.0) and mask 1.0
        np.testing.assert_allclose(out[32, 32], [1.0, 1.0, 1.0], atol=1e-3)
        self.assertAlmostEqual(float(mask[32, 32]), 1.0, places=2)

        # Corners should be dark vignette color (0.0) and mask 0.0
        np.testing.assert_allclose(out[0, 0], [0.0, 0.0, 0.0], atol=1e-2)
        self.assertAlmostEqual(float(mask[0, 0]), 0.0, places=2)

    def test_connected_surface_and_custom_color(self) -> None:
        # Base surface is cyan: [0, 1, 1]
        base = np.full((64, 64, 3), [0.0, 1.0, 1.0], dtype=np.float32)
        # Vignette color is red: (255, 0, 0)
        params = {"color": (255, 0, 0), "radius": 0.7, "softness": 0.4}
        res = eval_vignette(64, 64, params, {"in": base})
        out = res["out"]

        # Center preserves base cyan surface
        np.testing.assert_allclose(out[32, 32], [0.0, 1.0, 1.0], atol=1e-2)

        # Outer corners blend into red vignette color
        np.testing.assert_allclose(out[0, 0], [1.0, 0.0, 0.0], atol=1e-2)

    def test_shapes(self) -> None:
        # Compare Circle, Ellipse, Rectangle on rectangular dimensions (64, 128)
        w, h = 64, 128
        p_ellipse = {"shape": "Ellipse", "radius": 0.8, "softness": 0.2}
        p_circle = {"shape": "Circle", "radius": 0.8, "softness": 0.2}
        p_rect = {"shape": "Rectangle", "radius": 0.8, "softness": 0.2}

        res_e = eval_vignette(w, h, p_ellipse, {})
        res_c = eval_vignette(w, h, p_circle, {})
        res_r = eval_vignette(w, h, p_rect, {})

        # Ellipse, Circle, and Rectangle produce distinct spatial masks
        self.assertFalse(np.allclose(res_e["mask"], res_c["mask"]))
        self.assertFalse(np.allclose(res_e["mask"], res_r["mask"]))

    def test_invert_parameter(self) -> None:
        params = {"invert": True, "radius": 0.8, "softness": 0.3}
        res = eval_vignette(64, 64, params, {})
        out = res["out"]
        mask = res["mask"]

        # Inverted: center is vignette color (0, 0, 0), corner is base (1, 1, 1)
        np.testing.assert_allclose(out[32, 32], [0.0, 0.0, 0.0], atol=1e-2)
        self.assertAlmostEqual(float(mask[32, 32]), 0.0, places=2)

        np.testing.assert_allclose(out[0, 0], [1.0, 1.0, 1.0], atol=1e-2)
        self.assertAlmostEqual(float(mask[0, 0]), 1.0, places=2)

    def test_mask_input_modulation(self) -> None:
        # Mask is 0 on the left half, 1 on the right half
        input_mask = np.zeros((64, 64), dtype=np.float32)
        input_mask[:, 32:] = 1.0

        res = eval_vignette(64, 64, {"radius": 0.5, "softness": 0.2}, {"mask": input_mask})
        out = res["out"]

        # Top-left corner (mask=0) should NOT have vignette applied -> remains white 1.0
        np.testing.assert_allclose(out[0, 0], [1.0, 1.0, 1.0], atol=1e-2)
        # Top-right corner (mask=1) should have vignette applied -> darkened
        np.testing.assert_allclose(out[0, 63], [0.0, 0.0, 0.0], atol=1e-2)

    def test_evaluate_graph_integration(self) -> None:
        g = TextureGraph(id="g_vignette", name="VignetteGraph")
        c_node = create_node("ConstantColor", 0, 0, color=(0, 200, 255))
        v_node = create_node("Vignette", 150, 0, radius=0.75, softness=0.3, color=(0, 0, 0))
        o_node = create_node("Output", 300, 0)

        g.nodes = {n.id: n for n in (c_node, v_node, o_node)}
        g.connections = [
            Connection(c_node.id, "out", v_node.id, "in"),
            Connection(v_node.id, "out", o_node.id, "in"),
        ]

        final_bytes, w, h, previews, _ = evaluate_graph(g.to_dict(), preview_size=32)
        self.assertEqual(len(final_bytes), w * h * 3)
        self.assertIn(v_node.id, previews)

        out_arr = np.frombuffer(final_bytes, dtype=np.uint8).reshape((h, w, 3))
        # Center should be bluish: out_arr[h//2, w//2, 2] high
        self.assertGreater(out_arr[h // 2, w // 2, 2], 180)
        # Corner should be darkened vignette: close to 0
        self.assertLess(out_arr[0, 0, 2], 40)


if __name__ == "__main__":
    unittest.main()
