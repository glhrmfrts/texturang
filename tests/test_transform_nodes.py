import unittest
import numpy as np

from texturang.model import TextureGraph
from texturang.nodes import NODE_SPECS, create_node, evaluate_graph, get_node_spec
from texturang.nodes_basic import eval_transform_flip, eval_transform_rotate, eval_transform_scale


class TestTransformNodes(unittest.TestCase):
    def setUp(self):
        self.w = 16
        self.h = 16
        # Create an asymmetric test image where each quadrant has a distinct value
        self.img = np.zeros((self.h, self.w, 3), dtype=np.float32)
        # Top-Left: Red (1, 0, 0)
        self.img[:8, :8, 0] = 1.0
        # Top-Right: Green (0, 1, 0)
        self.img[:8, 8:, 1] = 1.0
        # Bottom-Left: Blue (0, 0, 1)
        self.img[8:, :8, 2] = 1.0
        # Bottom-Right: White (1, 1, 1)
        self.img[8:, 8:, :] = 1.0

    def test_transform_nodes_registered(self):
        """TransformFlip, TransformRotate, and TransformScale are registered in NODE_SPECS under Modifier."""
        for name in ("TransformFlip", "TransformRotate", "TransformScale"):
            self.assertIn(name, NODE_SPECS)
            spec = get_node_spec(name)
            self.assertIsNotNone(spec)
            self.assertEqual(spec.category, "Modifier")

        self.assertEqual(get_node_spec("Scale").type_name, "TransformScale")
        self.assertEqual(get_node_spec("Zoom").type_name, "TransformScale")

        flip_spec = get_node_spec("TransformFlip")
        flip_params = {p.name: p for p in flip_spec.params}
        self.assertIn("flip_x", flip_params)
        self.assertIn("flip_y", flip_params)

        rot_spec = get_node_spec("TransformRotate")
        rot_inputs = {p.name: p for p in rot_spec.inputs}
        rot_params = {p.name: p for p in rot_spec.params}
        self.assertIn("in", rot_inputs)
        self.assertIn("angle", rot_inputs)
        self.assertIn("angle", rot_params)

        scale_spec = get_node_spec("TransformScale")
        scale_inputs = {p.name: p for p in scale_spec.inputs}
        scale_params = {p.name: p for p in scale_spec.params}
        self.assertIn("in", scale_inputs)
        self.assertIn("scale", scale_inputs)
        for pname in ("scale", "scale_x", "scale_y", "center_x", "center_y", "edge_mode", "interpolation"):
            self.assertIn(pname, scale_params)

    def test_transform_flip_x_and_y(self):
        """TransformFlip flips horizontally (X), vertically (Y), and both."""
        # No flip
        res_none = eval_transform_flip(self.w, self.h, {"flip_x": False, "flip_y": False}, {"in": self.img})["out"]
        np.testing.assert_allclose(res_none, self.img)

        # Flip X: Top-Left receives Top-Right (Green)
        res_x = eval_transform_flip(self.w, self.h, {"flip_x": True, "flip_y": False}, {"in": self.img})["out"]
        np.testing.assert_allclose(res_x[:8, :8], self.img[:8, 8:])
        np.testing.assert_allclose(res_x[:8, 8:], self.img[:8, :8])

        # Flip Y: Top-Left receives Bottom-Left (Blue)
        res_y = eval_transform_flip(self.w, self.h, {"flip_x": False, "flip_y": True}, {"in": self.img})["out"]
        np.testing.assert_allclose(res_y[:8, :8], self.img[8:, :8])
        np.testing.assert_allclose(res_y[8:, :8], self.img[:8, :8])

        # Flip X and Y: Top-Left receives Bottom-Right (White)
        res_xy = eval_transform_flip(self.w, self.h, {"flip_x": True, "flip_y": True}, {"in": self.img})["out"]
        np.testing.assert_allclose(res_xy[:8, :8], self.img[8:, 8:])

    def test_transform_rotate_param_and_input(self):
        """TransformRotate rotates by parameter angle and by angle input port."""
        # 0 deg
        res_0 = eval_transform_rotate(self.w, self.h, {"angle": 0.0}, {"in": self.img})["out"]
        np.testing.assert_allclose(res_0, self.img)

        # 90 deg clockwise via param: Top-Left (Red) moves to Top-Right; Bottom-Left (Blue) moves to Top-Left
        res_90_param = eval_transform_rotate(self.w, self.h, {"angle": 90.0}, {"in": self.img})["out"]
        np.testing.assert_allclose(res_90_param[:8, 8:], self.img[:8, :8])
        np.testing.assert_allclose(res_90_param[:8, :8], self.img[8:, :8])

        # 90 deg via 'angle' input port
        angle_arr = np.full((self.h, self.w), 90.0, dtype=np.float32)
        res_90_input = eval_transform_rotate(self.w, self.h, {"angle": 0.0}, {"in": self.img, "angle": angle_arr})["out"]
        np.testing.assert_allclose(res_90_input, res_90_param)

        # 180 deg matches Flip X + Flip Y on symmetric quadrants
        res_180 = eval_transform_rotate(self.w, self.h, {"angle": 180.0}, {"in": self.img})["out"]
        res_flip_xy = eval_transform_flip(self.w, self.h, {"flip_x": True, "flip_y": True}, {"in": self.img})["out"]
        np.testing.assert_allclose(res_180, res_flip_xy)

        # Arbitrary angle (45 deg) produces valid float32 output of matching shape
        res_45 = eval_transform_rotate(self.w, self.h, {"angle": 45.0}, {"in": self.img})["out"]
        self.assertEqual(res_45.shape, (self.h, self.w, 3))
        self.assertEqual(res_45.dtype, np.float32)

    def test_transform_scale_zoom_and_resolution(self):
        """TransformScale zooms in/out while always keeping graph resolution (width, height)."""
        # Identity scale = 1.0 returns unchanged image
        res_1 = eval_transform_scale(self.w, self.h, {"scale": 1.0}, {"in": self.img})
        np.testing.assert_allclose(res_1["out"], self.img)
        self.assertEqual(res_1["out"].shape, (self.h, self.w, 3))
        self.assertEqual(res_1["mask"].shape, (self.h, self.w))

        # Centered 8x8 white square on 16x16 black canvas
        square = np.zeros((self.h, self.w), dtype=np.float32)
        square[4:12, 4:12] = 1.0

        # Zoom in 2x: the central 8x8 square expands to fill the entire 16x16 frame
        res_2x = eval_transform_scale(
            self.w, self.h, {"scale": 2.0, "interpolation": "Nearest"}, {"in": square}
        )["out"]
        self.assertEqual(res_2x.shape, (self.h, self.w))
        np.testing.assert_allclose(res_2x, np.ones((self.h, self.w), dtype=np.float32))

        # Zoom out 0.5x on a solid white image with Constant edge mode -> centered 8x8 square
        solid = np.ones((self.h, self.w), dtype=np.float32)
        res_half = eval_transform_scale(
            self.w, self.h, {"scale": 0.5, "edge_mode": "Constant", "interpolation": "Nearest"}, {"in": solid}
        )["out"]
        self.assertEqual(res_half.shape, (self.h, self.w))
        np.testing.assert_allclose(res_half[4:12, 4:12], 1.0)
        np.testing.assert_allclose(res_half[:4, :], 0.0)
        np.testing.assert_allclose(res_half[12:, :], 0.0)
        np.testing.assert_allclose(res_half[:, :4], 0.0)
        np.testing.assert_allclose(res_half[:, 12:], 0.0)

        # Non-uniform scaling (scale_x=2.0, scale_y=1.0) expands horizontally only
        res_sx = eval_transform_scale(
            self.w,
            self.h,
            {"scale": 1.0, "scale_x": 2.0, "scale_y": 1.0, "interpolation": "Nearest"},
            {"in": square},
        )["out"]
        np.testing.assert_allclose(res_sx[4:12, :], 1.0)
        np.testing.assert_allclose(res_sx[:4, :], 0.0)
        np.testing.assert_allclose(res_sx[12:, :], 0.0)

        # Custom pivot (center_x=0.0, center_y=0.0) zooms into top-left quadrant (Red)
        res_tl = eval_transform_scale(
            self.w,
            self.h,
            {"scale": 2.0, "center_x": 0.0, "center_y": 0.0, "interpolation": "Nearest"},
            {"in": self.img},
        )["out"]
        expected_red = np.zeros((self.h, self.w, 3), dtype=np.float32)
        expected_red[:, :, 0] = 1.0
        np.testing.assert_allclose(res_tl, expected_red)

        # Input with mismatched resolution still outputs at graph resolution (32, 32)
        res_resized = eval_transform_scale(32, 32, {"scale": 1.0}, {"in": self.img})["out"]
        self.assertEqual(res_resized.shape, (32, 32, 3))
        self.assertEqual(res_resized.dtype, np.float32)

    def test_transform_scale_edge_modes_and_port(self):
        """TransformScale supports Tile/Clamp/Mirror edge modes, Bicubic, missing input, and scale port."""
        # Missing input
        res_empty = eval_transform_scale(self.w, self.h, {"scale": 2.0}, {})
        self.assertEqual(res_empty["out"].shape, (self.h, self.w, 3))
        np.testing.assert_allclose(res_empty["out"], 0.0)

        # Tile mode at scale=0.5 repeats the 4-quadrant image in a 2x2 grid
        res_tile = eval_transform_scale(
            self.w, self.h, {"scale": 0.5, "edge_mode": "Tile", "interpolation": "Nearest"}, {"in": self.img}
        )["out"]
        # Top-left 8x8 tile matches bottom-right 8x8 tile
        np.testing.assert_allclose(res_tile[:8, :8], res_tile[8:, 8:])
        np.testing.assert_allclose(res_tile[:8, :8], res_tile[:8, 8:])
        np.testing.assert_allclose(res_tile[:8, :8], res_tile[8:, :8])

        # Clamp mode extends border colors outward
        res_clamp = eval_transform_scale(
            self.w, self.h, {"scale": 0.5, "edge_mode": "Clamp", "interpolation": "Nearest"}, {"in": self.img}
        )["out"]
        np.testing.assert_allclose(res_clamp[0, 0], [1.0, 0.0, 0.0])  # Red top-left border
        np.testing.assert_allclose(res_clamp[0, -1], [0.0, 1.0, 0.0])  # Green top-right border
        np.testing.assert_allclose(res_clamp[-1, 0], [0.0, 0.0, 1.0])  # Blue bottom-left border
        np.testing.assert_allclose(res_clamp[-1, -1], [1.0, 1.0, 1.0])  # White bottom-right border

        # Mirror & Bicubic modes produce valid float32 arrays in [0, 1]
        res_mirror = eval_transform_scale(
            self.w, self.h, {"scale": 0.5, "edge_mode": "Mirror", "interpolation": "Bicubic"}, {"in": self.img}
        )["out"]
        self.assertEqual(res_mirror.shape, (self.h, self.w, 3))
        self.assertGreaterEqual(float(res_mirror.min()), 0.0)
        self.assertLessEqual(float(res_mirror.max()), 1.0)

        # Uniform 'scale' input port matches param scale
        scale_port = np.full((self.h, self.w), 2.0, dtype=np.float32)
        res_param = eval_transform_scale(self.w, self.h, {"scale": 2.0}, {"in": self.img})["out"]
        res_port = eval_transform_scale(
            self.w, self.h, {"scale": 1.0}, {"in": self.img, "scale": scale_port}
        )["out"]
        np.testing.assert_allclose(res_port, res_param)

        # Spatially varying 'scale' field runs cleanly
        varying = np.linspace(0.5, 2.0, self.w, dtype=np.float32)[None, :] * np.ones(
            (self.h, 1), dtype=np.float32
        )
        res_var = eval_transform_scale(
            self.w, self.h, {"scale": 1.0}, {"in": self.img, "scale": varying}
        )["out"]
        self.assertEqual(res_var.shape, (self.h, self.w, 3))
        self.assertEqual(res_var.dtype, np.float32)

    def test_transform_nodes_in_graph(self):
        """TransformFlip, TransformRotate, and TransformScale evaluate properly when wired in a TextureGraph."""
        g = TextureGraph(id="g_tf", name="TransformTest", width=32, height=32)
        n_grad = g.add_node(create_node("Gradient", 0, 0, mode="Linear X"))
        n_flip = g.add_node(create_node("TransformFlip", 180, 0, flip_x=True, flip_y=False))
        n_ang = g.add_node(create_node("ConstantValue", 180, 120, value=0.0))
        n_rot = g.add_node(create_node("TransformRotate", 360, 0, angle=90.0))
        n_scl_val = g.add_node(create_node("ConstantValue", 360, 120, value=1.5))
        n_scale = g.add_node(create_node("TransformScale", 540, 0, scale=1.0, edge_mode="Tile"))
        n_out = g.add_node(create_node("Output", 720, 0))

        g.connect(n_grad.id, "out", n_flip.id, "in")
        g.connect(n_flip.id, "out", n_rot.id, "in")
        g.connect(n_ang.id, "out", n_rot.id, "angle")
        g.connect(n_rot.id, "out", n_scale.id, "in")
        g.connect(n_scl_val.id, "out", n_scale.id, "scale")
        g.connect(n_scale.id, "out", n_out.id, "in")

        raw_bytes, w, h, previews, _ = evaluate_graph(g.to_dict())
        self.assertEqual((w, h), (32, 32))
        self.assertEqual(len(raw_bytes), 32 * 32 * 3)
        self.assertIn(n_flip.id, previews)
        self.assertIn(n_rot.id, previews)
        self.assertIn(n_scale.id, previews)

        # Serialization round-trip
        g2 = TextureGraph.from_dict(g.to_dict())
        raw_bytes2, w2, h2, previews2, _ = evaluate_graph(g2.to_dict())
        self.assertEqual((w2, h2), (32, 32))
        self.assertEqual(raw_bytes2, raw_bytes)
        self.assertIn(n_scale.id, previews2)


if __name__ == "__main__":
    unittest.main()
