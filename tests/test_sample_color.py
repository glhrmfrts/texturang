from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from texturang.model import TextureGraph
from texturang.nodes import NODE_SPECS, create_node, evaluate_graph, load_node_modules


class TestSampleColorNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        load_node_modules()

    def test_sample_color_spec_registered(self) -> None:
        self.assertIn("SampleColor", NODE_SPECS)
        spec = NODE_SPECS["SampleColor"]
        self.assertEqual([p.name for p in spec.inputs], ["in"])
        self.assertEqual([p.label for p in spec.inputs], ["Color"])
        self.assertEqual([p.name for p in spec.outputs], ["out"])
        self.assertEqual([p.name for p in spec.params], ["sample_x", "sample_y"])
        self.assertEqual([p.label for p in spec.params], ["Sample X", "Sample Y"])

    def test_sample_color_samples_point_and_fills_entire_image(self) -> None:
        spec = NODE_SPECS["SampleColor"]
        w, h = 64, 64
        # Create a 4-quadrant test color image in [0, 1]
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:32, :32] = (1.0, 0.0, 0.0)   # Top-left: Red
        img[:32, 32:] = (0.0, 1.0, 0.0)   # Top-right: Green
        img[32:, :32] = (0.0, 0.0, 1.0)   # Bottom-left: Blue
        img[32:, 32:] = (1.0, 1.0, 0.0)   # Bottom-right: Yellow

        # Sample top-left (x=0.2, y=0.2) -> entire image is Red
        res_tl = spec.evaluator(w, h, {"sample_x": 0.2, "sample_y": 0.2}, {"in": img})["out"]
        self.assertEqual(res_tl.shape, (h, w, 3))
        np.testing.assert_allclose(res_tl, np.broadcast_to((1.0, 0.0, 0.0), (h, w, 3)), atol=1e-5)

        # Sample top-right (x=0.8, y=0.2) -> entire image is Green
        res_tr = spec.evaluator(w, h, {"sample_x": 0.8, "sample_y": 0.2}, {"in": img})["out"]
        np.testing.assert_allclose(res_tr, np.broadcast_to((0.0, 1.0, 0.0), (h, w, 3)), atol=1e-5)

        # Sample bottom-left (x=0.2, y=0.8) -> entire image is Blue
        res_bl = spec.evaluator(w, h, {"sample_x": 0.2, "sample_y": 0.8}, {"in": img})["out"]
        np.testing.assert_allclose(res_bl, np.broadcast_to((0.0, 0.0, 1.0), (h, w, 3)), atol=1e-5)

        # Sample bottom-right (x=0.8, y=0.8) -> entire image is Yellow
        res_br = spec.evaluator(w, h, {"sample_x": 0.8, "sample_y": 0.8}, {"in": img})["out"]
        np.testing.assert_allclose(res_br, np.broadcast_to((1.0, 1.0, 0.0), (h, w, 3)), atol=1e-5)

    def test_sample_color_in_texture_graph(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "quad.png"
            quad = np.zeros((64, 64, 3), dtype=np.uint8)
            quad[:32, :32] = (200, 40, 60)
            quad[32:, 32:] = (30, 180, 220)
            Image.fromarray(quad, mode="RGB").save(img_path)

            g = TextureGraph(id="tex_sc", name="Sample Color Graph", width=64, height=64)
            n_read = create_node("ReadImage", 40, 60, path=str(img_path))
            n_sample = create_node("SampleColor", 240, 60, sample_x=0.75, sample_y=0.75)
            n_out = create_node("Output", 440, 60)
            g.add_node(n_read)
            g.add_node(n_sample)
            g.add_node(n_out)
            g.connect(n_read.id, "out", n_sample.id, "in")
            g.connect(n_sample.id, "out", n_out.id, "in")

            rgb_bytes, w, h, _, _ = evaluate_graph(g.to_dict())
            arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(h, w, 3)
            # Uniformly filled with (30, 180, 220)
            self.assertAlmostEqual(float(arr[:, :, 0].mean()), 30.0, delta=1.0)
            self.assertAlmostEqual(float(arr[:, :, 1].mean()), 180.0, delta=1.0)
            self.assertAlmostEqual(float(arr[:, :, 2].mean()), 220.0, delta=1.0)
            self.assertEqual(float(arr.std(axis=(0, 1)).max()), 0.0)

    def test_output_node_alpha_threshold(self) -> None:
        spec = NODE_SPECS["Output"]
        param_names = [p.name for p in spec.params]
        self.assertIn("threshold", param_names)

        w, h = 4, 1
        # 4 pixels:
        # 0: exact black (0, 0, 0)
        # 1: near-black (0.04, 0.03, 0.02)
        # 2: medium gray (0.20, 0.20, 0.20)
        # 3: bright red (1.0, 0.0, 0.0)
        src = np.array(
            [[[0.0, 0.0, 0.0], [0.04, 0.03, 0.02], [0.20, 0.20, 0.20], [1.0, 0.0, 0.0]]],
            dtype=np.float32,
        )

        # Threshold = 0.0 -> only exact match (pixel 0) is transparent
        out_zero = spec.evaluator(
            w, h, {"enable_alpha": True, "alpha_color": (0, 0, 0), "threshold": 0.0}, {"in": src}
        )["out"]
        self.assertEqual(out_zero.shape, (h, w, 4))
        np.testing.assert_allclose(out_zero[0, :, 3], [0.0, 1.0, 1.0, 1.0])

        # Threshold = 0.05 -> pixel 0 and pixel 1 become transparent
        out_low = spec.evaluator(
            w, h, {"enable_alpha": True, "alpha_color": (0, 0, 0), "threshold": 0.05}, {"in": src}
        )["out"]
        np.testing.assert_allclose(out_low[0, :, 3], [0.0, 0.0, 1.0, 1.0])

        # Threshold = 0.25 -> pixel 0, 1, 2 become transparent, pixel 3 remains opaque
        out_mid = spec.evaluator(
            w, h, {"enable_alpha": True, "alpha_color": (0, 0, 0), "threshold": 0.25}, {"in": src}
        )["out"]
        np.testing.assert_allclose(out_mid[0, :, 3], [0.0, 0.0, 0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
