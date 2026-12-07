import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from texturang.model import TextureGraph
from texturang.nodes import create_node, evaluate_graph, get_node_spec
from texturang.nodes_basic import eval_read_image


class TestReadImageCrop(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.img_path = Path(self.temp_dir.name) / "quadrants.png"

        # Create a 100x80 RGBA test image with 4 distinct solid-color quadrants:
        # Top-Left (x: 0..50, y: 0..40)     -> Red   (255, 0, 0, 255)
        # Top-Right (x: 50..100, y: 0..40)  -> Green (0, 255, 0, 255)
        # Bottom-Left (x: 0..50, y: 40..80) -> Blue  (0, 0, 255, 255)
        # Bottom-Right (x: 50..100, y: 40..80) -> White (255, 255, 255, 128)
        arr = np.zeros((80, 100, 4), dtype=np.uint8)
        arr[:40, :50] = [255, 0, 0, 255]
        arr[:40, 50:] = [0, 255, 0, 255]
        arr[40:, :50] = [0, 0, 255, 255]
        arr[40:, 50:] = [255, 255, 255, 128]
        Image.fromarray(arr, mode="RGBA").save(self.img_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_read_image_crop_params_defined(self):
        """ReadImage spec includes crop_enabled, crop_x, crop_y, crop_width, and crop_height."""
        spec = get_node_spec("ReadImage")
        self.assertIsNotNone(spec)
        param_map = {p.name: p for p in spec.params}

        self.assertIn("crop_enabled", param_map)
        self.assertEqual(param_map["crop_enabled"].label, "Crop Enabled")
        self.assertEqual(param_map["crop_enabled"].param_type, "bool")
        self.assertFalse(param_map["crop_enabled"].default)

        for name, label in (
            ("crop_x", "Crop X"),
            ("crop_y", "Crop Y"),
            ("crop_width", "Crop Width"),
            ("crop_height", "Crop Height"),
        ):
            self.assertIn(name, param_map)
            self.assertEqual(param_map[name].label, label)
            self.assertEqual(param_map[name].param_type, "int")

    def test_crop_disabled_uses_full_image(self):
        """When crop_enabled is False, the entire image is resized to the graph dimensions."""
        res = eval_read_image(
            32,
            32,
            {
                "path": str(self.img_path),
                "fit_mode": "Stretch",
                "crop_enabled": False,
                "crop_x": 50,
                "crop_y": 0,
                "crop_width": 50,
                "crop_height": 40,
            },
            {},
        )
        out = res["out"]
        # Top-left should be red, top-right should be green
        np.testing.assert_allclose(out[2, 2], [1.0, 0.0, 0.0], atol=1e-2)
        np.testing.assert_allclose(out[2, 29], [0.0, 1.0, 0.0], atol=1e-2)

    def test_crop_enabled_crops_before_resizing(self):
        """When crop_enabled is True, the image is cropped to (crop_x, crop_y, crop_width, crop_height) before resizing."""
        # Crop only the Bottom-Left quadrant (Blue: x=0, y=40, w=50, h=40) and resize to 64x64
        res = eval_read_image(
            64,
            64,
            {
                "path": str(self.img_path),
                "fit_mode": "Stretch",
                "crop_enabled": True,
                "crop_x": 0,
                "crop_y": 40,
                "crop_width": 50,
                "crop_height": 40,
            },
            {},
        )
        out = res["out"]
        self.assertEqual(out.shape, (64, 64, 3))
        # Entire 64x64 output should be pure blue (0, 0, 1)
        np.testing.assert_allclose(out[:, :, 0], 0.0, atol=1e-4)
        np.testing.assert_allclose(out[:, :, 1], 0.0, atol=1e-4)
        np.testing.assert_allclose(out[:, :, 2], 1.0, atol=1e-4)

        # Crop only the Bottom-Right quadrant (White with alpha=128/255: x=50, y=40, w=50, h=40)
        res_br = eval_read_image(
            32,
            32,
            {
                "path": str(self.img_path),
                "fit_mode": "Stretch",
                "crop_enabled": True,
                "crop_x": 50,
                "crop_y": 40,
                "crop_width": 50,
                "crop_height": 40,
            },
            {},
        )
        np.testing.assert_allclose(res_br["out"], 1.0, atol=1e-4)
        np.testing.assert_allclose(res_br["alpha"], 128.0 / 255.0, atol=1e-2)

    def test_evaluate_graph_with_read_image_crop(self):
        """Full TextureGraph evaluation with ReadImage cropping enabled."""
        g = TextureGraph(id="tex_crop", name="CropTest", width=32, height=32)
        n_read = create_node(
            "ReadImage",
            0,
            0,
            path=str(self.img_path),
            crop_enabled=True,
            crop_x=50,
            crop_y=0,
            crop_width=50,
            crop_height=40,
        )
        n_out = create_node("Output", 200, 0)
        g.add_node(n_read)
        g.add_node(n_out)
        g.connect(n_read.id, "out", n_out.id, "in")

        rgb_bytes, w, h, _, _ = evaluate_graph(g.to_dict())
        arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3))
        # Entire image should be Green (0, 255, 0)
        np.testing.assert_array_equal(arr[0, 0], [0, 255, 0])
        np.testing.assert_array_equal(arr[h - 1, w - 1], [0, 255, 0])


if __name__ == "__main__":
    unittest.main()
