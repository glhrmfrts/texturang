import unittest
import numpy as np

from texturang.nodes import (
    NODE_SPECS,
    create_node,
    evaluate_graph,
    get_node_spec,
    load_node_modules,
)
from texturang.model import Connection, Node, TextureGraph
from texturang.basic_nodes.texture_bombing import eval_texture_bombing


class TestTextureBombing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_node_modules(include_paid=False)

    def test_registration_and_aliases(self):
        """TextureBombing is registered and its aliases resolve properly."""
        self.assertIn("TextureBombing", NODE_SPECS)
        spec = NODE_SPECS["TextureBombing"]
        self.assertEqual(spec.category, "Modifier")

        for alias in ("TextureBombing", "TextureBomb", "GrainScatter", "TileSampler", "Bombing"):
            resolved = get_node_spec(alias)
            self.assertIsNotNone(resolved, f"Alias {alias} should resolve")
            self.assertEqual(resolved.type_name, "TextureBombing")

        in_names = [p.name for p in spec.inputs]
        self.assertIn("in", in_names)
        self.assertIn("in_b", in_names)
        self.assertIn("height_in", in_names)
        self.assertIn("density_mask", in_names)
        self.assertIn("direction", in_names)

        out_names = [p.name for p in spec.outputs]
        self.assertIn("out", out_names)
        self.assertIn("height", out_names)
        self.assertIn("mask", out_names)

    def test_standalone_evaluation_without_inputs(self):
        """When evaluated with no input connections, TextureBombing generates procedural defaults."""
        w, h = 128, 128
        outs = eval_texture_bombing(w, h, {}, {})

        self.assertIn("out", outs)
        self.assertIn("height", outs)
        self.assertIn("mask", outs)

        out_c = outs["out"]
        out_h = outs["height"]
        out_m = outs["mask"]

        self.assertEqual(out_c.shape, (h, w, 3))
        self.assertEqual(out_c.dtype, np.float32)
        self.assertTrue(np.all(out_c >= 0.0) and np.all(out_c <= 1.0))

        self.assertEqual(out_h.shape, (h, w))
        self.assertEqual(out_h.dtype, np.float32)
        self.assertTrue(np.all(out_h >= 0.0) and np.all(out_h <= 1.0))

        self.assertEqual(out_m.shape, (h, w))
        self.assertEqual(out_m.dtype, np.float32)

    def test_single_input_evaluation(self):
        """Evaluating with an input texture produces valid non-empty output."""
        w, h = 64, 64
        # Solid cyan-blue input
        src_c = np.zeros((h, w, 3), dtype=np.float32)
        src_c[:, :, 0] = 0.1
        src_c[:, :, 1] = 0.6
        src_c[:, :, 2] = 0.9

        outs = eval_texture_bombing(w, h, {"cells": 4}, {"in": src_c})
        out_c = outs["out"]
        self.assertEqual(out_c.shape, (h, w, 3))
        self.assertTrue(np.all(out_c >= 0.0) and np.all(out_c <= 1.0))
        # Blue channel should be predominant
        self.assertGreater(out_c[:, :, 2].mean(), out_c[:, :, 0].mean())

    def test_dual_input_sources(self):
        """When in_b is connected, grains are sampled from both source A and source B."""
        w, h = 128, 128
        src_a = np.zeros((h, w, 3), dtype=np.float32)
        src_a[:, :, 0] = 1.0  # Pure Red

        src_b = np.zeros((h, w, 3), dtype=np.float32)
        src_b[:, :, 2] = 1.0  # Pure Blue

        params = {
            "source_mix": 0.5,
            "cells": 8,
            "background_mode": "Transparent Black",
            "seed": 42,
        }
        outs = eval_texture_bombing(w, h, params, {"in": src_a, "in_b": src_b})
        out_c = outs["out"]

        # Both Red and Blue should be present in the output canvas
        self.assertGreater(out_c[:, :, 0].mean(), 0.05, "Red source should appear in canvas")
        self.assertGreater(out_c[:, :, 2].mean(), 0.05, "Blue source should appear in canvas")

    def test_blend_modes(self):
        """All blend modes ('Height Blend', 'Alpha Over', 'Max', 'Min') evaluate cleanly."""
        w, h = 64, 64
        for mode in ("Height Blend", "Alpha Over", "Max", "Min"):
            outs = eval_texture_bombing(w, h, {"blend_mode": mode, "cells": 4}, {})
            out_c = outs["out"]
            self.assertEqual(out_c.shape, (h, w, 3))
            self.assertTrue(np.all(np.isfinite(out_c)))
            self.assertTrue(np.all(out_c >= 0.0) and np.all(out_c <= 1.0))

    def test_background_modes(self):
        """All background modes evaluate without errors."""
        w, h = 64, 64
        for bg in ("Source Texture", "Blurred Source", "Transparent Black", "Solid Color"):
            outs = eval_texture_bombing(w, h, {"background_mode": bg, "cells": 4}, {})
            out_c = outs["out"]
            self.assertEqual(out_c.shape, (h, w, 3))
            self.assertTrue(np.all(out_c >= 0.0) and np.all(out_c <= 1.0))

    def test_density_mask_gating(self):
        """Grains only spawn where density mask has positive values."""
        w, h = 128, 128
        # Mask where left half is 1.0 and right half is 0.0
        mask = np.zeros((h, w), dtype=np.float32)
        mask[:, : w // 2] = 1.0

        params = {
            "background_mode": "Transparent Black",
            "cells": 10,
            "grain_size": 0.15,
            "seed": 77,
            "tileable": False,
        }
        outs = eval_texture_bombing(w, h, params, {"density_mask": mask})
        mask_out = outs["mask"]

        # Left half should have significantly higher coverage than right half
        left_half = mask_out[:, :40].mean()
        right_half = mask_out[:, 88:].mean()
        self.assertGreater(left_half, right_half)
        self.assertAlmostEqual(right_half, 0.0, places=2)

    def test_direction_map(self):
        """Direction input executes and influences grain rotation without error."""
        w, h = 64, 64
        dir_map = np.full((h, w), 0.25, dtype=np.float32)  # 90 degrees
        outs = eval_texture_bombing(w, h, {"rotation_range": 0.0, "cells": 4}, {"direction": dir_map})
        out_c = outs["out"]
        self.assertEqual(out_c.shape, (h, w, 3))
        self.assertTrue(np.all(np.isfinite(out_c)))

    def test_seamless_tiling_flag(self):
        """Both tileable=True and tileable=False evaluate cleanly."""
        w, h = 64, 64
        for is_tile in (True, False):
            outs = eval_texture_bombing(w, h, {"tileable": is_tile, "cells": 4}, {})
            out_c = outs["out"]
            self.assertEqual(out_c.shape, (h, w, 3))

    def test_deterministic_seed(self):
        """Same seed yields identical results; different seed yields different results."""
        w, h = 64, 64
        r1 = eval_texture_bombing(w, h, {"seed": 123, "cells": 4}, {})["out"]
        r2 = eval_texture_bombing(w, h, {"seed": 123, "cells": 4}, {})["out"]
        r3 = eval_texture_bombing(w, h, {"seed": 999, "cells": 4}, {})["out"]

        np.testing.assert_array_equal(r1, r2)
        self.assertFalse(np.array_equal(r1, r3))

    def test_full_graph_evaluation(self):
        """TextureBombing integrates and executes within TextureGraph evaluate_graph."""
        bomb = create_node("TextureBombing", 0, 0)
        out_node = create_node("Output", 200, 0)
        tex = TextureGraph(
            id="t1",
            name="GraphBombTest",
            nodes={bomb.id: bomb, out_node.id: out_node},
            connections=[
                Connection(bomb.id, "out", out_node.id, "color"),
            ],
        )

        final_bytes, w, h, previews, psize = evaluate_graph(tex.to_dict())
        self.assertGreater(len(final_bytes), 0)
        self.assertIn(bomb.id, previews)
        self.assertGreater(len(previews[bomb.id]), 0)


if __name__ == "__main__":
    unittest.main()
