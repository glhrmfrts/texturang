import unittest
import numpy as np

from texturang.model import TextureGraph
from texturang.nodes import NODE_SPECS, create_node, evaluate_graph, get_node_spec
from texturang.nodes_basic import (
    eval_cross_hatch,
    eval_kuwahara,
    eval_paper_grain,
    eval_quantize,
    eval_sobel_outline,
    eval_xdog_lines,
)


class TestHandDrawnNodes(unittest.TestCase):
    def setUp(self):
        self.w = 64
        self.h = 64
        # Create a synthetic image with a sharp boundary and high-frequency noise:
        # Left half dark (0.15), right half bright (0.85) + checkerboard micro-noise
        yy, xx = np.mgrid[0 : self.h, 0 : self.w]
        base = np.where(xx < self.w // 2, 0.15, 0.85).astype(np.float32)
        noise = (((xx + yy) % 2) * 0.08 - 0.04).astype(np.float32)
        ch = np.clip(base + noise, 0.0, 1.0)
        self.test_img = np.stack([ch, ch * 0.9, ch * 0.8], axis=-1).astype(np.float32)

    def test_all_hand_drawn_nodes_registered(self):
        """Kuwahara, Quantize, SobelOutline, XDoGLines, CrossHatch, and PaperGrain are registered in NODE_SPECS."""
        for name in ("Kuwahara", "Quantize", "SobelOutline", "XDoGLines", "CrossHatch", "PaperGrain"):
            self.assertIn(name, NODE_SPECS)
            spec = get_node_spec(name)
            self.assertIsNotNone(spec)
            self.assertEqual(spec.category, "Stylized")

    def test_sobel_outline_detects_edges(self):
        """SobelOutline extracts gradient outlines across Luminance, Max RGB, and Color Distance modes."""
        for mode in ("Luminance", "Max RGB", "Color Distance"):
            res = eval_sobel_outline(
                self.w,
                self.h,
                {
                    "mode": mode,
                    "pre_blur": 1.0,
                    "strength": 1.5,
                    "threshold": 0.15,
                    "softness": 0.1,
                    "thickness": 1,
                    "composite": False,
                },
                {"in": self.test_img},
            )
            self.assertEqual(res["out"].shape, (self.h, self.w, 3))
            self.assertEqual(res["mask"].shape, (self.h, self.w))
            edge_val = float(res["mask"][:, 30:34].max())
            flat_val = float(res["mask"][:, 5:15].mean())
            self.assertGreater(edge_val, 0.5)
            self.assertLess(flat_val, edge_val)

    def test_quantize_modes(self):
        """Quantize node reduces continuous gradients into discrete bands or palette colors."""
        grad = np.linspace(0.0, 1.0, self.w, dtype=np.float32)[None, :, None]
        grad_img = np.broadcast_to(grad, (self.h, self.w, 3)).copy()

        # 1. Hard RGB Channels quantization into 4 levels -> exactly 4 unique values
        res_rgb = eval_quantize(
            self.w,
            self.h,
            {"mode": "RGB Channels", "levels": 4, "softness": 0.0, "dither": 0.0},
            {"in": grad_img},
        )
        unique_vals = np.unique(np.round(res_rgb["out"][:, :, 0], 4))
        self.assertEqual(len(unique_vals), 4)

        # 2. Luminance mode with soft transitions and dither
        res_lum = eval_quantize(
            self.w,
            self.h,
            {"mode": "Luminance", "levels": 4, "softness": 0.25, "dither": 0.2},
            {"in": grad_img},
        )
        self.assertEqual(res_lum["out"].shape, (self.h, self.w, 3))
        self.assertEqual(res_lum["height"].shape, (self.h, self.w))

        # 3. Adaptive Colors mode
        res_adap = eval_quantize(
            self.w,
            self.h,
            {"mode": "Adaptive Colors", "levels": 4},
            {"in": self.test_img},
        )
        self.assertEqual(res_adap["out"].shape, (self.h, self.w, 3))

        # 4. Project Palette mode
        res_pal = eval_quantize(
            self.w,
            self.h,
            {"mode": "Project Palette", "palette_id": "pal_palette_amber"},
            {"in": self.test_img},
        )
        self.assertEqual(res_pal["out"].shape, (self.h, self.w, 3))

    def test_kuwahara_smooths_interior_and_preserves_step_edge(self):
        """Kuwahara reduces high-frequency interior variance while keeping the vertical step edge sharp."""
        res = eval_kuwahara(
            self.w,
            self.h,
            {"radius": 3, "sharpness": 10.0, "quantize_levels": 4, "mix": 1.0},
            {"in": self.test_img},
        )
        out = res["out"]
        self.assertEqual(out.shape, (self.h, self.w, 3))
        # Variance inside the left interior should be much lower than the noisy input
        in_var = float(np.var(self.test_img[8:56, 8:24, 0]))
        out_var = float(np.var(out[8:56, 8:24, 0]))
        self.assertLess(out_var, in_var * 0.25)
        # Step contrast across the center boundary is preserved
        self.assertLess(float(out[32, 20, 0]), 0.35)
        self.assertGreater(float(out[32, 44, 0]), 0.65)

    def test_xdog_lines_detects_step_edge(self):
        """XDoGLines extracts ink mask along the high-contrast boundary."""
        res = eval_xdog_lines(
            self.w,
            self.h,
            {
                "sigma": 1.2,
                "k_ratio": 1.6,
                "tau": 0.98,
                "epsilon": -0.01,
                "phi": 25.0,
                "wobble": 0.0,
                "composite": False,
            },
            {"in": self.test_img},
        )
        mask = res["mask"]
        self.assertEqual(mask.shape, (self.h, self.w))
        # Boundary column (around x = 31..32) should have strong ink response
        edge_ink = float(mask[:, 30:34].max())
        flat_ink = float(mask[:, 5:15].mean())
        self.assertGreater(edge_ink, 0.5)
        self.assertLess(flat_ink, edge_ink)

    def test_cross_hatch_concentrates_strokes_in_shadows(self):
        """CrossHatch produces higher stroke density in dark regions than bright regions."""
        res = eval_cross_hatch(
            self.w,
            self.h,
            {
                "density": 32,
                "angle": 45.0,
                "flow_align": 0.5,
                "levels": 3,
                "threshold": 0.65,
                "composite": True,
            },
            {"in": self.test_img},
        )
        mask = res["mask"]
        self.assertEqual(mask.shape, (self.h, self.w))
        dark_side_hatch = float(mask[:, :24].mean())
        bright_side_hatch = float(mask[:, 40:].mean())
        self.assertGreater(dark_side_hatch, 0.15)
        self.assertEqual(bright_side_hatch, 0.0)

    def test_paper_grain_generates_tooth_and_modulates_image(self):
        """PaperGrain outputs both textured color and paper height field."""
        res = eval_paper_grain(
            self.w,
            self.h,
            {
                "grain_strength": 0.35,
                "fiber_scale": 10,
                "ink_bleed": 0.25,
                "vignette": 0.20,
                "tint_amount": 0.20,
            },
            {"in": self.test_img},
        )
        self.assertEqual(res["out"].shape, (self.h, self.w, 3))
        self.assertEqual(res["grain"].shape, (self.h, self.w))
        self.assertGreater(float(res["grain"].max() - res["grain"].min()), 0.1)

    def test_full_hand_drawn_pipeline_graph(self):
        """Chaining Kuwahara -> Quantize -> CrossHatch -> XDoGLines -> PaperGrain -> Output in a TextureGraph."""
        g = TextureGraph(id="tex_npr", name="HandDrawnPipeline", width=64, height=64)
        n_circle = create_node("DrawCircle", 0, 0, radius=0.35, fill_color=(210, 150, 95))
        n_kuw = create_node("Kuwahara", 180, 0, radius=3)
        n_quant = create_node("Quantize", 320, 0, mode="Luminance", levels=4, softness=0.2)
        n_hatch = create_node("CrossHatch", 460, 0, density=36, levels=3)
        n_xdog = create_node("XDoGLines", 600, 0, sigma=1.1, wobble=0.002)
        n_paper = create_node("PaperGrain", 740, 0, grain_strength=0.25)
        n_out = create_node("Output", 900, 0)

        for n in (n_circle, n_kuw, n_quant, n_hatch, n_xdog, n_paper, n_out):
            g.add_node(n)

        g.connect(n_circle.id, "out", n_kuw.id, "in")
        g.connect(n_kuw.id, "out", n_quant.id, "in")
        g.connect(n_quant.id, "out", n_hatch.id, "in")
        g.connect(n_hatch.id, "out", n_xdog.id, "in")
        g.connect(n_xdog.id, "out", n_paper.id, "in")
        g.connect(n_xdog.id, "mask", n_paper.id, "ink_mask")
        g.connect(n_paper.id, "out", n_out.id, "in")

        rgb_bytes, w, h, previews, _ = evaluate_graph(g.to_dict())
        self.assertEqual((w, h), (64, 64))
        self.assertEqual(len(rgb_bytes), 64 * 64 * 3)
        for n in (n_kuw, n_quant, n_hatch, n_xdog, n_paper):
            self.assertIn(n.id, previews)


if __name__ == "__main__":
    unittest.main()
