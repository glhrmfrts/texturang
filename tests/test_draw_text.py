from __future__ import annotations

import unittest

import numpy as np

from texturang.model import TextureGraph
from texturang.nodes import (
    create_node,
    evaluate_graph,
    get_node_spec,
    load_node_modules,
)


class TestDrawTextNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_node_modules(include_paid=True)

    def test_draw_text_registered_and_aliases(self) -> None:
        spec = get_node_spec("DrawText")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.type_name, "DrawText")
        self.assertEqual(spec.category, "Primitive")
        for alias in ("Text", "RenderText"):
            a_spec = get_node_spec(alias)
            self.assertIsNotNone(a_spec)
            self.assertEqual(a_spec.type_name, "DrawText")

    def test_draw_text_xy_and_outputs_color_and_mask(self) -> None:
        spec = get_node_spec("DrawText")
        self.assertIsNotNone(spec)

        res = spec.evaluator(
            128,
            128,
            {
                "text": "HELLO",
                "x": 0.5,
                "y": 0.5,
                "font": "Sans-Serif",
                "size": 96,
                "align": "Center",
                "valign": "Middle",
                "fill_color": (255, 80, 40),
                "outline_width": 4,
                "outline_color": (20, 30, 200),
            },
            {},
        )
        self.assertIn("out", res)
        self.assertIn("mask", res)
        out = res["out"]
        mask = res["mask"]
        self.assertEqual(out.shape, (128, 128, 3))
        self.assertEqual(mask.shape, (128, 128))
        self.assertGreater(float(mask.max()), 0.8)
        self.assertGreater(float(mask.mean()), 0.01)
        # Background outside mask (mask == 0.0) should remain pure black (0, 0, 0)
        bg_pixels = out[mask == 0.0]
        self.assertLess(float(bg_pixels.max()), 1e-5)
        # Foreground inside mask should have non-zero color
        fg_pixels = out[mask > 0.5]
        self.assertGreater(float(fg_pixels.mean()), 0.2)

        # Also test rotated & outline-only text
        res_rot = spec.evaluator(
            128,
            128,
            {
                "text": "ROT\nLINE2",
                "x": 0.5,
                "y": 0.5,
                "font": "Serif",
                "size": 56,
                "filled": False,
                "outline_width": 4,
                "outline_color": (120, 240, 160),
                "rotation": 35.0,
            },
            {},
        )
        self.assertGreater(float(res_rot["mask"].max()), 0.5)
        self.assertLess(float(res_rot["out"][res_rot["mask"] == 0.0].max()), 1e-5)

    def test_draw_text_alignments_shift_centroid(self) -> None:
        spec = get_node_spec("DrawText")
        # Left alignment at x=0.5 puts text to the right of x=64; Right alignment puts text to the left of x=64
        res_left = spec.evaluator(
            128,
            128,
            {"text": "ALIGN", "x": 0.5, "y": 0.5, "size": 72, "align": "Left", "valign": "Top"},
            {},
        )
        res_right = spec.evaluator(
            128,
            128,
            {"text": "ALIGN", "x": 0.5, "y": 0.5, "size": 72, "align": "Right", "valign": "Bottom"},
            {},
        )
        yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
        m_l = res_left["mask"]
        m_r = res_right["mask"]
        cx_left = float((xx * m_l).sum() / max(1e-5, m_l.sum()))
        cy_top = float((yy * m_l).sum() / max(1e-5, m_l.sum()))
        cx_right = float((xx * m_r).sum() / max(1e-5, m_r.sum()))
        cy_bot = float((yy * m_r).sum() / max(1e-5, m_r.sum()))

        self.assertGreater(cx_left, 64.0)
        self.assertLess(cx_right, 64.0)
        self.assertGreater(cy_top, 64.0)
        self.assertLess(cy_bot, 64.0)

    def test_draw_text_with_points_input_in_graph(self) -> None:
        g = TextureGraph(id="tex_draw_text", name="DrawTextGraph", width=128, height=128)
        n_pt1 = create_node("ConstantPoint", 20, 20, x=0.25, y=0.25)
        n_pt2 = create_node("ConstantPoint", 20, 100, x=0.75, y=0.75)
        n_concat = create_node("ConcatPoints", 200, 60)
        n_txt = create_node(
            "DrawText",
            380,
            60,
            text="AB",
            font="Monospace",
            size=80,
            bold=True,
            fill_color=(240, 220, 90),
        )
        n_out = create_node("Output", 580, 60)

        for n in (n_pt1, n_pt2, n_concat, n_txt, n_out):
            g.add_node(n)

        g.connect(n_pt1.id, "out", n_concat.id, "a")
        g.connect(n_pt2.id, "out", n_concat.id, "b")
        g.connect(n_concat.id, "out", n_txt.id, "points")
        g.connect(n_txt.id, "out", n_out.id, "in")

        rgb_bytes, w, h, _, _ = evaluate_graph(g.to_dict(), preview_size=32)
        arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3)).astype(np.float32) / 255.0
        # Both top-left quadrant (around 0.25, 0.25) and bottom-right quadrant (around 0.75, 0.75) should have text drawn
        q_tl = float(arr[:64, :64].max())
        q_br = float(arr[64:, 64:].max())
        self.assertGreater(q_tl, 0.5)
        self.assertGreater(q_br, 0.5)


if __name__ == "__main__":
    unittest.main()
