import json
import os
import unittest

import numpy as np
import pygame

from texturang.model import BrushStroke, Node, Project, TextureGraph
from texturang.nodes import (
    NODE_SPECS,
    create_node,
    evaluate_graph,
    get_node_spec,
    load_node_modules,
)
from texturang.ui import TexturangApp


class TestCanvasNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_node_modules()

    def test_canvas_node_registered_and_spec(self):
        spec = get_node_spec("Canvas")
        self.assertIsNotNone(spec)
        self.assertIn("Canvas", NODE_SPECS)
        self.assertEqual(spec.category, "Primitive")
        in_names = [p.name for p in spec.inputs]
        out_names = [p.name for p in spec.outputs]
        self.assertIn("color", in_names)
        self.assertIn("base", in_names)
        self.assertEqual(out_names, ["color", "mask"])

    def test_empty_canvas_outputs_black_and_zero_mask(self):
        spec = get_node_spec("Canvas")
        node = create_node("Canvas", 0, 0)
        res = spec.evaluator(64, 64, node.params, {})
        self.assertEqual(res["color"].shape, (64, 64, 3))
        self.assertEqual(res["mask"].shape, (64, 64))
        self.assertAlmostEqual(float(res["color"].max()), 0.0, places=5)
        self.assertAlmostEqual(float(res["mask"].max()), 0.0, places=5)

    def test_paint_stroke_with_param_color_and_mask(self):
        spec = get_node_spec("Canvas")
        stroke = BrushStroke(points=[(0.25, 0.5), (0.75, 0.5)], size=0.2, mode="paint").to_dict()
        node = create_node("Canvas", 0, 0, color=(255, 0, 128), strokes=[stroke])
        res = spec.evaluator(128, 128, node.params, {})

        col = res["color"]
        mask = res["mask"]

        # Center of stroke should be painted with exact color and mask=1.0
        self.assertAlmostEqual(float(mask[64, 64]), 1.0, places=4)
        self.assertAlmostEqual(float(col[64, 64, 0]), 1.0, places=2)
        self.assertAlmostEqual(float(col[64, 64, 1]), 0.0, places=2)
        self.assertAlmostEqual(float(col[64, 64, 2]), 128 / 255.0, places=2)

        # Corner outside stroke should remain unpainted
        self.assertAlmostEqual(float(mask[0, 0]), 0.0, places=4)
        self.assertAlmostEqual(float(col[0, 0].max()), 0.0, places=4)

    def test_color_input_socket_overrides_param_nondestructively(self):
        n_col = create_node("ConstantColor", 0, 0, color=(0, 255, 0))
        stroke = BrushStroke(points=[(0.5, 0.5)], size=0.3, mode="paint").to_dict()
        n_canvas = create_node("Canvas", 200, 0, color=(255, 0, 0), strokes=[stroke])
        n_out = create_node("Output", 400, 0)

        g = TextureGraph(id="g1", name="CanvasTest", width=64, height=64)
        g.add_node(n_col)
        g.add_node(n_canvas)
        g.add_node(n_out)
        g.connect(n_col.id, "out", n_canvas.id, "color")
        g.connect(n_canvas.id, "color", n_out.id, "in")

        rgb_bytes, w, h, _, _ = evaluate_graph(g.to_dict(), preview_size=32)
        arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3))
        # Center painted with green from ConstantColor input, not red param
        self.assertEqual(tuple(int(x) for x in arr[32, 32]), (0, 255, 0))
        # Corner remains black (base was NOT polluted by color input!)
        self.assertEqual(tuple(int(x) for x in arr[0, 0]), (0, 0, 0))

        # Now change the upstream color node to blue and rebuild -> strokes reapply in blue
        n_col.params["color"] = (0, 0, 255)
        rgb_bytes2, _, _, _, _ = evaluate_graph(g.to_dict(), preview_size=32)
        arr2 = np.frombuffer(rgb_bytes2, dtype=np.uint8).reshape((h, w, 3))
        self.assertEqual(tuple(int(x) for x in arr2[32, 32]), (0, 0, 255))
        self.assertEqual(tuple(int(x) for x in arr2[0, 0]), (0, 0, 0))

    def test_base_input_and_erase_stroke(self):
        spec = get_node_spec("Canvas")
        base = np.full((64, 64, 3), 0.2, dtype=np.float32)
        paint_s = BrushStroke(points=[(0.5, 0.5)], size=0.5, mode="paint").to_dict()
        erase_s = BrushStroke(points=[(0.5, 0.5)], size=0.15, mode="erase").to_dict()
        node = create_node("Canvas", 0, 0, color=(255, 255, 0), strokes=[paint_s, erase_s])

        res = spec.evaluator(64, 64, node.params, {"base": base})
        col = res["color"]
        mask = res["mask"]

        # Center was erased back to base (0.2, 0.2, 0.2) and mask=0
        self.assertAlmostEqual(float(mask[32, 32]), 0.0, places=4)
        self.assertAlmostEqual(float(col[32, 32, 0]), 0.2, places=2)

        # Ring around center (e.g. offset by 10px) is still painted yellow and mask=1
        self.assertAlmostEqual(float(mask[32, 42]), 1.0, places=4)
        self.assertAlmostEqual(float(col[32, 42, 0]), 1.0, places=2)
        self.assertAlmostEqual(float(col[32, 42, 1]), 1.0, places=2)
        self.assertAlmostEqual(float(col[32, 42, 2]), 0.0, places=2)

    def test_resolution_independence_and_tile_wrap(self):
        spec = get_node_spec("Canvas")
        # Stroke right on the left edge (u=0.02) with tile_wrap=True should wrap to right edge
        s_edge = BrushStroke(points=[(0.02, 0.5)], size=0.16, mode="paint").to_dict()
        node = create_node("Canvas", 0, 0, color=(200, 100, 50), tile_wrap=True, strokes=[s_edge])

        res_64 = spec.evaluator(64, 64, node.params, {})
        res_128 = spec.evaluator(128, 128, node.params, {})

        # Right edge should be painted due to tile_wrap
        self.assertGreater(float(res_64["mask"][32, 63]), 0.5)
        self.assertGreater(float(res_128["mask"][64, 127]), 0.5)

        # Relative painted area should be very close across resolutions
        area_64 = float(res_64["mask"].mean())
        area_128 = float(res_128["mask"].mean())
        self.assertAlmostEqual(area_64, area_128, delta=0.015)

    def test_serialization_roundtrip_with_three_strokes(self):
        """Regression test: exactly 3 strokes must NOT be mangled by 3-element RGB list conversion."""
        strokes = [
            BrushStroke(points=[(0.1, 0.1)], size=0.05, mode="paint").to_dict(),
            BrushStroke(points=[(0.5, 0.5), (0.6, 0.6)], size=0.10, mode="paint").to_dict(),
            BrushStroke(points=[(0.8, 0.8)], size=0.04, mode="erase").to_dict(),
        ]
        n_canvas = create_node("Canvas", 100, 100, color=(12, 34, 56), strokes=strokes)
        g = TextureGraph(id="t1", name="T1", nodes={n_canvas.id: n_canvas}, selected_node_id=n_canvas.id)
        proj = Project(name="CanvasProj", textures=[g], active_texture_id="t1")

        raw_json = json.dumps(proj.to_dict())
        loaded = Project.from_dict(json.loads(raw_json))
        loaded_node = loaded.textures[0].nodes[n_canvas.id]

        self.assertEqual(loaded_node.params["color"], (12, 34, 56))
        self.assertIsInstance(loaded_node.params["strokes"], list)
        self.assertEqual(len(loaded_node.params["strokes"]), 3)
        self.assertEqual(loaded_node.params["strokes"][2]["mode"], "erase")

        # Deep copy check: mutating original does not mutate cloned graph
        cloned = g.clone()
        n_canvas.params["strokes"].clear()
        self.assertEqual(len(cloned.nodes[n_canvas.id].params["strokes"]), 3)


class TestCanvasInteractiveUI(unittest.TestCase):
    def setUp(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()

    def tearDown(self):
        try:
            if hasattr(self, "app") and self.app.worker.is_alive():
                self.app.worker.shutdown()
        except Exception:
            pass
        pygame.quit()

    def _create_app(self, select_canvas: bool = True):
        n_canvas = create_node("Canvas", 100, 100, brush_size=0.08, color=(255, 80, 40))
        n_out = create_node("Output", 340, 100)
        tex = TextureGraph(
            id="t1",
            name="PaintTex",
            width=128,
            height=128,
            nodes={n_canvas.id: n_canvas, n_out.id: n_out},
            selected_node_id=n_canvas.id if select_canvas else n_out.id,
        )
        tex.connect(n_canvas.id, "color", n_out.id, "in")
        proj = Project(name="PaintProj", textures=[tex], active_texture_id="t1")
        self.app = TexturangApp(proj)
        self.app.render_center_viewport()
        self.app.render_right_inspector()
        return self.app, n_canvas, n_out

    def test_paint_stroke_in_viewport_when_canvas_selected(self):
        app, n_canvas, _ = self._create_app(select_canvas=True)
        canvas_rect = app.get_center_canvas_rect()
        self.assertIsNotNone(canvas_rect)

        p1 = (canvas_rect.x + canvas_rect.w // 4, canvas_rect.y + canvas_rect.h // 2)
        p2 = (canvas_rect.x + (canvas_rect.w * 3) // 4, canvas_rect.y + canvas_rect.h // 2)

        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=p1))
        pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=p2, rel=(p2[0] - p1[0], 0), buttons=(1, 0, 0)))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=p2))
        app.run(max_frames=1)

        strokes = n_canvas.params["strokes"]
        self.assertEqual(len(strokes), 1)
        self.assertEqual(strokes[0]["mode"], "paint")
        self.assertAlmostEqual(strokes[0]["size"], 0.08, places=4)
        self.assertEqual(len(strokes[0]["points"]), 2)
        self.assertAlmostEqual(strokes[0]["points"][0][0], 0.25, delta=0.02)
        self.assertAlmostEqual(strokes[0]["points"][1][0], 0.75, delta=0.02)
        # Undo snapshot recorded
        self.assertTrue(len(app.undo_stack) >= 1)
        self.assertEqual(app.undo_stack[-1][1], "Paint Canvas")

        # Verify Ctrl+Z undo restores empty strokes within the active session
        app2, n_canvas2, _ = self._create_app(select_canvas=True)
        canvas_rect2 = app2.get_center_canvas_rect()
        q1 = (canvas_rect2.x + canvas_rect2.w // 4, canvas_rect2.y + canvas_rect2.h // 2)
        q2 = (canvas_rect2.x + (canvas_rect2.w * 3) // 4, canvas_rect2.y + canvas_rect2.h // 2)
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=q1))
        pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=q2, rel=(q2[0] - q1[0], 0), buttons=(1, 0, 0)))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=q2))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_z, unicode="z", mod=pygame.KMOD_CTRL))
        app2.run(max_frames=1)

        restored = app2.project.active_texture.nodes[n_canvas2.id]
        self.assertEqual(len(restored.params["strokes"]), 0)

    def test_rmb_pans_viewport_while_canvas_selected(self):
        app, n_canvas, _ = self._create_app(select_canvas=True)
        canvas_rect = app.get_center_canvas_rect()
        start = canvas_rect.center

        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=start))
        pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=(start[0] + 20, start[1] + 10), rel=(20, 10), buttons=(0, 0, 1)))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=3, pos=(start[0] + 20, start[1] + 10)))
        app.run(max_frames=1)

        self.assertEqual(len(n_canvas.params["strokes"]), 0)
        self.assertEqual(app.preview_pan, [20.0, 10.0])

    def test_lmb_pans_viewport_when_non_canvas_selected(self):
        app, n_canvas, _ = self._create_app(select_canvas=False)
        canvas_rect = app.get_center_canvas_rect()
        start = canvas_rect.center

        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=start))
        pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=(start[0] + 15, start[1] - 5), rel=(15, -5), buttons=(1, 0, 0)))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(start[0] + 15, start[1] - 5)))
        app.run(max_frames=1)

        self.assertEqual(len(n_canvas.params["strokes"]), 0)
        self.assertEqual(app.preview_pan, [15.0, -5.0])

    def test_keyboard_shortcuts_and_clear_undo_stroke(self):
        app, n_canvas, _ = self._create_app(select_canvas=True)
        orig_bs = n_canvas.params["brush_size"]

        # Add two strokes then test undo stroke and clear while worker is live
        n_canvas.params["strokes"] = [
            BrushStroke(points=[(0.2, 0.2)], size=0.05).to_dict(),
            BrushStroke(points=[(0.8, 0.8)], size=0.05).to_dict(),
        ]
        self.assertTrue(app.action_canvas_undo_stroke(n_canvas))
        self.assertEqual(len(n_canvas.params["strokes"]), 1)
        self.assertTrue(app.action_canvas_clear(n_canvas))
        self.assertEqual(len(n_canvas.params["strokes"]), 0)

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHTBRACKET, unicode="]", mod=0))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_e, unicode="e", mod=0))
        app.run(max_frames=1)

        self.assertGreater(n_canvas.params["brush_size"], orig_bs)
        self.assertEqual(app.canvas_brush_mode, "erase")


if __name__ == "__main__":
    unittest.main()
