from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from texturang.model import Project, TextureGraph
from texturang.nodes import (
    NODE_SPECS,
    create_node,
    create_starter_project,
    evaluate_graph,
    load_node_modules,
)
from texturang.ui import TexturangApp


class TestSubgraphs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        load_node_modules()

    def test_subgraph_node_specs_and_ports(self) -> None:
        self.assertIn("SubGraphInput", NODE_SPECS)
        self.assertIn("SubGraphOutput", NODE_SPECS)
        self.assertIn("CallSubGraph", NODE_SPECS)

        in_spec = NODE_SPECS["SubGraphInput"]
        self.assertEqual([p.name for p in in_spec.inputs], [])
        self.assertEqual([p.name for p in in_spec.outputs], ["color", "mask"])
        self.assertEqual([p.label for p in in_spec.outputs], ["Color", "Mask"])
        self.assertTrue(any(p.name == "template_path" for p in in_spec.params))

        out_spec = NODE_SPECS["SubGraphOutput"]
        self.assertEqual([p.name for p in out_spec.inputs], ["color", "mask"])
        self.assertEqual([p.label for p in out_spec.inputs], ["Color", "Mask"])
        self.assertEqual([p.name for p in out_spec.outputs], [])

        call_spec = NODE_SPECS["CallSubGraph"]
        self.assertEqual([p.name for p in call_spec.inputs], ["color", "mask"])
        self.assertEqual([p.label for p in call_spec.inputs], ["Color", "Mask"])
        self.assertEqual([p.name for p in call_spec.outputs], ["color", "mask"])
        self.assertEqual([p.label for p in call_spec.outputs], ["Color", "Mask"])
        self.assertTrue(
            any(p.name == "subgraph_id" and p.param_type == "subgraph_ref" for p in call_spec.params)
        )

    def test_graph_invariants_cannot_add_or_delete_terminal_nodes(self) -> None:
        # 1. Top-level graph: has Output, cannot delete Output, cannot add SubGraphInput/SubGraphOutput
        top = TextureGraph(id="top_1", name="Top Graph", width=64, height=64, is_subgraph=False)
        out_node = create_node("Output", 200, 80, "Final Output")
        top.add_node(out_node)
        self.assertIsNotNone(top.get_output_node())

        # Cannot add SubGraphInput, SubGraphOutput, or a second Output to top-level graph
        with self.assertRaises(ValueError):
            top.add_node(create_node("SubGraphInput", 20, 80))
        with self.assertRaises(ValueError):
            top.add_node(create_node("SubGraphOutput", 300, 80))
        with self.assertRaises(ValueError):
            top.add_node(create_node("Output", 350, 80))
        self.assertIsNone(top.get_subgraph_input_node())
        self.assertIsNone(top.get_subgraph_output_node())

        # Cannot delete Output
        self.assertFalse(top.remove_node(out_node.id))
        self.assertIn(out_node.id, top.nodes)

        # 2. Subgraph: has SubGraphInput + SubGraphOutput, cannot delete them, cannot add Output
        sub = TextureGraph(id="sub_1", name="My Subgraph", width=64, height=64, is_subgraph=True)
        s_in = create_node("SubGraphInput", 40, 80)
        s_out = create_node("SubGraphOutput", 300, 80)
        sub.add_node(s_in)
        sub.add_node(s_out)
        self.assertIsNotNone(sub.get_subgraph_input_node())
        self.assertIsNotNone(sub.get_subgraph_output_node())

        # Cannot add Output or duplicate SubGraphInput/SubGraphOutput
        with self.assertRaises(ValueError):
            sub.add_node(create_node("Output", 400, 80))
        with self.assertRaises(ValueError):
            sub.add_node(create_node("SubGraphInput", 60, 120))
        with self.assertRaises(ValueError):
            sub.add_node(create_node("SubGraphOutput", 320, 120))
        self.assertEqual(len(sub.nodes), 2)

        # Cannot delete SubGraphInput or SubGraphOutput
        self.assertFalse(sub.remove_node(s_in.id))
        self.assertFalse(sub.remove_node(s_out.id))
        self.assertEqual(len(sub.nodes), 2)

        # Serialization roundtrip preserves is_subgraph and enforces invariants
        roundtripped = TextureGraph.from_dict(sub.to_dict())
        self.assertTrue(roundtripped.is_subgraph)
        self.assertIsNotNone(roundtripped.get_subgraph_input_node())
        self.assertIsNotNone(roundtripped.get_subgraph_output_node())
        self.assertEqual(len([n for n in roundtripped.nodes.values() if n.node_type == "Output"]), 0)

    def test_subgraph_input_checker_fallback_and_template_image(self) -> None:
        sub = TextureGraph(id="sub_preview", name="Preview Sub", width=64, height=64, is_subgraph=True)
        s_in = create_node("SubGraphInput", 40, 80)
        s_out = create_node("SubGraphOutput", 280, 80)
        sub.add_node(s_in)
        sub.add_node(s_out)
        sub.connect(s_in.id, "color", s_out.id, "color")
        sub.connect(s_in.id, "mask", s_out.id, "mask")

        # 1. No template_path -> checker fallback
        rgb_bytes, w, h, _, _ = evaluate_graph(sub.to_dict())
        self.assertEqual((w, h), (64, 64))
        arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(h, w, 3)
        # Checker has two distinct brightness tiles
        self.assertGreater(float(arr.max() - arr.min()), 20.0)

        # 2. With template_path -> uses template image
        with tempfile.TemporaryDirectory() as tmpdir:
            tpl_path = Path(tmpdir) / "template.png"
            solid_red = np.zeros((32, 32, 3), dtype=np.uint8)
            solid_red[:, :] = (220, 30, 45)
            Image.fromarray(solid_red, mode="RGB").save(tpl_path)

            s_in.params["template_path"] = str(tpl_path)
            rgb_bytes_tpl, w2, h2, _, _ = evaluate_graph(sub.to_dict())
            arr_tpl = np.frombuffer(rgb_bytes_tpl, dtype=np.uint8).reshape(h2, w2, 3)
            self.assertAlmostEqual(float(arr_tpl[:, :, 0].mean()), 220.0, delta=2.0)
            self.assertAlmostEqual(float(arr_tpl[:, :, 1].mean()), 30.0, delta=2.0)
            self.assertAlmostEqual(float(arr_tpl[:, :, 2].mean()), 45.0, delta=2.0)

    def test_call_subgraph_passes_color_and_mask_and_returns_results(self) -> None:
        # Build a subgraph that inverts both Color and Mask
        sub = TextureGraph(id="sub_fx", name="Invert Color & Mask", width=64, height=64, is_subgraph=True)
        s_in = create_node("SubGraphInput", 40, 80)
        n_inv_col = create_node("Invert", 200, 60)
        n_inv_mask = create_node("Invert", 200, 140)
        s_out = create_node("SubGraphOutput", 380, 80)
        sub.add_node(s_in)
        sub.add_node(n_inv_col)
        sub.add_node(n_inv_mask)
        sub.add_node(s_out)
        sub.connect(s_in.id, "color", n_inv_col.id, "in")
        sub.connect(n_inv_col.id, "out", s_out.id, "color")
        sub.connect(s_in.id, "mask", n_inv_mask.id, "in")
        sub.connect(n_inv_mask.id, "out", s_out.id, "mask")

        # Build a caller top-level graph that calls `sub_fx`
        caller = TextureGraph(id="tex_main", name="Main Texture", width=64, height=64, is_subgraph=False)
        n_col = create_node("ConstantColor", 40, 40, color=(50, 100, 150))
        n_msk = create_node("ConstantValue", 40, 160, value=0.2)
        n_call = create_node("CallSubGraph", 220, 80, subgraph_id=sub.id)
        n_out = create_node("Output", 420, 80)
        caller.add_node(n_col)
        caller.add_node(n_msk)
        caller.add_node(n_call)
        caller.add_node(n_out)
        caller.connect(n_col.id, "out", n_call.id, "color")
        caller.connect(n_msk.id, "out", n_call.id, "mask")
        caller.connect(n_call.id, "color", n_out.id, "in")

        gdict = caller.to_dict()
        gdict["subgraphs"] = [sub.to_dict()]
        rgb_bytes, w, h, _, _ = evaluate_graph(gdict)
        arr_col = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(h, w, 3)
        # Input color (50, 100, 150) inverted -> (205, 155, 105)
        self.assertAlmostEqual(float(arr_col[:, :, 0].mean()), 205.0, delta=2.0)
        self.assertAlmostEqual(float(arr_col[:, :, 1].mean()), 155.0, delta=2.0)
        self.assertAlmostEqual(float(arr_col[:, :, 2].mean()), 105.0, delta=2.0)

        # Now connect CallSubGraph's 'mask' output to Output to verify mask was inverted (1.0 - 0.2 = 0.8)
        caller.connect(n_call.id, "mask", n_out.id, "in")
        gdict2 = caller.to_dict()
        gdict2["subgraphs"] = [sub.to_dict()]
        rgb_bytes_m, _, _, _, _ = evaluate_graph(gdict2)
        arr_m = np.frombuffer(rgb_bytes_m, dtype=np.uint8).reshape(h, w, 3)
        self.assertAlmostEqual(float(arr_m.mean()) / 255.0, 0.8, places=1)

    def test_ui_graphs_header_and_plus_sub_button(self) -> None:
        proj = create_starter_project()
        app = TexturangApp(project=proj, headless=False)
        try:
            rendered_titles = []
            orig_font = app.font_bold

            class _FontSpy:
                def __init__(self, f):
                    self._f = f

                def render(self, text, *args, **kwargs):
                    rendered_titles.append(text)
                    return self._f.render(text, *args, **kwargs)

                def __getattr__(self, name):
                    return getattr(self._f, name)

            app.font_bold = _FontSpy(orig_font)
            with patch.object(app, "draw_button", wraps=app.draw_button) as mock_btn:
                tree_btns, _ = app.render_left_texture_tree()
                self.assertIn("Graphs", rendered_titles)
                self.assertNotIn("PROJECT TREE", rendered_titles)

                btn_labels = [call.args[1] for call in mock_btn.call_args_list if len(call.args) >= 2]
                self.assertIn("+Sub", btn_labels)
                self.assertIn("+Tex", btn_labels)
            app.font_bold = orig_font

            # Clicking +Sub action creates a valid subgraph with SubGraphInput and SubGraphOutput
            initial_count = len(app.project.textures)
            sub_graph = app.action_add_new_subgraph()
            self.assertEqual(len(app.project.textures), initial_count + 1)
            self.assertTrue(sub_graph.is_subgraph)
            self.assertIsNotNone(sub_graph.get_subgraph_input_node())
            self.assertIsNotNone(sub_graph.get_subgraph_output_node())
            self.assertEqual(len([n for n in sub_graph.nodes.values() if n.node_type == "Output"]), 0)

            # Verify SubGraphInput and SubGraphOutput cannot be spawned via spawn_node_by_type
            self.assertIsNone(app.spawn_node_by_type("SubGraphInput"))
            self.assertIsNone(app.spawn_node_by_type("SubGraphOutput"))
        finally:
            app.worker.shutdown()

    def test_subgraphs_excluded_from_render_jobs_and_visible_non_interactive_in_ui(self) -> None:
        from texturang.headless import resolve_render_jobs

        proj = create_starter_project()
        proj.textures = proj.textures[:1]
        proj.textures[0].folder = ""
        proj.folders = []
        proj.selected_folder = ""
        app = TexturangApp(project=proj, headless=False)
        try:
            sub = app.action_add_new_subgraph()
            sub.name = "MyHelperSubgraph"

            # 1. Opening Render Jobs modal creates default job with only top-level graphs
            app.action_open_render_jobs_modal()
            self.assertTrue(app.render_jobs_modal_open)
            job = app.project.render_jobs[0]
            self.assertNotIn(sub.id, job.texture_ids)

            # Even if sub.id is manually forced into job.texture_ids, get_target_textures excludes it
            job.texture_ids.append(sub.id)
            targets = job.get_target_textures(app.project)
            self.assertTrue(all(not t.is_subgraph for t in targets))
            self.assertNotIn(sub, targets)

            # 2. Folder selection state and toggle ignore subgraphs
            job.texture_ids.clear()
            app.project.toggle_folder_selection(job, "", recursive=True)
            self.assertNotIn(sub.id, job.texture_ids)
            state, sel_c, tot_c = app.project.get_folder_selection_state("", job.texture_ids, recursive=True)
            self.assertEqual( state, "checked" )
            self.assertEqual(tot_c, sum(1 for t in app.project.textures if not t.is_subgraph))

            # 3. Headless resolve_render_jobs refuses to match subgraph by name or id as stand-alone
            self.assertEqual(resolve_render_jobs(app.project, sub.id), [])
            self.assertEqual(resolve_render_jobs(app.project, sub.name), [])

            # 4. In Render Jobs UI modal, the subgraph is rendered with "Subgraph (Not stand-alone)"
            #    and has no interactive toggle callback
            rendered_sm_texts = []
            orig_sm = app.font_sm

            class _FontSmSpy:
                def __init__(self, f):
                    self._f = f

                def render(self, text, *args, **kwargs):
                    rendered_sm_texts.append(text)
                    return self._f.render(text, *args, **kwargs)

                def __getattr__(self, name):
                    return getattr(self._f, name)

            app.font_sm = _FontSmSpy(orig_sm)
            rj_buttons = app.render_render_jobs_modal()
            app.font_sm = orig_sm

            self.assertTrue(any("MyHelperSubgraph" in t for t in rendered_sm_texts))
            self.assertIn("Subgraph (Not stand-alone)", rendered_sm_texts)

            # Executing all tree & selection callbacks in rj_buttons must never add sub.id to job.texture_ids
            mrect = app.rect_render_jobs_modal
            tree_area = mrect.inflate(0, 0)
            job.texture_ids.clear()
            for brect, cb in rj_buttons:
                # Only click buttons in the upper half of the right column (Select All + Tree rows)
                if brect.x > mrect.x + 280 and brect.bottom < mrect.y + 320:
                    cb()
                    self.assertNotIn(
                        sub.id,
                        job.texture_ids,
                        "Subgraph was interactively added to Render Job via UI button callback!",
                    )
        finally:
            app.worker.shutdown()

    def test_tree_right_click_context_menu_and_make_subgraph_from_this(self) -> None:
        from texturang.ui import ACCENT_GREEN, ACCENT_RED

        proj = create_starter_project()
        proj.textures = proj.textures[:1]
        top_tex = proj.textures[0]
        top_tex.folder = ""
        proj.folders = []
        proj.selected_folder = ""

        app = TexturangApp(project=proj, headless=False)
        try:
            rendered_ctx_items = []
            orig_bold = app.font_bold

            class _FontBoldSpy:
                def __init__(self, f):
                    self._f = f

                def render(self, text, antialias, color, *args, **kwargs):
                    rendered_ctx_items.append((text, color))
                    return self._f.render(text, antialias, color, *args, **kwargs)

                def __getattr__(self, name):
                    return getattr(self._f, name)

            # 1. Open tree context menu on a top-level graph
            app.open_tree_context_menu(80, 120, top_tex.id)
            self.assertIsNotNone(app.tree_context_menu)

            app.font_bold = _FontBoldSpy(orig_bold)
            ctx_buttons = app.render_tree_context_menu()
            app.font_bold = orig_bold

            self.assertEqual(len(ctx_buttons), 3)
            self.assertEqual(
                [label for label, _ in rendered_ctx_items],
                ["Make Sub-Graph From This", "Copy", "Delete"],
            )
            self.assertEqual(rendered_ctx_items[0][1], ACCENT_GREEN)
            self.assertEqual(rendered_ctx_items[2][1], ACCENT_RED)

            # 2. Invoke "Make Sub-Graph From This" callback (first button)
            orig_non_output_count = sum(
                1 for n in top_tex.nodes.values() if n.node_type != "Output"
            )
            ctx_buttons[0][1]()
            self.assertIsNone(app.tree_context_menu)
            self.assertEqual(len(app.project.textures), 2)

            created_sub = app.project.textures[-1]
            self.assertTrue(created_sub.is_subgraph)
            self.assertEqual(
                [n for n in created_sub.nodes.values() if n.node_type == "Output"], []
            )
            self.assertIsNotNone(created_sub.get_subgraph_input_node())
            self.assertIsNotNone(created_sub.get_subgraph_output_node())
            sub_non_terminal_count = sum(
                1
                for n in created_sub.nodes.values()
                if n.node_type not in ("SubGraphInput", "SubGraphOutput")
            )
            self.assertEqual(sub_non_terminal_count, orig_non_output_count)
            # Connection that previously went to Output 'in' now connects to SubGraphOutput 'color'
            sub_out = created_sub.get_subgraph_output_node()
            assert sub_out is not None
            self.assertTrue(
                any(
                    c.to_node_id == sub_out.id and c.to_port == "color"
                    for c in created_sub.connections
                )
            )

            # 3. Open tree context menu on the newly created subgraph -> only "Copy" and "Delete"
            rendered_ctx_items.clear()
            app.open_tree_context_menu(80, 180, created_sub.id)
            app.font_bold = _FontBoldSpy(orig_bold)
            sub_ctx_buttons = app.render_tree_context_menu()
            app.font_bold = orig_bold

            self.assertEqual(len(sub_ctx_buttons), 2)
            self.assertEqual(
                [label for label, _ in rendered_ctx_items],
                ["Copy", "Delete"],
            )

            # 4. Test "Copy" and "Delete" from the context menu
            sub_ctx_buttons[0][1]()  # Copy
            self.assertEqual(len(app.project.textures), 3)
            copied_sub = app.project.textures[-1]
            self.assertTrue(copied_sub.is_subgraph)

            app.open_tree_context_menu(80, 220, copied_sub.id)
            del_ctx_buttons = app.render_tree_context_menu()
            del_ctx_buttons[1][1]()  # Delete
            self.assertEqual(len(app.project.textures), 2)
            self.assertNotIn(copied_sub.id, [t.id for t in app.project.textures])
        finally:
            app.worker.shutdown()


if __name__ == "__main__":
    unittest.main()
