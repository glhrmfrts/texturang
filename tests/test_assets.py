import base64
import io
import json
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pygame
from PIL import Image

from texturang.basic_nodes._common import load_cached_image, load_cached_onnx_session
from texturang.headless import render_project_headless
from texturang.model import (
    ASSET_KINDS,
    Project,
    ProjectAsset,
    ProjectRenderJob,
    TextureGraph,
    collect_referenced_asset_ids,
    infer_asset_kind,
    is_asset_url,
    make_asset_url,
    parse_asset_url,
)
from texturang.nodes import create_node, evaluate_graph
from texturang.ui import TexturangApp


def _make_png_bytes(color=(255, 64, 32, 255), size=(16, 16)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGBA", size, color)
    img.save(buf, format="PNG")
    return buf.getvalue()


def _find_system_ttf() -> Path | None:
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for cand in ("arial.ttf", "segoeui.ttf", "consola.ttf", "times.ttf"):
        p = win_fonts / cand
        if p.is_file():
            return p
    for base in (Path("/usr/share/fonts"), Path("/Library/Fonts")):
        if base.is_dir():
            for p in base.rglob("*.ttf"):
                return p
    return None


class TestProjectAssetModel(unittest.TestCase):
    def test_asset_url_helpers_and_kind_inference(self):
        aid = str(uuid.uuid4())
        url = make_asset_url(aid)
        self.assertEqual(url, f"asset://{aid}")
        self.assertTrue(is_asset_url(url))
        self.assertEqual(parse_asset_url(url), aid)
        self.assertFalse(is_asset_url("C:/textures/brick.png"))
        self.assertIsNone(parse_asset_url("C:/textures/brick.png"))
        self.assertIsNone(parse_asset_url("asset://"))

        self.assertEqual(infer_asset_kind("brick.png"), "image")
        self.assertEqual(infer_asset_kind("gothic.TTF"), "font")
        self.assertEqual(infer_asset_kind("effect.glsl"), "text")
        self.assertEqual(infer_asset_kind("notes.txt"), "text")
        self.assertEqual(infer_asset_kind("u2net.onnx"), "binary")
        self.assertEqual(infer_asset_kind("payload.bin"), "binary")

    def test_txproj_base64_roundtrip_and_backward_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_file = tmp_dir / "sample.png"
            png_bytes = _make_png_bytes((20, 180, 90, 255), (24, 24))
            img_file.write_bytes(png_bytes)

            shader_file = tmp_dir / "plasma.glsl"
            shader_text = "void mainImage(out vec4 fragColor, in vec2 fragCoord) { fragColor = vec4(1.0, 0.0, 0.0, 1.0); }"
            shader_file.write_text(shader_text, encoding="utf-8")

            bin_file = tmp_dir / "model.onnx"
            bin_bytes = b"\x08\x07\x12\x04test\x00\xff\xab"
            bin_file.write_bytes(bin_bytes)

            proj = Project(name="AssetRoundtrip")
            a_img = proj.import_asset_from_file(img_file)
            a_txt = proj.import_asset_from_file(shader_file)
            a_bin = proj.import_asset_from_file(bin_file)

            # Verify valid UUIDs
            for a in (a_img, a_txt, a_bin):
                parsed_uuid = uuid.UUID(a.id)
                self.assertEqual(str(parsed_uuid), a.id)

            self.assertEqual(a_img.kind, "image")
            self.assertEqual(a_txt.kind, "text")
            self.assertEqual(a_bin.kind, "binary")

            # Add graph referencing asset via asset://<uuid>
            g = TextureGraph(id="t1", name="Tex1", width=32, height=32)
            n_img = create_node("ReadImage", 50, 50, path=a_img.asset_url)
            n_out = create_node("Output", 250, 50)
            g.add_node(n_img)
            g.add_node(n_out)
            g.connect(n_img.id, "out", n_out.id, "in")
            proj.add_texture(g)

            txproj_path = tmp_dir / "project.txproj"
            proj.save_to_file(txproj_path)

            # Inspect JSON directly to confirm base64 embedding
            raw_json = json.loads(txproj_path.read_text(encoding="utf-8"))
            self.assertIn("assets", raw_json)
            self.assertEqual(len(raw_json["assets"]), 3)
            img_entry = next(x for x in raw_json["assets"] if x["id"] == a_img.id)
            self.assertEqual(img_entry["content"], base64.b64encode(png_bytes).decode("ascii"))

            # Reload and verify all bytes and references survive
            loaded = Project.load_from_file(txproj_path)
            self.assertEqual(len(loaded.assets), 3)
            self.assertEqual(loaded.get_asset(a_img.asset_url).get_bytes(), png_bytes)
            self.assertEqual(loaded.get_asset(a_txt.id).get_text(), shader_text)
            self.assertEqual(loaded.get_asset(a_bin.id).get_bytes(), bin_bytes)
            self.assertEqual(loaded.get_asset_usage_count(a_img.id), 1)
            self.assertEqual(loaded.get_asset_usage_count(a_txt.id), 0)

            # Legacy .txproj without "assets" loads cleanly
            raw_json.pop("assets", None)
            raw_json.pop("active_asset_id", None)
            legacy_path = tmp_dir / "legacy.txproj"
            legacy_path.write_text(json.dumps(raw_json), encoding="utf-8")
            legacy_proj = Project.load_from_file(legacy_path)
            self.assertEqual(legacy_proj.assets, [])

    def test_import_project_merges_assets_and_remaps_colliding_uuids(self):
        shared_id = str(uuid.uuid4())
        p1 = Project(name="Target")
        a1 = ProjectAsset.from_bytes(b"original-bytes", "a.bin", kind="binary", asset_id=shared_id)
        p1.add_asset(a1)

        p2 = Project(name="Imported")
        a2 = ProjectAsset.from_bytes(b"different-bytes", "b.bin", kind="binary", asset_id=shared_id)
        p2.add_asset(a2)
        g2 = TextureGraph(id="t_imp", name="ImpTex", width=32, height=32)
        n_mat = create_node("ObjectMatting", 50, 50, model_path=a2.asset_url)
        n_out = create_node("Output", 200, 50)
        g2.add_node(n_mat)
        g2.add_node(n_out)
        p2.add_texture(g2)

        imported_graphs = p1.import_project(p2)
        self.assertEqual(len(p1.assets), 2)
        self.assertEqual(len(imported_graphs), 1)
        imp_node = next(n for n in imported_graphs[0].nodes.values() if n.node_type == "ObjectMatting")
        remapped_id = parse_asset_url(imp_node.params["model_path"])
        self.assertIsNotNone(remapped_id)
        self.assertNotEqual(remapped_id, shared_id)
        self.assertEqual(p1.get_asset(remapped_id).get_bytes(), b"different-bytes")


class TestAssetNodeEvaluation(unittest.TestCase):
    def test_read_image_evaluates_embedded_asset_and_external_file(self):
        red_bytes = _make_png_bytes((240, 20, 30, 255), (16, 16))
        asset = ProjectAsset.from_bytes(red_bytes, "red.png", kind="image")

        g = TextureGraph(id="t_img", name="RedImg", width=32, height=32)
        n_img = create_node("ReadImage", 40, 40, path=asset.asset_url)
        n_out = create_node("Output", 220, 40)
        g.add_node(n_img)
        g.add_node(n_out)
        g.connect(n_img.id, "out", n_out.id, "in")

        gdict = g.to_dict()
        gdict["assets"] = [asset.to_dict()]
        rgb_bytes, w, h, _, _ = evaluate_graph(gdict)
        arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3))
        self.assertGreater(int(arr[:, :, 0].mean()), 220)
        self.assertLess(int(arr[:, :, 1].mean()), 40)
        self.assertLess(int(arr[:, :, 2].mean()), 50)

        # Compatibility: external disk file path still works
        with tempfile.TemporaryDirectory() as tmp:
            ext_path = Path(tmp) / "blue.png"
            ext_path.write_bytes(_make_png_bytes((15, 30, 245, 255), (16, 16)))
            n_img.params["path"] = str(ext_path)
            rgb_ext, w2, h2, _, _ = evaluate_graph(g.to_dict())
            arr2 = np.frombuffer(rgb_ext, dtype=np.uint8).reshape((h2, w2, 3))
            self.assertGreater(int(arr2[:, :, 2].mean()), 220)
            self.assertLess(int(arr2[:, :, 0].mean()), 40)

    def test_subgraph_input_and_call_subgraph_resolve_embedded_asset(self):
        green_bytes = _make_png_bytes((20, 230, 40, 255), (16, 16))
        asset = ProjectAsset.from_bytes(green_bytes, "green.png", kind="image")

        # Direct preview of SubGraphInput using asset:// template_path
        sub = TextureGraph(id="sub_1", name="Sub1", width=32, height=32, is_subgraph=True)
        n_in = create_node("SubGraphInput", 20, 20, template_path=asset.asset_url)
        n_out = create_node("SubGraphOutput", 220, 20)
        sub.add_node(n_in)
        sub.add_node(n_out)
        sub.connect(n_in.id, "color", n_out.id, "color")

        sdict = sub.to_dict()
        sdict["assets"] = [asset.to_dict()]
        rgb_bytes, w, h, _, _ = evaluate_graph(sdict)
        arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3))
        self.assertGreater(int(arr[:, :, 1].mean()), 210)

        # Also test a ReadImage inside a SubGraph invoked by CallSubGraph
        sub2 = TextureGraph(id="sub_2", name="SubReadImg", width=32, height=32, is_subgraph=True)
        s2_in = create_node("SubGraphInput", 20, 20)
        s2_img = create_node("ReadImage", 140, 20, path=asset.asset_url)
        s2_out = create_node("SubGraphOutput", 280, 20)
        sub2.add_node(s2_in)
        sub2.add_node(s2_img)
        sub2.add_node(s2_out)
        sub2.connect(s2_img.id, "out", s2_out.id, "color")

        caller = TextureGraph(id="tex_caller", name="Caller", width=32, height=32)
        c_call = create_node("CallSubGraph", 50, 50, subgraph_id=sub2.id)
        c_out = create_node("Output", 240, 50)
        caller.add_node(c_call)
        caller.add_node(c_out)
        caller.connect(c_call.id, "color", c_out.id, "in")

        cdict = caller.to_dict()
        cdict["subgraphs"] = [sub2.to_dict()]
        ref_ids = collect_referenced_asset_ids([cdict, sub2.to_dict()])
        self.assertIn(asset.id, ref_ids)
        cdict["assets"] = [asset.to_dict()]
        rgb_c, wc, hc, _, _ = evaluate_graph(cdict)
        arr_c = np.frombuffer(rgb_c, dtype=np.uint8).reshape((hc, wc, 3))
        self.assertGreater(int(arr_c[:, :, 1].mean()), 210)

    def test_draw_text_evaluates_embedded_font_asset(self):
        ttf_path = _find_system_ttf()
        if ttf_path is None:
            self.skipTest("No system TTF font available to embed for test")

        font_asset = ProjectAsset.from_file(ttf_path, kind="font")
        g = TextureGraph(id="t_txt", name="TextTex", width=256, height=128)
        n_txt = create_node(
            "DrawText",
            40,
            40,
            text="ASSET",
            font="Custom File",
            font_path=font_asset.asset_url,
            size=160,
            fill_color=(255, 255, 255),
        )
        n_out = create_node("Output", 220, 40)
        g.add_node(n_txt)
        g.add_node(n_out)
        g.connect(n_txt.id, "out", n_out.id, "in")

        gdict = g.to_dict()
        gdict["assets"] = [font_asset.to_dict()]
        rgb_bytes, w, h, _, _ = evaluate_graph(gdict)
        arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3))
        # White text pixels must be rendered onto the black canvas
        self.assertGreater(int(arr.max()), 220)
        self.assertGreater(int((arr[:, :, 0] > 180).sum()), 100)

        # Verify pixel-for-pixel match with loading the same TTF via external file path
        n_txt.params["font_path"] = str(ttf_path)
        rgb_ext, w2, h2, _, _ = evaluate_graph(g.to_dict())
        self.assertEqual((w, h), (w2, h2))
        self.assertEqual(rgb_bytes, rgb_ext)

    def test_shadertoy_evaluates_embedded_text_asset(self):
        glsl_src = """
        void mainImage(out vec4 fragColor, in vec2 fragCoord) {
            fragColor = vec4(0.1, 0.95, 0.2, 1.0);
        }
        """
        shader_asset = ProjectAsset.from_bytes(
            glsl_src.encode("utf-8"), "solid_green.glsl", kind="text"
        )
        g = TextureGraph(id="t_sh", name="ShaderTex", width=32, height=32)
        n_sh = create_node("ShaderToy", 40, 40, path=shader_asset.asset_url)
        n_out = create_node("Output", 220, 40)
        g.add_node(n_sh)
        g.add_node(n_out)
        g.connect(n_sh.id, "out", n_out.id, "in")

        gdict = g.to_dict()
        gdict["assets"] = [shader_asset.to_dict()]
        rgb_bytes, w, h, _, _ = evaluate_graph(gdict)
        arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3))
        # Check either GLSL succeeded (bright green) or fallback if no OpenGL context
        self.assertEqual(arr.shape, (32, 32, 3))
        from texturang.basic_nodes.shadertoy import _load_shader_source

        loaded_src = _load_shader_source(
            {"path": shader_asset.asset_url, "_assets": {shader_asset.id: shader_asset}}
        )
        self.assertIsNotNone(loaded_src)
        self.assertIn("0.95", loaded_src)

    def test_onnx_binary_asset_loads_bytes_via_onnxruntime(self):
        fake_onnx = b"fake-onnx-model-bytes-12345"
        bin_asset = ProjectAsset.from_bytes(fake_onnx, "matting.onnx", kind="binary")
        mock_sess = MagicMock()
        mock_ort = MagicMock()
        mock_ort.InferenceSession.return_value = mock_sess

        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            sess = load_cached_onnx_session(bin_asset.asset_url, assets={bin_asset.id: bin_asset})

        self.assertIs(sess, mock_sess)
        mock_ort.InferenceSession.assert_called_once_with(
            fake_onnx, providers=["CPUExecutionProvider"]
        )

    def test_headless_render_uses_embedded_assets(self):
        magenta_bytes = _make_png_bytes((235, 25, 220, 255), (16, 16))
        asset = ProjectAsset.from_bytes(magenta_bytes, "magenta.png", kind="image")

        proj = Project(name="HeadlessAssetProj")
        proj.add_asset(asset)
        g = TextureGraph(id="t_hl", name="EmbeddedTex", width=32, height=32)
        n_img = create_node("ReadImage", 40, 40, path=asset.asset_url)
        n_out = create_node("Output", 200, 40)
        g.add_node(n_img)
        g.add_node(n_out)
        g.connect(n_img.id, "out", n_out.id, "in")
        proj.add_texture(g)
        proj.add_render_job(ProjectRenderJob(name="ExportAll", texture_ids=[g.id], output_format="PNG"))

        with tempfile.TemporaryDirectory() as tmp:
            count = render_project_headless(proj, output_dir=tmp, verbose=False)
            self.assertEqual(count, 1)
            out_png = Path(tmp) / "HeadlessAssetProj" / "EmbeddedTex.png"
            self.assertTrue(out_png.is_file())
            with Image.open(out_png) as img:
                px = img.convert("RGB").getpixel((16, 16))
                self.assertGreater(px[0], 210)
                self.assertLess(px[1], 45)
                self.assertGreater(px[2], 200)


class TestAssetsUIAndBrowsePicker(unittest.TestCase):
    def setUp(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()

    def tearDown(self):
        try:
            if hasattr(self, "app") and hasattr(self.app, "worker"):
                self.app.worker.shutdown()
        except Exception:
            pass
        pygame.quit()

    def _make_app(self, node_type="ReadImage"):
        nd = create_node(node_type, 80, 80)
        out = create_node("Output", 260, 80)
        tex = TextureGraph(
            id="t1",
            name="TestTex",
            width=64,
            height=64,
            nodes={nd.id: nd, out.id: out},
            selected_node_id=nd.id,
        )
        proj = Project(name="UIAssetProj", textures=[tex], active_texture_id="t1")
        self.app = TexturangApp(proj)
        return self.app, nd

    def test_topbar_has_assets_button_and_opens_assets_modal(self):
        app, _ = self._make_app()
        captured_labels = []
        orig_draw_btn = app.draw_button

        def spy_draw_button(rect, label, *args, **kwargs):
            captured_labels.append(label)
            return orig_draw_btn(rect, label, *args, **kwargs)

        with patch.object(app, "draw_button", side_effect=spy_draw_button):
            tb_btns = app.render_toolbar()

        self.assertIn("Assets", captured_labels)
        assets_cb = next((cb for _, cb in tb_btns if cb == app.action_open_assets_modal), None)
        self.assertIsNotNone(assets_cb)

        self.assertFalse(app.assets_modal_open)
        assets_cb()
        self.assertTrue(app.assets_modal_open)

        # Render modal empty and with all 4 asset kinds
        app.render_assets_modal()
        with tempfile.TemporaryDirectory() as tmp:
            p_img = Path(tmp) / "tile.png"
            p_img.write_bytes(_make_png_bytes((100, 150, 200, 255)))
            p_txt = Path(tmp) / "wave.glsl"
            p_txt.write_text("void mainImage(out vec4 c, in vec2 p){c=vec4(1.0);}", encoding="utf-8")
            p_bin = Path(tmp) / "net.onnx"
            p_bin.write_bytes(b"\x01\x02\x03\x04\x05\x06")

            a_img = app.action_import_asset(p_img)
            a_txt = app.action_import_asset(p_txt)
            a_bin = app.action_import_asset(p_bin)
            self.assertEqual(len(app.project.assets), 3)

            for a in (a_img, a_txt, a_bin):
                app.project.active_asset_id = a.id
                btns = app.render_assets_modal()
                self.assertGreater(len(btns), 0)

            # Rename asset via commit_text_edit
            app.text_edit = ("asset_name", a_img.id, "RenamedTile.png")
            app.commit_text_edit(apply_changes=True)
            self.assertEqual(app.project.get_asset(a_img.id).name, "RenamedTile.png")

            # Replace asset keeps same UUID
            p_img2 = Path(tmp) / "tile_v2.png"
            new_png = _make_png_bytes((10, 250, 10, 255))
            p_img2.write_bytes(new_png)
            self.assertTrue(app.action_replace_asset(a_img.id, p_img2))
            self.assertEqual(app.project.get_asset(a_img.id).get_bytes(), new_png)

            # Export asset back to disk
            exp_path = Path(tmp) / "exported.png"
            self.assertTrue(app.action_export_asset(a_img.id, exp_path))
            self.assertEqual(exp_path.read_bytes(), new_png)

            # Delete asset + Undo restores it
            self.assertTrue(app.action_delete_asset(a_bin.id))
            self.assertEqual(len(app.project.assets), 2)
            app.action_undo()
            self.assertEqual(len(app.project.assets), 3)
            self.assertIsNotNone(app.project.get_asset(a_bin.id))

    def test_browse_dialog_select_embedded_asset_saves_asset_url(self):
        app, node = self._make_app("ReadImage")
        img_asset = ProjectAsset.from_bytes(_make_png_bytes((200, 100, 50, 255)), "albedo.png", kind="image")
        app.project.add_asset(img_asset)

        insp_btns, _ = app.render_right_inspector()
        browse_cb = next((cb for _, cb in insp_btns if "_browse_param_cb" in cb.__qualname__), None)
        self.assertIsNotNone(browse_cb)

        browse_cb()
        self.assertIsNotNone(app.asset_picker_state)
        self.assertEqual(app.asset_picker_state["expected_kind"], "image")

        picker_btns = app.render_asset_picker_modal()
        use_sel_cb = next((cb for _, cb in picker_btns if "_use_selected_asset_cb" in cb.__qualname__), None)
        self.assertIsNotNone(use_sel_cb)
        use_sel_cb()

        self.assertIsNone(app.asset_picker_state)
        self.assertEqual(node.params["path"], f"asset://{img_asset.id}")

        # Inspector renders cleanly for embedded asset URL
        app.render_right_inspector()

    def test_browse_dialog_use_external_file_saves_regular_path(self):
        app, node = self._make_app("DrawText")
        insp_btns, _ = app.render_right_inspector()
        browse_cb = next((cb for _, cb in insp_btns if "_browse_param_cb" in cb.__qualname__), None)
        self.assertIsNotNone(browse_cb)

        browse_cb()
        self.assertIsNotNone(app.asset_picker_state)
        self.assertEqual(app.asset_picker_state["expected_kind"], "font")

        picker_btns = app.render_asset_picker_modal()
        ext_cb = next((cb for _, cb in picker_btns if "_use_external_file_cb" in cb.__qualname__), None)
        self.assertIsNotNone(ext_cb)

        with patch.object(app, "_run_native_file_dialog", return_value="C:/Fonts/CustomGothic.ttf"):
            ext_cb()

        self.assertIsNone(app.asset_picker_state)
        self.assertEqual(node.params["font_path"], "C:/Fonts/CustomGothic.ttf")

    def test_poll_watched_files_ignores_asset_urls(self):
        app, node = self._make_app("ShaderToy")
        sh_asset = ProjectAsset.from_bytes(b"void mainImage(out vec4 c, in vec2 p){c=vec4(1.0);}", "test.glsl", kind="text")
        app.project.add_asset(sh_asset)
        node.params["path"] = sh_asset.asset_url

        rebuilt = app.poll_watched_files(trigger_rebuild=False)
        self.assertEqual(rebuilt, [])
        self.assertEqual(app._watched_file_states, {})

    def test_import_asset_only_project_shows_warning_dialog_and_imports_on_yes(self):
        app, _ = self._make_app("ReadImage")
        self.assertEqual(len(app.project.assets), 0)

        with tempfile.TemporaryDirectory() as tmp:
            asset_proj_path = Path(tmp) / "assets_pack.txproj"
            asset_only = Project(name="AssetPack", textures=[])
            a1 = ProjectAsset.from_bytes(_make_png_bytes((20, 40, 220, 255)), "sky.png", kind="image")
            a2 = ProjectAsset.from_bytes(b"hello shader", "notes.txt", kind="text")
            asset_only.add_asset(a1)
            asset_only.add_asset(a2)
            asset_only.save_to_file(asset_proj_path)

            # 1. Trigger Import Project -> opens warning dialog, does not import yet
            with patch.object(app, "_run_native_file_dialog", return_value=str(asset_proj_path)):
                app.action_import_project()

            self.assertIsNotNone(app.confirm_dialog_state)
            self.assertIn("ASSET-ONLY", app.confirm_dialog_state["title"])
            self.assertEqual(len(app.project.assets), 0)

            # 2. Pressing 'No' closes dialog without importing
            dlg_btns = app.render_confirm_dialog()
            no_cb = next((cb for _, cb in dlg_btns if "_confirm_no_cb" in cb.__qualname__), None)
            self.assertIsNotNone(no_cb)
            no_cb()
            self.assertIsNone(app.confirm_dialog_state)
            self.assertEqual(len(app.project.assets), 0)

            # 3. Trigger Import Project again and press 'Yes' -> imports the assets
            with patch.object(app, "_run_native_file_dialog", return_value=str(asset_proj_path)):
                app.action_import_project()
            self.assertIsNotNone(app.confirm_dialog_state)

            dlg_btns = app.render_confirm_dialog()
            yes_cb = next((cb for _, cb in dlg_btns if "_confirm_yes_cb" in cb.__qualname__), None)
            self.assertIsNotNone(yes_cb)
            yes_cb()

            self.assertIsNone(app.confirm_dialog_state)
            self.assertEqual(len(app.project.assets), 2)
            self.assertIsNotNone(app.project.get_asset(a1.id))
            self.assertIsNotNone(app.project.get_asset(a2.id))

            # Undo reverts the asset-only import
            app.action_undo()
            self.assertEqual(len(app.project.assets), 0)

            # 4. Completely empty project (0 textures, 0 assets) does not open dialog
            empty_path = Path(tmp) / "empty.txproj"
            Project(name="EmptyProj", textures=[]).save_to_file(empty_path)
            with patch.object(app, "_run_native_file_dialog", return_value=str(empty_path)):
                app.action_import_project()
            self.assertIsNone(app.confirm_dialog_state)
            self.assertEqual(len(app.project.assets), 0)


if __name__ == "__main__":
    unittest.main()
