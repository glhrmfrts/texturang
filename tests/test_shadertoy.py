import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pygame

from texturang.model import Project, TextureGraph
from texturang.nodes import NODE_SPECS, create_node, evaluate_graph, get_node_spec, load_node_modules
from texturang.ui import TexturangApp


class TestShaderToyNode(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()
        load_node_modules()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()
        pygame.quit()

    def test_shadertoy_registered_in_basic_nodes(self) -> None:
        spec = get_node_spec("ShaderToy")
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec.type_name, "ShaderToy")
        self.assertEqual(spec.edition, "basic")
        self.assertIn("ShaderToy", NODE_SPECS)

        in_names = [p.name for p in spec.inputs]
        self.assertIn("iChannel0", in_names)
        self.assertIn("iChannel1", in_names)
        self.assertIn("iChannel2", in_names)
        self.assertIn("iChannel3", in_names)

        out_names = [p.name for p in spec.outputs]
        self.assertIn("out", out_names)
        self.assertIn("alpha", out_names)
        self.assertIn("height", out_names)

    def test_shadertoy_evaluates_glsl_file_and_forwards_itime(self) -> None:
        shader_file = self.temp_path / "time_shader.glsl"
        shader_file.write_text(
            """
            void mainImage( out vec4 fragColor, in vec2 fragCoord )
            {
                vec2 uv = fragCoord / iResolution.xy;
                float r = clamp(iTime * 0.2, 0.0, 1.0);
                float g = uv.x;
                float b = uv.y;
                fragColor = vec4(r, g, b, 1.0);
            }
            """,
            encoding="utf-8",
        )

        st_node = create_node("ShaderToy", 0.0, 0.0, path=str(shader_file))
        out_node = create_node("Output", 200.0, 0.0)
        graph = TextureGraph(
            id="tex_st",
            name="ShaderToyTex",
            width=32,
            height=32,
            time=0.0,
            nodes={st_node.id: st_node, out_node.id: out_node},
        )
        graph.connect(st_node.id, "out", out_node.id, "color")

        # Evaluate at graph.time = 1.0 -> r = 0.2
        graph.time = 1.0
        rgb_bytes_1, w, h, _, _ = evaluate_graph(graph.to_dict())
        arr_1 = np.frombuffer(rgb_bytes_1, dtype=np.uint8).reshape((h, w, 3)).astype(np.float32) / 255.0
        self.assertAlmostEqual(float(arr_1[:, :, 0].mean()), 0.2, delta=0.02)

        # Evaluate at graph.time = 4.0 -> r = 0.8
        graph.time = 4.0
        rgb_bytes_2, _, _, _, _ = evaluate_graph(graph.to_dict())
        arr_2 = np.frombuffer(rgb_bytes_2, dtype=np.uint8).reshape((h, w, 3)).astype(np.float32) / 255.0
        self.assertAlmostEqual(float(arr_2[:, :, 0].mean()), 0.8, delta=0.02)

    def test_shadertoy_ichannel0_input(self) -> None:
        shader_file = self.temp_path / "channel_shader.glsl"
        shader_file.write_text(
            """
            void mainImage( out vec4 fragColor, in vec2 fragCoord )
            {
                vec2 uv = fragCoord / iResolution.xy;
                vec4 c0 = texture(iChannel0, uv);
                fragColor = vec4(1.0 - c0.rgb, 1.0);
            }
            """,
            encoding="utf-8",
        )

        col_node = create_node("ConstantColor", 0.0, 0.0, color=(255, 0, 64))
        st_node = create_node("ShaderToy", 150.0, 0.0, path=str(shader_file))
        out_node = create_node("Output", 300.0, 0.0)
        graph = TextureGraph(
            id="tex_ch",
            name="ChannelTex",
            width=16,
            height=16,
            nodes={col_node.id: col_node, st_node.id: st_node, out_node.id: out_node},
        )
        graph.connect(col_node.id, "out", st_node.id, "iChannel0")
        graph.connect(st_node.id, "out", out_node.id, "color")

        rgb_bytes, w, h, _, _ = evaluate_graph(graph.to_dict())
        arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3)).astype(np.float32) / 255.0
        self.assertAlmostEqual(float(arr[:, :, 0].mean()), 0.0, delta=0.02)
        self.assertAlmostEqual(float(arr[:, :, 1].mean()), 1.0, delta=0.02)
        self.assertAlmostEqual(float(arr[:, :, 2].mean()), 1.0 - (64.0 / 255.0), delta=0.02)

    def test_ui_file_browser_and_live_file_change_rebuild(self) -> None:
        shader_file = self.temp_path / "live_edit.glsl"
        shader_file.write_text(
            """
            void mainImage( out vec4 fragColor, in vec2 fragCoord )
            {
                fragColor = vec4(1.0, 0.0, 0.0, 1.0);
            }
            """,
            encoding="utf-8",
        )

        st_node = create_node("ShaderToy", 0.0, 0.0)
        out_node = create_node("Output", 200.0, 0.0)
        tex = TextureGraph(
            id="tex_live",
            name="LiveShader",
            width=32,
            height=32,
            nodes={st_node.id: st_node, out_node.id: out_node},
            selected_node_id=st_node.id,
        )
        tex.connect(st_node.id, "out", out_node.id, "color")
        proj = Project(name="ShaderProj", textures=[tex], active_texture_id=tex.id)

        app = TexturangApp(proj)
        try:
            # 1. Select the GLSL file using the Inspector's Browse... button
            insp_btns, _ = app.render_right_inspector()
            self.assertGreaterEqual(len(insp_btns), 2)
            browse_cb = insp_btns[1][1]

            with patch.object(app, "_run_native_file_dialog", return_value=str(shader_file)) as mock_dlg:
                with patch.object(app, "_request_texture_rebuild", wraps=app._request_texture_rebuild) as mock_rebuild:
                    browse_cb()
                    self.assertIsNotNone(app.asset_picker_state)
                    picker_btns = app.render_asset_picker_modal()
                    ext_cb = next(
                        cb for _, cb in picker_btns if "_use_external_file_cb" in cb.__qualname__
                    )
                    ext_cb()
                    mock_dlg.assert_called_once()
                    self.assertEqual(st_node.params["path"], str(shader_file))
                    mock_rebuild.assert_called_once()

            # 2. Modify the GLSL file on disk and verify automatic rebuild trigger
            rev_before = tex.revision
            shader_file.write_text(
                """
                void mainImage( out vec4 fragColor, in vec2 fragCoord )
                {
                    fragColor = vec4(0.0, 1.0, 0.0, 1.0);
                }
                """,
                encoding="utf-8",
            )

            with patch.object(app, "_request_texture_rebuild", wraps=app._request_texture_rebuild) as mock_rebuild2:
                rebuilt_ids = app.poll_watched_files()
                self.assertIn(tex.id, rebuilt_ids)
                self.assertGreater(tex.revision, rev_before)
                mock_rebuild2.assert_called_once_with(tex, fast_preview_first=False)

            # Verify re-evaluating the graph produces the updated green color
            rgb_bytes, w, h, _, _ = evaluate_graph(tex.to_dict())
            arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3)).astype(np.float32) / 255.0
            self.assertAlmostEqual(float(arr[:, :, 0].mean()), 0.0, delta=0.02)
            self.assertAlmostEqual(float(arr[:, :, 1].mean()), 1.0, delta=0.02)
        finally:
            app.worker.shutdown()


if __name__ == "__main__":
    unittest.main()
