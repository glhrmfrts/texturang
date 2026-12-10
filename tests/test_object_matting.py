import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pygame

from texturang.model import Project, TextureGraph
from texturang.nodes import NODE_SPECS, create_node, evaluate_graph, get_node_spec
from texturang.nodes_basic import eval_object_matting
from texturang.ui import TexturangApp


def _build_minimal_matte_onnx_bytes() -> bytes:
    """
    Builds a minimal valid ONNX model (IR v7, opset 11) in raw protobuf wire format
    without requiring the `onnx` authoring package.
    Graph:
      input:  "input"  float32 [1, 3, H, W]
      node:   ReduceMean(axes=[1], keepdims=1) -> "output" float32 [1, 1, H, W]
      output: "output" float32 [1, 1, H, W]
    So a bright foreground pixel (1,1,1) yields matte=1.0, and a dark pixel (0,0,0) yields matte=0.0.
    """

    def _varint(val: int) -> bytes:
        out = bytearray()
        while val > 0x7F:
            out.append((val & 0x7F) | 0x80)
            val >>= 7
        out.append(val & 0x7F)
        return bytes(out)

    def _field_varint(field_num: int, val: int) -> bytes:
        return _varint((field_num << 3) | 0) + _varint(val)

    def _field_bytes(field_num: int, data: bytes) -> bytes:
        return _varint((field_num << 3) | 2) + _varint(len(data)) + data

    def _field_str(field_num: int, text: str) -> bytes:
        return _field_bytes(field_num, text.encode("utf-8"))

    def _dim_param(param_name: str) -> bytes:
        return _field_str(2, param_name)

    def _dim_value(val: int) -> bytes:
        return _field_varint(1, val)

    def _tensor_type_proto(elem_type: int, dims: list[bytes]) -> bytes:
        shape_proto = b"".join(_field_bytes(1, d) for d in dims)
        tensor_type = _field_varint(1, elem_type) + _field_bytes(2, shape_proto)
        return _field_bytes(1, tensor_type)

    def _value_info(name: str, elem_type: int, dims: list[bytes]) -> bytes:
        return _field_str(1, name) + _field_bytes(2, _tensor_type_proto(elem_type, dims))

    # AttributeProto: name="axes", type=INTS (7), ints=[1]
    attr_axes = (
        _field_str(1, "axes")
        + _field_varint(20, 7)
        + _field_varint(8, 1)
    )
    # AttributeProto: name="keepdims", type=INT (2), i=1
    attr_keepdims = (
        _field_str(1, "keepdims")
        + _field_varint(20, 2)
        + _field_varint(3, 1)
    )

    # NodeProto: ReduceMean("input") -> "output"
    node_proto = (
        _field_str(1, "input")
        + _field_str(2, "output")
        + _field_str(3, "reduce_mean_node")
        + _field_str(4, "ReduceMean")
        + _field_bytes(5, attr_axes)
        + _field_bytes(5, attr_keepdims)
    )

    in_vi = _value_info(
        "input",
        1,  # FLOAT
        [_dim_value(1), _dim_value(3), _dim_param("H"), _dim_param("W")],
    )
    out_vi = _value_info(
        "output",
        1,  # FLOAT
        [_dim_value(1), _dim_value(1), _dim_param("H"), _dim_param("W")],
    )

    # GraphProto
    graph_proto = (
        _field_bytes(1, node_proto)
        + _field_str(2, "MatteGraph")
        + _field_bytes(11, in_vi)
        + _field_bytes(12, out_vi)
    )

    # OperatorSetIdProto: domain="", version=11
    opset_proto = _field_str(1, "") + _field_varint(2, 11)

    # ModelProto: ir_version=7, graph=graph_proto, opset_import=opset_proto
    model_proto = (
        _field_varint(1, 7)
        + _field_bytes(7, graph_proto)
        + _field_bytes(8, opset_proto)
    )
    return model_proto


class TestObjectMattingNode(unittest.TestCase):
    def setUp(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.onnx_path = Path(self.temp_dir.name) / "test_matting.onnx"
        self.onnx_path.write_bytes(_build_minimal_matte_onnx_bytes())

    def tearDown(self):
        self.temp_dir.cleanup()
        pygame.quit()

    def test_node_spec_registration_and_defaults(self):
        """ObjectMatting node is registered with expected inputs, params, and outputs."""
        self.assertIn("ObjectMatting", NODE_SPECS)
        spec = get_node_spec("ObjectMatting")
        self.assertIsNotNone(spec)

        input_names = [p.name for p in spec.inputs]
        self.assertIn("in", input_names)
        self.assertIn("bg_color", input_names)

        param_map = {p.name: p for p in spec.params}
        self.assertIn("model_path", param_map)
        self.assertEqual(param_map["model_path"].param_type, "file_path")
        self.assertIn("bg_color", param_map)
        self.assertEqual(param_map["bg_color"].param_type, "color")
        self.assertEqual(param_map["bg_color"].default, (0, 0, 0))

        output_names = [p.name for p in spec.outputs]
        self.assertIn("out", output_names)
        self.assertIn("mask", output_names)

    def test_onnx_matting_default_black_background(self):
        """When neither input bg_color nor custom param bg_color is provided, background defaults to black."""
        w, h = 16, 16
        # Left half is white (1, 1, 1) -> matte = 1.0 (foreground)
        # Right half is black (0, 0, 0) -> matte = 0.0 (background)
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:, : w // 2, :] = 1.0

        res = eval_object_matting(
            w, h, {"model_path": str(self.onnx_path)}, {"in": img}
        )
        out = res["out"]
        mask = res["mask"]
        self.assertEqual(out.shape, (h, w, 3))
        self.assertEqual(mask.shape, (h, w))
        np.testing.assert_allclose(mask[:, : w // 2], 1.0, atol=1e-4)
        np.testing.assert_allclose(mask[:, w // 2 :], 0.0, atol=1e-4)
        # Foreground (left half) remains white (1, 1, 1)
        np.testing.assert_allclose(out[:, : w // 2, :], 1.0, atol=1e-4)
        # Background (right half) is filled with default black (0, 0, 0)
        np.testing.assert_allclose(out[:, w // 2 :, :], 0.0, atol=1e-4)

    def test_onnx_matting_parameter_bg_color_fallback(self):
        """When input bg_color is not connected, parameter bg_color is used to fill background."""
        w, h = 16, 16
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:, : w // 2, :] = 1.0  # Foreground on left

        res = eval_object_matting(
            w,
            h,
            {"model_path": str(self.onnx_path), "bg_color": (255, 0, 128)},
            {"in": img},
        )
        out = res["out"]
        # Foreground is white
        np.testing.assert_allclose(out[:, : w // 2, :], 1.0, atol=1e-4)
        # Background is (255, 0, 128) / 255
        expected_bg = np.array([1.0, 0.0, 128.0 / 255.0], dtype=np.float32)
        np.testing.assert_allclose(
            out[:, w // 2 :, :],
            np.broadcast_to(expected_bg, (h, w // 2, 3)),
            atol=1e-3,
        )

    def test_onnx_matting_input_bg_color_overrides_parameter(self):
        """When input bg_color is connected, it takes precedence over parameter bg_color."""
        w, h = 16, 16
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:, : w // 2, :] = 1.0

        input_bg = np.zeros((h, w, 3), dtype=np.float32)
        input_bg[:, :, 1] = 1.0  # Pure green input BG

        res = eval_object_matting(
            w,
            h,
            {"model_path": str(self.onnx_path), "bg_color": (255, 0, 0)},
            {"in": img, "bg_color": input_bg},
        )
        out = res["out"]
        # Foreground is white
        np.testing.assert_allclose(out[:, : w // 2, :], 1.0, atol=1e-4)
        # Background is pure green (from input_bg), not red (from param)
        expected_green = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(
            out[:, w // 2 :, :],
            np.broadcast_to(expected_green, (h, w // 2, 3)),
            atol=1e-4,
        )

    def test_evaluate_graph_with_object_matting_node(self):
        """Full TextureGraph evaluation with ObjectMatting node and ConstantColor input."""
        g = TextureGraph(id="tex_mat", name="MattingTest", width=32, height=32)
        n_circle = create_node(
            "DrawCircle",
            0,
            0,
            cx=0.5,
            cy=0.5,
            radius=0.35,
            filled=True,
            fill_color=(255, 255, 255),
            outline_width=0,
        )
        n_bg = create_node("ConstantColor", 0, 120, color=(0, 128, 255))
        n_mat = create_node(
            "ObjectMatting",
            200,
            60,
            model_path=str(self.onnx_path),
            bg_color=(255, 0, 0),
        )
        n_out = create_node("Output", 400, 60)

        for n in (n_circle, n_bg, n_mat, n_out):
            g.add_node(n)

        g.connect(n_circle.id, "out", n_mat.id, "in")
        g.connect(n_bg.id, "out", n_mat.id, "bg_color")
        g.connect(n_mat.id, "out", n_out.id, "in")

        rgb_bytes, w, h, previews, _ = evaluate_graph(g.to_dict())
        arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3))

        # Center pixel (inside white circle) should be white (255, 255, 255)
        np.testing.assert_array_equal(arr[h // 2, w // 2], [255, 255, 255])
        # Corner pixel (outside circle, background) should be filled with input n_bg (0, 128, 255)
        np.testing.assert_array_equal(arr[0, 0], [0, 128, 255])

    def test_ui_inspector_onnx_file_browser(self):
        """Inspector renders ONNX model file browser and invokes native file dialog with *.onnx filter."""
        g = TextureGraph(id="t1", name="Tex1", width=32, height=32)
        n_mat = create_node("ObjectMatting", 20, 20)
        g.add_node(n_mat)
        g.selected_node_id = n_mat.id

        proj = Project(name="TestProj", textures=[g])
        app = TexturangApp(proj)
        try:
            buttons, sliders = app.render_right_inspector()
            self.assertGreater(len(buttons), 0)

            with patch.object(
                app, "_run_native_file_dialog", return_value=str(self.onnx_path)
            ) as mock_dialog:
                # Find and invoke the Browse button callback -> opens Asset Picker dialog
                for rect, cb in buttons:
                    if rect.width == 68 and rect.height == 24:
                        cb()
                        break

                self.assertIsNotNone(app.asset_picker_state)
                picker_btns = app.render_asset_picker_modal()
                ext_cb = next(
                    cb for _, cb in picker_btns if "_use_external_file_cb" in cb.__qualname__
                )
                ext_cb()

                mock_dialog.assert_called_once()
                _, kwargs = mock_dialog.call_args
                self.assertEqual(kwargs["filetypes"][0], ("ONNX Model Files", "*.onnx"))
                self.assertEqual(n_mat.params["model_path"], str(self.onnx_path))
        finally:
            app.worker.shutdown()


if __name__ == "__main__":
    unittest.main()
