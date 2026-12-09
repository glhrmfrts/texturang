from __future__ import annotations

from pathlib import Path
import unittest
import numpy as np

from texturang.model import Project
from texturang.nodes import NODE_SPECS, evaluate_graph, get_node_spec, load_node_modules


NEW_HOSPITAL_PAID_NODES = (
    "HospitalTileWall",
    "HospitalCeilingGrid",
    "HospitalDoorPanel",
    "HospitalMonitorScreen",
)


class TestHospitalPaidNodesAndProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_node_modules(include_paid=True)

    def test_hospital_nodes_registered_as_paid(self) -> None:
        for name in NEW_HOSPITAL_PAID_NODES:
            spec = get_node_spec(name)
            self.assertIsNotNone(spec, f"Missing node spec for {name}")
            self.assertEqual(spec.edition, "paid", f"Node {name} must be in paid edition")
            self.assertIn(name, NODE_SPECS)

    def test_hospital_paid_nodes_evaluate_cleanly(self) -> None:
        cases = [
            ("HospitalTileWall", {"style": "CorridorTiled", "tile_cols": 10}),
            ("HospitalTileWall", {"style": "PediatricMural", "damage": 0.6}),
            ("HospitalTileWall", {"style": "OperatingTiled", "tile_cols": 12}),
            ("HospitalCeilingGrid", {"style": "AcousticStained", "cols": 4, "rows": 4}),
            ("HospitalCeilingGrid", {"style": "CableBreach", "breach_ratio": 0.3}),
            ("HospitalCeilingGrid", {"style": "CableTendrils", "cable_density": 12}),
            ("HospitalDoorPanel", {"style": "SingleWardDoor"}),
            ("HospitalDoorPanel", {"style": "DoubleOperatingDoor"}),
            ("HospitalDoorPanel", {"style": "ElevatorCautionDoors", "caution_tape": True}),
            ("HospitalMonitorScreen", {"style": "VitalECGGlitch"}),
            ("HospitalMonitorScreen", {"style": "MRIDiagnosticScan"}),
            ("HospitalMonitorScreen", {"style": "StaticCracked"}),
        ]
        for node_type, override_params in cases:
            with self.subTest(node_type=node_type, params=override_params):
                spec = get_node_spec(node_type)
                self.assertIsNotNone(spec)
                params = {p.name: p.default for p in spec.params}
                params.update(override_params)
                for size in (64, 256):
                    res = spec.evaluator(size, size, params, {})
                    self.assertIn("out", res)
                    arr = res["out"]
                    self.assertEqual(arr.shape, (size, size, 3))
                    self.assertEqual(arr.dtype, np.float32)
                    self.assertGreaterEqual(float(arr.min()), 0.0)
                    self.assertLessEqual(float(arr.max()), 1.0)
                    self.assertGreater(float(arr.std()), 0.01)

    def test_hospital_project_loads_validates_and_evaluates(self) -> None:
        proj_path = Path(__file__).resolve().parent.parent / "projects" / "Hospital.txproj"
        self.assertTrue(proj_path.exists(), f"Expected project file at {proj_path}")

        proj = Project.load_from_file(proj_path)
        self.assertEqual(proj.name, "Hospital")
        self.assertGreaterEqual(len(proj.palettes), 5)
        self.assertGreaterEqual(len(proj.textures), 24)
        self.assertGreaterEqual(len(proj.render_jobs), 1)

        palettes_raw = [p.to_dict() for p in proj.palettes]
        subgraphs_raw = [s.to_dict() for s in proj.textures if s.is_subgraph]
        for tex in proj.textures:
            if tex.is_subgraph:
                continue
            with self.subTest(texture=tex.full_path):
                for node in tex.nodes.values():
                    self.assertIsNotNone(
                        get_node_spec(node.node_type),
                        f"Unknown node {node.node_type} in {tex.name}",
                    )
                for conn in tex.connections:
                    fn = tex.nodes[conn.from_node_id]
                    tn = tex.nodes[conn.to_node_id]
                    fs = get_node_spec(fn.node_type)
                    ts = get_node_spec(tn.node_type)
                    self.assertIsNotNone(fs)
                    self.assertIsNotNone(ts)
                    self.assertIn(conn.from_port, {p.name for p in fs.outputs})
                    self.assertIn(conn.to_port, {p.name for p in ts.inputs})

                gdict = tex.to_dict()
                gdict["palettes"] = palettes_raw
                gdict["subgraphs"] = subgraphs_raw
                rgb_bytes, w, h, _, _ = evaluate_graph(
                    gdict, preview_size=32, override_width=128, override_height=128
                )
                self.assertEqual((w, h), (128, 128))
                self.assertIn(len(rgb_bytes), (128 * 128 * 3, 128 * 128 * 4))

    def test_hospital_psx_project_loads_validates_and_evaluates(self) -> None:
        proj_path = Path(__file__).resolve().parent.parent / "projects" / "HospitalPSX.txproj"
        self.assertTrue(proj_path.exists(), f"Expected PSX project file at {proj_path}")

        proj = Project.load_from_file(proj_path)
        self.assertEqual(proj.name, "HospitalPSX")
        self.assertGreaterEqual(len(proj.palettes), 5)
        self.assertGreaterEqual(len(proj.textures), 24)
        self.assertGreaterEqual(len(proj.render_jobs), 1)

        palettes_raw = [p.to_dict() for p in proj.palettes]
        subgraphs_raw = [s.to_dict() for s in proj.textures if s.is_subgraph]
        for tex in proj.textures:
            if tex.is_subgraph:
                continue
            with self.subTest(texture=tex.full_path):
                self.assertLessEqual(tex.width, 256)
                self.assertLessEqual(tex.height, 256)
                gdict = tex.to_dict()
                gdict["palettes"] = palettes_raw
                gdict["subgraphs"] = subgraphs_raw
                rgb_bytes, w, h, _, _ = evaluate_graph(gdict, preview_size=32)
                self.assertEqual((w, h), (tex.width, tex.height))
                arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(h, w, -1)[:, :, :3]
                unique_colors = int(np.unique(arr.reshape(-1, 3), axis=0).shape[0])
                self.assertLessEqual(unique_colors, 32)


if __name__ == "__main__":
    unittest.main()
