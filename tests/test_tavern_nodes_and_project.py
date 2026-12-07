from __future__ import annotations

from pathlib import Path
import unittest
import numpy as np

from texturang.model import Project
from texturang.nodes import NODE_SPECS, evaluate_graph, get_node_spec, load_node_modules


NEW_TAVERN_PAID_NODES = (
    "StaggeredWoodPlanks",
    "HalfTimberPlaster",
    "MedievalTimberPanel",
    "RoundTimberTabletop",
    "WovenTavernRug",
    "TavernWindowMullion",
    "TavernNoticeBoard",
)


class TestTavernPaidNodesAndProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_node_modules(include_paid=True)

    def test_new_tavern_nodes_registered_as_paid(self) -> None:
        for name in NEW_TAVERN_PAID_NODES:
            spec = get_node_spec(name)
            self.assertIsNotNone(spec, f"Missing node spec for {name}")
            self.assertEqual(spec.edition, "paid", f"Node {name} must be in paid edition")
            self.assertIn(name, NODE_SPECS)

    def test_new_tavern_paid_nodes_evaluate_cleanly(self) -> None:
        cases = [
            ("StaggeredWoodPlanks", {"orientation": "Vertical", "planks": 8}),
            ("StaggeredWoodPlanks", {"orientation": "Horizontal", "planks": 6}),
            ("HalfTimberPlaster", {"style": "Wainscoted"}),
            ("HalfTimberPlaster", {"style": "CrossBraced"}),
            ("HalfTimberPlaster", {"style": "VerticalStuds"}),
            ("HalfTimberPlaster", {"style": "PlasterOnly"}),
            ("MedievalTimberPanel", {"style": "CrateZBrace"}),
            ("MedievalTimberPanel", {"style": "PaneledDoor"}),
            ("MedievalTimberPanel", {"style": "CabinetFront"}),
            ("RoundTimberTabletop", {"planks": 6, "mug_rings": 3}),
            ("WovenTavernRug", {"style": "HearthStriped", "fringe_sides": "TopBottom"}),
            ("WovenTavernRug", {"style": "GothicBorder", "fringe_sides": "None"}),
            ("WovenTavernRug", {"style": "SimpleDoormat", "fringe_sides": "LeftRight"}),
            ("TavernWindowMullion", {"style": "Grid"}),
            ("TavernWindowMullion", {"style": "DiamondLead"}),
            ("TavernNoticeBoard", {"paper_count": 7}),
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

    def test_tavern_project_loads_validates_and_evaluates(self) -> None:
        proj_path = Path(__file__).resolve().parent.parent / "projects" / "Tavern.txproj"
        self.assertTrue(proj_path.exists(), f"Expected project file at {proj_path}")

        proj = Project.load_from_file(proj_path)
        self.assertEqual(proj.name, "Tavern")
        self.assertGreaterEqual(len(proj.palettes), 5)
        self.assertGreaterEqual(len(proj.textures), 20)
        self.assertGreaterEqual(len(proj.render_jobs), 1)

        palettes_raw = [p.to_dict() for p in proj.palettes]
        for tex in proj.textures:
            with self.subTest(texture=tex.name):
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
                rgb_bytes, w, h, _, _ = evaluate_graph(
                    gdict, preview_size=32, override_width=128, override_height=128
                )
                self.assertEqual((w, h), (128, 128))
                self.assertIn(len(rgb_bytes), (128 * 128 * 3, 128 * 128 * 4))


if __name__ == "__main__":
    unittest.main()
