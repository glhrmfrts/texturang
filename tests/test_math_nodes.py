import math
import unittest
import numpy as np

from texturang.model import TextureGraph
from texturang.nodes import (
    NODE_SPECS,
    create_node,
    evaluate_graph,
    get_node_spec,
    load_node_modules,
)
from texturang.nodes_basic import (
    eval_math_abs,
    eval_math_add,
    eval_math_atan2,
    eval_math_ceil,
    eval_math_clamp,
    eval_math_cos,
    eval_math_div,
    eval_math_exp,
    eval_math_floor,
    eval_math_fract,
    eval_math_generic,
    eval_math_lerp,
    eval_math_log,
    eval_math_max,
    eval_math_min,
    eval_math_mod,
    eval_math_mul,
    eval_math_negate,
    eval_math_pow,
    eval_math_round,
    eval_math_sign,
    eval_math_sin,
    eval_math_smoothstep,
    eval_math_sqrt,
    eval_math_step,
    eval_math_sub,
    eval_math_tan,
)


class TestMathNodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_node_modules()

    def test_all_math_nodes_registered(self):
        """All requested and common math nodes are registered with category 'Math'."""
        expected_types = [
            "MathCos",
            "MathSin",
            "MathTan",
            "MathAdd",
            "MathSub",
            "MathMul",
            "MathDiv",
            "MathPow",
            "MathSqrt",
            "MathAbs",
            "MathMin",
            "MathMax",
            "MathClamp",
            "MathFloor",
            "MathCeil",
            "MathRound",
            "MathSign",
            "MathExp",
            "MathLog",
            "MathMod",
            "MathAtan2",
            "MathNegate",
            "MathFract",
            "MathStep",
            "MathSmoothstep",
            "MathLerp",
            "Math",
        ]
        for tname in expected_types:
            self.assertIn(tname, NODE_SPECS, f"{tname} should be in NODE_SPECS")
            spec = get_node_spec(tname)
            self.assertIsNotNone(spec)
            self.assertEqual(spec.category, "Math")
            self.assertEqual(spec.edition, "basic")
            self.assertTrue(len(spec.outputs) >= 1)

    def test_math_cos_sin_tan(self):
        """Trigonometric nodes compute correct cosine, sine, and tangent with frequency and remap."""
        w, h = 32, 32
        x = np.full((h, w), float(math.pi / 3), dtype=np.float32)

        # Cosine: cos(pi/3) = 0.5
        res_cos = eval_math_cos(w, h, {}, {"in": x})
        np.testing.assert_allclose(res_cos["out"], 0.5, atol=1e-5)

        # Cosine with remap: 0.5 * (cos(pi/3) + 1.0) = 0.5 * 1.5 = 0.75
        res_cos_remap = eval_math_cos(w, h, {"remap_01": True}, {"in": x})
        np.testing.assert_allclose(res_cos_remap["out"], 0.75, atol=1e-5)

        # Sine: sin(pi/6) = 0.5
        x_sin = np.full((h, w), float(math.pi / 6), dtype=np.float32)
        res_sin = eval_math_sin(w, h, {}, {"in": x_sin})
        np.testing.assert_allclose(res_sin["out"], 0.5, atol=1e-5)

        # Tangent: tan(pi/4) = 1.0
        x_tan = np.full((h, w), float(math.pi / 4), dtype=np.float32)
        res_tan = eval_math_tan(w, h, {}, {"in": x_tan})
        np.testing.assert_allclose(res_tan["out"], 1.0, atol=1e-5)

    def test_math_arithmetic_add_sub_mul_div(self):
        """Add, Sub, Mul, Div correctly evaluate scalars and arrays with zero-division safety."""
        w, h = 16, 16
        a = np.full((h, w), 10.0, dtype=np.float32)
        b = np.full((h, w), 2.5, dtype=np.float32)

        res_add = eval_math_add(w, h, {}, {"a": a, "b": b})
        np.testing.assert_allclose(res_add["out"], 12.5)

        res_sub = eval_math_sub(w, h, {}, {"a": a, "b": b})
        np.testing.assert_allclose(res_sub["out"], 7.5)

        res_mul = eval_math_mul(w, h, {}, {"a": a, "b": b})
        np.testing.assert_allclose(res_mul["out"], 25.0)

        res_div = eval_math_div(w, h, {}, {"a": a, "b": b})
        np.testing.assert_allclose(res_div["out"], 4.0)

        # Safe division by zero
        zero_b = np.zeros((h, w), dtype=np.float32)
        res_div_zero = eval_math_div(w, h, {}, {"a": a, "b": zero_b})
        self.assertFalse(np.isnan(res_div_zero["out"]).any())
        self.assertFalse(np.isinf(res_div_zero["out"]).any())
        np.testing.assert_allclose(res_div_zero["out"], 0.0)

    def test_math_pow(self):
        """MathPow handles positive and negative bases and exponents safely without NaNs."""
        w, h = 8, 8
        a = np.full((h, w), 4.0, dtype=np.float32)
        b = np.full((h, w), 0.5, dtype=np.float32)
        res_sqrt_pow = eval_math_pow(w, h, {}, {"a": a, "b": b})
        np.testing.assert_allclose(res_sqrt_pow["out"], 2.0)

        # Negative base with integer power (-2)^3 = -8
        neg_a = np.full((h, w), -2.0, dtype=np.float32)
        exp_3 = np.full((h, w), 3.0, dtype=np.float32)
        res_neg = eval_math_pow(w, h, {}, {"a": neg_a, "b": exp_3})
        np.testing.assert_allclose(res_neg["out"], -8.0)

        # Negative base with fractional power avoids NaN
        res_neg_frac = eval_math_pow(w, h, {}, {"a": neg_a, "b": b})
        self.assertFalse(np.isnan(res_neg_frac["out"]).any())

    def test_common_math_operations(self):
        """Tests MathAbs, MathSqrt, MathMin, MathMax, MathClamp, MathFloor, MathCeil, MathRound, MathSign, MathExp, MathLog, MathMod, MathFract."""
        w, h = 10, 10
        val_neg = np.full((h, w), -4.7, dtype=np.float32)
        val_pos = np.full((h, w), 9.0, dtype=np.float32)

        # Abs
        np.testing.assert_allclose(eval_math_abs(w, h, {}, {"in": val_neg})["out"], 4.7, atol=1e-5)
        # Sqrt
        np.testing.assert_allclose(eval_math_sqrt(w, h, {}, {"in": val_pos})["out"], 3.0)
        # Min & Max
        np.testing.assert_allclose(eval_math_min(w, h, {}, {"a": val_neg, "b": val_pos})["out"], -4.7, atol=1e-5)
        np.testing.assert_allclose(eval_math_max(w, h, {}, {"a": val_neg, "b": val_pos})["out"], 9.0)
        # Clamp
        np.testing.assert_allclose(eval_math_clamp(w, h, {"min_val": 0.0, "max_val": 1.0}, {"in": val_neg})["out"], 0.0)
        np.testing.assert_allclose(eval_math_clamp(w, h, {"min_val": 0.0, "max_val": 1.0}, {"in": val_pos})["out"], 1.0)
        # Floor, Ceil, Round
        x_float = np.full((h, w), 3.7, dtype=np.float32)
        np.testing.assert_allclose(eval_math_floor(w, h, {}, {"in": x_float})["out"], 3.0)
        np.testing.assert_allclose(eval_math_ceil(w, h, {}, {"in": x_float})["out"], 4.0)
        np.testing.assert_allclose(eval_math_round(w, h, {}, {"in": x_float})["out"], 4.0)
        # Sign
        np.testing.assert_allclose(eval_math_sign(w, h, {}, {"in": val_neg})["out"], -1.0)
        np.testing.assert_allclose(eval_math_sign(w, h, {}, {"in": val_pos})["out"], 1.0)
        # Exp & Log
        x_zero = np.zeros((h, w), dtype=np.float32)
        np.testing.assert_allclose(eval_math_exp(w, h, {}, {"in": x_zero})["out"], 1.0)
        x_e = np.full((h, w), float(math.e), dtype=np.float32)
        np.testing.assert_allclose(eval_math_log(w, h, {}, {"in": x_e})["out"], 1.0, atol=1e-5)
        # Mod & Fract
        x_mod = np.full((h, w), 5.75, dtype=np.float32)
        np.testing.assert_allclose(eval_math_mod(w, h, {"value_b": 2.0}, {"a": x_mod})["out"], 1.75, atol=1e-5)
        np.testing.assert_allclose(eval_math_fract(w, h, {}, {"in": x_mod})["out"], 0.75, atol=1e-5)
        # Negate
        np.testing.assert_allclose(eval_math_negate(w, h, {}, {"in": x_mod})["out"], -5.75)

    def test_math_step_smoothstep_lerp_atan2(self):
        """Step, Smoothstep, Lerp, and Atan2 evaluate smoothly without errors."""
        w, h = 8, 8
        x = np.full((h, w), 0.75, dtype=np.float32)
        # Step: x=0.75 >= edge=0.5 -> 1.0
        np.testing.assert_allclose(eval_math_step(w, h, {"edge": 0.5}, {"in": x})["out"], 1.0)
        # Step: x=0.25 < edge=0.5 -> 0.0
        np.testing.assert_allclose(eval_math_step(w, h, {"edge": 0.5}, {"in": np.full((h, w), 0.25, dtype=np.float32)})["out"], 0.0)

        # Smoothstep at midpoint (0.5) is 0.5
        np.testing.assert_allclose(
            eval_math_smoothstep(w, h, {"edge0": 0.0, "edge1": 1.0}, {"in": np.full((h, w), 0.5, dtype=np.float32)})["out"],
            0.5,
            atol=1e-5,
        )

        # Lerp: lerp(10, 20, 0.3) = 13.0
        res_lerp = eval_math_lerp(w, h, {"value_a": 10.0, "value_b": 20.0, "factor": 0.3}, {})
        np.testing.assert_allclose(res_lerp["out"], 13.0, atol=1e-5)

        # Atan2: atan2(1, 1) = pi/4
        res_atan2 = eval_math_atan2(w, h, {"value_y": 1.0, "value_x": 1.0}, {})
        np.testing.assert_allclose(res_atan2["out"], math.pi / 4.0, atol=1e-5)

    def test_math_color_broadcasting(self):
        """Math operations seamlessly broadcast between 2D heightmaps and 3D RGB color arrays."""
        w, h = 16, 16
        col = np.full((h, w, 3), 0.5, dtype=np.float32)
        height = np.full((h, w), 0.2, dtype=np.float32)

        res_add = eval_math_add(w, h, {}, {"a": col, "b": height})
        self.assertEqual(res_add["out"].shape, (h, w, 3))
        np.testing.assert_allclose(res_add["out"], 0.7, atol=1e-5)

        res_mul = eval_math_mul(w, h, {}, {"a": col, "b": height})
        self.assertEqual(res_mul["out"].shape, (h, w, 3))
        np.testing.assert_allclose(res_mul["out"], 0.1, atol=1e-5)

    def test_math_generic_dispatcher(self):
        """Unified Math node correctly dispatches operations."""
        w, h = 16, 16
        res_cos = eval_math_generic(w, h, {"operation": "Cosine", "value_a": 0.0}, {})
        np.testing.assert_allclose(res_cos["out"], 1.0, atol=1e-5)

        res_mul = eval_math_generic(w, h, {"operation": "Multiply", "value_a": 6.0, "value_b": 7.0}, {})
        np.testing.assert_allclose(res_mul["out"], 42.0, atol=1e-5)

    def test_in_texture_graph(self):
        """Math nodes evaluate correctly in a full TextureGraph pipeline."""
        g = TextureGraph(id="math_test", name="MathTest", width=32, height=32)
        n_grad = create_node("Gradient", 0, 0, mode="Linear X")
        n_sin = create_node("MathSin", 150, 0, frequency=float(2.0 * math.pi), remap_01=True)
        n_add = create_node("MathAdd", 300, 0, value_b=0.1)
        n_out = create_node("Output", 450, 0)

        for n in (n_grad, n_sin, n_add, n_out):
            g.add_node(n)

        g.connect(n_grad.id, "out", n_sin.id, "in")
        g.connect(n_sin.id, "out", n_add.id, "a")
        g.connect(n_add.id, "out", n_out.id, "in")

        rgb_bytes, w, h, previews, _ = evaluate_graph(g.to_dict())
        self.assertEqual((w, h), (32, 32))
        self.assertEqual(len(rgb_bytes), 32 * 32 * 3)
        self.assertIn(n_sin.id, previews)
        self.assertIn(n_add.id, previews)


if __name__ == "__main__":
    unittest.main()
