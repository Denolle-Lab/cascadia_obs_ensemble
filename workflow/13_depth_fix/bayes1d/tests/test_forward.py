"""Forward operator: exact layered first arrivals against analytic formulas and an independent implementation.

Run: python -m unittest discover -s tests -v   (from workflow/13_depth_fix/bayes1d)
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bayes1d.forward import first_arrival  # noqa: E402

PLUGIN_LIB = Path("/home/mdenolle/wt_agents_v1/plugins/seismo-agents/lib")


def two_layer(h, v1, v2, D, zs):
    """Analytic first arrival, receiver at the surface of layer 1 (thickness h), source at zs (in layer 1 or 2)."""
    if zs <= h:
        direct = np.hypot(D, zs) / v1
        head = D / v2 + (2 * h - zs) * np.sqrt(1 / v1 ** 2 - 1 / v2 ** 2)
        xc = (2 * h - zs) * v1 / np.sqrt(v2 ** 2 - v1 ** 2)
        return min(direct, head) if D >= xc else direct
    # source in layer 2: direct ray through both layers by bisection on p (independent of the code's Newton)
    lo, hi = 0.0, 1.0 / v2
    for _ in range(200):
        p = 0.5 * (lo + hi)
        X = h * p * v1 / np.sqrt(1 - (p * v1) ** 2) + (zs - h) * p * v2 / np.sqrt(1 - (p * v2) ** 2)
        lo, hi = (p, hi) if X < D else (lo, p)
    return h / (v1 * np.sqrt(1 - (p * v1) ** 2)) + (zs - h) / (v2 * np.sqrt(1 - (p * v2) ** 2))


class TestForward(unittest.TestCase):
    def test_half_space(self):
        rng = np.random.default_rng(1)
        D = rng.uniform(0, 150, 500)
        zs = rng.uniform(0, 30, 500)
        zr = rng.uniform(-2, 3, 500)
        T = first_arrival([0.0], [6.2], D, zs, zr)
        np.testing.assert_allclose(T, np.hypot(D, zs - zr) / 6.2, rtol=0, atol=1e-9)

    def test_two_layer_analytic(self):
        rng = np.random.default_rng(2)
        for _ in range(300):
            h, v1 = rng.uniform(0.2, 8), rng.uniform(1.5, 6)
            v2 = v1 + rng.uniform(0.2, 3)
            D, zs = rng.uniform(0, 150), rng.uniform(0, 20)
            T = first_arrival([0.0, h], [v1, v2], [D], [zs], [0.0])[0]
            self.assertAlmostEqual(T, two_layer(h, v1, v2, D, zs), places=7)

    def test_reciprocity(self):
        rng = np.random.default_rng(3)
        b = np.array([0.0, 0.4, 2.0, 6.5, 12.0])
        v = np.array([1.8, 4.5, 6.3, 5.8, 8.0])                 # low-velocity zone at 6.5-12 km
        D = rng.uniform(0, 150, 300)
        za, zb = rng.uniform(-1, 20, 300), rng.uniform(-1, 20, 300)
        np.testing.assert_allclose(first_arrival(b, v, D, za, zb), first_arrival(b, v, D, zb, za), atol=1e-10)

    def test_no_head_wave_on_top_of_lvz(self):
        b = np.array([0.0, 3.0])
        v = np.array([6.0, 4.0])                                   # slower layer below: no head wave
        T, kind = first_arrival(b, v, [100.0], [0.0], [0.0], return_kind=True)
        self.assertEqual(int(kind[0]), 0)
        self.assertAlmostEqual(T[0], 100.0 / 6.0, places=9)

    def test_rock_continued_top(self):
        # source above the station surface (negative column depth): straight ray in the top layer if no interface
        b = np.array([0.0, 1.0])
        v = np.array([2.0, 5.0])
        T = first_arrival(b, v, [0.5], [-0.8], [0.0])
        self.assertAlmostEqual(T[0], np.hypot(0.5, 0.8) / 2.0, places=9)

    def test_slope_is_ray_parameter_and_monotone(self):
        rng = np.random.default_rng(4)
        b = np.array([0.0, 0.3, 1.5, 3.3, 7.0])
        v = np.array([0.45, 1.56, 3.24, 3.73, 4.55])
        D = np.linspace(0.0, 150.0, 3001)
        for zs in (0.05, 0.3, 2.0, 7.0, 15.0):
            T = first_arrival(b, v, D, zs, 0.0)
            self.assertTrue(np.all(np.diff(T) > 0))
            self.assertTrue(np.all(np.diff(T) / np.diff(D) <= 1.0 / v.min() + 1e-9))

    def test_against_plugin_exact_1d(self):
        """Independent implementation (seismo_agents.locate1d: ray-parameter sweep + Hermite interpolation)."""
        if not PLUGIN_LIB.exists():
            self.skipTest("plugin library not found")
        sys.path.insert(0, str(PLUGIN_LIB))
        from seismo_agents.locate1d import Layered1D, first_arrival as ref
        rng = np.random.default_rng(5)
        worst = 0.0
        for _ in range(40):
            K = int(rng.integers(2, 9))
            b = np.concatenate(([0.0], np.sort(rng.uniform(0.05, 25, K - 1))))
            v = rng.uniform(0.4, 8.2, K)
            if rng.uniform() < 0.5:
                v = np.sort(v)
            zs = float(rng.uniform(0.0, 25.0))
            D = np.linspace(0.0, 150.0, 76)
            t_ref, _ = ref(Layered1D(b, v), zs, 0.0, D)
            t = first_arrival(b, v, D, zs, 0.0)
            worst = max(worst, float(np.max(np.abs(t - t_ref))))
        self.assertLess(worst, 1e-4, f"max |dt| {worst}")


if __name__ == "__main__":
    unittest.main()
