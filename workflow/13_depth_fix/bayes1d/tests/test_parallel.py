"""Stage B3 (D-B181): the level-parallel driver (tools/level_parallel.py) gives Sampler.run's chain bit for bit.

Run: python -m unittest tests.test_parallel -v   (from workflow/13_depth_fix/bayes1d)
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import level_parallel as lp  # noqa: E402
from test_sampler import make_sampler, toy_dataset  # noqa: E402

GRID = np.linspace(0, 20, 21)
PLAN = (6, 30, 36, 3)                    # warm, burn, samp, thin: adaptation at sweeps 25, 50 (adapt_every 25)


def _sampler(seed=5, n_temps=6, forward="numpy"):
    d = toy_dataset(np.random.default_rng(3), n_ev=6, n_sta=6)
    sm = make_sampler(d, seed=seed)
    s = sm.s
    s.n_temps, s.t_max, s.level_rng, s.n_joint, s.n_vel = n_temps, 12.0, True, 1, 2
    s.n_redraw, s.redraw_t_min, s.adapt_every, s.forward = 1, 4.0, 25, forward
    if forward == "c":
        sm.__init__(sm.d, sm.cp, sm.hp, sm.tp, sm.np_, s, sm.rng)
    states0 = [sm.random_state() for _ in range(n_temps)]
    return sm, states0


def _assert_same(tc, a, b, path="res"):
    if isinstance(a, dict):
        tc.assertEqual(set(a), set(b), path)
        for k in a:
            if path == "res" and k == "timing":
                continue
            _assert_same(tc, a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)) and a and isinstance(a[0], dict):
        tc.assertEqual(len(a), len(b), path)
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same(tc, x, y, f"{path}[{i}]")
    else:
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=path)


class TestLevelParallel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sm, st0 = _sampler()
        cls.serial = sm.run(*PLAN, GRID, states0=st0)
        cls.n_fwd = sm.timing["n_forward"]

    def test_blocks(self):
        self.assertEqual(lp.blocks_for(40, 8), [list(range(5 * i, 5 * i + 5)) for i in range(8)])
        b = lp.blocks_for(7, 3)
        self.assertEqual(b, [[0, 1, 2], [3, 4], [5, 6]])
        self.assertEqual(lp.blocks_for(3, 10), [[0], [1], [2]])

    def test_identical_for_any_process_count(self):
        """1, 2, 4 and 6 processes (uneven blocks included) give the serial chain on every output but the timing; the
        number of forward calls is the same."""
        self.assertGreater(int(self.serial["swap"]["accepted"].sum()), 0)
        for n in (1, 2, 4, 6):
            sm, st0 = _sampler()
            res = lp.run_level_parallel(sm, *PLAN, GRID, states0=st0, n_proc=n)
            _assert_same(self, self.serial, res)
            self.assertEqual(res["timing"]["n_forward"], self.n_fwd, n)
            self.assertEqual(res["timing"]["n_proc"], n)

    def test_custom_blocks(self):
        """Uneven block sizes (balanced_sizes) give the serial chain too."""
        sizes = lp.balanced_sizes([1.0, 1.0, 1.0, 1.0, 3.0, 3.0], 3)
        self.assertEqual(sum(sizes), 6)
        self.assertEqual(len(sizes), 3)
        sm, st0 = _sampler()
        res = lp.run_level_parallel(sm, *PLAN, GRID, states0=st0, block_sizes=[1, 3, 2])
        _assert_same(self, self.serial, res)
        with self.assertRaises(ValueError):
            sm, st0 = _sampler()
            lp.run_level_parallel(sm, *PLAN, GRID, states0=st0, block_sizes=[2, 2])

    def test_checkpoints_and_resume(self):
        """Periodic checkpoints change nothing; a run stopped at a checkpoint and resumed with another process count
        continues the same chain (stops inside burn-in and inside sampling)."""
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "ck.pkl"
            sm, st0 = _sampler()
            res = lp.run_level_parallel(sm, *PLAN, GRID, states0=st0, n_proc=3, ckpt_every=7, ckpt_path=ck)
            _assert_same(self, self.serial, res)
            self.assertTrue(ck.exists())
            for stop, n1, n2 in ((17, 2, 3), (50, 4, 1)):
                sm, st0 = _sampler()
                lp.run_level_parallel(sm, *PLAN, GRID, states0=st0, n_proc=n1, ckpt_path=ck, stop_after=stop)
                sm2, _ = _sampler()
                res = lp.run_level_parallel(sm2, *PLAN, GRID, n_proc=n2, resume=ck)
                _assert_same(self, self.serial, res)
                self.assertEqual(res["timing"]["n_forward"], self.n_fwd)

    def test_c_forward(self):
        sm, st0 = _sampler(seed=9, forward="c")
        ser = sm.run(*PLAN, GRID, states0=[lp_copy(s) for s in st0])
        sm2, st2 = _sampler(seed=9, forward="c")
        res = lp.run_level_parallel(sm2, *PLAN, GRID, states0=st2, n_proc=4)
        _assert_same(self, ser, res)

    def test_control_detects_a_difference(self):
        """Control: another seed, or a wrong root seed of the level streams, gives a different chain (so the comparison
        can fail)."""
        sm, st0 = _sampler(seed=6)
        res = lp.run_level_parallel(sm, *PLAN, GRID, states0=st0, n_proc=2)
        self.assertFalse(np.array_equal(res["hz"], self.serial["hz"]))
        orig = lp.fresh_records

        def bad(sm_, states0, root):
            return orig(sm_, states0, root + 1)

        lp.fresh_records = bad
        try:
            sm, st0 = _sampler()
            res = lp.run_level_parallel(sm, *PLAN, GRID, states0=st0, n_proc=2)
        finally:
            lp.fresh_records = orig
        self.assertFalse(np.array_equal(res["hz"], self.serial["hz"]))

    def test_refuses_changed_sampler(self):
        orig = lp.SAMPLER_SHA256
        lp.SAMPLER_SHA256 = "0" * 64
        try:
            sm, st0 = _sampler()
            with self.assertRaises(RuntimeError):
                lp.run_level_parallel(sm, *PLAN, GRID, states0=st0, n_proc=2)
        finally:
            lp.SAMPLER_SHA256 = orig

    def test_needs_level_streams(self):
        sm, st0 = _sampler()
        sm.s.level_rng = False
        with self.assertRaises(ValueError):
            lp.run_level_parallel(sm, *PLAN, GRID, states0=st0, n_proc=2)


class TestStartB3(unittest.TestCase):
    def test_equals_l1_start_without_fallback(self):
        """random_state_b3 draws Sampler.random_state's state bit for bit when every first-picking station is near
        the prior box."""
        from run_b3 import random_state_b3
        sm1, _ = _sampler(seed=21)
        sm2, _ = _sampler(seed=21)
        for _ in range(3):
            a = sm1.random_state()
            b, fb = random_state_b3(sm2)
            self.assertEqual(fb, [])
            _assert_same(self, a, b, "state")

    def test_fallback_far_station(self):
        """An event first picked at a station far outside the box starts inside the prior; the L1 rule raises."""
        from run_b3 import random_state_b3
        sm, _ = _sampler(seed=22)
        d = sm.d
        i0 = 2
        m = np.flatnonzero(d.pk_ev == i0)
        s_first = d.pk_sta[m[np.argmin(d.pk_t[m])]]
        d.sta_x[s_first] = 500.0                   # 440 km outside the box
        with self.assertRaises(RuntimeError):
            sm.random_state()
        st, fb = random_state_b3(sm)
        self.assertIn(i0, fb)
        self.assertTrue(np.all(sm.hp.inside(st["hx"], st["hy"], st["hz"])))


def lp_copy(st):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}


if __name__ == "__main__":
    unittest.main()
