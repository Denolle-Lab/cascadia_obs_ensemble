"""Stage L1 additions: published-range column prior, one random stream per level, lineage and round trips, final
states of every level.

Run: python -m unittest discover -s tests -v   (from workflow/13_depth_fix/bayes1d)
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bayes1d.model import ColumnPrior, default_envelope, published_envelope  # noqa: E402
from bayes1d.sampler import Sampler, Settings  # noqa: E402
from test_joint import (chain_moments, grid_moments, grid_posterior, small_dataset, start_state,  # noqa: E402
                        toy_sampler)
from test_sampler import make_sampler, toy_dataset  # noqa: E402


class TestPublishedEnvelope(unittest.TestCase):
    def test_floor_and_unchanged_bounds(self):
        b1, pub = default_envelope(), published_envelope()
        np.testing.assert_array_equal(pub.z_knots, b1.z_knots)
        np.testing.assert_array_equal(pub.vp_lo, b1.vp_lo)
        np.testing.assert_array_equal(pub.vp_hi, b1.vp_hi)
        np.testing.assert_array_equal(pub.r_hi, b1.r_hi)          # sediment keeps its high Vp/Vs range at the top
        np.testing.assert_array_equal(pub.r_lo, np.full(b1.z_knots.size, 1.60))
        cp = ColumnPrior(envelope=pub)
        z = np.array([1.0, 8.0, 20.0])
        self.assertTrue(np.isfinite(cp.log_prior(z, np.array([3.0, 6.5, 8.0]), np.array([3.5, 1.80, 1.70]))))
        self.assertFalse(np.isfinite(cp.log_prior(z, np.array([3.0, 6.5, 8.0]), np.array([3.5, 1.80, 1.55]))))
        # density of a node is uniform on the narrower Vp/Vs interval
        lo, hi, rlo, rhi = pub.bounds(np.array([20.0]))
        self.assertAlmostEqual(float(pub.log_density(np.array([20.0]), np.array([8.0]), np.array([1.7]))[0]),
                               float(-np.log(hi - lo)[0] - np.log(rhi - rlo)[0]), places=12)


def _run(order, level_rng=True, seed=5, n_temps=4):
    rng = np.random.default_rng(3)
    d = toy_dataset(rng, n_ev=6, n_sta=6)
    sm = make_sampler(d, seed=seed)
    sm.s.n_temps, sm.s.t_max, sm.s.level_rng, sm.s.n_joint = n_temps, 8.0, level_rng, 1
    sm.level_order = order
    return sm.run(10, 30, 30, 3, np.linspace(0, 20, 21))


class TestLevelStreams(unittest.TestCase):
    def test_level_order_does_not_change_results(self):
        """With one stream per level, sweeping the levels in another order gives the same chain bit for bit: levels
        can run on separate processes that meet at the swap step."""
        a = _run([0, 1, 2, 3])
        b = _run([3, 1, 0, 2])
        for k in ("ll", "k", "lam", "tau", "hx", "hy", "hz", "t0", "vp_prof"):
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        np.testing.assert_array_equal(a["swap"]["accepted"], b["swap"]["accepted"])
        np.testing.assert_array_equal(a["trace"]["ll_levels"], b["trace"]["ll_levels"])
        for sa, sb in zip(a["final_states"], b["final_states"]):
            for k in sa:
                np.testing.assert_array_equal(sa[k], sb[k], err_msg=k)

    def test_shared_stream_depends_on_order(self):
        """Control: without level streams the order matters (so the test above can fail), and level_order is refused."""
        with self.assertRaises(ValueError):
            _run([3, 1, 0, 2], level_rng=False)
        a = _run(None, level_rng=False)
        b = _run(None, level_rng=True)
        self.assertFalse(np.array_equal(a["hz"], b["hz"]))

    def test_lineage_round_trips_and_final_states(self):
        res = _run(None)
        lin = res["trace"]["lineage_levels"]
        self.assertEqual(lin.shape[1], 4)
        for row in lin:
            self.assertEqual(sorted(row.tolist()), [0, 1, 2, 3])
        self.assertEqual(len(res["final_states"]), 4)
        for k, v in res["final_state"].items():
            np.testing.assert_array_equal(np.asarray(v), np.asarray(res["final_states"][0][k]))
        self.assertGreaterEqual(res["round_trips"]["total"], 0)
        self.assertEqual(res["round_trips"]["per_lineage"].sum(), res["round_trips"]["total"])
        self.assertEqual(sorted(res["round_trips"]["final_lineage"].tolist()), [0, 1, 2, 3])


class TestPriorRedraw(unittest.TestCase):
    """The prior-redraw move alone (half-space column, hypocentres fixed, terms integrated out) reproduces the exact
    tempered posterior of (Vp, Vp/Vs) on a grid at beta = 1 and beta = 0.3 (means within 4 Monte Carlo errors, sd
    within 10 %, ESS >= 100); an acceptance judged at beta = 1 on a beta = 0.3 level is flagged by the same test."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        cls.d, cls.ex, cls.ey = small_dataset(rng, errP=0.4, errS=0.8, n_sta=6)

    def grid(self, sm, st, beta):
        vg, rg = np.linspace(4.0, 7.0, 301), np.linspace(1.79, 1.81, 9)
        lp = np.empty((vg.size, rg.size))
        for i, v in enumerate(vg):
            for j, r in enumerate(rg):
                col = (st["z"], np.array([v]), np.array([r]))
                T = sm.predict(*col, st["hx"], st["hy"], st["hz"])
                lp[i, j] = sm.log_marginal_terms(dict(st, vp=col[1], r=col[2]), T, beta, col=col)[0]
        p = np.exp(lp - lp.max()).sum(1)
        p /= p.sum()
        mu = float((p * vg).sum())
        return mu, float(np.sqrt((p * (vg - mu) ** 2).sum()))

    def chains(self, beta, debug=None, n_chain=3, n=15000):
        out = []
        for c in range(n_chain):
            sm = toy_sampler(self.d, 70 + c)
            sm.redraw_debug = debug
            st, cache = start_state(sm, 5.5, 1.8, self.ex, self.ey, [6.0, 9.0])
            lev = sm.new_level(beta)
            xs = []
            for it in range(n):
                sm.redraw_move(st, cache, lev)
                if it >= 200:
                    xs.append(st["vp"][0])
            out.append(xs)
        return np.array(out), lev["acc"]["redraw"][0] / lev["acc"]["redraw"][1]

    def test_redraw_matches_grid(self):
        sm = toy_sampler(self.d, 0)
        st, _ = start_state(sm, 5.5, 1.8, self.ex, self.ey, [6.0, 9.0])
        res = {}
        for beta in (1.0, 0.3):
            gm, gs = self.grid(sm, st, beta)
            ch, acc = self.chains(beta)
            m, s, se, e = chain_moments(ch)
            z = (m - gm) / se
            ok = abs(z) < 4 and abs(s / gs - 1) < 0.10 and e >= 100
            res[beta] = dict(ok=ok, z=round(z, 2), sd_ratio=round(s / gs, 3), ess=round(e), acc=round(acc, 3))
            if beta == 0.3:
                chd, _ = self.chains(beta, debug="untempered")
                md, sd_, sed, ed = chain_moments(chd)
                zd = (md - gm) / sed
                res["untempered_flagged"] = not (abs(zd) < 4 and abs(sd_ / gs - 1) < 0.10 and ed >= 100)
                res["untempered_sd_ratio"] = round(sd_ / gs, 3)
        print("\nprior redraw vs grid:", res)
        self.assertTrue(res[1.0]["ok"], res)
        self.assertTrue(res[0.3]["ok"], res)
        self.assertTrue(res["untempered_flagged"], res)

    def test_prior_draws(self):
        """prior_column: k uniform on kmin..kmax, node depths, Vp and Vp/Vs uniform in their bounds."""
        rng = np.random.default_rng(1)
        d = toy_dataset(rng, n_ev=3)
        env = published_envelope()
        sm = make_sampler(d, seed=2, env=env, kmax=5, zmax=40.0)
        ks, zz, rr, vv = [], [], [], []
        for _ in range(6000):
            z, vp, r = sm.prior_column()
            ks.append(z.size)
            zz += z.tolist()
            lo, hi, rlo, rhi = env.bounds(z)
            vv += ((vp - lo) / (hi - lo)).tolist()
            rr += ((r - rlo) / (rhi - rlo)).tolist()
        counts = np.bincount(ks, minlength=6)[1:]
        self.assertLess(np.max(np.abs(counts / 6000 - 0.2)), 0.02)
        for u in (np.array(zz) / 40.0, np.array(vv), np.array(rr)):
            self.assertLess(abs(u.mean() - 0.5), 0.01)
            self.assertLess(abs(u.var() - 1 / 12), 0.005)


class TestTemperingWithLevelStreams(unittest.TestCase):
    """J3 with one stream per level and the levels swept in reverse order: the T = 1 draws match the exact grid
    posterior of the toy problem of tests/test_joint.py (means within 4 Monte Carlo errors, sd within 10 %,
    ESS >= 100)."""

    def test_tempering_driver_level_streams(self):
        rng = np.random.default_rng(11)
        d, ex, ey = small_dataset(rng)
        sm0 = toy_sampler(d, 0)
        st, _ = start_state(sm0, 5.5, 1.8, ex, ey, [6.0, 9.0])
        vp_g, z1_g, z2_g = np.linspace(4.0, 7.0, 61), np.linspace(0.0, 20.0, 81), np.linspace(0.0, 20.0, 81)
        mom = grid_moments(grid_posterior(sm0, st, vp_g, z1_g, z2_g), vp_g, z1_g, z2_g)

        class OnlyJoint(Sampler):
            def hypo_move(self, st, cache, depth_only, lev=None):
                return None

            def shift_move(self, st, cache, vertical, lev=None):
                return False

            def gibbs_sigma(self, st, cache=None):
                return None

            def noise_move(self, st, cache, lev=None):
                return None

        draws = {k: [] for k in ("vp", "z1", "z2")}
        trips = []
        for c in range(3):
            sm = toy_sampler(d, 60 + c, cls=OnlyJoint,
                             settings=Settings(forward="c", n_vel=0, n_joint=3, joint_probs=(0, 0, 0, 1, 0),
                                               joint_noise0=0.03, joint_step_mult=1.0, step_vp=0.08, n_temps=4,
                                               t_max=4.0, n_shift=0, level_rng=True))
            sm.level_order = [3, 2, 1, 0]
            s0, _ = start_state(sm, mom["vp"][0], 1.8, ex, ey, [mom["z1"][0], mom["z2"][0]])
            sts = [{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in s0.items()} for _ in range(4)]
            res = sm.run(0, 1000, 6000, 2, np.arange(0, 40, 0.5), states0=sts)
            draws["vp"].append(res["vp_nodes"][:, 0])
            draws["z1"].append(res["hz"][:, 0])
            draws["z2"].append(res["hz"][:, 1])
            trips.append(res["round_trips"]["total"])
        ok = True
        rows = {}
        for k in ("vp", "z1", "z2"):
            m, s, se, e = chain_moments(np.array(draws[k]))
            gm, gs = mom[k]
            z = (m - gm) / se
            ok &= abs(z) < 4 and abs(s / gs - 1) < 0.10 and e >= 100
            rows[k] = dict(grid_mean=gm, chain_mean=m, z=z, grid_sd=gs, chain_sd=s, ess=e)
        print("\nJ3b level streams, reverse order; round trips", trips)
        for k, r in rows.items():
            print(f"  {k}: grid {r['grid_mean']:.4f} +- {r['grid_sd']:.4f}  chain {r['chain_mean']:.4f} +- "
                  f"{r['chain_sd']:.4f}  z {r['z']:+.2f}  ess {r['ess']:.0f}")
        self.assertTrue(ok, rows)


if __name__ == "__main__":
    unittest.main()
