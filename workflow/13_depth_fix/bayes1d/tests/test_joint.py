"""B2a: the joint column-and-depth move and the C forward backend.

J0  C backend equals the numpy forward (random columns, low-velocity zones, sources on interfaces and above the
    station surface, distance 0, up to 260 km).
J1  Prior recovery with the likelihood off, joint moves only (all five kinds, births and deaths included): k uniform,
    node depths, Vp and Vp/Vs uniform within their bounds, event depths uniform between the surface and the depth
    bound. Injected errors (depth proposal ratio dropped; reverse shift assumed to be minus the forward shift) must be
    detected by the same statistic.
J2  Known posterior: half-space column (Vp free, Vp/Vs fixed) and two event depths, terms integrated out; the exact
    posterior is computed on a grid and compared with a chain of joint moves only (means within 4 Monte Carlo standard
    errors, standard deviations within 10 %, multi-chain ESS >= 100). The grid spans the whole prior box. The
    injected errors are run through the same comparison and reported.
J3  The same known posterior through the tempering driver (Sampler.run, 4 levels, swaps), joint moves and the exact
    Gibbs draw of the terms only: the beta = 1 level reproduces the grid posterior.

Run: python -m unittest tests.test_joint -v   (from workflow/13_depth_fix/bayes1d); about 2-3 min on one core.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bayes1d.cforward import first_arrival_c, first_arrival_ps  # noqa: E402
from bayes1d.data import Dataset, Surface  # noqa: E402
from bayes1d.diagnostics import ess  # noqa: E402
from bayes1d.forward import first_arrival  # noqa: E402
from bayes1d.model import ColumnPrior, Envelope  # noqa: E402
from bayes1d.sampler import VEL_MOVES, HypoPrior, NoisePrior, Sampler, Settings, TermPrior  # noqa: E402


def small_dataset(rng, ev_z=(6.0, 9.0), vp=5.5, r=1.8, n_sta=8, errP=0.05, errS=0.10, sw=0.0):
    """Stations on a ring around two events; P and S at every station; noisy times from a half-space."""
    ang = np.linspace(0, 2 * np.pi, n_sta, endpoint=False)
    rad = np.linspace(4.0, 30.0, n_sta)
    sx, sy = rad * np.cos(ang), rad * np.sin(ang)
    ex, ey = np.array([0.0, 3.0]), np.array([0.0, -2.0])
    rows = [(i, s, ph) for i in range(2) for s in range(n_sta) for ph in (0, 1)]
    rows = np.array(rows)
    D = np.hypot(ex[rows[:, 0]] - sx[rows[:, 1]], ey[rows[:, 0]] - sy[rows[:, 1]])
    z = np.array(ev_z)[rows[:, 0]] - sw
    T = np.where(rows[:, 2] == 0, np.hypot(D, z) / vp, np.hypot(D, z) / (vp / r))
    err = np.where(rows[:, 2] == 0, errP, errS)
    t = T + err * rng.standard_normal(T.size) + 0.3 * rows[:, 2]
    d = Dataset(np.array([f"S{s}" for s in range(n_sta)]), sx, sy, np.full(n_sta, sw), np.zeros(n_sta, int),
                ("obs",), np.array(["E0", "E1"]), rows[:, 0], rows[:, 1], rows[:, 2], t, err)
    return d, ex, ey


def toy_sampler(d, seed, kmin=1, kmax=1, env=None, zmax_ev=20.0, surf=0.0, settings=None, cls=Sampler):
    env = env or Envelope([0.0, 40.0], [4.0, 4.0], [7.0, 7.0], [1.79, 1.79], [1.81, 1.81])
    cp = ColumnPrior(envelope=env, zmax=40.0, kmin=kmin, kmax=kmax)
    hp = HypoPrior(-50, 50, -50, 50, zmax_ev, Surface.constant(surf))
    st = settings or Settings(forward="c", n_vel=0, n_joint=1)
    sm = cls(d, cp, hp, TermPrior(s0=0.3), NoisePrior(), st, np.random.default_rng(seed))
    return sm


def start_state(sm, vp, r, ex, ey, ez):
    st = dict(z=np.array([5.0]), vp=np.array([vp]), r=np.array([r]), hx=ex.copy(), hy=ey.copy(),
              hz=np.array(ez, float), tau=np.zeros(sm.nT), mu=np.zeros(sm.nH), sig=np.full(sm.nH, 0.3),
              lam=np.ones(2))
    T = sm.predict(st["z"], st["vp"], st["r"], st["hx"], st["hy"], st["hz"])
    return st, dict(T=T, ll=sm.ev_loglik(T, st["tau"], st["lam"]))


def grid_posterior(sm, st, vp_g, z1_g, z2_g):
    """log target with the terms integrated out on a (vp, z1, z2) grid (Vp/Vs and epicentres fixed)."""
    out = np.empty((vp_g.size, z1_g.size, z2_g.size))
    for i, v in enumerate(vp_g):
        for j, a in enumerate(z1_g):
            hz = np.column_stack((np.full(z2_g.size, a), z2_g))
            for k in range(z2_g.size):
                T = sm.predict(st["z"], np.array([v]), st["r"], st["hx"], st["hy"], hz[k])
                out[i, j, k] = sm.log_marginal_terms(dict(st, vp=np.array([v]), hz=hz[k]), T, 1.0)[0]
    return out


def grid_moments(lp, vp_g, z1_g, z2_g):
    p = np.exp(lp - lp.max())
    p /= p.sum()
    res = {}
    for name, g, ax in (("vp", vp_g, (1, 2)), ("z1", z1_g, (0, 2)), ("z2", z2_g, (0, 1))):
        m = p.sum(ax)
        mu = float((m * g).sum())
        res[name] = (mu, float(np.sqrt((m * (g - mu) ** 2).sum())))
    return res


def chain_moments(x):
    """x: (chains, draws); mean, sd, Monte Carlo standard error."""
    e = ess(x)
    return float(x.mean()), float(x.std()), float(x.std() / np.sqrt(max(e, 1.0))), e


class TestCForward(unittest.TestCase):
    def test_c_equals_numpy(self):
        rng = np.random.default_rng(5)
        worst = 0.0
        for trial in range(600):
            K = int(rng.integers(1, 31))
            b = np.unique(np.r_[0.0, rng.uniform(0, 40, K - 1)])
            if b.size > 1 and np.diff(b).min() < 1e-6:
                continue
            v = rng.uniform(0.3, 9, b.size)
            if trial % 3 == 0:
                v = np.sort(v)
            N = 150
            D = rng.uniform(0, 260, N)
            D[:10] = 0.0
            zs = rng.uniform(-3, 42, N)
            zr = rng.uniform(-1, 3, N)
            if b.size > 1:
                zs[10:30] = b[rng.integers(1, b.size, 20)]
                zr[30:35] = b[rng.integers(0, b.size, 5)]
            worst = max(worst, float(np.abs(first_arrival(b, v, D, zs, zr) - first_arrival_c(b, v, D, zs, zr)).max()))
            ph = rng.integers(0, 2, N).astype(np.int32)
            vs = v / rng.uniform(1.5, 3.0, b.size)
            Tps = first_arrival_ps(b, v, vs, np.ascontiguousarray(D), np.ascontiguousarray(zs), ph)
            Tnp = np.where(ph == 0, first_arrival(b, v, D, zs, 0.0), first_arrival(b, vs, D, zs, 0.0))
            worst = max(worst, float(np.abs(Tps - Tnp).max()))
        self.assertLess(worst, 1e-9)


class TestJointPrior(unittest.TestCase):
    """J1: likelihood off, joint moves only (kinds drawn at random: birth and death are valid only as a mixture)."""

    def run_prior(self, debug=None, n=25000, seed=3, noise=0.02):
        """Large column steps, small depth noise and weak depth damping make the depth proposal ratio matter (a
        configuration in which a wrong ratio is visible; with the production settings it is smaller)."""
        rng = np.random.default_rng(seed)
        d, ex, ey = small_dataset(rng, sw=1.0)
        env = Envelope([0.0, 10.0], [2.0, 4.0], [6.0, 8.0], [1.5, 1.5], [2.5, 2.0])
        sm = toy_sampler(d, seed, kmin=1, kmax=4, env=env, zmax_ev=12.0, surf=1.0,
                         settings=Settings(forward="c", n_vel=0, n_joint=1, joint_noise0=noise, joint_step_mult=10.0,
                                           joint_damp_z=50.0))
        sm.cp.zmax = 10.0
        sm.prior_only = True
        sm.joint_debug = debug
        st = dict(z=np.array([2.0, 6.0]), vp=np.array([4.0, 6.0]), r=np.array([1.8, 1.8]), hx=ex.copy(),
                  hy=ey.copy(), hz=np.array([5.0, 8.0]), tau=np.zeros(sm.nT), mu=np.zeros(sm.nH),
                  sig=np.full(sm.nH, 0.3), lam=np.ones(2))
        T = sm.predict(st["z"], st["vp"], st["r"], st["hx"], st["hy"], st["hz"])
        cache = dict(T=T, ll=sm.ev_loglik(T, st["tau"], st["lam"]))
        lev = sm.new_level(1.0)
        rows = []
        for it in range(n):
            sm.joint_move(st, cache, VEL_MOVES[int(sm.rng.integers(5))], lev)
            if it % 5 == 4:
                lo, hi, _, _ = env.bounds(st["z"])
                u = (st["hz"] - 1.0) / 11.0
                rows.append([st["z"].size, np.mean(st["z"]) / 10.0, np.mean((st["vp"] - lo) / (hi - lo)), u[0], u[1],
                             u[0] ** 2, u[1] ** 2])
                if it % 500 == 499:
                    np.testing.assert_allclose(cache["T"], sm.predict(st["z"], st["vp"], st["r"], st["hx"], st["hy"],
                                                                      st["hz"]), atol=1e-12)
        acc = {m: lev["acc"][m][0] / max(lev["acc"][m][1], 1) for m in lev["acc"] if m.startswith("j_")}
        return np.array(rows), acc

    def zscores(self, debug=None, n_chain=4, noise=0.02):
        """z-scores (Monte Carlo error from the multi-chain ESS) of prior expectations: P(k = 1..4) = 1/4,
        E[node depth / zmax] = 1/2, E[(Vp - lo) / (hi - lo)] = 1/2, E[u] = 1/2 and E[u^2] = 1/3 for each event's
        depth u scaled to the hypocentre prior's depth range."""
        runs = [self.run_prior(debug=debug, seed=3 + c, noise=noise) for c in range(n_chain)]
        X = np.stack([r[0] for r in runs])              # (chains, draws, 7)
        series = {f"P(k={j})": (X[..., 0] == j).astype(float) for j in (1, 2, 3, 4)}
        expect = {f"P(k={j})": 0.25 for j in (1, 2, 3, 4)}
        for i, (name, e) in enumerate((("node_depth", 0.5), ("node_vp", 0.5), ("u_ev0", 0.5), ("u_ev1", 0.5),
                                       ("u2_ev0", 1 / 3), ("u2_ev1", 1 / 3)), start=1):
            series[name], expect[name] = X[..., i], e
        z = {}
        for k, x in series.items():
            se = x.std() / np.sqrt(max(ess(x), 1.0))
            z[k] = float((x.mean() - expect[k]) / se) if se > 0 else float("inf")
        acc = {m: float(np.mean([r[1][m] for r in runs])) for m in runs[0][1]}
        return z, acc

    def test_prior_recovery(self):
        z, acc = self.zscores()
        print("\nJ1 prior recovery z-scores:", {k: round(v, 2) for k, v in z.items()}, "acceptance",
              {k: round(v, 3) for k, v in acc.items()})
        self.assertTrue(all(abs(v) < 4 for v in z.values()), z)
        self.assertGreater(min(acc.values()), 0.02, acc)

    def test_prior_injected_errors_detected(self):
        """the same statistic must flag a wrong depth proposal ratio (EXP-250). Dropping the ratio and assuming the
        reverse shift is minus the forward shift are the same error (both give a zero log ratio), so one run."""
        flagged = {}
        for debug in ("no_hastings",):
            z, _ = self.zscores(debug=debug)
            flagged[debug] = dict(flagged=bool(max(abs(v) for v in z.values()) >= 4),
                                  max_abs_z=round(max(abs(v) for v in z.values()), 1))
        print("\nJ1 injected errors:", flagged)
        self.assertTrue(all(v["flagged"] for v in flagged.values()), flagged)


class TestJointPosterior(unittest.TestCase):
    """J2 and J3: exact posterior on a grid against joint-move chains."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(11)
        cls.d, cls.ex, cls.ey = small_dataset(rng)
        sm = toy_sampler(cls.d, 0)
        st, _ = start_state(sm, 5.5, 1.8, cls.ex, cls.ey, [6.0, 9.0])
        # the grid spans the whole prior box (Vp 4-7 km/s from the envelope, event depths 0-20 km from the
        # hypocentre prior): a box cut to where the mass "looks" concentrated truncated 5 % of the z1 mass below 2 km
        # in the first version of this test and made a correct sampler fail
        cls.vp_g, cls.z1_g, cls.z2_g = np.linspace(4.0, 7.0, 61), np.linspace(0.0, 20.0, 81), np.linspace(0.0, 20.0, 81)
        cls.lp = grid_posterior(sm, st, cls.vp_g, cls.z1_g, cls.z2_g)
        cls.mom = grid_moments(cls.lp, cls.vp_g, cls.z1_g, cls.z2_g)
        cls.st0 = st

    def joint_chains(self, debug=None, n_chain=4, n=12000, thin=3, seed=20):
        out = {k: [] for k in ("vp", "z1", "z2")}
        accs = []
        for c in range(n_chain):
            sm = toy_sampler(self.d, seed + c, settings=Settings(forward="c", n_vel=0, n_joint=1, joint_noise0=0.5,
                                                                  joint_step_mult=1.0, step_vp=0.15))
            sm.joint_debug = debug
            st, cache = start_state(sm, self.mom["vp"][0], 1.8, self.ex, self.ey,
                                    [self.mom["z1"][0], self.mom["z2"][0]])
            lev = sm.new_level(1.0)
            xs = {k: [] for k in out}
            for it in range(n):
                sm.joint_move(st, cache, "vp", lev)
                if it >= 1000 and it % thin == 0:
                    xs["vp"].append(st["vp"][0])
                    xs["z1"].append(st["hz"][0])
                    xs["z2"].append(st["hz"][1])
            for k in out:
                out[k].append(xs[k])
            accs.append(lev["acc"]["j_vp"][0] / lev["acc"]["j_vp"][1])
        return {k: np.array(v) for k, v in out.items()}, float(np.mean(accs))

    def compare(self, ch):
        rows = {}
        ok = True
        for k in ("vp", "z1", "z2"):
            m, s, se, e = chain_moments(ch[k])
            gm, gs = self.mom[k]
            z = (m - gm) / se
            ok &= abs(z) < 4 and abs(s / gs - 1) < 0.10 and e >= 100       # a chain that has not mixed cannot pass
            rows[k] = dict(grid_mean=gm, chain_mean=m, z=z, grid_sd=gs, chain_sd=s, ess=e)
        return ok, rows

    def test_joint_move_matches_grid(self):
        ch, acc = self.joint_chains()
        ok, rows = self.compare(ch)
        print("\nJ2 joint move vs grid (acceptance %.2f):" % acc)
        for k, r in rows.items():
            print(f"  {k}: grid {r['grid_mean']:.4f} +- {r['grid_sd']:.4f}  chain {r['chain_mean']:.4f} +- "
                  f"{r['chain_sd']:.4f}  z {r['z']:+.2f}  ess {r['ess']:.0f}")
        self.assertTrue(ok, rows)

    def test_joint_move_injected_errors(self):
        res = {}
        for debug in ("no_hastings",):
            ch, _ = self.joint_chains(debug=debug)
            ok, rows = self.compare(ch)
            res[debug] = dict(flagged=not ok, z={k: round(r["z"], 2) for k, r in rows.items()},
                              sd_ratio={k: round(r["chain_sd"] / r["grid_sd"], 3) for k, r in rows.items()})
        print("\nJ2 injected errors:", res)
        # reported, not asserted: whether the toy can see a wrong ratio depends on how curved the ridge is

    def test_tempering_driver(self):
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
        swaps = []
        for c in range(3):
            sm = toy_sampler(self.d, 40 + c, cls=OnlyJoint,
                             settings=Settings(forward="c", n_vel=0, n_joint=3, joint_probs=(0, 0, 0, 1, 0),
                                               joint_noise0=0.03, joint_step_mult=1.0, step_vp=0.08, n_temps=4,
                                               t_max=4.0, n_shift=0))
            st, _ = start_state(sm, self.mom["vp"][0], 1.8, self.ex, self.ey, [self.mom["z1"][0], self.mom["z2"][0]])
            sts = [{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()} for _ in range(4)]
            res = sm.run(0, 1000, 6000, 2, np.arange(0, 40, 0.5), states0=sts)
            draws["vp"].append(res["vp_nodes"][:, 0])
            draws["z1"].append(res["hz"][:, 0])
            draws["z2"].append(res["hz"][:, 1])
            swaps.append(res["swap"]["accepted"] / np.maximum(res["swap"]["proposed"], 1))
        ok, rows = self.compare({k: np.array(v) for k, v in draws.items()})
        print("\nJ3 tempering driver vs grid; swap rates", np.round(np.mean(swaps, 0), 2).tolist())
        for k, r in rows.items():
            print(f"  {k}: grid {r['grid_mean']:.4f} +- {r['grid_sd']:.4f}  chain {r['chain_mean']:.4f} +- "
                  f"{r['chain_sd']:.4f}  z {r['z']:+.2f}  ess {r['ess']:.0f}")
        self.assertTrue(ok, rows)


if __name__ == "__main__":
    unittest.main()
