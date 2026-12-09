"""Sampler: marginal likelihood, exact Gibbs conditional of the terms, sigma update, prior-only rjMCMC.

Run: python -m unittest discover -s tests -v   (from workflow/13_depth_fix/bayes1d)
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bayes1d.data import Dataset, Surface  # noqa: E402
from bayes1d.model import ColumnPrior, Envelope  # noqa: E402
from bayes1d.sampler import (HypoPrior, NoisePrior, Sampler, Settings, TermPrior, _draw_sigma,  # noqa: E402
                             column_delay)


def toy_dataset(rng, n_ev=30, n_sta=8, groups=("obs",), p_pick=0.8):
    sx, sy = rng.uniform(-30, 30, n_sta), rng.uniform(-30, 30, n_sta)
    sw = rng.uniform(1.5, 3.5, n_sta)
    rows = []
    for i in range(n_ev):
        for s in range(n_sta):
            for ph in (0, 1):
                if rng.uniform() < p_pick or (s == 0):
                    rows.append((i, s, ph))
    rows = np.array(rows)
    t = rng.normal(10, 3, len(rows))
    err = np.where(rows[:, 2] == 0, 0.1, 0.25)
    grp = rng.integers(len(groups), size=n_sta)
    return Dataset(np.array([f"S{s}" for s in range(n_sta)]), sx, sy, sw, grp, tuple(groups),
                   np.array([f"E{i}" for i in range(n_ev)]), rows[:, 0], rows[:, 1], rows[:, 2], t, err)


def make_sampler(d, seed=0, env=None, kmax=6, zmax=20.0, informative=None):
    cp = ColumnPrior(envelope=env or Envelope([0, 20], [2, 3], [7, 8.5], [1.5, 1.5], [3.0, 2.0]), zmax=zmax,
                     kmin=1, kmax=kmax)
    hp = HypoPrior(-60, 60, -60, 60, 30.0, Surface.constant(2.0))
    tp = TermPrior(informative=informative or {})
    return Sampler(d, cp, hp, tp, NoisePrior(), Settings(), np.random.default_rng(seed))


class TestLikelihood(unittest.TestCase):
    def test_origin_time_marginalisation(self):
        """ev_loglik equals the log of the likelihood integrated over the origin time (flat prior, unit density)."""
        rng = np.random.default_rng(10)
        d = toy_dataset(rng, n_ev=3)
        sm = make_sampler(d)
        T = rng.normal(9, 3, d.n_pk)
        tau = rng.normal(0, 0.3, sm.nT)
        lam = np.array([1.3, 0.8])
        ll = sm.ev_loglik(T, tau, lam)
        for i in range(d.n_ev):
            m = d.pk_ev == i
            sig = lam[d.pk_ph[m]] * d.pk_err[m]
            r = d.pk_t[m] - T[m] - tau[sm.pk_a[m]]
            t0 = np.linspace(r.mean() - 20, r.mean() + 20, 400001)
            lg = (-0.5 * ((r[None, :] - t0[:, None]) / sig[None, :]) ** 2 - np.log(sig) - 0.5 * np.log(2 * np.pi)).sum(1)
            mx = lg.max()
            num = mx + np.log(np.trapz(np.exp(lg - mx), t0))
            self.assertAlmostEqual(ll[i], num, places=6)


class TestGibbsTerms(unittest.TestCase):
    def test_conditional_matches_explicit_linear_gaussian(self):
        """Mean and covariance of (terms, mu) given the rest equal the posterior of the explicit linear model with
        origin times as unknowns (flat prior), terms ~ N(mu_h, sigma_h^2), mu_h ~ N(mu0, s0^2)."""
        rng = np.random.default_rng(11)
        d = toy_dataset(rng, n_ev=12, n_sta=5, groups=("obs", "land"))
        sm = make_sampler(d)
        T = rng.normal(9, 3, d.n_pk)
        st = dict(lam=np.array([1.2, 0.9]), sig=rng.uniform(0.2, 0.8, sm.nH), z=np.array([5.0]),
                  vp=np.array([6.0]), r=np.array([1.8]))
        mean, L = sm.terms_conditional(st, T)
        cov = np.linalg.inv(L @ L.T)
        # explicit model: unknowns [t0 (E), tau (nT), mu (nH)]
        E, nT, nH = d.n_ev, sm.nT, sm.nH
        n = E + nT + nH
        G = np.zeros((d.n_pk, n))
        G[np.arange(d.n_pk), d.pk_ev] = 1.0
        G[np.arange(d.n_pk), E + sm.pk_a] = 1.0
        w = 1.0 / (st["lam"][d.pk_ph] * d.pk_err) ** 2
        P = G.T @ (w[:, None] * G)
        lin = G.T @ (w * (d.pk_t - T))
        for a in range(nT):
            h = sm.a_h[a]
            p = 1.0 / st["sig"][h] ** 2
            i, j = E + a, E + nT + h
            P[i, i] += p
            P[j, j] += p
            P[i, j] -= p
            P[j, i] -= p
        for h in range(nH):
            P[E + nT + h, E + nT + h] += 1.0 / sm.tp.s0 ** 2
            lin[E + nT + h] += sm.tp.mu0 / sm.tp.s0 ** 2
        C = np.linalg.inv(P)
        m = C @ lin
        np.testing.assert_allclose(mean, m[E:], atol=1e-9)
        np.testing.assert_allclose(cov, C[E:, E:], atol=1e-9)

    def test_draws_and_informative_term(self):
        rng = np.random.default_rng(12)
        d = toy_dataset(rng, n_ev=15, n_sta=5)
        term0 = int(np.unique(d.pk_term)[0])
        sm = make_sampler(d, informative={term0: (1.5, 0.05, None)})
        T = rng.normal(9, 3, d.n_pk)
        st = dict(lam=np.array([1.0, 1.0]), sig=np.full(sm.nH, 0.5), z=np.array([5.0]), vp=np.array([6.0]),
                  r=np.array([1.8]), tau=np.zeros(sm.nT), mu=np.zeros(sm.nH))
        mean, L = sm.terms_conditional(st, T)
        cov = np.linalg.inv(L @ L.T)
        draws = []
        cache = dict(T=T, ll=np.zeros(d.n_ev))
        for _ in range(4000):
            sm.gibbs_terms(st, cache)
            draws.append(np.concatenate((st["tau"], st["mu"])))
        draws = np.array(draws)
        z = (draws.mean(0) - mean) / np.sqrt(np.diag(cov) / len(draws))
        self.assertLess(np.max(np.abs(z)), 4.5)
        np.testing.assert_allclose(draws.std(0), np.sqrt(np.diag(cov)), rtol=0.08)
        # the informative term is held near its prior (0.05 s) more tightly than a hierarchical term
        self.assertLess(np.sqrt(cov[0, 0]), 0.05)

    def test_sigma_update(self):
        rng = np.random.default_rng(13)
        for n, S, cur in ((20, 20 * 0.3 ** 2, 0.5), (1, 0.04, 0.5), (2, 1e-4, 1.0)):
            draws = []
            x = cur
            for _ in range(20000):
                x = _draw_sigma(rng, n, S, 0.01, 3.0, x)
                draws.append(x)
            draws = np.array(draws)
            g = np.linspace(0.01, 3.0, 300001)
            lp = -n * np.log(g) - S / (2 * g * g)
            p = np.exp(lp - lp.max())
            p /= np.trapz(p, g)
            mean_true = np.trapz(g * p, g)
            sd_true = np.sqrt(np.trapz((g - mean_true) ** 2 * p, g))
            self.assertLess(abs(draws.mean() - mean_true), 5 * sd_true / np.sqrt(len(draws)) * 5 + 1e-3,
                            (n, S, draws.mean(), mean_true))


class TestPriorOnly(unittest.TestCase):
    def _prior_run(self, birth_mode, n_moves, seed, **kw):
        rng = np.random.default_rng(seed)
        d = toy_dataset(rng, n_ev=2, n_sta=3)
        env = Envelope([0, 5, 20], [1.5, 3.0, 6.0], [5.0, 7.5, 8.5], [1.5, 1.5, 1.6], [6.0, 2.5, 2.0])
        sm = make_sampler(d, seed=seed + 1, env=env, kmax=6, zmax=20.0)
        sm.s.birth_mode = birth_mode
        for k, v in kw.items():
            setattr(sm.s, k, v)
        sm.prior_only = True
        st = sm.random_state()
        cache = dict(T=np.zeros(d.n_pk), ll=np.zeros(d.n_ev))
        ks, us, rs, zs = [], [], [], []
        moves = ("birth", "death", "move", "vp", "vpvs")
        pick = rng.integers(5, size=n_moves)      # random move choice: a fixed cycle (birth then death ...) is not
        for it in range(n_moves):                 # a reversible kernel
            sm.column_move(st, cache, moves[pick[it]])
            if it % 25 == 0:
                ks.append(st["z"].size)
                lo, hi, rlo, rhi = env.bounds(st["z"])
                us.extend((st["vp"] - lo) / (hi - lo))
                rs.extend((st["r"] - rlo) / (rhi - rlo))
                zs.extend(st["z"] / 20.0)
        return np.array(ks), us, rs, zs

    @staticmethod
    def _batch_se(x, nb=40):
        b = np.array_split(x, nb)
        m = np.array([bb.mean() for bb in b])
        return m.std(ddof=1) / np.sqrt(nb)

    def _check(self, ks, us, rs, zs, tol_hist):
        for k in range(1, 7):
            ind = (ks == k).astype(float)
            se = self._batch_se(ind)
            self.assertLess(abs(ind.mean() - 1 / 6), max(4 * se, 0.01), (k, ind.mean(), se))
        for name, u in (("vp", us), ("vpvs", rs), ("z", zs)):
            h = np.histogram(u, bins=10, range=(0, 1))[0] / len(u)
            np.testing.assert_allclose(h, np.full(10, 0.1), atol=tol_hist, err_msg=name)

    def test_rjmcmc_recovers_prior_prior_births(self):
        """Likelihood off, births drawn from the prior: k uniform on 1..kmax, node depths uniform, Vp and Vp/Vs
        uniform within the depth-dependent bounds (the essential check of the reversible-jump bookkeeping)."""
        ks, us, rs, zs = self._prior_run("prior", 200000, 14)
        self._check(ks, us, rs, zs, 0.01)

    def test_rjmcmc_recovers_prior_gaussian_births(self):
        """Same with the Gaussian birth proposal of the production sampler (checks the proposal-density ratio)."""
        ks, us, rs, zs = self._prior_run("gauss", 400000, 24, birth_vp=1.5, birth_r=0.8)
        self._check(ks, us, rs, zs, 0.015)

    def test_hypocentres_recover_prior(self):
        rng = np.random.default_rng(16)
        d = toy_dataset(rng, n_ev=200, n_sta=3)
        sm = make_sampler(d, seed=17)
        sm.prior_only = True
        st = sm.random_state()
        cache = dict(T=np.zeros(d.n_pk), ll=np.zeros(d.n_ev), step_xy=np.full(d.n_ev, 15.0),
                     step_z=np.full(d.n_ev, 8.0), acc_ev_epi=np.zeros(d.n_ev), acc_ev_depth=np.zeros(d.n_ev),
                     n_ev_epi=0, n_ev_depth=0)
        zz = []
        for it in range(3000):
            sm.hypo_move(st, cache, depth_only=bool(it % 2))
            if it > 200 and it % 10 == 0:
                zz.extend(st["hz"])
        u = (np.array(zz) - 2.0) / (30.0 - 2.0)          # uniform between the surface (2 km) and z_max (30 km)
        h = np.histogram(u, bins=10, range=(0, 1))[0] / len(u)
        np.testing.assert_allclose(h, np.full(10, 0.1), atol=0.015)


class TestColumnDelay(unittest.TestCase):
    def test_column_delay(self):
        tops = np.array([0.0, 0.5, 2.0])
        v = np.array([0.5, 2.0, 3.5])
        # above h = 1.0 (inside layer 1, velocity 2.0): 0.5 km at 0.5 and 0.5 km at 2.0 relative to 2.0
        self.assertAlmostEqual(column_delay(tops, v, 1.0), 0.5 * (1 / 0.5 - 1 / 2.0), places=12)
        self.assertEqual(column_delay(tops, v, None), 0.0)


class TestEndToEnd(unittest.TestCase):
    def test_short_run(self):
        rng = np.random.default_rng(18)
        d = toy_dataset(rng, n_ev=5, n_sta=6)
        sm = make_sampler(d, seed=19)
        res = sm.run(20, 40, 40, 5, np.linspace(0, 20, 21))
        self.assertEqual(res["hz"].shape, (8, 5))
        self.assertTrue(np.all(np.isfinite(res["ll"])))


if __name__ == "__main__":
    unittest.main()
