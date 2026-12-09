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
                             column_vtime)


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

    def test_informative_mean_uses_column_vertical_time(self):
        """Term prior mean = measured sediment vertical time minus the column's own vertical time over h_a."""
        rng = np.random.default_rng(14)
        d = toy_dataset(rng, n_ev=5, n_sta=4)
        ids = np.unique(d.pk_term)
        tP, tS = int(ids[0]), int(ids[1])                  # station 0, P and S
        sm = make_sampler(d, informative={tP: (0.30, 0.05, 0.5), tS: (1.20, 0.1, 0.5)})
        z, vp, r = np.array([0.2, 3.0]), np.array([1.8, 6.0]), np.array([4.0, 1.75])
        m = sm.term_prior_means(z, vp, r)
        # layer boundary at 1.6 km: 0.5 km at Vp 1.8 (Vs 0.45)
        self.assertAlmostEqual(m[0], 0.30 - 0.5 / 1.8, places=12)
        self.assertAlmostEqual(m[1], 1.20 - 0.5 / 0.45, places=12)
        self.assertTrue(sm.has_col_dep)

    def test_log_marginal_terms_identity(self):
        """log target(x) - log N(x; conditional) is the same for every x and equals the analytic marginal
        (checks K, P and lin of terms_system, with hierarchical and informative terms, at beta = 1 and 0.3)."""
        rng = np.random.default_rng(15)
        d = toy_dataset(rng, n_ev=12, n_sta=5, groups=("obs", "land"))
        ids = np.unique(d.pk_term)
        sm = make_sampler(d, informative={int(ids[1]): (0.8, 0.1, 0.4)})
        st = sm.random_state()
        st["sig"] = rng.uniform(0.2, 1.0, sm.nH)
        st["lam"] = np.array([1.3, 0.8])
        T = sm.predict(st["z"], st["vp"], st["r"], st["hx"], st["hy"], st["hz"])
        for beta in (1.0, 0.3):
            lm, mean, L = sm.log_marginal_terms(st, T, beta)
            cov = np.linalg.inv(L @ L.T)
            for _ in range(3):
                x = mean + rng.normal(0, 0.3, mean.size)
                st["tau"], st["mu"] = x[:sm.nT], x[sm.nT:]
                f = (beta * sm.ev_loglik(T, st["tau"], st["lam"]).sum() + sm.log_term_prior(st)
                     + np.sum(-0.5 * ((st["mu"] - sm.tp.mu0) / sm.tp.s0) ** 2 - np.log(sm.tp.s0) - 0.5 * np.log(2 * np.pi)))
                dx = x - mean
                lq = (-0.5 * dx @ np.linalg.solve(cov, dx) - 0.5 * np.linalg.slogdet(cov)[1]
                      - 0.5 * x.size * np.log(2 * np.pi))
                self.assertAlmostEqual(f - lq, lm, places=6)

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
        cache = dict(T=np.zeros(d.n_pk), ll=np.zeros(d.n_ev))
        lev = sm.new_level(1.0)
        lev["step_xy"][:] = 15.0
        lev["step_z"][:] = 8.0
        zz = []
        for it in range(3000):
            sm.hypo_move(st, cache, bool(it % 2), lev)
            if it > 200 and it % 10 == 0:
                zz.extend(st["hz"])
        u = (np.array(zz) - 2.0) / (30.0 - 2.0)          # uniform between the surface (2 km) and z_max (30 km)
        h = np.histogram(u, bins=10, range=(0, 1))[0] / len(u)
        np.testing.assert_allclose(h, np.full(10, 0.1), atol=0.015)


class TestColumnVtime(unittest.TestCase):
    def test_column_vtime(self):
        tops = np.array([0.0, 0.5, 2.0])
        v = np.array([0.5, 2.0, 3.5])
        # 0.5 km at 0.5 km/s and 0.5 km at 2.0 km/s
        self.assertAlmostEqual(column_vtime(tops, v, 1.0), 0.5 / 0.5 + 0.5 / 2.0, places=12)
        self.assertAlmostEqual(column_vtime(tops, v, 3.0), 0.5 / 0.5 + 1.5 / 2.0 + 1.0 / 3.5, places=12)
        self.assertEqual(column_vtime(tops, v, None), 0.0)
        # a top layer that starts below 0 is rock-continued upward: the time from 0 uses the top velocity
        self.assertAlmostEqual(column_vtime(np.array([0.2, 1.0]), np.array([1.0, 3.0]), 0.6), 0.6, places=12)


class TestEndToEnd(unittest.TestCase):
    def test_short_run(self):
        rng = np.random.default_rng(18)
        d = toy_dataset(rng, n_ev=5, n_sta=6)
        sm = make_sampler(d, seed=19)
        res = sm.run(20, 40, 40, 5, np.linspace(0, 20, 21))
        self.assertEqual(res["hz"].shape, (8, 5))
        self.assertTrue(np.all(np.isfinite(res["ll"])))

    def test_short_run_tempered(self):
        rng = np.random.default_rng(20)
        d = toy_dataset(rng, n_ev=5, n_sta=6)
        sm = make_sampler(d, seed=21)
        sm.s.n_temps, sm.s.t_max = 3, 20.0
        res = sm.run(20, 40, 40, 5, np.linspace(0, 20, 21))
        self.assertEqual(res["hz"].shape, (8, 5))
        np.testing.assert_allclose(res["swap"]["betas"], [1.0, 20.0 ** -0.5, 1 / 20.0])
        self.assertTrue(np.all(res["swap"]["accepted"] <= res["swap"]["proposed"]))
        self.assertTrue(np.all(np.isfinite(res["ll"])))

    def test_cached_state_never_stale(self):
        """After every kind of move the cached times and collapsed target equal a fresh computation."""
        rng = np.random.default_rng(24)
        d = toy_dataset(rng, n_ev=8, n_sta=6)
        sm = make_sampler(d, seed=25)
        st = sm.random_state()
        T = sm.predict(st["z"], st["vp"], st["r"], st["hx"], st["hy"], st["hz"])
        cache = dict(T=T, ll=sm.ev_loglik(T, st["tau"], st["lam"]))
        lev = sm.new_level(1.0)
        n_checked = 0
        for it in range(150):
            for _ in range(3):
                sm.column_move(st, cache, ("birth", "death", "move", "vp", "vpvs")[rng.integers(5)], lev)
            sm.hypo_move(st, cache, bool(it % 2), lev)
            sm.shift_move(st, cache, bool(it % 2), lev)
            sm.gibbs_terms(st, cache, lev)
            if it % 3 == 0:
                sm.gibbs_sigma(st, cache)
            sm.noise_move(st, cache, lev)
            Tf = sm.predict(st["z"], st["vp"], st["r"], st["hx"], st["hy"], st["hz"])
            np.testing.assert_allclose(cache["T"], Tf, atol=1e-10)
            np.testing.assert_allclose(cache["ll"], sm.ev_loglik(Tf, st["tau"], st["lam"]), atol=1e-8)
            if cache.get("lm") is not None:
                self.assertAlmostEqual(cache["lm"], sm.log_marginal_terms(st, Tf, 1.0)[0], places=7)
                n_checked += 1
        self.assertGreater(n_checked, 20)

    def test_tempered_gibbs_precision(self):
        """terms_conditional at inverse temperature beta: the data part of the precision scales with beta."""
        rng = np.random.default_rng(22)
        d = toy_dataset(rng, n_ev=30, n_sta=5)
        sm = make_sampler(d, seed=23)
        st = sm.random_state()
        T = sm.predict(st["z"], st["vp"], st["r"], st["hx"], st["hy"], st["hz"])
        st["sig"][:] = 1e6                         # hierarchy and hyper-prior negligible
        sm.tp.s0 = 1e6
        _, L1 = sm.terms_conditional(st, T, 1.0)
        _, L2 = sm.terms_conditional(st, T, 0.25)
        P1, P2 = L1 @ L1.T, L2 @ L2.T
        n = sm.nT
        np.testing.assert_allclose(P2[:n, :n], 0.25 * P1[:n, :n], rtol=1e-6, atol=1e-6)


class TestDiagnostics(unittest.TestCase):
    def test_rhat_ess_ar1(self):
        from bayes1d.diagnostics import ess, rhat
        rng = np.random.default_rng(30)
        phi, m, n = 0.9, 4, 20000
        x = np.zeros((m, n))
        for t in range(1, n):
            x[:, t] = phi * x[:, t - 1] + rng.standard_normal(m)
        expected = m * n * (1 - phi) / (1 + phi)
        self.assertLess(abs(ess(x) / expected - 1), 0.15)
        self.assertLess(rhat(x), 1.01)
        y = x.copy()
        y[0] += 3.0                                   # one chain off: R-hat must flag it
        self.assertGreater(rhat(y), 1.1)


if __name__ == "__main__":
    unittest.main()
