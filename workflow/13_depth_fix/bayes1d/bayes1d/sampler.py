"""Transdimensional, hierarchical McMC for a minimum-1D column, hypocentres, station terms and noise.

Target (DESIGN.md section 2):
  p(column, hypocentres, terms, mu, sigma, lambda | picks)
    ~ L(picks | column, hypocentres, terms, lambda)  [origin times marginalised analytically, flat prior]
      x p(column) x p(hypocentres) x p(terms | mu, sigma) x p(mu) x p(sigma) x p(lambda)

Moves per sweep:
  * n_vel column moves, each chosen among birth, death, move (node depth), Vp, Vp/Vs (Metropolis-Hastings, reversible
    jump for birth and death, Gaussian birth proposals centred on the current column as Bodin et al. 2012);
  * one vectorised hypocentre move (an independent Metropolis step per event: the target factorises over events
    given the rest), alternating epicentre-plus-depth and depth-only proposals;
  * one exact Gibbs draw of all station terms and the hyper-means jointly (Gaussian given the rest);
  * one exact Gibbs draw of each hyper-spread sigma (truncated inverse gamma, uniform prior on sigma);
  * one Metropolis step on each noise scale lambda_P, lambda_S (log random walk, uniform prior on lambda).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .data import Dataset, Surface
from .forward import first_arrival
from .model import ColumnPrior, nodes_to_layers, profile

LOG2PI = np.log(2.0 * np.pi)
VEL_MOVES = ("birth", "death", "move", "vp", "vpvs")


@dataclass
class HypoPrior:
    """Uniform density on {x_lo < x < x_hi, y_lo < y < y_hi, w(x, y) + min_bsf < z < z_max} (z km bsl)."""

    x_lo: float
    x_hi: float
    y_lo: float
    y_hi: float
    z_max: float
    surface: Surface
    min_bsf: float = 0.0

    def inside(self, x, y, z):
        return ((x > self.x_lo) & (x < self.x_hi) & (y > self.y_lo) & (y < self.y_hi) & (z < self.z_max)
                & (z > self.surface(x, y) + self.min_bsf))

    def to_dict(self):
        return dict(x_lo=self.x_lo, x_hi=self.x_hi, y_lo=self.y_lo, y_hi=self.y_hi, z_max=self.z_max,
                    min_bsf=self.min_bsf, surface="grid" if self.surface.w.size > 4 else
                    f"constant {float(self.surface.w.ravel()[0])} km bsl")


@dataclass
class TermPrior:
    """Station terms: tau_a ~ N(mu_h, sigma_h^2) with h = (station group, phase); mu_h ~ N(mu0, s0^2);
    sigma_h ~ U(sig_lo, sig_hi). Optional informative terms (measured sediment delays): tau_a ~ N(m_a - c_a, e_a^2)
    where c_a is the column's own vertical delay above the measured sediment base h_a (0 if h_a is None):
    informative = {term_index: (m_a, e_a, h_a)}; such terms are not linked to mu and sigma."""

    mu0: float = 0.0
    s0: float = 2.0
    sig_lo: float = 0.01
    sig_hi: float = 3.0
    informative: dict = field(default_factory=dict)

    def to_dict(self):
        d = asdict(self)
        d["informative"] = {int(k): list(v) for k, v in self.informative.items()}
        return d


@dataclass
class NoisePrior:
    """sigma_pick = lambda_phase * a-priori pick error; lambda_phase ~ U(lo, hi)."""

    lo: float = 0.05
    hi: float = 20.0

    def to_dict(self):
        return asdict(self)


@dataclass
class Settings:
    n_vel: int = 3                       # column moves per sweep
    move_probs: tuple = (0.2, 0.2, 0.2, 0.2, 0.2)
    step_z: float = 1.5                  # node-depth move, km
    step_vp: float = 0.10                # Vp perturbation, km/s
    step_r: float = 0.05                 # Vp/Vs perturbation
    birth_mode: str = "gauss"            # "gauss": Gaussian around the current column (Bodin et al. 2012); "prior"
    birth_vp: float = 0.5                # birth proposal sd around the current Vp
    birth_r: float = 0.2
    step_xy0: float = 1.0                # initial hypocentre proposal sd, km (adapted per event in burn-in)
    step_z0: float = 1.0
    step_loglam: float = 0.05
    adapt_every: int = 50
    target_acc: float = 0.30
    init_k: tuple = (3, 8)
    init_zmax: float = 30.0
    init_lam: float = 2.0
    init_sigma: float = 0.5
    init_epi_km: float = 20.0            # random start epicentre within this distance of the first-picking station
    init_z: tuple = (0.5, 25.0)          # random start depth, km below the local surface (uniform)

    def to_dict(self):
        return asdict(self)


def column_delay(tops, v, h):
    """Vertical delay (s) of the column above depth h relative to the velocity of the layer holding h."""
    if h is None or h <= 0:
        return 0.0
    k = int(np.clip(np.searchsorted(tops, h, side="right") - 1, 0, len(tops) - 1))
    bot = np.append(tops[1:], np.inf)
    th = np.clip(np.minimum(bot, h) - np.maximum(tops, 0.0), 0.0, None)
    return float(np.sum(th * (1.0 / v - 1.0 / v[k])))


class Sampler:
    def __init__(self, data: Dataset, cprior: ColumnPrior, hprior: HypoPrior, tprior: TermPrior,
                 nprior: NoisePrior, settings: Settings, rng: np.random.Generator):
        self.d = data
        self.cp = cprior
        self.hp = hprior
        self.tp = tprior
        self.np_ = nprior
        self.s = settings
        self.rng = rng
        d = data
        # active terms (station-phase pairs with at least one pick)
        self.term_ids = np.unique(d.pk_term)
        self.nT = self.term_ids.size
        self.pk_a = np.searchsorted(self.term_ids, d.pk_term)
        self.a_sta = self.term_ids // 2
        self.a_ph = self.term_ids % 2
        self.n_groups = len(d.group_names)
        self.nH = 2 * self.n_groups
        self.a_h = d.sta_group[self.a_sta] * 2 + self.a_ph                  # hyper index of each term
        inf = {int(k): v for k, v in tprior.informative.items()}
        self.a_inf = np.array([int(t) in inf for t in self.term_ids])
        self.a_inf_m = np.array([inf[int(t)][0] if int(t) in inf else 0.0 for t in self.term_ids])
        self.a_inf_e = np.array([inf[int(t)][1] if int(t) in inf else 1.0 for t in self.term_ids])
        self.a_inf_h = [inf[int(t)][2] if int(t) in inf else None for t in self.term_ids]
        self.has_col_dep = any(h is not None and self.a_inf[i] for i, h in enumerate(self.a_inf_h))
        self.ev_n = np.bincount(d.pk_ev, minlength=d.n_ev)
        self.isP = d.pk_ph == 0
        self.iP = np.flatnonzero(self.isP)
        self.iS = np.flatnonzero(~self.isP)
        self.acc = {m: [0, 0] for m in VEL_MOVES + ("epi", "depth", "noise")}
        self.steps = dict(move=settings.step_z, vp=settings.step_vp, vpvs=settings.step_r)
        self.prior_only = False          # tests: switch the likelihood off (prior sampling)
        self.timing = {"forward_s": 0.0, "n_forward": 0}

    # ------------------------------------------------------------------ state
    def random_state(self):
        s, rng, cp, d = self.s, self.rng, self.cp, self.d
        while True:
            k = int(rng.integers(s.init_k[0], s.init_k[1] + 1))
            z = np.sort(rng.uniform(0.0, min(cp.zmax, s.init_zmax), k))
            lo, hi, rlo, rhi = cp.envelope.bounds(z)
            vp = np.sort(rng.uniform(lo, hi))                                 # increasing with depth
            vp = np.clip(vp, lo, hi)
            r = rng.uniform(rlo, np.minimum(rhi, 2.5))
            if np.isfinite(cp.log_prior(z, vp, r)):
                try:
                    nodes_to_layers(z, vp, r)
                    break
                except ValueError:
                    continue
        # hypocentres: near the station of the earliest pick, random depth below the local surface
        first = np.zeros(d.n_ev, int)
        for i in range(d.n_ev):
            m = np.flatnonzero(d.pk_ev == i)
            first[i] = d.pk_sta[m[np.argmin(d.pk_t[m])]]
        hx = np.empty(d.n_ev)
        hy = np.empty(d.n_ev)
        hz = np.empty(d.n_ev)
        for i in range(d.n_ev):
            for _ in range(10000):
                rr = s.init_epi_km * np.sqrt(rng.uniform())
                th = rng.uniform(0, 2 * np.pi)
                x = d.sta_x[first[i]] + rr * np.cos(th)
                y = d.sta_y[first[i]] + rr * np.sin(th)
                w = float(self.hp.surface(x, y))
                ze = w + rng.uniform(*s.init_z)
                if self.hp.inside(np.array([x]), np.array([y]), np.array([ze]))[0]:
                    hx[i], hy[i], hz[i] = x, y, ze
                    break
            else:
                raise RuntimeError(f"no start position inside the hypocentre prior for event {i}")
        st = dict(z=z, vp=vp, r=r, hx=hx, hy=hy, hz=hz, tau=np.zeros(self.nT), mu=np.zeros(self.nH),
                  sig=np.full(self.nH, s.init_sigma), lam=np.full(2, s.init_lam))
        return st

    # ------------------------------------------------------------------ forward and likelihood
    def predict(self, z, vp, r, hx, hy, hz):
        """Travel times (s) of every pick for a column (nodes) and hypocentres (no terms, no origin time)."""
        t0 = time.perf_counter()
        d = self.d
        tops, vpl, vsl = nodes_to_layers(z, vp, r)
        e, st = d.pk_ev, d.pk_sta
        D = np.hypot(hx[e] - d.sta_x[st], hy[e] - d.sta_y[st])
        zc = hz[e] - d.sta_w[st]                      # source depth below the station's solid surface
        T = np.empty(d.n_pk)
        T[self.iP] = first_arrival(tops, vpl, D[self.iP], zc[self.iP], 0.0)
        T[self.iS] = first_arrival(tops, vsl, D[self.iS], zc[self.iS], 0.0)
        self.timing["forward_s"] += time.perf_counter() - t0
        self.timing["n_forward"] += 1
        return T

    def ev_loglik(self, T, tau, lam):
        """Per-event log-likelihood with the origin time marginalised (flat prior)."""
        d = self.d
        sig = lam[d.pk_ph] * d.pk_err
        w = 1.0 / (sig * sig)
        r = d.pk_t - T - tau[self.pk_a]
        E = d.n_ev
        W = np.bincount(d.pk_ev, w, E)
        A = np.bincount(d.pk_ev, w * r, E)
        B = np.bincount(d.pk_ev, w * r * r, E)
        C = -np.bincount(d.pk_ev, np.log(sig), E) - 0.5 * self.ev_n * LOG2PI
        return C - 0.5 * (B - A * A / W) + 0.5 * (LOG2PI - np.log(W))

    def term_prior_means(self, z, vp, r):
        """Prior mean and sd of each term for the informative ones (column-dependent when h_a is given)."""
        m = self.a_inf_m.copy()
        if self.has_col_dep:
            tops, vpl, vsl = nodes_to_layers(z, vp, r)
            for i in np.flatnonzero(self.a_inf):
                h = self.a_inf_h[i]
                if h is not None:
                    m[i] -= column_delay(tops, vpl if self.a_ph[i] == 0 else vsl, h)
        return m

    def log_term_prior(self, st, inf_mean=None):
        tau = st["tau"]
        out = 0.0
        hier = ~self.a_inf
        if hier.any():
            mu = st["mu"][self.a_h[hier]]
            sg = st["sig"][self.a_h[hier]]
            out += float(np.sum(-0.5 * ((tau[hier] - mu) / sg) ** 2 - np.log(sg) - 0.5 * LOG2PI))
        if self.a_inf.any():
            m = inf_mean if inf_mean is not None else self.term_prior_means(st["z"], st["vp"], st["r"])
            e = self.a_inf_e[self.a_inf]
            out += float(np.sum(-0.5 * ((tau[self.a_inf] - m[self.a_inf]) / e) ** 2 - np.log(e) - 0.5 * LOG2PI))
        return out

    # ------------------------------------------------------------------ column moves
    def _q_birth(self, zb, vpb, rb, z, vp, r):
        """log proposal density of a born node (zb, vpb, rb) given the column (z, vp, r) without it."""
        if self.s.birth_mode == "prior":
            return self.cp.envelope.log_density(np.array([zb]), np.array([vpb]), np.array([rb]))[0] \
                - np.log(self.cp.zmax)
        vc, vsc = profile(z, vp, r, [zb])
        rc = vc[0] / vsc[0]
        s = self.s
        return (-np.log(self.cp.zmax) - 0.5 * ((vpb - vc[0]) / s.birth_vp) ** 2 - np.log(s.birth_vp)
                - 0.5 * ((rb - rc) / s.birth_r) ** 2 - np.log(s.birth_r) - LOG2PI)

    def column_move(self, st, cache, kind):
        s, rng, cp = self.s, self.rng, self.cp
        z, vp, r = st["z"], st["vp"], st["r"]
        k = z.size
        log_extra = 0.0
        stp = self.steps
        if kind == "birth":
            if k >= cp.kmax:
                return False
            zb = rng.uniform(0.0, cp.zmax)
            if s.birth_mode == "prior":
                lo, hi, rlo, rhi = cp.envelope.bounds(zb)
                vpb, rb = rng.uniform(lo, hi), rng.uniform(rlo, rhi)
            else:
                vc, vsc = profile(z, vp, r, [zb])
                vpb = vc[0] + s.birth_vp * rng.standard_normal()
                rb = vc[0] / vsc[0] + s.birth_r * rng.standard_normal()
            lg = cp.envelope.log_density(np.array([zb]), np.array([vpb]), np.array([rb]))[0] - np.log(cp.zmax)
            if not np.isfinite(lg):
                return False
            log_extra = lg - self._q_birth(zb, vpb, rb, z, vp, r)
            z2, vp2, r2 = np.append(z, zb), np.append(vp, vpb), np.append(r, rb)
        elif kind == "death":
            if k <= cp.kmin:
                return False
            i = int(rng.integers(k))
            z2, vp2, r2 = np.delete(z, i), np.delete(vp, i), np.delete(r, i)
            lg = cp.envelope.log_density(z[i:i + 1], vp[i:i + 1], r[i:i + 1])[0] - np.log(cp.zmax)
            log_extra = -(lg - self._q_birth(z[i], vp[i], r[i], z2, vp2, r2))
        elif kind == "move":
            i = int(rng.integers(k))
            zn = z[i] + stp["move"] * rng.standard_normal()
            if zn < 0.0 or zn > cp.zmax:
                return False
            z2, vp2, r2 = z.copy(), vp, r
            z2[i] = zn
            log_extra = (cp.envelope.log_density(z2[i:i + 1], vp[i:i + 1], r[i:i + 1])[0]
                         - cp.envelope.log_density(z[i:i + 1], vp[i:i + 1], r[i:i + 1])[0])
        elif kind == "vp":
            i = int(rng.integers(k))
            vp2 = vp.copy()
            vp2[i] += stp["vp"] * rng.standard_normal()
            z2, r2 = z, r
            log_extra = cp.envelope.log_density(z[i:i + 1], vp2[i:i + 1], r[i:i + 1])[0] \
                - cp.envelope.log_density(z[i:i + 1], vp[i:i + 1], r[i:i + 1])[0]
        elif kind == "vpvs":
            i = int(rng.integers(k))
            r2 = r.copy()
            r2[i] += stp["vpvs"] * rng.standard_normal()
            z2, vp2 = z, vp
            log_extra = cp.envelope.log_density(z[i:i + 1], vp[i:i + 1], r2[i:i + 1])[0] \
                - cp.envelope.log_density(z[i:i + 1], vp[i:i + 1], r[i:i + 1])[0]
        else:
            raise ValueError(kind)
        if not np.isfinite(log_extra):
            return False
        try:
            if self.prior_only:
                nodes_to_layers(z2, vp2, r2)
                T2, ll2 = cache["T"], cache["ll"]
            else:
                T2 = self.predict(z2, vp2, r2, st["hx"], st["hy"], st["hz"])
                ll2 = self.ev_loglik(T2, st["tau"], st["lam"])
        except ValueError:                       # coincident nodes (measure zero): reject
            return False
        dlp = 0.0
        if self.has_col_dep:
            st2 = dict(st, z=z2, vp=vp2, r=r2)
            dlp = self.log_term_prior(st2) - self.log_term_prior(st)
        log_a = float(ll2.sum() - cache["ll"].sum()) + log_extra + dlp
        if np.log(rng.uniform()) < log_a:
            st["z"], st["vp"], st["r"] = z2, vp2, r2
            cache["T"], cache["ll"] = T2, ll2
            return True
        return False

    # ------------------------------------------------------------------ hypocentres
    def hypo_move(self, st, cache, depth_only):
        rng, d = self.rng, self.d
        E = d.n_ev
        hx, hy, hz = st["hx"], st["hy"], st["hz"]
        if depth_only:
            nx, ny = hx, hy
        else:
            nx = hx + cache["step_xy"] * rng.standard_normal(E)
            ny = hy + cache["step_xy"] * rng.standard_normal(E)
        nz = hz + cache["step_z"] * rng.standard_normal(E)
        ok = self.hp.inside(nx, ny, nz)
        # events outside the prior keep their position in the trial (their proposal is rejected below)
        tx, ty, tz = np.where(ok, nx, hx), np.where(ok, ny, hy), np.where(ok, nz, hz)
        if self.prior_only:
            T2, ll2 = cache["T"], cache["ll"]
        else:
            T2 = self.predict(st["z"], st["vp"], st["r"], tx, ty, tz)
            ll2 = self.ev_loglik(T2, st["tau"], st["lam"])
        acc = ok & (np.log(rng.uniform(size=E)) < ll2 - cache["ll"])
        st["hx"], st["hy"], st["hz"] = np.where(acc, tx, hx), np.where(acc, ty, hy), np.where(acc, tz, hz)
        pk = acc[d.pk_ev]
        cache["T"] = np.where(pk, T2, cache["T"])
        cache["ll"] = np.where(acc, ll2, cache["ll"])
        key = "depth" if depth_only else "epi"
        cache["acc_ev_" + key] += acc
        cache["n_ev_" + key] += 1
        self.acc[key][0] += int(acc.sum())
        self.acc[key][1] += E

    # ------------------------------------------------------------------ station terms and hyperparameters
    def gibbs_terms(self, st, cache):
        """Exact joint Gibbs draw of (terms, hyper-means) given everything else, origin times marginalised."""
        mean, L = self.terms_conditional(st, cache["T"])
        x = mean + np.linalg.solve(L.T, self.rng.standard_normal(mean.size))
        st["tau"], st["mu"] = x[:self.nT], x[self.nT:]
        cache["ll"] = self.ev_loglik(cache["T"], st["tau"], st["lam"])

    def terms_conditional(self, st, T):
        """Mean and Cholesky factor of the precision of (terms, hyper-means) given the rest (Gaussian)."""
        d = self.d
        nT, nH, E = self.nT, self.nH, d.n_ev
        sig = st["lam"][d.pk_ph] * d.pk_err
        w = 1.0 / (sig * sig)
        r0 = d.pk_t - T
        W = np.bincount(d.pk_ev, w, E)
        A = np.bincount(d.pk_ev, w * r0, E)
        U = np.zeros((E, nT))
        U[d.pk_ev, self.pk_a] = w / np.sqrt(W[d.pk_ev])
        Q = np.diag(np.bincount(self.pk_a, w, nT)) - U.T @ U
        b = np.bincount(self.pk_a, w * r0, nT) - U.T @ (A / np.sqrt(W))
        n = nT + nH
        P = np.zeros((n, n))
        lin = np.zeros(n)
        P[:nT, :nT] = Q
        lin[:nT] = b
        hier = ~self.a_inf
        ih = np.flatnonzero(hier)
        prec = 1.0 / st["sig"][self.a_h[ih]] ** 2
        P[ih, ih] += prec
        P[ih, nT + self.a_h[ih]] -= prec
        P[nT + self.a_h[ih], ih] -= prec
        np.add.at(P, (nT + self.a_h[ih], nT + self.a_h[ih]), prec)
        P[np.arange(nT, n), np.arange(nT, n)] += 1.0 / self.tp.s0 ** 2
        lin[nT:] += self.tp.mu0 / self.tp.s0 ** 2
        if self.a_inf.any():
            ii = np.flatnonzero(self.a_inf)
            m = self.term_prior_means(st["z"], st["vp"], st["r"])
            P[ii, ii] += 1.0 / self.a_inf_e[ii] ** 2
            lin[ii] += m[ii] / self.a_inf_e[ii] ** 2
        L = np.linalg.cholesky(P)
        mean = np.linalg.solve(L.T, np.linalg.solve(L, lin))
        return mean, L

    def gibbs_sigma(self, st):
        rng, tp = self.rng, self.tp
        hier = ~self.a_inf
        for h in range(self.nH):
            m = hier & (self.a_h == h)
            nh = int(m.sum())
            if nh == 0:
                st["sig"][h] = rng.uniform(tp.sig_lo, tp.sig_hi)      # no term: prior draw
                continue
            S = float(np.sum((st["tau"][m] - st["mu"][h]) ** 2))
            st["sig"][h] = _draw_sigma(rng, nh, S, tp.sig_lo, tp.sig_hi, float(st["sig"][h]))

    def noise_move(self, st, cache):
        rng = self.rng
        for ph in (0, 1):
            lam2 = st["lam"].copy()
            lam2[ph] *= np.exp(self.s.step_loglam * rng.standard_normal())
            if not (self.np_.lo < lam2[ph] < self.np_.hi):
                self.acc["noise"][1] += 1
                continue
            ll2 = self.ev_loglik(cache["T"], st["tau"], lam2)
            log_a = float(ll2.sum() - cache["ll"].sum()) + np.log(lam2[ph] / st["lam"][ph])   # uniform prior on lambda
            self.acc["noise"][1] += 1
            if np.log(rng.uniform()) < log_a:
                st["lam"], cache["ll"] = lam2, ll2
                self.acc["noise"][0] += 1

    def draw_origin(self, st, cache):
        """Origin-time draw per event (s, relative to the event reference time), for reporting only."""
        d = self.d
        sig = st["lam"][d.pk_ph] * d.pk_err
        w = 1.0 / sig ** 2
        r = d.pk_t - cache["T"] - st["tau"][self.pk_a]
        W = np.bincount(d.pk_ev, w, d.n_ev)
        return np.bincount(d.pk_ev, w * r, d.n_ev) / W + self.rng.standard_normal(d.n_ev) / np.sqrt(W)

    # ------------------------------------------------------------------ driver
    def run(self, n_warm, n_burn, n_samp, thin, depth_grid, state=None, log=None, log_every=500):
        s, rng = self.s, self.rng
        st = state if state is not None else self.random_state()
        E = self.d.n_ev
        cache = dict(step_xy=np.full(E, s.step_xy0), step_z=np.full(E, s.step_z0))
        for key in ("epi", "depth"):
            cache["acc_ev_" + key] = np.zeros(E)
            cache["n_ev_" + key] = 0
        cache["T"] = self.predict(st["z"], st["vp"], st["r"], st["hx"], st["hy"], st["hz"])
        cache["ll"] = self.ev_loglik(cache["T"], st["tau"], st["lam"])
        probs = np.asarray(s.move_probs, float) / np.sum(s.move_probs)
        self.steps = steps = dict(move=s.step_z, vp=s.step_vp, vpvs=s.step_r)
        out = {k: [] for k in ("ll", "k", "lam", "mu", "sig", "tau", "hx", "hy", "hz", "t0", "vp_prof", "vs_prof",
                               "z_nodes", "vp_nodes", "r_nodes")}
        trace = {k: [] for k in ("sweep", "ll", "k", "lamP", "lamS")}
        n_tot = n_warm + n_burn + n_samp
        t_start = time.perf_counter()
        win = {m: [0, 0] for m in VEL_MOVES}
        for it in range(n_tot):
            stage = "warm" if it < n_warm else ("burn" if it < n_warm + n_burn else "samp")
            if stage != "warm":
                for _ in range(s.n_vel):
                    kind = VEL_MOVES[rng.choice(5, p=probs)]
                    a = self.column_move(st, cache, kind)
                    self.acc[kind][0] += int(a)
                    self.acc[kind][1] += 1
                    win[kind][0] += int(a)
                    win[kind][1] += 1
            self.hypo_move(st, cache, depth_only=bool(it % 2))
            self.gibbs_terms(st, cache)
            self.gibbs_sigma(st)
            self.noise_move(st, cache)
            # adaptation (warm-up and burn-in only; frozen before sampling)
            if stage != "samp" and (it + 1) % s.adapt_every == 0:
                for key, sk in (("epi", "step_xy"), ("depth", "step_z")):
                    n = max(cache["n_ev_" + key], 1)
                    a = cache["acc_ev_" + key] / n
                    cache[sk] = np.clip(cache[sk] * np.exp(0.6 * (a - s.target_acc)), 0.01, 20.0)
                    cache["acc_ev_" + key][:] = 0
                    cache["n_ev_" + key] = 0
                for m in ("move", "vp", "vpvs"):
                    if win[m][1] >= 10:
                        a = win[m][0] / win[m][1]
                        lo = {"move": 0.02, "vp": 0.005, "vpvs": 0.002}[m]
                        hi = {"move": 10.0, "vp": 1.0, "vpvs": 0.5}[m]
                        steps[m] = float(np.clip(steps[m] * np.exp(0.6 * (a - s.target_acc)), lo, hi))
                for m in VEL_MOVES:
                    win[m] = [0, 0]
            if (it + 1) % 10 == 0:
                trace["sweep"].append(it + 1)
                trace["ll"].append(float(cache["ll"].sum()))
                trace["k"].append(int(st["z"].size))
                trace["lamP"].append(float(st["lam"][0]))
                trace["lamS"].append(float(st["lam"][1]))
            if stage == "samp" and (it - n_warm - n_burn + 1) % thin == 0:
                out["ll"].append(float(cache["ll"].sum()))
                out["k"].append(int(st["z"].size))
                out["lam"].append(st["lam"].copy())
                out["mu"].append(st["mu"].copy())
                out["sig"].append(st["sig"].copy())
                out["tau"].append(st["tau"].copy())
                out["hx"].append(st["hx"].copy())
                out["hy"].append(st["hy"].copy())
                out["hz"].append(st["hz"].copy())
                out["t0"].append(self.draw_origin(st, cache))
                vpp, vsp = profile(st["z"], st["vp"], st["r"], depth_grid)
                out["vp_prof"].append(vpp)
                out["vs_prof"].append(vsp)
                pad = np.full(self.cp.kmax, np.nan)
                for key, src in (("z_nodes", "z"), ("vp_nodes", "vp"), ("r_nodes", "r")):
                    a = pad.copy()
                    a[: st[src].size] = st[src]
                    out[key].append(a)
            if log is not None and ((it + 1) % log_every == 0 or it == n_tot - 1):
                el = time.perf_counter() - t_start
                ar = {m: (self.acc[m][0] / self.acc[m][1] if self.acc[m][1] else np.nan) for m in self.acc}
                log(f"sweep {it + 1}/{n_tot} [{stage}] ll {cache['ll'].sum():.1f} k {st['z'].size} "
                    f"lam {st['lam'][0]:.3f} {st['lam'][1]:.3f} sig {np.round(st['sig'], 3).tolist()} "
                    f"acc " + " ".join(f"{m}:{v:.2f}" for m, v in ar.items()) + f" | {el:.0f} s")
        res = {k: np.asarray(v) for k, v in out.items()}
        res["trace"] = {k: np.asarray(v) for k, v in trace.items()}
        res["acc"] = {m: list(v) for m, v in self.acc.items()}
        res["final_steps"] = dict(steps, step_xy=cache["step_xy"], step_z=cache["step_z"])
        res["timing"] = dict(self.timing, wall_s=time.perf_counter() - t_start, sweeps=n_tot)
        res["final_state"] = {k: (np.copy(v) if isinstance(v, np.ndarray) else v) for k, v in st.items()}
        return res


def _draw_sigma(rng, n, S, lo, hi, current, max_tries=2000):
    """Update sigma with target p(sigma) ~ sigma^-n exp(-S / (2 sigma^2)) on [lo, hi] (uniform prior on sigma).

    Exact draw: sigma^2 ~ InvGamma((n - 1) / 2, S / 2) truncated, by rejection. When n < 2 or the rejection fails
    (a state-independent event), one slice-sampling step on log sigma from the current value (a kernel that also
    leaves the target invariant), so the mixture of the two kernels is valid."""
    if n >= 2 and S > 0:
        a, bsc = 0.5 * (n - 1), 0.5 * S
        for _ in range(max_tries):
            v = bsc / rng.gamma(a)
            if lo * lo <= v <= hi * hi:
                return float(np.sqrt(v))
    # slice sampler on u = log sigma, density ~ exp((1 - n) u - S exp(-2u) / 2) on [log lo, log hi]
    ulo, uhi = np.log(lo), np.log(hi)
    f = lambda u: (1 - n) * u - 0.5 * S * np.exp(-2 * u)  # noqa: E731
    u = float(np.clip(np.log(current), ulo, uhi))
    y = f(u) + np.log(rng.uniform())
    a_, b_ = ulo, uhi
    while True:                                     # shrinkage on the full bracket (bounded support)
        u2 = rng.uniform(a_, b_)
        if f(u2) > y:
            return float(np.exp(u2))
        if u2 < u:
            a_ = u2
        else:
            b_ = u2
