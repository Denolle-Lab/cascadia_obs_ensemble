"""Transdimensional, hierarchical McMC for a minimum-1D column, hypocentres, station terms and noise.

Target (DESIGN.md section 2):
  p(column, hypocentres, terms, mu, sigma, lambda | picks)
    ~ L(picks | column, hypocentres, terms, lambda)  [origin times marginalised analytically, flat prior]
      x p(column) x p(hypocentres) x p(terms | mu, sigma) x p(mu) x p(sigma) x p(lambda)

Moves per sweep:
  * n_vel column moves, each chosen among birth, death, move (node depth), Vp, Vp/Vs (Metropolis-Hastings, reversible
    jump for birth and death, Gaussian birth proposals centred on the current column as Bodin et al. 2012); by default
    (collapse_terms) the terms and hyper-means are integrated out analytically in the acceptance ratio and redrawn
    from their exact conditional when the move is accepted (a blocked move on the joint target);
  * one vectorised hypocentre move (an independent Metropolis step per event: the target factorises over events
    given the rest), alternating epicentre-plus-depth and depth-only proposals;
  * n_shift collective shifts of all hypocentres by one common vector (horizontal, vertical alternately), terms
    integrated out and redrawn as for the column moves;
  * one exact Gibbs draw of all station terms and the hyper-means jointly (Gaussian given the rest);
  * one exact Gibbs draw of each hyper-spread sigma (truncated inverse gamma, uniform prior on sigma);
  * one Metropolis step on each noise scale lambda_P, lambda_S (log random walk, uniform prior on lambda).
  * n_joint joint column-and-depth moves (B2a): a column proposal plus a shift of every event depth along the
    linearised ridge of equal fit plus Gaussian noise, with the exact reverse density (DESIGN.md section 8).
Optional parallel tempering (n_temps > 1): every level runs the sweep above on the likelihood raised to beta; adjacent
levels swap states after each sweep; samples come from the beta = 1 level.
Forward: numpy (bayes1d.forward) or its C port (forward = "c", bayes1d.cforward), equal to 1e-13 s.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.linalg import lapack

from .data import Dataset, Surface
from .forward import first_arrival
from .model import ColumnPrior, nodes_to_layers, profile

LOG2PI = np.log(2.0 * np.pi)
VEL_MOVES = ("birth", "death", "move", "vp", "vpvs")
JOINT_MOVES = tuple("j_" + m for m in VEL_MOVES)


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
    sigma_h ~ U(sig_lo, sig_hi). Optional informative terms (measured sediment delays, off by default):
    tau_a ~ N(m_a - c_a, e_a^2), informative = {term_index: (m_a, e_a, h_a)}, where m_a is the measured one-way
    vertical time (s) through the sediment of thickness h_a (km) under the station for that phase (e.g. 1 / (4 f0) for
    S from the H/V resonance f0) and c_a is the column's own one-way vertical time over 0..h_a (so the term is the
    sediment time the column does not already hold). With h_a = None, m_a is the prior mean of the term itself
    (c_a = 0). Informative terms are not linked to mu and sigma; they also fix the common-shift gauge."""

    mu0: float = 0.0
    s0: float = 0.3                     # network mean of the terms ~ 0: the column holds the common delay (DESIGN 6)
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
    collapse_terms: bool = True          # column moves with the terms and hyper-means integrated out (exact)
    n_shift: int = 2                     # collective hypocentre shift moves per sweep (horizontal, vertical alternately)
    step_shift: float = 0.2              # initial sd of the common shift, km (adapted in burn-in)
    n_temps: int = 1                     # parallel tempering levels (1 = none)
    t_max: float = 1.0                   # hottest temperature (geometric ladder)
    adapt_every: int = 50
    target_acc: float = 0.30
    init_k: tuple = (3, 8)
    init_zmax: float = 30.0
    init_lam: float = 2.0
    init_sigma: float = 0.5
    init_epi_km: float = 20.0            # random start epicentre within this distance of the first-picking station
    init_z: tuple = (0.5, 25.0)          # random start depth, km below the local surface (uniform)
    # B2a additions (defaults leave the B1 sampler unchanged, random-number sequence included)
    forward: str = "numpy"               # "c": the C port of the same forward (bayes1d/_fa.c), equal to 1e-13 s
    n_joint: int = 0                     # joint column-and-depth moves per sweep (DESIGN.md section 8)
    joint_probs: tuple = (0.2, 0.2, 0.2, 0.2, 0.2)
    joint_step_mult: float = 2.0         # initial column steps of the joint move, relative to the plain ones
    joint_noise0: float = 0.10           # initial sd (km) of the depth noise around the ridge shift (adapted in burn-in)
    joint_damp_z: float = 5.0            # km: damping scale of the depth shifts in the ridge least squares
    joint_fd: float = 0.005              # km: finite-difference step of dT/dz
    fix_column: bool = False             # column held fixed (control C1): no column or joint moves
    # L1 additions (defaults leave the B2a sampler unchanged, random-number sequence included)
    level_rng: bool = False              # one random stream per level and one for the swaps (SeedSequence spawned from
                                         # a seed drawn from the sampler's generator): a level's sweep uses only its own
                                         # stream, so updating levels in any order, or on separate processes that meet
                                         # at the swap step, gives the same result bit for bit
    n_redraw: int = 0                    # prior-redraw moves of the column per sweep at the hot levels (L1)
    redraw_t_min: float = float("inf")   # levels with temperature >= redraw_t_min get the prior-redraw moves

    def to_dict(self):
        return asdict(self)


def _chol(P):
    """Lower Cholesky factor (LAPACK dpotrf; raises numpy.linalg.LinAlgError if P is not positive definite)."""
    L, info = lapack.dpotrf(P, lower=1, clean=1)
    if info != 0:
        raise np.linalg.LinAlgError(f"dpotrf info {info}")
    return L


def _tri(L, b, trans=0):
    """Solve L x = b (trans 0) or L' x = b (trans 1) with L lower triangular (LAPACK dtrtrs)."""
    x, info = lapack.dtrtrs(L, b, lower=1, trans=trans)
    if info != 0:
        raise np.linalg.LinAlgError(f"dtrtrs info {info}")
    return x


def column_vtime(tops, v, h):
    """One-way vertical time (s) of the column from depth 0 to depth h (0 when h is None or h <= 0)."""
    if h is None or h <= 0:
        return 0.0
    top = np.asarray(tops, float).copy()
    top[0] = -np.inf                                   # the top layer is continued upward (rock-continued)
    bot = np.append(top[1:], np.inf)
    th = np.clip(np.minimum(bot, h) - np.maximum(top, 0.0), 0.0, None)
    return float(np.sum(th / v))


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
        self.prior_only = False          # tests: switch the likelihood off (prior sampling)
        self.fixed_column = None         # (z, vp, r) nodes used by random_state when settings.fix_column
        self.joint_debug = None          # tests only: "no_hastings" or "symmetric" break the joint move on purpose
        self.level_order = None          # tests only: order in which the levels are swept (default 0..n-1)
        self.redraw_debug = None         # tests only: "untempered" judges the prior redraw at beta = 1 on purpose
        if settings.forward == "c":
            from .cforward import first_arrival_c, first_arrival_ps
            self.fa = first_arrival_c
            self._fa_ps = first_arrival_ps
            self._pk_ph32 = np.ascontiguousarray(data.pk_ph, dtype=np.int32)
        elif settings.forward == "numpy":
            self.fa = first_arrival
        else:
            raise ValueError(f"unknown forward backend {settings.forward}")
        self._lev0 = self.new_level(1.0)
        self.timing = {"forward_s": 0.0, "n_forward": 0}

    # ------------------------------------------------------------------ state
    def random_state(self):
        s, rng, cp, d = self.s, self.rng, self.cp, self.d
        while s.fix_column:
            if self.fixed_column is None:
                raise ValueError("fix_column needs sampler.fixed_column = (z, vp, r)")
            z, vp, r = (np.array(a, float).copy() for a in self.fixed_column)
            nodes_to_layers(z, vp, r)
            break
        while not s.fix_column:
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
        if self.s.forward == "c":
            T = self._fa_ps(tops, vpl, vsl, D, zc, self._pk_ph32)
        else:
            T = np.empty(d.n_pk)
            T[self.iP] = self.fa(tops, vpl, D[self.iP], zc[self.iP], 0.0)
            T[self.iS] = self.fa(tops, vsl, D[self.iS], zc[self.iS], 0.0)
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
                    m[i] -= column_vtime(tops, vpl if self.a_ph[i] == 0 else vsl, h)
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

    def new_level(self, beta=1.0):
        """Per-temperature settings and counters (stay with the temperature when states are swapped)."""
        E, s = self.d.n_ev, self.s
        jm = s.joint_step_mult
        lev = dict(beta=float(beta), steps=dict(move=s.step_z, vp=s.step_vp, vpvs=s.step_r, shift_xy=s.step_shift,
                                                shift_z=s.step_shift),
                   jsteps=dict(move=jm * s.step_z, vp=jm * s.step_vp, vpvs=jm * s.step_r, noise=s.joint_noise0),
                   step_xy=np.full(E, s.step_xy0), step_z=np.full(E, s.step_z0),
                   acc={m: [0, 0] for m in VEL_MOVES + ("epi", "depth", "shift_xy", "shift_z", "noise") + JOINT_MOVES
                        + ("redraw",)},
                   win={m: [0, 0] for m in VEL_MOVES + ("shift_xy", "shift_z") + JOINT_MOVES + ("j_all",)})
        for key in ("epi", "depth"):
            lev["acc_ev_" + key] = np.zeros(E)
            lev["n_ev_" + key] = 0
        return lev

    def _propose_column(self, st, kind, stp):
        """Column proposal of one move kind with step sizes stp. Returns (z2, vp2, r2, log_extra) or None when the
        proposal is rejected before any forward (outside the support, k at a bound). log_extra = log prior ratio of
        the column + log proposal ratio (reversible jump for birth and death). The random draws are those of the B1
        column_move, in the same order."""
        s, rng, cp = self.s, self.rng, self.cp
        z, vp, r = st["z"], st["vp"], st["r"]
        k = z.size
        log_extra = 0.0
        if kind == "birth":
            if k >= cp.kmax:
                return None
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
                return None
            log_extra = lg - self._q_birth(zb, vpb, rb, z, vp, r)
            z2, vp2, r2 = np.append(z, zb), np.append(vp, vpb), np.append(r, rb)
        elif kind == "death":
            if k <= cp.kmin:
                return None
            i = int(rng.integers(k))
            z2, vp2, r2 = np.delete(z, i), np.delete(vp, i), np.delete(r, i)
            lg = cp.envelope.log_density(z[i:i + 1], vp[i:i + 1], r[i:i + 1])[0] - np.log(cp.zmax)
            log_extra = -(lg - self._q_birth(z[i], vp[i], r[i], z2, vp2, r2))
        elif kind == "move":
            i = int(rng.integers(k))
            zn = z[i] + stp["move"] * rng.standard_normal()
            if zn < 0.0 or zn > cp.zmax:
                return None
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
            return None
        return z2, vp2, r2, log_extra

    def column_move(self, st, cache, kind, lev=None):
        lev = lev if lev is not None else self._lev0
        prop = self._propose_column(st, kind, lev["steps"])
        if prop is None:
            return False
        z2, vp2, r2, log_extra = prop
        rng = self.rng
        try:
            if self.prior_only:
                nodes_to_layers(z2, vp2, r2)
                T2, ll2 = cache["T"], cache["ll"]
            else:
                T2 = self.predict(z2, vp2, r2, st["hx"], st["hy"], st["hz"])
                ll2 = self.ev_loglik(T2, st["tau"], st["lam"])
        except ValueError:                       # coincident nodes (measure zero): reject
            return False
        if self.s.collapse_terms and not self.prior_only:
            # terms and hyper-means integrated out; on acceptance they are drawn from their new conditional
            lm1 = self._current_lm(st, cache, lev)
            lm2, mean2, L2 = self.log_marginal_terms(st, T2, lev["beta"], col=(z2, vp2, r2))
            if np.log(rng.uniform()) < lm2 - lm1 + log_extra:
                st["z"], st["vp"], st["r"] = z2, vp2, r2
                cache["T"], cache["lm"] = T2, lm2
                self._set_terms_from(st, cache, mean2, L2, T2)
                return True
            return False
        dlp = 0.0
        if self.has_col_dep:
            st2 = dict(st, z=z2, vp=vp2, r=r2)
            dlp = self.log_term_prior(st2) - self.log_term_prior(st)
        log_a = lev["beta"] * float(ll2.sum() - cache["ll"].sum()) + log_extra + dlp
        if np.log(rng.uniform()) < log_a:
            st["z"], st["vp"], st["r"] = z2, vp2, r2
            cache["T"], cache["ll"], cache["lm"] = T2, ll2, None
            return True
        return False

    # ------------------------------------------------------------------ joint column-and-depth move (B2a)
    def term_prior_precision(self, st):
        """Prior precision of each term used to damp the ridge least squares: 1/sigma_h^2 (hierarchical) or
        1/e_a^2 (informative)."""
        prec = 1.0 / st["sig"][self.a_h] ** 2
        if self.a_inf.any():
            prec = np.where(self.a_inf, 1.0 / self.a_inf_e ** 2, prec)
        return prec

    def ridge_shift(self, col_from, col_to, hx, hy, hz, T_from, lam, prec_tau):
        """Depth shift of every event along the linearised ridge of a column change col_from -> col_to.

        Linearise the predicted times around (col_from, hz): dT = T(col_to, hz) - T(col_from, hz) and G = dT/dz of
        each pick with respect to its own event's depth (one-sided finite difference, step joint_fd). Find the depth
        shifts dz (one per event) and term shifts dtau that, with the origin times free (eliminated per event), best
        cancel dT in weighted least squares (weights 1/(lambda err)^2), damped by sum dz^2 / joint_damp_z^2 and by the
        terms' prior precisions. Returns dz (km). A deterministic function of (col_from, col_to, epicentres, depths,
        lambda, sigma): the reverse move evaluates the same function from the proposed state."""
        d, E, nT = self.d, self.d.n_ev, self.nT
        fd = self.s.joint_fd
        T_to = self.predict(*col_to, hx, hy, hz)
        T_fd = self.predict(*col_from, hx, hy, hz + fd)
        G = (T_fd - T_from) / fd
        dT = T_to - T_from
        sig = lam[d.pk_ph] * d.pk_err
        w = 1.0 / (sig * sig)
        e, a = d.pk_ev, self.pk_a
        W = np.bincount(e, w, E)
        Gt = G - (np.bincount(e, w * G, E) / W)[e]
        dTt = dT - (np.bincount(e, w * dT, E) / W)[e]
        n = E + nT
        N = np.zeros((n, n))
        idx = np.arange(E)
        N[idx, idx] = np.bincount(e, w * Gt * Gt, E) + 1.0 / self.s.joint_damp_z ** 2
        N[e, E + a] = w * Gt
        N[E + a, e] = w * Gt
        U = np.zeros((E, nT))
        U[e, a] = w / np.sqrt(W[e])
        N[E:, E:] = np.diag(np.bincount(a, w, nT) + prec_tau) - U.T @ U
        rhs = np.concatenate((-np.bincount(e, w * Gt * dTt, E), -np.bincount(a, w * dTt, nT)))
        L = _chol(N)
        x = _tri(L, _tri(L, rhs), 1)
        return x[:E]

    def joint_move(self, st, cache, kind, lev=None):
        """Column change with every event depth moved along its linearised ridge (Metropolis-Hastings, terms and
        hyper-means integrated out and redrawn on acceptance, as the plain column moves).

        Forward: column proposal c -> c' of the given kind (plain proposal, its own step sizes), then
        z'_i = z_i + dz_i(c -> c', z) + s * eps_i, eps_i ~ N(0, 1), with dz from ridge_shift and s the level's joint
        noise. Reverse: c' -> c by the reverse column proposal and z_i = z'_i + dz_i(c' -> c, z') + s * eps'_i. The
        acceptance ratio contains the exact densities of both depth proposals:
          log a = lm(c', z') - lm(c, z) + log_extra(column) + sum log N(z - z' - dz_rev; 0, s^2)
                  - sum log N(z' - z - dz_fwd; 0, s^2),
        where lm is the collapsed log target and log_extra the column prior and column proposal ratio (reversible
        jump for birth and death). Epicentres, noise scales and hyper-spreads do not change."""
        lev = lev if lev is not None else self._lev0
        rng, E = self.rng, self.d.n_ev
        key = "j_" + kind
        lev["acc"][key][1] += 1
        lev["win"][key][1] += 1
        lev["win"]["j_all"][1] += 1
        prop = self._propose_column(st, kind, lev["jsteps"])
        if prop is None:
            return False
        z2, vp2, r2, log_extra = prop
        c1, c2 = (st["z"], st["vp"], st["r"]), (z2, vp2, r2)
        hx, hy, hz = st["hx"], st["hy"], st["hz"]
        prec = self.term_prior_precision(st)
        s_n = lev["jsteps"]["noise"]
        try:
            nodes_to_layers(z2, vp2, r2)
            dz_f = self.ridge_shift(c1, c2, hx, hy, hz, cache["T"], st["lam"], prec)
        except (ValueError, np.linalg.LinAlgError):
            return False
        eps = rng.standard_normal(E)
        hz2 = hz + dz_f + s_n * eps
        if not np.all(self.hp.inside(hx, hy, hz2)):
            return False
        T2 = self.predict(*c2, hx, hy, hz2)
        try:
            dz_r = self.ridge_shift(c2, c1, hx, hy, hz2, T2, st["lam"], prec)
        except np.linalg.LinAlgError:
            return False
        if self.joint_debug == "symmetric":          # tests only: assume dz_rev = -dz_fwd (wrong in general)
            dz_r = -dz_f
        eps_r = (hz - hz2 - dz_r) / s_n
        log_q = -0.5 * float(eps_r @ eps_r) + 0.5 * float(eps @ eps)
        if self.joint_debug == "no_hastings":        # tests only: drop the depth proposal ratio
            log_q = 0.0
        if self.prior_only:
            dlm, mean2, L2 = 0.0, None, None
        else:
            lm1 = self._current_lm(st, cache, lev)
            st2 = dict(st, hz=hz2)
            lm2, mean2, L2 = self.log_marginal_terms(st2, T2, lev["beta"], col=c2)
            dlm = lm2 - lm1
        if np.log(rng.uniform()) < dlm + log_extra + log_q:
            st["z"], st["vp"], st["r"] = z2, vp2, r2
            st["hz"] = hz2
            if self.prior_only:
                cache["T"] = T2
            else:
                cache["T"], cache["lm"] = T2, lm2
                self._set_terms_from(st, cache, mean2, L2, T2)
            lev["acc"][key][0] += 1
            lev["win"][key][0] += 1
            lev["win"]["j_all"][0] += 1
            return True
        return False

    # ------------------------------------------------------------------ prior redraw of the column (L1)
    def prior_column(self):
        """One draw of the column from its prior: k uniform on kmin..kmax, then k nodes i.i.d. (depth uniform on
        [0, zmax], Vp and Vp/Vs uniform within the envelope at that depth). Coincident nodes (measure zero) are
        redrawn."""
        cp, rng = self.cp, self.rng
        while True:
            k = int(rng.integers(cp.kmin, cp.kmax + 1))
            z = rng.uniform(0.0, cp.zmax, k)
            lo, hi, rlo, rhi = cp.envelope.bounds(z)
            vp, r = rng.uniform(lo, hi), rng.uniform(rlo, rhi)
            try:
                nodes_to_layers(z, vp, r)
                return z, vp, r
            except ValueError:
                continue

    def redraw_move(self, st, cache, lev=None):
        """Independence Metropolis-Hastings move of the whole column with the column prior as proposal (stage L1,
        "hot levels redrawn from the prior"). On unordered node sets the proposal density equals the prior density
        (k uniform, k i.i.d. nodes), so the two cancel and the acceptance is min(1, exp(lm' - lm)), lm the collapsed
        target at the level's beta (terms and hyper-means integrated out, redrawn on acceptance, as every collapsed
        column move). Hypocentres, sigma and lambda do not change. Replacing a state by a prior draw without this test
        would not leave the level's target invariant (unless beta = 0)."""
        lev = lev if lev is not None else self._lev0
        lev["acc"]["redraw"][1] += 1
        z2, vp2, r2 = self.prior_column()
        if self.prior_only:
            st["z"], st["vp"], st["r"] = z2, vp2, r2
            lev["acc"]["redraw"][0] += 1
            return True
        T2 = self.predict(z2, vp2, r2, st["hx"], st["hy"], st["hz"])
        if self.redraw_debug == "untempered":       # tests only: the acceptance ignores the level's temperature
            lm1 = self.log_marginal_terms(st, cache["T"], 1.0)[0]
            lm2 = self.log_marginal_terms(st, T2, 1.0, col=(z2, vp2, r2))[0]
            if np.log(self.rng.uniform()) < lm2 - lm1:
                st["z"], st["vp"], st["r"] = z2, vp2, r2
                cache["T"], cache["lm"] = T2, None
                self.gibbs_terms(st, cache, lev)
                lev["acc"]["redraw"][0] += 1
                return True
            return False
        lm1 = self._current_lm(st, cache, lev)
        lm2, mean2, L2 = self.log_marginal_terms(st, T2, lev["beta"], col=(z2, vp2, r2))
        if np.log(self.rng.uniform()) < lm2 - lm1:
            st["z"], st["vp"], st["r"] = z2, vp2, r2
            cache["T"], cache["lm"] = T2, lm2
            self._set_terms_from(st, cache, mean2, L2, T2)
            lev["acc"]["redraw"][0] += 1
            return True
        return False

    # ------------------------------------------------------------------ collective hypocentre shift
    def shift_move(self, st, cache, vertical, lev=None):
        """Shift every hypocentre by one common vector (horizontal or vertical), with the terms and hyper-means
        integrated out and redrawn on acceptance: moves along the ridge where a common translation of the events is
        traded against the station terms."""
        lev = lev if lev is not None else self._lev0
        rng, E = self.rng, self.d.n_ev
        key = "shift_z" if vertical else "shift_xy"
        stp = lev["steps"][key]
        dx = np.zeros(3)
        if vertical:
            dx[2] = stp * rng.standard_normal()
        else:
            dx[:2] = stp * rng.standard_normal(2)
        nx, ny, nz = st["hx"] + dx[0], st["hy"] + dx[1], st["hz"] + dx[2]
        lev["acc"][key][1] += 1
        lev["win"][key][1] += 1
        if not np.all(self.hp.inside(nx, ny, nz)):
            return False
        T2 = self.predict(st["z"], st["vp"], st["r"], nx, ny, nz)
        lm1 = self._current_lm(st, cache, lev)
        lm2, mean2, L2 = self.log_marginal_terms(st, T2, lev["beta"])
        if np.log(rng.uniform()) < lm2 - lm1:
            st["hx"], st["hy"], st["hz"] = nx, ny, nz
            cache["T"], cache["lm"] = T2, lm2
            self._set_terms_from(st, cache, mean2, L2, T2)
            lev["acc"][key][0] += 1
            lev["win"][key][0] += 1
            return True
        return False

    # ------------------------------------------------------------------ hypocentres
    def hypo_move(self, st, cache, depth_only, lev=None):
        lev = lev if lev is not None else self._lev0
        rng, d = self.rng, self.d
        E = d.n_ev
        hx, hy, hz = st["hx"], st["hy"], st["hz"]
        if depth_only:
            nx, ny = hx, hy
        else:
            nx = hx + lev["step_xy"] * rng.standard_normal(E)
            ny = hy + lev["step_xy"] * rng.standard_normal(E)
        nz = hz + lev["step_z"] * rng.standard_normal(E)
        ok = self.hp.inside(nx, ny, nz)
        # events outside the prior keep their position in the trial (their proposal is rejected below)
        tx, ty, tz = np.where(ok, nx, hx), np.where(ok, ny, hy), np.where(ok, nz, hz)
        if self.prior_only:
            T2, ll2 = cache["T"], cache["ll"]
        else:
            T2 = self.predict(st["z"], st["vp"], st["r"], tx, ty, tz)
            ll2 = self.ev_loglik(T2, st["tau"], st["lam"])
        acc = ok & (np.log(rng.uniform(size=E)) < lev["beta"] * (ll2 - cache["ll"]))
        if acc.any():
            cache["lm"] = None
        st["hx"], st["hy"], st["hz"] = np.where(acc, tx, hx), np.where(acc, ty, hy), np.where(acc, tz, hz)
        pk = acc[d.pk_ev]
        cache["T"] = np.where(pk, T2, cache["T"])
        cache["ll"] = np.where(acc, ll2, cache["ll"])
        key = "depth" if depth_only else "epi"
        lev["acc_ev_" + key] += acc
        lev["n_ev_" + key] += 1
        lev["acc"][key][0] += int(acc.sum())
        lev["acc"][key][1] += E

    # ------------------------------------------------------------------ station terms and hyperparameters
    def gibbs_terms(self, st, cache, lev=None):
        """Exact joint Gibbs draw of (terms, hyper-means) given everything else, origin times marginalised."""
        lev = lev if lev is not None else self._lev0
        mean, L = self.terms_conditional(st, cache["T"], lev["beta"])
        x = mean + _tri(L, self.rng.standard_normal(mean.size), 1)
        st["tau"], st["mu"] = x[:self.nT], x[self.nT:]
        cache["ll"] = self.ev_loglik(cache["T"], st["tau"], st["lam"])

    def terms_system(self, st, T, beta=1.0, col=None):
        """The log target as a function of x = (terms, hyper-means), all else fixed, at inverse temperature beta:
        f(x) = K - x'Px / 2 + lin'x (exact: the data part is quadratic in the terms once the origin times are
        marginalised). col = (z, vp, r) overrides the column of st for the column-dependent informative means.
        Returns P, lin, K."""
        d = self.d
        nT, nH, E = self.nT, self.nH, d.n_ev
        sig = st["lam"][d.pk_ph] * d.pk_err
        w = beta / (sig * sig)
        r0 = d.pk_t - T
        W = np.bincount(d.pk_ev, w, E)
        A = np.bincount(d.pk_ev, w * r0, E)
        B = np.bincount(d.pk_ev, w * r0 * r0, E)
        U = np.zeros((E, nT))
        U[d.pk_ev, self.pk_a] = w / np.sqrt(W[d.pk_ev])
        Q = np.diag(np.bincount(self.pk_a, w, nT)) - U.T @ U
        b = np.bincount(self.pk_a, w * r0, nT) - U.T @ (A / np.sqrt(W))
        n = nT + nH
        P = np.zeros((n, n))
        lin = np.zeros(n)
        P[:nT, :nT] = Q
        lin[:nT] = b
        # data part at x = 0 (beta-tempered log-likelihood, origin times marginalised)
        K = float(np.sum(beta * (-np.bincount(d.pk_ev, np.log(sig), E) - 0.5 * self.ev_n * LOG2PI
                                 + 0.5 * (LOG2PI - np.log(W / beta)))) - 0.5 * np.sum(B - A * A / W))
        hier = ~self.a_inf
        ih = np.flatnonzero(hier)
        sg = st["sig"][self.a_h[ih]]
        prec = 1.0 / sg ** 2
        P[ih, ih] += prec
        P[ih, nT + self.a_h[ih]] -= prec
        P[nT + self.a_h[ih], ih] -= prec
        np.add.at(P, (nT + self.a_h[ih], nT + self.a_h[ih]), prec)
        K += float(np.sum(-np.log(sg) - 0.5 * LOG2PI))
        s0 = self.tp.s0
        P[np.arange(nT, n), np.arange(nT, n)] += 1.0 / s0 ** 2
        lin[nT:] += self.tp.mu0 / s0 ** 2
        K += nH * (-0.5 * self.tp.mu0 ** 2 / s0 ** 2 - np.log(s0) - 0.5 * LOG2PI)
        if self.a_inf.any():
            ii = np.flatnonzero(self.a_inf)
            zc, vc, rc = col if col is not None else (st["z"], st["vp"], st["r"])
            m = self.term_prior_means(zc, vc, rc)[ii]
            e = self.a_inf_e[ii]
            P[ii, ii] += 1.0 / e ** 2
            lin[ii] += m / e ** 2
            K += float(np.sum(-0.5 * m ** 2 / e ** 2 - np.log(e) - 0.5 * LOG2PI))
        return P, lin, K

    def terms_conditional(self, st, T, beta=1.0):
        """Mean and Cholesky factor of the precision of (terms, hyper-means) given the rest (Gaussian; the data
        precision is multiplied by the inverse temperature beta)."""
        P, lin, _ = self.terms_system(st, T, beta)
        L = _chol(P)
        mean = _tri(L, _tri(L, lin), 1)
        return mean, L

    def log_marginal_terms(self, st, T, beta=1.0, col=None):
        """log of the target with (terms, hyper-means) integrated out analytically (everything else fixed), and the
        mean and Cholesky factor of their conditional (to draw them after an accepted collapsed move)."""
        P, lin, K = self.terms_system(st, T, beta, col)
        L = _chol(P)
        y = _tri(L, lin)
        mean = _tri(L, y, 1)
        lm = K + 0.5 * float(y @ y) - float(np.sum(np.log(np.diag(L)))) + 0.5 * lin.size * LOG2PI
        return lm, mean, L

    def _current_lm(self, st, cache, lev):
        """Collapsed log target of the current state, cached until the hypocentres (per-event move), sigma, lambda or
        the temperature of the state change (the terms themselves do not enter it)."""
        if cache.get("lm") is None:
            cache["lm"] = self.log_marginal_terms(st, cache["T"], lev["beta"])[0]
        return cache["lm"]

    def _set_terms_from(self, st, cache, mean, L, T):
        x = mean + _tri(L, self.rng.standard_normal(mean.size), 1)
        st["tau"], st["mu"] = x[:self.nT], x[self.nT:]
        cache["ll"] = self.ev_loglik(T, st["tau"], st["lam"])

    def gibbs_sigma(self, st, cache=None):
        rng, tp = self.rng, self.tp
        if cache is not None:
            cache["lm"] = None
        hier = ~self.a_inf
        for h in range(self.nH):
            m = hier & (self.a_h == h)
            nh = int(m.sum())
            if nh == 0:
                st["sig"][h] = rng.uniform(tp.sig_lo, tp.sig_hi)      # no term: prior draw
                continue
            S = float(np.sum((st["tau"][m] - st["mu"][h]) ** 2))
            st["sig"][h] = _draw_sigma(rng, nh, S, tp.sig_lo, tp.sig_hi, float(st["sig"][h]))

    def noise_move(self, st, cache, lev=None):
        lev = lev if lev is not None else self._lev0
        rng = self.rng
        for ph in (0, 1):
            lam2 = st["lam"].copy()
            lam2[ph] *= np.exp(self.s.step_loglam * rng.standard_normal())
            lev["acc"]["noise"][1] += 1
            if not (self.np_.lo < lam2[ph] < self.np_.hi):
                continue
            ll2 = self.ev_loglik(cache["T"], st["tau"], lam2)
            # uniform prior on lambda, log random walk: Hastings factor lam2 / lam
            log_a = lev["beta"] * float(ll2.sum() - cache["ll"].sum()) + np.log(lam2[ph] / st["lam"][ph])
            if np.log(rng.uniform()) < log_a:
                st["lam"], cache["ll"] = lam2, ll2
                cache["lm"] = None
                lev["acc"]["noise"][0] += 1

    def draw_origin(self, st, cache):
        """Origin-time draw per event (s, relative to the event reference time), for reporting only."""
        d = self.d
        sig = st["lam"][d.pk_ph] * d.pk_err
        w = 1.0 / sig ** 2
        r = d.pk_t - cache["T"] - st["tau"][self.pk_a]
        W = np.bincount(d.pk_ev, w, d.n_ev)
        return np.bincount(d.pk_ev, w * r, d.n_ev) / W + self.rng.standard_normal(d.n_ev) / np.sqrt(W)

    def _adapt(self, lev):
        s = self.s
        for key, sk in (("epi", "step_xy"), ("depth", "step_z")):
            n = max(lev["n_ev_" + key], 1)
            a = lev["acc_ev_" + key] / n
            lev[sk] = np.clip(lev[sk] * np.exp(0.6 * (a - s.target_acc)), 0.01, 20.0)
            lev["acc_ev_" + key][:] = 0
            lev["n_ev_" + key] = 0
        for m in ("move", "vp", "vpvs", "shift_xy", "shift_z"):
            w = lev["win"][m]
            if w[1] >= 10:
                a = w[0] / w[1]
                lo = {"move": 0.02, "vp": 0.005, "vpvs": 0.002, "shift_xy": 0.005, "shift_z": 0.005}[m]
                hi = {"move": 10.0, "vp": 1.0, "vpvs": 0.5, "shift_xy": 5.0, "shift_z": 5.0}[m]
                lev["steps"][m] = float(np.clip(lev["steps"][m] * np.exp(0.6 * (a - s.target_acc)), lo, hi))
        # joint move: column steps per kind and the depth noise on all joint moves (burn-in only, as the others)
        for m in ("move", "vp", "vpvs", "noise"):
            w = lev["win"]["j_all" if m == "noise" else "j_" + m]
            if w[1] >= 10:
                a = w[0] / w[1]
                lo = {"move": 0.02, "vp": 0.005, "vpvs": 0.002, "noise": 0.005}[m]
                hi = {"move": 10.0, "vp": 1.0, "vpvs": 0.5, "noise": 2.0}[m]
                lev["jsteps"][m] = float(np.clip(lev["jsteps"][m] * np.exp(0.6 * (a - s.target_acc)), lo, hi))
        for m in lev["win"]:
            lev["win"][m] = [0, 0]

    # ------------------------------------------------------------------ driver
    def run(self, n_warm, n_burn, n_samp, thin, depth_grid, state=None, log=None, log_every=500, states0=None):
        """Parallel tempering when settings.n_temps > 1 (geometric ladder 1 .. t_max; swaps of adjacent levels
        after every sweep, alternating even and odd pairs); samples are saved from the beta = 1 level only.
        state: start of the beta = 1 level (the others start from random states); states0: one start state per
        level (B2a truth-start ladders start every level at the true state).
        Each start state carries a lineage label (its start level) that travels with it through swaps: the trace
        records the lineage at every level, and a round trip is counted when a lineage that has reached the hottest
        level comes back to the beta = 1 level. The final state of every level is returned (final_states)."""
        s = self.s
        nt = max(int(s.n_temps), 1)
        betas = np.ones(1) if nt == 1 else s.t_max ** (-np.arange(nt) / (nt - 1))
        levs = [self.new_level(b) for b in betas]
        rng_main = self.rng
        if s.level_rng:
            seeds = np.random.SeedSequence(int(rng_main.integers(2 ** 63))).spawn(nt + 1)
            level_rngs = [np.random.default_rng(q) for q in seeds[:nt]]
            rng = np.random.default_rng(seeds[nt])                        # swaps only
        else:
            level_rngs = [rng_main] * nt
            rng = rng_main
        order = list(range(nt)) if self.level_order is None else list(self.level_order)
        if sorted(order) != list(range(nt)):
            raise ValueError("level_order must be a permutation of the levels")
        if self.level_order is not None and not s.level_rng and nt > 1:
            raise ValueError("level_order needs level_rng")
        if states0 is not None:
            if len(states0) != nt:
                raise ValueError("states0 needs one state per level")
            states = states0
        else:
            states = [state if (state is not None and j == 0) else self.random_state() for j in range(nt)]
        if s.n_joint and not s.collapse_terms:
            raise ValueError("the joint move needs collapse_terms")
        jprobs = np.asarray(s.joint_probs, float) / np.sum(s.joint_probs)
        caches = []
        for stj in states:
            T = self.predict(stj["z"], stj["vp"], stj["r"], stj["hx"], stj["hy"], stj["hz"])
            caches.append(dict(T=T, ll=self.ev_loglik(T, stj["tau"], stj["lam"])))
        probs = np.asarray(s.move_probs, float) / np.sum(s.move_probs)
        out = {k: [] for k in ("ll", "k", "lam", "mu", "sig", "tau", "hx", "hy", "hz", "t0", "vp_prof", "vs_prof",
                               "z_nodes", "vp_nodes", "r_nodes")}
        trace = {k: [] for k in ("sweep", "ll", "k", "lamP", "lamS", "ll_levels", "lineage_levels")}
        swaps = np.zeros((max(nt - 1, 1), 2), int)
        lineage = np.arange(nt)                  # lineage label of the state at each level (its start level)
        last_end = np.zeros(nt, int)             # per lineage: -1 last touched level 0, +1 last touched the top
        last_end[lineage[0]] = -1
        if nt > 1:
            last_end[lineage[nt - 1]] = 1
        trips = np.zeros(nt, int)                # completed round trips (top -> level 0) per lineage
        n_tot = n_warm + n_burn + n_samp
        t_start = time.perf_counter()
        for it in range(n_tot):
            stage = "warm" if it < n_warm else ("burn" if it < n_warm + n_burn else "samp")
            for j in order:
                st, cache, lev = states[j], caches[j], levs[j]
                self.rng = level_rngs[j]
                if stage != "warm" and not s.fix_column:
                    for _ in range(s.n_vel):
                        kind = VEL_MOVES[self.rng.choice(5, p=probs)]
                        a = self.column_move(st, cache, kind, lev)
                        lev["acc"][kind][0] += int(a)
                        lev["acc"][kind][1] += 1
                        lev["win"][kind][0] += int(a)
                        lev["win"][kind][1] += 1
                    for _ in range(s.n_joint):
                        self.joint_move(st, cache, VEL_MOVES[self.rng.choice(5, p=jprobs)], lev)
                    if s.n_redraw and 1.0 / lev["beta"] >= s.redraw_t_min * (1 - 1e-12):
                        for _ in range(s.n_redraw):
                            self.redraw_move(st, cache, lev)
                self.hypo_move(st, cache, bool(it % 2), lev)
                for q in range(s.n_shift):
                    self.shift_move(st, cache, bool(q % 2), lev)
                self.gibbs_terms(st, cache, lev)
                self.gibbs_sigma(st, cache)
                self.noise_move(st, cache, lev)
                if stage != "samp" and (it + 1) % s.adapt_every == 0:
                    self._adapt(lev)
            if nt > 1:
                for j in range(it % 2, nt - 1, 2):
                    lj, lk = caches[j]["ll"].sum(), caches[j + 1]["ll"].sum()
                    swaps[j, 1] += 1
                    if np.log(rng.uniform()) < (betas[j] - betas[j + 1]) * (lk - lj):
                        states[j], states[j + 1] = states[j + 1], states[j]
                        caches[j], caches[j + 1] = caches[j + 1], caches[j]
                        caches[j]["lm"] = caches[j + 1]["lm"] = None        # computed at the other temperature
                        lineage[j], lineage[j + 1] = lineage[j + 1], lineage[j]
                        swaps[j, 0] += 1
                if last_end[lineage[0]] == 1:
                    trips[lineage[0]] += 1
                last_end[lineage[0]] = -1
                last_end[lineage[nt - 1]] = 1
            self.rng = level_rngs[0]
            st, cache = states[0], caches[0]
            if (it + 1) % 10 == 0:
                trace["sweep"].append(it + 1)
                trace["ll"].append(float(cache["ll"].sum()))
                trace["k"].append(int(st["z"].size))
                trace["lamP"].append(float(st["lam"][0]))
                trace["lamS"].append(float(st["lam"][1]))
                trace["ll_levels"].append([float(c["ll"].sum()) for c in caches])
                trace["lineage_levels"].append(lineage.copy())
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
                acc0 = levs[0]["acc"]
                ar = {m: (acc0[m][0] / acc0[m][1] if acc0[m][1] else np.nan) for m in acc0}
                sw = "" if nt == 1 else " swap " + " ".join(f"{a_ / max(b_, 1):.2f}" for a_, b_ in swaps)
                lls = "" if nt == 1 else " ll_levels " + " ".join(f"{c['ll'].sum():.0f}" for c in caches)
                log(f"sweep {it + 1}/{n_tot} [{stage}] ll {cache['ll'].sum():.1f} k {st['z'].size} "
                    f"lam {st['lam'][0]:.3f} {st['lam'][1]:.3f} sig {np.round(st['sig'], 3).tolist()} "
                    f"acc " + " ".join(f"{m}:{v:.2f}" for m, v in ar.items()) + sw + lls + f" | {el:.0f} s")
        res = {k: np.asarray(v) for k, v in out.items()}
        res["trace"] = {k: np.asarray(v) for k, v in trace.items()}
        res["acc"] = {m: list(v) for m, v in levs[0]["acc"].items()}
        res["level_acc"] = {m: np.array([lv["acc"][m] for lv in levs]) for m in levs[0]["acc"]}
        res["level_jsteps"] = {m: np.array([lv["jsteps"][m] for lv in levs]) for m in levs[0]["jsteps"]}
        res["level_steps"] = {m: np.array([lv["steps"][m] for lv in levs]) for m in levs[0]["steps"]}
        res["swap"] = {"accepted": swaps[:, 0], "proposed": swaps[:, 1], "betas": betas}
        res["final_steps"] = dict(levs[0]["steps"], step_xy=levs[0]["step_xy"], step_z=levs[0]["step_z"],
                                  **{"joint_" + k: v for k, v in levs[0]["jsteps"].items()})
        res["timing"] = dict(self.timing, wall_s=time.perf_counter() - t_start, sweeps=n_tot, n_temps=nt)
        res["final_state"] = {k: (np.copy(v) if isinstance(v, np.ndarray) else v) for k, v in states[0].items()}
        res["final_states"] = [{k: (np.copy(v) if isinstance(v, np.ndarray) else v) for k, v in stj.items()}
                               for stj in states]
        res["round_trips"] = {"per_lineage": trips.copy(), "total": int(trips.sum()),
                              "final_lineage": lineage.copy()}
        self.rng = rng_main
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
