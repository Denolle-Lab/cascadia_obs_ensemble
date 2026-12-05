"""S1 (D-B123): the four catalog tests T1-T4 for one segment, RULES_catalog_tests.md sections 4-8.

The same functions run on real segments (s1_run.py) and on synthetic catalogs (s1_synth.py). Nothing here reads a
catalog file: the caller passes a Seg (one segment at one Mc: history + targets, excluded intervals, station epochs).

Null model everywhere: the segment's own temporal ETAS fit with a background constant within each station epoch
(s1_etas.fit_stationary). T1 refits every null catalog; T2-T4 share one set of null catalogs whose parameters are the
refits of the T1 null catalogs (parameter uncertainty included).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

import s1_cluster as CL
import s1_etas as E

# ---------------------------------------------------------------- registered constants (RULES)
B1_MAX, B2 = 999, 999                 # real-data simulations: T1 (sequential, stops at H_SEQ exceedances), T2-T4
H_SEQ = 20                            # Besag & Clifford (1991) stopping count
DURS = (1 / 24, 0.25, 1.0, 3.0, 10.0, 30.0, 60.0)   # T1 scan window lengths (days)
NWIN_MIN = 3                          # a T1 window holds at least 3 target events
LR_GRID = np.linspace(-1.0, 4.5, 67)  # log10 of (window excess rate / mean background) tried in the scan
M_GAP = 1.5                           # T2 mainshock threshold = Mc + M_GAP
ISO_R, ISO_T = 20.0, 30.0             # T2 isolation radius (km) and time (days)
T2_WINDOWS = ((15.0, 1 / 24), (10.0, 2.0), (20.0, 7.0))   # (radius km, time days); min-p over the three
LEAD_MIN = 10.0 / 86400.0             # a foreshock is at least 10 s before its mainshock
N_MS_MIN = 10                         # T2 testable: >= 10 mainshocks (may be replaced by the power formula, 12.4)
NMIN_T3, NSEQ_T3 = 20, 3              # T3: sequences of >= 20 events; >= 3 scored sequences
MW_BIN = 0.5                          # T3 cumulative-Mw bins
POOL_MIN = 20                         # T3/T4: a sequence is scored against >= 20 null sequences of its class
L_FLOOR = 0.3                         # km, smallest resolved length in T3
NMIN_T4, NSEQ_T4 = 5, 5               # T4: >= 5 sequences of >= 5 events
SIZE_CLASSES = (5, 10, 20, 50, 10 ** 9)
DROP_FRAC = 0.2                       # more than 20 % of null catalogs dropped -> UNDETERMINED
CAP_FRAC = 0.05                       # more than 5 % of null catalogs capped (runaway) -> UNDETERMINED
CAP_X = 10                            # a null catalog is capped at 10 x the observed number of events
Q_KERNEL = 1.5                        # spatial offspring kernel exponent, density ~ (r^2 + D^2)^-Q
D_MIN = 0.3                           # km
SIGMA_M_DEFAULT = 0.2
CONV = dict(s=2.0 / 3.0, Mt=3.0, d=0.0)   # primary ML -> Mw conversion (3.5)


@dataclass
class Seg:
    name: str
    t: np.ndarray            # days
    M: np.ndarray
    x: np.ndarray            # km
    y: np.ndarray
    herr: np.ndarray         # km, location error per horizontal coordinate (1 sigma)
    is_target: np.ndarray    # bool; False = history (t < T0) or trigger-only event
    T0: float
    T1: float
    Mc: float
    is_mw: np.ndarray | None = None      # True where M is already Mw (tensor)
    ex: list = field(default_factory=list)
    tmem: float = E.TMEM
    edges: list | None = None            # station-epoch edges
    sigma_m: float = SIGMA_M_DEFAULT     # catalog magnitude error (reported; not added to nulls, amendment A1)
    w_seis: float = 10.0                 # seismogenic width (km), T3
    stic: bool = True                    # short-term incompleteness intervals after M >= 4.5 events (RULES 4.1)

    def __post_init__(self):
        o = np.argsort(self.t, kind="stable")
        for k in ("t", "M", "x", "y", "herr", "is_target", "is_mw"):
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, np.asarray(v)[o])
        if self.is_mw is None:
            self.is_mw = np.zeros(len(self.t), bool)
        keep = self.M >= self.Mc - 1e-9
        for k in ("t", "M", "x", "y", "herr", "is_target", "is_mw"):
            setattr(self, k, getattr(self, k)[keep])
        self.is_target = self.is_target.astype(bool)
        self.ex_fixed = [tuple(e) for e in self.ex]
        if self.stic:
            self.ex = merge_intervals(self.ex_fixed + stic_intervals(self.t, self.M, self.Mc))
        if self.ex:
            inex = np.zeros(len(self.t), bool)
            for a, b in self.ex:
                inex |= (self.t >= a) & (self.t < b)
            self.is_target = self.is_target & ~inex
        if not self.edges:
            self.edges = [self.T0, self.T1]

    def cat(self) -> E.Cat:
        return E.Cat(t=self.t, M=self.M, Mc=self.Mc, T0=self.T0, T1=self.T1, is_target=self.is_target.copy(),
                     ex=list(self.ex), tmem=self.tmem, edges=list(self.edges))

    @property
    def n_target(self):
        return int(self.is_target.sum())


STIC_M = 4.5
STIC_EPS = 1e-7                       # days (about 9 ms): the interval opens after the event


def stic_intervals(t, M, Mc, m_min=STIC_M):
    """Short-term incompleteness (Helmstetter et al. 2006): after an event of magnitude Mm >= m_min the catalog is
    complete above Mm - 4.5 - 0.75 log10(dt days); the interval until that level falls to Mc is excluded. The interval
    starts just after the event (amendment A1): the large event itself stays a target, so it stays in the magnitude
    pool of the null catalogs and in its own sequence."""
    out = []
    for ti, mi in zip(t[M >= m_min], M[M >= m_min]):
        d = 10 ** ((mi - 4.5 - Mc) / 0.75)
        if d > 1e-4:
            out.append((float(ti) + STIC_EPS, float(ti + d)))
    return out


def merge_intervals(iv):
    iv = sorted((float(a), float(b)) for a, b in iv if b > a)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


# ---------------------------------------------------------------- p-values (RULES 9.1)
def pval_upper(obs, null):
    """(1 + #{null >= obs}) / (B + 1): the p-value used for the DRIVEN call."""
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not np.isfinite(obs) or len(null) == 0:
        return np.nan
    return float((1 + np.sum(null >= obs - 1e-12)) / (len(null) + 1))


def pval_mid(obs, null):
    """Mid-p, (#{null > obs} + 0.5 #{null = obs} + 0.5) / (B + 1): used for z, Stouffer and contrasts."""
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not np.isfinite(obs) or len(null) == 0:
        return np.nan
    gt = np.sum(null > obs + 1e-12)
    eq = np.sum(np.abs(null - obs) <= 1e-12)
    return float((gt + 0.5 * eq + 0.5) / (len(null) + 1))


def zscore(p_mid, b):
    if not np.isfinite(p_mid):
        return np.nan
    zmax = float(norm.isf(0.5 / (b + 1)))
    return float(np.clip(norm.isf(p_mid), -zmax, zmax))


# ---------------------------------------------------------------- magnitudes and moments (3.5)
def mw_from_m(M, is_mw, s=CONV["s"], Mt=CONV["Mt"], d=CONV["d"]):
    mw = np.where(M >= Mt, M, Mt + s * (M - Mt))
    return np.where(is_mw, M, mw + d)


def moment(mw):
    return 10 ** (1.5 * mw + 9.1)


# ---------------------------------------------------------------- simulations (4.3)
def kernel_d(M):
    """Offspring distance scale: half the subsurface rupture length of Wells & Coppersmith (1994), >= D_MIN km."""
    return np.maximum(D_MIN, 0.5 * 10 ** (-2.44 + 0.59 * np.asarray(M, float)))


def _off(tx, ty, idx, px, py, pm, rng, dscale=1.0, q=Q_KERNEL):
    D = dscale * kernel_d(pm)
    u = rng.random(len(idx))
    r = D * np.sqrt(u ** (1.0 / (1.0 - q)) - 1.0)
    th = 2 * np.pi * rng.random(len(idx))
    tx[idx] = px + r * np.cos(th)
    ty[idx] = py + r * np.sin(th)


def place(sim, rng, bg, hist, herr_pool, dscale=1.0, q=Q_KERNEL):
    """Positions of simulated events. bg = (x, y, w): background events take the epicentre of a target event drawn
    with weight w (no added error: those epicentres already carry theirs). Offspring: parent position + kernel offset,
    then a location error N(0, sigma^2) per coordinate with sigma drawn from herr_pool. hist = (x, y, M) of the
    history events (parent codes -2 - k)."""
    n = len(sim["t"])
    P = sim["parent"]
    M = sim["M"]
    tx, ty = np.zeros(n), np.zeros(n)
    known = np.zeros(n, bool)
    b = P == -1
    if b.any():
        w = np.asarray(bg[2], float)
        k = rng.choice(len(bg[0]), b.sum(), p=w / w.sum())
        tx[b], ty[b] = bg[0][k], bg[1][k]
        known[b] = True
    hx = P <= -2
    if hx.any():
        hk = -2 - P[hx]
        _off(tx, ty, np.where(hx)[0], hist[0][hk], hist[1][hk], hist[2][hk], rng, dscale, q)
        known[hx] = True
    while not known.all():
        todo = np.where(~known & (P >= 0))[0]
        todo = todo[known[P[todo]]]
        if len(todo) == 0:
            break
        pp = P[todo]
        _off(tx, ty, todo, tx[pp], ty[pp], M[pp], rng, dscale, q)
        known[todo] = True
    ox, oy = tx.copy(), ty.copy()
    child = P != -1
    if child.any():
        h = rng.choice(herr_pool, child.sum())
        ox[child] += h * rng.standard_normal(child.sum())
        oy[child] += h * rng.standard_normal(child.sum())
    return ox, oy


def null_seg(seg: Seg, par, rng, space=True, bg_w=None, dscale=1.0, q=Q_KERNEL, mag_noise=False):
    """One simulated catalog of the segment under a fitted model par (K, alpha, c, p, mu_e). History and trigger-only
    events of the real segment are kept fixed; magnitudes are resampled from the segment's targets. No magnitude
    error is added (amendment A1): the resampled magnitudes already carry the catalog's error and the model was fitted
    to them. mag_noise=True (diagnostics only) adds N(0, sigma_m^2) and drops events that fall below Mc, which leaves
    the null catalogs 16-20 % smaller than the fitted model."""
    tg = seg.is_target
    pool = seg.M[tg]
    h = ~tg & (seg.t < seg.T0)                     # history only; trigger-only events inside W are re-simulated
    cap = CAP_X * max(seg.n_target, 50)
    sim = E.simulate(par["K"], par["alpha"], par["c"], par["p"], seg.Mc, seg.T0, seg.T1, pool, rng,
                     mu_e=par["mu_e"], edges=par.get("edges", seg.edges), hist_t=seg.t[h], hist_M=seg.M[h],
                     tmem=seg.tmem, max_events=cap)
    n = len(sim["t"])
    if space and n:
        w = bg_w if bg_w is not None else np.ones(tg.sum())
        x, y = place(sim, rng, (seg.x[tg], seg.y[tg], w), (seg.x[h], seg.y[h], seg.M[h]), seg.herr[tg], dscale, q)
    else:
        x = y = np.zeros(n)
    herr = rng.choice(seg.herr[tg], n) if n else np.zeros(0)
    Mo = sim["M"] + (seg.sigma_m * rng.standard_normal(n) if mag_noise else 0.0)
    is_mw = rng.choice(seg.is_mw[tg], n) if n else np.zeros(0, bool)
    s = Seg(name=seg.name + "_null", t=np.concatenate([seg.t[h], sim["t"]]), M=np.concatenate([seg.M[h], Mo]),
            x=np.concatenate([seg.x[h], x]), y=np.concatenate([seg.y[h], y]),
            herr=np.concatenate([seg.herr[h], herr]), is_mw=np.concatenate([seg.is_mw[h], is_mw]),
            is_target=np.concatenate([np.zeros(h.sum(), bool), np.ones(n, bool)]), T0=seg.T0, T1=seg.T1, Mc=seg.Mc,
            ex=list(seg.ex_fixed), tmem=seg.tmem, edges=list(seg.edges), sigma_m=seg.sigma_m, w_seis=seg.w_seis,
            stic=seg.stic)
    s.capped = sim["exploded"]
    return s


# ---------------------------------------------------------------- T1 rate-excess scan (section 5)
def _excluded_overlap(a, b, ex):
    out = np.zeros(len(a))
    for e0, e1 in ex:
        out += np.clip(np.minimum(b, e1) - np.maximum(a, e0), 0, None)
    return out


def scan(seg: Seg, par, durs=DURS, top=20):
    """Largest log-likelihood ratio of 'extra constant rate inside one window' against the fitted model, over windows
    of the lengths durs that start at a target event. Returns Smax and up to `top` non-overlapping windows."""
    cat = seg.cat()
    lam, _ = E.intensity(cat, par)
    tg = cat.is_target
    tt, la = cat.t[tg], lam[tg]
    N = len(tt)
    g = par["mu"] * 10 ** LR_GRID
    C = np.zeros((len(g), N + 1))
    C[:, 1:] = np.cumsum(np.log1p(g[:, None] / np.maximum(la[None, :], 1e-300)), axis=1)
    rows = []
    for w in durs:
        j = np.arange(N)
        k = np.searchsorted(tt, tt + w, side="left")
        end = np.minimum(tt + w, cat.T1)
        weff = end - tt - _excluded_overlap(tt, end, cat.ex)
        ok = ((k - j) >= NWIN_MIN) & (weff > 0)
        j, k, weff = j[ok], k[ok], weff[ok]
        if len(j) == 0:
            continue
        LR = C[:, k] - C[:, j] - g[:, None] * weff[None, :]
        bi = np.argmax(LR, axis=0)
        lr = LR[bi, np.arange(len(j))]
        rows.append(np.column_stack([lr, tt[j], tt[j] + w, k - j, g[bi] * weff, np.full(len(j), w)]))
    if not rows:
        return dict(Smax=0.0, windows=[])
    R = np.vstack(rows)
    R = R[np.argsort(-R[:, 0])]
    chosen = []
    for r in R:
        if len(chosen) >= top or r[0] <= 0:
            break
        if any(not (r[2] <= c[1] or r[1] >= c[2]) for c in chosen):
            continue
        chosen.append(r)
    wins = [dict(LR=float(c[0]), t0=float(c[1]), t1=float(c[2]), n=int(c[3]), excess=float(c[4]), dur=float(c[5]))
            for c in chosen]
    return dict(Smax=float(R[0, 0]), windows=wins)


def t1(seg: Seg, rng, bmax=B1_MAX, hseq=H_SEQ, st=None, keep_refits=True, durs=DURS):
    """T1 with the refitted parametric-bootstrap null and sequential Monte Carlo stopping.
    Returns (result dict, fit, list of null refits)."""
    cat = seg.cat()
    st = E.fit_stationary(cat) if st is None else st
    if st is None:
        return dict(Smax=np.nan, p=np.nan, z=np.nan, testable=False), None, []
    S = scan(seg, st, durs)
    null, refits = [], []
    n_cap = n_fail = 0
    exceed = 0
    stopped = False
    for b in range(bmax):
        s = null_seg(seg, st, rng, space=False)
        if s.capped:
            n_cap += 1
            continue
        if s.n_target < 5:
            n_fail += 1
            continue
        fb = E.fit_stationary(s.cat())
        if fb is None:
            n_fail += 1
            continue
        if keep_refits:
            refits.append(fb)
        sb = scan(s, fb, durs)["Smax"]
        null.append(sb)
        exceed += sb >= S["Smax"] - 1e-12
        if hseq and exceed >= hseq:
            stopped = True
            break
    B = len(null)
    if stopped:
        p = exceed / B
        pm = p
    else:
        p = pval_upper(S["Smax"], null)
        pm = pval_mid(S["Smax"], null)
    nb = np.asarray(null)
    out = dict(Smax=S["Smax"], p=p, p_mid=pm, z=zscore(pm, max(B, 1)), B=B, stopped=stopped, n_capped=n_cap,
               n_fail=n_fail, undetermined=(n_cap > CAP_FRAC * max(B + n_cap, 1)),
               Smax_null_q95=float(np.quantile(nb, 0.95)) if B else np.nan,
               Smax_null_med=float(np.median(nb)) if B else np.nan,
               mu=st["mu"], mu_e=";".join(f"{v:.4g}" for v in st["mu_e"]), K=st["K"], alpha=st["alpha"], c=st["c"],
               p_omori=st["p"], br=st["br"], at_bound=st["at_bound"], converged=st["converged"], n=st["n"])
    out["windows"] = S["windows"]
    return out, st, refits


# ---------------------------------------------------------------- T2 foreshocks (section 6)
def mainshocks(seg: Seg, gap=M_GAP, iso_r=ISO_R, iso_t=ISO_T):
    """Target events with M >= Mc + gap and no event of the segment (target or history) of larger or equal magnitude
    within iso_r km in the iso_t days before."""
    t, M, x, y = seg.t, seg.M, seg.x, seg.y
    cand = np.where(seg.is_target & (M >= seg.Mc + gap - 1e-9))[0]
    out = []
    for i in cand:
        lo = np.searchsorted(t, t[i] - iso_t, side="left")
        j = np.arange(lo, i)
        j = j[(t[j] < t[i]) & (M[j] >= M[i] - 1e-9)]
        if len(j) and np.any(np.hypot(x[j] - x[i], y[j] - y[i]) <= iso_r):
            continue
        out.append(i)
    return np.array(out, int)


def _count_near(seg: Seg, i, r, t0, t1):
    t, x, y = seg.t, seg.x, seg.y
    lo = np.searchsorted(t, t0, side="left")
    hi = np.searchsorted(t, t1, side="right")
    j = np.arange(lo, hi)
    j = j[j != i]
    return int(np.sum(np.hypot(x[j] - x[i], y[j] - y[i]) <= r))


def t2_stat(seg: Seg, gap=M_GAP, windows=T2_WINDOWS):
    """Per window: share of mainshocks with >= 1 foreshock. Also N_f / N_a in the first window."""
    ms = mainshocks(seg, gap)
    out = dict(n_ms=len(ms))
    nf1 = na1 = 0
    for k, (r, tw) in enumerate(windows):
        nf = np.array([_count_near(seg, i, r, seg.t[i] - tw, seg.t[i] - LEAD_MIN) for i in ms], int)
        out[f"Pf{k}"] = float(np.mean(nf > 0)) if len(ms) else np.nan
        out[f"nf{k}"] = int(nf.sum())
        if k == 0:
            nf1 = int(nf.sum())
            na1 = int(sum(_count_near(seg, i, r, seg.t[i] + LEAD_MIN, seg.t[i] + tw) for i in ms))
    out["NfNa"] = nf1 / na1 if na1 > 0 else np.nan
    return out


def t2_minp(obs, nulls, n_obs_ms, windows=T2_WINDOWS):
    """Min-p over the windows; the null catalogs compute the same min-p (RULES 6)."""
    keep = [d for d in nulls if d["n_ms"] >= max(3, n_obs_ms / 2.0)]
    n_drop = len(nulls) - len(keep)
    K = len(windows)
    if not keep:
        return dict(p=np.nan, p_mid=np.nan, B=0, n_dropped=n_drop)
    V = np.array([[d[f"Pf{k}"] for k in range(K)] for d in keep], float)
    B = len(keep)
    pk_obs = np.array([(1 + np.sum(V[:, k] >= obs[f"Pf{k}"] - 1e-12)) / (B + 1) for k in range(K)])
    # each null catalog's own per-window p-value against the null set (itself included)
    pk_null = np.zeros_like(V)
    for k in range(K):
        col = V[:, k]
        srt = np.sort(col)
        pk_null[:, k] = (B - np.searchsorted(srt, col - 1e-12, side="left")) / B
    mo = pk_obs.min()
    mn = pk_null.min(axis=1)
    p = float((1 + np.sum(mn <= mo + 1e-12)) / (B + 1))
    lt = np.sum(mn < mo - 1e-12)
    eq = np.sum(np.abs(mn - mo) <= 1e-12)
    pm = float((lt + 0.5 * eq + 0.5) / (B + 1))
    out = dict(p=p, p_mid=pm, B=B, n_dropped=n_drop, minp_obs=float(mo))
    for k in range(K):
        out[f"p_w{k}"] = float(pk_obs[k])
        out[f"Pf{k}_null_mean"] = float(V[:, k].mean())
    out["NfNa_null_mean"] = float(np.nanmean([d["NfNa"] for d in keep])) if keep else np.nan
    return out


# ---------------------------------------------------------------- sequences (4.4), T3 and T4 quantities
def seq_members(seg: Seg, nmin, thr=None, eta_shift=0.0, df=CL.DF):
    tg = np.where(seg.is_target)[0]
    if len(tg) < 3:
        return [], np.nan
    _, mem, th = CL.sequences(seg.t[tg], seg.x[tg], seg.y[tg], seg.M[tg], nmin=nmin, eta_shift=eta_shift, df=df,
                              thr=thr)
    return [tg[m] for m in mem], th


def t4_seq(seg: Seg, members, conv=CONV):
    """Per sequence: size class, tau (normalised time of the largest; earliest of ties), f_M, Bath difference."""
    rows = []
    for m in members:
        t, M = seg.t[m], seg.M[m]
        k = int(np.argmax(M))
        span = t[-1] - t[0]
        m0 = moment(mw_from_m(M, seg.is_mw[m], **conv))
        ms = np.sort(M)[::-1]
        rows.append((int(np.searchsorted(SIZE_CLASSES, len(m), side="right") - 1),
                     (t[k] - t[0]) / span if span > 0 else 0.0, m0[:k].sum() / m0.sum(), ms[0] - ms[1]))
    return np.array(rows, float).reshape(-1, 4)


def t3_seq(seg: Seg, members, conv=CONV):
    """Per sequence of >= NMIN_T3 events: cumulative Mw and log10 effective stress drop (Pa), RULES 7."""
    rows = []
    for m in members:
        if len(m) < NMIN_T3:
            continue
        X = np.c_[seg.x[m], seg.y[m]]
        ev = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1]
        e2 = float(np.mean(seg.herr[m] ** 2))
        s1 = np.sqrt(max(ev[0] - e2, L_FLOOR ** 2 / 12.0))
        L = 2 * np.sqrt(3.0) * s1
        A = L * min(L, seg.w_seis)
        r = np.sqrt(A / np.pi)
        m0 = moment(mw_from_m(seg.M[m], seg.is_mw[m], **conv)).sum()
        mw_cum = (np.log10(m0) - 9.1) / 1.5
        rows.append((mw_cum, np.log10(7.0 / 16.0 * m0 / (r * 1e3) ** 3), float(ev[0] - e2 > L_FLOOR ** 2 / 12.0)))
    return np.array(rows, float).reshape(-1, 3)


def _percentiles(vals, cls, pool_vals, pool_cls, widen=True):
    """Percentile of each value among pool values of the same class (mid-rank); NaN when fewer than POOL_MIN.
    A class with fewer than POOL_MIN pool values is widened to the neighbouring classes."""
    vals, cls = np.asarray(vals, float), np.asarray(cls, float)
    pool_vals, pool_cls = np.asarray(pool_vals, float), np.asarray(pool_cls, float)
    out = np.full(len(vals), np.nan)
    for c in np.unique(cls):
        sel = pool_cls == c
        if sel.sum() < POOL_MIN and widen:
            sel = np.abs(pool_cls - c) <= 1
        if sel.sum() < POOL_MIN:
            continue
        srt = np.sort(pool_vals[sel])
        i = np.where(cls == c)[0]
        lt = np.searchsorted(srt, vals[i], side="left")
        le = np.searchsorted(srt, vals[i], side="right")
        out[i] = (lt + 0.5 * (le - lt)) / len(srt)
    return out


SEQ_INFLATE = True                    # variance of z from the null catalogs (see _seq_test), amendment A1


def _seq_test(obs_rows, pool_rows, vcol, ccol, upper, nseq_min, groups=None):
    """Each observed sequence gets its mid-rank percentile u among the null sequences of its class. Under the null the
    u have mean 1/2 and the variance v0 of the pool's own percentiles (1/12 without ties), so
    z = mean(s (u - 1/2)) / sqrt(v0 / n) is standard normal, s = +1 when the driven direction is large values."""
    if len(pool_rows) == 0 or len(obs_rows) == 0:
        return dict(T=np.nan, z=np.nan, p=np.nan, p_mid=np.nan, n_scored=0, n_pool=len(pool_rows))
    pv, pc = pool_rows[:, vcol], pool_rows[:, ccol]
    sgn = 1.0 if upper else -1.0
    u = _percentiles(obs_rows[:, vcol], obs_rows[:, ccol], pv, pc)
    n_sc = int(np.isfinite(u).sum())
    if n_sc < nseq_min:
        return dict(T=np.nan, z=np.nan, p=np.nan, p_mid=np.nan, n_scored=n_sc, n_pool=len(pool_rows))
    ref = pool_rows if len(pool_rows) <= 4000 else pool_rows[np.linspace(0, len(pool_rows) - 1, 4000).astype(int)]
    u0 = _percentiles(ref[:, vcol], ref[:, ccol], pv, pc)
    v0 = float(np.nanvar(u0)) if np.isfinite(u0).sum() > 10 else 1.0 / 12.0
    T = float(np.nanmean(sgn * (u - 0.5)))
    z = T / np.sqrt(max(v0, 1e-6) / n_sc)
    # Sequences of one catalog share its realisation, so their percentiles are not independent. groups gives the null
    # catalog of each pool row: each null catalog gets the same z against the pool, and phi = var(z_b) over the null
    # catalogs with >= 2 scored sequences estimates the inflation; z is divided by sqrt(max(phi, 1)).
    phi = np.nan
    if groups is not None and len(groups) == len(pool_rows):
        ub = _percentiles(pv, pc, pv, pc)
        zb = []
        for gk in np.unique(groups):
            sel = (groups == gk) & np.isfinite(ub)
            if sel.sum() >= 2:
                zb.append(np.mean(sgn * (ub[sel] - 0.5)) / np.sqrt(max(v0, 1e-6) / sel.sum()))
        if len(zb) >= 20:
            phi = float(np.var(zb, ddof=1))
    zz = z / np.sqrt(max(phi, 1.0)) if (SEQ_INFLATE and np.isfinite(phi)) else z
    return dict(T=T, z=float(zz), z_raw=float(z), phi=phi, p=float(norm.sf(zz)), p_mid=float(norm.sf(zz)),
                n_scored=n_sc, n_pool=len(pool_rows), v0=v0)


N_REFIT2 = 50                         # refits that carry the parameter uncertainty of the T2-T4 null


def calm_fit(seg: Seg, st, r1, rng, n_refit=N_REFIT2, refits1=None):
    """Null model for T2-T4 (RULES 4.3): the fit with the T1 windows whose LR exceeds the 95th percentile of the T1
    null maximum set aside (events inside them act as triggers only), so that the triggering parameters describe the
    segment's cascades rather than its forced episodes. Parameter uncertainty: n_refit catalogs simulated from that
    fit, processed with the same set-aside windows and refitted. Without such windows the T1 fit and refits are used."""
    q95 = r1.get("Smax_null_q95", np.nan)
    wins = [(w["t0"], w["t1"]) for w in r1.get("windows", []) if np.isfinite(q95) and w["LR"] >= q95]
    if not wins:
        return st, (refits1 or []), []
    seg2 = Seg(name=seg.name, t=seg.t, M=seg.M, x=seg.x, y=seg.y, herr=seg.herr, is_target=seg.is_target.copy(),
               T0=seg.T0, T1=seg.T1, Mc=seg.Mc, is_mw=seg.is_mw, ex=merge_intervals(seg.ex_fixed + wins),
               tmem=seg.tmem, edges=list(seg.edges), sigma_m=seg.sigma_m, w_seis=seg.w_seis, stic=seg.stic)
    st2 = E.fit_stationary(seg2.cat())
    if st2 is None:
        return st, (refits1 or []), wins
    refits = []
    for _ in range(n_refit):
        s = null_seg(seg2, st2, rng, space=False)
        if s.capped or s.n_target < 5:
            continue
        fb = E.fit_stationary(s.cat())
        if fb is not None:
            refits.append(fb)
    return st2, refits, wins


def t234(seg: Seg, st, refits, rng, b=B2, bg_w=None, dscale=1.0, q=Q_KERNEL, eta_shift=0.0, df=CL.DF,
         gap=M_GAP, windows=T2_WINDOWS, mag_noise=False, conv=CONV, obs_members=None):
    """T2, T3 and T4 on one set of b null catalogs (RULES 4.3, 6, 7, 8). st, refits: the calm fit (calm_fit)."""
    obs2 = t2_stat(seg, gap, windows)
    mem, thr = seq_members(seg, NMIN_T4, eta_shift=eta_shift, df=df)
    if obs_members is not None:          # control K6: given sequences (v6.x families) for the observed catalog
        mem = [m for m in obs_members if len(m) >= NMIN_T4]
    obs4 = t4_seq(seg, mem, conv)
    obs3 = t3_seq(seg, mem, conv)
    pars = refits if refits else [st]
    n2, n3, n4 = [], [], []
    n_cap = 0
    for k in range(b):
        par = pars[k % len(pars)]
        s = null_seg(seg, par, rng, space=True, bg_w=bg_w, dscale=dscale, q=q, mag_noise=mag_noise)
        if s.capped:
            n_cap += 1
            continue
        n2.append(t2_stat(s, gap, windows))
        mb, _ = seq_members(s, NMIN_T4, thr=thr, eta_shift=0.0, df=df)
        n4.append(t4_seq(s, mb, conv))
        n3.append(t3_seq(s, mb, conv))
    capped = n_cap > CAP_FRAC * b
    # T2
    o2 = dict(obs2)
    o2["testable"] = obs2["n_ms"] >= N_MS_MIN
    r2 = t2_minp(obs2, n2, obs2["n_ms"], windows) if o2["testable"] else dict(p=np.nan, p_mid=np.nan, B=0,
                                                                              n_dropped=0)
    o2.update(r2)
    o2["undetermined"] = bool(o2["testable"] and (capped or r2["n_dropped"] > DROP_FRAC * max(len(n2), 1)))
    o2["z"] = zscore(o2["p_mid"], max(o2["B"], 1))
    # T4: tau (late largest = driven, upper), with f_M (upper) and Bath difference (lower) as secondary
    pool4 = np.vstack([r for r in n4 if len(r)]) if any(len(r) for r in n4) else np.zeros((0, 4))
    g4 = np.concatenate([np.full(len(r), k) for k, r in enumerate(n4) if len(r)]) if len(pool4) else None
    o4 = dict(n_seq=len(obs4), gmm_threshold=thr, n_null_seq=len(pool4))
    r4 = _seq_test(obs4, pool4, 1, 0, True, NSEQ_T4, g4)
    o4.update(r4)
    o4["testable"] = r4["n_scored"] >= NSEQ_T4
    if o4["testable"]:
        o4["p_fM"] = _seq_test(obs4, pool4, 2, 0, True, NSEQ_T4)["p"]
        o4["p_dMB"] = _seq_test(obs4, pool4, 3, 0, False, NSEQ_T4)["p"]
        o4["tau_mean"] = float(obs4[:, 1].mean())
        o4["dMB_mean"] = float(obs4[:, 3].mean())
    o4["undetermined"] = bool(o4["testable"] and capped)
    # T3: low effective stress drop for the sequence's cumulative Mw = driven (lower tail), classes = Mw bins
    pool3 = np.vstack([r for r in n3 if len(r)]) if any(len(r) for r in n3) else np.zeros((0, 3))
    g3 = np.concatenate([np.full(len(r), k) for k, r in enumerate(n3) if len(r)]) if len(pool3) else None
    o3 = dict(n_seq=len(obs3), n_resolved=int(obs3[:, 2].sum()) if len(obs3) else 0, n_null_seq=len(pool3))
    o3rows = np.c_[np.floor(obs3[:, 0] / MW_BIN), obs3[:, 1]] if len(obs3) else np.zeros((0, 2))
    p3rows = np.c_[np.floor(pool3[:, 0] / MW_BIN), pool3[:, 1]] if len(pool3) else np.zeros((0, 2))
    r3 = _seq_test(o3rows, p3rows, 1, 0, False, NSEQ_T3, g3)
    o3.update(r3)
    o3["testable"] = r3["n_scored"] >= NSEQ_T3
    o3["undetermined"] = bool(o3["testable"] and capped)
    if len(obs3):
        o3["log10_dsig_median_MPa"] = float(np.median(obs3[:, 1]) - 6)
    return o2, o3, o4, dict(members=mem, threshold=thr, n_capped=n_cap)


def bg_weights(seg: Seg, st):
    """Background probability of each target event under the fit (weights for background epicentres)."""
    cat = seg.cat()
    lam, mu_t = E.intensity(cat, st)
    w = (mu_t / np.maximum(lam, 1e-300))[cat.is_target]
    return w if np.all(np.isfinite(w)) and w.sum() > 0 else None
