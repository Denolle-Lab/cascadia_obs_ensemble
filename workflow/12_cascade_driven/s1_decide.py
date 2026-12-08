"""S1 (D-B123): segment calls, group calls, per-test and overall verdicts (RULES_catalog_tests.md sections 9-10).

Input: a table with one row per (test, segment) of the primary run of each test, with columns
  test (T1-T4), seg, role (hot | cold | known | outgroup), testable (bool), undetermined (bool),
  p (one-sided p in the driven direction, (1 + #>=) / (B + 1)), p_mid (mid-p), q95_ref (equivalence threshold of
  RULES 9.1 from the synthetic study; NaN when unavailable).
Roles: hot = hot evidence (hot group without AX and MSH); known = AX, MSH; outgroup = EXP, JP.
descriptive: the tests that 12.4 made descriptive (amendment A2: T3 and T4). They are computed and reported, and they
leave the decision table: they are kept out of the BH families of the other tests (9.1), out of the Holm set of
9.2, out of the overall verdict and its MIXED count (10.2), out of the cold-DRIVEN block and the UNDERPOWERED label,
and out of the falsification rules (10.3). Their own calls use families and a Holm set of their own (reported only).
Code fix of 2026-12-07 (RULES section 17, code fix CF2): before it, only levels() left them out.
Every function is pure; test_s1_decide.py runs the truth table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

TESTS = ["T1", "T2", "T3", "T4"]
Q_BH = 0.05          # Benjamini-Hochberg level for DRIVEN, within each family
P_CC = 0.10          # floor of the CASCADE-CONSISTENT threshold
P_BLOCK = 0.05       # a cold raw p below this blocks H-cascade for that test
ALPHA = 0.05         # Holm over the group-level Stouffer p-values
Z_COLD = 1.645
Z_CLIP = float(norm.isf(0.5 / 1000))
CASCADE_TESTS = ("T1", "T2", "T4")     # T3 never supports H-cascade


def bh(p):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    o = np.argsort(pv)
    m = len(pv)
    adj = pv[o] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(adj, 1.0)
    q[ok] = out
    return q


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    o = ok[np.argsort(p[ok])]
    m = len(o)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i]))
        out[i] = run
    return out


def segment_calls(df: pd.DataFrame, descriptive=()) -> pd.DataFrame:
    """RULES 9.1: DRIVEN (BH within the role family), CASCADE-CONSISTENT (equivalence), UNDETERMINED.
    A descriptive test (A2) is not in the family of the decision tests; it gets a family of its own (reported)."""
    d = df.copy()
    for c, v in (("undetermined", False), ("q95_ref", np.nan), ("p_mid", np.nan)):
        if c not in d:
            d[c] = v
    d["undetermined"] = d.undetermined.fillna(False).astype(bool)
    d["p_mid"] = d.p_mid.where(d.p_mid.notna(), d.p)
    d["z"] = [float(np.clip(norm.isf(p), -Z_CLIP, Z_CLIP)) if np.isfinite(p) else np.nan for p in d.p_mid]
    use = d.testable.astype(bool) & d.p.notna() & ~d.undetermined
    d["use"] = use
    d["descriptive"] = d.test.isin(tuple(descriptive))
    d["q"] = np.nan
    for role in ("hot", "cold", "known", "outgroup"):
        for desc in (False, True):
            fam = use & d.role.eq(role) & d.descriptive.eq(desc)
            if fam.any():
                d.loc[fam, "q"] = bh(d.loc[fam, "p"].values)
    thr = np.maximum(P_CC, d.q95_ref.values.astype(float))          # NaN q95_ref -> NaN -> never CC
    thr = np.where(np.isfinite(d.q95_ref.values.astype(float)), thr, np.inf)
    cc = use & (d.p.values >= thr) & ~d.test.eq("T3")
    d["call"] = "UNDETERMINED"
    d.loc[use & (d.q < Q_BH), "call"] = "DRIVEN"
    d.loc[cc & ~(d.q < Q_BH), "call"] = "CASCADE-CONSISTENT"
    return d


def group_calls(d: pd.DataFrame, same_sign_uniform: dict | None = None,
                segment_primary: tuple = (), descriptive=()) -> pd.DataFrame:
    """RULES 9.2 and 10.1 for each test. same_sign_uniform[test]: does the uniform run give the same sign of Delta
    (needed for SEPARATES when the segment run is primary for that test, listed in segment_primary).
    The Holm set of 9.2 holds the decision tests; descriptive tests (A2) get a Holm set of their own (reported)."""
    rows = []
    for T in TESTS:
        g = d[(d.test == T) & d.use]
        h, c = g[g.role == "hot"], g[g.role == "cold"]
        nh, nc = len(h), len(c)
        r = dict(test=T, n_hot=nh, n_cold=nc,
                 hot_driven=int((h.call == "DRIVEN").sum()), hot_cc=int((h.call == "CASCADE-CONSISTENT").sum()),
                 cold_driven=int((c.call == "DRIVEN").sum()), cold_cc=int((c.call == "CASCADE-CONSISTENT").sum()),
                 cold_block=int((c.p < P_BLOCK).sum()))
        r["Z_hot"] = float(h.z.sum() / np.sqrt(nh)) if nh else np.nan
        r["Z_cold"] = float(c.z.sum() / np.sqrt(nc)) if nc else np.nan
        r["p_Z_hot"] = float(norm.sf(r["Z_hot"])) if nh >= 2 else np.nan
        r["delta"] = float(h.z.mean() - c.z.mean()) if nh and nc else np.nan
        if nh >= 2 and nc >= 2:
            se = np.sqrt(h.z.var(ddof=1) / nh + c.z.var(ddof=1) / nc)
            dfw = max(1.0, min(nh, nc) - 1.0)
            r["delta_lo"] = r["delta"] - student_t.ppf(0.975, dfw) * se
            r["delta_hi"] = r["delta"] + student_t.ppf(0.975, dfw) * se
            r["complete_sep"] = bool(h.z.min() > c.z.max())
            r["complete_rev"] = bool(c.z.min() > h.z.max())
        r["cascade_supported"] = bool(T in CASCADE_TESTS and nc >= 2 and r["cold_block"] == 0
                                      and r["cold_cc"] >= nc / 2.0 and r["Z_cold"] < Z_COLD)
        rows.append(r)
    G = pd.DataFrame(rows)
    G["descriptive"] = G.test.isin(tuple(descriptive))
    G["p_Z_hot_holm"] = np.nan
    for desc in (False, True):
        m = G.descriptive.eq(desc).values
        if m.any():
            G.loc[m, "p_Z_hot_holm"] = holm(G.p_Z_hot.values[m])
    G["driven_supported"] = (G.n_hot >= 2) & (G.hot_driven >= G.n_hot / 2.0) & (G.p_Z_hot_holm < ALPHA)
    same = same_sign_uniform or {}
    G["sign_ok"] = [bool(same.get(T, True)) if T in segment_primary else True for T in G.test]
    G["verdict"] = [test_verdict(r) for _, r in G.iterrows()]
    return G


def test_verdict(r) -> str:
    """RULES 10.1, in order."""
    T = r["test"]
    if r["n_hot"] < 2 or (T != "T3" and r["n_cold"] < 2):
        return "NOT TESTABLE"
    if T != "T3" and r["cold_driven"] >= r["n_cold"] / 2.0 and r["hot_cc"] >= r["n_hot"] / 2.0:
        return "REVERSED"
    if r["driven_supported"] and r["cascade_supported"] and r["sign_ok"]:
        return "SEPARATES"
    if r["driven_supported"] and not r["cascade_supported"]:
        return "HOT DRIVEN ONLY"
    if r["cascade_supported"] and not r["driven_supported"]:
        return "COLD CASCADE ONLY"
    if r["hot_driven"] >= 1 and r["cold_driven"] >= 1:
        return "MIXED"
    return "NEITHER"


def _usable(G, T, side, descriptive):
    r = G[G.test == T].iloc[0]
    n = r["n_hot"] if side == "hot" else r["n_cold"]
    return n >= 2 and T not in descriptive and (side == "hot" or T in CASCADE_TESTS)


def levels(G: pd.DataFrame, d: pd.DataFrame, G_k8: pd.DataFrame | None = None, descriptive=(), dependent=()):
    """RULES 10.2 rule 5: supported / supported by T1 only / not supported, for each hypothesis.
    dependent: tests that do not count as the second test (12.3 dependence rule)."""
    gi = G.set_index("test")
    k8 = G_k8.set_index("test") if G_k8 is not None else gi
    others = [T for T in ("T2", "T3", "T4") if T not in descriptive and T not in dependent]
    # H-driven
    if gi.loc["T1", "driven_supported"] and "T1" not in descriptive:
        if any(gi.loc[T, "driven_supported"] for T in others):
            hd = "supported"
        elif not any(_usable(G, T, "hot", descriptive) for T in others):
            hd = "supported by T1 only"
        else:
            hd = "not supported"
    else:
        hd = "not supported"
    # H-cascade (K8 co-primary; no cold DRIVEN in any test of the decision table)
    any_cold_driven = bool(((d.role == "cold") & (d.call == "DRIVEN") & ~d.test.isin(tuple(descriptive))).any())
    c_ok = lambda T: bool(gi.loc[T, "cascade_supported"] and k8.loc[T, "cascade_supported"])
    oc = [T for T in ("T2", "T4") if T in others]
    if c_ok("T1") and not any_cold_driven and "T1" not in descriptive:
        if any(c_ok(T) for T in oc):
            hc = "supported"
        elif not any(_usable(G, T, "cold", descriptive) for T in oc):
            hc = "supported by T1 only"
        else:
            hc = "not supported"
    else:
        hc = "not supported"
    return hd, hc


def overall(G: pd.DataFrame, d: pd.DataFrame, known_ok=True, G_k8=None, descriptive=(), dependent=()) -> dict:
    """RULES 10.2, in order. Descriptive tests (A2) do not enter it."""
    Gd = G[~G.test.isin(tuple(descriptive))]
    v = list(Gd.verdict)
    hd, hc = levels(G, d, G_k8, descriptive, dependent)
    out = dict(h_driven=hd, h_cascade=hc)
    n_both = sum(1 for _, r in Gd.iterrows() if r["hot_driven"] >= 1 and r["cold_driven"] >= 1)
    if not known_ok:
        out["verdict"] = "NEITHER (T1 INSENSITIVE)"
    elif "SEPARATES" in v and "REVERSED" in v:
        out["verdict"] = "CONFLICTING"
    elif "REVERSED" in v:
        out["verdict"] = "REVERSED"
    elif n_both >= 2:
        out["verdict"] = "MIXED"
    else:
        sd, sc = hd != "not supported", hc != "not supported"
        out["verdict"] = ("SUPPORTS BOTH" if sd and sc else "SUPPORTS H-DRIVEN ONLY" if sd else
                          "SUPPORTS H-CASCADE ONLY" if sc else "NEITHER")
        if out["verdict"] == "NEITHER":
            t1 = G[G.test == "T1"].iloc[0]
            ev = d[d.role.isin(["hot", "cold"]) & d.use & ~d.test.isin(tuple(descriptive))]
            if t1.verdict == "NOT TESTABLE" or (ev.call == "UNDETERMINED").mean() > 0.5:
                out["verdict"] = "NEITHER (UNDERPOWERED)"
    out.update(falsified(G, d, descriptive))
    return out


def falsified(G: pd.DataFrame, d: pd.DataFrame, descriptive=()) -> dict:
    """RULES 10.3. The clause "the same in two of T2, T4" needs both tests in the decision table (A2)."""
    def hot_fals(T):
        r = G[G.test == T].iloc[0]
        return r["n_hot"] >= 2 and r["hot_cc"] >= r["n_hot"] / 2.0 and r["hot_driven"] == 0

    def cold_fals(T):
        r = G[G.test == T].iloc[0]
        return r["n_cold"] >= 2 and r["cold_driven"] >= r["n_cold"] / 2.0
    pair_ok = not ({"T2", "T4"} & set(descriptive))
    fd = hot_fals("T1") or (pair_ok and hot_fals("T2") and hot_fals("T4"))
    fc = cold_fals("T1") or (pair_ok and cold_fals("T2") and cold_fals("T4"))
    return dict(h_driven_falsified=bool(fd), h_cascade_falsified=bool(fc))


def transform_pair(d: pd.DataFrame) -> bool:
    """BL DRIVEN and MFZ CASCADE-CONSISTENT in T1 or in T2."""
    for T in ("T1", "T2"):
        g = d[d.test == T].set_index("seg")
        if "BL" in g.index and "MFZ" in g.index:
            if g.loc["BL", "call"] == "DRIVEN" and g.loc["MFZ", "call"] == "CASCADE-CONSISTENT":
                return True
    return False


def permitted_claim(res: dict, fragile: bool, pair: bool, exp_cc_t1: bool) -> str:
    """RULES 10.5."""
    v = res["verdict"]
    if v.startswith("NEITHER") or v in ("REVERSED", "CONFLICTING") or res["h_driven_falsified"] \
            or res["h_cascade_falsified"]:
        s = "no title claim; descriptive split (gate G1)"
    elif v == "MIXED":
        s = "both modes occur on both groups, with proportions"
    elif v == "SUPPORTS BOTH":
        if pair and not exp_cc_t1:
            s = "cold boundaries behave as cascades; hot boundaries are driven"
        else:
            s = ("the hot boundaries we could test show forcing beyond cascades and the cold ones do not; the data do "
                 "not separate temperature from boundary type")
    elif v == "SUPPORTS H-DRIVEN ONLY":
        s = "hot boundaries show forcing beyond cascades; the cold boundaries are undetermined"
    else:
        s = "cold boundaries are consistent with cascades at the tested power; the hot boundaries are undetermined"
    if "T1 only" in res.get("h_driven", "") or "T1 only" in res.get("h_cascade", ""):
        s += " [limited to rate bursts beyond cascades: no statement on foreshocks, stress drop or sequence shape]"
    if fragile and not s.startswith("no title"):
        s = s.replace(" show ", " suggest ").replace(" behave ", " suggest they behave ") + " (FRAGILE)"
    return s
