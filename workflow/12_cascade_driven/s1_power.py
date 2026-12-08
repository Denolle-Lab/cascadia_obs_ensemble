#!/usr/bin/env python3
"""S1 (D-B123): power, false-positive rates, equivalence thresholds, dependence and group operating characteristics
from the synthetic study (RULES_catalog_tests.md section 12.3).

Run: python s1_power.py [--syn DIR] [--out DIR]
Inputs: DIR/replicates_partial.jsonl of s1_synth.py. Outputs (in --out): fpr_table.csv, power_table.csv,
q95_ref.csv, dependence.csv, group_oc.csv, power_summary.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

import s1_decide as D

SYN = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/s1/synthetic")
TESTS = ["T1", "T2", "T3", "T4"]
NULL_SCEN = ["S0", "S4", "S5", "S6", "S7"]
FORCED = ["S1", "S2", "S3"]
N_CELLS = [200, 400, 700, 1000, 2000]
F_REF = 0.05
UNIT = {"T2": "T2_n_ms", "T3": "T3_n_scored", "T4": "T4_n_scored"}


def load(syn=SYN):
    rows = [json.loads(x) for x in (Path(syn) / "replicates_partial.jsonl").read_text().splitlines() if x.strip()]
    d = pd.DataFrame(rows)
    if "error" in d:
        d = d[d.error.isna()].copy()
    for T in TESTS:
        u = d.get(f"{T}_undetermined")
        tst = d.get(f"{T}_testable")
        ok = d[f"{T}_p"].notna()
        if tst is not None and T != "T1":
            ok &= tst.fillna(False).astype(bool)
        if u is not None:
            ok &= ~u.fillna(False).astype(bool)
        d[f"{T}_ok"] = ok
    return d


def cp_lower(k, n, conf=0.90):
    """One-sided lower Clopper-Pearson bound at level conf."""
    return float(beta.ppf(1 - conf, k, n - k + 1)) if k > 0 else 0.0


def rates(g, T):
    ok = g[f"{T}_ok"]
    n = int(ok.sum())
    p = g.loc[ok, f"{T}_p"]
    k05, k01 = int((p < 0.05).sum()), int((p <= 0.0101).sum())
    return dict(n_rep=len(g), n_ok=n, testable=n / len(g) if len(g) else np.nan,
                rej05=k05 / n if n else np.nan, rej01=k01 / n if n else np.nan,
                se05=np.sqrt(0.05 * 0.95 / n) if n else np.nan, lo90_01=cp_lower(k01, n) if n else np.nan)


def fpr_table(d):
    rows = []
    for (s, v, N), g in d[d.scen.isin(NULL_SCEN)].groupby(["scen", "variant", "N"]):
        for T in TESTS:
            r = rates(g, T)
            r.update(scen=s, variant=v, N=N, test=T, flag=bool(r["n_ok"] and r["rej05"] > 0.05 + 2 * r["se05"]))
            rows.append(r)
    return pd.DataFrame(rows)


def power_table(d):
    rows = []
    for (s, v, f, N), g in d[d.scen.isin(FORCED)].groupby(["scen", "variant", "f", "N"]):
        for T in TESTS:
            r = rates(g, T)
            r.update(scen=s, variant=v, f=f, N=N, test=T)
            r["true_forced_med"] = float(g.true_forced.median())
            rows.append(r)
    return pd.DataFrame(rows)


def q95_table(d):
    """q95_ref per test and N cell (main grid, f = 0.05, largest over S1-S3), RULES 9.1."""
    rows = []
    g0 = d[d.scen.isin(FORCED) & (d.variant == "base") & np.isclose(d.f, F_REF)]
    for T in TESTS:
        for N in N_CELLS:
            qs = []
            for s in FORCED:
                g = g0[(g0.scen == s) & (g0.N == N) & g0[f"{T}_ok"]]
                if len(g) >= 30:
                    qs.append(float(np.quantile(g[f"{T}_p"], 0.95)))
            rows.append(dict(test=T, N=N, q95_ref=max(qs) if len(qs) == len(FORCED) else np.nan,
                             n_min=min([len(g0[(g0.scen == s) & (g0.N == N) & g0[f"{T}_ok"]]) for s in FORCED])))
    return pd.DataFrame(rows)


def unit_medians(d):
    """Median test unit (events, mainshocks, scored sequences) per synthetic N cell, f = 0.05, S1-S3, base."""
    g = d[d.scen.isin(FORCED) & (d.variant == "base") & np.isclose(d.f, F_REF)]
    out = {"T1": {N: float(N) for N in N_CELLS}}
    for T, col in UNIT.items():
        out[T] = {N: float(g.loc[g.N == N, col].median()) if (g.N == N).any() else np.nan for N in N_CELLS}
    return out


def q95_ref(d, test, size, sigma=None, units=None):
    """Equivalence threshold for one segment (RULES 9.1): the largest over S1-S3 of the 95th percentile of the test's
    p at f = 0.05, at the synthetic size nearest below the segment's size in the test's unit (events for T1,
    mainshocks for T2, scored sequences for T3, T4; a synthetic size is the median unit count of its N cell), at the
    location-error level at or above the segment's median sigma_loc. The f = 0.05 replicates have h = 1.3 km only, so a
    segment with sigma_loc > 1.3 km has no threshold (NaN: never CASCADE-CONSISTENT). At least 30 replicates per
    scenario; NaN otherwise."""
    if sigma is not None and sigma > 1.3:
        return np.nan
    units = units or unit_medians(d)
    cells = [N for N in N_CELLS if np.isfinite(units[test][N]) and units[test][N] <= size]
    if not cells:
        return np.nan
    N = max(cells, key=lambda x: units[test][x])
    g0 = d[d.scen.isin(FORCED) & (d.variant == "base") & np.isclose(d.f, F_REF) & (d.N == N) & d[f"{test}_ok"]]
    qs = []
    for s in FORCED:
        g = g0[g0.scen == s]
        if len(g) < 30:
            return np.nan
        qs.append(float(np.quantile(g[f"{test}_p"], 0.95)))
    return max(qs)


def dependence(d):
    rows = []
    for (s, v), g in d[d.scen.isin(["S0", "S4", "S5"])].groupby(["scen", "variant"]):
        t1 = g.T1_ok & (g.T1_p < 0.05)
        for T in ("T2", "T3", "T4"):
            tk = g[f"{T}_ok"] & (g[f"{T}_p"] < 0.05)
            rows.append(dict(scen=s, variant=v, test=T, n=len(g), k_both=int((t1 & tk).sum()), k_T1=int(t1.sum()),
                             p_both=float((t1 & tk).mean()),
                             p_T1=float(t1.mean()), p_Tk=float(tk.mean()),
                             p_Tk_given_T1=float((t1 & tk).sum() / t1.sum()) if t1.sum() else np.nan))
    return pd.DataFrame(rows)


def _cell(N):
    c = [x for x in N_CELLS if x <= N]
    return c[-1] if c else N_CELLS[0]


def _draw(d, rng, scen_pool, N, f):
    g = d[d.scen.isin(scen_pool) & (d.variant == "base") & (d.N == _cell(N)) & np.isclose(d.f, f)]
    return g.iloc[rng.integers(len(g))] if len(g) else None


# planning sizes on v6.1 (RULES 3.4). T1, T3, T4 from the uniform run (events at Mc_C); T2 from the segment run
# (events at Mc_s, isolated mainshocks at Mc_s + 1.5); AX (known answer, T1 only) from the segment run.
PLAN = {"BL": dict(role="hot", N_u=2146, N_s=7226, ms=59), "GR": dict(role="hot", N_u=479, N_s=479, ms=0),
        "GP": dict(role="cold", N_u=431, N_s=572, ms=3), "MFZ": dict(role="cold", N_u=356, N_s=652, ms=11),
        "MTJ": dict(role="cold", N_u=458, N_s=906, ms=32), "GS": dict(role="cold", N_u=255, N_s=1815, ms=40),
        "AX": dict(role="known", N_u=274, N_s=3738, ms=11)}
SIGMA = {"BL": 0.92, "GR": 0.99, "GP": 0.52, "MFZ": 0.70, "MTJ": 0.58, "GS": 0.50, "AX": 0.36}
F_AX = 0.4      # the 2015 eruption: the strongest forcing of the grid


def size_cell(test, n_events, size, units):
    """Synthetic N cell of a segment for one test (A2): T1, T3, T4 by events at the run's Mc; T2 by mainshocks, the
    cell whose median mainshock count is nearest below (the smallest cell when below every cell)."""
    if test != "T2":
        return _cell(n_events)
    c = [N for N in N_CELLS if np.isfinite(units["T2"][N]) and units["T2"][N] <= size]
    return max(c, key=lambda x: units["T2"][x]) if c else N_CELLS[0]


def calibrate_p(p, test, n_events, size, d, calibrated, units, _ref_cache=None):
    """12.4 as amended (A2): when (test, scenario, variant, N) is flagged and N is the segment's cell, p is replaced
    by its rank among that scenario's replicate p-values (at least 30), the largest over flagged scenarios.
    Returns (p, label)."""
    if not calibrated or not np.isfinite(p):
        return p, ""
    cell = size_cell(test, n_events, size, units)
    best, lab = p, ""
    for T, scen, var, N in calibrated:
        if T != test or int(N) != cell:
            continue
        key = (T, scen, var, int(N))
        if _ref_cache is not None and key in _ref_cache:
            ref = _ref_cache[key]
        else:
            ref = np.sort(d[(d.scen == scen) & (d.variant == var) & (d.N == int(N)) & d[f"{T}_ok"]][f"{T}_p"].values)
            if _ref_cache is not None:
                _ref_cache[key] = ref
        if len(ref) >= 30:
            pc = (1 + np.searchsorted(ref, p + 1e-12, side="right")) / (len(ref) + 1)
            if pc > best:
                best, lab = float(pc), f"study-calibrated ({scen} {var} N={N})"
    return best, lab


def group_oc(d, n_draw=2000, seed=11, descriptive=(), dependent=(), calibrated=()):
    """RULES 12.3: the decision code on virtual groups at the planning sizes. Each segment draws one replicate at its
    uniform-run size (T1) and one of the same scenario and f at its segment-run size (T2, T3, T4; T2 testable only
    when the planning mainshock count is >= 10), the runs the planning counts give under 3.4. Forced segments draw from
    S1-S3 at f = 0.2, null ones from S0; AX draws a forced replicate at f = 0.4. q95_ref per segment and test from
    q95_ref(); p-values flagged under 12.4 are calibrated at the segment's cell as in the runner (calibrate_p)."""
    cache = {}
    rng = np.random.default_rng(seed)
    designs = {"all null": (set(), 0.0), "hot forced, cold null": ({"BL", "GR"}, 0.2),
               "all forced": ({"BL", "GR", "GP", "MFZ", "MTJ", "GS"}, 0.2), "one hot forced (BL)": ({"BL"}, 0.2),
               "one hot forced (GR)": ({"GR"}, 0.2)}
    units = unit_medians(d)
    out = []
    for name, (forced, f) in designs.items():
        counts, n_ok = {}, 0
        for _ in range(n_draw):
            rows = []
            for seg, info in PLAN.items():
                if seg == "AX":
                    pool, ff = FORCED, F_AX
                elif seg in forced:
                    pool, ff = FORCED, f
                else:
                    pool, ff = ["S0"], 0.0
                ru = _draw(d, rng, pool, info["N_u"] if seg != "AX" else info["N_s"], ff)
                if ru is None:
                    continue
                rs = _draw(d, rng, [ru.scen], info["N_s"], ff)
                for T in TESTS:
                    r = ru if T == "T1" else rs
                    if r is None:
                        continue
                    tst = bool(r[f"{T}_ok"])
                    if T == "T2":
                        tst = tst and info["ms"] >= 10
                        size, nev = info["ms"], info["N_s"]
                    elif T == "T1":
                        size = nev = info["N_u"] if seg != "AX" else info["N_s"]
                    else:
                        size, nev = r[UNIT[T]], info["N_s"]
                    if seg == "AX" and T != "T1":
                        continue
                    p, pm = r[f"{T}_p"], r.get(f"{T}_p_mid", r[f"{T}_p"])
                    pc, lab = calibrate_p(p, T, nev, size, d, calibrated, units, cache)
                    if lab:
                        p, pm = pc, max(pm, pc) if np.isfinite(pm) else pc
                    rows.append(dict(test=T, seg=seg, role=info["role"], testable=tst, p=p, p_mid=pm,
                                     undetermined=False, q95_ref=q95_ref(d, T, size, SIGMA[seg], units)))
            if not rows or len({x["seg"] for x in rows}) < len(PLAN):
                continue
            n_ok += 1
            dd = D.segment_calls(pd.DataFrame(rows), descriptive=descriptive)
            G = D.group_calls(dd, descriptive=descriptive)
            ax = dd[(dd.seg == "AX") & (dd.test == "T1")]
            known_ok = bool(len(ax) and (ax.call == "DRIVEN").iloc[0])
            v = D.overall(G, dd, known_ok=known_ok, descriptive=descriptive, dependent=dependent)["verdict"]
            counts[v] = counts.get(v, 0) + 1
        for v, k in sorted(counts.items(), key=lambda x: -x[1]):
            out.append(dict(design=name, verdict=v, share=k / n_ok, n_draw=n_ok))
    return pd.DataFrame(out)


def plan_cells(units=None):
    """Synthetic N cells that stand for the v6.1 planning sizes of each test (AX excluded), in the test's own run and
    unit, mapped as q95_ref does (9.1): T1 runs at the uniform Mc (3.4) -> events N_u; T2 at the segment Mc ->
    mainshocks, the cell whose median mainshock count is nearest below the segment's (none if below every cell); T3, T4
    at the segment Mc -> events N_s (no planning count of scored sequences exists before the real run)."""
    out = {"T1": sorted({_cell(v["N_u"]) for k, v in PLAN.items() if k != "AX"}),
           "T3": sorted({_cell(v["N_s"]) for k, v in PLAN.items() if k != "AX"})}
    out["T4"] = out["T3"]
    t2 = set()
    for k, v in PLAN.items():
        if k == "AX" or units is None:
            continue
        c = [N for N in N_CELLS if np.isfinite(units["T2"][N]) and units["T2"][N] <= v["ms"]]
        if c:
            t2.add(max(c, key=lambda x: units["T2"][x]))
    out["T2"] = sorted(t2)
    return out


def amendments(F, P, Dp, units=None, cells=None):
    """RULES 12.4 and 12.3: which tests get calibrated p-values, become descriptive or do not count as second test.
    cells: planning cells per test (plan_cells); the default is plan_cells(units)."""
    cells = cells or plan_cells(units)
    fl = pd.concat([F[F.flag & (F.test == T) & F.N.isin(cells[T])] for T in TESTS])
    calib = sorted({(r.test, r.scen, r.variant, int(r.N)) for r in fl.itertuples()})
    # power at a planning size = mean over S1-S3 of the share of testable replicates with p < 0.05 (fixed before the
    # study results, amendment A2); descriptive when below 0.5 at every planning size of the test
    best = {}
    for T in TESTS:
        pm = P[(P.test == T) & (P.variant == "base") & np.isclose(P.f, 0.2) & P.N.isin(cells[T])]
        m = pm.groupby("N").rej05.mean()
        best[T] = round(float(m.max()), 3) if len(m) and np.isfinite(m.max()) else float("nan")
    descriptive = sorted(T for T in TESTS if not best[T] >= 0.5)
    dep = Dp[Dp.scen.isin(["S4", "S5"]) & (Dp.p_Tk_given_T1 > 0.5)]
    dependent = sorted(set(dep.test))
    dep_counts = {f"{r.test} {r.scen} {r.variant}": f"{int(r.k_both)}/{int(r.k_T1)}"
                  for r in Dp[Dp.scen.isin(["S4", "S5"])].itertuples()}
    return dict(calibrated=calib, descriptive=descriptive, dependent=dependent, best_power_f02=best,
                plan_cells={T: [int(x) for x in c] for T, c in cells.items()},
                dependence_counts_both_over_T1=dep_counts)


def md(t, index=True):
    """Markdown table without the tabulate dependency."""
    t = t.reset_index() if index else t
    cols = [str(c) for c in t.columns]
    fmt = lambda v: "" if (isinstance(v, float) and not np.isfinite(v)) else str(v)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--syn", default=str(SYN))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-draw", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out or a.syn)
    out.mkdir(parents=True, exist_ok=True)
    d = load(a.syn)
    F = fpr_table(d)
    P = power_table(d)
    Q = q95_table(d)
    Dp = dependence(d)
    units = unit_medians(d)
    A = amendments(F, P, Dp, units)
    # sensitivity: every test on the event cells of the uniform run (the mapping before A2)
    ev = {T: sorted({_cell(v["N_u"]) for k, v in PLAN.items() if k != "AX"}) for T in TESTS}
    A_ev = amendments(F, P, Dp, units, ev)
    A["sensitivity_event_cells_uniform"] = {k: A_ev[k] for k in ("calibrated", "descriptive", "best_power_f02",
                                                                 "plan_cells")}
    S = pd.DataFrame([dict(seg=k, role=v["role"], sigma=SIGMA[k], N_T1=v["N_u"], q95_T1=q95_ref(d, "T1", v["N_u"], SIGMA[k], units),
                           ms_T2=v["ms"], q95_T2=q95_ref(d, "T2", v["ms"], SIGMA[k], units)) for k, v in PLAN.items()])
    S.to_csv(out / "q95_ref_segments.csv", index=False)
    pd.DataFrame(units).rename_axis("N").to_csv(out / "unit_medians.csv")
    G = group_oc(d, a.n_draw, descriptive=A["descriptive"], dependent=A["dependent"], calibrated=A["calibrated"])
    (out / "amendments.json").write_text(json.dumps(A, indent=1, default=str))
    for name, t in (("fpr_table", F), ("power_table", P), ("q95_ref", Q), ("dependence", Dp), ("group_oc", G)):
        t.to_csv(out / f"{name}.csv", index=False)
    pd.set_option("display.width", 200)
    lines = [f"# S1 synthetic study: summary ({len(d)} replicates)", ""]
    lines.append("## False-positive rate (p < 0.05), flagged when above 0.05 + 2 SE")
    lines.append(md(F.pivot_table(index=["scen", "variant", "N"], columns="test", values="rej05").round(3)))
    lines.append("")
    lines.append("## Power (p < 0.05), main grid")
    pm = P[P.variant == "base"]
    lines.append(md(pm.pivot_table(index=["scen", "f", "N"], columns="test", values="rej05").round(2)))
    lines.append("")
    lines.append("## Power (p <= 0.01), main grid")
    lines.append(md(pm.pivot_table(index=["scen", "f", "N"], columns="test", values="rej01").round(2)))
    lines.append("")
    lines.append("## Variants at f = 0.2 (p < 0.05)")
    lines.append(md(P[P.variant != "base"].pivot_table(index=["scen", "variant", "N"], columns="test",
                                                       values="rej05").round(2)))
    lines.append("")
    lines.append("## Testable share (main grid, f = 0.2)")
    lines.append(md(pm[np.isclose(pm.f, 0.2)].pivot_table(index=["scen", "N"], columns="test",
                                                            values="testable").round(2)))
    lines.append("")
    lines.append("## q95_ref (f = 0.05)")
    lines.append(md(Q.pivot_table(index="N", columns="test", values="q95_ref").round(3)))
    lines.append("")
    lines.append("Per segment at the v6.1 planning sizes (T1 events at Mc_C; T2 mainshocks at Mc_s; T3, T4 are set by "
                 "the runner from the scored sequences of the real run):")
    lines.append(md(S, index=False))
    lines.append("")
    lines.append("## Dependence on T1")
    lines.append(md(Dp.round(3), index=False))
    lines.append("")
    lines.append("## Amendment triggers (RULES 12.4, 12.3)")
    lines.append("```\n" + json.dumps(A, indent=1, default=str) + "\n```")
    lines.append("")
    lines.append("## Group operating characteristics (planning sizes)")
    lines.append(md(G.round(3), index=False))
    (out / "power_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
