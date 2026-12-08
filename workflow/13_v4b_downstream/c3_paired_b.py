"""Characterization stage, step 3: paired bootstrap of b between v4B and v6.1 on common events (EXP-150, EXP-258).

Study 20261207-v4b-downstream (plan EL-030; rule 6 of characterize/method_card.md, written before any v4B statistic).
Label: exploratory (v4B), not gated. v4B is PRIVATE; outputs go to characterize/compare on /wd1. No v4B number here.

Common events: the same detection in both catalogs (raw_ID), an earthquake in both (event_flag_v4b empty: the ingest
union holds the v6.1 flags), a magnitude in both, and the same unit in both catalogs (S1 segment: v4B seg from the
ingest table, v6.1 seg from pb_common on the v6.1 hypocentres; region box: v4B box of the v4B epicentre, v6.1 box of
the clustering table). Each catalog at its own Mc (the clustering rule, MAXC + 0.2, largest yearly value, on the
common set in that catalog's scale), fixed in the resamples. Aki-Utsu b on continuous magnitudes (as the clustering
code). Resampling: (a) events with replacement; (b) calendar months of the unit with replacement (time clustering),
2000 resamples each. Delta b = b_v4B - b_v61 and the ratio b_v4B / b_v61 with 95 % intervals. Scale check: the
ratio a pure magnitude-scale change predicts lies between b_ratio_scale_lo and _hi (compare/mag_scale_slope_by_unit.csv).
Verdict: 'no difference resolved' (Delta b interval holds 0); 'within the scale relation' (ratio interval overlaps
the scale bracket); else 'not explained by the scale relation (exploratory)'.
Sets: main (every common event), ctl_noimp (without impossible values, R1), ctl_noimp_union (R1 or R2). Control
ctl_nonew equals main here (new events have no v6.1 row and are never common).
"""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "06_analysis"))
from c2_characterize import mc_rule, SEGS, LABEL  # noqa: E402

STUDY = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
C = STUDY / "characterize"
V61Z = Path("/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters/events_zbz_v61.csv.gz")
NB = 2000
LN10 = np.log(10.0)


def b_from(sum_dm, n):
    with np.errstate(divide="ignore", invalid="ignore"):
        return n / (LN10 * sum_dm)


def paired(g, rng):
    m4, m6, mon = g.M.values, g.M_v61.values, g.month.values
    yr = g.year.values
    mc4, _ = mc_rule(m4, yr)
    mc6, _ = mc_rule(m6, yr)
    a4 = m4 >= mc4 - 1e-9
    a6 = m6 >= mc6 - 1e-9
    d4 = np.where(a4, m4 - mc4, 0.0)
    d6 = np.where(a6, m6 - mc6, 0.0)
    out = dict(n_common=len(g), Mc_v4B=round(mc4, 2), Mc_v61=round(mc6, 2), n_above_v4B=int(a4.sum()),
               n_above_v61=int(a6.sum()), n_above_both=int((a4 & a6).sum()),
               b_v4B=float(b_from(d4.sum(), a4.sum())), b_v61=float(b_from(d6.sum(), a6.sum())))
    out["dB"] = out["b_v4B"] - out["b_v61"]
    out["ratio"] = out["b_v4B"] / out["b_v61"]
    n = len(g)
    # (a) events
    db, rt = [], []
    for k in range(0, NB, 200):
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=min(200, NB - k)).astype(float)
        b4 = b_from(w @ d4, w @ a4)
        b6 = b_from(w @ d6, w @ a6)
        db.append(b4 - b6)
        rt.append(b4 / b6)
    db, rt = np.concatenate(db), np.concatenate(rt)
    out.update(dB_lo_ev=np.percentile(db, 2.5), dB_hi_ev=np.percentile(db, 97.5),
               ratio_lo_ev=np.percentile(rt, 2.5), ratio_hi_ev=np.percentile(rt, 97.5))
    # (b) calendar-month blocks
    u, inv = np.unique(mon, return_inverse=True)
    S4, N4 = np.bincount(inv, d4), np.bincount(inv, a4.astype(float))
    S6, N6 = np.bincount(inv, d6), np.bincount(inv, a6.astype(float))
    k = rng.integers(0, len(u), (NB, len(u)))
    b4 = b_from(S4[k].sum(1), N4[k].sum(1))
    b6 = b_from(S6[k].sum(1), N6[k].sum(1))
    out.update(n_month_blocks=len(u), dB_lo_blk=np.percentile(b4 - b6, 2.5), dB_hi_blk=np.percentile(b4 - b6, 97.5),
               ratio_lo_blk=np.percentile(b4 / b6, 2.5), ratio_hi_blk=np.percentile(b4 / b6, 97.5))
    return out


def verdict(r):
    lo, hi = min(r.dB_lo_ev, r.dB_lo_blk), max(r.dB_hi_ev, r.dB_hi_blk)   # the wider of the two intervals
    rlo, rhi = min(r.ratio_lo_ev, r.ratio_lo_blk), max(r.ratio_hi_ev, r.ratio_hi_blk)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "error"
    if lo <= 0 <= hi:
        return "no difference resolved"
    if np.isfinite(r.b_ratio_scale_lo) and rlo <= r.b_ratio_scale_hi and rhi >= r.b_ratio_scale_lo:
        return "within the scale relation"
    return "not explained by the scale relation (exploratory)"


def main():
    b = pd.read_csv(C / "inputs/v4B_bundle_main.csv",
                    usecols=["ID", "time", "lat", "lon", "M", "M_v61", "seg", "source", "event_flag",
                             "impossible_R1", "impossible_union"], low_memory=False)
    sg = pd.read_csv(C / "inputs/v61_segments.csv").set_index("ID").seg
    zb = pd.read_csv(C / "zbz/main/events_zbz_v4B.csv.gz", usecols=["event_id", "region"]).set_index("event_id").region
    z6 = pd.read_csv(V61Z, usecols=["event_id", "region"]).set_index("event_id").region
    b = b[b.source.eq("shared") & b.event_flag.fillna("").eq("") & b.M.notna() & b.M_v61.notna()].copy()
    b["seg_v61"] = b.ID.map(sg)
    b["box"], b["box_v61"] = b.ID.map(zb), b.ID.map(z6)
    t = pd.to_datetime(b.time, utc=True, format="ISO8601")
    b["year"], b["month"] = t.dt.year.values, t.dt.strftime("%Y-%m").values
    sl = pd.read_csv(C / "compare/mag_scale_slope_by_unit.csv")
    rows = []
    for setname, keep in [("main", np.ones(len(b), bool)), ("ctl_noimp", ~b.impossible_R1.astype(bool).values),
                          ("ctl_noimp_union", ~b.impossible_union.astype(bool).values)]:
        x = b[keep]
        for unit, c4, c6, ids in [("seg", "seg", "seg_v61", SEGS),
                                  ("box", "box", "box_v61", ["AX", "EN", "BL", "GO", "MT", "WA", "OR", "PU", "ON"])]:
            for u in ids:
                g = x[(x[c4] == u) & (x[c6] == u)]
                r = dict(set=setname, unit=unit, unit_id=u, n_v4B_unit=int((x[c4] == u).sum()),
                         n_v61_unit=int((x[c6] == u).sum()))
                if len(g) >= 100:
                    r.update(paired(g, np.random.default_rng(zlib.crc32(f"{setname}{unit}{u}".encode()))))
                rows.append(r)
    T = pd.DataFrame(rows)
    T = T.merge(sl[["unit", "unit_id", "median_dM", "slope_fwd_v4B_on_v61", "slope_rev_v61_on_v4B", "b_ratio_scale_lo",
                    "b_ratio_scale_hi"]], on=["unit", "unit_id"], how="left")
    T["verdict"] = [verdict(r) if np.isfinite(r.get("b_v4B", np.nan)) else "not computable (n < 100)"
                    for _, r in T.iterrows()]
    T.insert(0, "label", LABEL)
    T["scales"] = "b_v4B in v4B M (GENIE, undocumented); b_v61 in v6.1 M (Route A ML; Mw >= 4.5)"
    T.to_csv(C / "compare/b_paired_bootstrap_v4B_vs_v61.csv", index=False, float_format="%.4f")
    print(T[["set", "unit", "unit_id", "n_common", "Mc_v4B", "Mc_v61", "b_v4B", "b_v61", "dB_lo_blk", "dB_hi_blk",
             "ratio_lo_blk", "ratio_hi_blk", "b_ratio_scale_lo", "b_ratio_scale_hi", "verdict"]].round(3).to_string())


if __name__ == "__main__":
    main()
