"""Interpretation stage (catalog-interpret E1/E4/E8): score per-segment numbers of v4B and v6.1 against the published
sequence statistics of literature/seismicity_checks.csv (EL-022), with each published threshold placed on each
catalog's magnitude scale under the bracket of interpret/declared_rules.md section 2.

Study 20261207-v4b-downstream, plan EL-036. Label: exploratory (v4B), not gated. v4B (McBrearty: GENIE + station
terms + GraphDD) is unpublished and PRIVATE: every output goes to interpret/ on /wd1, never to git. This file holds
no v4B-derived number: every v4B offset is read at run time from the characterization tables (EL-035).

Reads: characterize/inputs (bundles), characterize/zbz/<run>, the v6.1 catalog and clustering tables (through
c2_characterize.load_run), characterize/compare/{seg_mc_b,b_paired_bootstrap}_v4B_vs_v61.csv,
characterize/checks/large_magnitudes_v4B_v61_comcat.csv, the ANSS file of the characterization (Axial check).
Writes: interpret/tables/lit_checks_values.csv (one row per check, run and reading), interpret/tables/
named_sequences.csv, interpret/plausibility/axial_2015_comcat.csv. No depth is read.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_characterize as C2  # noqa: E402

V4 = C2.V4
STUDY = C2.STUDY
OUT = STUDY / "interpret"
CMP = STUDY / "characterize/compare"
CHK = STUDY / "characterize/checks"
ANSS = Path("/home/mdenolle/cascadia_obs_ensemble/data/magnitude_v4/anss_2010-16.csv")
RUNS = ["v61", "main", "ctl_noimp", "ctl_nonew"]
LABEL = C2.LABEL

# published windows (literature/seismicity_checks.csv; copied here as numbers of the published checks, not v4B)
LIT = pd.read_csv(STUDY / "literature/seismicity_checks.csv").set_index("check_id")
REN_OFFSET = 0.73        # P-SEQ-06: Ren 2023 ML above NEIC on BL
AX_ANCHOR = 0.39         # open Axial anchor gap of the cabled deployment (D-B091 backlog E1), sign unsettled
V61_OBS_HIGH_M = (-0.99, -0.55)  # EXP-071/EXP-068: OBS-only events against ComCat above M 3.5
CAN_ML_TO_MW = 0.62      # P-SEQ-130: Canadian ML = Mw - 0.62 offshore Vancouver Island


def t(s):
    return pd.Timestamp(s, tz="UTC")


def window_verdict(x, cid):
    """pass / marginal / conflict from the check's windows (range or min)."""
    r = LIT.loc[cid]
    if x is None or not np.isfinite(x):
        return "error (no value)"
    if r.bound == "range":
        if r.pass_lo <= x <= r.pass_hi:
            return "pass"
        if r.hard_lo <= x <= r.hard_hi:
            return "marginal"
        return "conflict"
    if r.bound == "min":
        if x >= r.pass_lo:
            return "pass"
        if pd.notna(r.hard_lo) and x >= r.hard_lo:
            return "marginal"
        return "conflict"
    return "error (bound type)"


def combine(verdicts):
    v = sorted(set(verdicts))
    if len(v) == 1:
        return v[0]
    if any(x.startswith("error") or x.startswith("below") for x in v):
        return "; ".join(v)
    return "scale-dependent (" + " / ".join(v) + ")"


def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def omori_p(tt, T0, T1):
    """Maximum-likelihood modified Omori (K, c, p) on times tt (days after the mainshock) in [T0, T1]."""
    tt = np.asarray(tt, float)
    n = len(tt)
    if n < 20:
        return np.nan, np.nan, n

    def integ(c, p):
        if abs(p - 1) < 1e-6:
            return np.log((T1 + c) / (T0 + c))
        return ((T1 + c) ** (1 - p) - (T0 + c) ** (1 - p)) / (1 - p)

    def nll(x):
        c, p = np.exp(x[0]), x[1]
        if not (0.2 < p < 3):
            return 1e12
        K = n / integ(c, p)
        return -(n * np.log(K) - p * np.log(tt + c).sum() - K * integ(c, p))

    best = None
    for c0 in (0.001, 0.01, 0.1):
        for p0 in (0.8, 1.0, 1.2):
            r = minimize(nll, [np.log(c0), p0], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8,
                                                                                     maxiter=4000))
            if best is None or r.fun < best.fun:
                best = r
    return float(best.x[1]), float(np.exp(best.x[0])), n


def main():
    mcb = pd.read_csv(CMP / "seg_mc_b_v4B_vs_v61.csv").set_index(["run", "seg"])
    bp = pd.read_csv(CMP / "b_paired_bootstrap_v4B_vs_v61.csv")
    dM = bp[(bp.set == "main") & (bp.unit == "seg")].set_index("unit_id").median_dM   # v4B - v6.1, per segment
    lg = pd.read_csv(CHK / "large_magnitudes_v4B_v61_comcat.csv")
    rows, named = [], []

    def add(cid, run, reading, value, n, verdict, extra=""):
        rows.append(dict(label=LABEL, check_id=cid, prior_id=LIT.loc[cid].prior_id if cid in LIT.index else "",
                         run=run, reading=reading, value=value, n=n, verdict=verdict, detail=extra))

    for run in RUNS:
        e, f = C2.load_run(run)
        v4b = run != "v61"
        E = e[e.is_eq & e.M.notna()].copy()
        f["t0"] = pd.to_datetime(f.start, utc=True, format="ISO8601")
        lg_b = lg.merge(e[["ID", "seg"]], on="ID", how="left")
        mw_tie_all = float(lg_b.v4B_minus_comcat_Mw.median())
        mw_tie_exp = float(lg_b[lg_b.seg.eq("EXP")].v4B_minus_comcat_Mw.median())

        # ---- CK-SEQ-BL-b
        g = E[(E.seg == "BL") & (E.t >= t("2012-09-24")) & (E.t < t("2013-10-03"))]
        mcw = V4.mc_maxc(g.M.values)
        vv = []
        for rd, neic in (("R (Kuna ML = NEIC + 0.73)", 2.2 - REN_OFFSET), ("L (Kuna ML = NEIC)", 2.2)):
            thr = neic + (dM["BL"] if v4b else 0.0)
            mcu = max(mcw, thr)
            b, db, nb = V4.b_aki(g.M.values, mcu - 1e-9)
            vd = window_verdict(b, "CK-SEQ-BL-b") if nb >= LIT.loc["CK-SEQ-BL-b"].min_n else "below min_n"
            vv.append(vd)
            add("CK-SEQ-BL-b", run, rd, round(b, 3), nb, vd,
                f"b_err {db:.3f}; Mc_window {mcw:.2f}; threshold on catalog scale {thr:.2f}; Mc_used {mcu:.2f}")
        add("CK-SEQ-BL-b", run, "combined", np.nan, np.nan, combine(vv))
        bw, dbw, nbw = V4.b_aki(g.M.values, mcw - 1e-9)
        add("CK-SEQ-BL-b", run, "context: b at the window Mc only", round(bw, 3), nbw,
            "context", f"b_err {dbw:.3f}; Mc_window {mcw:.2f}")

        # ---- CK-SEQ-BL-swdur
        fs = f[(f.type == "swarm") & (f.seg == "BL") & f.lon_main.between(-128.2, -127.6)
               & (f.t0 >= t("2012-09-28")) & (f.t0 < t("2013-09-24"))]
        n = len(fs)
        for col, nm in (("duration_days", "median duration (above Mc members)"),
                        ("duration90_days", "post hoc: median time to 90 % of members")):
            x = float(np.median(fs[col]) * 24) if n else np.nan
            vd = window_verdict(x, "CK-SEQ-BL-swdur") if n >= 10 else "below min_n"
            add("CK-SEQ-BL-swdur", run, nm, round(x, 2) if n else np.nan, n, vd, "hours")

        # ---- CK-SEQ-BL-migr
        for nm, sel in (("all years", f.t0.notna()),
                        ("2012-09-28..2013-09-23", (f.t0 >= t("2012-09-28")) & (f.t0 < t("2013-09-24")))):
            fm = f[sel & (f.type == "swarm") & (f.seg == "BL")
                   & f.mig_migrating.astype(str).str.lower().eq("true")]
            n = len(fm)
            x = float(np.median(np.abs(fm.mig_v_radial_km_day)) / 24) if n else np.nan
            vd = window_verdict(x, "CK-SEQ-BL-migr") if n >= 5 else "below min_n"
            add("CK-SEQ-BL-migr", run, f"migrating BL swarms, {nm}", round(x, 4) if n else np.nan, n, vd,
                "km/h; resolvability uses v6.1 h_max (borrowed in v4B)")
        fr = f[(f.type == "swarm") & (f.seg == "BL") & f.mig_v_radial_km_day.notna()]
        add("CK-SEQ-BL-migr", run, "post hoc: every fitted BL swarm (test passed or not)",
            round(float(np.median(np.abs(fr.mig_v_radial_km_day)) / 24), 4) if len(fr) else np.nan, len(fr),
            "context", "km/h")

        # ---- CK-SEQ-BL-2015
        g = E[(E.seg == "BL") & (E.t >= t("2015-06-01 06:52:41")) & (E.t <= t("2015-06-01 07:52:41"))]
        ds = (round(mw_tie_all, 2), 0.0, round(float(dM["BL"]), 2)) if v4b else (V61_OBS_HIGH_M[0], V61_OBS_HIGH_M[1], 0.0)
        cnt = [int((g.M >= 3.9 + d - 1e-9).sum()) for d in ds]
        for d, c in zip(ds, cnt):
            add("CK-SEQ-BL-2015", run, f"threshold 3.9 {d:+.2f}", c, len(g), window_verdict(c, "CK-SEQ-BL-2015"),
                f"events in the hour: {len(g)}; largest M {g.M.max():.2f}" if len(g) else "no event in the hour")
        add("CK-SEQ-BL-2015", run, "combined", np.nan, np.nan,
            combine([window_verdict(c, "CK-SEQ-BL-2015") for c in cnt]))

        # ---- CK-SEQ-GS-b
        mc_gs = float(mcb.loc[(run, "GS"), "Mc_rule"])
        for R in (10, 5, 15):
            d = hav(E.lat.values, E.lon.values, 40.60, -124.05)
            g = E[(d <= R) & (E.t >= t("2014-07-11")) & (E.t < t("2015-09-02"))]
            b, db, nb = V4.b_aki(g.M.values, mc_gs - 1e-9)
            vd = window_verdict(b, "CK-SEQ-GS-b") if nb >= 100 else "below min_n"
            add("CK-SEQ-GS-b", run, f"radius {R} km" + ("" if R == 10 else " (sensitivity)"),
                round(b, 3) if np.isfinite(b) else np.nan, nb, vd,
                f"b_err {db:.3f}; Mc_GS {mc_gs:.2f}; events {len(g)}; share in segment GS "
                f"{(g.seg == 'GS').mean():.2f}" if len(g) else "no events")

        # ---- CK-SEQ-AX-n25 and n2pre
        for cid, d0, d1, mw in (("CK-SEQ-AX-n25", "2015-04-24", "2015-04-25", 2.5),
                                ("CK-SEQ-AX-n2pre", "2015-01-24", "2015-04-24", 2.0)):
            g = E[(E.seg == "AX") & (E.t >= t(d0)) & (E.t < t(d1))]
            mcd = V4.mc_maxc(g.M.values) if len(g) >= 50 else np.nan
            vv = []
            for a in (-AX_ANCHOR, 0.0, AX_ANCHOR):
                thr = mw + a + (dM["AX"] if v4b else 0.0)
                c = int((g.M >= thr - 1e-9).sum())
                if np.isfinite(mcd) and mcd < thr:
                    vd = window_verdict(c, cid)
                else:
                    vd = "not scored (day Mc not below the threshold)" if np.isfinite(mcd) else "error (fewer than 50 events)"
                vv.append(vd)
                add(cid, run, f"Mw {mw} on catalog scale {thr:.2f} (anchor {a:+.2f})", c, len(g), vd,
                    f"Mc of the window {mcd:.2f}; largest M {g.M.max():.2f}")
            add(cid, run, "combined", np.nan, np.nan, combine(vv))

        # ---- Nootka 2014-04-24 family: CK-SEQ-EXP-b, -n4, -p
        t0 = t("2014-04-24 03:10:11")
        near = e[(e.t - t0).abs() < pd.Timedelta(seconds=60)]
        if len(near):
            ev = near.sort_values("M", ascending=False).iloc[0]
            fid = ev.family_id
            fam = e[e.family_id.eq(fid)] if pd.notna(fid) and fid > 0 else e.iloc[0:0]
            mem = fam[(fam.t >= ev.t) & (fam.t <= t("2014-05-30 23:59:59")) & fam.is_eq & fam.M.notna()]
            mc_exp = float(mcb.loc[(run, "EXP"), "Mc_rule"])
            b, db, nb = V4.b_aki(mem.M.values, mc_exp - 1e-9)
            info = (f"family {fid}: {len(fam)} members {fam.t.min():%Y-%m-%d} to {fam.t.max():%Y-%m-%d}; "
                    f"mainshock M {ev.M:.2f} seg {ev.seg}; members in window {len(mem)}")
            add("CK-SEQ-EXP-b", run, f"members at or above catalog EXP Mc {mc_exp:.2f}",
                round(b, 3) if np.isfinite(b) else np.nan, nb,
                window_verdict(b, "CK-SEQ-EXP-b") if nb >= 100 else "below min_n", f"b_err {db:.3f}; {info}")
            ths = ((round(CAN_ML_TO_MW + 4.0 + mw_tie_exp, 2), "large-event Mw tie of EXP"),
                   (round(CAN_ML_TO_MW + 4.0 + float(dM["EXP"]), 2), "small-event dM to v6.1")) if v4b else \
                  ((round(CAN_ML_TO_MW + 4.0 + V61_OBS_HIGH_M[0], 2), "OBS-only low reading"),
                   (CAN_ML_TO_MW + 4.0, "Mw by construction"))
            vv = []
            for th, why in ths:
                c = int(((mem.M >= th - 1e-9) & (mem.t > ev.t)).sum())
                vv.append(window_verdict(c, "CK-SEQ-EXP-n4"))
                add("CK-SEQ-EXP-n4", run, f"threshold {th:.2f} ({why})", c, len(mem), vv[-1], info)
            add("CK-SEQ-EXP-n4", run, "combined", np.nan, np.nan, combine(vv))
            tt = (mem[(mem.M >= mc_exp - 1e-9)].t - ev.t).dt.total_seconds().values / 86400
            T1 = (t("2014-05-30 23:59:59") - ev.t).total_seconds() / 86400
            tt = tt[(tt >= 0.01) & (tt <= T1)]
            p, c, n = omori_p(tt, 0.01, T1)
            add("CK-SEQ-EXP-p", run, "MLE modified Omori, members >= EXP Mc, 0.01 d to 2014-05-30",
                round(p, 3) if np.isfinite(p) else np.nan, n,
                window_verdict(p, "CK-SEQ-EXP-p") if n >= 50 else "below min_n",
                f"c {c:.4f} d; {info}" if np.isfinite(c) else info)
        else:
            for cid in ("CK-SEQ-EXP-b", "CK-SEQ-EXP-n4", "CK-SEQ-EXP-p"):
                add(cid, run, "", np.nan, 0, "error (no event within 60 s of 2014-04-24 03:10:11)")

        # ---- CK-SEQ-MSH-swarm
        fm = f[(f.type == "swarm") & (f.seg == "MSH") & (f.t0 >= t("2013-01-01")) & (f.t0 < t("2015-10-01"))]

        def inwin(ts, pad):
            pd_ = pd.DateOffset(months=pad)
            w = [(t("2013-05-01") - pd_, t("2013-09-01") + pd_), (t("2014-07-01") - pd_, t("2014-11-01") + pd_),
                 (t("2015-07-01") - pd_, t("2015-08-01") + pd_)]
            return np.array([any(a <= x < b for a, b in w) for x in ts])

        for pad, nm in ((0, "declared windows"), (1, "windows widened by 1 month")):
            k = inwin(fm.t0, pad) if len(fm) else np.array([])
            x = float(k.mean()) if len(fm) else np.nan
            add("CK-SEQ-MSH-swarm", run, nm, round(x, 3) if len(fm) else np.nan, len(fm),
                window_verdict(x, "CK-SEQ-MSH-swarm") if len(fm) >= 2 else "below min_n",
                "families starting in a window: " + str(int(k.sum())) if len(fm) else "")
        qf = pd.read_csv(C2.CMP / "quarry_screen_families_v4B_vs_v61.csv", low_memory=False)
        qf = qf[(qf.run == run) & (qf.seg == "MSH") & qf.posthoc_excess_BH05_days.astype(str).str.lower().eq("true")]
        if len(qf):
            fm2 = fm[~fm.family_id.isin(set(qf.family_id))]
            k = inwin(fm2.t0, 0)
            add("CK-SEQ-MSH-swarm", run, "post hoc: without the quarry-candidate MSH families of the day-level screen "
                "(EL-035)", round(float(k.mean()), 3) if len(fm2) else np.nan, len(fm2),
                window_verdict(float(k.mean()), "CK-SEQ-MSH-swarm") if len(fm2) >= 2 else "below min_n",
                "families removed: " + ";".join(str(int(x)) for x in sorted(qf.family_id)))

        # ---- CK-SEQ-BL-EBDdur
        fb = f[(f.type == "swarm") & (f.seg == "BL") & (f.t0 >= t("2012-10-01")) & (f.t0 < t("2012-11-01"))]
        if len(fb):
            r = fb.sort_values("n", ascending=False).iloc[0]
            for col, nm in (("duration_days", "duration, above-Mc members"),
                            ("duration_all_days", "duration, all members"),
                            ("duration90_days", "post hoc: time to 90 % of members")):
                x = float(r[col])
                add("CK-SEQ-BL-EBDdur", run, nm, round(x, 2), int(r.n), window_verdict(x, "CK-SEQ-BL-EBDdur"),
                    f"family {r.family_id} start {r.start} n_all {r.n_all} Mmax {r.Mmax:.2f} lon_main "
                    f"{r.lon_main:.2f}")
        else:
            add("CK-SEQ-BL-EBDdur", run, "", np.nan, 0, "error (no BL swarm family starting 2012-10)")

        # ---- named sequences
        g = E[(E.seg == "BL") & (E.t >= t("2013-01-30")) & (E.t < t("2013-01-31"))]
        if len(g):
            ev = g.sort_values("M", ascending=False).iloc[0]
            fam = e[e.family_id.eq(ev.family_id)] if ev.family_id > 0 else e.iloc[0:0]
            n1 = int(((fam.t > ev.t) & (fam.t <= ev.t + pd.Timedelta(days=1))).sum())
            named.append(dict(label=LABEL, prior_id="P-SEQ-23", run=run, event_time=str(ev.t), M=round(ev.M, 2),
                              seg=ev.seg, family_id=ev.family_id, family_type=ev.family_type,
                              family_n=len(fam), members_1day_after=n1,
                              published="ML 5.5 followed by 37 aftershocks in one day (Kuna 2019)"))
        t1 = t("2012-09-14 11:53:00")
        g = e[(e.t - t1).abs() < pd.Timedelta(seconds=90)]
        if len(g):
            ev = g.sort_values("M", ascending=False).iloc[0]
            fam = e[e.family_id.eq(ev.family_id)] if ev.family_id > 0 else e.iloc[0:0]
            named.append(dict(label=LABEL, prior_id="P-SEQ-66", run=run, event_time=str(ev.t), M=round(ev.M, 2),
                              seg=ev.seg, family_id=ev.family_id, family_type=ev.family_type,
                              family_n=len(fam), members_1day_after=int(((fam.t > ev.t) & (
                                  fam.t <= ev.t + pd.Timedelta(days=1))).sum()),
                              published="Mw 4.4 at 11:53 with an aftershock sequence incl. Mw 4.0 (Chen & McGuire 2016)"))
        print(run, "done", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "tables/lit_checks_values.csv", index=False)
    pd.DataFrame(named).to_csv(OUT / "tables/named_sequences.csv", index=False)

    # ---- E4: ComCat listing near Axial in April-May 2015 (plausibility of the eruption-day magnitudes)
    a = pd.read_csv(ANSS)
    a["t"] = pd.to_datetime(a.time, utc=True, format="ISO8601")
    d = hav(a.latitude.values, a.longitude.values, 45.95, -130.00)
    k = (d <= 100) & (a.t >= t("2015-04-01")) & (a.t < t("2015-05-31"))
    a.loc[k, ["time", "latitude", "longitude", "mag", "magType", "net", "type"]].assign(
        dist_km=np.round(d[k], 1), label="public ComCat rows (no v4B value)").to_csv(
        OUT / "plausibility/axial_2015_comcat.csv", index=False)
    print("ANSS rows within 100 km of Axial, 2015-04-01..05-30:", int(k.sum()),
          "max mag", float(a.loc[k, "mag"].max()) if k.any() else None)


if __name__ == "__main__":
    main()
