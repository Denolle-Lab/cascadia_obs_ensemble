#!/usr/bin/env python3
"""D-B212 (1): the adopted plate-boundary v2 offsets (D-B116/D-B117) recomputed on v4B epicentres.

Rules: FINAL_DB212/plate_boundaries/DB212_1_RULES.md (written before any v4B offset). Epicentres and UTC days only;
depth is not read. The v2 method code (pbv2_common.py, pb_common.py, PB2002_steps.json) is extracted unchanged from
branch analysis/plate-boundaries-v2 with `git show` into a temporary folder and imported; nothing of that branch is
checked out.

Stages
  repro : v6.1 S0, generator default_rng(20261127) advanced through the MFZ bootstrap as pbv2_fit.main, then BL;
          BL picks and bootstrap compared with the v2 fit.pkl, BL offsets with offsets_summary.csv, the two BL
          step-overs with breaks_adopted.csv. Writes repro_check.csv. Exit 2 if any value disagrees.
  all   : repro, and only if it agrees: v4B (ingest table, is_earthquake_v4b; p80 of spatial_sigma_km and all) on MFZ,
          BL, GR with a paired day-block bootstrap (v6.1 S0 and v4B on the same day draws, seed 20261215; seed
          20261216 as a check). Writes offsets_v61_vs_v4B.csv, stepovers_v61_vs_v4B.csv, plate_axes_v4B.csv,
          picks_v4B.csv (per bin), maps/, run_meta.json.

v4B is McBrearty's unpublished GENIE catalog: outputs go to /wd1 only (dirs 700, files 600); no per-event table is
written. Python: LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib
/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python -I db212_plate_boundaries.py --stage repro|all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

WT = Path(__file__).resolve().parents[2]
BRANCH = "analysis/plate-boundaries-v2"
V2 = WT / "data/paper_plan/plate_boundaries_v2"
FITPKL = Path("/wd1/mdenolle_data/paper_plan/plate_boundaries_v2/work/fit.pkl")
V4B = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/ingest/v4B_events.parquet")
OUT = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/FINAL_DB212/plate_boundaries")
SEED_V2, SEED_PAIR, SEED_CHECK = 20261127, 20261215, 20261216
CODES = ("MFZ", "BL", "GR")
BIAS_KM = 2.0          # v4B epicentral bias / precision (D-B202: 2.3-2.7 km at Axial; about 2 km at Blanco)
SIG_ALT = 2.0          # km, alternative sigma_loc for the bend / step-over label
NAMES = {"MFZ": "Mendocino", "BL": "Blanco", "GR": "Gorda Ridge"}


def log(*a):
    print(*a, flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def import_method():
    commit = subprocess.run(["git", "-C", str(WT), "rev-parse", BRANCH], capture_output=True, text=True,
                            check=True).stdout.strip()
    tmp = Path(tempfile.mkdtemp(prefix="db212_"))
    for p in ("workflow/11_paper_plan/pb_common.py", "workflow/11_paper_plan/pbv2_common.py",
              "data/tectonics/PB2002_steps.json"):
        dst = tmp / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(subprocess.run(["git", "-C", str(WT), "show", f"{commit}:{p}"], capture_output=True,
                                       check=True).stdout)
    sys.path.insert(0, str(tmp / "workflow/11_paper_plan"))
    import pbv2_common as C  # noqa: E402
    return C, commit


C, METHOD_COMMIT = import_method()
NB = C.NBOOT


# ------------------------------------------------------------------ v2 pieces (pbv2_bias.py, pbv2_fit.py), unchanged logic
def ref_per_bin(sec, pk, rs, ru):
    e = sec.edges
    out = np.full(len(pk), np.nan)
    ib = np.searchsorted(e, rs, side="right") - 1
    for i in range(len(pk)):
        m = ib == i
        if m.any() and np.isfinite(pk[i]):
            out[i] = ru[m][np.argmin(np.abs(ru[m] - pk[i]))]
    return out


def window(sec, lon, lat):
    s, u = sec.su(lon, lat)
    m = (s >= 0) & (s < sec.length) & (u >= sec.uwin[0]) & (u <= sec.uwin[1])
    return m, s, u


def pick_set(sec, s, u, weights):
    """Picks, bootstrap picks (one row per weight vector), okb, keep, sig_boot (as pbv2_fit.fit_section)."""
    pk, n = C.bin_picks(sec, s, u)
    B = np.full((NB, len(pk)), np.nan)
    for b, w in enumerate(weights):
        B[b], _ = C.bin_picks(sec, s, u, w)
    okb = np.isfinite(B).mean(0) >= 0.5
    with np.errstate(all="ignore"):
        lo, hi = np.nanpercentile(np.where(okb, B, np.nan), [16, 84], axis=0)
    return dict(pk=pk, n=n, B=B, okb=okb, keep=np.isfinite(pk) & okb, sig_boot=(hi - lo) / 2, s=s)


def offset(sec, P, ps, pu, mask):
    """Median over used bins of pick minus PB2002 and its bootstrap medians (every third resample, as pbv2_bias)."""
    use = P["keep"] & mask
    d = np.where(use, P["pk"] - ref_per_bin(sec, P["pk"], ps, pu), np.nan)
    n = int(np.isfinite(d).sum())
    if n == 0:
        return np.nan, np.full(len(range(0, NB, 3)), np.nan), 0
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        bt = np.array([np.nanmedian(np.where(use, P["B"][b] - ref_per_bin(sec, P["B"][b], ps, pu), np.nan))
                       for b in range(0, NB, 3)])
    return float(np.median(d[np.isfinite(d)])), bt, n


def ci(bt):
    bt = np.asarray(bt, float)
    return (tuple(np.nanpercentile(bt, [2.5, 97.5])) if np.isfinite(bt).any() else (np.nan, np.nan))


def stepovers(sec, P, sig_loc, K=2):
    """Same method: K-break fit on the used picks, every resample refitted with K (pbv2_fit.fit_section)."""
    sc, keep, pk, sb, B = sec.centres, P["keep"], P["pk"], P["sig_boot"], P["B"]
    f = C.fit_segments(sc[keep], pk[keep], np.sqrt(sb[keep] ** 2 + sig_loc ** 2), K)
    if f is None:
        return None
    sgrid = np.arange(0, sec.length + 0.5, 1.0)
    _, geo = C.eval_fit(f, sgrid)
    BRK, OFF = np.full((NB, K), np.nan), np.full((NB, K), np.nan)
    for b in range(NB):
        kb = np.isfinite(B[b]) & keep
        fb = C.fit_segments(sc[kb], B[b][kb], np.sqrt(sb[kb] ** 2 + sig_loc ** 2), K) if kb.sum() >= 4 * (K + 1) else None
        if fb is None:
            continue
        _, gb = C.eval_fit(fb, sgrid)
        BRK[b], OFF[b] = [g["s1"] for g in gb[:-1]], C.step_offsets(gb)
    return dict(geo=geo, brk=[g["s1"] for g in geo[:-1]], off=C.step_offsets(geo), BRK=BRK, OFF=OFF,
                npk=int(keep.sum()))


def fixed_breaks(sec, P, sig_loc, bounds):
    """Lines fitted (same weighted least squares) to the used picks within the adopted v6.1 segment ranges; offset at
    each adopted break. Returns offsets (K,) and bootstrap offsets (NB, K); NaN where a part has < 4 picks."""
    sc, sb = sec.centres, P["sig_boot"]

    def one(u, kb):
        L = []
        for a, b in bounds:
            m = kb & (sc >= a) & (sc <= b)
            if m.sum() < C.MIN_PK_SEG:
                return [np.nan] * (len(bounds) - 1)
            L.append(C.wls_line(sc[m], u[m], np.sqrt(sb[m] ** 2 + sig_loc ** 2)))
        return [(l2[0] + l2[1] * (x - l2[2])) - (l1[0] + l1[1] * (x - l1[2]))
                for l1, l2, x in zip(L[:-1], L[1:], [b for _, b in bounds[:-1]])]
    off = one(P["pk"], P["keep"])
    OFF = np.array([one(P["B"][b], np.isfinite(P["B"][b]) & P["keep"]) for b in range(NB)])
    return off, OFF


def pct(a, q):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return np.percentile(a, q) if len(a) else np.full(len(q), np.nan)


def day_number(t):
    return ((t - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1D")).to_numpy()


def paired_weights(day_lists, rng):
    allday = np.unique(np.concatenate(day_lists))
    codes = [np.searchsorted(allday, d) for d in day_lists]
    nd = len(allday)
    W = [[] for _ in day_lists]
    for _ in range(NB):
        cnt = np.bincount(rng.integers(0, nd, nd), minlength=nd)
        for i, c in enumerate(codes):
            W[i].append(cnt[c].astype(float))
    return W


# ------------------------------------------------------------------ reproduction (v6.1, Blanco)
def reproduce(F, cat):
    ev = cat[cat.S0]
    rng = np.random.default_rng(SEED_V2)
    R = {}
    for code in ("MFZ", "BL"):
        sec = C.SECTIONS[code]
        m, s, u = window(sec, ev.lon.values, ev.lat.values)
        e = ev[m]
        P = pick_set(sec, s[m], u[m], C.day_weights(e.day, rng, NB))
        P.update(events=e, sig_loc=float(np.median(e.h_max)), sm=s[m], um=u[m])
        R[code] = P
    sec, P, ref = C.SECTIONS["BL"], R["BL"], F["res"]["BL"]
    rows = [dict(item="BL picks equal fit.pkl", ours=bool(np.array_equal(P["pk"], ref["pk"], equal_nan=True)),
                 v2=True),
            dict(item="BL bootstrap picks equal fit.pkl", ours=bool(np.array_equal(P["B"], ref["B"], equal_nan=True)),
                 v2=True)]
    pts, _, _ = C.pb2002_points()
    ps, pu = pb_su(sec, pts)
    summ = pd.read_csv(V2 / "offsets_summary.csv")
    off3 = pd.read_csv(V2 / "offsets.csv")
    sc = sec.centres
    for ln in [None] + list(ref["lines"]):
        span = "section" if ln is None else f"segment {ln['k']}"
        msk = np.ones(len(sc), bool) if ln is None else (sc >= ln["s0"]) & (sc <= ln["s1"])
        O, bt, n = offset(sec, P, ps, pu, msk)
        lo, hi = ci(bt)
        v = summ[(summ.section == "BL") & (summ.span == span)].iloc[0]
        # deviation (post hoc, RULES note): compare with offsets.csv (%.3f), the source of offsets_summary.csv (%.2f,
        # double-rounded); the summary value is kept beside
        w = off3[(off3.section == "BL") & (off3.span == span)].iloc[0]
        ok5 = n >= 5
        for nm, ours, theirs, sv in (("n_bins", n, w.n_bins, v.n_bins_S0),
                                     ("O", O if ok5 else np.nan, w.O_pb2002, v.seis_minus_pb2002_km),
                                     ("lo", lo if ok5 else np.nan, w.O_pb2002_lo, v.ci95_lo),
                                     ("hi", hi if ok5 else np.nan, w.O_pb2002_hi, v.ci95_hi)):
            rows.append(dict(item=f"BL {span} {nm}", ours=ours, v2=theirs, v2_summary=sv))
    so = stepovers(sec, P, P["sig_loc"])
    brk = pd.read_csv(V2 / "breaks_adopted.csv")
    for j, k in enumerate((1, 2)):
        v = brk[(brk.section == "BL") & (brk.break_k == k)].iloc[0]
        p = pct(so["OFF"][:, j], [2.5, 16, 84, 97.5])
        q = pct(so["BRK"][:, j], [2.5, 16, 84, 97.5])
        for nm, ours, theirs in (("s_break", so["brk"][j], v.s_break), ("offset", so["off"][j], v.offset_km),
                                 ("off_p2.5", p[0], v["off_p2.5"]), ("off_p16", p[1], v.off_p16),
                                 ("off_p84", p[2], v.off_p84), ("off_p97.5", p[3], v["off_p97.5"]),
                                 ("s_p2.5", q[0], v["s_p2.5"]), ("s_p97.5", q[3], v["s_p97.5"])):
            rows.append(dict(item=f"BL step-over {k} {nm}", ours=ours, v2=theirs))
    df = pd.DataFrame(rows)

    def agree(r):
        if isinstance(r.ours, (bool, np.bool_)):
            return bool(r.ours) == bool(r.v2)
        a, b = float(r.ours), float(r.v2)
        if not np.isfinite(a) or not np.isfinite(b):
            return np.isfinite(a) == np.isfinite(b)
        if r["item"].endswith("n_bins"):
            return a == b
        tol = 0.0005                                  # printed precision of offsets.csv and breaks_adopted.csv
        return abs(a - b) <= tol + 1e-9
    df["agree"] = df.apply(agree, axis=1)
    R["BL"]["stepovers"] = so
    return df, R, (pts, ps, pu)


def pb_su(sec, pts):
    xy = pts[sec.pb_class]
    s, u = sec.su(xy[:, 0], xy[:, 1])
    m = (s >= -5) & (s <= sec.length + 5) & (u >= sec.uwin[0] - 15) & (u <= sec.uwin[1] + 15)
    return s[m], u[m]


# ------------------------------------------------------------------ v4B
def load_v4b():
    d = pd.read_parquet(V4B, columns=["event_id", "time", "lat", "lon", "spatial_sigma_km", "is_earthquake_v4b"])
    d["t"] = pd.to_datetime(d.time, utc=True, format="ISO8601")
    d["dayn"] = day_number(d.t)
    p80 = float(d.spatial_sigma_km.quantile(0.8))
    eq = d.is_earthquake_v4b.astype(bool)
    d["sel_p80"] = eq & (d.spatial_sigma_km <= p80)
    d["sel_all"] = eq
    return d, p80


def against(lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    if lo > BIAS_KM or hi < -BIAS_KM:
        return f"larger than {BIAS_KM:.0f} km"
    if lo >= -BIAS_KM and hi <= BIAS_KM:
        return f"within {BIAS_KM:.0f} km"
    return f"interval spans {BIAS_KM:.0f} km"


def lines_lonlat(sec, geo, label, sel, kind, rows, s_clip=True):
    for k, g in enumerate(geo):
        s0, s1 = (max(g["s0"], 0.0), min(g["s1"], sec.length)) if s_clip else (g["s0"], g["s1"])
        ss = np.linspace(s0, s1, max(2, int(abs(s1 - s0)) + 1))
        lo, la = sec.lonlat(ss, C.line_u(g, ss))
        for x, y in zip(np.atleast_1d(lo), np.atleast_1d(la)):
            rows.append(dict(lon=round(float(x), 5), lat=round(float(y), 5), kind=kind, section=f"{sec.code}{k}",
                             selection=sel, source=label, s0_km=round(float(s0), 2), s1_km=round(float(s1), 2)))


def run_all(F, cat, R, pbs):
    pts, _, _ = pbs
    d, p80 = load_v4b()
    log(f"v4B rows {len(d):,}; earthquakes {int(d.sel_all.sum()):,}; p80 spatial_sigma_km {p80:.4f}; "
        f"selected {int(d.sel_p80.sum()):,}")
    ev61 = cat[cat.S0].copy()
    ev61["dayn"] = day_number(ev61.t)
    summ = pd.read_csv(V2 / "offsets_summary.csv")
    brk = pd.read_csv(V2 / "breaks_adopted.csv")
    rng = {SEED_PAIR: np.random.default_rng(SEED_PAIR), SEED_CHECK: np.random.default_rng(SEED_CHECK)}
    off_rows, so_rows, ax_rows, pk_rows, sect = [], [], [], [], {}
    for code in CODES:
        sec = C.SECTIONS[code]
        sc = sec.centres
        ps, pu = pb_su(sec, pts)
        lines61 = F["res"][code]["lines"]
        sets = {}
        m, s, u = window(sec, ev61.lon.values, ev61.lat.values)
        sets["v6.1"] = dict(s=s[m], u=u[m], day=ev61.dayn.values[m], sig=ev61.h_max.values[m])
        for sel in ("p80", "all"):
            dd = d[d[f"sel_{sel}"]]
            m, s, u = window(sec, dd.lon.values, dd.lat.values)
            sets[sel] = dict(s=s[m], u=u[m], day=dd.dayn.values[m], sig=dd.spatial_sigma_km.values[m],
                             lon=dd.lon.values[m], lat=dd.lat.values[m])
        names = list(sets)
        PS = {}
        for seed in (SEED_PAIR, SEED_CHECK):
            W = paired_weights([sets[k]["day"] for k in names], rng[seed])
            PS[seed] = {k: pick_set(sec, sets[k]["s"], sets[k]["u"], W[i]) for i, k in enumerate(names)}
        P = PS[SEED_PAIR]
        for k in names:
            P[k]["sig_loc"] = float(np.median(sets[k]["sig"])) if len(sets[k]["sig"]) else 1.0
            npk = int(P[k]["keep"].sum())
            P[k]["mode"] = "seismicity" if (npk >= C.MIN_PICKS and npk * C.BIN / sec.length >= 0.5) else "bathymetry"
            P[k]["cover"] = npk * C.BIN / sec.length
        spans = [("section", np.ones(len(sc), bool), (0.0, sec.length))] + \
                [(f"segment {ln['k']}", (sc >= ln["s0"]) & (sc <= ln["s1"]), (ln["s0"], ln["s1"])) for ln in lines61]
        for span, msk, (a, b) in spans:
            v = summ[(summ.section == code) & (summ.span == span)]
            v = v.iloc[0] if len(v) else None
            O61, bt61, n61 = offset(sec, P["v6.1"], ps, pu, msk)
            O61c, bt61c, _ = offset(sec, PS[SEED_CHECK]["v6.1"], ps, pu, msk)
            for sel in ("p80", "all"):
                O4, bt4, n4 = offset(sec, P[sel], ps, pu, msk)
                O4c, bt4c, _ = offset(sec, PS[SEED_CHECK][sel], ps, pu, msk)
                ok4, ok61 = n4 >= 5, n61 >= 5
                lo4, hi4 = ci(bt4) if ok4 else (np.nan, np.nan)
                dlo, dhi = ci(bt4 - bt61) if (ok4 and ok61) else (np.nan, np.nan)
                dloc, dhic = ci(bt4c - bt61c) if (ok4 and ok61) else (np.nan, np.nan)
                lo4c, hi4c = ci(bt4c) if ok4 else (np.nan, np.nan)
                v61O = float(v.seis_minus_pb2002_km) if v is not None else np.nan
                diff = (O4 - v61O) if (ok4 and np.isfinite(v61O)) else np.nan
                # per-bin shift over bins used in both catalogs
                cm = msk & P[sel]["keep"] & P["v6.1"]["keep"]
                if cm.sum():
                    sh = float(np.median(P[sel]["pk"][cm] - P["v6.1"]["pk"][cm]))
                    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
                        __import__("warnings").simplefilter("ignore")
                        bsh = np.array([np.nanmedian(P[sel]["B"][bb][cm] - P["v6.1"]["B"][bb][cm])
                                        for bb in range(0, NB, 3)])
                    shlo, shhi = ci(bsh)
                else:
                    sh = shlo = shhi = np.nan
                ns = lambda k: int(((sets[k]["s"] >= a) & (sets[k]["s"] <= b)).sum())  # noqa: E731
                off_rows.append(dict(
                    section=code, name=sec.name, span=span, selection=f"v4B {sel}",
                    v61_n_events=ns("v6.1"), v61_n_bins=int(v.n_bins_S0) if v is not None else np.nan,
                    v61_O_km=v61O, v61_lo=v.ci95_lo if v is not None else np.nan,
                    v61_hi=v.ci95_hi if v is not None else np.nan,
                    v4B_n_events=ns(sel), v4B_n_bins=n4, v4B_O_km=O4 if ok4 else np.nan, v4B_lo=lo4, v4B_hi=hi4,
                    diff_km=diff, diff_lo=dlo, diff_hi=dhi, diff_against_bias=against(dlo, dhi),
                    n_common_bins=int(cm.sum()), shift_common_km=sh, shift_lo=shlo, shift_hi=shhi,
                    shift_against_bias=against(shlo, shhi),
                    v61_paired_O_km=O61 if ok61 else np.nan, v61_paired_lo=ci(bt61)[0] if ok61 else np.nan,
                    v61_paired_hi=ci(bt61)[1] if ok61 else np.nan,
                    seedcheck_max_abs_bound_change_km=float(np.nanmax(np.abs(np.array(
                        [lo4c - lo4, hi4c - hi4, dloc - dlo, dhic - dhi], float)))) if ok4 and ok61 else np.nan))
        # picks per bin (aggregate)
        for k in names:
            lo_, la_ = sec.lonlat(sc, np.nan_to_num(P[k]["pk"]))
            for i in range(len(sc)):
                pk_rows.append(dict(section=code, s_km=sc[i], catalog=("v6.1 S0" if k == "v6.1" else f"v4B {k}"),
                                    n_events=P[k]["n"][i], pick_u_km=P[k]["pk"][i], sig_boot_km=P[k]["sig_boot"][i],
                                    used=bool(P[k]["keep"][i]),
                                    lon=float(lo_[i]) if np.isfinite(P[k]["pk"][i]) else np.nan,
                                    lat=float(la_[i]) if np.isfinite(P[k]["pk"][i]) else np.nan))
        # axes and step-overs
        geos, geos2 = {}, {}
        for k in names:
            pk_, keep, sb = P[k]["pk"], P[k]["keep"], P[k]["sig_boot"]
            ss, uu, sg = sc[keep], pk_[keep], np.sqrt(sb[keep] ** 2 + P[k]["sig_loc"] ** 2)
            fbest, tab = C.bic_select(ss, uu, sg, sec.length) if len(ss) else (None, pd.DataFrame())
            P[k]["K_bic"] = int(fbest["K"]) if fbest else -1
            if code == "BL":
                so = stepovers(sec, P[k], P[k]["sig_loc"])
                P[k]["stepovers"] = so
                geo = list(so["geo"]) if so else []
                if geo and geo[0]["s0"] > 30.0 and k != "v6.1":          # A2 with v4B all picks
                    pa = P["all"]
                    mm = pa["keep"] & (sc <= geo[0]["s0"])
                    if mm.sum() >= 4:
                        a_, b_, sm_, _, _ = C.wls_line(sc[mm], pa["pk"][mm])
                        geo.insert(0, dict(s0=0.0, s1=geo[0]["s0"], a=a_, b=b_, sm=sm_, a2=True))
            elif P[k]["mode"] == "seismicity" and fbest is not None:
                geo = C.seg_geometry(fbest)
            else:
                geo = []
            geos[k] = geo
            # post hoc (RULES deviation 2): BIC axis with sigma_loc = 2 km; drawn dashed, not used by any offset
            f2, _ = C.bic_select(ss, uu, np.sqrt(sb[keep] ** 2 + SIG_ALT ** 2), sec.length) if len(ss) else (None, None)
            P[k]["K_bic_sig2km"] = int(f2["K"]) if f2 else -1
            geos2[k] = C.seg_geometry(f2) if (f2 is not None and k != "v6.1" and P[k]["mode"] == "seismicity") else []
            if k != "v6.1" and geos2[k]:
                lines_lonlat(sec, geos2[k], f"v4B {k} seismicity axis, sigma_loc 2 km, post hoc (BIC K={P[k]['K_bic_sig2km']})",
                             f"v4B {k} sig2km post hoc", "OTF" if sec.kind == "transform" else "OSR", ax_rows)
            if k != "v6.1":
                lines_lonlat(sec, geo, f"v4B {k} seismicity axis (K={len(geo) - 1 if geo else 'none'}, "
                             f"BIC K={P[k]['K_bic']}, mode {P[k]['mode']})", f"v4B {k}",
                             "OTF" if sec.kind == "transform" else "OSR", ax_rows)
        if code == "BL":
            bounds = [(ln["s0"], ln["s1"]) for ln in lines61[1:]]
            fb = {k: fixed_breaks(sec, P[k], P[k]["sig_loc"], bounds) for k in names}
            so61 = R["BL"]["stepovers"]
            for j, kk in enumerate((1, 2)):
                v = brk[(brk.section == "BL") & (brk.break_k == kk)].iloc[0]
                base = dict(step_over=kk)
                so_rows.append(dict(base, catalog="v6.1 adopted (breaks_adopted.csv)", reading="method",
                                    s_break=v.s_break, s_p2_5=v["s_p2.5"], s_p97_5=v["s_p97.5"], offset_km=v.offset_km,
                                    off_p2_5=v["off_p2.5"], off_p16=v.off_p16, off_p84=v.off_p84,
                                    off_p97_5=v["off_p97.5"], kind=v.kind))
                p, q = pct(so61["OFF"][:, j], [2.5, 16, 84, 97.5]), pct(so61["BRK"][:, j], [2.5, 97.5])
                so_rows.append(dict(base, catalog="v6.1 S0 (this code, v2 bootstrap)", reading="method",
                                    s_break=so61["brk"][j], s_p2_5=q[0], s_p97_5=q[1], offset_km=so61["off"][j],
                                    off_p2_5=p[0], off_p16=p[1], off_p84=p[2], off_p97_5=p[3],
                                    sig_loc_km=R["BL"]["sig_loc"], n_picks=so61["npk"]))
                for k in names:
                    so = P[k]["stepovers"]
                    lab = "v6.1 S0 (paired bootstrap)" if k == "v6.1" else f"v4B {k}"
                    sl = P[k]["sig_loc"]
                    if so is not None:
                        p, q = pct(so["OFF"][:, j], [2.5, 16, 84, 97.5]), pct(so["BRK"][:, j], [2.5, 97.5])
                        o = so["off"][j]
                        row = dict(base, catalog=lab, reading="method", s_break=so["brk"][j], s_p2_5=q[0],
                                   s_p97_5=q[1], offset_km=o, off_p2_5=p[0], off_p16=p[1], off_p84=p[2],
                                   off_p97_5=p[3], sig_loc_km=sl, n_picks=so["npk"], K_bic=P[k]["K_bic"],
                                   kind="step-over" if abs(o) >= 2 * sl else "bend",
                                   kind_sig2km="step-over" if abs(o) >= 2 * SIG_ALT else "bend")
                        if k != "v6.1":
                            dlo, dhi = pct(so["OFF"][:, j] - P["v6.1"]["stepovers"]["OFF"][:, j], [2.5, 97.5])
                            row.update(diff_vs_v61_km=o - so61["off"][j], diff_lo=dlo, diff_hi=dhi,
                                       diff_against_bias=against(dlo, dhi))
                        so_rows.append(row)
                    o, OFF = fb[k]
                    p = pct(OFF[:, j], [2.5, 16, 84, 97.5])
                    row = dict(base, catalog=lab, reading="at the v6.1 breaks", s_break=bounds[j][1], offset_km=o[j],
                               off_p2_5=p[0], off_p16=p[1], off_p84=p[2], off_p97_5=p[3], sig_loc_km=sl,
                               n_picks=int(P[k]["keep"][(sc >= bounds[0][0])].sum()),
                               kind="step-over" if abs(o[j]) >= 2 * sl else "bend",
                               kind_sig2km="step-over" if abs(o[j]) >= 2 * SIG_ALT else "bend")
                    if k != "v6.1":
                        dlo, dhi = pct(OFF[:, j] - fb["v6.1"][1][:, j], [2.5, 97.5])
                        row.update(diff_vs_v61_km=o[j] - fb["v6.1"][0][j], diff_lo=dlo, diff_hi=dhi,
                                   diff_against_bias=against(dlo, dhi))
                    so_rows.append(row)
        sect[code] = dict(sec=sec, P=P, sets=sets, geos=geos, geos2=geos2, ps=ps, pu=pu)
        log(f"{code}: BIC K (sigma_loc rule / 2 km post hoc): " + ", ".join(
            f"{k} {P[k]['K_bic']}/{P[k]['K_bic_sig2km']}" for k in names))
        log(f"{code}: v6.1 S0 {len(sets['v6.1']['s']):,}, v4B p80 {len(sets['p80']['s']):,}, v4B all "
            f"{len(sets['all']['s']):,} events in window; used bins v6.1 {int(P['v6.1']['keep'].sum())}, "
            f"p80 {int(P['p80']['keep'].sum())}, all {int(P['all']['keep'].sum())}; modes "
            f"{P['p80']['mode']}/{P['all']['mode']}; sig_loc p80 {P['p80']['sig_loc']:.2f} km")
    off = pd.DataFrame(off_rows)
    sov = pd.DataFrame(so_rows)
    off.to_csv(OUT / "offsets_v61_vs_v4B.csv", index=False, float_format="%.2f")
    sov.to_csv(OUT / "stepovers_v61_vs_v4B.csv", index=False, float_format="%.2f")
    pd.DataFrame(ax_rows).to_csv(OUT / "plate_axes_v4B.csv", index=False)
    pd.DataFrame(pk_rows).to_csv(OUT / "picks_v4B.csv", index=False, float_format="%.3f")
    maps(sect, pts)
    return off, sov, p80, d


# ------------------------------------------------------------------ maps
def maps(sect, pts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "legend.fontsize": 14,
                         "xtick.labelsize": 14, "ytick.labelsize": 14})
    lon, lat, z = C.topo_grid()
    adopted = pd.read_csv(V2 / "plate_axes_v2_adopted.csv")
    (OUT / "maps").mkdir(exist_ok=True)
    for code, S in sect.items():
        sec, P, sets = S["sec"], S["P"], S["sets"]
        cs = np.array([sec.lonlat(x, y) for x in (0, sec.length) for y in sec.uwin])
        a, b = cs[:, 0].min() - 0.1, cs[:, 0].max() + 0.1
        c, dd = cs[:, 1].min() - 0.1, cs[:, 1].max() + 0.1
        tall = code == "GR"
        fig = plt.figure(figsize=(13, 12) if tall else (13, 11.5))
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.5]) if tall else fig.add_gridspec(2, 1, height_ratios=[1.25, 1])
        ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        i = (lon >= a) & (lon <= b)
        j = (lat >= c) & (lat <= dd)
        zz = z[np.ix_(j, i)]
        ls = LightSource(azdeg=315, altdeg=45)
        ax.imshow(ls.shade(zz, cmap=plt.cm.gray, vert_exag=0.02, blend_mode="soft", vmin=-4500, vmax=500),
                  extent=(lon[i][0], lon[i][-1], lat[j][0], lat[j][-1]), origin="lower", aspect="auto")
        e = sets["p80"]
        ax.plot(e["lon"], e["lat"], ".", ms=1.5, color="k", alpha=0.35, rasterized=True, label="v4B events (p80)")
        xy = pts[sec.pb_class]
        mm = (xy[:, 0] > a) & (xy[:, 0] < b) & (xy[:, 1] > c) & (xy[:, 1] < dd)
        ax.plot(xy[mm, 0], xy[mm, 1], ".", ms=3, color="#d62728", label="PB2002")
        first = True
        for nm, g in adopted[adopted.section.str.startswith(code) & adopted.kind.isin(["OTF", "OSR"])].groupby(
                "section", sort=False):
            ax.plot(g.lon, g.lat, "-", lw=3, color="#1f77b4", label="v6.1 axis (adopted v2)" if first else None)
            first = False
        first = True
        for g in S["geos"]["p80"]:
            ss = np.linspace(max(g["s0"], 0), min(g["s1"], sec.length), 50)
            lo_, la_ = sec.lonlat(ss, C.line_u(g, ss))
            ax.plot(lo_, la_, "-", lw=3, color="#ff7f0e", label="v4B axis (p80)" if first else None)
            first = False
        first = True
        for g in S["geos2"]["p80"]:
            ss = np.linspace(max(g["s0"], 0), min(g["s1"], sec.length), 50)
            lo_, la_ = sec.lonlat(ss, C.line_u(g, ss))
            ax.plot(lo_, la_, "--", lw=2.5, color="#9467bd", label="v4B axis, 2 km (post hoc)" if first else None)
            first = False
        k4 = P["p80"]["keep"]
        lo_, la_ = sec.lonlat(sec.centres[k4], P["p80"]["pk"][k4])
        ax.plot(lo_, la_, "o", ms=6, mfc="none", mec="#ff7f0e", mew=1.5, label="v4B picks (p80)")
        ax.set_xlim(a, b)
        ax.set_ylim(c, dd)
        ax.set_aspect(1 / np.cos(np.radians((c + dd) / 2)))
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_title(f"{NAMES[code]}: map")
        ax.legend(loc="lower left" if not tall else "lower right", framealpha=0.85, markerscale=2)
        # along-strike panel
        sc = sec.centres
        ax2.plot(S["ps"], S["pu"], ".", ms=3, color="#d62728", label="PB2002")
        k6 = P["v6.1"]["keep"]
        ax2.plot(sc[k6], P["v6.1"]["pk"][k6], "s", ms=6, color="#1f77b4", label="v6.1 picks")
        ax2.errorbar(sc[k4], P["p80"]["pk"][k4], yerr=P["p80"]["sig_boot"][k4], fmt="o", ms=6, mfc="none",
                     color="#ff7f0e", mew=1.5, label="v4B picks (p80)")
        ka = P["all"]["keep"]
        ax2.plot(sc[ka], P["all"]["pk"][ka], "x", ms=6, color="0.4", label="v4B picks (all)")
        ad = adopted[adopted.section.str.startswith(code) & adopted.kind.isin(["OTF", "OSR"])]
        for _, g in ad.groupby("section", sort=False):
            s_, u_ = sec.su(g.lon.values, g.lat.values)
            ax2.plot(s_, u_, "-", lw=2.5, color="#1f77b4")
        for g in S["geos"]["p80"]:
            ss = np.linspace(max(g["s0"], 0), min(g["s1"], sec.length), 50)
            ax2.plot(ss, C.line_u(g, ss), "-", lw=2.5, color="#ff7f0e")
        for g in S["geos2"]["p80"]:
            ss = np.linspace(max(g["s0"], 0), min(g["s1"], sec.length), 50)
            ax2.plot(ss, C.line_u(g, ss), "--", lw=2.2, color="#9467bd")
        ax2.set_xlim(0, sec.length)
        ax2.set_ylim(*sec.uwin)
        ax2.set_xlabel("km along strike")
        ax2.set_ylabel(f"km across (+ {C.SIGN[sec.kind]})")
        ax2.set_title(f"{NAMES[code]}: along strike")
        ax2.legend(loc="best", framealpha=0.85, ncol=2 if not tall else 1)
        ax2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "maps" / f"map_{code}.png", dpi=110)
        plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("repro", "all"), required=True)
    a = ap.parse_args()
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(FITPKL, "rb") as fh:
        F = pickle.load(fh)
    cat = C.load_v61()
    rep, R, pbs = reproduce(F, cat)
    rep.to_csv(OUT / "repro_check.csv", index=False)
    pd.set_option("display.width", 200)
    log(rep.to_string(index=False))
    n_dis = int((~rep.agree).sum())
    log(f"reproduction: {len(rep) - n_dis} of {len(rep)} values agree")
    meta = dict(decision="D-B212 (1)", plan="EL-332", stage=a.stage, method_branch=BRANCH, method_commit=METHOD_COMMIT,
                code_commit=subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True,
                                           text=True).stdout.strip(),
                inputs={str(p): md5(p) for p in (V4B, FITPKL, C.CAT, V2 / "offsets_summary.csv",
                                                  V2 / "breaks_adopted.csv", V2 / "plate_axes_v2_adopted.csv")},
                seeds=dict(v2=SEED_V2, paired=SEED_PAIR, check=SEED_CHECK), nboot=NB,
                repro_agree=f"{len(rep) - n_dis} of {len(rep)}")
    if n_dis:
        log("reproduction disagrees: v4B not run (rules: stop and trace)")
        (OUT / "run_meta.json").write_text(json.dumps(meta, indent=1))
        sys.exit(2)
    if a.stage == "all":
        off, sov, p80, d = run_all(F, cat, R, pbs)
        meta.update(p80_spatial_sigma_km=p80, n_v4b_rows=int(len(d)), n_v4b_earthquakes=int(d.sel_all.sum()),
                    n_v4b_p80=int(d.sel_p80.sum()))
        log(off.to_string(index=False))
        log(sov.to_string(index=False))
    meta["wall_s"] = round(time.time() - t0, 1)
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=1))
    log(f"done in {meta['wall_s']} s")


if __name__ == "__main__":
    main()
