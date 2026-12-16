#!/usr/bin/env python3
"""D-B213 (4): offset of the Mendocino transform (MFZ) from PB2002 in independent published catalogs (plan EL-343).

Same 5 km bins and method as D-B212 (1) (db212_plate_boundaries.py at cc360e5d, imported here unchanged). That script
imports the v2 method code (pbv2_common.py) unchanged from analysis/plate-boundaries-v2 (ece2a586) by `git show`;
pbv2_bias.py (the v2 external-catalog loaders and the event matcher) is imported from the same commit the same way.
Nothing of the method is reimplemented.

Stages
  repro : (a) the D-B116 MFZ independent-catalog rows of bias_tests.csv recomputed with the v2 code (events in window,
          own picks, own offset from PB2002, own minus v6.1, matched-event shift median); (b) the D-B212 (1) MFZ v4B p80
          and v6.1 S0 offsets and the common-bin shift from the same paired draws (fresh generator, seed 20261215).
  all   : repro, then per catalog (ComCat/ANSS 2010-16, NCAeqDD v201112.1, Niksejel & Zhang 2026, Liu et al. 2026
          2016 and 2024 sequences, Gong 2025): picks in the MFZ frame; offset from PB2002 for the section and the
          v6.1 segments 0 and 1 (median over used bins; 95 % interval from 300 whole-day block resamples, every third
          used, as D-B212); shared-bin shift against v4B p80 and v6.1 S0 with paired day draws (one fresh generator per
          catalog, seed 20261215; check seed 20261216); the same restricted to the time span common to the catalog,
          v4B and v6.1; matched-event across-strike shifts (v2 matcher: |dt| <= 3 s, <= 50 km), including v4B against
          v6.1 on the same events; across-strike width (16th-84th percentile of events within 10 km of the pick, per
          used bin); across-strike profiles relative to PB2002; one figure; a sanity re-derivation of one catalog's
          offset from the written picks table.
Epicentres and UTC days only; depth is not read (D-B211). Intervals only, no p-values (D-B187). Outputs on /wd1 only
(dir 700, files 600).

Usage: python -I db213_mfz_offset.py --stage {repro,all}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import db212_plate_boundaries as D  # noqa: E402  (imports pbv2_common unchanged from ece2a586)

C = D.C
WT = D.WT
RUN = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
OUT = RUN / "FINAL_DB213/mfz_offset"
EXTDIR = OUT / "external"
FIG = RUN / "figs_DB213/F4_mfz_offsets.png"
DDFILE = EXTDIR / "NCAeqDD.v201112.1.gz"
GEBCO = Path("/wd1/mdenolle_data/external_geo/derived/gebco_subset/gebco_2026_cascadia.bil")  # GEBCO 2026 subset
PROV = Path("/wd1/mdenolle_data/external_geo/PROVENANCE.csv")
BIAS_TESTS = D.V2 / "bias_tests.csv"
SEED, SEED_CHECK = 20261215, 20261216
NB = D.NB
CODE = "MFZ"
POOL = (-128.2, -124.2, 39.6, 41.2)  # matching pool: the window plus the 50 km matcher radius
UGRID = np.arange(-15.0, 25.0 + 1e-9, C.DU)

CATS = [  # name, network, source
    ("ComCat/ANSS", "land (NCSN network locations)", "ANSS ComCat, 10.5066/F7MS3QZH; file anss_2010-16.csv (v2 input)"),
    ("NCAeqDD v201112.1", "land (NCSN), cross-correlation double-difference",
     "Waldhauser & Schaff 2008, 10.1029/2007JB005479; https://www.ldeo.columbia.edu/~felixw/NCAeqDD/NCAeqDD.v201112.1"),
    ("Niksejel 2026", "OBS + land (v2 OBS list)", None),
    ("Liu 2026 (2024 seq.)", "not in the v2 OBS list", None),
    ("Liu 2026 (2016 seq.)", "not in the v2 OBS list", None),
    ("Gong 2025 (land, MTJ)", "land", None),
]
PROV_KEY = {"Niksejel 2026": "pbv2_niksejel2026_offcasc", "Liu 2026 (2024 seq.)": "pbv2_liu2026_mendocino_otf",
            "Liu 2026 (2016 seq.)": "pbv2_liu2026_mendocino_otf", "Gong 2025 (land, MTJ)": "pbv2_gong2025_mtj"}
COL = {"v4B p80": "#e66101", "v6.1 S0": "#1f77b4", "ComCat/ANSS": "#2ca02c", "NCAeqDD v201112.1": "#d62728",
       "Niksejel 2026": "#9467bd", "Liu 2026 (2024 seq.)": "#8c564b", "Liu 2026 (2016 seq.)": "#e377c2",
       "Gong 2025 (land, MTJ)": "#7f7f7f"}
MRK = {"v4B p80": "o", "v6.1 S0": "s", "ComCat/ANSS": "^", "NCAeqDD v201112.1": "D", "Niksejel 2026": "v",
       "Liu 2026 (2024 seq.)": "P", "Liu 2026 (2016 seq.)": "X", "Gong 2025 (land, MTJ)": "*"}
SHORT = {"v4B p80": "v4B p80", "v6.1 S0": "v6.1 S0", "ComCat/ANSS": "ComCat", "NCAeqDD v201112.1": "NCAeqDD (DD)",
         "Niksejel 2026": "Niksejel 2026", "Liu 2026 (2024 seq.)": "Liu 2026, 2024", "Liu 2026 (2016 seq.)": "Liu 2026, 2016",
         "Gong 2025 (land, MTJ)": "Gong 2025"}


def log(*a):
    print(*a, flush=True)


def import_bias():
    d = Path(C.__file__).parent
    src = subprocess.run(["git", "-C", str(WT), "show", f"{D.METHOD_COMMIT}:workflow/11_paper_plan/pbv2_bias.py"],
                         capture_output=True, check=True).stdout
    (d / "pbv2_bias.py").write_bytes(src)
    import pbv2_bias as VB  # noqa: E402
    return VB


VB = import_bias()


def ns(t):
    t = pd.Series(pd.to_datetime(t, utc=True))
    try:
        return t.dt.as_unit("ns")
    except AttributeError:
        return t


def load_dd():
    d = pd.read_csv(DDFILE, sep=r"\s+", skiprows=79, header=None, compression="gzip",
                    names=["yr", "mo", "dy", "hr", "mi", "sec", "lat", "lon", "dep", "eh1", "eh2", "az", "ez", "mag",
                           "id"], usecols=["yr", "mo", "dy", "hr", "mi", "sec", "lat", "lon", "eh1", "id"])
    d = d[(d.lon >= POOL[0]) & (d.lon <= POOL[1]) & (d.lat >= POOL[2]) & (d.lat <= POOL[3])]
    t = pd.to_datetime(dict(year=d.yr, month=d.mo, day=d.dy, hour=d.hr, minute=d.mi), utc=True) + \
        pd.to_timedelta(d.sec, unit="s")
    return pd.DataFrame(dict(t=t.values, lat=d.lat.values, lon=d.lon.values))


def as_set(sec, t, lon, lat):
    t = ns(t).reset_index(drop=True)
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    m, s, u = D.window(sec, lon, lat)
    tt = t[m].reset_index(drop=True)
    return dict(t=tt, day=D.day_number(tt), s=s[m], u=u[m], lon=lon[m], lat=lat[m])


def restrict(x, t0, t1):
    m = ((x["t"] >= t0) & (x["t"] <= t1)).to_numpy()
    return dict(t=x["t"][m].reset_index(drop=True), day=x["day"][m], s=x["s"][m], u=x["u"][m], lon=x["lon"][m],
                lat=x["lat"][m])


def pool(t, lon, lat):
    df = pd.DataFrame(dict(t=ns(t).values, lat=np.asarray(lat, float), lon=np.asarray(lon, float)))
    m = (df.lon >= POOL[0]) & (df.lon <= POOL[1]) & (df.lat >= POOL[2]) & (df.lat <= POOL[3])
    df = df[m].reset_index(drop=True)
    df["t"] = ns(df.t)
    return df


def picks(sec, sets, seed):
    W = D.paired_weights([x["day"] for x in sets], np.random.default_rng(seed))
    return [D.pick_set(sec, x["s"], x["u"], W[i]) for i, x in enumerate(sets)]


def shift(sec, Pa, Pb, msk):
    cm = msk & Pa["keep"] & Pb["keep"]
    if cm.sum() == 0:
        return np.nan, np.nan, np.nan, 0
    sh = float(np.median(Pa["pk"][cm] - Pb["pk"][cm]))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = np.array([np.nanmedian(Pa["B"][k][cm] - Pb["B"][k][cm]) for k in range(0, NB, 3)])
    lo, hi = D.ci(b)
    return sh, lo, hi, int(cm.sum())


def matched(sec, a, pl, seed, segs):
    """Across-strike shift a minus pool for events matched by the v2 matcher; day-block bootstrap, per span."""
    out = {}
    if len(a["s"]) == 0 or len(pl) == 0:
        return {f"{k}_n": 0 for k in segs}
    ours = pd.DataFrame(dict(t=a["t"].values, lat=a["lat"], lon=a["lon"]))
    ours["t"] = ns(ours.t)
    k = VB.match(ours, pl)
    ok = k >= 0
    _, ub = sec.su(pl.lon.values[k[ok]], pl.lat.values[k[ok]])
    du = a["u"][ok] - ub
    s = a["s"][ok]
    codes, uniq = pd.factorize(a["day"][ok])
    rng = np.random.default_rng(seed)
    W = [np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes] for _ in range(NB)] \
        if len(uniq) else []
    for name, (s0, s1) in segs.items():
        m = (s >= s0) & (s <= s1)
        out[f"{name}_n"] = int(m.sum())
        if m.sum() >= 10:
            bt = [np.median(np.repeat(du[m], w[m])) if w[m].sum() else np.nan for w in W]
            lo, hi = np.nanpercentile(bt, [2.5, 97.5])
            out.update({f"{name}_du": float(np.median(du[m])), f"{name}_lo": float(lo), f"{name}_hi": float(hi)})
    return out


def width(sec, x, P, msk):
    ib = np.searchsorted(sec.edges, x["s"], side="right") - 1
    w = []
    for i in np.where(P["keep"] & msk)[0]:
        m = (ib == i) & (np.abs(x["u"] - P["pk"][i]) <= 10.0)
        if m.sum() >= C.MIN_EV:
            q = np.percentile(x["u"][m], [16, 84])
            w.append((q[1] - q[0]) / 2)
    return (float(np.median(w)), float(np.percentile(w, 25)), float(np.percentile(w, 75)), len(w)) if w else \
        (np.nan, np.nan, np.nan, 0)


def pb_bin_u(sec, ps, pu):
    e = sec.edges
    ib = np.searchsorted(e, ps, side="right") - 1
    return np.array([np.median(pu[ib == i]) if (ib == i).any() else np.nan for i in range(len(e) - 1)])


def profile(sec, x, pbu, s0, s1):
    ib = np.searchsorted(sec.edges, x["s"], side="right") - 1
    m = (x["s"] >= s0) & (x["s"] <= s1) & (ib >= 0) & (ib < len(pbu))
    rel = x["u"][m] - pbu[ib[m]]
    rel = rel[np.isfinite(rel)]
    h = np.zeros(len(UGRID))
    iu = np.round((rel - UGRID[0]) / C.DU).astype(int)
    ok = (iu >= 0) & (iu < len(UGRID))
    np.add.at(h, iu[ok], 1.0)
    from scipy.ndimage import convolve1d
    d = convolve1d(h, C.KER, mode="constant")
    pk = [UGRID[i] for i in range(1, len(d) - 1) if d[i] >= d[i - 1] and d[i] > d[i + 1] and d[i] >= 0.3 * d.max()] \
        if d.max() > 0 else []
    return d, int(ok.sum()), pk


def md5(p):
    return D.md5(p)


def prov_doi(key):
    p = pd.read_csv(PROV)
    r = p[p.dataset == key]
    return f"{r.doi.iloc[0]}; {r.url.iloc[0]}" if len(r) else ""


# ------------------------------------------------------------------ repro
def reproduce(F, cat, ext, pts):
    sec = C.SECTIONS[CODE]
    r = F["res"][CODE]
    ev = cat.set_index("ID", drop=False).loc[r["ids"]]
    pk, ps_, pu_ = r["pk"], r["ps"], r["pu"]
    bt = pd.read_csv(BIAS_TESTS)
    bt = bt[(bt.section == CODE) & (bt.test == "independent catalog")]
    ours = pd.DataFrame(dict(t=ns(ev.t).values, lat=ev.lat.values, lon=ev.lon.values))
    ours["t"] = ns(ours.t)
    rows = []
    for _, row in bt.iterrows():
        x = ext[row.label]
        se, ue = sec.su(x.lon.values, x.lat.values)
        inwin = (se >= 0) & (se < sec.length) & (ue >= sec.uwin[0]) & (ue <= sec.uwin[1])
        got = dict(n_events_window=int(inwin.sum()))
        if inwin.sum() >= 10:
            p, _ = C.bin_picks(sec, se[inwin], ue[inwin])
            o = p - D.ref_per_bin(sec, p, ps_, pu_)
            got.update(own_n_bins=int(np.isfinite(p).sum()), own_O_pb2002=float(np.nanmedian(o)),
                       own_minus_ours=float(np.nanmedian(p - pk)))
        if not row.label.startswith(("Lange", "Liu", "Gong")) and len(x):
            xx = x.copy()
            xx["t"] = ns(xx.t)
            k = VB.match(ours, xx.reset_index(drop=True))
            ok = k >= 0
            if ok.sum() >= 10:
                _, uo = sec.su(ours.lon.values[ok], ours.lat.values[ok])
                _, ux = sec.su(xx.lon.values[k[ok]], xx.lat.values[k[ok]])
                got.update(n_pairs=int(ok.sum()), du_median_km=float(np.median(uo - ux)))
        for col, val in got.items():
            ref = row[col]
            if pd.isna(ref) and col != "n_events_window":
                continue
            agree = abs(float(val) - float(ref)) <= 0.0005 + 1e-9 if np.isfinite(ref) else False
            rows.append(dict(item=f"D-B116 {row.label}: {col}", ours=val, reference=ref, agree=bool(agree)))
    return rows


def run(args):
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(FIG.parent, 0o700)
    t0 = time.time()
    with open(D.FITPKL, "rb") as fh:
        F = pickle.load(fh)
    cat = C.load_v61()
    ext = VB.load_external()
    pts, _, _ = C.pb2002_points()
    sec = C.SECTIONS[CODE]
    sc = sec.centres
    ps, pu = D.pb_su(sec, pts)
    lines61 = F["res"][CODE]["lines"]
    spans = {"section": (0.0, sec.length)}
    spans.update({f"seg{ln['k']}": (ln["s0"], ln["s1"]) for ln in lines61})
    bmask = {k: (sc >= a) & (sc <= b) for k, (a, b) in spans.items()}

    rep = reproduce(F, cat, ext, pts)
    # D-B212 (1) MFZ rows from the same paired draws
    ev61 = cat[cat.S0]
    d4, p80 = D.load_v4b()
    S61 = as_set(sec, ev61.t, ev61.lon.values, ev61.lat.values)
    S4 = as_set(sec, d4.t[d4.sel_p80], d4.lon.values[d4.sel_p80], d4.lat.values[d4.sel_p80])
    S4all = as_set(sec, d4.t[d4.sel_all], d4.lon.values[d4.sel_all], d4.lat.values[d4.sel_all])
    P61, P4, _ = picks(sec, [S61, S4, S4all], SEED)
    o4, b4, n4 = D.offset(sec, P4, ps, pu, bmask["section"])
    o61, b61, n61 = D.offset(sec, P61, ps, pu, bmask["section"])
    sh = shift(sec, P4, P61, bmask["section"])
    for item, val, ref in (("D-B212 MFZ v4B p80 offset", o4, 5.87), ("D-B212 MFZ v4B p80 lo", D.ci(b4)[0], 5.71),
                           ("D-B212 MFZ v4B p80 hi", D.ci(b4)[1], 6.13), ("D-B212 MFZ v4B p80 n bins", n4, 39),
                           ("D-B212 MFZ shift v4B-v6.1", sh[0], -2.30), ("D-B212 MFZ shift lo", sh[1], -2.78),
                           ("D-B212 MFZ shift hi", sh[2], -1.65), ("D-B212 MFZ shift n bins", sh[3], 29)):
        rep.append(dict(item=item, ours=val, reference=ref, agree=bool(abs(val - ref) <= 0.005 + 1e-9)))
    rep = pd.DataFrame(rep)
    rep.to_csv(OUT / "repro_check.csv", index=False)
    pd.set_option("display.width", 220)
    log(rep.to_string(index=False))
    nd = int((~rep.agree).sum())
    log(f"reproduction: {len(rep) - nd} of {len(rep)} agree")
    meta = dict(decision="D-B213 (4)", plan="EL-343", stage=args.stage, method_commit=D.METHOD_COMMIT,
                code_commit=subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True,
                                           text=True).stdout.strip(),
                seeds=dict(paired=SEED, check=SEED_CHECK), nboot=NB, repro_agree=f"{len(rep) - nd} of {len(rep)}")
    if nd or args.stage == "repro":
        meta["wall_s"] = round(time.time() - t0, 1)
        (OUT / "run_meta.json").write_text(json.dumps(meta, indent=1))
        if nd:
            log("reproduction disagrees: stop and trace")
            sys.exit(2)
        return

    # ------------------------------------------------------------ catalogs
    ext["NCAeqDD v201112.1"] = load_dd()
    sets = {"v4B p80": S4, "v6.1 S0": S61}
    pools = {"v4B p80": pool(S4["t"], S4["lon"], S4["lat"]), "v6.1 S0": pool(ev61.t, ev61.lon, ev61.lat)}
    pools["v4B p80"] = pool(d4.t[d4.sel_p80], d4.lon.values[d4.sel_p80], d4.lat.values[d4.sel_p80])
    for name, _, _ in CATS:
        x = ext[name]
        sets[name] = as_set(sec, x.t, x.lon.values, x.lat.values)
        pools[name] = pool(x.t, x.lon.values, x.lat.values)
    pbu = pb_bin_u(sec, ps, pu)
    rows, pk_rows, prof_rows, profs = [], [], [], {}

    def offs(P):
        r = {}
        for k in spans:
            o, b, n = D.offset(sec, P, ps, pu, bmask[k])
            lo, hi = D.ci(b) if n >= 5 else (np.nan, np.nan)
            r.update({f"{k}_n_bins": n, f"{k}_offset_km": o if n >= 5 else np.nan, f"{k}_lo": lo, f"{k}_hi": hi})
        return r

    def add_picks(name, P):
        ref = D.ref_per_bin(sec, P["pk"], ps, pu)
        lo_, la_ = sec.lonlat(sc, np.nan_to_num(P["pk"]))
        for i in range(len(sc)):
            seg = next((k for k in ("seg0", "seg1") if bmask[k][i]), "")
            pk_rows.append(dict(catalog=name, bin=i, s_km=sc[i], n_events=float(P["n"][i]), pick_u_km=P["pk"][i],
                                pb2002_u_km=ref[i], used=bool(P["keep"][i]), segment=seg,
                                lon=float(lo_[i]) if np.isfinite(P["pk"][i]) else np.nan,
                                lat=float(la_[i]) if np.isfinite(P["pk"][i]) else np.nan))

    # v4B and v6.1 rows: the D-B212 draw
    for name, P, x in (("v4B p80", P4, S4), ("v6.1 S0", P61, S61)):
        r = dict(catalog=name, network="OBS + land", source="private (D-B212 (1) inputs)",
                 window_start=str(x["t"].min())[:10], window_end=str(x["t"].max())[:10], n_events=len(x["s"]))
        r.update(offs(P))
        wd = width(sec, x, P, bmask["section"])
        r.update(width_median_km=wd[0], width_q25=wd[1], width_q75=wd[2], width_n_bins=wd[3])
        for k in ("seg0", "seg1"):
            wd = width(sec, x, P, bmask[k])
            r[f"{k}_width_median_km"] = wd[0]
        rows.append(r)
        add_picks(name, P)
    sh_all = {k: shift(sec, P4, P61, bmask[k]) for k in spans}
    rows[0].update({f"{k}_shift_vs_v61_km": v[0] for k, v in sh_all.items()})
    rows[0].update({f"{k}_shift_vs_v61_lo": v[1] for k, v in sh_all.items()})
    rows[0].update({f"{k}_shift_vs_v61_hi": v[2] for k, v in sh_all.items()})
    rows[0].update({f"{k}_shift_vs_v61_n": v[3] for k, v in sh_all.items()})
    # same events: v4B minus v6.1
    mv = matched(sec, S4, pools["v6.1 S0"], SEED, spans)
    rows[0].update({f"matched_vs_v61_{k}": v for k, v in mv.items()})

    t4 = (S4["t"].min(), S4["t"].max())
    t61 = (S61["t"].min(), S61["t"].max())
    for name, net, src in CATS:
        x = sets[name]
        src = src or prov_doi(PROV_KEY[name])
        r = dict(catalog=name, network=net, source=src, n_events=len(x["s"]),
                 window_start=str(x["t"].min())[:10] if len(x["s"]) else "",
                 window_end=str(x["t"].max())[:10] if len(x["s"]) else "")
        res = {}
        for seed in (SEED, SEED_CHECK):
            PX, PX4, PX61 = picks(sec, [x, S4, S61], seed)
            o = offs(PX)
            o.update({f"{k}_shift_vs_v4B_{q}": v for k in spans for q, v in
                      zip(("km", "lo", "hi", "n"), shift(sec, PX, PX4, bmask[k]))})
            o.update({f"{k}_shift_vs_v61_{q}": v for k in spans for q, v in
                      zip(("km", "lo", "hi", "n"), shift(sec, PX, PX61, bmask[k]))})
            res[seed] = (o, PX)
        o, PX = res[SEED]
        oc = res[SEED_CHECK][0]
        r.update(o)
        bnd = [k for k in o if k.endswith(("_lo", "_hi"))]
        dif = [abs(oc[k] - o[k]) for k in bnd if np.isfinite(o[k]) and np.isfinite(oc[k])]
        r["seedcheck_max_bound_change_km"] = float(max(dif)) if dif else np.nan
        r["shift_vs_v4B_against_2km"] = D.against(o["section_shift_vs_v4B_lo"], o["section_shift_vs_v4B_hi"])
        r["shift_vs_v61_against_2km"] = D.against(o["section_shift_vs_v61_lo"], o["section_shift_vs_v61_hi"])
        # common time span with v4B and v6.1
        if len(x["s"]):
            a0, a1 = max(x["t"].min(), t4[0], t61[0]), min(x["t"].max(), t4[1], t61[1])
        else:
            a0 = a1 = None
        if a0 is not None and a0 < a1:
            xr, x4r, x61r = restrict(x, a0, a1), restrict(S4, a0, a1), restrict(S61, a0, a1)
            PR, PR4, PR61 = picks(sec, [xr, x4r, x61r], SEED)
            r.update(overlap_span=f"{str(a0)[:10]} to {str(a1)[:10]}", overlap_n_events=len(xr["s"]),
                     overlap_n_bins=int(PR["keep"].sum()))
            for lab, PB in (("v4B", PR4), ("v61", PR61)):
                v = shift(sec, PR, PB, bmask["section"])
                r.update({f"overlap_shift_vs_{lab}_{q}": vv for q, vv in zip(("km", "lo", "hi", "n"), v)})
            v = shift(sec, PR4, PR61, bmask["section"])
            r.update({f"overlap_v4B_minus_v61_{q}": vv for q, vv in zip(("km", "lo", "hi", "n"), v)})
        else:
            r.update(overlap_span="none", overlap_n_events=0, overlap_n_bins=0)
        # matched events
        for lab, a in (("v4B", S4), ("v61", S61)):
            mm = matched(sec, a, pools[name], SEED, spans)
            r.update({f"matched_{lab}_minus_cat_{k}": v for k, v in mm.items()})
        wd = width(sec, x, PX, bmask["section"])
        r.update(width_median_km=wd[0], width_q25=wd[1], width_q75=wd[2], width_n_bins=wd[3])
        for k in ("seg0", "seg1"):
            r[f"{k}_width_median_km"] = width(sec, x, PX, bmask[k])[0]
        rows.append(r)
        add_picks(name, PX)
    tab = pd.DataFrame(rows)
    # profiles
    for name in ["v4B p80", "v6.1 S0"] + [c[0] for c in CATS]:
        for k in ("seg0", "seg1"):
            d, n, pk = profile(sec, sets[name], pbu, *spans[k])
            profs[(name, k)] = (d, n)
            prof_rows.append(dict(catalog=name, span=k, n_events=n, peaks_rel_pb2002_km="; ".join(f"{p:+.1f}" for p in pk),
                                  n_peaks=len(pk)))
    tab.to_csv(OUT / "mfz_offsets_by_catalog.csv", index=False, float_format="%.3f")
    pkt = pd.DataFrame(pk_rows)
    pkt.to_csv(OUT / "picks_by_catalog.csv", index=False, float_format="%.4f")
    pd.DataFrame(prof_rows).to_csv(OUT / "profile_peaks.csv", index=False)
    # sanity: re-derive NCAeqDD section offset from the picks table
    q = pd.read_csv(OUT / "picks_by_catalog.csv")
    q = q[(q.catalog == "NCAeqDD v201112.1") & q.used]
    san = float(np.median(q.pick_u_km - q.pb2002_u_km)) if len(q) else np.nan
    tv = float(tab.loc[tab.catalog == "NCAeqDD v201112.1", "section_offset_km"].iloc[0])
    meta["sanity"] = dict(catalog="NCAeqDD v201112.1", from_picks_table=san, table=tv, n_bins=int(len(q)),
                          agree=bool(np.isclose(san, tv, atol=1e-3)) if np.isfinite(tv) else "not computable")
    log("sanity", meta["sanity"])
    cols = ["catalog", "n_events", "section_n_bins", "section_offset_km", "section_lo", "section_hi", "seg0_offset_km",
            "seg1_offset_km", "section_shift_vs_v4B_km", "section_shift_vs_v4B_lo", "section_shift_vs_v4B_hi",
            "section_shift_vs_v4B_n", "section_shift_vs_v61_km", "section_shift_vs_v61_lo", "section_shift_vs_v61_hi",
            "section_shift_vs_v61_n", "width_median_km"]
    log(tab[[c for c in cols if c in tab]].to_string(index=False))
    log(tab.T.to_string())
    log(pd.DataFrame(prof_rows).to_string(index=False))
    figure(tab, pkt, profs, sec, ps, pu, spans)
    meta.update(inputs={str(p): md5(p) for p in (DDFILE, D.V4B, D.FITPKL, C.CAT, C.ANSS, BIAS_TESTS, GEBCO)},
                n_v4b_p80_window=len(S4["s"]), n_v61_s0_window=len(S61["s"]), p80_spatial_sigma_km=p80,
                ncedc_dd_note="NCEDC FDSN event service returned 503 on 2026-12-16 06:45 PST; LDEO v201112.1 used",
                hsu2026_note="10.1093/gji/ggag089 uses the NCEDC Waldhauser & Schaff (2008) DD catalogue 1984-2025 "
                             "(Data Availability); no own relocation released; not a separate catalog")
    meta["wall_s"] = round(time.time() - t0, 1)
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    for p in OUT.iterdir():
        if p.is_file():
            os.chmod(p, 0o600)
    os.chmod(FIG, 0o600)
    log(f"done in {meta['wall_s']} s")


# ------------------------------------------------------------------ figure
def figure(tab, pkt, profs, sec, ps, pu, spans):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "legend.fontsize": 14,
                         "xtick.labelsize": 14, "ytick.labelsize": 14})
    names = list(tab.catalog)
    fig = plt.figure(figsize=(13, 12.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.25], width_ratios=[1.35, 1, 1], hspace=0.25, wspace=0.34)
    ax = fig.add_subplot(gs[0, :])
    bb = (-127.65, -124.85, 39.98, 40.82)
    n = 3840
    z = np.fromfile(GEBCO, dtype="<i2").reshape(n, n)
    lon = -133.997916666667 + np.arange(n) * 0.00416666666666667
    lat = 53.4979166666667 - np.arange(n) * 0.00416666666666667
    j = np.where((lon >= bb[0]) & (lon <= bb[1]))[0]
    i = np.where((lat >= bb[2]) & (lat <= bb[3]))[0]
    zz = z[i[0]:i[-1] + 1, j[0]:j[-1] + 1].astype(float)
    zz[zz == -32767] = np.nan
    ls = LightSource(azdeg=315, altdeg=45)
    ax.imshow(ls.shade(zz, cmap=plt.cm.gist_earth, vert_exag=0.02, blend_mode="soft", vmin=-4500, vmax=1500),
              extent=(lon[j[0]], lon[j[-1]], lat[i[-1]], lat[i[0]]), origin="upper", aspect="auto")
    o = np.argsort(ps)
    plo, pla = sec.lonlat(ps[o], pu[o])
    ax.plot(plo, pla, "--", color="k", lw=2.5, label="PB2002", zorder=3)
    adopted = pd.read_csv(D.V2 / "plate_axes_v2_adopted.csv")
    first = True
    for _, g in adopted[adopted.section.str.startswith(CODE) & (adopted.kind == "OTF")].groupby("section", sort=False):
        ax.plot(g.lon, g.lat, "-", color="#1f77b4", lw=3, label="v2 axis (v6.1)" if first else None, zorder=3)
        first = False
    for name in names:
        q = pkt[(pkt.catalog == name) & pkt.used]
        if len(q):
            ax.plot(q.lon, q.lat, MRK[name], ms=8 if name != "Gong 2025 (land, MTJ)" else 13, mfc=COL[name],
                    mec="k", mew=0.6, ls="none", label=SHORT[name], zorder=4)
    for k, (a, b) in spans.items():
        if k != "section":
            x0, y0 = sec.lonlat(a, sec.uwin[0] + 3)
            ax.text(float(sec.lonlat((a + b) / 2, sec.uwin[0] + 4)[0]), float(y0), f"segment {k[-1]}", fontsize=14,
                    ha="center", color="w", weight="bold")
    ax.set_xlim(bb[0], bb[1])
    ax.set_ylim(bb[2], bb[3])
    ax.set_aspect(1 / np.cos(np.radians(40.4)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="upper right", ncol=4, framealpha=0.85, fontsize=14, handletextpad=0.3, columnspacing=0.8)
    ax.set_title("Per-bin picks of each catalog (used bins), GEBCO 2026 bathymetry")
    # offsets
    axo = fig.add_subplot(gs[1, 0])
    y = np.arange(len(names))[::-1]
    for yy, name in zip(y, names):
        r = tab[tab.catalog == name].iloc[0]
        for k, dy, mk, lab in (("section", 0.0, "o", "section"), ("seg0", 0.25, "<", "segment 0"),
                               ("seg1", -0.25, ">", "segment 1")):
            v, lo, hi = r[f"{k}_offset_km"], r[f"{k}_lo"], r[f"{k}_hi"]
            if np.isfinite(v):
                axo.errorbar(v, yy + dy, xerr=[[v - lo], [hi - v]], fmt=mk, color=COL[name], ms=9 if k == "section" else 7,
                             mec="k", capsize=3, lw=2 if k == "section" else 1.2,
                             label=lab if name == "v4B p80" else None)
    for name in ("v4B p80", "v6.1 S0"):
        r = tab[tab.catalog == name].iloc[0]
        axo.axvspan(r.section_lo, r.section_hi, color=COL[name], alpha=0.18, lw=0)
    axo.set_yticks(y)
    axo.set_yticklabels([f"{SHORT[nm]} ({int(tab[tab.catalog == nm].section_n_bins.iloc[0])})" for nm in names])
    axo.set_xlabel("Offset north of PB2002 (km)")
    axo.set_title("Offsets, 95 % intervals (n bins)")
    axo.grid(axis="x", alpha=0.3)
    axo.legend(loc="upper right", fontsize=14)
    for col, k in ((1, "seg0"), (2, "seg1")):
        axp = fig.add_subplot(gs[1, col])
        for name in names:
            d, nn = profs[(name, k)]
            if nn >= 30 and d.max() > 0:
                axp.plot(d / d.max(), UGRID, color=COL[name], lw=2.2, label=f"{SHORT[name]}")
        axp.axhline(0, color="k", ls="--", lw=1.5)
        axp.set_ylim(-10, 20)
        axp.set_xlabel("Density (max = 1)")
        a, b = spans[k]
        axp.set_title(f"Segment {k[-1]} ({max(a, 0):.0f}-{b:.0f} km)")
        axp.grid(alpha=0.3)
        if col == 1:
            axp.set_ylabel("Across strike from PB2002 (km)")
        else:
            axp.set_yticklabels([])
    fig.suptitle("Mendocino transform: offset from PB2002 by catalog", fontsize=18, y=0.93)
    fig.savefig(FIG, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("repro", "all"), required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
