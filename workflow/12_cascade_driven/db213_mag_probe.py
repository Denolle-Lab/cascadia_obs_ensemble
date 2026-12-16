#!/usr/bin/env python
"""D-B213 (5): why do the EXP and JR swarm shares change when only the magnitudes change?

PRIVATE inputs (v4B is McBrearty's unpublished catalog; v6.1/v6.3 are ours, unpublished). Outputs go to
/wd1 only (dir 700, files 600). This file is code only; no per-event row goes to git.

Plan EL-344 (ledger check go). Magnitudes compared: McBrearty's v4B M (arm v4B_v4BM) against our v6.1 M of the
same detections (arm v4B). BL is the control (v4B M sits on the Lange 2026 Mw level there, EL-312).

Stages
 0. Match v4B events of EXP, JR, BL to v6.1 events with McBrearty's bipartite matcher (tools/event_matching,
    md5 063a92c8, solver lsa, epicentral, 10 s / 50 km). Account for every event (matched, our M type, reason).
 1. Reproduce our ML: Hutton-Boore station ML (r hypocentral km) minus the converged station-phase term C, picks
    within 150 km, 4-MAD rejection on global residuals, mean per event (the least-squares event term for fixed C),
    plus the ComCat-anchor offset estimated against the v6.3 ML column. B61 = the same on v6.1 places.
 2. Swaps, one ingredient at a time, each against B61 on the same events:
    S1 amplitudes   McBrearty amplitude(mm) in place of our Route A WA amplitude, common near picks only;
    S2a places      distances from v4B places (hypocentral, catalog depth only inside the distance term);
    S2b epicentral  epicentral distance in place of hypocentral (v6.1 places);
    S3 correction   McBrearty's correction in the form of his public GENIE Magnitude class (module.py:
                    log10 A = c_m M - c_e log10(R_epi_m + 1) + c_d log10(|dz_m| + 1) + bias[node, station, phase]),
                    with c_m, c_e, c_d per phase and segment and biases per 1-degree tile x station x phase
                    recovered by least squares from his own amplitudes, places and magnitudes (his trained weights
                    are not public), applied to our amplitudes at v6.1 places on our near picks;
    S4 aggregation  median over all our picks at any distance (his rule) in place of the mean within 150 km;
    FULL            recovered model on his amplitudes, v4B places, all his picks, median (reproduces his M).
    Share explained = mean(dM_swap) / mean(M_v4B - B61), bootstrap over events (2000, two seeds).
 3. Tables by distance to the nearest station, station type (OBS: elevation < 0), year, ML method, M band;
    station-by-station amplitude comparison; slope range (forward and inverted reverse OLS) with r (EL-312).
 4. Independent magnitudes: Lange 2026 Mw (from the EL-312 matches) at BL; NRCan national catalog (public,
    downloaded 2026-12-16 06:5x PST, area 44-51.6 N, 133.5-125.5 W, 2010-2016) at EXP and JR.
 5. EL-310 table: offset, own Mc_s and threshold per arm, shuffled level, and the event-set overlap of the two arms
    read from the D-B210 labels (no relabelling).
Nothing is dropped, clamped or moved; exclusions from a statistic are counted.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr

sys.path.insert(0, "/wd1/mdenolle_data/paper_plan/tools/event_matching")
from event_matching import match_catalogs  # noqa: E402

R = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
OUT = R / "FINAL_DB213/mag_probe"
FIG = R / "figs_DB213"
WORK = OUT / "work"
V4B = R / "ingest/v4B_events.parquet"
PICKS = Path("/home/mdenolle/cascadia_obs_ensemble/data/catalog_v4B/Cascadia_picks_ver_2.csv")
V61 = Path("/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv")
MAGD = Path("/wd1/mdenolle_data/catalog_v6/v6.3_staging/magnitudes")
RAW = MAGD / "raw_wa_amplitudes_v51.csv"
AMPD = MAGD / "amp_distance_dataset_v63.csv"
TERMS = MAGD / "phase19_station_terms_v63_converged.csv"
CAT63 = MAGD / "cascadia_catalog_M_v63_converged.csv"
ROUTEB = MAGD / "route_b_event_relative_mag_v63.csv"
LAB = R / "minimal/FINAL_DB210"
M312 = R / "minimal/mag_check_v4BM/matches.parquet"
NRCAN = OUT / "ext_nrcan/nrcan_2010_2016.txt"
GENIE = OUT / "ext_genie/module.py"
MATCHER = Path("/wd1/mdenolle_data/paper_plan/tools/event_matching/event_matching.py")
SEGS = ["EXP", "JR", "BL"]
RMAX, REJECT_MAD = 150.0, 4.0
T0 = pd.Timestamp("2010-01-01", tz="UTC")
NBOOT, SEEDS = 2000, (20261216, 20261217)
DBINS = [0, 25, 50, 100, 150, 250, 2000]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def hb(log10a, r):
    """Hutton and Boore (1987) station ML, as phase18_moment_tensor_match.hutton_boore (r hypocentral km)."""
    return log10a + 1.110 * np.log10(r / 100) + 0.00189 * (r - 100) + 3.0


def tsec(s):
    return (pd.to_datetime(s, utc=True, format="mixed") - T0).dt.total_seconds().to_numpy()


def ols_range(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10 or np.ptp(x) < 0.5:
        return np.nan, np.nan, np.nan
    r = np.corrcoef(x, y)[0, 1]
    fwd = np.polyfit(x, y, 1)[0]
    rev = 1.0 / np.polyfit(y, x, 1)[0]
    return min(fwd, rev), max(fwd, rev), r


def boot_ratio(num, den, seed):
    rng = np.random.default_rng(seed)
    n = len(num)
    out = np.empty(NBOOT)
    for b in range(NBOOT):
        i = rng.integers(0, n, n)
        out[b] = num[i].mean() / den[i].mean()
    return np.percentile(out, [2.5, 97.5])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------------------------------------------
def stage0_match():
    ev = pd.read_parquet(V4B, columns=["event_id", "time", "lat", "lon", "depth_km", "magnitude", "seg", "v61_ID",
                                       "v61_M", "v61_M_type", "dist_min_km", "is_earthquake_v4b", "n_sta"])
    ev = ev[ev.seg.isin(SEGS)].reset_index(drop=True)
    assert ev.is_earthquake_v4b.all(), "non-earthquake flag present in EXP/JR/BL; handle in the loader"
    ev["t"] = tsec(ev.time)
    v = pd.read_csv(V61, usecols=["ID", "time", "lat", "lon", "depth", "M", "M_type", "ML", "ML_method",
                                  "event_flag"], low_memory=False)
    v["t"] = tsec(v.time)
    box = (v.lat.between(ev.lat.min() - 1, ev.lat.max() + 1) & v.lon.between(ev.lon.min() - 1.5, ev.lon.max() + 1.5)
           & v.t.between(ev.t.min() - 86400, ev.t.max() + 86400))
    vb = v[box].reset_index(drop=True)
    cat = np.c_[ev.lat, ev.lon, np.zeros(len(ev)), ev.t].astype(float)
    src = np.c_[vb.lat, vb.lon, np.zeros(len(vb)), vb.t].astype(float)
    mm, res = match_catalogs(cat, src, temporal_win=10.0, spatial_win=50e3, distance="epicentral", solver="lsa")
    ev["m_ID"] = np.nan
    ev.loc[mm[:, 0], "m_ID"] = vb.ID.to_numpy()[mm[:, 1]]
    ev["m_dt_s"] = np.nan
    ev.loc[mm[:, 0], "m_dt_s"] = res[:, 3]
    ev["m_dist_km"] = np.nan
    ev.loc[mm[:, 0], "m_dist_km"] = hav(ev.lat.to_numpy()[mm[:, 0]], ev.lon.to_numpy()[mm[:, 0]],
                                        vb.lat.to_numpy()[mm[:, 1]], vb.lon.to_numpy()[mm[:, 1]])
    assert np.nanmax(np.abs(ev.m_dt_s)) <= 10.0 + 1e-6 and np.nanmax(ev.m_dist_km) <= 50.5
    vv = v.set_index("ID")
    for c in ["lat", "lon", "depth", "M", "M_type", "ML", "ML_method", "event_flag"]:
        ev["v61_" + c + "_m"] = ev.m_ID.map(vv[c])
    ev["same_as_join"] = np.where(ev.m_ID.isna() | ev.v61_ID.isna(), np.nan, (ev.m_ID == ev.v61_ID).astype(float))
    log(f"matched {ev.m_ID.notna().sum()} of {len(ev)}; v61 box rows {len(vb)}")
    return ev


def stage0_reasons(ev, raw, ampd, terms):
    ids = ev.m_ID.dropna().astype(int).unique()
    n_raw = raw[raw.reason == "ok"].groupby("event_id").size()
    n_amp = ampd.groupby("event_id").size()
    near = ampd[ampd.dist_hypo_km <= RMAX]
    n_near = near.groupby("event_id").size()
    n_near_t = near[near.sp.isin(terms.index)].groupby("event_id").size()
    c63 = pd.read_csv(CAT63, usecols=["event_id", "ML", "ML_method"]).set_index("event_id")
    rb = set(pd.read_csv(ROUTEB, usecols=["event_id"]).event_id)
    for nm, s in [("n_raw_ok", n_raw), ("n_ampdist", n_amp), ("n_near", n_near), ("n_near_term", n_near_t)]:
        ev[nm] = ev.m_ID.map(s).fillna(0).where(ev.m_ID.notna())
    ev["v63_ML_method"] = ev.m_ID.map(c63.ML_method)
    ev["in_routeb"] = ev.m_ID.map(lambda x: x in rb if pd.notna(x) else np.nan)

    def cat_(r):
        if pd.isna(r.m_ID):
            return "unmatched", ("detection shared but outside 10 s / 50 km" if pd.notna(r.v61_ID)
                                 else "no v6.1 event within 10 s / 50 km (new in v4B or pruned in v6.1)")
        if pd.notna(r.v61_M_m):
            return "matched, our M " + str(r.v61_M_type_m) + "/" + str(r.v61_ML_method_m), ""
        if r.n_raw_ok == 0:
            why = "no Route A amplitude row with reason ok"
        elif r.n_ampdist == 0:
            why = "amplitudes exist but no row in the amp-distance dataset (v6.3 arrivals)"
        elif r.n_near < 3:
            why = "fewer than 3 picks within 150 km and no Route B (phase3) inversion value" if not r.in_routeb \
                else "fewer than 3 picks within 150 km; Route B value exists but no mapped ML in v6.1"
        elif r.n_near_term < 3:
            why = "fewer than 3 near picks at a station-phase with a term (>= 8 obs)"
        else:
            why = "near picks with terms exist; lost to MAD rejection or the main-component cut"
        return "matched, no our M", why
    cr = ev.apply(cat_, axis=1, result_type="expand")
    ev["category"], ev["reason"] = cr[0], cr[1]
    return ev


# ----------------------------------------------------------------------------------------------------------------
def load_picks(ev):
    pk = pd.read_csv(PICKS, skipinitialspace=True)
    pk.columns = [c.strip() for c in pk.columns]
    pk = pk[pk.event_ID.isin(ev.event_id)].copy()
    ns = pk.station.str.strip().str.split(".", expand=True)
    pk["sta"] = ns[1] + "." + ns[0]
    pk["phase"] = pk.phase.str.strip()
    pk["log10A_I"] = np.log10(pk["amplitude(mm)"])
    ot = pd.to_datetime(pk.pick_datetime.str.strip(), utc=True, format="mixed") - pd.to_timedelta(pk["travel_time(s)"], unit="s")
    pk["ot_s"] = (ot - T0).dt.total_seconds()
    chk = (pk.ot_s - pk.event_ID.map(ev.set_index("event_id").t)).abs()
    log(f"his picks {len(pk)}; |pick time - travel time - v4B origin| median {chk.median():.3f} s, "
        f"99th pct {chk.quantile(0.99):.3f} s")
    return pk, float(chk.median()), float(chk.quantile(0.99))


def ml_mean(df, rcol, acol, mad, off, cut=RMAX, agg="mean", reject=True):
    d = df[df[rcol] <= cut] if cut else df
    d = d.assign(mm=hb(d[acol], d[rcol]) - d.C)
    if agg == "median":
        g = d.groupby("pair").mm
        return pd.DataFrame({"M": g.median() + off, "n": g.size()})
    if reject:
        mu = d.groupby("pair").mm.transform("mean")
        d = d[np.abs(d.mm - mu) < REJECT_MAD * mad]
    g = d.groupby("pair").mm
    o = pd.DataFrame({"M": g.mean() + off, "n": g.size()})
    return o[o.n >= 3]


def fit_genie_form(pk, seg):
    """Least squares of log10 A = c_m[p] M - c_e[p] log10(Repi_m+1) + c_d[p] log10(|dz_m|+1) + b[tile,sta,p]."""
    d = pk[(pk.seg == seg) & np.isfinite(pk.log10A_I) & pk.stla.notna()].copy()
    d["key"] = d.tile + "|" + d.sta + "|" + d.phase
    keys = pd.Index(d.key.unique())
    kidx = keys.get_indexer(d.key)
    n = len(d)
    cols, rows, vals = [], [], []
    for k, p in enumerate(["P", "S"]):
        isp = (d.phase == p).to_numpy()
        for j, x in enumerate([d.M_I, -d.lrepi, d.ldz]):
            cols.append(np.full(isp.sum(), 3 * k + j)); rows.append(np.nonzero(isp)[0]); vals.append(x.to_numpy()[isp])
    cols.append(6 + kidx); rows.append(np.arange(n)); vals.append(np.ones(n))
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, 6 + len(keys)))
    sol = lsqr(A, d.log10A_I.to_numpy(), atol=1e-10, btol=1e-10, iter_lim=20000)
    x, istop, itn = sol[0], sol[1], sol[2]
    resid = d.log10A_I.to_numpy() - A @ x
    coef = {p: dict(c_m=x[3 * k], c_e=x[3 * k + 1], c_d=x[3 * k + 2]) for k, p in enumerate(["P", "S"])}
    bias = pd.Series(x[6:], index=keys)
    info = dict(seg=seg, n_picks=int(n), n_bias=int(len(keys)), istop=int(istop), itn=int(itn),
                resid_std=float(np.std(resid)), **{f"{p}_{c}": float(v) for p in coef for c, v in coef[p].items()})
    return coef, bias, info


def genie_station_m(d, coef, bias, acol, lrepi, ldz, tile):
    key = d[tile] + "|" + d.sta + "|" + d.phase
    b = key.map(bias)
    cm = d.phase.map({p: coef[p]["c_m"] for p in coef})
    ce = d.phase.map({p: coef[p]["c_e"] for p in coef})
    cd = d.phase.map({p: coef[p]["c_d"] for p in coef})
    return (d[acol] + ce * d[lrepi] - cd * d[ldz] - b) / cm


# ----------------------------------------------------------------------------------------------------------------
def main():
    t_start = time.time()
    for p in (OUT, FIG, WORK):
        p.mkdir(parents=True, exist_ok=True); p.chmod(0o700)
    ev = stage0_match()

    terms = pd.read_csv(TERMS)
    terms["sp"] = terms.station + "|" + terms.phase
    terms = terms.set_index("sp")
    ids = set(ev.m_ID.dropna().astype(int))
    raw = pd.read_csv(RAW, usecols=["event_id", "network", "station", "phase", "stla", "stlo", "stel_m",
                                    "dist_hypo_km", "wa_amp_mm", "reason", "epoch", "sensor"])
    stations = raw.groupby("station")[["stla", "stlo", "stel_m"]].median()
    raw = raw[raw.event_id.isin(ids)].copy()
    ampd = pd.read_csv(AMPD, usecols=["event_id", "station", "phase", "evla", "evlo", "evdp", "stla", "stlo",
                                      "stel_m", "dist_hypo_km", "log10A"])
    # distance convention of the amp-distance table, on all of its rows
    epi = hav(ampd.evla, ampd.evlo, ampd.stla, ampd.stlo)
    e1 = np.abs(np.hypot(epi, ampd.evdp) - ampd.dist_hypo_km).max()
    e2 = np.abs(np.hypot(epi, ampd.evdp + ampd.stel_m / 1000) - ampd.dist_hypo_km).max()
    conv = "sqrt(epi^2 + depth^2)" if e1 <= e2 else "sqrt(epi^2 + (depth + elev)^2)"
    log(f"dist_hypo_km convention: {conv} (max |diff| {min(e1, e2):.4f} km; other {max(e1, e2):.3f} km)")
    zadd = (lambda dd, el: dd) if e1 <= e2 else (lambda dd, el: dd + el / 1000)
    ampd["sp"] = ampd.station + "|" + ampd.phase
    ampd_all = ampd
    ampd = ampd[ampd.event_id.isin(ids)].copy()
    ev = stage0_reasons(ev, raw, ampd, terms)

    # ---- stage 1: our ML, reproduction --------------------------------------------------------------------------
    full = ampd_all[ampd_all.dist_hypo_km <= RMAX].copy()
    full = full[full.sp.isin(terms.index)]
    full["mm"] = hb(full.log10A, full.dist_hypo_km) - full.sp.map(terms.C)
    mu = full.groupby("event_id").mm.transform("mean")
    res = full.mm - mu
    mad = 1.4826 * np.median(np.abs(res - np.median(res)))
    c63 = pd.read_csv(CAT63, usecols=["event_id", "ML", "ML_method"]).set_index("event_id")
    del full, ampd_all
    pair = ev[ev.m_ID.notna()].set_index("m_ID")
    d = ampd[ampd.event_id.isin(pair.index)].copy()
    d["pair"] = d.event_id
    d["C"] = d.sp.map(terms.C)
    nterm_missing = int(d.C.isna().sum())
    d = d[d.C.notna()]
    d["sta"] = d.station.str.split("@").str[0]
    b63 = ml_mean(d, "dist_hypo_km", "log10A", mad, 0.0)
    b63 = b63.join(c63, how="left")
    nr = b63[b63.ML_method == "near"]
    off = float(np.median(nr.ML - nr.M))
    rep63 = (nr.ML - nr.M - off)
    log(f"global MAD {mad:.3f}; anchor offset {off:+.3f}; v6.3 ML reproduction on {len(nr)} near events: "
        f"median |diff| {rep63.abs().median():.4f}, 95th {rep63.abs().quantile(0.95):.3f}")
    # places: v6.1 and v4B
    pv = pair[["v61_lat_m", "v61_lon_m", "v61_depth_m", "lat", "lon", "depth_km", "magnitude", "seg",
               "event_id", "v61_ML_m", "v61_M_m", "v61_ML_method_m", "v61_M_type_m"]].rename(columns={"event_id": "v4b_id"})
    d = d.join(pv, on="pair")
    epi61 = hav(d.v61_lat_m, d.v61_lon_m, d.stla, d.stlo)
    epi4b = hav(d.lat, d.lon, d.stla, d.stlo)
    d["r61"] = np.hypot(epi61, zadd(d.v61_depth_m, d.stel_m))
    d["r4b"] = np.hypot(epi4b, zadd(d.depth_km, d.stel_m))
    d["e61"] = epi61
    B = ml_mean(d, "r61", "log10A", mad, off).rename(columns={"M": "B61", "n": "n_B61"})
    B = B.join(pv[["seg", "magnitude", "v61_ML_m", "v61_M_m", "v61_ML_method_m", "v4b_id"]], how="left")
    B["D"] = B.magnitude - B.B61
    B["rep61"] = B.B61 - B.v61_ML_m

    # ---- his picks, station coordinates, joins --------------------------------------------------------------------
    pk, ot_med, ot_99 = load_picks(ev)
    pk = pk.merge(ev[["event_id", "seg", "lat", "lon", "depth_km", "magnitude", "m_ID"]], left_on="event_ID",
                  right_on="event_id", how="left")
    pk = pk.join(stations, on="sta")
    n_nocoord = int(pk.stla.isna().sum())
    pk["M_I"] = pk.magnitude
    pk["repi_km"] = hav(pk.lat, pk.lon, pk.stla, pk.stlo)
    pk["lrepi"] = np.log10(pk.repi_km * 1000 + 1)
    pk["ldz"] = np.log10(np.abs(pk.depth_km * 1000 + pk.stel_m) + 1)
    pk["tile"] = np.floor(pk.lat).astype(int).astype(str) + "_" + np.floor(pk.lon).astype(int).astype(str)
    pk["obs"] = pk.stel_m < 0
    # ---- stage 2: recovered GENIE-form correction, per segment ----------------------------------------------------
    fits, coefs = [], {}
    pk["M_rec_sta"] = np.nan
    for s in SEGS:
        coef, bias, info = fit_genie_form(pk, s)
        coefs[s] = (coef, bias)
        m = pk.seg == s
        pk.loc[m, "M_rec_sta"] = genie_station_m(pk[m], coef, bias, "log10A_I", "lrepi", "ldz", "tile")
        fits.append(info)
        log("GENIE-form fit", info)
    rec = pk.groupby("event_ID").M_rec_sta.median().rename("M_rec")
    ev = ev.join(rec, on="event_id")
    fit_df = pd.DataFrame(fits)
    for s in SEGS:
        e = ev[(ev.seg == s) & ev.M_rec.notna()]
        dd = e.M_rec - e.magnitude
        fit_df.loc[fit_df.seg == s, "rec_minus_M_median"] = dd.median()
        fit_df.loc[fit_df.seg == s, "rec_minus_M_robust_std"] = 1.4826 * np.median(np.abs(dd - dd.median()))
        fit_df.loc[fit_df.seg == s, "rec_r"] = np.corrcoef(e.M_rec, e.magnitude)[0, 1]
        fit_df.loc[fit_df.seg == s, "n_events"] = len(e)

    # S1 amplitudes on common near picks (his best pick per station-phase)
    pkb = pk.sort_values("pick_prob", ascending=False)
    ndup = int(pkb.duplicated(["event_ID", "sta", "phase"]).sum())
    pkb = pkb.drop_duplicates(["event_ID", "sta", "phase"])
    d = d.merge(pkb[["event_ID", "sta", "phase", "log10A_I"]], left_on=["v4b_id", "sta", "phase"],
                right_on=["event_ID", "sta", "phase"], how="left")
    dc = d[d.log10A_I.notna()]
    Bc = ml_mean(dc, "r61", "log10A", mad, off).M
    S1 = ml_mean(dc, "r61", "log10A_I", mad, off).M
    S2a = ml_mean(d, "r4b", "log10A", mad, off).M
    S2b = ml_mean(d, "e61", "log10A", mad, off).M
    S4 = ml_mean(d, "r61", "log10A", mad, off, cut=None, agg="median").M
    # S3: recovered correction on our amplitudes, v6.1 places, our near picks, plain mean on identical picks
    dn = d[d.r61 <= RMAX].copy()
    dn["lrepi61"] = np.log10(dn.e61 * 1000 + 1)
    dn["ldz61"] = np.log10(np.abs(dn.v61_depth_m * 1000 + dn.stel_m) + 1)
    dn["tile61"] = np.floor(dn.v61_lat_m).astype(int).astype(str) + "_" + np.floor(dn.v61_lon_m).astype(int).astype(str)
    dn["m_his"] = np.nan
    for s in SEGS:
        m = dn.seg == s
        dn.loc[m, "m_his"] = genie_station_m(dn[m], *coefs[s], "log10A", "lrepi61", "ldz61", "tile61")
    n_s3_nobias = int(dn.m_his.isna().sum())
    dn3 = dn[dn.m_his.notna()].assign(m_our=lambda x: hb(x.log10A, x.r61) - x.C)
    g3 = dn3.groupby("pair")
    S3d = (g3.m_his.mean() - (g3.m_our.mean() + off))[g3.size() >= 3]

    B["dM_S1_amplitude"] = S1 - Bc
    B["dM_S1_pickset"] = Bc - B.B61
    B["dM_S2a_v4B_places"] = S2a - B.B61
    B["dM_S2b_epicentral"] = S2b - B.B61
    B["dM_S3_correction"] = S3d
    B["dM_S4_median_all_picks"] = S4 - B.B61
    B["M_rec"] = B.v4b_id.map(ev.set_index("event_id").M_rec)
    B["dM_FULL_recovered"] = B.M_rec - B.B61
    B.to_parquet(WORK / "event_swaps.parquet")
    swaps = [c for c in B.columns if c.startswith("dM_")]
    rows = []
    for s in SEGS:
        b = B[B.seg == s]
        for c in ["D", "rep61"] + swaps:
            ok = b[c].notna() & b.D.notna()
            x, den = b.loc[ok, c].to_numpy(), b.loc[ok, "D"].to_numpy()
            row = dict(segment=s, swap=c, n=int(ok.sum()), mean_dM=x.mean() if len(x) else np.nan,
                       median_dM=np.median(x) if len(x) else np.nan,
                       q25=np.percentile(x, 25) if len(x) else np.nan, q75=np.percentile(x, 75) if len(x) else np.nan,
                       mean_D_same_events=den.mean() if len(x) else np.nan)
            if c.startswith("dM_") and len(x) >= 10:
                row["share_explained"] = x.mean() / den.mean()
                lo1, hi1 = boot_ratio(x, den, SEEDS[0]); lo2, hi2 = boot_ratio(x, den, SEEDS[1])
                row.update(share_lo=lo1, share_hi=hi1, seed_check_max_diff=max(abs(lo1 - lo2), abs(hi1 - hi2)))
            rows.append(row)
    sw = pd.DataFrame(rows)
    sw.to_csv(OUT / "swap_results.csv", index=False)

    # ---- stage 3: tables -----------------------------------------------------------------------------------------
    near_sta = pk.sort_values("repi_km").drop_duplicates("event_ID").set_index("event_ID")
    ev["near_sta_obs"] = ev.event_id.map(near_sta.obs)
    ev["near_sta_km"] = ev.event_id.map(near_sta.repi_km)
    ev["year"] = (T0 + pd.to_timedelta(ev.t, unit="s")).dt.year
    ev["D_v61M"] = ev.magnitude - ev.v61_M_m
    ev["dbin"] = pd.cut(ev.near_sta_km, DBINS).astype(str)
    ev["Mbin"] = pd.cut(ev.magnitude, [-3, 1, 2, 3, 4, 9]).astype(str)
    ev["sta_type"] = np.where(ev.near_sta_obs.isna(), "unknown", np.where(ev.near_sta_obs == True, "OBS", "land"))  # noqa: E712
    ev.to_parquet(WORK / "events.parquet")
    tab = []
    for by in ["dbin", "sta_type", "year", "v61_ML_method_m", "Mbin"]:
        for (s, k), g in ev[ev.D_v61M.notna()].groupby(["seg", by]):
            x = g.D_v61M
            tab.append(dict(segment=s, by=by, value=k, n=len(x), median_dM=x.median(), q25=x.quantile(.25),
                            q75=x.quantile(.75)))
    for s in SEGS:
        g = ev[(ev.seg == s) & ev.D_v61M.notna()]
        lo, hi, r = ols_range(g.v61_M_m.to_numpy(), g.magnitude.to_numpy())
        tab.append(dict(segment=s, by="slope v4B M on v6.1 M (fwd..inv rev)", value=f"{lo:.2f}-{hi:.2f}", n=len(g),
                        median_dM=g.D_v61M.median(), q25=r, q75=np.nan))
        for st in ["OBS", "land"]:
            gg = g[g.sta_type == st]
            if len(gg) >= 10:
                tab.append(dict(segment=s, by="sta_type x dbin median slope dM per 100 km", value=st, n=len(gg),
                                median_dM=np.polyfit(gg.near_sta_km, gg.D_v61M, 1)[0] * 100, q25=np.nan, q75=np.nan))
    pd.DataFrame(tab).rename(columns={"q25": "q25_or_r"}).to_csv(OUT / "dM_by_segment_distance.csv", index=False)

    # station-by-station amplitudes (raw Route A rows, reason ok)
    rw = raw[raw.reason == "ok"].copy()
    rw["pair_eid"] = rw.event_id.map(pair.event_id)
    rw = rw.merge(pkb[["event_ID", "sta", "phase", "log10A_I", "seg"]], left_on=["pair_eid", "station", "phase"],
                  right_on=["event_ID", "sta", "phase"], how="inner")
    rw["lr"] = rw.log10A_I - np.log10(rw.wa_amp_mm)
    rw["type"] = np.where(rw.stel_m < 0, "OBS", "land")
    rw.to_parquet(WORK / "pick_amp_ratio.parquet")
    st_rows = []
    for (s, sta, ph), g in rw.groupby(["seg", "station", "phase"]):
        st_rows.append(dict(segment=s, station=sta, phase=ph, type=g.type.iloc[0], sensor=g.sensor.mode().iloc[0],
                            n=len(g), median_log10_ratio=g.lr.median(), q25=g.lr.quantile(.25), q75=g.lr.quantile(.75),
                            frac_exact=(np.abs(g.lr) < 1e-4).mean(), median_dist_km=g.dist_hypo_km.median()))
    for (s, ph, ty, db), g in rw.assign(db=pd.cut(rw.dist_hypo_km, DBINS).astype(str)).groupby(["seg", "phase", "type", "db"]):
        st_rows.append(dict(segment=s, station="ALL", phase=ph, type=ty, sensor="", n=len(g),
                            median_log10_ratio=g.lr.median(), q25=g.lr.quantile(.25), q75=g.lr.quantile(.75),
                            frac_exact=(np.abs(g.lr) < 1e-4).mean(), median_dist_km=g.dist_hypo_km.median(), dbin=db))
    pd.DataFrame(st_rows).to_csv(OUT / "station_amplitude_compare.csv", index=False)
    setc = []
    for s in SEGS:
        e = pk[pk.seg == s]
        mine = raw[raw.event_id.isin(ev[(ev.seg == s)].m_ID)]
        setc.append(dict(segment=s, his_picks=len(e), his_picks_no_coord=int(e.stla.isna().sum()),
                         his_picks_gt150km=int((e.repi_km > RMAX).sum()), his_picks_obs=int(e.obs.sum()),
                         our_raw_ok_picks=int((mine.reason == "ok").sum()),
                         common_picks=int((rw.seg == s).sum())))
    pd.DataFrame(setc).to_csv(OUT / "pick_sets.csv", index=False)

    # ---- accounting --------------------------------------------------------------------------------------------
    acc = ev.groupby(["seg", "category", "reason"], dropna=False).agg(
        n=("event_id", "size"), median_dM_v61M=("D_v61M", "median"),
        same_as_detection_join=("same_as_join", "sum"), n_with_join=("same_as_join", lambda x: x.notna().sum())
    ).reset_index()
    acc.to_csv(OUT / "match_accounting.csv", index=False)

    # ---- stage 4: independent magnitudes -------------------------------------------------------------------------
    ind = []
    m3 = pd.read_parquet(M312)
    lg = m3[m3.reference.str.contains("Lange", case=False) & m3.v4B_seg.isin(SEGS) & m3.ref_Mw.notna()]
    for s, g in lg.groupby("v4B_seg"):
        for nm, col in [("v4B M", "v4B_magnitude"), ("v6.1 M", "v4B_v61_M")]:
            x = (g[col] - g.ref_Mw).dropna()
            lo, hi, r = ols_range(g.ref_Mw.to_numpy(), g[col].to_numpy())
            ind.append(dict(segment=s, reference="Lange 2026 Mw (EL-312 matches)", ref_type="Mw", catalog=nm,
                            n=len(x), median=x.median(), q25=x.quantile(.25), q75=x.quantile(.75),
                            slope_lo=lo, slope_hi=hi, r=r))
    nr_ = pd.read_csv(NRCAN, sep="|")
    nr_.columns = [c.strip("#") for c in nr_.columns]
    nr_["t"] = tsec(nr_.Time)
    ee = ev[ev.seg.isin(["EXP", "JR", "BL"])].reset_index(drop=True)
    mmn, resn = match_catalogs(np.c_[ee.lat, ee.lon, np.zeros(len(ee)), ee.t].astype(float),
                               np.c_[nr_.Latitude, nr_.Longitude, np.zeros(len(nr_)), nr_.t].astype(float),
                               temporal_win=10.0, spatial_win=50e3, distance="epicentral", solver="lsa")
    mt = ee.iloc[mmn[:, 0]].reset_index(drop=True).assign(ref=nr_.Magnitude.to_numpy()[mmn[:, 1]],
                                                          ref_type=nr_.MagType.to_numpy()[mmn[:, 1]])
    sh, _ = match_catalogs(np.c_[ee.lat, ee.lon, np.zeros(len(ee)), ee.t].astype(float),
                           np.c_[nr_.Latitude, nr_.Longitude, np.zeros(len(nr_)), nr_.t + 600].astype(float),
                           temporal_win=10.0, spatial_win=50e3, distance="epicentral", solver="lsa")
    for (s, ty), g in mt.groupby(["seg", "ref_type"]):
        for nm, col in [("v4B M", "magnitude"), ("v6.1 M", "v61_M_m")]:
            x = (g[col] - g.ref).dropna()
            lo, hi, r = ols_range(g.ref.to_numpy(), g[col].to_numpy())
            ind.append(dict(segment=s, reference="NRCan national catalog", ref_type=ty, catalog=nm, n=len(x),
                            median=x.median() if len(x) else np.nan, q25=x.quantile(.25) if len(x) else np.nan,
                            q75=x.quantile(.75) if len(x) else np.nan, slope_lo=lo, slope_hi=hi, r=r,
                            chance_matches_600s=int((ee.seg.iloc[sh[:, 0]] == s).sum()) if len(sh) else 0))
    pd.DataFrame(ind).to_csv(OUT / "independent_magnitudes.csv", index=False)

    # ---- stage 5: EL-310 table and arm event sets ------------------------------------------------------------------
    fs = pd.read_csv(LAB / "final_shares.csv")
    el = []
    labs = {a: pd.read_parquet(LAB / a / "events_labels.parquet") for a in ["v4B", "v4B_v4BM"]}
    for s in SEGS:
        for rule, col in [(1, "cluster_type"), (2, "cluster_type_r2")]:
            row = dict(segment=s, rule=rule, median_dM_v4B_minus_v61=ev[ev.seg == s].D_v61M.median())
            for a in ["v4B", "v4B_v4BM", "v6.1", "v6.3"]:
                f = fs[(fs.arm == a) & (fs.seg == s) & (fs.rule == rule)]
                if len(f):
                    f = f.iloc[0]
                    row.update({f"{a}_Mc_s": f.Mc_s, f"{a}_threshold": f.threshold, f"{a}_n_L": f.n_L,
                                f"{a}_swarm": f.swarm, f"{a}_swarm_lo": f.swarm_lo, f"{a}_swarm_hi": f.swarm_hi,
                                f"{a}_shuffled": f.shuf_swarm_median, f"{a}_shuffled_lo": f.shuf_swarm_lo,
                                f"{a}_shuffled_hi": f.shuf_swarm_hi})
            la, lb = labs["v4B"], labs["v4B_v4BM"]
            A_ = la[la.seg == s].set_index("ID")[col]
            Bm = lb[lb.seg == s].set_index("ID")[col]
            com = A_.index.intersection(Bm.index)
            onlyB = Bm.index.difference(A_.index)
            ourM = ev.set_index("event_id").v61_M_m
            row.update(n_common=len(com), n_only_v4B=len(A_.index.difference(Bm.index)), n_only_v4BM=len(onlyB),
                       only_v4BM_without_our_M=int(ourM.reindex(onlyB).isna().sum()),
                       swarm_common_v4B=(A_.loc[com] == "swarm").mean(), swarm_common_v4BM=(Bm.loc[com] == "swarm").mean(),
                       swarm_only_v4BM=(Bm.loc[onlyB] == "swarm").mean() if len(onlyB) else np.nan,
                       swarm_only_v4BM_without_our_M=(Bm.loc[onlyB][ourM.reindex(onlyB).isna().to_numpy()] == "swarm").mean()
                       if len(onlyB) else np.nan)
            el.append(row)
    pd.DataFrame(el).to_csv(OUT / "el310_table.csv", index=False)
    meta = json.loads((LAB / "final_meta.json").read_text())
    pooled = {k: v for k, v in meta.items() if any(t in k.lower() for t in ("thresh", "pool", "b_", "eta"))}

    # ---- sanity: one EXP event by hand, amplitude swap -----------------------------------------------------------
    cand = B[(B.seg == "EXP") & B.dM_S1_amplitude.notna()].sort_values("pair").iloc[0]
    one = dc[dc.pair == cand.name][["station", "phase", "r61", "log10A", "log10A_I", "C"]].copy()
    one = one[one.r61 <= RMAX]
    one["m_our"] = hb(one.log10A, one.r61) - one.C
    one["m_his_amp"] = hb(one.log10A_I, one.r61) - one.C
    with open(OUT / "sanity_one_event.txt", "w") as f:
        f.write(f"EXP pair (v6.1 ID private, kept here only), offset {off:+.4f}, MAD {mad:.4f}\n")
        f.write(one.to_string(index=False) + "\n")
        f.write(f"plain mean ours {one.m_our.mean() + off:.4f}; plain mean amplitude-swapped {one.m_his_amp.mean() + off:.4f}; "
                f"diff {one.m_his_amp.mean() - one.m_our.mean():+.4f}\n")
        f.write(f"script: Bc {Bc.get(cand.name):.4f}, S1 {S1.get(cand.name):.4f}, dM_S1 {cand.dM_S1_amplitude:+.4f}\n")

    # ---- figures ------------------------------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "legend.fontsize": 13,
                         "xtick.labelsize": 14, "ytick.labelsize": 14})
    col = {"OBS": "#1f6fb4", "land": "#d9741c"}
    fig, ax = plt.subplots(2, 3, figsize=(13, 9.5), sharex="row", constrained_layout=True)
    for k, s in enumerate(SEGS):
        g = ev[(ev.seg == s) & ev.D_v61M.notna()]
        a = ax[0, k]
        for st in ["land", "OBS"]:
            h = g[g.sta_type == st]
            a.scatter(h.near_sta_km, h.D_v61M, s=4, alpha=0.25, color=col[st], label=f"{st} ({len(h)})", rasterized=True)
            if len(h) > 20:
                bins = np.unique(np.quantile(h.near_sta_km, np.linspace(0, 1, 11)))
                mid = h.groupby(pd.cut(h.near_sta_km, bins)).agg(x=("near_sta_km", "median"), y=("D_v61M", "median"))
                a.plot(mid.x, mid.y, "-o", color=col[st], lw=2.5, ms=5)
        a.axhline(0, color="k", lw=0.8)
        a.set_ylim(-1.5, 3)
        a.set_title(f"{s}: v4B M - v6.1 M")
        a.set_xlabel("nearest station (km)")
        a.legend(loc="upper right", markerscale=3, title="nearest")
        a = ax[1, k]
        g = rw[rw.seg == s]
        for st in ["land", "OBS"]:
            h = g[g.type == st]
            if len(h) == 0:
                continue
            hh = h.sample(min(len(h), 20000), random_state=0)
            a.scatter(hh.dist_hypo_km, hh.lr, s=2, alpha=0.15, color=col[st], rasterized=True)
            bins = np.unique(np.quantile(h.dist_hypo_km, np.linspace(0, 1, 13)))
            for ph, ls in [("P", "-"), ("S", "--")]:
                q = h[h.phase == ph]
                if len(q) > 20:
                    mid = q.groupby(pd.cut(q.dist_hypo_km, bins)).agg(x=("dist_hypo_km", "median"), y=("lr", "median"))
                    a.plot(mid.x, mid.y, ls, color=col[st], lw=2.5, label=f"{st} {ph}")
        a.axhline(0, color="k", lw=0.8)
        a.set_ylim(-1.5, 1.5)
        a.set_xscale("log")
        a.set_title(f"{s}: log10 amplitude ratio")
        a.set_xlabel("hypocentral distance (km)")
        a.legend(loc="lower left", ncol=2)
    ax[0, 0].set_ylabel("magnitude difference")
    ax[1, 0].set_ylabel("log10(A McBrearty / A ours)")
    fig.savefig(FIG / "F5a_mag_diff_distance.png", dpi=150)
    plt.close(fig)

    lab = {"dM_S1_amplitude": "amplitudes", "dM_S1_pickset": "common picks", "dM_S2a_v4B_places": "v4B places",
           "dM_S2b_epicentral": "epicentral", "dM_S3_correction": "his correction",
           "dM_S4_median_all_picks": "median, all picks", "dM_FULL_recovered": "all (recovered)"}
    fig, a = plt.subplots(figsize=(13, 6.5), constrained_layout=True)
    w = 0.26
    for k, s in enumerate(SEGS):
        q = sw[(sw.segment == s) & sw.swap.isin(lab)].set_index("swap").reindex(list(lab))
        x = np.arange(len(lab)) + (k - 1) * w
        a.bar(x, q.share_explained, w, label=f"{s} (D {sw[(sw.segment == s) & (sw.swap == 'D')].mean_dM.iloc[0]:+.2f})",
              color=["#7b3294", "#008837", "#555555"][k])
        a.errorbar(x, q.share_explained, yerr=[q.share_explained - q.share_lo, q.share_hi - q.share_explained],
                   fmt="none", ecolor="k", capsize=3)
    a.axhline(0, color="k", lw=0.8); a.axhline(1, color="k", lw=0.8, ls=":")
    a.set_xticks(np.arange(len(lab))); a.set_xticklabels(list(lab.values()), rotation=20)
    a.set_ylabel("share of M difference explained")
    a.set_title("One ingredient swapped at a time")
    a.legend(title="segment (mean difference)")
    fig.savefig(FIG / "F5b_swaps.png", dpi=150)
    plt.close(fig)

    # ---- Axial 2015-04-24 (hand-back item): amplitudes and recovered correction on that day, no relabelling ------
    ax = pd.read_parquet(V4B, columns=["event_id", "time", "lat", "lon", "depth_km", "magnitude", "seg", "v61_ID", "v61_M"])
    ax = ax[(ax.seg == "AX") & ax.time.astype(str).str.startswith("2015-04-2")].copy()
    ax["day"] = ax.time.astype(str).str[:10]
    pa = pd.read_csv(PICKS, skipinitialspace=True)
    pa.columns = [c.strip() for c in pa.columns]
    pa = pa[pa.event_ID.isin(ax.event_id)].copy()
    nsa = pa.station.str.strip().str.split(".", expand=True)
    pa["sta"], pa["phase"] = nsa[1] + "." + nsa[0], pa.phase.str.strip()
    ra = pd.read_csv(RAW, usecols=["event_id", "station", "phase", "wa_amp_mm", "dist_hypo_km", "reason"])
    ra = ra[ra.event_id.isin(ax.v61_ID.dropna()) & (ra.reason == "ok")]
    ra["eid"] = ra.event_id.map(ax.dropna(subset=["v61_ID"]).set_index("v61_ID").event_id)
    ja = pa.merge(ra, left_on=["event_ID", "sta", "phase"], right_on=["eid", "station", "phase"], how="inner")
    ja["lr"] = np.log10(ja["amplitude(mm)"]) - np.log10(ja.wa_amp_mm)
    ja["day"] = ja.event_ID.map(ax.set_index("event_id").day)
    ja["big"] = ja.event_ID.map(ax.set_index("event_id").magnitude) >= 5.0
    axr = []
    for (dy, big), g in ax.assign(big=ax.magnitude >= 5.0).groupby(["day", "big"]):
        jj = ja[(ja.day == dy) & (ja.big == big)]
        axr.append(dict(day=dy, v4B_M_ge_5=big, n_events=len(g), n_with_our_M=int(g.v61_M.notna().sum()),
                        median_dM=(g.magnitude - g.v61_M).median(), max_v4B_M=g.magnitude.max(),
                        his_picks_per_event=pa[pa.event_ID.isin(g.event_id)].groupby("event_ID").size().median(),
                        common_picks=len(jj), median_log10_amp_ratio=jj.lr.median() if len(jj) else np.nan,
                        q75_log10_amp_ratio=jj.lr.quantile(.75) if len(jj) else np.nan))
    pd.DataFrame(axr).to_csv(OUT / "axial_eruption_days.csv", index=False)

    # ---- manifest, counts -----------------------------------------------------------------------------------------
    counts = dict(n_events={s: int((ev.seg == s).sum()) for s in SEGS},
                  matched={s: int(((ev.seg == s) & ev.m_ID.notna()).sum()) for s in SEGS},
                  matched_with_our_M={s: int(((ev.seg == s) & ev.v61_M_m.notna()).sum()) for s in SEGS},
                  B61_events={s: int(((B.seg == s) & B.B61.notna()).sum()) for s in SEGS},
                  dist_convention=conv, global_mad=mad, anchor_offset=off,
                  v63_reproduction_median_abs=float(rep63.abs().median()), v63_reproduction_n=int(len(nr)),
                  rep61_median=float(B.rep61.median()), rep61_robust_std=float(1.4826 * (B.rep61 - B.rep61.median()).abs().median()),
                  his_pick_origin_check_median_s=ot_med, his_pick_origin_check_p99_s=ot_99,
                  his_picks_without_station_coordinates=n_nocoord, his_duplicate_station_phase=ndup,
                  our_picks_without_term=nterm_missing, s3_picks_without_his_bias=n_s3_nobias,
                  genie_fits=fit_df.to_dict(orient="records"), pooled_meta=pooled,
                  nrcan_rows=int(len(nr_)), nrcan_matched=int(len(mmn)), nrcan_chance_600s=int(len(sh)),
                  runtime_s=time.time() - t_start)
    (OUT / "counts.json").write_text(json.dumps(counts, indent=1, default=str))
    fit_df.to_csv(OUT / "genie_form_fit.csv", index=False)
    head = subprocess.run(["git", "-C", "/home/mdenolle/wt_v4b_ds", "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), code=str(Path(__file__).resolve()), code_md5=md5(__file__),
               git_head_at_run=head, plan="EL-344", privacy="private-unpublished",
               inputs={str(p): md5(p) for p in [V4B, PICKS, V61, RAW, AMPD, TERMS, CAT63, ROUTEB, M312, NRCAN, MATCHER,
                                               LAB / "final_shares.csv", GENIE]},
               external=dict(nrcan="https://earthquakescanada.nrcan.gc.ca/fdsnws/event/1/query (text, 44-51.6N, "
                                    "133.5-125.5W, 2010-2016), Government of Canada open licence",
                             genie="github.com/imcbrearty/GENIE main, Code/module.py class Magnitude and "
                                   "Code/calibrate_and_apply_magnitude_scale.py (last module.py commit 537773fe1b "
                                   "2025-11-04); LICENSE.md in repo"),
               parameters=dict(rmax=RMAX, reject_mad=REJECT_MAD, nboot=NBOOT, seeds=SEEDS, dbins=DBINS,
                               matcher="match_catalogs lsa epicentral 10 s 50 km"))
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    for p in list(OUT.rglob("*")) + list(FIG.glob("F5*")):
        p.chmod(0o700 if p.is_dir() else 0o600)
    log("done", f"{time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
