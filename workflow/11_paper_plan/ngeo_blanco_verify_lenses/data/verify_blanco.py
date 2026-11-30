#!/usr/bin/env python3
"""Independent data-lens re-derivation of the Blanco bends gate headline numbers (adversarial verification).

Written from scratch: does NOT import ngeo_blanco_common, pbv2_common or pb_common. Reads raw inputs only:
catalog v6.1 CSV, clustering events/families, plate_axes_v2_adopted.csv, basin_extents.csv (pre-registered geometry),
Q1 null swarm-ID parquet files, Q1 event table (cls cross-check), ComCat tensors, Zhou et al. (2024) catalog.
Outputs: verify_data/*.csv and verify_summary.json (same folder as this script).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Proj, Geod
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree
from scipy import stats, optimize

OUT = Path("/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/verify_data")
WT = Path("/home/mdenolle/wt_blanco")
CAT = "/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv"
CLU = Path("/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters")
AXES = WT / "data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv"
BASINS = WT / "data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry/basin_extents.csv"
NUL = Path("/wd1/mdenolle_data/paper_plan/q1_slip_style/nulls")
Q1EV = "/wd1/mdenolle_data/paper_plan/q1_slip_style/tables/events_q1_v61.parquet"
P0, P1 = (-126.60, 43.00), (-130.45, 44.52)
L = 351.64
summ = {}


def log(k, v):
    summ[k] = v
    print(k, "=", v, flush=True)


# ---------------------------------------------------------------- frame (own implementation)
lonc, latc = (P0[0] + P1[0]) / 2, (P0[1] + P1[1]) / 2
prj = Proj(proj="aeqd", lat_0=latc, lon_0=lonc, ellps="WGS84")
x0, y0 = np.array(prj(*P0)) / 1e3
x1, y1 = np.array(prj(*P1)) / 1e3
tv = np.array([x1 - x0, y1 - y0])
tv /= np.hypot(*tv)
nv = np.array([-tv[1], tv[0]])
if nv[1] < 0:
    nv = -nv


def su(lon, lat):
    x, y = prj(np.asarray(lon, float), np.asarray(lat, float))
    dx, dy = np.asarray(x) / 1e3 - x0, np.asarray(y) / 1e3 - y0
    return dx * tv[0] + dy * tv[1], dx * nv[0] + dy * nv[1]


# geodesic alternative: along-track distance on the WGS84 great ellipse approximated on a sphere (R = 6371.0088)
def s_greatcircle(lon, lat):
    R = 6371.0088
    la1, lo1, la2, lo2 = map(np.radians, (P0[1], P0[0], P1[1], P1[0]))
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    def brg(a1, o1, a2, o2):
        return np.arctan2(np.sin(o2 - o1) * np.cos(a2), np.cos(a1) * np.sin(a2) - np.sin(a1) * np.cos(a2) * np.cos(o2 - o1))
    d13 = 2 * np.arcsin(np.sqrt(np.sin((la - la1) / 2) ** 2 + np.cos(la1) * np.cos(la) * np.sin((lo - lo1) / 2) ** 2))
    th13, th12 = brg(la1, lo1, la, lo), brg(la1, lo1, la2, lo2)
    xt = np.arcsin(np.sin(d13) * np.sin(th13 - th12))
    at = np.arccos(np.clip(np.cos(d13) / np.cos(xt), -1, 1)) * np.sign(np.cos(th13 - th12))
    return at * R


# ---------------------------------------------------------------- trace distance (own: exact segment distance in aeqd)
ax = pd.read_csv(AXES)
bl = ax[ax.section.str.startswith("BL")]
lines = []
for sec, g in bl.groupby("section", sort=False):
    x, y = prj(g.lon.values, g.lat.values)
    lines.append(LineString(np.c_[np.asarray(x) / 1e3, np.asarray(y) / 1e3]))
log("trace_sections", sorted(bl.section.unique().tolist()))


def dist_trace(lon, lat):
    x, y = prj(np.asarray(lon, float), np.asarray(lat, float))
    x, y = np.asarray(x) / 1e3, np.asarray(y) / 1e3
    out = np.full(len(x), np.inf)
    for ln in lines:
        out = np.minimum(out, np.array([ln.distance(Point(a, b)) for a, b in zip(x, y)]))
    return out


# ---------------------------------------------------------------- catalog + clustering
cols = ["ID", "time", "lat", "lon", "depth", "loc_source", "tier", "event_flag", "review_problems", "M", "h_max",
        "surface_km", "depth_quality", "floor_limited", "far_only", "deep_pass"]
c = pd.read_csv(CAT, usecols=cols, low_memory=False)
log("catalog_rows", len(c))
log("catalog_dup_IDs", int(c.ID.duplicated().sum()))
c = c[c.loc_source != "none"].copy()
log("catalog_located", len(c))
c["t"] = pd.to_datetime(c.time, utc=True, format="ISO8601")
# time-zone check: any time string with an explicit offset?
log("time_strings_with_offset", int(c.time.astype(str).str.contains(r"[+-]\d\d:\d\d$|Z$").sum()))
box = (c.lon > -132) & (c.lon < -125.5) & (c.lat > 42.0) & (c.lat < 45.5)
c = c[box].copy()
z = pd.read_csv(CLU / "events_zbz_v61.csv.gz",
                usecols=["event_id", "region", "in_analysis", "M", "family_id", "family_type", "linked", "cls", "parent_id"],
                low_memory=False)
log("zbz_dup_event_ids", int(z.event_id.duplicated().sum()))
z = z.rename(columns={"event_id": "ID", "M": "M_zbz", "region": "zreg"})
z["in_analysis"] = z.in_analysis.astype(str).str.lower().eq("true")
e = c.merge(z, on="ID", how="left")
log("rows_after_merge_eq_rows_before", bool(len(e) == len(c)))
e["in_analysis"] = e.in_analysis.fillna(False)
e["cls"] = e.cls.fillna("background")
e["family_id"] = e.family_id.fillna(-1).astype(int)
e["event_set"] = e.event_flag.isna() & e.tier.isin(["A", "B", "C"]) & \
    ~e.review_problems.fillna("").str.contains("P1") & e.in_analysis
e["s"], e["u"] = su(e.lon.values, e.lat.values)
e["s_gc"] = s_greatcircle(e.lon.values, e.lat.values)
near = e.event_set & (e.s > -20) & (e.s < L + 20) & (np.abs(e.u) < 60)
e = e[near].copy()
e["d"] = dist_trace(e.lon.values, e.lat.values)
e["E0"] = (e.d <= 15.0) & (e.s >= 0) & (e.s <= L)
t0, t1 = pd.Timestamp("2012-09-01", tz="UTC"), pd.Timestamp("2015-10-01", tz="UTC")
e["obs"] = (e.t >= t0) & (e.t < t1)
e["prim"] = e.E0 & e.obs
log("E0", int(e.E0.sum()))
log("primary", int(e.prim.sum()))
log("primary_time_range", [str(e[e.prim].t.min()), str(e[e.prim].t.max())])
# events within 0.05 km of the 15 km boundary (sensitivity of E0 to distance method)
log("E0_events_with_d_in_14.95_15.05", int(((e.d > 14.95) & (e.d < 15.05) & (e.s >= 0) & (e.s <= L)).sum()))
log("zbz_region_counts_primary", e[e.prim].zreg.value_counts().to_dict())

# ---------------------------------------------------------------- bins and classes (own)
edges = np.r_[np.arange(0, 350, 5.0), L]
cen = (edges[:-1] + edges[1:]) / 2
nb = len(cen)
log("n_bins", nb)


def binof(s):
    b = np.digitize(s, edges) - 1
    b[np.asarray(s) >= L] = nb - 1
    return b


e["bin"] = binof(e.s.values)
e["bin_gc"] = binof(np.clip(e.s_gc.values, 0, L))
bx = pd.read_csv(BASINS).set_index("basin")
lab = np.array(["N"] * nb, dtype=object)
zone = np.array([""] * nb, dtype=object)
for k, l_ in (("GD", "R"), ("CAS", "R"), ("SUR", "R"), ("EBD", "X")):
    lo, hi = bx.loc[k, "s_lo"] - 2.5, bx.loc[k, "s_hi"] + 2.5
    m = (cen >= lo) & (cen <= hi)
    lab[m] = l_
    zone[m] = k
log("class_counts", {k: int((lab == k).sum()) for k in "RNX"})
log("R_bins_centres", cen[lab == "R"].tolist())
log("X_bins_centres", cen[lab == "X"].tolist())
cm = pd.read_csv(WT / "data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry/class_maps.csv")
log("class_map_matches_committed", bool((cm.primary.values == lab).all()))

P = e[e.prim].copy()
n = np.bincount(P.bin, minlength=nb).astype(float)
k = np.bincount(P.bin, weights=(P.cls == "swarm").astype(float), minlength=nb)
m1 = 100 * k / np.where(n > 0, n, np.nan)
elig = n >= 30
log("primary_by_class", {c_: int(n[lab == c_].sum()) for c_ in "RNX"})
log("eligible_R_N", [int((elig & (lab == "R")).sum()), int((elig & (lab == "N")).sum())])


def delta(m, el, lb):
    r, nn = el & (lb == "R"), el & (lb == "N")
    return np.nanmean(m[r]) - np.nanmean(m[nn]), int(r.sum()), int(nn.sum())


D, nR, nN = delta(m1, elig, lab)
log("mean_M1_R", float(np.nanmean(m1[elig & (lab == "R")])))
log("mean_M1_N", float(np.nanmean(m1[elig & (lab == "N")])))
log("Delta", float(D))
log("event_weighted_swarm_share_primary", float(100 * (P.cls == "swarm").mean()))


def configs(lb):
    return [np.roll(lb, j) for j in range(len(lb))] + [np.roll(lb[::-1], j) for j in range(len(lb))]


def shift(m, el, lb, minr=7, minn=20):
    ds, val = [], []
    for cf in configs(lb):
        d_, r_, n_ = delta(m, el, cf)
        ds.append(d_)
        val.append(r_ >= minr and n_ >= minn)
    ds, val = np.array(ds), np.array(val)
    v = ds[val]
    p1 = np.mean(v >= ds[0] - 1e-12)
    pl = np.mean(v <= ds[0] + 1e-12)
    return dict(delta=float(ds[0]), n_valid=int(val.sum()), p_one=float(p1), p_two=float(min(1, 2 * min(p1, pl)))), ds, val


r0, ds0, val0 = shift(m1, elig, lab)
log("shift_primary", r0)
# compare with committed shift table
st = pd.read_csv(WT / "data/paper_plan/ngeo_gates/blanco_bends/shift_null_primary.csv")
log("shift_table_max_abs_diff", float(np.nanmax(np.abs(st.delta.values - ds0))))
# null sensitivity: drop configs overlapping observed R by > 50 %
r0m = lab == "R"
ov = np.array([(cf[r0m] == "R").mean() for cf in configs(lab)])
keep = val0 & ((ov <= 0.5) | (np.arange(len(ov)) == 0))
log("p_sens_overlap50", float(np.mean(ds0[keep] >= ds0[0] - 1e-12)))

# per zone
pz = {}
for zz in ("GD", "CAS", "SUR", "EBD"):
    mk = zone == zz
    pz[zz] = dict(events=int(n[mk].sum()), swarm=int(k[mk].sum()), eligible=int((mk & elig).sum()),
                  mean_M1=float(np.nanmean(m1[mk & elig])))
log("per_zone", pz)

# great-circle s sensitivity
n_gc = np.bincount(P.bin_gc, minlength=nb).astype(float)
k_gc = np.bincount(P.bin_gc, weights=(P.cls == "swarm").astype(float), minlength=nb)
m1_gc = 100 * k_gc / np.where(n_gc > 0, n_gc, np.nan)
log("events_changing_bin_gc_vs_aeqd", int((P.bin != P.bin_gc).sum()))
log("s_gc_minus_s_aeqd_range_km", [float((P.s_gc - P.s).min()), float((P.s_gc - P.s).max())])
rgc, _, _ = shift(m1_gc, n_gc >= 30, lab)
log("shift_primary_greatcircle_s", rgc)

# ---------------------------------------------------------------- bootstrap (own, different seed)
rng = np.random.default_rng(12345)
blocks = {}
for b in np.where(elig & np.isin(lab, ["R", "N"]))[0]:
    g = P[P.bin == b]
    key = np.where(g.family_id.values > 0, g.family_id.values, -(np.arange(len(g)) + 1))
    _, inv = np.unique(key, return_inverse=True)
    blocks[b] = (np.bincount(inv).astype(float), np.bincount(inv, weights=(g.cls.values == "swarm").astype(float)))
Rb = [b for b in blocks if lab[b] == "R"]
Nb = [b for b in blocks if lab[b] == "N"]
bo = []
for _ in range(4000):
    v = []
    for pool in (Rb, Nb):
        ms = []
        for b in rng.choice(pool, len(pool)):
            sz, sw = blocks[b]
            j = rng.integers(0, len(sz), len(sz))
            ms.append(100 * sw[j].sum() / sz[j].sum())
        v.append(np.mean(ms))
    bo.append(v[0] - v[1])
log("boot2_95", [float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))])

# ---------------------------------------------------------------- rate adjustment (own quasi-binomial ML fit)
el_all = elig & np.isin(lab, ["R", "N", "X"])


def fit_logit(kk, nn, X):
    def nll(b):
        eta = X @ b
        return -np.sum(kk * eta - nn * np.logaddexp(0, eta))
    r = optimize.minimize(nll, np.zeros(X.shape[1]), method="BFGS")
    b = r.x
    mu = 1 / (1 + np.exp(-(X @ b)))
    W = nn * mu * (1 - mu)
    phi = np.sum((kk - nn * mu) ** 2 / W) / (len(kk) - X.shape[1])
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (W[:, None] * X)) * phi))
    return b, se, mu


X = np.c_[np.ones(el_all.sum()), np.log(n[el_all])]
bfit, _, mu = fit_logit(k[el_all], n[el_all], X)
res = np.full(nb, np.nan)
res[el_all] = m1[el_all] - 100 * mu
rr, _, _ = shift(res, el_all & np.isfinite(res), lab)
log("resid_shift", rr)
rn = elig & np.isin(lab, ["R", "N"])
Xg = np.c_[np.ones(rn.sum()), (lab[rn] == "R").astype(float), np.log(n[rn])]
bg, seg, _ = fit_logit(k[rn], n[rn], Xg)
log("glm_class_coef_se", [float(bg[1]), float(seg[1])])

# ---------------------------------------------------------------- time shuffle and magnitude shuffle
ts = pd.read_parquet(NUL / "tshuf_swarm_ids.parquet")
log("tshuf_ID_dtype_vs_catalog", [str(ts.ID.dtype), str(P.ID.dtype)])
dts = []
for s_, g in ts.groupby("seed"):
    sw = P.ID.isin(set(g.ID)).values.astype(float)
    kk = np.bincount(P.bin, weights=sw, minlength=nb)
    dts.append(delta(100 * kk / np.where(n > 0, n, np.nan), elig, lab)[0])
dts = np.array(dts)
log("tshuf", dict(n=len(dts), mean=float(dts.mean()), p95=float(np.percentile(dts, 95)),
                  mean_primary_swarm_events=float(np.mean([P.ID.isin(set(g.ID)).sum() for _, g in ts.groupby('seed')]))))
ms = pd.read_parquet(NUL / "mshuf_swarm_ids.parquet")
msR, msN = [], []
for s_, g in ms.groupby("seed"):
    sw = P.ID.isin(set(g.ID)).values.astype(float)
    kk = np.bincount(P.bin, weights=sw, minlength=nb)
    mm = 100 * kk / np.where(n > 0, n, np.nan)
    msR.append(np.nanmean(mm[elig & (lab == "R")]))
    msN.append(np.nanmean(mm[elig & (lab == "N")]))
log("mshuf_R_p05_p95", [float(np.percentile(msR, 5)), float(np.percentile(msR, 95))])
log("mshuf_N_p05_p95", [float(np.percentile(msN, 5)), float(np.percentile(msN, 95))])

# ---------------------------------------------------------------- Q1 table cross-check of cls
q = pd.read_parquet(Q1EV, columns=["ID", "event_set", "cls", "family_id", "seg", "t"])
qq = P[["ID", "cls", "family_id"]].merge(q, on="ID", how="left", suffixes=("", "_q1"))
log("primary_in_Q1_table", int(qq.cls_q1.notna().sum()))
log("primary_Q1_event_set_true", int(qq.event_set.fillna(False).sum()))
log("cls_agree_with_Q1", float((qq.cls == qq.cls_q1).mean()))
log("Q1_seg_of_primary", qq.seg.value_counts().to_dict())
log("Q1_seg_of_primary_by_zone", P.assign(seg=qq.seg.values, zone=zone[P.bin.values]).groupby("zone").seg.value_counts().to_dict().__repr__())

# ---------------------------------------------------------------- swarm-capable fraction (power model base)
fam = pd.read_csv(CLU / "families_zbz_v61.csv", usecols=["family_id", "n", "type", "region"])
P = P.merge(fam[["family_id", "n", "type"]].rename(columns={"n": "fam_n"}), on="family_id", how="left")
cap = (P.family_id > 0) & (P.fam_n >= 5)
log("capable_events_primary", int(cap.sum()))
log("swarm_events_primary", int((P.cls == "swarm").sum()))
log("swarm_events_not_capable", int(((P.cls == "swarm") & ~cap).sum()))
log("share_capable_events_that_are_swarm", float((P.cls[cap] == "swarm").mean()))

# per-bin table
T = pd.DataFrame(dict(bin=np.arange(nb), centre=cen, cls=lab, zone=zone, n=n.astype(int), k=k.astype(int), M1=m1,
                      elig=elig, n_gc=n_gc.astype(int), M1_gc=m1_gc, resid=res))
bp = pd.read_csv(WT / "data/paper_plan/ngeo_gates/blanco_bends/bins_primary.csv")
T["n_report"], T["k_report"] = bp.n.values, bp.n_swarm.values
log("bins_n_mismatch", int((T.n != T.n_report).sum()))
log("bins_k_mismatch", int((T.k != T.k_report).sum()))
T.to_csv(OUT / "verify_bins.csv", index=False, float_format="%.4f")
json.dump(summ, open(OUT / "verify_summary.json", "w"), indent=1, default=str)
# event table near the Blanco (own geometry) for verify_blanco2.py
e.drop(columns=["time"]).to_parquet(OUT / "verify_events_blanco.parquet", index=False)
