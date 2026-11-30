#!/usr/bin/env python3
"""Independent re-derivation, part 2: controls, class variants, ComCat S1, Zhou location check, GMRT extents, S3,
power-model base numbers. Own code; reads verify_events_blanco.parquet (own geometry from verify_blanco.py) and raw files.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Proj
from scipy import stats

OUT = Path("/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/verify_data")
WT = Path("/home/mdenolle/wt_blanco")
GEO = WT / "data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry"
CLU = Path("/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters")
L = 351.64
summ = {}


def log(k, v):
    summ[k] = v
    print(k, "=", v, flush=True)


e = pd.read_parquet(OUT / "verify_events_blanco.parquet")
edges = np.r_[np.arange(0, 350, 5.0), L]
cen = (edges[:-1] + edges[1:]) / 2
nb = 70
bx = pd.read_csv(GEO / "basin_extents.csv").set_index("basin")


def zmap(spec, buf=2.5):
    lab = np.array(["N"] * nb, dtype=object)
    for kk, l_ in spec:
        if isinstance(kk, tuple):
            lo, hi = kk
        else:
            lo, hi = bx.loc[kk, "s_lo"] - buf, bx.loc[kk, "s_hi"] + buf
        m = (cen >= lo) & (cen <= hi) & (lab == "N")
        lab[m] = l_
    return lab


lab = zmap([("GD", "R"), ("CAS", "R"), ("SUR", "R"), ("EBD", "X")])


def m1of(mask, bincol="bin"):
    g = e[mask]
    n = np.bincount(g[bincol], minlength=nb).astype(float)
    k = np.bincount(g[bincol], weights=(g.cls == "swarm").astype(float), minlength=nb)
    return n, k, 100 * k / np.where(n > 0, n, np.nan)


def delta(m, el, lb):
    r, nn = el & (lb == "R"), el & (lb == "N")
    return float(np.nanmean(m[r]) - np.nanmean(m[nn])), int(r.sum()), int(nn.sum())


def shift(m, el, lb, minr, minn=20):
    ds, val = [], []
    n_ = len(lb)
    for cf in [np.roll(lb, j) for j in range(n_)] + [np.roll(lb[::-1], j) for j in range(n_)]:
        d_, r_, q_ = delta(m, el, cf)
        ds.append(d_)
        val.append(r_ >= minr and q_ >= minn)
    ds, val = np.array(ds), np.array(val)
    return dict(delta=float(ds[0]), p_one=float(np.mean(ds[val] >= ds[0] - 1e-12)), n_valid=int(val.sum()))


P = e.prim
n, k, m1 = m1of(P)
elig = n >= 30
log("primary_Delta", delta(m1, elig, lab))

# ---------------------------------------------------------------- controls (subset)
t = e.t
x9 = e.E0 & (t >= pd.Timestamp("2012-09-01", tz="UTC")) & (t < pd.Timestamp("2013-11-01", tz="UTC"))
z5 = e.E0 & (t >= pd.Timestamp("2013-11-01", tz="UTC")) & (t < pd.Timestamp("2015-10-01", tz="UTC"))
ctl = {}
for nm, mask, nmin, lb in (("N1_X9", x9, 15, lab), ("C3_Z5", z5, 15, lab), ("C4_all", e.E0, 30, lab),
                           ("C1_M215", P & (e.M >= 2.15 - 1e-9), 15, lab), ("C22_d75", P & (e.d <= 7.5), 15, lab),
                           ("C25_hmax2", P & (e.h_max <= 2.0), 15, lab),
                           ("N3_loGD", P, 30, zmap([("GD", "X"), ("CAS", "R"), ("SUR", "R"), ("EBD", "X")])),
                           ("N4_loCAS", P, 30, zmap([("GD", "R"), ("CAS", "X"), ("SUR", "R"), ("EBD", "X")])),
                           ("N5_loSUR", P, 30, zmap([("GD", "R"), ("CAS", "R"), ("SUR", "X"), ("EBD", "X")])),
                           ("C18_buf0", P, 30, zmap([("GD", "R"), ("CAS", "R"), ("SUR", "R"), ("EBD", "X")], 0.0)),
                           ("C19_buf5", P, 30, zmap([("GD", "R"), ("CAS", "R"), ("SUR", "R"), ("EBD", "X")], 5.0)),
                           ("C20_n50", P, 50, lab)):
    nn, kk, mm = m1of(mask)
    ctl[nm] = delta(mm, nn >= nmin, lb)
# C21 event pooled
r_, q_ = elig & (lab == "R"), elig & (lab == "N")
ctl["C21_pooled"] = float(100 * k[r_].sum() / n[r_].sum() - 100 * k[q_].sum() / n[q_].sum())
# C17 10 km bins
e10 = np.r_[np.arange(0, 350, 10.0), L]
c10 = (e10[:-1] + e10[1:]) / 2
b10 = np.clip(np.digitize(e.s.values, e10) - 1, 0, len(c10) - 1)
lab10 = np.array(["N"] * len(c10), dtype=object)
for kk_, l_ in (("GD", "R"), ("CAS", "R"), ("SUR", "R"), ("EBD", "X")):
    lab10[(c10 >= bx.loc[kk_, "s_lo"] - 2.5) & (c10 <= bx.loc[kk_, "s_hi"] + 2.5) & (lab10 == "N")] = l_
g = e[P]
n10 = np.bincount(b10[P.values], minlength=len(c10)).astype(float)
k10 = np.bincount(b10[P.values], weights=(g.cls == "swarm").astype(float), minlength=len(c10))
m10 = 100 * k10 / np.where(n10 > 0, n10, np.nan)
r10, q10 = (n10 >= 30) & (lab10 == "R"), (n10 >= 30) & (lab10 == "N")
ctl["C17_10km"] = (float(np.nanmean(m10[r10]) - np.nanmean(m10[q10])), int(r10.sum()), int(q10.sum()))
# leave-one-family-out (top 5)
fs = e[P & (e.family_id > 0)].groupby("family_id").size().sort_values(ascending=False)
top5 = fs.reset_index(name="k").sort_values(["k", "family_id"], ascending=[False, True]).head(5)
for fid, kk in zip(top5.family_id, top5.k):
    _, _, mm = m1of(P & (e.family_id != fid))
    ctl[f"LOFO_{fid}_{kk}"] = delta(mm, elig, lab)
log("controls", ctl)

# ---------------------------------------------------------------- class variants (own maps)
P0, P1 = (-126.60, 43.00), (-130.45, 44.52)
prj = Proj(proj="aeqd", lat_0=(P0[1] + P1[1]) / 2, lon_0=(P0[0] + P1[0]) / 2, ellps="WGS84")
x0, y0 = np.array(prj(*P0)) / 1e3
x1, y1 = np.array(prj(*P1)) / 1e3
tv = np.array([x1 - x0, y1 - y0]); tv /= np.hypot(*tv)
nv = np.array([-tv[1], tv[0]]); nv = -nv if nv[1] < 0 else nv


def su(lon, lat):
    x, y = prj(np.asarray(lon, float), np.asarray(lat, float))
    dx, dy = np.asarray(x) / 1e3 - x0, np.asarray(y) / 1e3 - y0
    return dx * tv[0] + dy * tv[1], dx * nv[0] + dy * nv[1]


ax = pd.read_csv(WT / "data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv")
tr = ax[ax.section.str.match(r"^BL\d$")].copy()
tr["s"], tr["u"] = su(tr.lon.values, tr.lat.values)
tr = tr.sort_values("s")


def l2s(lon):
    return float(np.interp(-lon, -tr.lon.values, tr.s.values))


log("trace_lon_monotonic_in_s", bool(np.all(np.diff(tr.lon.values) <= 1e-9)))
gd = sorted([l2s(-126.6), l2s(-127.2)])
cs = sorted([l2s(-128.5), l2s(-129.2)])
log("V4_GD_s", gd)
log("V4_CASSUR_s", cs)
gaps = {"ED": (78.592, 89.773), "CAS": (185.500, 193.744), "SUR": (226.511, 228.923), "EBD": (275.466, 284.326)}
maps = {
    "ebdR": zmap([("GD", "R"), ("CAS", "R"), ("SUR", "R"), ("EBD", "R")]),
    "ebdN": zmap([("GD", "R"), ("CAS", "R"), ("SUR", "R")]),
    "V2": zmap([("GD", "R"), ("CAS", "R"), ("SUR", "R"), ("EBD", "R"), ("WBD", "R")]),
    "V3": zmap([((a - 5, b + 5), "R") for a, b in gaps.values()]),
    "V4": zmap([(tuple(gd), "R"), (tuple(cs), "R"), ("EBD", "X")]),
    "surebd": zmap([("GD", "X"), ("CAS", "X"), ("SUR", "R"), ("EBD", "R")]),
}
cm = pd.read_csv(GEO / "class_maps.csv")
var = {}
for nm, lb in maps.items():
    nr = int((lb == "R").sum())
    minr = 5 if nm == "surebd" else 11 if nm == "ebdR" else int(np.ceil(0.7 * nr))
    var[nm] = dict(shift(m1, elig, lb, minr), R_bins=nr, matches_committed_map=bool((cm[nm].values == lb).all()))
log("variants", var)


# ---------------------------------------------------------------- N2 uniform-Mc reclustering (own join; all located rows)
from scipy.spatial import cKDTree as _KD
cat = pd.read_csv("/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv",
                  usecols=["ID", "time", "lat", "lon", "event_flag", "tier", "review_problems", "loc_source"], low_memory=False)
cat = cat[(cat.loc_source != "none") & (cat.lon > -132) & (cat.lon < -125.5) & (cat.lat > 42) & (cat.lat < 45.5)].copy()
cat["t"] = pd.to_datetime(cat.time, utc=True, format="ISO8601")
cat["s"], _u = su(cat.lon.values, cat.lat.values)
xc, yc = prj(cat.lon.values, cat.lat.values)
_pts = []
for _, g_ in ax[ax.section.str.startswith("BL")].groupby("section", sort=False):
    x_, y_ = prj(g_.lon.values, g_.lat.values)
    x_, y_ = np.asarray(x_) / 1e3, np.asarray(y_) / 1e3
    for i in range(len(x_) - 1):
        q = max(2, int(np.ceil(np.hypot(x_[i + 1] - x_[i], y_[i + 1] - y_[i]) / 0.1)))
        _pts.append(np.c_[np.linspace(x_[i], x_[i + 1], q), np.linspace(y_[i], y_[i + 1], q)])
cat["d"] = _KD(np.vstack(_pts)).query(np.c_[np.asarray(xc) / 1e3, np.asarray(yc) / 1e3])[0]
zu = pd.read_csv("/wd1/mdenolle_data/paper_plan/q1_slip_style/nulls/recluster_mcu/events.csv.gz", low_memory=False)
log("mcu_columns", list(zu.columns))
zu = zu.rename(columns={"event_id": "ID"})
if "cls" not in zu.columns:
    lk = zu.linked.astype(str).str.lower().eq("true")
    zu["cls"] = np.where(zu.family_id > 0, zu.family_type.fillna(""), np.where(lk, "linked_to_single", "background"))
zu["in_an"] = zu.in_analysis.astype(str).str.lower().eq("true")
cu = cat.merge(zu[["ID", "in_an", "cls"]], on="ID", how="left")
cu["in_an"] = cu.in_an.fillna(False).astype(bool)
cu["cls"] = cu.cls.fillna("background")
setu = cu.event_flag.isna() & cu.tier.isin(["A", "B", "C"]) & ~cu.review_problems.fillna("").str.contains("P1") & cu.in_an
pu = setu & (cu.d <= 15) & (cu.s >= 0) & (cu.s <= L) & (cu.t >= pd.Timestamp("2012-09-01", tz="UTC")) & \
    (cu.t < pd.Timestamp("2015-10-01", tz="UTC"))
bu = np.clip(np.digitize(cu.s.values, edges) - 1, 0, nb - 1)
nu = np.bincount(bu[pu.values], minlength=nb).astype(float)
ku = np.bincount(bu[pu.values], weights=(cu.cls[pu] == "swarm").astype(float), minlength=nb)
mu_ = 100 * ku / np.where(nu > 0, nu, np.nan)
log("N2_mcu", dict(events=int(pu.sum()), delta=delta(mu_, nu >= 15, lab)))

# ---------------------------------------------------------------- S3 families (own)
fam = pd.read_csv(CLU / "families_zbz_v61.csv", usecols=["family_id", "n", "type"])
pf = e[P & (e.family_id > 0)]
mb = pf.groupby(["family_id", "bin"]).size().reset_index(name="c").sort_values(["family_id", "c", "bin"],
                                                                                 ascending=[True, False, True])
mb = mb.drop_duplicates("family_id")[["family_id", "bin"]].merge(fam, on="family_id")
mb = mb[(mb.n >= 5) & mb.type.isin(["swarm", "mainshock-aftershock"]) & elig[mb.bin.values]]
fr = mb[lab[mb.bin.values] == "R"]
fn = mb[lab[mb.bin.values] == "N"]
log("S3", dict(R_fams=len(fr), N_fams=len(fn), frac_R=float((fr.type == "swarm").mean()),
               frac_N=float((fn.type == "swarm").mean())))
# family 435
f435 = fam[fam.family_id == 435]
log("family_435", dict(n_family_table=int(f435.n.iloc[0]) if len(f435) else None,
                       primary_members=int((P & (e.family_id == 435)).sum()),
                       X9_E0_members=int((x9 & (e.family_id == 435)).sum()),
                       all_members_in_e=int((e.family_id == 435).sum()),
                       start=str(e[e.family_id == 435].t.min()), s_range=[float(e[e.family_id == 435].s.min()),
                                                                          float(e[e.family_id == 435].s.max())]))

# ---------------------------------------------------------------- S1 ComCat (raw tensors, own axes + duplicates)
mt = pd.read_csv("/home/mdenolle/wt_figs2/data/focal/comcat_mt.csv")
mt["s"], mt["u"] = su(mt.lon.values, mt.lat.values)
# own distance: nearest point of the densified trace incl. steps, in aeqd km
bl = ax[ax.section.str.startswith("BL")]
pts = []
for _, g in bl.groupby("section", sort=False):
    x, y = prj(g.lon.values, g.lat.values)
    x, y = np.asarray(x) / 1e3, np.asarray(y) / 1e3
    for i in range(len(x) - 1):
        nn_ = max(2, int(np.ceil(np.hypot(x[i + 1] - x[i], y[i + 1] - y[i]) / 0.1)))
        pts.append(np.c_[np.linspace(x[i], x[i + 1], nn_), np.linspace(y[i], y[i + 1], nn_)])
pts = np.vstack(pts)
from scipy.spatial import cKDTree
xm, ym = prj(mt.lon.values, mt.lat.values)
mt["d"] = cKDTree(pts).query(np.c_[np.asarray(xm) / 1e3, np.asarray(ym) / 1e3])[0]
b = mt[(mt.d <= 25) & (mt.s >= 0) & (mt.s <= L)].copy()


def plunges(r):
    M = np.array([[r.mrr, r.mrt, r.mrp], [r.mrt, r.mtt, r.mtp], [r.mrp, r.mtp, r.mpp]], float)
    w, v = np.linalg.eigh(M)
    return [np.degrees(np.arcsin(min(1, abs(v[0, j])))) for j in range(3)]


pp = np.array([plunges(r) for r in b.itertuples()])
b["plP"], b["plB"], b["plT"] = pp[:, 0], pp[:, 1], pp[:, 2]
b["fro"] = np.where(b.plP >= 60, "normal", np.where(b.plT >= 50, "thrust", np.where(b.plB >= 60, "strike-slip", "oblique")))
b["t"] = pd.to_datetime(b.time, utc=True, format="ISO8601")
b = b.sort_values("t")
dt = b.t.diff().dt.total_seconds()
log("S1_tensors_in_window", len(b))
log("S1_possible_duplicates_dt_lt_60s", int((dt < 60).sum()))
log("S1_ids_dup", int(b.id.duplicated().sum()))
bb = np.clip(np.digitize(b.s.values, edges) - 1, 0, nb - 1)
b["cls"] = lab[bb]
tab = pd.crosstab(b.cls, b.fro == "normal")
log("S1_table", tab.to_dict())
a_ = [[int(((b.cls == "R") & (b.fro == "normal")).sum()), int(((b.cls == "R") & (b.fro != "normal")).sum())],
      [int(((b.cls == "N") & (b.fro == "normal")).sum()), int(((b.cls == "N") & (b.fro != "normal")).sum())]]
log("S1_R_normal_of_total", [a_[0][0], sum(a_[0])])
log("S1_N_normal_of_total", [a_[1][0], sum(a_[1])])
log("S1_fisher_p", float(stats.fisher_exact(a_)[1]))
cc = pd.read_csv(GEO / "comcat_mt_blanco.csv")
log("S1_class_agree_with_committed", float((cc.set_index("id").frohlich.reindex(b.id).values == b.fro.values).mean()))
# tensor sources per event (same earthquake from several agencies?)
log("S1_mt_source_counts", b.mt_source.value_counts().to_dict())

# ---------------------------------------------------------------- Zhou location check (own 1:1 matching)
zh = pd.read_csv("/wd1/mdenolle_data/external_geo/pbv2_zhou2024_blanco/Blanco_EQ_2012to2013.csv")
zh["t"] = pd.to_datetime(zh.Date + "T" + zh.time, utc=True)
zh["s"], zh["u"] = su(zh.longitude.values, zh.latitude.values)
ours = e[e.E0 & (e.t >= zh.t.min() - pd.Timedelta(seconds=5)) & (e.t <= zh.t.max() + pd.Timedelta(seconds=5))].copy()
log("Zhou_n_ours_in_period", len(ours))
tz = zh.t.values.astype("datetime64[ns]").astype(np.int64) / 1e9
to = ours.t.values.astype("datetime64[ns]").astype(np.int64) / 1e9
o = np.argsort(tz)
tzs = tz[o]
R = 6371.0
def hav(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, (a1, o1, a2, o2))
    return 2 * R * np.arcsin(np.sqrt(np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2))
pairs = []
for i, (tt, la, lo) in enumerate(zip(to, ours.lat.values, ours.lon.values)):
    j0, j1 = np.searchsorted(tzs, tt - 3), np.searchsorted(tzs, tt + 3)
    for j in range(j0, j1):
        jj = o[j]
        dd = hav(la, lo, zh.latitude.values[jj], zh.longitude.values[jj])
        if dd <= 50:
            pairs.append((i, jj, abs(tt - tz[jj]), dd))
pr = pd.DataFrame(pairs, columns=["i", "j", "dt", "dkm"])
best = pr.sort_values("dt").drop_duplicates("i")
log("Zhou_matches_nearest_in_time", len(best))
log("Zhou_events_matched_more_than_once", int(best.j.duplicated().sum()))
# 1:1 greedy by dt
used_i, used_j, keep = set(), set(), []
for r in pr.sort_values("dt").itertuples():
    if r.i in used_i or r.j in used_j:
        continue
    used_i.add(r.i); used_j.add(r.j); keep.append(r)
one = pd.DataFrame(keep)
for nm, M in (("nearest", best), ("one_to_one", one)):
    ds = ours.s.values[M.i.values] - zh.s.values[M.j.values]
    mad = 1.4826 * np.median(np.abs(ds - np.median(ds)))
    cls_o = lab[np.clip(np.digitize(ours.s.values[M.i.values], edges) - 1, 0, nb - 1)]
    sz = np.clip(zh.s.values[M.j.values], 0, L)
    cls_z = lab[np.clip(np.digitize(sz, edges) - 1, 0, nb - 1)]
    log(f"Zhou_{nm}", dict(n=len(M), median_ds=float(np.median(ds)), rsd=float(mad),
                          gt2p5=float(np.mean(np.abs(ds) > 2.5)), gt5=float(np.mean(np.abs(ds) > 5)),
                          same_class=float(np.mean(cls_o == cls_z)),
                          median_dt_s=float(np.median(M.dt)), median_dkm=float(np.median(M.dkm))))
# time-zone check: offset of the median signed dt
sdt = to[best.i.values] - tz[best.j.values]
log("Zhou_signed_dt_median_s", float(np.median(sdt)))

# ---------------------------------------------------------------- GMRT half-relief extents (re-derive from committed profile)
pr_ = pd.read_csv(GEO / "gmrt_profile_band.csv")
s_, z_ = pr_.s.values, pr_.z_band_med3km.values
win = {"GD": (0, 84.18), "CAS": (174.62, 204.62), "SUR": (212.72, 242.72), "EBD": (264.90, 294.90), "WBD": (290, L)}
ext = {}
for kk, (a, bnd) in win.items():
    m = (s_ >= a) & (s_ <= bnd)
    i = np.where(m)[0][np.argmin(z_[m])]
    sk, zk = s_[i], z_[i]
    E = (s_ >= sk - 25) & (s_ < sk)
    W = (s_ > sk) & (s_ <= sk + 25)
    zE, zW = z_[E].max() if E.any() else np.nan, z_[W].max() if W.any() else np.nan
    half = zk + 0.5 * (min(zE, zW) - zk)
    l_ = i
    while l_ > 0 and z_[l_ - 1] <= half:
        l_ -= 1
    r_ = i
    while r_ < len(s_) - 1 and z_[r_ + 1] <= half:
        r_ += 1
    ext[kk] = dict(s_deepest=float(sk), z=float(zk), s_lo=float(s_[l_]), s_hi=float(s_[r_]))
log("GMRT_extents_rederived", ext)

# ---------------------------------------------------------------- bins whose class would change with a 0.5-1 km frame shift
sens = {}
for sh in (-1.0, -0.5, 0.5, 1.0):
    bsh = np.clip(np.digitize(e.s.values + sh, edges) - 1, 0, nb - 1)
    g = e[P]
    nn = np.bincount(bsh[P.values], minlength=nb).astype(float)
    kk = np.bincount(bsh[P.values], weights=(g.cls == "swarm").astype(float), minlength=nb)
    mm = 100 * kk / np.where(nn > 0, nn, np.nan)
    sens[sh] = shift(mm, nn >= 30, lab, 7)
log("frame_shift_sensitivity", sens)
json.dump(summ, open(OUT / "verify_summary2.json", "w"), indent=1, default=str)
