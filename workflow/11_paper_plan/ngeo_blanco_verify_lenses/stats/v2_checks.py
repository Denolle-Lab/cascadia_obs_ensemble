"""Verifier (statistics lens), checks after the results: decomposition, zone-block bootstrap, empirical power on the
real along-strike field, coverage/location/magnitude per zone. Reads v1 outputs and the committed tables only."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WD1 = Path("/wd1/mdenolle_data")
CLU = WD1 / "catalog_v6/v6.1_analysis/clusters"
rng = np.random.default_rng(20261130)
out = {}

e = pd.read_parquet(HERE / "v1_events_window.parquet")
b = pd.read_csv(HERE / "v1_bins.csv")
lab, n, k, m1, elig = b.lab.values.astype(object), b.n.values, b.k.values, b.m1.values, b.elig.values
P = e[e.primary].copy()
fam = pd.read_csv(CLU / "families_zbz_v61.csv", usecols=["family_id", "n", "type"])
P = P.merge(fam.rename(columns={"n": "fam_n", "type": "fam_type"}), on="family_id", how="left")
P["capable"] = (P.family_id > 0) & (P.fam_n >= 5)
zone = np.array([""] * 70, dtype=object)
cen = np.r_[np.arange(2.5, 350, 5.0)][:70]
cen[-1] = (345 + 351.64) / 2
for z_, (lo, hi) in {"GD": (29.5, 54.5), "CAS": (179.5, 194.5), "SUR": (223.0, 233.0), "EBD": (260.0, 288.5)}.items():
    zone[(cen >= lo) & (cen <= hi)] = z_
P["zone"] = zone[P.bin.values]
P["lab"] = lab[P.bin.values]

# ---- 1. decomposition: M1 = capable fraction x swarm share among capable events
cap = np.bincount(P.bin, weights=P.capable.astype(float), minlength=70)
cf = 100 * cap / np.where(n > 0, n, np.nan)
sc = 100 * k / np.where(cap > 0, cap, np.nan)          # swarm events / capable events
r, q = elig & (lab == "R"), elig & (lab == "N")
dec = dict(capfrac_R=np.nanmean(cf[r]), capfrac_N=np.nanmean(cf[q]),
           swarm_among_capable_R=np.nanmean(sc[r]), swarm_among_capable_N=np.nanmean(sc[q]),
           swarm_among_capable_pooled_R=100 * k[r].sum() / cap[r].sum(),
           swarm_among_capable_pooled_N=100 * k[q].sum() / cap[q].sum(),
           rank_corr_M1_capfrac=float(pd.Series(m1[elig]).corr(pd.Series(cf[elig]), method="spearman")),
           mean_n_R=n[r].mean(), mean_n_N=n[q].mean(),
           rank_corr_M1_logn=float(pd.Series(m1[elig]).corr(pd.Series(np.log(n[elig])), method="spearman")))
out["decomposition"] = dec
pz = []
for z_, g in P.groupby(P.zone.replace("", "N")):
    pz.append(dict(zone=z_, events=len(g), capable_frac=100 * g.capable.mean(),
                   singles_frac=100 * (g.family_id <= 0).mean(), swarm_frac=100 * (g.cls == "swarm").mean(),
                   ms_as_frac=100 * (g.cls == "mainshock-aftershock").mean(),
                   h_max_median=g.h_max.median(), M_median=g.M.median(), M_ge215_frac=100 * (g.M >= 2.15).mean(),
                   u_abs_median=g.u.abs().median(), d_bl_median=g.d_bl.median()))
PZ = pd.DataFrame(pz)
PZ.to_csv(HERE / "v2_zone_profile.csv", index=False, float_format="%.3f")
print(PZ.to_string())
print(dec)

# ---- 2. zone-block bootstrap: R zones and contiguous N stretches are the resampling units
blocks = []
cur, curlab = [], None
for i in range(70):
    if not elig[i] or lab[i] == "X":
        if cur:
            blocks.append((curlab, cur)); cur, curlab = [], None
        continue
    key = zone[i] if lab[i] == "R" else "N"
    if curlab is not None and key != curlab:
        blocks.append((curlab, cur)); cur = []
    cur.append(i); curlab = key
if cur:
    blocks.append((curlab, cur))
# merge N runs broken only by ineligible bins between the same R/X zones: keep as found (conservative: more blocks)
Rb = [bl for lb, bl in blocks if lb != "N"]
Nb = [bl for lb, bl in blocks if lb == "N"]
print("R blocks", [(lab[bl[0]], zone[bl[0]], len(bl)) for bl in Rb], " N blocks", len(Nb), [len(x) for x in Nb])
bs = []
for _ in range(5000):
    rs = [Rb[j] for j in rng.integers(0, len(Rb), len(Rb))]
    ns = [Nb[j] for j in rng.integers(0, len(Nb), len(Nb))]
    rr = np.concatenate(rs); nn = np.concatenate(ns)
    bs.append(m1[rr].mean() - m1[nn].mean())
bs = np.array(bs)
out["zone_block_bootstrap"] = dict(n_R_blocks=len(Rb), n_N_blocks=len(Nb), lo=np.percentile(bs, 2.5),
                                   hi=np.percentile(bs, 97.5), median=np.median(bs))
zm = [m1[bl].mean() for bl in Rb]
out["R_zone_means"] = dict(zip([zone[bl[0]] for bl in Rb], zm))
out["zone_weighted_delta"] = float(np.mean(zm) - m1[q].mean())
print(out["zone_block_bootstrap"], out["R_zone_means"], out["zone_weighted_delta"])

# ---- 3. empirical power on the real field: put the R/N/X pattern at another valid placement, add +x pp to its
# R bins, compute the circular-shift p of that placement; share with p <= 0.05 and Delta > 0
cfg = [np.roll(lab, j) for j in range(70)] + [np.roll(lab[::-1], j) for j in range(70)]
valid = np.array([((elig & (c == "R")).sum() >= 7) and ((elig & (c == "N")).sum() >= 20) for c in cfg])
VR = np.array([(elig & (c == "R")) for c in cfg], float)[valid]
VN = np.array([(elig & (c == "N")) for c in cfg], float)[valid]
idx = np.where(valid)[0]
pw = []
for x in (0, 5, 10, 15, 20, 30):
    hits, hits10 = [], []
    for jj, j in enumerate(idx):
        mm = m1.copy()
        rj = elig & (cfg[j] == "R")
        mm[rj] = np.minimum(mm[rj] + x, 100)
        mz = np.where(elig, mm, 0.0)
        dk = (VR @ mz) / VR.sum(1) - (VN @ mz) / VN.sum(1)
        p = np.mean(dk >= dk[jj] - 1e-12)
        hits.append(p <= 0.05 and dk[jj] > 0)
        hits10.append(p <= 0.05 and dk[jj] >= 10)
    pw.append(dict(added_pp=x, power=np.mean(hits), power_and_D_ge10=np.mean(hits10), placements=len(idx)))
PW = pd.DataFrame(pw)
PW.to_csv(HERE / "v2_empirical_power.csv", index=False, float_format="%.4f")
print(PW.to_string())

# ---- 4. GD coverage check: swarm share and capable fraction by window
P["win"] = np.where(P.t < pd.Timestamp("2013-11-01", tz="UTC"), "X9", "Z5")
W = P.groupby(["win", P.zone.replace("", "N")]).agg(events=("ID", "size"), cap=("capable", "mean"),
                                                     swarm=("cls", lambda s: (s == "swarm").mean()),
                                                     hmax=("h_max", "median"), M=("M", "median")).reset_index()
W["cap"] *= 100; W["swarm"] *= 100
W.to_csv(HERE / "v2_zone_window.csv", index=False, float_format="%.3f")
print(W.to_string())

# ---- 5. family-level swarm fraction by zone (families with n >= 5 whose majority bin is eligible)
g = P[P.family_id > 0].groupby(["family_id", "bin"]).size().reset_index(name="kk")
g = g.sort_values(["family_id", "kk", "bin"], ascending=[True, False, True]).drop_duplicates("family_id")
g = g.merge(fam, on="family_id")
g = g[(g.n >= 5) & g.type.isin(["swarm", "mainshock-aftershock"]) & elig[g.bin.values]]
g["zone"] = zone[g.bin.values]
g["lab"] = lab[g.bin.values]
FZ = g.groupby(g.zone.replace("", "N")).agg(families=("family_id", "size"),
                                            swarm_frac=("type", lambda s: (s == "swarm").mean())).reset_index()
FZ.to_csv(HERE / "v2_family_zone.csv", index=False, float_format="%.3f")
print(FZ.to_string())

pd.Series({f"{a}.{b_}": v for a, d in out.items() if isinstance(d, dict) for b_, v in d.items()} |
          {"zone_weighted_delta": out["zone_weighted_delta"]}).to_csv(HERE / "v2_summary.csv", header=["value"])
