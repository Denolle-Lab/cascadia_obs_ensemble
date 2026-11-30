"""Verifier: X9-window circular-shift p (primary map and EBD-as-R map), and GD clustering vs location quality."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WT = Path("/home/mdenolle/wt_blanco")
CLU = Path("/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters")
e = pd.read_parquet(HERE / "v1_events_window.parquet")
cm = pd.read_csv(WT / "data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry/class_maps.csv")
print(cm.columns.tolist()[:12])
lab_a = cm["primary"].values.astype(object)
lab_b = cm["ebdR"].values.astype(object) if "ebdR" in cm else None


def shift_p(m1, elig, lab, minr, minn):
    cfg = [np.roll(lab, j) for j in range(70)] + [np.roll(lab[::-1], j) for j in range(70)]
    rows = []
    for c in cfg:
        r, q = elig & (c == "R"), elig & (c == "N")
        rows.append((m1[r].mean() - m1[q].mean() if r.sum() and q.sum() else np.nan, r.sum() >= minr and q.sum() >= minn))
    d = np.array([x[0] for x in rows]); v = np.array([x[1] for x in rows]) & np.isfinite(d)
    return d[0], float(np.mean(d[v] >= d[0] - 1e-12)), int(v.sum()), float(np.percentile(d[v], 95))


res = []
x9 = e.E0 & (e.t >= pd.Timestamp("2012-09-01", tz="UTC")) & (e.t < pd.Timestamp("2013-11-01", tz="UTC"))
for nm, mask, nmin in (("primary", e.primary, 30), ("X9", x9, 15)):
    P = e[mask]
    n = np.bincount(P.bin, minlength=70).astype(float)
    k = np.bincount(P.bin, weights=(P.cls == "swarm").astype(float), minlength=70)
    m1 = 100 * k / np.where(n > 0, n, np.nan)
    elig = n >= nmin
    for ln, lab, minr in (("option_a", lab_a, 7 if nm == "primary" else 5), ("ebdR", lab_b, 11 if nm == "primary" else 8)):
        if lab is None:
            continue
        d, p, nv, p95 = shift_p(m1, elig, lab, minr, 20 if nm == "primary" else 15)
        res.append(dict(events=nm, map=ln, delta=d, p_one=p, n_valid=nv, null_p95=p95))
        if nm == "X9" and ln == "ebdR":
            P2 = P[P.family_id != 435]
            n2 = np.bincount(P2.bin, minlength=70).astype(float)
            k2 = np.bincount(P2.bin, weights=(P2.cls == "swarm").astype(float), minlength=70)
            m2 = 100 * k2 / np.where(n2 > 0, n2, np.nan)
            d, p, nv, p95 = shift_p(m2, elig, lab, minr, 15)
            res.append(dict(events="X9 minus family 435", map=ln, delta=d, p_one=p, n_valid=nv, null_p95=p95))
R = pd.DataFrame(res)
R.to_csv(HERE / "v3_window_shift.csv", index=False, float_format="%.4f")
print(R.to_string())

# GD: clustered (family n >= 5) fraction by location quality
fam = pd.read_csv(CLU / "families_zbz_v61.csv", usecols=["family_id", "n"])
P = e[e.primary].merge(fam.rename(columns={"n": "fn"}), on="family_id", how="left")
P["capable"] = (P.family_id > 0) & (P.fn >= 5)
P["inGD"] = P.bin.between(6, 10)
P["hq"] = pd.cut(P.h_max, [0, 1.0, 2.0, 99], labels=["<=1", "1-2", ">2"])
G = P.groupby(["inGD", "hq"], observed=True).agg(events=("ID", "size"), capable_pct=("capable", "mean"),
                                                 swarm_pct=("cls", lambda s: (s == "swarm").mean())).reset_index()
G[["capable_pct", "swarm_pct"]] *= 100
G.to_csv(HERE / "v3_gd_location_quality.csv", index=False, float_format="%.2f")
print(G.to_string())
