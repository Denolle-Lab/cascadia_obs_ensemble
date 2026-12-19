#!/usr/bin/env python3
"""D-B224: orientation, size and growth of the relocated groups at the landward ends of the Alvin Canyon and Daisy Bank faults.

Rules: alvin_canyon_1218/RULES.md. Map view only. Intervals: the 100 GrowClust resamples with events redrawn in each of 10 copies."""
import sys
sys.argv = sys.argv[:1]
sys.path.insert(0, "/wd1/mdenolle_data/paper_plan/swarm_reloc_1211/code")
import numpy as np, pandas as pd
from s4_migration import read_cat, read_boot
from db224_alvin_labels import R, dist, zone, G
D = R + "growclust/FA-ALVIN/out/"
TIP = np.array(G["alvin_canyon"]["se_tip"])
KX = 111.2 * np.cos(np.radians(44.45))


def xy(lon, lat):
    return np.c_[(np.asarray(lon) + 124.45) * KX, (np.asarray(lat) - 44.4) * 111.2]


def axis(p):
    c = p - np.median(p, 0)
    w, v = np.linalg.eigh(np.cov(c.T))
    a = float(np.degrees(np.arctan2(v[0, 1], v[1, 1])) % 180)
    along, across = c @ v[:, 1], c @ v[:, 0]
    L, W = [float(np.subtract(*np.percentile(q, [95, 5]))) for q in (along, across)]
    return a, float(np.sqrt(w[1] / max(w[0], 1e-9))), L, W


def wrap(a, ref):
    return ref + (np.asarray(a) - ref + 90) % 180 - 90


def main():
    c, boot = read_cat(D + "out.cat"), read_boot(D + "out.boot")
    lab = pd.read_parquet(R + "results/labels_all.parquet")
    lab = lab[lab.v61_ID.notna()].assign(ID=lambda d: d.v61_ID.astype(int))
    c = c.merge(lab[["ID", "cid1", "type1", "lon", "lat", "spatial_sigma_km"]].rename(columns=dict(lon="lon0", lat="lat0")), on="ID", how="left")
    c["zone"] = zone(c.rename(columns={"lon0": "lo", "lat0": "la"}).assign(lon=c.lon0, lat=c.lat0))
    n = c.groupby("cid").ID.transform("size")
    c["linked"] = n >= 2
    c.to_parquet(R + "results/relocated.parquet", index=False)
    print("relocated", int(c.linked.sum()), "of", len(c), c[c.linked].zone.value_counts().to_dict(), "| horizontal spread madH m, median", round(1000 * float(c[c.linked].madH.median())), "| rms P,S median", round(float(c[c.linked].rmsP.median()), 3), round(float(c[c.linked].rmsS.median()), 3))
    rng = np.random.default_rng(20261218)
    rows = []
    for k in c.cid[n >= 8].unique():
        g = c[c.cid == k].sort_values("time")
        B = np.stack([boot[i] for i in g.ID])
        p = xy(g.lon, g.lat)
        a, r, L, W = axis(p)
        bs = []
        for b in range(B.shape[1]):
            ok = (B[:, b, 3] >= 2) & np.isfinite(B[:, b, :2]).all(1)
            if ok.sum() < 6:
                continue
            pb = xy(B[ok, b, 1], B[ok, b, 0])
            for _ in range(10):
                bs.append(axis(pb[rng.integers(0, len(pb), len(pb))]))
        bs = np.array(bs)
        ci = np.percentile(wrap(bs[:, 0], a), [2.5, 97.5])
        m = np.median(p, 0)
        d = (m - xy(*TIP[:, None])[0])
        rows.append(dict(cid=k, n=len(g), zone=g.zone.mode()[0], lon=m[0] / KX - 124.45, lat=m[1] / 111.2 + 44.4, first=str(g.time.min())[:10], last=str(g.time.max())[:10],
                         years=g.time.dt.year.value_counts().sort_index().to_dict(), Mmax=g.mag.max(), azimuth=a, az_lo=ci[0], az_hi=ci[1], ratio=r,
                         ratio_lo=np.percentile(bs[:, 1], 2.5), ratio_hi=np.percentile(bs[:, 1], 97.5), length_km=L, width_km=W, madH_m=1000 * g.madH.median(),
                         from_tip_km=float(np.hypot(*d)), from_tip_bearing=float(np.degrees(np.arctan2(*d)) % 360)))
    T = pd.DataFrame(rows).round(3)
    T.to_csv(R + "results/orientation.csv", index=False)
    print(T.T.to_string())
    g = c[c.cid == T.cid[0]].sort_values("time")
    for nm, (a, b) in {"Mar-May 2012": ("2012-03-01", "2012-06-01"), "Jun-Aug 2015": ("2015-06-20", "2015-09-01")}.items():
        for k in T.cid:
            q = c[(c.cid == k) & c.time.between(a, b)].sort_values("time")
            if len(q) >= 5:
                p = xy(q.lon, q.lat)
                m = np.median(p, 0)
                h = (q.time - q.time.iloc[0]).dt.total_seconds().values / 3600
                r = 1000 * np.hypot(*(p - p[0]).T)
                print(nm, "group", k, "n", len(q), "centre", m.round(2), "median distance to centre m", round(1000 * float(np.median(np.hypot(*(p - m).T)))), "\n   hours", h.round(1).tolist(), "\n   m from first", r.round(0).astype(int).tolist(), "\n   M", q.mag.tolist())


def centred():
    """RULES deviation 2: 2012 minus 2015 shift of each cluster, then orientation and size with each year centred on its median."""
    c, boot, rng, rows = pd.read_parquet(R + "results/relocated.parquet"), read_boot(D + "out.boot"), np.random.default_rng(20261218), []

    def cen(z, y):
        z = z.copy()
        for v in set(y):
            z[y == v] -= np.median(z[y == v], 0)
        return z
    for k, n in ((1, "fault end"), (2, "north")):
        g = c[(c.cid == k) & c.time.dt.year.isin([2012, 2015])]
        yr, B, p = g.time.dt.year.values, np.stack([boot[i] for i in g.ID]), xy(g.lon, g.lat)
        off, sh, ax_ = np.median(p[yr == 2012], 0) - np.median(p[yr == 2015], 0), [], []
        for j in range(B.shape[1]):
            ok = np.nonzero((B[:, j, 3] >= 2) & np.isfinite(B[:, j, :2]).all(1))[0]
            q = xy(B[:, j, 1], B[:, j, 0])
            for _ in range(10):
                i = rng.choice(ok, len(ok))
                if min((yr[i] == 2012).sum(), (yr[i] == 2015).sum()) > 2:
                    sh.append(np.median(q[i][yr[i] == 2012], 0) - np.median(q[i][yr[i] == 2015], 0))
                    ax_.append(axis(cen(q[i], yr[i])))
        sh, ax_, a = np.array(sh), np.array(ax_), axis(cen(p, yr))
        az, r, s0, s1 = np.percentile(wrap(ax_[:, 0], a[0]), [2.5, 97.5]), np.percentile(ax_[:, 1], [2.5, 97.5]), *np.percentile(sh, [2.5, 97.5], axis=0).T
        rows.append(dict(cid=k, cluster=n, n=len(g), shift_east=off[0], se_lo=s0[0], se_hi=s0[1], shift_north=off[1], sn_lo=s1[0], sn_hi=s1[1],
                         azimuth=a[0], az_lo=az[0], az_hi=az[1], ratio=a[1], ratio_lo=r[0], ratio_hi=r[1], length_km=a[2], width_km=a[3]))
    T = pd.DataFrame(rows).round(2)
    T.to_csv(R + "results/orientation_centred.csv", index=False)
    print(T.T.to_string())


if __name__ == "__main__":
    main()
    centred()
