"""D1 step 2: v0.5.2 travel times (production NonLinLoc grids) for every arrival of every reference event, at the
reference epicentre for a ladder of depths z_ref + dz (dz = -10 .. +20 km, 0.5 km), and at the it0 hypocentre
(grid check: must reproduce the it0 TTpred). Lange 2026 (Blanco) is subsampled to 2,500 events (seed 1).
Also the v0.5.2 solid top (first 1 km field cell with Vp >= 1.6 km/s) at each reference epicentre.
Writes WORK/rows.parquet (one row per arrival and reference event), WORK/tt_dz.npy (rows x dz), WORK/events_d02.parquet."""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import WORK, GridSampler, eft, field_columns

DZ = np.arange(-10.0, 20.01, 0.5)


def work(args):
    ph, sta, x, y, zf, hx, hy, hz = args
    g = GridSampler()
    n = len(x)
    T, src = g.sample(ph, sta, np.repeat(x, len(DZ)), np.repeat(y, len(DZ)), zf.reshape(-1))
    T0, _ = g.sample(ph, sta, hx, hy, hz)
    return T.reshape(n, len(DZ)).astype("f4"), src.reshape(n, len(DZ)), T0


def main():
    E = pd.read_parquet(WORK / "events.parquet")
    keep = E[E.group != "Lange2026"]
    lg = E[E.group == "Lange2026"].sample(n=min(2500, int((E.group == "Lange2026").sum())), random_state=1)
    E = pd.concat([keep, lg]).sort_values("key").reset_index(drop=True)
    zm, vp, vs, ztop = field_columns(E.rx.values, E.ry.values)
    E["solid_top"] = ztop
    E["above_solid"] = E.z_bsl < E.solid_top
    print("events:", E.group.value_counts().to_dict(), " reference depth above the v0.5.2 solid top:",
          int(E.above_solid.sum()), flush=True)
    A = pd.read_parquet(WORK / "arrivals.parquet")
    rows = E[["key", "ID", "rx", "ry", "z_bsl", "it0_x", "it0_y", "it0_z"]].merge(
        A[["ID", "sta", "pha", "err", "t_obs", "ttpred", "res", "w", "sx", "sy", "sz", "cls"]], on="ID")
    rows["epi_km"] = np.hypot(rows.sx - rows.rx, rows.sy - rows.ry)
    rows["az"] = np.degrees(np.arctan2(rows.sx - rows.rx, rows.sy - rows.ry)) % 360
    rows = rows.reset_index(drop=True)
    print("rows:", len(rows), flush=True)
    zf_all = eft(rows.z_bsl.values[:, None] + DZ[None, :])
    jobs, idx = [], []
    for (ph, sta), g in rows.groupby(["pha", "sta"]):
        i = g.index.values
        idx.append(i)
        jobs.append((ph, sta, g.rx.values, g.ry.values, zf_all[i], g.it0_x.values, g.it0_y.values, g.it0_z.values))
    TT = np.full((len(rows), len(DZ)), np.nan, "f4"); SRC = np.zeros((len(rows), len(DZ)), np.int8); T0 = np.full(len(rows), np.nan)
    with Pool(4) as p:
        for k, (t, s, t0) in enumerate(p.imap(work, jobs, chunksize=4)):
            TT[idx[k]] = t; SRC[idx[k]] = s; T0[idx[k]] = t0
            if k % 200 == 0:
                print(k, "of", len(jobs), flush=True)
    rows["T_it0"] = T0
    d = (rows.T_it0 - rows.ttpred).abs()
    print("grid check at it0 hypocentres: |T - TTpred| median", round(float(d.median()), 4), "p99", round(float(d.quantile(.99)), 4),
          "max", round(float(d.max()), 3), "n NaN", int(rows.T_it0.isna().sum()))
    k0 = int(np.argmin(np.abs(DZ)))
    print("rows with a time at dz = 0:", int(np.isfinite(TT[:, k0]).sum()), "of", len(rows), "; fine-grid share", round(float((SRC[:, k0] == 1).mean()), 3))
    rows.to_parquet(WORK / "rows.parquet")
    np.save(WORK / "tt_dz.npy", TT)
    np.save(WORK / "dz.npy", DZ)
    E.to_parquet(WORK / "events_d02.parquet")


if __name__ == "__main__":
    sys.exit(main())
